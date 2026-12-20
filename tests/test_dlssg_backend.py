"""DLSS Frame Generation as a third backend (native/dlssg, REPORT.md there).

What these pin is what the measurements in that report depend on:

- it is reached only by choosing it, so "auto" still means what it meant;
- the script loads the plugin from the *player's* root, where the installer
  puts it, and carries none of the RIFE/TensorRT machinery;
- scene detection still reaches the plugin -- DLSSG produced a frame matching
  neither side of a hard cut when it did not;
- the output rate follows the multi the GPU actually allowed (RTX 40 caps at
  2x), read back from the clip, not the one that was asked for.

The last one is executed, not grepped: the generated script runs against a
stand-in for vapoursynth that records what was called.
"""
from __future__ import annotations

import ast
import types
from fractions import Fraction

from fluid_motion.core import gpu
from fluid_motion.core.vs_script import (
    BACKEND_DLSSG,
    BACKEND_NCNN,
    BACKEND_SETTINGS,
    BACKEND_TRT,
    RifeParams,
    backend_label,
    render_vpy,
    resolve_backend,
)


def _script(**kw) -> str:
    params = dict(backend=BACKEND_DLSSG, mpv_root=r"C:\mpv", gpu_name="NVIDIA GeForce RTX 5070 Ti")
    params.update(kw)
    return render_vpy(RifeParams(**params))


def test_dlssg_is_reached_only_by_choosing_it():
    assert "dlssg" in BACKEND_SETTINGS
    assert resolve_backend("dlssg", {gpu.NVIDIA}) == BACKEND_DLSSG
    # A machine that works today stays where it is.
    assert resolve_backend("auto", {gpu.NVIDIA}) == BACKEND_TRT
    assert resolve_backend("auto", {gpu.NVIDIA, gpu.AMD}) == BACKEND_TRT
    assert resolve_backend("auto", set()) == BACKEND_TRT
    assert resolve_backend("auto", {gpu.AMD}) == BACKEND_NCNN


def test_the_script_is_dlssg_and_nothing_of_rife():
    text = _script(profile="3x")
    ast.parse(text)
    assert "core.dlssg.Interpolate(clip, multi=MULTI)" in text
    assert "MULTI = 3" in text
    assert 'os.path.join(MPV_ROOT, "vs-plugins/dlssg", "dlssg.dll")' in text
    assert backend_label(BACKEND_DLSSG) in text.splitlines()[0]
    for rife_only in ("vsmlrt", "RIFE(", "engine_folder", "Backend.", "RGBH", "TRT_"):
        assert rife_only not in text, f"{rife_only!r} leaked into the DLSSG script"


def test_scene_detection_still_reaches_the_plugin():
    text = _script()
    assert ".misc.SCDetect(SC_THRESHOLD)" in text
    assert 'clip.std.CopyFrameProps(sc_clip, ["_SceneChangePrev", "_SceneChangeNext"])' in text
    # ...and on the clip the plugin is given, i.e. before Interpolate.
    assert text.index("CopyFrameProps") < text.index("core.dlssg.Interpolate")


def test_a_drive_root_does_not_break_the_raw_string():
    """Same trap as the RIFE script: r"D:\\" is a SyntaxError that mpv reports
    only as "could not init VS"."""
    ast.parse(_script(mpv_root="D:\\"))


# -- executing the generated script -----------------------------------------
class _Clip:
    def __init__(self, log, num_frames=2_000_000_000, width=1920, height=1080, family="yuv"):
        self.log, self.num_frames, self.width, self.height = log, num_frames, width, height
        self.format = types.SimpleNamespace(color_family=family)
        self.std = types.SimpleNamespace(
            Trim=lambda length: self._derive("Trim", num_frames=length),
            CopyFrameProps=lambda src, props: self._derive("CopyFrameProps", props=tuple(props)),
        )
        self.misc = types.SimpleNamespace(SCDetect=lambda t: self._derive("SCDetect", threshold=t))

    def _derive(self, name, num_frames=None, family=None, **kw):
        self.log.append((name, kw))
        return _Clip(self.log, self.num_frames if num_frames is None else num_frames, self.width,
                     self.height, family or self.format.color_family)

    def set_output(self):
        self.log.append(("set_output", {}))


def _run(multi_asked: int, gpu_allows: int):
    """Execute the script for a 23.976 fps source; return the call log."""
    log: list = []
    vs = types.SimpleNamespace(YUV="yuv", GRAY="gray", RGB="rgb", RGB24="rgb24", GRAY8="gray8",
                               YUV420P10="yuv420p10")

    def interpolate(clip, multi):
        applied = min(multi, gpu_allows)
        log.append(("Interpolate", {"multi": multi}))
        return clip._derive("dlssg", num_frames=clip.num_frames * applied)

    core = types.SimpleNamespace(
        max_cache_size=0,
        dlssg=types.SimpleNamespace(Interpolate=interpolate),
        std=types.SimpleNamespace(
            SetFrameProps=lambda c, **kw: c._derive("SetFrameProps", **kw),
            ShufflePlanes=lambda c, planes, colorfamily: c._derive("ShufflePlanes", family="gray"),
            AssumeFPS=lambda c, fpsnum, fpsden: c._derive("AssumeFPS", fps=Fraction(fpsnum, fpsden)),
            LoadPlugin=lambda path: log.append(("LoadPlugin", {"path": path})),
        ),
        resize=types.SimpleNamespace(
            Bicubic=lambda c, format, **kw: c._derive("Bicubic", family="rgb" if format == "rgb24" else "yuv",
                                                    format=format),
            Bilinear=lambda c, format, **kw: c._derive("Bilinear", family="gray", format=format),
        ),
    )
    text = _script(profile=f"{multi_asked}x" if multi_asked in (2, 3, 4) else "2x")
    # The script imports vapoursynth; hand it the stand-in instead.
    text = text.replace("import vapoursynth as vs\nfrom vapoursynth import core\n", "")
    namespace = {"vs": vs, "core": core, "video_in": _Clip(log), "container_fps": 24000 / 1001}
    exec(compile(text, "fluid_rife.vpy", "exec"), namespace)
    return log


def _assumed_fps(log) -> Fraction:
    return next(kw["fps"] for name, kw in log if name == "AssumeFPS")


def test_the_output_rate_is_what_the_gpu_allowed_not_what_was_asked():
    """RTX 40 reports one generated frame per pair. A 3x profile there must be
    announced to mpv as 2x the source rate; announcing 3x would make mpv play
    the doubled stream 1.5x too fast."""
    film = Fraction(24000, 1001).limit_denominator(1000)
    log = _run(3, gpu_allows=6)
    assert ("Interpolate", {"multi": 3}) in log
    assert _assumed_fps(log) == film * 3

    log = _run(3, gpu_allows=2)
    assert _assumed_fps(log) == film * 2


def test_the_plugin_is_loaded_once_per_interpreter():
    """mpv re-runs the script on every seek in one interpreter; a second
    LoadPlugin of the same DLL is an error there. The stand-in core already has
    the namespace, so nothing may be loaded."""
    assert not any(name == "LoadPlugin" for name, _ in _run(2, gpu_allows=6))


def test_nothing_to_interpolate_passes_the_source_through():
    """target_multi answers 1 when the source is already near the target. The
    plugin refuses multi < 2, so the script must not call it at all."""
    log: list = []
    text = _script(profile="24")
    assert "MULTI = 1" in text
    vs = types.SimpleNamespace(YUV="yuv", GRAY="gray", RGB="rgb", RGB24="rgb24", GRAY8="gray8",
                               YUV420P10="yuv420p10")
    called = []
    core = types.SimpleNamespace(
        max_cache_size=0,
        dlssg=types.SimpleNamespace(Interpolate=lambda clip, multi: called.append(multi) or clip),
        std=types.SimpleNamespace(
            SetFrameProps=lambda c, **kw: c._derive("SetFrameProps"),
            ShufflePlanes=lambda c, planes, colorfamily: c._derive("ShufflePlanes", family="gray"),
            AssumeFPS=lambda c, fpsnum, fpsden: c._derive("AssumeFPS", fps=Fraction(fpsnum, fpsden)),
            LoadPlugin=lambda path: None,
        ),
        resize=types.SimpleNamespace(
            Bicubic=lambda c, format, **kw: c._derive("Bicubic", family="rgb" if format == "rgb24" else "yuv"),
            Bilinear=lambda c, format, **kw: c._derive("Bilinear", family="gray"),
        ),
    )
    text = text.replace("import vapoursynth as vs\nfrom vapoursynth import core\n", "")
    exec(compile(text, "fluid_rife.vpy", "exec"),
         {"vs": vs, "core": core, "video_in": _Clip(log), "container_fps": 24000 / 1001})
    assert called == []
    assert _assumed_fps(log) == Fraction(24000, 1001).limit_denominator(1000)


# -- readiness ---------------------------------------------------------------
def _player_tree(root):
    """An mpv root that has everything both backends share."""
    (root / "vs-plugins").mkdir(parents=True)
    for name in ("mpv.exe", "VSScript.dll", "python.exe", "python312.dll"):
        (root / name).write_bytes(b"x")
    (root / "vs-plugins" / "MiscFilters.dll").write_bytes(b"x")
    return root


def _install_dlssg(root):
    folder = root / "vs-plugins" / "dlssg"
    folder.mkdir(parents=True)
    (folder / "dlssg.dll").write_bytes(b"x")
    (folder / "nvngx_dlssg.dll").write_bytes(b"x")


def test_a_dlssg_tree_needs_no_rife_model_vsmlrt_or_tensorrt(monkeypatch, tmp_path):
    from fluid_motion.core import runtime

    monkeypatch.setattr(runtime, "available_vendors", lambda: {gpu.NVIDIA})
    root = _player_tree(tmp_path / "mpv")

    status = runtime.diagnose(root, backend=BACKEND_DLSSG)
    assert not status.ready
    missing = runtime.missing_labels(status)
    assert missing == ["DLSS Frame Generation"], missing

    # The plugin alone is not enough: without NVIDIA's runtime beside it the
    # filter fails to create and mpv says only "could not init VS".
    folder = root / "vs-plugins" / "dlssg"
    folder.mkdir(parents=True)
    (folder / "dlssg.dll").write_bytes(b"x")
    assert not runtime.diagnose(root, backend=BACKEND_DLSSG).ready

    (folder / "nvngx_dlssg.dll").write_bytes(b"x")
    status = runtime.diagnose(root, backend=BACKEND_DLSSG)
    assert status.ready, [c.to_dict() for c in status.checks if not c.ok]
    # The same tree is still not ready for TensorRT: nothing was loosened there.
    assert not runtime.diagnose(root, backend=BACKEND_TRT).ready


def test_a_machine_without_nvidia_is_told_so(monkeypatch, tmp_path):
    from fluid_motion.core import runtime

    root = _player_tree(tmp_path / "mpv")
    _install_dlssg(root)
    monkeypatch.setattr(runtime, "available_vendors", lambda: {gpu.AMD})
    status = runtime.diagnose(root, backend=BACKEND_DLSSG)
    assert not status.ready
    check = next(c for c in status.checks if c.id == "dlssg")
    assert "NVIDIA" in check.detail
    # A detection that failed is not evidence of a missing NVIDIA card.
    monkeypatch.setattr(runtime, "available_vendors", lambda: set())
    assert runtime.diagnose(root, backend=BACKEND_DLSSG).ready


# -- applying ----------------------------------------------------------------
def test_dlssg_pauses_its_first_apply_like_tensorrt(monkeypatch, tmp_path):
    """DLSSG compiles no engine, and the first version exempted it from the
    rebuild pause on that ground. The full-FM run disproved it: the first apply
    blocked mpv's core for 3.7 s (VapourSynth start plus 0.9-1.1 s of D3D12
    device and NGX init) and an audio underrun followed. It follows the same
    rule as TensorRT; seek re-applies are let through by _put_back."""
    from pathlib import Path

    from fluid_motion.config import Settings
    from fluid_motion.core import watcher as watcher_mod

    from test_config_runtime import _FakeIpc, _tick_engine

    def run(backend_setting):
        ipc = _FakeIpc({"container-fps": 23.976, "estimated-vf-fps": 23.976, "media-title": "a.mkv"})
        settings = Settings(enabled=True, profile="2x", mpv_root=str(tmp_path), backend=backend_setting)
        engine = _tick_engine(monkeypatch, settings, ipc)
        monkeypatch.setattr(watcher_mod, "available_vendors", lambda: {gpu.NVIDIA})
        calls = []

        def fake_apply(ipc_, settings_, mpv_root, *, pause_for_rebuild=True, backend=None, **_kw):
            calls.append((backend, pause_for_rebuild))
            ipc_.command("vf", "add", "@fluid:vapoursynth")
            return Path(mpv_root) / "shaders" / "fluid_rife.vpy"

        monkeypatch.setattr(watcher_mod, "apply", fake_apply)
        engine.tick()
        return calls

    assert run("nvidia") == [(BACKEND_TRT, True)], "control: TensorRT's first apply pauses"
    assert run("dlssg") == [(BACKEND_DLSSG, True)]


def test_the_osd_line_does_not_name_a_rife_model(monkeypatch, tmp_path):
    from fluid_motion.config import Settings
    from fluid_motion.core import inject

    from test_osd_backend import _Ipc

    monkeypatch.setattr(inject, "write_vpy", lambda *a, **kw: None)
    monkeypatch.setattr(inject, "script_output_path", lambda root: tmp_path / "f.vpy")
    ipc = _Ipc()
    inject.apply(
        ipc, Settings(profile="2x", rife_model=426), tmp_path, announce=True,
        info={"container_fps": 24.0, "fps": 24.0, "display_fps": 60.0, "interpolation": False},
        pid=None, backend=BACKEND_DLSSG,
    )
    line = ipc.texts[-1]
    assert "DLSS" in line and "RIFE" not in line and "TensorRT" not in line, line


# -- installing --------------------------------------------------------------
def _fake_install_env(monkeypatch, tmp_path, payload=b"nvidia runtime bytes", ship_plugin=True):
    import hashlib

    from fluid_motion.core import bootstrap

    from test_backend_readiness import _record_downloads

    urls = _record_downloads(monkeypatch, tmp_path)

    def fake_download(url, dest, cb, label, span):
        urls.append(url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(payload)

    monkeypatch.setattr(bootstrap, "_download", fake_download)
    monkeypatch.setattr(bootstrap, "DLSSG_RUNTIME_SHA256", hashlib.sha256(b"nvidia runtime bytes").hexdigest())
    res = tmp_path / "resources"
    if ship_plugin:
        (res / "dlssg").mkdir(parents=True)
        (res / "dlssg" / "dlssg.dll").write_bytes(b"our plugin")
    monkeypatch.setattr(bootstrap, "resources_dir", lambda: res)
    return urls


def test_a_dlssg_install_fetches_nothing_rife_needs(monkeypatch, tmp_path):
    """TensorRT and CUDA are 2.6 GB, the RIFE models more: none of it is used
    by DLSS Frame Generation."""
    from fluid_motion.core.bootstrap import DLSSG_RUNTIME_URL, install_runtime

    urls = _fake_install_env(monkeypatch, tmp_path)
    install_runtime(tmp_path / "mpv", backend=BACKEND_DLSSG)

    joined = " ".join(urls)
    assert DLSSG_RUNTIME_URL in urls
    assert "raw.githubusercontent.com/NVIDIA/DLSS/" in DLSSG_RUNTIME_URL
    for rife_only in ("tensorrt", "VSNCNN", "models.", "scripts.", "rife_v"):
        assert rife_only not in joined, f"a DLSS install fetched {rife_only}"
    folder = tmp_path / "mpv" / "vs-plugins" / "dlssg"
    assert (folder / "dlssg.dll").read_bytes() == b"our plugin"
    assert (folder / "nvngx_dlssg.dll").read_bytes() == b"nvidia runtime bytes"
    # Not loose in vs-plugins, where VapourSynth would try to autoload it.
    assert not (tmp_path / "mpv" / "vs-plugins" / "nvngx_dlssg.dll").exists()


def test_a_runtime_that_is_not_the_validated_file_is_refused(monkeypatch, tmp_path):
    import pytest

    from fluid_motion.core.bootstrap import install_dlssg

    _fake_install_env(monkeypatch, tmp_path, payload=b"something else")
    cache = tmp_path / "cache"
    with pytest.raises(RuntimeError, match="SHA-256"):
        install_dlssg(tmp_path / "mpv", cache)
    assert not (tmp_path / "mpv" / "vs-plugins" / "dlssg" / "nvngx_dlssg.dll").exists()
    # And not left in the cache for the next attempt to "find".
    assert not list(cache.glob("nvngx_dlssg-*"))


def test_a_build_without_the_plugin_says_so(monkeypatch, tmp_path):
    import pytest

    from fluid_motion.core.bootstrap import install_dlssg

    urls = _fake_install_env(monkeypatch, tmp_path, ship_plugin=False)
    with pytest.raises(RuntimeError, match="dlssg.dll"):
        install_dlssg(tmp_path / "mpv", tmp_path / "cache")
    assert urls == [], "downloaded NVIDIA's runtime for a plugin that is not there"


def test_an_installed_runtime_is_not_fetched_again(monkeypatch, tmp_path):
    from fluid_motion.core.bootstrap import install_dlssg

    urls = _fake_install_env(monkeypatch, tmp_path)
    install_dlssg(tmp_path / "mpv", tmp_path / "cache")
    urls.clear()
    install_dlssg(tmp_path / "mpv", tmp_path / "cache")
    assert urls == []


# -- the panel ---------------------------------------------------------------
_UI_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const ctx = {
  window: { addEventListener: () => {} },
  document: { addEventListener: () => {}, getElementById: () => null },
  console, setInterval: () => 0, Promise,
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(process.argv[process.argv.length - 1], "utf8"), ctx);
const run = (src) => vm.runInContext(src, ctx);
const dlssg = { backend: "dlssg", settings: { rife_model: 426 } };
const trt = { backend: "trt", settings: { rife_model: 426 } };
process.stdout.write(JSON.stringify({
  chips: run("BACKENDS.map((b) => b.id)"),
  label: run("backendLabel('dlssg')"),
  name: run("backendName('dlssg')"),
  engine_dlssg: run(`engineName(${JSON.stringify(dlssg)})`),
  engine_trt: run(`engineName(${JSON.stringify(trt)})`),
}));
"""


def test_the_panel_offers_dlss_and_does_not_call_it_rife():
    """Runs the real app.js under node, like test_ui_startup.py."""
    import json
    import shutil
    import subprocess

    import pytest

    from fluid_motion.paths import ui_dir

    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node to run app.js")
    proc = subprocess.run([node, "-e", _UI_HARNESS, "--", str(ui_dir() / "app.js")],
                          capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout)
    # The chip ids are what set_backend() sends, so they must be settings the
    # Python side accepts -- a chip it rejects would silently do nothing.
    assert out["chips"] == list(BACKEND_SETTINGS)
    assert out["label"] == backend_label(BACKEND_DLSSG)
    assert "DLSS" in out["name"]
    assert "RIFE" not in out["engine_dlssg"] and "DLSS" in out["engine_dlssg"]
    assert out["engine_trt"].startswith("RIFE"), "control: the RIFE line is unchanged"


def test_the_release_build_makes_the_plugin_before_it_bundles():
    """The spec bundles fluid_motion/resources as found. A release built
    without running native/dlssg/build.ps1 first would offer the DLSS backend
    and then fail to install it ("沒有附帶 DLSS 補幀外掛")."""
    from pathlib import Path

    import fluid_motion

    bat = (Path(fluid_motion.__file__).resolve().parent.parent / "build.bat").read_text(encoding="utf-8")
    lines = [line.strip().lower() for line in bat.splitlines()]
    native = next(i for i, line in enumerate(lines) if "native\\dlssg\\build.ps1" in line)
    assert lines[native + 1] == "if errorlevel 1 goto :failed"
    pyi = next(i for i, line in enumerate(lines) if "-m pyinstaller" in line)
    path = next(i for i, line in enumerate(lines) if line.startswith('set "path=%systemroot%'))
    assert native < path < pyi, "the plugin must be built before PATH loses the toolchain"
