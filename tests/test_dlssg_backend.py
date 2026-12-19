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
def test_dlssg_never_pauses_playback_for_a_rebuild(monkeypatch, tmp_path):
    """The pause covers a TensorRT engine compile. DLSSG compiles nothing, so
    even a first apply -- which pauses on TensorRT -- must not."""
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
    assert run("dlssg") == [(BACKEND_DLSSG, False)]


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
