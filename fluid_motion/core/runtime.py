from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fluid_motion.core import gpu
from fluid_motion.core.gpu import available_vendors, vulkan_available
from fluid_motion.core.vs_script import (
    BACKEND_DLSSG,
    BACKEND_NCNN,
    DLSSG_DIR,
    DLSSG_PLUGIN,
    DLSSG_RUNTIME,
    resolve_backend,
    rife_label,
    rife_onnx_name,
)
from fluid_motion.paths import default_mpv_root, engine_cache_dir


@dataclass
class Check:
    id: str
    label: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RuntimeStatus:
    mpv_root: str
    ready: bool
    checks: list[Check] = field(default_factory=list)
    rife_onnx: str = ""
    vsmlrt: str = ""
    vstrt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "mpv_root": self.mpv_root,
            "ready": self.ready,
            "checks": [c.to_dict() for c in self.checks],
            "rife_onnx": self.rife_onnx,
            "vsmlrt": self.vsmlrt,
            "vstrt": self.vstrt,
            "engine_cache": str(engine_cache_dir()),
        }


MODEL_CHECKS = frozenset({"rife46", "rife425", "rife426"})


def missing_labels(status: RuntimeStatus) -> list[str]:
    """The checks actually standing between this directory and `ready`.

    The three RIFE model checks collapse into one entry: only one of them has
    to pass for `ready`, so listing all three reads as three separate problems
    when it is one. Written for the per-player readiness line, which has room
    for a short list and not for the full panel.
    """
    labels = [c.label for c in status.checks if not c.ok and c.id not in MODEL_CHECKS]
    models = [c for c in status.checks if c.id in MODEL_CHECKS]
    # The DLSS backend has no model checks at all, and "none of zero passed"
    # must not read as a missing RIFE model on a machine that needs none.
    if models and not any(c.ok for c in models):
        labels.append("RIFE 模型")
    return labels


def _dlssg_check(root: Path) -> Check:
    """DLSS Frame Generation: the plugin, NVIDIA's runtime beside it, and an
    NVIDIA GPU.

    No vs-mlrt, TensorRT or RIFE model is involved, so none of those is asked
    for. An empty vendor set means detection failed, not that there is no
    NVIDIA card (see gpu.available_vendors) -- that is not grounds to call the
    machine unready; the plugin itself reports a GPU without DLSS Frame
    Generation when the filter is created.
    """
    folder = root.joinpath(*DLSSG_DIR)
    plugin_ok = (folder / DLSSG_PLUGIN).is_file()
    runtime_ok = (folder / DLSSG_RUNTIME).is_file()
    vendors = available_vendors()
    gpu_ok = not vendors or gpu.NVIDIA in vendors
    if not gpu_ok:
        detail = "需要 NVIDIA RTX 40 系列以上的顯示卡"
    elif not plugin_ok or not runtime_ok:
        detail = "需要 DLSS 補幀外掛與 NVIDIA 執行檔（可自動安裝）"
    else:
        detail = str(folder)
    return Check("dlssg", "DLSS Frame Generation", gpu_ok and plugin_ok and runtime_ok, detail)


def _exists(path: Path) -> bool:
    return path.is_file()


def _python_check(root: Path) -> Check:
    # Any embedded CPython, not specifically 3.12. install_vapoursynth pins
    # 3.12 because that is what the VapourSynth R70 wheel targets, but this
    # check also has to pass for a tree somebody assembled themselves -- and
    # it is part of core_ok, so a hardcoded python312.dll would one day report
    # a perfectly good runtime as "not ready" and refuse to interpolate, with
    # the message pointing at Python rather than at the version pin.
    # Longest name first so a versioned python31X.dll is reported in
    # preference to the stable-ABI python3.dll that ships beside it.
    python_dll = next(iter(sorted(root.glob("python3*.dll"), key=lambda p: -len(p.name))), None)
    python_ok = (root / "python.exe").is_file() and python_dll is not None
    return Check(
        "python",
        "mpv 內嵌 Python",
        python_ok,
        f"{root / 'python.exe'}（{python_dll.name}）" if python_ok else "缺少內嵌 Python",
    )


def diagnose(mpv_root: str | Path | None = None, *, backend: str | None = None) -> RuntimeStatus:
    """Whether this directory can actually run the filter.

    `backend` is the resolved backend id, not the user's setting. None means
    "work it out from the hardware", which keeps every existing caller correct;
    the watcher passes the setting-derived answer so an override is reflected
    in what the panel demands.
    """
    root = Path(mpv_root) if mpv_root else default_mpv_root()
    if backend is None:
        backend = resolve_backend("auto", available_vendors())
    checks: list[Check] = []

    mpv_exe = root / "mpv.exe"
    checks.append(
        Check("mpv", "mpv", mpv_exe.is_file(), str(mpv_exe) if mpv_exe.is_file() else "找不到 mpv.exe")
    )

    # Two layouts exist in the wild. Repackaged mpv+VapourSynth bundles drop a
    # root vapoursynth.dll next to mpv.exe; the official portable install
    # (what install_vapoursynth builds) pip-installs the Python module and
    # leaves only VSScript.dll at the root. mpv's bridge links against
    # VSScript in both cases -- verified by running --vf=vapoursynth against
    # an official mpv build on an official-recipe tree -- so testing only for
    # vapoursynth.dll reports a perfectly good install as missing.
    vs_dll = root / "vapoursynth.dll"
    vs_script = root / "VSScript.dll"
    vs_ok = vs_dll.is_file() or vs_script.is_file()
    checks.append(
        Check(
            "vapoursynth",
            "VapourSynth",
            vs_ok,
            "已就緒" if vs_ok else "mpv 未附帶 VapourSynth（可自動安裝）",
        )
    )

    misc = root / "vs-plugins" / "MiscFilters.dll"
    checks.append(
        Check("scdetect", "場景偵測 (misc.SCDetect)", misc.is_file(), str(misc) if misc.is_file() else "缺少 MiscFilters.dll")
    )

    if backend == BACKEND_DLSSG:
        checks.append(_dlssg_check(root))
        checks.append(_python_check(root))
        return RuntimeStatus(mpv_root=str(root), ready=all(c.ok for c in checks), checks=checks)

    vsmlrt = None
    for candidate in (root / "vsmlrt.py", root / "vs-plugins" / "vsmlrt.py"):
        if candidate.is_file():
            vsmlrt = candidate
            break
    checks.append(
        Check("vsmlrt", "vs-mlrt", vsmlrt is not None, str(vsmlrt) if vsmlrt else "尚未安裝 vsmlrt.py")
    )

    # Which accelerator has to be present depends on the backend that will
    # actually be generated. Checking for TensorRT on a machine that is going
    # to emit Backend.NCNN_VK reports a perfectly good AMD tree as broken; the
    # reverse is worse -- it would call an AMD tree ready with nothing to run
    # the filter, and mpv would only say "could not init VS".
    if backend == BACKEND_NCNN:
        # Two conditions, not one. The plugin is installable; the Vulkan loader
        # is not -- it comes from the display driver. Reporting on the DLL alone
        # would call a machine with no Vulkan ready, and the filter would then
        # construct and fail with mpv saying only "could not init VS", which is
        # the exact failure this whole gate exists to prevent.
        vsncnn = root / "vs-plugins" / "vsncnn.dll"
        plugin_ok = vsncnn.is_file()
        vulkan_ok = vulkan_available()
        ncnn_ok = plugin_ok and vulkan_ok
        if ncnn_ok:
            detail = str(vsncnn)
        elif not plugin_ok:
            detail = "需要 vsncnn.dll（可自動安裝）"
        else:
            detail = "找不到 Vulkan（vulkan-1.dll）——請更新顯示卡驅動"
        checks.append(Check("ncnn", "ncnn / Vulkan", ncnn_ok, detail))
        vstrt = vsncnn if ncnn_ok else None
    else:
        vstrt = None
        for name in ("vstrt.dll", "vsmlrt.dll"):
            candidate = root / "vs-plugins" / name
            if candidate.is_file():
                vstrt = candidate
                break
        nvinfer = list((root / "vs-plugins").glob("nvinfer*.dll")) if (root / "vs-plugins").is_dir() else []
        cuda_dir = root / "vs-plugins" / "vsmlrt-cuda"
        trt_ok = vstrt is not None and (bool(nvinfer) or cuda_dir.is_dir())
        trt_detail = "TensorRT 插件就緒" if trt_ok else "需要 vstrt.dll 與 TensorRT/CUDA runtime"
        checks.append(Check("tensorrt", "TensorRT + CUDA", trt_ok, trt_detail))

    def _find_onnx(model: int) -> Path | None:
        name = rife_onnx_name(model)
        for folder in ("rife_v2", "rife"):
            for base in (root / "vs-plugins" / "models", root / "models"):
                candidate = base / folder / name
                if candidate.is_file():
                    return candidate
        return None

    onnx46 = _find_onnx(46)
    onnx425 = _find_onnx(425)
    onnx426 = _find_onnx(426)
    onnx = onnx426 or onnx425 or onnx46
    checks.append(
        Check("rife46", rife_label(46), onnx46 is not None, str(onnx46) if onnx46 else "尚未下載 rife_v4.6.onnx")
    )
    checks.append(
        Check("rife425", rife_label(425), onnx425 is not None, str(onnx425) if onnx425 else "尚未下載 rife_v4.25.onnx")
    )
    checks.append(
        Check("rife426", rife_label(426), onnx426 is not None, str(onnx426) if onnx426 else "尚未下載 rife_v4.26.onnx")
    )

    checks.append(_python_check(root))

    core_ok = all(c.ok for c in checks if c.id not in {"rife46", "rife425", "rife426"})
    ready = core_ok and (onnx46 is not None or onnx425 is not None or onnx426 is not None)
    return RuntimeStatus(
        mpv_root=str(root),
        ready=ready,
        checks=checks,
        rife_onnx=str(onnx or ""),
        vsmlrt=str(vsmlrt or ""),
        vstrt=str(vstrt or ""),
    )
