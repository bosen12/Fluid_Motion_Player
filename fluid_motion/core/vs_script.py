from __future__ import annotations

import os
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from fluid_motion.core import gpu
from fluid_motion.core.gpu import flicker_risk


RIFE_46 = 46
RIFE_425 = 425
RIFE_426 = 426
# Past this RIFE cannot keep up in real time anyway, and every distinct multi
# compiles and caches its own TensorRT engine. Without a cap, a 12fps clip on
# the 144 profile asks for 12x and a 240Hz panel on "display" asks for 10x.
MAX_MULTI = 8


def rife_onnx_name(model: int) -> str:
    text = str(int(model))
    major = int(text[0])
    tail = text[1:]
    suffix = ""
    if len(text) >= 4 and text[-1] in "12":
        suffix = "_lite" if text[-1] == "1" else "_heavy"
        tail = text[1:-1]
    minor = int(tail) if tail else 0
    return f"rife_v{major}.{minor}{suffix}.onnx"


def rife_label(model: int) -> str:
    name = rife_onnx_name(model).removeprefix("rife_").removesuffix(".onnx")
    return "RIFE " + name.replace("v", "").replace("_", " ")


def rife_modulus(model: int) -> int:
    """vsmlrt RIFE spatial alignment for impl 1.

    4.25 lite downsamples two extra octaves (128). 4.26 and the 4.25/4.26
    heavy variants need 64. Everything else, including 4.6 and 4.25, is 32.
    Impl 2 pads inside the ONNX; this value is still written into the script
    so the v1 fallback is not stuck on a hardcoded 32.
    """
    text = str(int(model))
    major = int(text[0])
    tail = text[1:]
    kind = ""
    if len(text) >= 4 and text[-1] in "12":
        kind = "lite" if text[-1] == "1" else "heavy"
        tail = text[1:-1]
    minor = int(tail) if tail else 0
    if (major, minor) >= (4, 26):
        return 64
    if (major, minor) == (4, 25) and kind == "lite":
        return 128
    if (major, minor) == (4, 25) and kind == "heavy":
        return 64
    return 32


# Inference backends this can generate. TRT is the only one that has ever run
# on hardware available to this project; NCNN is Vulkan-based and therefore the
# cross-vendor one -- see the warning in render_vpy.
BACKEND_TRT = "trt"
BACKEND_NCNN = "ncnn"
# Not RIFE at all: NVIDIA's DLSS Frame Generation, through the dlssg
# VapourSynth plugin built from native/dlssg. Only ever chosen explicitly --
# see resolve_backend -- and native/dlssg/REPORT.md for what was measured.
BACKEND_DLSSG = "dlssg"

# What the user-facing setting may hold. "auto" resolves against the adapters
# actually present; "nvidia" and "amd" override a machine where that answer is
# wrong; "dlssg" opts in to DLSS Frame Generation.
BACKEND_SETTINGS = ("auto", "nvidia", "amd", "dlssg")

# Where the dlssg plugin and NVIDIA's runtime live under a player's mpv root.
# A subfolder on purpose: VapourSynth autoloads every DLL directly in
# vs-plugins, and nvngx_dlssg.dll is not a plugin. The plugin hands NGX its
# own directory as the search path, so the two have to sit together.
DLSSG_DIR = ("vs-plugins", "dlssg")
DLSSG_PLUGIN = "dlssg.dll"
DLSSG_RUNTIME = "nvngx_dlssg.dll"


def backend_label(backend: str) -> str:
    """What to call the backend anywhere a person reads it.

    The generated .vpy header and mpv's OSD line both say this; app.js's
    backendName() is the same wording on the web side. One helper because the
    OSD line was left hardcoded to "TensorRT" when the ncnn path went in, so
    an AMD machine was told it was running a backend it does not have.
    """
    if backend == BACKEND_DLSSG:
        return "DLSS Frame Generation"
    return "ncnn / Vulkan" if backend == BACKEND_NCNN else "TensorRT"


@dataclass
class RifeParams:
    model: int = RIFE_426
    scene_threshold: float = 0.10
    trt_streams: int = 1
    fp16: bool = True
    cuda_graph: bool = False
    profile: str = "2x"
    engine_folder: str = ""
    mpv_root: str = ""
    cache_size_mb: int = 8192
    gpu_name: str = ""
    force_accel: bool = False
    # Already resolved by the caller (see resolve_backend); this dataclass stays
    # pure so the script it renders is a function of its fields alone. Defaults
    # to TRT so every existing construction keeps rendering what it did.
    backend: str = BACKEND_TRT


def parse_fps(value: Any) -> Fraction | None:
    if value is None:
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, (int, float)):
        if value <= 0:
            return None
        return Fraction(value).limit_denominator(1001)
    text = str(value).strip()
    if not text or text in {"nan", "unavailable"}:
        return None
    if "/" in text:
        num, den = text.split("/", 1)
        try:
            frac = Fraction(int(num), int(den))
        except (ValueError, ZeroDivisionError):
            return None
        return frac if frac > 0 else None
    try:
        frac = Fraction(text).limit_denominator(1001)
    except (ValueError, ZeroDivisionError):
        return None
    return frac if frac > 0 else None


def target_multi(profile: str, source_fps: Fraction | None, display_fps: float | None) -> tuple[int, bool]:
    """Return (multi, video_player).

    vsmlrt's RIFE call only produces extra frames for an integer multi — a
    Fraction (e.g. 2.5) is accepted without error but silently generates no
    speedup at all — so any target is always rounded to the nearest usable
    integer instead of passed through as-is.
    """
    if profile == "4x":
        return 4, False
    if profile == "3x":
        return 3, False
    if profile == "2x":
        return 2, False
    if profile == "display":
        target = display_fps or 120.0
    else:
        try:
            target = float(profile)
        except ValueError:
            return 2, False
    src = source_fps or Fraction(24000, 1001)
    if src <= 0:
        return 2, False
    # Round to the nearest achievable integer. If that's 1x, the source is
    # already close enough to the target that there's nothing to gain.
    snapped = round(float(target) / float(src))
    if snapped <= 1:
        return 1, False
    return min(snapped, MAX_MULTI), False


def _py_multi(multi: int | Fraction) -> str:
    if isinstance(multi, Fraction):
        return f"Fraction({multi.numerator}, {multi.denominator})"
    return str(int(multi))


def effective_backend(
    gpu_name: str,
    *,
    trt_streams: int,
    cuda_graph: bool,
    force_accel: bool,
) -> tuple[int, bool, bool]:
    """Streams, CUDA-graph flag, and safe_mode after the RTX 50 flicker gate."""
    risky = flicker_risk(gpu_name)
    safe_mode = risky and not force_accel
    streams = 1 if safe_mode else max(1, int(trt_streams))
    graph = False if safe_mode else bool(cuda_graph)
    return streams, graph, safe_mode


def resolve_backend(setting: str, vendors: set[str] | frozenset[str]) -> str:
    """Which backend to generate, given the setting and the adapters present.

    NVIDIA wins a tie on purpose. Mixed machines are ordinary -- a laptop or a
    Ryzen desktop reports its iGPU alongside the discrete card -- and TensorRT
    is the path with real measurements behind it, so a dual-vendor box keeps
    doing exactly what it does today.

    An empty `vendors` means detection failed, not that there is no GPU. That
    also resolves to TensorRT: it is what shipped, so a failed probe cannot
    move a working machine onto an untested path.
    """
    if setting == "dlssg":
        # Explicit only, so "auto" keeps meaning exactly what it did: a
        # machine that works today is never moved onto this path by a
        # detection result. It is NVIDIA-only (RTX 40 and later); diagnose()
        # reports a machine where it cannot run rather than this guessing.
        return BACKEND_DLSSG
    if setting == "nvidia":
        return BACKEND_TRT
    if setting == "amd":
        return BACKEND_NCNN
    if gpu.NVIDIA in vendors:
        return BACKEND_TRT
    if gpu.AMD in vendors:
        return BACKEND_NCNN
    return BACKEND_TRT


# Spliced into the TensorRT script right after `from vsmlrt import ...`.
#
# vsmlrt gives every engine its own timing cache, named after the engine
# (`--timingCacheFile=<engine>.cache`), and the engine name includes the
# resolution. So every new resolution re-times every tactic from nothing,
# although the layers are the same network at a different size. Measured on
# an RTX 5070 Ti / TensorRT 10.16, RIFE 4.26, builder level 3: a cold 720p
# build took 40.9 s; the same build with the 1080p cache copied into place
# first took 21.2 s, and the engine ran at the same speed (426.1 vs 425.0 fps,
# three interleaved rounds each). trtexec writes the merged cache back, so
# seeding from the newest cache accumulates across resolutions.
#
# Rejected for the same goal, measured in the same session: builder level 1
# builds 1080p in 15 s instead of 40-46 s but runs 4.5% slower at 1080p and
# 6.3% slower at 4K (48.3 fps against the 47.95 a 23.976 fps 4K source needs
# at 2x -- no headroom left before mpv's own decode). Level 2 saved 1-6 s and
# would have invalidated every cached engine, the level being part of the
# name. max_tactics is not part of the engine name at all, so a cheaper engine
# would silently replace the normal one under the same file.
#
# Seeding never changes which engine file is used or what goes into it
# beyond tactic timings, and trtexec ignores an unreadable cache (a random
# file and a truncated one both measured as a normal cold build). A seed that
# makes the build *fail* anyway -- say a well-formed cache from another
# TensorRT version -- is removed and the build retried once without it.
# mpv re-runs this script on every seek; with the engine already built, the
# wrapper only adds two stat calls.
#
# ★ The script runs many times in ONE interpreter. mpv re-evaluates it on
# every seek and filter re-init, vsmlrt stays imported in sys.modules, and the
# previous run's globals are torn down. 1.6.13 installed its wrapper on the
# vsmlrt module and left it there; the next run wrapped the wrapper, and the
# old one looked its names up in a namespace that no longer existed --
# NameError, "could not init VS", interpolation off. Every test then ran the
# script once per process, the one shape that cannot show it. So now:
#   - the module is patched only for the duration of the RIFE() call and
#     restored in a finally, so nothing outlives the run;
#   - the wrapper reads nothing from the script's globals -- everything it
#     needs is bound into closures when it is built;
#   - a player that already ran 1.6.13 still carries the dead wrapper on its
#     vsmlrt module, so the genuine get_engine_path is reloaded from vsmlrt.py
#     whenever the module's one was not defined in that file.
_TRT_TIMING_CACHE_SEED = r'''
def _fm_seeded_rife(rife, engine_dir):
    import copy
    import importlib.util
    import os
    import shutil
    import vsmlrt

    engine_dir = os.path.normcase(os.path.abspath(engine_dir))

    def genuine_get_engine_path():
        fn = vsmlrt.get_engine_path
        code = getattr(fn, "__code__", None)
        if code is not None and os.path.normcase(code.co_filename) == os.path.normcase(vsmlrt.__file__):
            return fn
        spec = importlib.util.spec_from_file_location("_fm_vsmlrt_pristine", vsmlrt.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
        vsmlrt.get_engine_path = fresh.get_engine_path
        return fresh.get_engine_path

    def call(*args, **kwargs):
        genuine = genuine_get_engine_path()
        seeded = []

        def seeding(*a, **k):
            path = genuine(*a, **k)
            try:
                folder = os.path.dirname(path)
                cache = path + ".cache"
                built = os.path.isfile(path) and os.path.getsize(path) >= 1024
                if (not built and not os.path.exists(cache)
                        and os.path.normcase(os.path.abspath(folder)) == engine_dir):
                    seeds = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".engine.cache")]
                    seeds = [s for s in seeds if os.path.getsize(s) > 0]
                    if seeds:
                        shutil.copyfile(max(seeds, key=os.path.getmtime), cache)
                        seeded.append(cache)
            except OSError:
                pass
            return path

        def attempt(get_engine_path):
            vsmlrt.get_engine_path = get_engine_path
            try:
                return rife(*args, **kwargs)
            finally:
                vsmlrt.get_engine_path = genuine

        # RIFE() mutates the backend it is given (force_fp16, custom_args), so
        # the retry gets an untouched copy. Only the backend: the clip is a
        # VideoNode, which cannot be copied at all.
        pristine = copy.deepcopy(kwargs.get("backend"))
        try:
            return attempt(seeding)
        except Exception:
            undone = False
            for cache in seeded:
                try:
                    os.remove(cache)
                    undone = True
                except OSError:
                    pass
            if not undone:
                raise
            if pristine is not None:
                kwargs["backend"] = pristine
            return attempt(genuine)

    return call


RIFE = _fm_seeded_rife(RIFE, r"__ENGINE_DIR__")
'''


def _render_dlssg(params: RifeParams, multi: int, mpv_root: str) -> str:
    """The DLSS Frame Generation script.

    Same frame of reference as the RIFE script below -- video_in, the colour
    matrix guess, scene detection on luma copied onto the converted clip, the
    Trim around mpv's fake length, AssumeFPS, YUV420P10 back to mpv -- so the
    two differ only where the interpolators do:

    - RGB24, not RGBH: DLSSG's backbuffer is 8-bit RGBA.
    - No vsmlrt, no engine folder, no CUDA-graph gate: nothing is compiled
      ahead of time and there are no CUDA graphs to turn off.
    - The plugin caps multi at what this GPU's DLSSG allows (RTX 40: 2x,
      RTX 50: up to 6x), so the output rate is read back from the clip's
      length rather than assumed from MULTI.
    - Scene cuts matter more than for RIFE: DLSSG does not detect one and
      produced a frame matching neither side of a hard cut (11 dB against
      both). The plugin repeats the earlier frame where SCDetect flags one.
    - VapourSynth's thread count is left alone. The plugin serialises itself
      (fmFrameState) and any request order is correct; the resizes around it
      are what gains from threads, and at 4K they are the larger cost.
    """
    gpu_note = params.gpu_name or "unknown"
    sub = "/".join(DLSSG_DIR)
    return f'''# Fluid Motion — {backend_label(BACKEND_DLSSG)} (generated, do not edit)
# GPU: {gpu_note}
import os
from fractions import Fraction

import vapoursynth as vs
from vapoursynth import core

MPV_ROOT = r"{mpv_root}"
DLSSG_PLUGIN = os.path.join(MPV_ROOT, "{sub}", "{DLSSG_PLUGIN}")
if not hasattr(core, "dlssg"):
    core.std.LoadPlugin(DLSSG_PLUGIN)

core.max_cache_size = {int(params.cache_size_mb)}

SC_THRESHOLD = {float(params.scene_threshold):.4f}
MULTI = {int(multi)}

if "video_in" not in globals():
    raise RuntimeError("Fluid Motion expects mpv video_in")

clip = video_in
fps = Fraction(container_fps).limit_denominator(1000)

is_hd = clip.width > 1024 or clip.height >= 600
est_matrix = 1 if is_hd else 5
clip = core.std.SetFrameProps(clip, _Matrix=est_matrix)

if clip.format.color_family in (vs.YUV, vs.GRAY):
    sc_clip = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)
else:
    sc_clip = core.resize.Bilinear(clip, format=vs.GRAY8, matrix=est_matrix)
sc_clip = sc_clip.misc.SCDetect(SC_THRESHOLD)

if clip.format.color_family != vs.RGB:
    clip = core.resize.Bicubic(clip, format=vs.RGB24, matrix_in=est_matrix)
else:
    clip = core.resize.Bicubic(clip, format=vs.RGB24)

# mpv video_in reports a fake huge length; Trim so the plugin can address n / n+1.
MAX_LEN = 2000000
if clip.num_frames <= 0 or clip.num_frames > MAX_LEN:
    clip = clip.std.Trim(length=MAX_LEN)
    sc_clip = sc_clip.std.Trim(length=MAX_LEN)

clip = clip.std.CopyFrameProps(sc_clip, ["_SceneChangePrev", "_SceneChangeNext"])

applied = 1
if MULTI >= 2:
    src_frames = clip.num_frames
    clip = core.dlssg.Interpolate(clip, multi=MULTI)
    applied = clip.num_frames // src_frames

_out_fps = (fps if fps > 0 else Fraction(24000, 1001)) * applied
clip = core.std.AssumeFPS(clip, fpsnum=_out_fps.numerator, fpsden=_out_fps.denominator)
clip = core.resize.Bicubic(clip, format=vs.YUV420P10, matrix=est_matrix)
clip.set_output()
'''


def render_vpy(params: RifeParams, source_fps: Fraction | None = None, display_fps: float | None = None) -> str:
    multi, _video_player = target_multi(params.profile, source_fps, display_fps)
    engine = Path(params.engine_folder).as_posix() if params.engine_folder else ""
    # Same normalisation, for the same reason plus one more: this goes into a
    # raw string literal, and a raw literal cannot end in a backslash. A player
    # whose config-dir is a drive root reports "D:\\", which produced
    # MPV_ROOT = r"D:\" -- a SyntaxError that mpv reports only as
    # "could not init VS", with interpolation silently never loading.
    mpv_root = Path(params.mpv_root).as_posix() if params.mpv_root else ""
    if params.backend == BACKEND_DLSSG:
        return _render_dlssg(params, int(multi), mpv_root)
    engine_arg = f',\n        engine_folder=r"{engine}"' if engine else ""
    # CUDA graphs + parallel streams tile-flicker on RTX 50 (Blackwell); unknown
    # GPUs fail toward the same safe path instead of assuming they're fine.
    # force_accel is a user-requested escape hatch to test past that gate.
    streams, cuda_graph, safe_mode = effective_backend(
        params.gpu_name,
        trt_streams=params.trt_streams,
        cuda_graph=params.cuda_graph,
        force_accel=params.force_accel,
    )
    risky = flicker_risk(params.gpu_name)
    gpu_note = params.gpu_name or "unknown"
    if safe_mode:
        mode_note = "safe mode (no CUDA graph / single stream)"
    elif risky:
        mode_note = "accelerated mode — user override of flicker-risk GPU, may tile-flicker"
    else:
        mode_note = "accelerated mode"

    if params.backend == BACKEND_NCNN:
        # ncnn over Vulkan: the cross-vendor path, used for AMD. Everything
        # TensorRT-specific is deliberately absent rather than translated --
        # engine_folder has no meaning without an ahead-of-time engine build,
        # and the CUDA-graph flicker gate above is about a CUDA feature ncnn
        # does not have, so neither belongs here.
        #
        # num_streams is pinned to 1 instead of following trt_streams: it is a
        # real tuning knob, but tuning it needs a measurement nobody with this
        # code has been able to take, and one stream is the safe end of it.
        label = backend_label(params.backend)
        mode_note = "cross-vendor backend — untested on AMD hardware"
        accel_consts = (
            f"NCNN_FP16 = {bool(params.fp16)}\n"
            f"NCNN_STREAMS = 1"
        )
        backend_block = """    backend=Backend.NCNN_VK(
        fp16=NCNN_FP16,
        num_streams=NCNN_STREAMS,
        output_format=1,
    ),"""
        seed_block = ""  # ncnn builds no engine and has no timing cache
    else:
        label = backend_label(params.backend)
        accel_consts = (
            f"TRT_FP16 = {bool(params.fp16)}\n"
            f"TRT_STREAMS = {int(streams)}\n"
            f"TRT_CUDA_GRAPH = {bool(cuda_graph)}"
        )
        backend_block = f"""    backend=Backend.TRT(
        fp16=TRT_FP16,
        force_fp16=True,
        tf32=True,
        use_cuda_graph=TRT_CUDA_GRAPH,
        static_shape=True,
        num_streams=TRT_STREAMS,
        use_jit_convolutions=False,
        tiling_optimization_level=0,
        output_format=1{engine_arg},
    ),"""
        seed_block = _TRT_TIMING_CACHE_SEED.replace("__ENGINE_DIR__", engine) if engine else ""

    return f'''# Fluid Motion — RIFE {label} (generated, do not edit)
# GPU: {gpu_note} — {mode_note}
import os
import sys
from fractions import Fraction

import vapoursynth as vs
from vapoursynth import core

MPV_ROOT = r"{mpv_root}"
if MPV_ROOT:
    sys.path.insert(0, MPV_ROOT)
    sys.path.insert(0, os.path.join(MPV_ROOT, "vs-plugins"))
    _cuda = os.path.join(MPV_ROOT, "vs-plugins", "vsmlrt-cuda")
    if os.path.isdir(_cuda):
        os.environ["PATH"] = _cuda + os.pathsep + os.environ.get("PATH", "")

from vsmlrt import RIFE, Backend
{seed_block}
# RIFE is temporal. Default VS thread count races get_frame and shreds the picture.
core.num_threads = 1
core.max_cache_size = {int(params.cache_size_mb)}

SC_THRESHOLD = {float(params.scene_threshold):.4f}
RIFE_MODEL = {int(params.model)}
RIFE_ONNX = "{rife_onnx_name(params.model)}"
RIFE_FORMAT = vs.RGBH
{accel_consts}
MOD = {rife_modulus(params.model)}
MULTI = {_py_multi(multi)}

if "video_in" not in globals():
    raise RuntimeError("Fluid Motion expects mpv video_in")

clip = video_in
fps = Fraction(container_fps).limit_denominator(1000)

is_hd = clip.width > 1024 or clip.height >= 600
est_matrix = 1 if is_hd else 5
clip = core.std.SetFrameProps(clip, _Matrix=est_matrix)

if clip.format.color_family in (vs.YUV, vs.GRAY):
    sc_clip = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY)
else:
    sc_clip = core.resize.Bilinear(clip, format=vs.GRAY8, matrix=est_matrix)
sc_clip = sc_clip.misc.SCDetect(SC_THRESHOLD)

if clip.format.color_family != vs.RGB:
    clip = core.resize.Bicubic(clip, format=RIFE_FORMAT, matrix_in=est_matrix)
else:
    clip = core.resize.Bicubic(clip, format=RIFE_FORMAT)

# mpv video_in reports a fake huge length; Trim so RIFE can shift n / n+1.
MAX_LEN = 2000000
if clip.num_frames <= 0 or clip.num_frames > MAX_LEN:
    clip = clip.std.Trim(length=MAX_LEN)
    sc_clip = sc_clip.std.Trim(length=MAX_LEN)

clip = clip.std.CopyFrameProps(sc_clip, ["_SceneChangePrev", "_SceneChangeNext"])

models_root = os.path.join(MPV_ROOT, "vs-plugins", "models") if MPV_ROOT else ""
v2 = os.path.join(models_root, "rife_v2", RIFE_ONNX)
impl = 2 if os.path.isfile(v2) else 1

# Implementation 2 pads internally (SVP path). v1 needs the model's vsmlrt
# modulus with black borders — extra Stack/Flip padding caused a flashing lattice.
pad_w = pad_h = 0
if impl == 1:
    pad_w = (-clip.width) % MOD
    pad_h = (-clip.height) % MOD
    if pad_w or pad_h:
        clip = core.std.AddBorders(clip, right=pad_w, bottom=pad_h)

clip = RIFE(
    clip,
    multi=MULTI,
    model=RIFE_MODEL,
    _implementation=impl,
{backend_block}
)

if pad_w or pad_h:
    clip = core.std.Crop(clip, right=pad_w, bottom=pad_h)

_out_fps = (fps if fps > 0 else Fraction(24000, 1001)) * MULTI
clip = core.std.AssumeFPS(clip, fpsnum=_out_fps.numerator, fpsden=_out_fps.denominator)
clip = core.resize.Bicubic(clip, format=vs.YUV420P10, matrix=est_matrix)
clip.set_output()
'''


def write_vpy(path: Path, params: RifeParams, source_fps: Fraction | None = None, display_fps: float | None = None) -> Path:
    """Write the script, atomically.

    Of everything this app writes, this is the file most likely to be read
    while it is being written: mpv reloads the .vpy on *every seek*, and
    apply() rewrites it on every settings change. An in-place write leaves a
    window where mpv reads a truncated script, and all mpv says for that is
    "could not init VS" -- interpolation simply stops, with nothing pointing
    at the cause. Same reasoning as the resume.json and download fixes, on the
    file with by far the highest read frequency.

    The temp file is a sibling so os.replace stays on one filesystem, and it
    carries the pid so two processes cannot collide on it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(render_vpy(params, source_fps, display_fps), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return path
