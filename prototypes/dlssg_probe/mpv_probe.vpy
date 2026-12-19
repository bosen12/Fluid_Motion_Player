# Integration test: mpv --no-config --vf=vapoursynth=mpv_probe.vpy in.mkv
import os
import vapoursynth as vs

core = vs.core
# mpv runs this with exec(), so there is no __file__ to resolve against:
# point DLSSG_PLUGIN at build\Release\dlssg.dll (nvngx_dlssg.dll must sit beside it).
core.std.LoadPlugin(os.environ["DLSSG_PLUGIN"])

multi = int(os.environ.get("DLSSG_MULTI", "2"))
clip = video_in  # noqa: F821  (provided by mpv's vapoursynth filter)
# Scene detection the way FM's generated script does it: on luma, then copied
# onto the RGB clip so the interpolator sees _SceneChangePrev/Next.
sc = core.std.ShufflePlanes(clip, planes=0, colorfamily=vs.GRAY).misc.SCDetect(0.15)
clip = core.resize.Bicubic(clip, format=vs.RGB24, matrix_in_s="709", range_in_s="limited", range_s="full")
if os.environ.get("DLSSG_SCDETECT", "1") == "1":
    clip = clip.std.CopyFrameProps(sc, ["_SceneChangePrev", "_SceneChangeNext"])
if os.environ.get("DLSSG_BYPASS") != "1":
    clip = core.dlssg.Interpolate(clip, multi=multi)
clip = core.resize.Bicubic(clip, format=vs.YUV420P8, matrix_s="709", range_in_s="full", range_s="limited")
clip.set_output()
