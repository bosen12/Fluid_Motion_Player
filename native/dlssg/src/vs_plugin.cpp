// VapourSynth wrapper around dlssg_core: dlssg.Interpolate(clip, multi=2).
// multi is capped at the GPU's DLSSG limit; output length / input length
// is the ratio that actually applies.
//
// The input must be constant-size RGB24 (convert with core.resize first, the
// way FM's RIFE path converts to RGBH). The output has multi times as many
// frames at multi times the rate; the last source frame is repeated because
// it has no successor to interpolate towards.
//
// DLSSG is temporal: it interpolates between the frame it was given before
// and the one it is given now. Requests are served in order (fmFrameState),
// so normal playback feeds every source frame exactly once and computes each
// pair's generated frames together, straight into VapourSynth frames that are
// cached until the next pair. Any other access pattern -- a seek, a random
// request -- re-primes the history with a reset, which costs one extra
// evaluate and is otherwise correct.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "VSHelper4.h"
#include "VapourSynth4.h"
#include "dlssg_core.h"

namespace {

// One idle interpolator survives a filter's destruction, for the next one.
//
// mpv rebuilds the VapourSynth filter on every seek: the script runs again
// and this plugin's filter is freed and created anew. Creating an
// Interpolator -- D3D12 device, NGX init, DLSSG feature -- measured 0.88-1.10
// s, and mpv's core is blocked for all of it: in a full-FM run every seek was
// followed by an audio underrun (24 underruns, 10 A/V desyncs over 10 seeks
// and one start; RIFE in the same test: 0). Kept here instead, the rebuild
// only re-primes DLSSG's history with a reset.
//
// Only one is kept, for the size and multi it was made for; another size
// frees it first so VRAM does not grow with every resolution played. The
// module pins itself so VapourSynth tearing a core down cannot unload it, and
// the pool is never destroyed: at process exit the OS reclaims it, rather
// than NGX being shut down from a DLL detach.
struct Pool {
    std::mutex lock;
    std::unique_ptr<dlssg_probe::Interpolator> idle;
    int idleAsked = 0;  // the multi it was requested with (multi() may be lower)
};

Pool& pool() {
    static Pool* p = new Pool;
    return *p;
}

void pin_module() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_PIN,
                       reinterpret_cast<LPCWSTR>(&pin_module), &self);
}

std::unique_ptr<dlssg_probe::Interpolator> acquire(int w, int h, int multi, const std::wstring& dir) {
    {
        std::lock_guard<std::mutex> g(pool().lock);
        auto& idle = pool().idle;
        if (idle && int(idle->width()) == w && int(idle->height()) == h && pool().idleAsked == multi)
            return std::move(idle);
        idle.reset();
    }
    return std::make_unique<dlssg_probe::Interpolator>(uint32_t(w), uint32_t(h), uint32_t(multi), dir, dir);
}

void release(std::unique_ptr<dlssg_probe::Interpolator> interp, int asked) {
    std::lock_guard<std::mutex> g(pool().lock);
    pool().idle = std::move(interp);
    pool().idleAsked = asked;
}

struct Data {
    VSNode* node = nullptr;
    VSVideoInfo vi{};
    int inFrames = 0;
    int multi = 2;
    int asked = 2;
    std::unique_ptr<dlssg_probe::Interpolator> interp;
    std::mutex lock;
    int lastFed = -1;  // source frame DLSSG holds as its history
    int cachedPair = -1;
    std::vector<VSFrame*> cached;  // owned; the generated frames of cachedPair
};

std::wstring module_dir() {
    HMODULE self = nullptr;
    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                       reinterpret_cast<LPCWSTR>(&module_dir), &self);
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(self, buf, MAX_PATH);
    std::wstring p(buf);
    return p.substr(0, p.find_last_of(L"\\/"));
}

dlssg_probe::Planes planes_of(const VSFrame* f, const VSAPI* api) {
    dlssg_probe::Planes p{};
    for (int c = 0; c < 3; ++c) {
        p.data[c] = api->getReadPtr(f, c);
        p.stride[c] = api->getStride(f, c);
    }
    return p;
}

// Each output frame lasts 1/multi of the source frame it came from.
void scale_duration(VSFrame* f, int multi, const VSAPI* api) {
    VSMap* props = api->getFramePropertiesRW(f);
    int err = 0;
    int64_t num = api->mapGetInt(props, "_DurationNum", 0, &err);
    int64_t den = err ? 0 : api->mapGetInt(props, "_DurationDen", 0, &err);
    if (!err && den) {
        vsh::muldivRational(&num, &den, 1, multi);
        api->mapSetInt(props, "_DurationNum", num, maReplace);
        api->mapSetInt(props, "_DurationDen", den, maReplace);
    }
}

void drop_cache(Data* d, const VSAPI* api) {
    for (VSFrame* f : d->cached) api->freeFrame(f);
    d->cached.clear();
    d->cachedPair = -1;
}

const VSFrame* VS_CC get_frame(int n, int reason, void* instanceData, void**, VSFrameContext* ctx, VSCore* core,
                               const VSAPI* api) {
    auto* d = static_cast<Data*>(instanceData);
    const int src = n / d->multi, phase = n % d->multi;
    const bool interpolate = phase != 0 && src + 1 < d->inFrames;

    if (reason == arInitial) {
        api->requestFrameFilter(src, d->node, ctx);
        if (interpolate) api->requestFrameFilter(src + 1, d->node, ctx);
        return nullptr;
    }
    if (reason != arAllFramesReady) return nullptr;

    const VSFrame* a = api->getFrameFilter(src, d->node, ctx);
    if (!interpolate) {
        VSFrame* out = api->copyFrame(a, core);
        api->freeFrame(a);
        scale_duration(out, d->multi, api);
        return out;
    }
    const VSFrame* b = api->getFrameFilter(src + 1, d->node, ctx);
    const int w = d->vi.width, h = d->vi.height;

    // A hard cut between the pair. DLSSG does not detect one: measured on a
    // cut between two unrelated pans, the generated frame scored 11.5 / 11.0
    // dB against the frames either side and 19.8 dB against their 50/50 mix
    // -- neither picture, nor a fade. So a cut flagged upstream (misc.SCDetect
    // sets these, as FM's RIFE path already relies on) repeats the earlier
    // frame, and the next pair re-primes DLSSG with a reset on its own
    // because the history no longer matches.
    {
        int e1 = 0, e2 = 0;
        const bool cut = api->mapGetInt(api->getFramePropertiesRO(a), "_SceneChangeNext", 0, &e1) == 1 ||
                         api->mapGetInt(api->getFramePropertiesRO(b), "_SceneChangePrev", 0, &e2) == 1;
        if (cut) {
            VSFrame* out = api->copyFrame(a, core);
            api->freeFrame(a);
            api->freeFrame(b);
            scale_duration(out, d->multi, api);
            return out;
        }
    }
    const VSFrame* result = nullptr;
    try {
        std::lock_guard<std::mutex> g(d->lock);
        if (d->cachedPair != src) {
            drop_cache(d, api);
            std::vector<VSFrame*> frames(size_t(d->multi - 1));
            for (auto& f : frames) f = api->newVideoFrame(&d->vi.format, w, h, a, core);
            const dlssg_probe::Sink sink = [&](uint32_t gen, int plane, const uint8_t* rows, size_t pitch) {
                vsh::bitblt(api->getWritePtr(frames[gen], plane), api->getStride(frames[gen], plane), rows,
                            ptrdiff_t(pitch), size_t(w), size_t(h));
            };
            try {
                if (d->lastFed != src) d->interp->push(planes_of(a, api), true, sink);
                d->interp->push(planes_of(b, api), false, sink);
            } catch (...) {
                for (VSFrame* f : frames) api->freeFrame(f);
                d->lastFed = -1;
                throw;
            }
            d->lastFed = src + 1;
            for (VSFrame* f : frames) {
                scale_duration(f, d->multi, api);
                VSMap* props = api->getFramePropertiesRW(f);
                api->mapDeleteKey(props, "_SceneChangeNext");
                api->mapDeleteKey(props, "_SceneChangePrev");
            }
            d->cached = std::move(frames);
            d->cachedPair = src;
        }
        result = api->addFrameRef(d->cached[size_t(phase - 1)]);
    } catch (const std::exception& e) {
        api->setFilterError((std::string("dlssg: ") + e.what()).c_str(), ctx);
    }
    api->freeFrame(a);
    api->freeFrame(b);
    return result;
}

void VS_CC free_filter(void* instanceData, VSCore*, const VSAPI* api) {
    auto* d = static_cast<Data*>(instanceData);
    drop_cache(d, api);
    api->freeNode(d->node);
    if (d->interp) release(std::move(d->interp), d->asked);
    delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* api) {
    auto d = std::make_unique<Data>();
    int err = 0;
    d->node = api->mapGetNode(in, "clip", 0, nullptr);
    const VSVideoInfo* vi = api->getVideoInfo(d->node);
    d->multi = int(api->mapGetInt(in, "multi", 0, &err));
    if (err) d->multi = 2;

    auto fail = [&](const std::string& m) {
        api->mapSetError(out, ("dlssg: " + m).c_str());
        api->freeNode(d->node);
    };
    if (!vsh::isConstantVideoFormat(vi) || vi->format.colorFamily != cfRGB || vi->format.sampleType != stInteger ||
        vi->format.bitsPerSample != 8)
        return fail("input must be constant-size RGB24");
    if (d->multi < 2 || d->multi > 6) return fail("multi must be 2..6");
    if (vi->numFrames < 1) return fail("empty clip");

    d->asked = d->multi;
    try {
        d->interp = acquire(vi->width, vi->height, d->multi, module_dir());
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    // The GPU may allow less than was asked (RTX 40: 2x). The output length
    // says which applies, so a script can read the ratio back.
    d->multi = int(d->interp->multi());
    d->vi = *vi;
    d->inFrames = vi->numFrames;
    d->vi.numFrames = vi->numFrames * d->multi;
    if (vi->fpsNum > 0) vsh::muldivRational(&d->vi.fpsNum, &d->vi.fpsDen, d->multi, 1);
    VSFilterDependency deps[] = {{d->node, rpGeneral}};
    Data* raw = d.release();
    api->createVideoFilter(out, "Interpolate", &raw->vi, get_frame, free_filter, fmFrameState, deps, 1, raw, core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
    pin_module();
    vspapi->configPlugin("com.fluidmotion.dlssg", "dlssg", "DLSS Frame Generation for video (probe)",
                         VS_MAKE_VERSION(0, 2), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("Interpolate", "clip:vnode;multi:int:opt;", "clip:vnode;", create, nullptr, plugin);
}
