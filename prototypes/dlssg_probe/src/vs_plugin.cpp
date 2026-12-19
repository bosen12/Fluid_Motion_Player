// VapourSynth wrapper around dlssg_core: dlssg.Interpolate(clip, multi=2, flip=0).
//
// The input must be constant-size RGB24 (convert with core.resize first, the
// way FM's RIFE path converts to RGBH). The output has multi times as many
// frames at multi times the rate; the last source frame is repeated because
// it has no successor to interpolate towards.
//
// DLSSG is temporal: it interpolates between the frame it was given before
// and the one it is given now. Requests are served in order (fmFrameState),
// so normal playback feeds every source frame exactly once. Any other access
// pattern -- a seek, a random request -- re-primes the history with a reset,
// which costs one extra evaluate and is otherwise correct.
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

struct Data {
    VSNode* node = nullptr;
    VSVideoInfo vi{};
    int inFrames = 0;
    int multi = 2;
    std::unique_ptr<dlssg_probe::Interpolator> interp;
    std::mutex lock;
    int lastFed = -1;  // source frame DLSSG holds as its history
    int cachedPair = -1;
    std::vector<std::vector<uint8_t>> cached;
    std::vector<uint8_t> scratch;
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

void planar_to_rgba(const VSFrame* f, const VSAPI* api, uint8_t* dst, int w, int h) {
    const uint8_t* p[3];
    ptrdiff_t s[3];
    for (int c = 0; c < 3; ++c) {
        p[c] = api->getReadPtr(f, c);
        s[c] = api->getStride(f, c);
    }
    for (int y = 0; y < h; ++y) {
        uint8_t* row = dst + size_t(y) * w * 4;
        const uint8_t *r = p[0] + y * s[0], *g = p[1] + y * s[1], *b = p[2] + y * s[2];
        for (int x = 0; x < w; ++x) {
            row[4 * x] = r[x];
            row[4 * x + 1] = g[x];
            row[4 * x + 2] = b[x];
            row[4 * x + 3] = 255;
        }
    }
}

void rgba_to_planar(const uint8_t* src, VSFrame* f, const VSAPI* api, int w, int h) {
    uint8_t* p[3];
    ptrdiff_t s[3];
    for (int c = 0; c < 3; ++c) {
        p[c] = api->getWritePtr(f, c);
        s[c] = api->getStride(f, c);
    }
    for (int y = 0; y < h; ++y) {
        const uint8_t* row = src + size_t(y) * w * 4;
        uint8_t *r = p[0] + y * s[0], *g = p[1] + y * s[1], *b = p[2] + y * s[2];
        for (int x = 0; x < w; ++x) {
            r[x] = row[4 * x];
            g[x] = row[4 * x + 1];
            b[x] = row[4 * x + 2];
        }
    }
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
        VSMap* props = api->getFramePropertiesRW(out);
        int err = 0;
        int64_t num = api->mapGetInt(props, "_DurationNum", 0, &err);
        int64_t den = err ? 0 : api->mapGetInt(props, "_DurationDen", 0, &err);
        if (!err && den) {
            vsh::muldivRational(&num, &den, 1, d->multi);
            api->mapSetInt(props, "_DurationNum", num, maReplace);
            api->mapSetInt(props, "_DurationDen", den, maReplace);
        }
        return out;
    }
    const VSFrame* b = api->getFrameFilter(src + 1, d->node, ctx);
    const int w = d->vi.width, h = d->vi.height;

    VSFrame* out = api->newVideoFrame(&d->vi.format, w, h, a, core);
    try {
        std::lock_guard<std::mutex> g(d->lock);
        if (d->cachedPair != src) {
            std::vector<std::vector<uint8_t>> gen;
            if (d->lastFed != src) {
                planar_to_rgba(a, api, d->scratch.data(), w, h);
                d->interp->push(d->scratch.data(), true, gen);
            }
            planar_to_rgba(b, api, d->scratch.data(), w, h);
            d->interp->push(d->scratch.data(), false, gen);
            d->lastFed = src + 1;
            d->cached.swap(gen);
            d->cachedPair = src;
        }
        rgba_to_planar(d->cached[phase - 1].data(), out, api, w, h);
    } catch (const std::exception& e) {
        api->setFilterError((std::string("dlssg: ") + e.what()).c_str(), ctx);
        api->freeFrame(out);
        out = nullptr;
    }
    api->freeFrame(a);
    api->freeFrame(b);
    if (out) {
        VSMap* props = api->getFramePropertiesRW(out);
        int err = 0;
        int64_t num = api->mapGetInt(props, "_DurationNum", 0, &err);
        int64_t den = err ? 0 : api->mapGetInt(props, "_DurationDen", 0, &err);
        if (!err && den) {
            vsh::muldivRational(&num, &den, 1, d->multi);
            api->mapSetInt(props, "_DurationNum", num, maReplace);
            api->mapSetInt(props, "_DurationDen", den, maReplace);
        }
        api->mapDeleteKey(props, "_SceneChangeNext");
        api->mapDeleteKey(props, "_SceneChangePrev");
    }
    return out;
}

void VS_CC free_filter(void* instanceData, VSCore*, const VSAPI* api) {
    auto* d = static_cast<Data*>(instanceData);
    api->freeNode(d->node);
    delete d;
}

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* api) {
    auto d = std::make_unique<Data>();
    int err = 0;
    d->node = api->mapGetNode(in, "clip", 0, nullptr);
    const VSVideoInfo* vi = api->getVideoInfo(d->node);
    d->multi = int(api->mapGetInt(in, "multi", 0, &err));
    if (err) d->multi = 2;
    const bool flip = api->mapGetInt(in, "flip", 0, &err) != 0 && !err;

    auto fail = [&](const std::string& m) {
        api->mapSetError(out, ("dlssg: " + m).c_str());
        api->freeNode(d->node);
    };
    if (!vsh::isConstantVideoFormat(vi) || vi->format.colorFamily != cfRGB || vi->format.sampleType != stInteger ||
        vi->format.bitsPerSample != 8)
        return fail("input must be constant-size RGB24");
    if (d->multi < 2 || d->multi > 6) return fail("multi must be 2..6");
    if (vi->numFrames < 1) return fail("empty clip");

    d->vi = *vi;
    d->inFrames = vi->numFrames;
    d->vi.numFrames = vi->numFrames * d->multi;
    if (vi->fpsNum > 0) vsh::muldivRational(&d->vi.fpsNum, &d->vi.fpsDen, d->multi, 1);
    d->scratch.resize(size_t(vi->width) * vi->height * 4);
    try {
        const std::wstring dir = module_dir();
        d->interp = std::make_unique<dlssg_probe::Interpolator>(uint32_t(vi->width), uint32_t(vi->height),
                                                                uint32_t(d->multi), dir, dir, flip);
    } catch (const std::exception& e) {
        return fail(e.what());
    }
    VSFilterDependency deps[] = {{d->node, rpGeneral}};
    Data* raw = d.release();
    api->createVideoFilter(out, "Interpolate", &raw->vi, get_frame, free_filter, fmFrameState, deps, 1, raw, core);
}

}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* vspapi) {
    vspapi->configPlugin("com.fluidmotion.dlssg", "dlssg", "DLSS Frame Generation for video (probe)",
                         VS_MAKE_VERSION(0, 1), VAPOURSYNTH_API_VERSION, 0, plugin);
    vspapi->registerFunction("Interpolate", "clip:vnode;multi:int:opt;flip:int:opt;", "clip:vnode;", create,
                             nullptr, plugin);
}
