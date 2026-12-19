// Feasibility probe: DLSS Frame Generation (NGX DLSSG) applied to video.
//
// Video has no engine motion vectors and no depth, so this feeds DLSSG what
// a video can supply: per-pixel motion from NVIDIA's hardware optical flow
// (NVOF), current -> previous frame, and a constant zero depth. The camera is
// a fixed identity so all motion lives in the vector buffer.
//
// One instance owns one D3D12 device, one NVOF session and one DLSSG feature
// for one frame size. Not thread-safe: the VapourSynth wrapper serialises.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace dlssg_probe {

struct Timings {
    double uploadMs = 0;    // CPU: pack/copy into the upload heap
    double flowMs = 0;      // wall: NVOF submit -> its fence signalled
    double gpuEvalMs = 0;   // GPU timestamps: MV conversion + every DLSSG evaluate
    double readbackMs = 0;  // CPU: copy results out of the readback heap
    double totalMs = 0;     // wall: the whole interpolate() call
};

class Interpolator {
public:
    // multi is the output/input frame ratio: 2 = one generated frame per pair.
    // flipMv negates the vectors (a probe switch for the sign convention).
    Interpolator(uint32_t width, uint32_t height, uint32_t multi,
                 const std::wstring& runtimeDir, const std::wstring& logDir,
                 bool flipMv = false);
    ~Interpolator();
    Interpolator(const Interpolator&) = delete;
    Interpolator& operator=(const Interpolator&) = delete;

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t multi() const { return multi_; }
    uint32_t multiFrameCountMax() const { return mfMax_; }
    const std::string& adapterName() const { return adapter_; }

    // Feeds one real frame, tightly packed RGBA8 (width*height*4 bytes).
    // When the previous call fed the frame immediately before this one,
    // `generated` receives multi-1 frames between the two, in display order.
    // reset=true (or the first frame) starts a new sequence: nothing is
    // generated, the frame only becomes the reference for the next call.
    // Returns false and leaves `generated` empty on a reset.
    bool push(const uint8_t* rgba, bool reset,
              std::vector<std::vector<uint8_t>>& generated, Timings* t = nullptr);

private:
    struct Impl;
    Impl* impl_;
    uint32_t width_, height_, multi_;
    uint32_t mfMax_ = 0;
    std::string adapter_;
};

}  // namespace dlssg_probe
