// Feasibility probe: DLSS Frame Generation (NGX DLSSG) applied to video.
//
// Video has no engine motion vectors and no depth. DLSSG is fed zero vectors
// and a constant zero depth under a still camera. That is not a shortcut: on
// DLSSG 310.9.16 the output was measured to be the same whether the vectors
// were zero, correct hardware optical flow (NVOF, verified at 16.00 px on a
// known pan), 50x too large or reversed -- PSNR 40.36-40.43 dB in every case.
// The runtime estimates motion from the frames itself. The NVOF pass cost
// 1.8-2.5 ms per pair and made the process crash on exit inside the driver,
// so it was removed (commit 18244e6 has it).
//
// Frames move as three 8-bit planes (R, G, B), the layout VapourSynth's
// RGB24 uses. Packing them into the RGBA backbuffer and unpacking the
// generated frames happens in compute shaders: done on the CPU it was 15 of
// the 18 ms a 4K pair cost.
//
// One instance owns one D3D12 device and one DLSSG feature for one frame
// size. Not thread-safe: the VapourSynth wrapper serialises.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace dlssg_probe {

struct Timings {
    double uploadMs = 0;    // CPU: plane rows into the upload heap
    double gpuMs = 0;       // GPU timestamps: pack + every DLSSG evaluate + unpack
    double readbackMs = 0;  // CPU: the sink copying generated planes out
    double totalMs = 0;     // wall: the whole push() call
};

struct Planes {
    const uint8_t* data[3];  // R, G, B
    ptrdiff_t stride[3];
};

// Receives one plane of one generated frame: gen counts from 0 in display
// order, plane is 0/1/2 for R/G/B, rows are `pitch` bytes apart.
using Sink = std::function<void(uint32_t gen, int plane, const uint8_t* rows, size_t pitch)>;

class Interpolator {
public:
    // multi is the output/input frame ratio: 2 = one generated frame per pair.
    // It is capped at what this GPU's DLSSG supports; multi() is what applies.
    Interpolator(uint32_t width, uint32_t height, uint32_t multi, const std::wstring& runtimeDir,
                 const std::wstring& logDir);
    ~Interpolator();
    Interpolator(const Interpolator&) = delete;
    Interpolator& operator=(const Interpolator&) = delete;

    uint32_t width() const { return width_; }
    uint32_t height() const { return height_; }
    uint32_t multi() const { return multi_; }
    uint32_t multiFrameCountMax() const { return mfMax_; }
    const std::string& adapterName() const { return adapter_; }

    // Feeds one real frame. When the previous call fed the frame immediately
    // before it, `sink` receives the multi-1 frames between the two and this
    // returns true. reset=true (or the first frame) starts a new sequence:
    // nothing is generated, the frame only becomes DLSSG's history.
    bool push(const Planes& in, bool reset, const Sink& sink, Timings* t = nullptr);

private:
    struct Impl;
    Impl* impl_;
    uint32_t width_, height_, multi_;
    uint32_t mfMax_ = 0;
    std::string adapter_;
};

}  // namespace dlssg_probe
