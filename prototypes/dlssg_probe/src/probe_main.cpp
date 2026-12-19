// Standalone harness for dlssg_core: raw RGBA frames in, raw RGBA frames out.
//
//   dlssg_probe <in.rgba> <width> <height> <multi> <out.rgba> [--every K] [--flip] [--max N]
//
// --every K feeds only every K-th input frame. With K == multi the frames it
// skipped are the ground truth for the ones DLSSG generates, so each
// generated frame is scored (PSNR, RGB) against the real frame at that time.
// The output stream is what playback would show: real, generated..., real.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "dlssg_core.h"

using namespace dlssg_probe;

namespace {

std::wstring exe_dir() {
    wchar_t buf[MAX_PATH];
    GetModuleFileNameW(nullptr, buf, MAX_PATH);
    std::wstring p(buf);
    return p.substr(0, p.find_last_of(L"\\/"));
}

double psnr(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    double se = 0;
    size_t n = 0;
    for (size_t i = 0; i < a.size(); i += 4)
        for (int c = 0; c < 3; ++c) {
            const double d = double(a[i + c]) - double(b[i + c]);
            se += d * d;
            ++n;
        }
    const double mse = se / double(n);
    return mse <= 1e-12 ? 99.0 : 10.0 * std::log10(255.0 * 255.0 / mse);
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, size_t(p * double(v.size() - 1) + 0.5));
    return v[i];
}

LONG WINAPI report_crash(EXCEPTION_POINTERS* ep) {
    void* addr = ep->ExceptionRecord->ExceptionAddress;
    HMODULE mod = nullptr;
    char name[MAX_PATH] = "?";
    if (GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                           static_cast<LPCSTR>(addr), &mod))
        GetModuleFileNameA(mod, name, MAX_PATH);
    std::fprintf(stderr, "crash: code=0x%08lX in %s +0x%llX\n", ep->ExceptionRecord->ExceptionCode, name,
                 (unsigned long long)(static_cast<char*>(addr) - reinterpret_cast<char*>(mod)));
    return EXCEPTION_CONTINUE_SEARCH;
}

}  // namespace

int main(int argc, char** argv) {
    SetUnhandledExceptionFilter(report_crash);
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s in.rgba width height multi out.rgba [--every K] [--flip] [--max N]\n", argv[0]);
        return 2;
    }
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash must not swallow the results
    const std::string inPath = argv[1], outPath = argv[5];
    const uint32_t w = std::stoul(argv[2]), h = std::stoul(argv[3]), multi = std::stoul(argv[4]);
    uint32_t every = 1, maxFeed = 0xFFFFFFFF;
    bool flip = false;
    for (int i = 6; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--every") && i + 1 < argc) every = std::stoul(argv[++i]);
        else if (!std::strcmp(argv[i], "--flip")) flip = true;
        else if (!std::strcmp(argv[i], "--max") && i + 1 < argc) maxFeed = std::stoul(argv[++i]);
    }

    std::ifstream in(inPath, std::ios::binary);
    std::ofstream out(outPath, std::ios::binary);
    if (!in || !out) {
        std::fprintf(stderr, "cannot open input or output\n");
        return 2;
    }
    const size_t frameBytes = size_t(w) * h * 4;

    try {
        const std::wstring dir = exe_dir();
        CreateDirectoryW((dir + L"\\ngx_logs").c_str(), nullptr);
        Interpolator interp(w, h, multi, dir, dir + L"\\ngx_logs", flip);
        std::printf("adapter: %s  DLSSG MultiFrameCountMax=%u (up to %ux)  multi=%u every=%u flip=%d\n",
                    interp.adapterName().c_str(), interp.multiFrameCountMax(), interp.multiFrameCountMax() + 1,
                    multi, every, flip ? 1 : 0);

        std::vector<std::vector<uint8_t>> window;  // the K input frames since the last fed one
        std::vector<uint8_t> frame(frameBytes);
        std::vector<std::vector<uint8_t>> gen;
        std::vector<double> total, flowMs, gpuMs, upMs, rbMs, scores, blendScores;
        std::vector<uint8_t> prevFed;
        uint64_t index = 0, fed = 0;
        while (fed < maxFeed && in.read(reinterpret_cast<char*>(frame.data()), std::streamsize(frameBytes))) {
            const bool feedThis = (index % every) == 0;
            ++index;
            if (!feedThis) {
                window.push_back(frame);
                continue;
            }
            Timings t;
            const bool produced = interp.push(frame.data(), fed == 0, gen, &t);
            ++fed;
            if (produced) {
                total.push_back(t.totalMs);
                flowMs.push_back(t.flowMs);
                gpuMs.push_back(t.gpuEvalMs);
                upMs.push_back(t.uploadMs);
                rbMs.push_back(t.readbackMs);
                for (size_t g = 0; g < gen.size(); ++g) {
                    out.write(reinterpret_cast<const char*>(gen[g].data()), std::streamsize(frameBytes));
                    if (every == multi && g < window.size()) {
                        scores.push_back(psnr(gen[g], window[g]));
                        // Baseline any interpolator has to beat: a straight
                        // cross-fade between the two real frames.
                        std::vector<uint8_t> blend(frameBytes);
                        const double a = double(g + 1) / double(multi);
                        for (size_t i = 0; i < frameBytes; ++i)
                            blend[i] = uint8_t(std::lround((1.0 - a) * prevFed[i] + a * frame[i]));
                        blendScores.push_back(psnr(blend, window[g]));
                        if (std::getenv("DLSSG_PROBE_DIAG") && scores.size() <= 5)
                            std::printf("diag pair %zu: gen-vs-prev %.2f  gen-vs-next %.2f  gen-vs-truth %.2f\n", scores.size(), psnr(gen[g], prevFed), psnr(gen[g], frame), scores.back());
                    }
                }
            }
            out.write(reinterpret_cast<const char*>(frame.data()), std::streamsize(frameBytes));
            prevFed = frame;
            window.clear();
        }

        std::printf("fed %llu real frames, %zu pairs interpolated\n", (unsigned long long)fed, total.size());
        std::printf("per pair (ms)   median   p95\n");
        std::printf("  total        %7.2f %7.2f\n", pct(total, 0.5), pct(total, 0.95));
        std::printf("  upload(cpu)  %7.2f %7.2f\n", pct(upMs, 0.5), pct(upMs, 0.95));
        std::printf("  flow(nvof)   %7.2f %7.2f\n", pct(flowMs, 0.5), pct(flowMs, 0.95));
        std::printf("  gpu mv+dlssg %7.2f %7.2f\n", pct(gpuMs, 0.5), pct(gpuMs, 0.95));
        std::printf("  readback     %7.2f %7.2f\n", pct(rbMs, 0.5), pct(rbMs, 0.95));
        if (!scores.empty()) {
            double s = 0, b = 0;
            for (double v : scores) s += v;
            for (double v : blendScores) b += v;
            std::printf("PSNR vs held-out real frames: DLSSG mean %.2f dB (min %.2f), cross-fade mean %.2f dB\n",
                        s / scores.size(), pct(scores, 0.0), b / blendScores.size());
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
