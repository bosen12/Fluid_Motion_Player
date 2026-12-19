#include "dlssg_core.h"

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <nvsdk_ngx.h>
#include <nvsdk_ngx_helpers_dlssg_d3d.h>
#include <nvOpticalFlowD3D12.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

using Microsoft::WRL::ComPtr;

namespace dlssg_probe {
namespace {

// A GUID-like id is all NGX asks of a project without an NVIDIA-issued
// application id (NVSDK_NGX_ENGINE_TYPE_CUSTOM). Generated for this probe.
constexpr const char* kProjectId = "6f3c2a91-5d7e-4b8a-9c41-2e7f0b6d8a35";

// NVOF returns one vector per 4x4 block, S10.5 fixed point (1/32 px), in
// full-resolution pixel units. The shader spreads each block's vector over
// its 16 pixels as float pixels and writes the constant depth beside it.
constexpr const char* kConvertHlsl = R"(
Texture2D<int2>       Flow  : register(t0);
RWTexture2D<float2>   Mv    : register(u0);
RWTexture2D<float>    Depth : register(u1);
cbuffer C : register(b0) { uint grid; uint w; uint h; float scale; };
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w || id.y >= h) return;
    int2 f = Flow.Load(int3(id.xy / grid, 0));
    Mv[id.xy] = float2(f) * scale;
    Depth[id.xy] = 0.0;
}
)";

constexpr uint32_t kGrid = 4;

// NVOF's ABGR8 input is DXGI B8G8R8A8 (byte order B,G,R,A). Given R8G8B8A8
// it ran without error and returned vectors that were simply wrong: a pure
// horizontal pan read as (7.7, -11.8) px. The same texture is DLSSG's
// backbuffer, so the whole GPU side is BGRA and the swizzle happens on the
// CPU copies in and out.
constexpr DXGI_FORMAT kColorFormat = DXGI_FORMAT_B8G8R8A8_UNORM;

std::string hr_text(HRESULT hr) {
    std::ostringstream s;
    s << "0x" << std::hex << static_cast<unsigned long>(hr);
    return s.str();
}

void check(HRESULT hr, const char* what) {
    if (FAILED(hr)) throw std::runtime_error(std::string(what) + " failed: " + hr_text(hr));
}

void check_ngx(NVSDK_NGX_Result r, const char* what) {
    if (NVSDK_NGX_FAILED(r)) {
        std::ostringstream s;
        s << what << " failed: NGX 0x" << std::hex << static_cast<unsigned>(r);
        throw std::runtime_error(s.str());
    }
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = from;
    b.Transition.StateAfter = to;
    return b;
}

// DLSSG_PROBE_TRACE=1 prints each bring-up step to stderr, unbuffered: a
// crash inside a vendor DLL otherwise leaves no hint of how far it got.
void trace(const char* step) {
    static const bool on = [] {
        char v[8] = {};
        return GetEnvironmentVariableA("DLSSG_PROBE_TRACE", v, sizeof(v)) > 0 && v[0] == '1';
    }();
    if (on) {
        std::fprintf(stderr, "[dlssg] %s\n", step);
        std::fflush(stderr);
    }
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

struct Interpolator::Impl {
    uint32_t w = 0, h = 0, count = 0;  // count = generated frames per pair
    float mvSign = 1.0f;
    bool useFlow = false;  // see the constructor

    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    uint64_t fenceVal = 0;
    HANDLE evt = nullptr;

    ComPtr<ID3D12Resource> frames[2];  // RGBA8, COMMON between uses
    ComPtr<ID3D12Resource> upload;
    uint8_t* uploadPtr = nullptr;
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};

    ComPtr<ID3D12Resource> flow;    // NVOF output, COMMON between uses
    ComPtr<ID3D12Resource> mv;      // R16G16_FLOAT, UAV between uses
    ComPtr<ID3D12Resource> depth;   // R32_FLOAT, UAV between uses
    std::vector<ComPtr<ID3D12Resource>> outs;  // RGBA8, UAV between uses
    ComPtr<ID3D12Resource> readback;
    uint8_t* readbackPtr = nullptr;
    uint64_t slice = 0;  // per generated frame, placement-aligned

    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12PipelineState> pso;
    ComPtr<ID3D12DescriptorHeap> heap;

    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12Resource> queryReadback;
    uint64_t tsFreq = 1;

    HMODULE ofDll = nullptr;
    NV_OF_D3D12_API_FUNCTION_LIST of{};
    NvOFHandle ofh = nullptr;
    NvOFGPUBufferHandle ofFrames[2]{};
    NvOFGPUBufferHandle ofFlow = nullptr;
    ComPtr<ID3D12Fence> ofFence;
    uint64_t ofFenceVal = 0;

    bool ngxUp = false;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* fg = nullptr;

    bool havePrev = false;
    int cur = 0;
    uint64_t frameId = 0;

    void wait_gpu() {
        ++fenceVal;
        check(queue->Signal(fence.Get(), fenceVal), "Signal");
        if (fence->GetCompletedValue() < fenceVal) {
            check(fence->SetEventOnCompletion(fenceVal, evt), "SetEventOnCompletion");
            WaitForSingleObject(evt, INFINITE);
        }
    }

    void begin() {
        check(alloc->Reset(), "allocator Reset");
        check(list->Reset(alloc.Get(), nullptr), "list Reset");
    }

    void submit() {
        check(list->Close(), "list Close");
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
    }

    void of_check(NV_OF_STATUS s, const char* what) {
        if (s == NV_OF_SUCCESS) return;
        char msg[512] = {};
        uint32_t size = sizeof(msg);
        if (ofh && of.nvOFGetLastError) of.nvOFGetLastError(ofh, msg, &size);
        throw std::runtime_error(std::string(what) + " failed: NVOF " + std::to_string(s) + " " + msg);
    }

    ComPtr<ID3D12Resource> texture(DXGI_FORMAT fmt, uint32_t tw, uint32_t th,
                                   D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = tw;
        d.Height = th;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = fmt;
        d.SampleDesc.Count = 1;
        d.Flags = flags;
        ComPtr<ID3D12Resource> r;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)),
              "CreateCommittedResource(texture)");
        return r;
    }

    ComPtr<ID3D12Resource> buffer(D3D12_HEAP_TYPE type, uint64_t size, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES hp{type};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = size;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> r;
        check(dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)),
              "CreateCommittedResource(buffer)");
        return r;
    }

    std::string create_device() {
        ComPtr<IDXGIFactory6> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
        ComPtr<IDXGIAdapter1> best;
        SIZE_T bestMem = 0;
        DXGI_ADAPTER_DESC1 bestDesc{};
        for (UINT i = 0;; ++i) {
            ComPtr<IDXGIAdapter1> a;
            if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND) break;
            DXGI_ADAPTER_DESC1 d{};
            a->GetDesc1(&d);
            // NVIDIA only: DLSSG and NVOF exist nowhere else. Largest VRAM wins
            // on a machine with more than one.
            if (d.VendorId == 0x10DE && d.DedicatedVideoMemory > bestMem) {
                best = a;
                bestMem = d.DedicatedVideoMemory;
                bestDesc = d;
            }
        }
        if (!best) throw std::runtime_error("no NVIDIA adapter found");
        check(D3D12CreateDevice(best.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev)), "D3D12CreateDevice");
        char name[128] = {};
        WideCharToMultiByte(CP_UTF8, 0, bestDesc.Description, -1, name, sizeof(name), nullptr, nullptr);
        return name;
    }

    void create_pipeline() {
        D3D12_DESCRIPTOR_RANGE ranges[2]{};
        ranges[0] = {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
        ranges[1] = {D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, 1};
        D3D12_ROOT_PARAMETER rp[2]{};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        rp[0].Constants = {0, 0, 4};
        rp[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[1].DescriptorTable = {2, ranges};
        rp[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd{2, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> blob, err;
        check(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err), "SerializeRootSignature");
        check(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rootSig)),
              "CreateRootSignature");

        ComPtr<ID3DBlob> cs;
        HRESULT hr = D3DCompile(kConvertHlsl, std::strlen(kConvertHlsl), "convert", nullptr, nullptr, "main", "cs_5_0",
                                D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err);
        if (FAILED(hr)) {
            std::string m = err ? static_cast<const char*>(err->GetBufferPointer()) : hr_text(hr);
            throw std::runtime_error("D3DCompile: " + m);
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = rootSig.Get();
        pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
        check(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)), "CreateComputePipelineState");

        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3,
                                      D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        check(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateDescriptorHeap");
        const UINT inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        D3D12_CPU_DESCRIPTOR_HANDLE hcpu = heap->GetCPUDescriptorHandleForHeapStart();

        D3D12_SHADER_RESOURCE_VIEW_DESC srv{};
        srv.Format = flow->GetDesc().Format;
        srv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        srv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        srv.Texture2D.MipLevels = 1;
        dev->CreateShaderResourceView(flow.Get(), &srv, hcpu);
        hcpu.ptr += inc;
        D3D12_UNORDERED_ACCESS_VIEW_DESC uav{};
        uav.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        uav.Format = DXGI_FORMAT_R16G16_FLOAT;
        dev->CreateUnorderedAccessView(mv.Get(), nullptr, &uav, hcpu);
        hcpu.ptr += inc;
        uav.Format = DXGI_FORMAT_R32_FLOAT;
        dev->CreateUnorderedAccessView(depth.Get(), nullptr, &uav, hcpu);
    }

    void create_flow() {
        ofDll = LoadLibraryW(L"nvofapi64.dll");
        if (!ofDll) throw std::runtime_error("nvofapi64.dll not found (needs an NVIDIA driver)");
        using CreateFn = NV_OF_STATUS(NVOFAPI*)(uint32_t, NV_OF_D3D12_API_FUNCTION_LIST*);
        auto create = reinterpret_cast<CreateFn>(GetProcAddress(ofDll, "NvOFAPICreateInstanceD3D12"));
        if (!create) throw std::runtime_error("NvOFAPICreateInstanceD3D12 missing");
        of_check(create(NV_OF_API_VERSION, &of), "NvOFAPICreateInstanceD3D12");
        of_check(of.nvCreateOpticalFlowD3D12(dev.Get(), &ofh), "nvCreateOpticalFlowD3D12");

        NV_OF_INIT_PARAMS ip{};
        ip.width = w;
        ip.height = h;
        ip.outGridSize = NV_OF_OUTPUT_VECTOR_GRID_SIZE_4;
        ip.hintGridSize = NV_OF_HINT_VECTOR_GRID_SIZE_UNDEFINED;
        ip.mode = NV_OF_MODE_OPTICALFLOW;
        ip.perfLevel = NV_OF_PERF_LEVEL_SLOW;  // quality over speed; the budget is per source frame
        ip.predDirection = NV_OF_PRED_DIRECTION_FORWARD;
        ip.inputBufferFormat = NV_OF_BUFFER_FORMAT_ABGR8;
        of_check(of.nvOFInit(ofh, &ip), "nvOFInit");

        check(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&ofFence)), "CreateFence(of)");
        for (int i = 0; i < 2; ++i) {
            NV_OF_REGISTER_RESOURCE_PARAMS_D3D12 rp{};
            rp.resource = frames[i].Get();
            rp.hOFGpuBuffer = &ofFrames[i];
            rp.inputFencePoint = {fence.Get(), fenceVal};
            rp.outputFencePoint = {ofFence.Get(), ++ofFenceVal};
            of_check(of.nvOFRegisterResourceD3D12(ofh, &rp), "nvOFRegisterResourceD3D12(frame)");
        }
        NV_OF_REGISTER_RESOURCE_PARAMS_D3D12 rp{};
        rp.resource = flow.Get();
        rp.hOFGpuBuffer = &ofFlow;
        rp.inputFencePoint = {fence.Get(), fenceVal};
        rp.outputFencePoint = {ofFence.Get(), ++ofFenceVal};
        of_check(of.nvOFRegisterResourceD3D12(ofh, &rp), "nvOFRegisterResourceD3D12(flow)");
        check(queue->Wait(ofFence.Get(), ofFenceVal), "Wait(of register)");
    }

    void init_ngx(const std::wstring& runtimeDir, const std::wstring& logDir, uint32_t& mfMax) {
        const wchar_t* paths[] = {runtimeDir.c_str()};
        NVSDK_NGX_FeatureCommonInfo info{};
        info.PathListInfo.Path = paths;
        info.PathListInfo.Length = 1;
        // NGX writes its log to stdout -- inside mpv that is the user's
        // terminal, a few hundred lines per filter init. Only with the trace on.
        info.LoggingInfo.MinimumLoggingLevel =
            GetEnvironmentVariableA("DLSSG_PROBE_TRACE", nullptr, 0) > 0 ? NVSDK_NGX_LOGGING_LEVEL_ON
                                                                         : NVSDK_NGX_LOGGING_LEVEL_OFF;
        check_ngx(NVSDK_NGX_D3D12_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.1",
                                                      logDir.c_str(), dev.Get(), &info),
                  "NVSDK_NGX_D3D12_Init_with_ProjectID");
        ngxUp = true;
        trace("ngx: capability");
        check_ngx(NVSDK_NGX_D3D12_GetCapabilityParameters(&params), "GetCapabilityParameters");

        int available = 0;
        if (NVSDK_NGX_FAILED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &available)) || !available) {
            int needsDriver = 0;
            params->Get(NVSDK_NGX_Parameter_FrameGeneration_NeedsUpdatedDriver, &needsDriver);
            throw std::runtime_error(std::string("DLSS Frame Generation not available") +
                                     (needsDriver ? " (driver update needed)" : ""));
        }
        unsigned int m = 0;
        params->Get(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, &m);
        mfMax = m;
        if (count > m) {
            throw std::runtime_error("multi=" + std::to_string(count + 1) + " exceeds this GPU's DLSSG maximum of " +
                                     std::to_string(m + 1) + "x");
        }

        params->Set(NVSDK_NGX_DLSSG_Parameter_ResourceAlwaysProvided_Flags,
                    static_cast<unsigned int>(NVSDK_NGX_DLSSG_ResourceFlags_Backbuffer |
                                              NVSDK_NGX_DLSSG_ResourceFlags_MVecs |
                                              NVSDK_NGX_DLSSG_ResourceFlags_Depth));
        params->Set(NVSDK_NGX_DLSSG_Parameter_ResourceNeverProvided_Flags,
                    static_cast<unsigned int>(NVSDK_NGX_DLSSG_ResourceFlags_HUDLess |
                                              NVSDK_NGX_DLSSG_ResourceFlags_UI |
                                              NVSDK_NGX_DLSSG_ResourceFlags_UIAlpha |
                                              NVSDK_NGX_DLSSG_ResourceFlags_BidirectionalDistortionField));
        NVSDK_NGX_DLSSG_Create_Params cp{};
        cp.Width = w;
        cp.Height = h;
        cp.NativeBackbufferFormat = kColorFormat;
        cp.RenderWidth = w;
        cp.RenderHeight = h;
        cp.DynamicResolutionScaling = false;
        trace("ngx: create feature");
        begin();
        check_ngx(NGX_D3D12_CREATE_DLSSG(list.Get(), 1, 1, &fg, params, &cp), "NGX_D3D12_CREATE_DLSSG");
        submit();
        wait_gpu();
    }

    void evaluate(ID3D12Resource* backbuffer, ID3D12Resource* out, uint32_t index, bool reset) {
        NVSDK_NGX_D3D12_DLSSG_Eval_Params ep{};
        ep.pBackbuffer = backbuffer;
        ep.pDepth = depth.Get();
        ep.pMVecs = mv.Get();
        ep.pOutputInterpFrame = out;

        NVSDK_NGX_DLSSG_Opt_Eval_Params op{};
        op.multiFrameCount = count;
        op.multiFrameIndex = index;
        // A still camera: every bit of motion is in the vector buffer. The
        // matrices only have to be a consistent perspective projection.
        const float n = 0.1f, f = 1000.0f;
        const float aspect = static_cast<float>(w) / static_cast<float>(h);
        const float zs = f / (f - n), zt = -n * zs;
        float proj[4][4] = {{1.0f / aspect, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, zs, 1}, {0, 0, zt, 0}};
        float inv[4][4] = {{aspect, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1.0f / zt}, {0, 0, 1, -zs / zt}};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                const float id = r == c ? 1.0f : 0.0f;
                op.cameraViewToClip[r][c] = proj[r][c];
                op.clipToCameraView[r][c] = inv[r][c];
                op.clipToLensClip[r][c] = id;
                op.clipToPrevClip[r][c] = id;
                op.prevClipToClip[r][c] = id;
            }
        op.mvecScale[0] = 1.0f / static_cast<float>(w);  // pixels -> [-1, 1]-normalised
        op.mvecScale[1] = 1.0f / static_cast<float>(h);
        op.cameraNear = n;
        op.cameraFar = f;
        op.cameraFOV = 1.5707963f;
        op.cameraAspectRatio = aspect;
        op.cameraUp[1] = 1.0f;
        op.cameraRight[0] = 1.0f;
        op.cameraFwd[2] = 1.0f;
        op.cameraMotionIncluded = true;
        op.reset = reset;
        // Zero is a real vector here (anything static), so "invalid" must be
        // a value optical flow can never produce.
        op.motionVectorsInvalidValue = 3.402823466e38f;
        op.backbufferSubrectSize = {w, h};
        op.outputInterpSubrectSize = {w, h};
        op.mvecsSubrectSize = {w, h};
        op.depthSubrectSize = {w, h};
        params->Set(NVSDK_NGX_DLSSG_Parameter_BackbufferFrameID, static_cast<unsigned long long>(frameId));
        check_ngx(NGX_D3D12_EVALUATE_DLSSG(list.Get(), fg, params, &ep, &op), "NGX_D3D12_EVALUATE_DLSSG");
    }

    // Diagnostic only: mean and extent of the NVOF vectors just produced.
    void dump_flow() {
        const D3D12_RESOURCE_DESC fd = flow->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT ffp{};
        UINT64 bytes = 0;
        dev->GetCopyableFootprints(&fd, 0, 1, 0, &ffp, nullptr, nullptr, &bytes);
        ComPtr<ID3D12Resource> rb = buffer(D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        begin();
        auto b0 = transition(flow.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list->ResourceBarrier(1, &b0);
        D3D12_TEXTURE_COPY_LOCATION src{flow.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        src.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION dst{rb.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        dst.PlacedFootprint = ffp;
        list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        b0 = transition(flow.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        list->ResourceBarrier(1, &b0);
        submit();
        wait_gpu();
        const uint8_t* ptr = nullptr;
        rb->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&ptr)));
        double sx = 0, sy = 0;
        int nz = 0, n = 0;
        std::vector<int> xs, ys;
        for (UINT y = 0; y < ffp.Footprint.Height; ++y) {
            const int16_t* row = reinterpret_cast<const int16_t*>(ptr + ffp.Offset + size_t(y) * ffp.Footprint.RowPitch);
            for (UINT x = 0; x < ffp.Footprint.Width; ++x) {
                sx += row[2 * x] / 32.0;
                sy += row[2 * x + 1] / 32.0;
                nz += (row[2 * x] | row[2 * x + 1]) != 0;
                xs.push_back(row[2 * x]);
                ys.push_back(row[2 * x + 1]);
                ++n;
            }
        }
        rb->Unmap(0, nullptr);
        std::nth_element(xs.begin(), xs.begin() + xs.size() / 2, xs.end());
        std::nth_element(ys.begin(), ys.begin() + ys.size() / 2, ys.end());
        std::fprintf(stderr, "[dlssg] flow %ux%u mean=(%.2f, %.2f) median=(%.2f, %.2f) px nonzero=%d/%d\n",
                     ffp.Footprint.Width, ffp.Footprint.Height, sx / n, sy / n, xs[xs.size() / 2] / 32.0,
                     ys[ys.size() / 2] / 32.0, nz, n);
    }

    ~Impl() {
        if (queue && fence && evt) {
            try { wait_gpu(); } catch (...) {}
        }
        trace("teardown: release feature");
        if (fg) NVSDK_NGX_D3D12_ReleaseFeature(fg);
        trace("teardown: destroy parameters");
        if (params) NVSDK_NGX_D3D12_DestroyParameters(params);
        trace("teardown: ngx shutdown");
        if (ngxUp) NVSDK_NGX_D3D12_Shutdown1(dev.Get());
        trace("teardown: nvof");
        if (ofh) {
            for (auto hbuf : ofFrames)
                if (hbuf) {
                    NV_OF_UNREGISTER_RESOURCE_PARAMS_D3D12 up{hbuf};
                    of.nvOFUnregisterResourceD3D12(&up);
                }
            if (ofFlow) {
                NV_OF_UNREGISTER_RESOURCE_PARAMS_D3D12 up{ofFlow};
                of.nvOFUnregisterResourceD3D12(&up);
            }
            of.nvOFDestroy(ofh);
        }
        // Deliberately not FreeLibrary(ofDll): see the exit-crash note in REPORT.md.
        if (evt) CloseHandle(evt);
        trace("teardown: done");
    }
};

Interpolator::Interpolator(uint32_t width, uint32_t height, uint32_t multi, const std::wstring& runtimeDir,
                           const std::wstring& logDir, bool flipMv)
    : impl_(new Impl), width_(width), height_(height), multi_(multi) {
    if (multi < 2) {
        delete impl_;
        throw std::invalid_argument("multi must be >= 2");
    }
    Impl& m = *impl_;
    try {
        m.w = width;
        m.h = height;
        m.count = multi - 1;
        m.mvSign = flipMv ? -1.0f : 1.0f;
        trace("create_device");
        adapter_ = m.create_device();

        D3D12_COMMAND_QUEUE_DESC qd{D3D12_COMMAND_LIST_TYPE_DIRECT};
        check(m.dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&m.queue)), "CreateCommandQueue");
        check(m.dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&m.alloc)),
              "CreateCommandAllocator");
        check(m.dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, m.alloc.Get(), nullptr,
                                       IID_PPV_ARGS(&m.list)),
              "CreateCommandList");
        check(m.list->Close(), "list Close");
        check(m.dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&m.fence)), "CreateFence");
        m.evt = CreateEventW(nullptr, FALSE, FALSE, nullptr);

        for (auto& f : m.frames)
            f = m.texture(kColorFormat, width, height, D3D12_RESOURCE_FLAG_NONE,
                          D3D12_RESOURCE_STATE_COMMON);
        const D3D12_RESOURCE_DESC fd = m.frames[0]->GetDesc();
        UINT64 total = 0;
        m.dev->GetCopyableFootprints(&fd, 0, 1, 0, &m.fp, nullptr, nullptr, &total);
        m.upload = m.buffer(D3D12_HEAP_TYPE_UPLOAD, total, D3D12_RESOURCE_STATE_GENERIC_READ);
        check(m.upload->Map(0, nullptr, reinterpret_cast<void**>(&m.uploadPtr)), "Map(upload)");

        const uint32_t gw = (width + kGrid - 1) / kGrid, gh = (height + kGrid - 1) / kGrid;
        m.flow = m.texture(DXGI_FORMAT_R16G16_SINT, gw, gh, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                           D3D12_RESOURCE_STATE_COMMON);
        m.mv = m.texture(DXGI_FORMAT_R16G16_FLOAT, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                         D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        m.depth = m.texture(DXGI_FORMAT_R32_FLOAT, width, height, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        for (uint32_t i = 0; i < m.count; ++i)
            m.outs.push_back(m.texture(kColorFormat, width, height,
                                       D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
        m.slice = (total + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) &
                  ~static_cast<UINT64>(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
        m.readback = m.buffer(D3D12_HEAP_TYPE_READBACK, m.slice * m.count, D3D12_RESOURCE_STATE_COPY_DEST);
        check(m.readback->Map(0, nullptr, reinterpret_cast<void**>(&m.readbackPtr)), "Map(readback)");

        D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        check(m.dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&m.queries)), "CreateQueryHeap");
        m.queryReadback = m.buffer(D3D12_HEAP_TYPE_READBACK, 2 * sizeof(uint64_t), D3D12_RESOURCE_STATE_COPY_DEST);
        check(m.queue->GetTimestampFrequency(&m.tsFreq), "GetTimestampFrequency");

        trace("create_pipeline");
        m.create_pipeline();
        // Off by default. Measured on DLSSG 310.9.16: the output is the same
        // with these vectors at gain 0, 1, 50 or -1 (PSNR 40.36-40.43 dB on a
        // verified 16 px pan), so the runtime estimates motion itself and the
        // NVOF pass bought 1.8-2.5 ms per pair for nothing. With NVOF on, the
        // process also crashes inside nvwgf2umx.dll after a clean teardown;
        // without it, it exits 0. DLSSG_PROBE_FLOW=1 brings it back for
        // experiments.
        m.useFlow = GetEnvironmentVariableA("DLSSG_PROBE_FLOW", nullptr, 0) > 0;
        trace(m.useFlow ? "create_flow" : "create_flow: skipped");
        if (m.useFlow) m.create_flow();
        trace("init_ngx");
        m.init_ngx(runtimeDir, logDir, mfMax_);
        trace("ready");
    } catch (...) {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

Interpolator::~Interpolator() { delete impl_; }

bool Interpolator::push(const uint8_t* rgba, bool reset, std::vector<std::vector<uint8_t>>& generated,
                        Timings* t) {
    Impl& m = *impl_;
    generated.clear();
    const auto t0 = std::chrono::steady_clock::now();
    const bool fresh = reset || !m.havePrev;
    ID3D12Resource* curTex = m.frames[m.cur].Get();

    // 1. Upload the real frame.
    const uint32_t rowBytes = m.w * 4;
    for (uint32_t y = 0; y < m.h; ++y) {
        const uint8_t* srow = rgba + static_cast<size_t>(y) * rowBytes;
        uint8_t* drow = m.uploadPtr + m.fp.Offset + static_cast<size_t>(y) * m.fp.Footprint.RowPitch;
        for (uint32_t x = 0; x < m.w; ++x) {
            drow[4 * x] = srow[4 * x + 2];
            drow[4 * x + 1] = srow[4 * x + 1];
            drow[4 * x + 2] = srow[4 * x];
            drow[4 * x + 3] = srow[4 * x + 3];
        }
    }
    const double uploadMs = ms_since(t0);
    m.begin();
    {
        auto b = transition(curTex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        m.list->ResourceBarrier(1, &b);
        D3D12_TEXTURE_COPY_LOCATION dst{curTex, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
        dst.SubresourceIndex = 0;
        D3D12_TEXTURE_COPY_LOCATION src{m.upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
        src.PlacedFootprint = m.fp;
        m.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        b = transition(curTex, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
        m.list->ResourceBarrier(1, &b);
    }
    m.submit();
    ++m.fenceVal;
    check(m.queue->Signal(m.fence.Get(), m.fenceVal), "Signal(upload)");

    // 2. Optical flow, current -> previous. On a fresh sequence there is no
    //    previous frame: the shader is fed scale 0, so the vectors are zero.
    double flowMs = 0;
    if (!fresh && m.useFlow) {
        trace("push: flow");
        const auto tf = std::chrono::steady_clock::now();
        NV_OF_FENCE_POINT waitPt{m.fence.Get(), m.fenceVal};
        NV_OF_EXECUTE_INPUT_PARAMS_D3D12 in{};
        in.inputFrame = m.ofFrames[m.cur];
        in.referenceFrame = m.ofFrames[m.cur ^ 1];
        in.disableTemporalHints = NV_OF_TRUE;
        in.numFencePoints = 1;
        in.fencePoint = &waitPt;
        NV_OF_FENCE_POINT donePt{m.ofFence.Get(), ++m.ofFenceVal};
        NV_OF_EXECUTE_OUTPUT_PARAMS_D3D12 out{};
        out.outputBuffer = m.ofFlow;
        out.fencePoint = &donePt;
        m.of_check(m.of.nvOFExecuteD3D12(m.ofh, &in, &out), "nvOFExecuteD3D12");
        check(m.ofFence->SetEventOnCompletion(m.ofFenceVal, m.evt), "SetEventOnCompletion(of)");
        WaitForSingleObject(m.evt, INFINITE);
        flowMs = ms_since(tf);
        check(m.queue->Wait(m.ofFence.Get(), m.ofFenceVal), "Wait(of)");
        if (GetEnvironmentVariableA("DLSSG_PROBE_DIAG", nullptr, 0) > 0) m.dump_flow();
    }

    // 3. Vectors + depth, then one DLSSG evaluate per generated frame.
    m.begin();
    {
        D3D12_RESOURCE_BARRIER pre[2] = {
            transition(m.flow.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(curTex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
        m.list->ResourceBarrier(2, pre);
        m.list->EndQuery(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);

        ID3D12DescriptorHeap* heaps[] = {m.heap.Get()};
        m.list->SetDescriptorHeaps(1, heaps);
        m.list->SetComputeRootSignature(m.rootSig.Get());
        m.list->SetPipelineState(m.pso.Get());
        float scale = (fresh || !m.useFlow) ? 0.0f : m.mvSign / 32.0f;
        {
            // Probe switch: DLSSG_PROBE_MVGAIN multiplies the vectors, to find
            // out whether DLSSG reads them at all.
            char g[32] = {};
            if (GetEnvironmentVariableA("DLSSG_PROBE_MVGAIN", g, sizeof(g)) > 0) scale *= float(std::atof(g));
        }
        uint32_t consts[4] = {kGrid, m.w, m.h, 0};
        std::memcpy(&consts[3], &scale, sizeof(float));
        m.list->SetComputeRoot32BitConstants(0, 4, consts, 0);
        m.list->SetComputeRootDescriptorTable(1, m.heap->GetGPUDescriptorHandleForHeapStart());
        m.list->Dispatch((m.w + 7) / 8, (m.h + 7) / 8, 1);

        D3D12_RESOURCE_BARRIER mid[2] = {
            transition(m.mv.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(m.depth.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                       D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)};
        m.list->ResourceBarrier(2, mid);

        trace("push: evaluate");
        for (uint32_t i = 0; i < m.count; ++i) m.evaluate(curTex, m.outs[i].Get(), i + 1, fresh);
        m.list->EndQuery(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);

        if (!fresh) {
            const uint64_t slice = m.slice;
            for (uint32_t i = 0; i < m.count; ++i) {
                auto b = transition(m.outs[i].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    D3D12_RESOURCE_STATE_COPY_SOURCE);
                m.list->ResourceBarrier(1, &b);
                D3D12_TEXTURE_COPY_LOCATION src{m.outs[i].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                src.SubresourceIndex = 0;
                D3D12_TEXTURE_COPY_LOCATION dst{m.readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                dst.PlacedFootprint = m.fp;
                dst.PlacedFootprint.Offset = slice * i;
                m.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
                b = transition(m.outs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE,
                               D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
                m.list->ResourceBarrier(1, &b);
            }
        }
        D3D12_RESOURCE_BARRIER post[4] = {
            transition(m.mv.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(m.depth.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            transition(m.flow.Get(), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON),
            transition(curTex, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COMMON)};
        m.list->ResourceBarrier(4, post);
        m.list->ResolveQueryData(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, m.queryReadback.Get(), 0);
    }
    trace("push: execute");
    m.submit();
    m.wait_gpu();
    trace("push: done");

    double gpuMs = 0;
    {
        uint64_t* ts = nullptr;
        D3D12_RANGE r{0, 2 * sizeof(uint64_t)};
        if (SUCCEEDED(m.queryReadback->Map(0, &r, reinterpret_cast<void**>(&ts)))) {
            gpuMs = static_cast<double>(ts[1] - ts[0]) * 1000.0 / static_cast<double>(m.tsFreq);
            D3D12_RANGE none{0, 0};
            m.queryReadback->Unmap(0, &none);
        }
    }

    // 4. Copy the generated frames out.
    const auto tr = std::chrono::steady_clock::now();
    if (!fresh) {
        const uint64_t slice = m.slice;
        generated.resize(m.count);
        for (uint32_t i = 0; i < m.count; ++i) {
            generated[i].resize(static_cast<size_t>(rowBytes) * m.h);
            const uint8_t* base = m.readbackPtr + slice * i;
            for (uint32_t y = 0; y < m.h; ++y) {
                const uint8_t* srow = base + static_cast<size_t>(y) * m.fp.Footprint.RowPitch;
                uint8_t* drow = generated[i].data() + static_cast<size_t>(y) * rowBytes;
                for (uint32_t x = 0; x < m.w; ++x) {
                    drow[4 * x] = srow[4 * x + 2];
                    drow[4 * x + 1] = srow[4 * x + 1];
                    drow[4 * x + 2] = srow[4 * x];
                    drow[4 * x + 3] = srow[4 * x + 3];
                }
            }
        }
    }
    const double readbackMs = ms_since(tr);

    m.havePrev = true;
    m.cur ^= 1;
    ++m.frameId;
    if (t) {
        t->uploadMs = uploadMs;
        t->flowMs = flowMs;
        t->gpuEvalMs = gpuMs;
        t->readbackMs = readbackMs;
        t->totalMs = ms_since(t0);
    }
    return !fresh;
}

}  // namespace dlssg_probe
