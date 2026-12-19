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

#include <chrono>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace dlssg_probe {
namespace {

// A GUID-like id is all NGX asks of a project without an NVIDIA-issued
// application id (NVSDK_NGX_ENGINE_TYPE_CUSTOM). Generated for this probe.
constexpr const char* kProjectId = "6f3c2a91-5d7e-4b8a-9c41-2e7f0b6d8a35";

// Every shader binds the same way: b0 = (w, h), t0..t2, u0..u2. Each is its
// own source so no two declarations ever share a register in one compile.
constexpr const char* kPackHlsl = R"(
cbuffer C : register(b0) { uint w; uint h; uint p0; uint p1; };
Texture2D<float> R : register(t0);
Texture2D<float> G : register(t1);
Texture2D<float> B : register(t2);
RWTexture2D<float4> Color : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w || id.y >= h) return;
    Color[id.xy] = float4(R[id.xy], G[id.xy], B[id.xy], 1.0);
}
)";

constexpr const char* kUnpackHlsl = R"(
cbuffer C : register(b0) { uint w; uint h; uint p0; uint p1; };
Texture2D<float4> Color : register(t0);
RWTexture2D<float> R : register(u0);
RWTexture2D<float> G : register(u1);
RWTexture2D<float> B : register(u2);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w || id.y >= h) return;
    float4 c = Color[id.xy];
    R[id.xy] = c.r;
    G[id.xy] = c.g;
    B[id.xy] = c.b;
}
)";

constexpr const char* kZeroHlsl = R"(
cbuffer C : register(b0) { uint w; uint h; uint p0; uint p1; };
RWTexture2D<float2> Mv : register(u0);
RWTexture2D<float> Depth : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= w || id.y >= h) return;
    Mv[id.xy] = float2(0.0, 0.0);
    Depth[id.xy] = 0.0;
}
)";

// Descriptor heap layout. A table reads three consecutive descriptors from
// its start; slots a shader never touches may hold anything valid.
enum Slot : UINT {
    kInR = 0, kInG, kInB,  // SRV: uploaded planes
    kColorUav,             // UAV: the RGBA backbuffer, written by pack
    kMvUav, kDepthUav,     // UAV: cleared once by zero
    kOutSrv,               // SRV x count: DLSSG outputs, read by unpack
};

constexpr D3D12_RESOURCE_STATES kSrv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr D3D12_RESOURCE_STATES kUav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr D3D12_RESOURCE_STATES kCopyDst = D3D12_RESOURCE_STATE_COPY_DEST;
constexpr D3D12_RESOURCE_STATES kCopySrc = D3D12_RESOURCE_STATE_COPY_SOURCE;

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

bool env_set(const char* name) { return GetEnvironmentVariableA(name, nullptr, 0) > 0; }

// DLSSG_PROBE_TRACE=1 prints each step to stderr, unbuffered: a crash inside
// a vendor DLL otherwise leaves no hint of how far it got. It also turns on
// NGX's own log, which goes to stdout -- inside mpv, the user's terminal, a
// few hundred lines per filter init, so it is off otherwise.
void trace(const char* step) {
    static const bool on = env_set("DLSSG_PROBE_TRACE");
    if (on) {
        std::fprintf(stderr, "[dlssg] %s\n", step);
        std::fflush(stderr);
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

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

UINT64 align_up(UINT64 v, UINT64 a) { return (v + a - 1) & ~(a - 1); }

}  // namespace

struct Interpolator::Impl {
    uint32_t w = 0, h = 0, count = 0;  // count = generated frames per pair

    ComPtr<ID3D12Device> dev;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    uint64_t fenceVal = 0;
    HANDLE evt = nullptr;

    ComPtr<ID3D12Resource> inPlanes[3];        // R8, SRV between uses
    ComPtr<ID3D12Resource> color;              // RGBA8, SRV between uses (DLSSG's backbuffer)
    ComPtr<ID3D12Resource> mv, depth;          // constant zero, SRV after init
    std::vector<ComPtr<ID3D12Resource>> outs;  // RGBA8, UAV between uses
    ComPtr<ID3D12Resource> outPlanes[3];       // R8, UAV between uses
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT planeFp{};  // one R8 plane at offset 0
    UINT64 planeSlot = 0;                      // one plane's span in a heap, placement-aligned

    ComPtr<ID3D12Resource> upload;  // 3 planes
    uint8_t* uploadPtr = nullptr;
    ComPtr<ID3D12Resource> readback;  // count x 3 planes
    uint8_t* readbackPtr = nullptr;

    ComPtr<ID3D12RootSignature> rootSig;
    ComPtr<ID3D12PipelineState> packPso, unpackPso, zeroPso;
    ComPtr<ID3D12DescriptorHeap> heap;
    UINT inc = 0;

    ComPtr<ID3D12QueryHeap> queries;
    ComPtr<ID3D12Resource> queryReadback;
    uint64_t tsFreq = 1;

    bool ngxUp = false;
    NVSDK_NGX_Parameter* params = nullptr;
    NVSDK_NGX_Handle* fg = nullptr;

    bool havePrev = false;
    uint64_t frameId = 0;

    UINT outUavSlot() const { return kOutSrv + count; }

    D3D12_GPU_DESCRIPTOR_HANDLE gpu(UINT slot) const {
        D3D12_GPU_DESCRIPTOR_HANDLE hnd = heap->GetGPUDescriptorHandleForHeapStart();
        hnd.ptr += UINT64(slot) * inc;
        return hnd;
    }

    D3D12_CPU_DESCRIPTOR_HANDLE cpu(UINT slot) const {
        D3D12_CPU_DESCRIPTOR_HANDLE hnd = heap->GetCPUDescriptorHandleForHeapStart();
        hnd.ptr += SIZE_T(slot) * inc;
        return hnd;
    }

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

    ComPtr<ID3D12Resource> texture(DXGI_FORMAT fmt, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w;
        d.Height = h;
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
            // NVIDIA only: DLSSG exists nowhere else. Largest VRAM wins on a
            // machine with more than one.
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

    ComPtr<ID3D12PipelineState> compute_pso(const char* hlsl, const char* name) {
        ComPtr<ID3DBlob> cs, err;
        HRESULT hr = D3DCompile(hlsl, std::strlen(hlsl), name, nullptr, nullptr, "main", "cs_5_0",
                                D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &cs, &err);
        if (FAILED(hr)) {
            std::string m = err ? static_cast<const char*>(err->GetBufferPointer()) : hr_text(hr);
            throw std::runtime_error(std::string("D3DCompile(") + name + "): " + m);
        }
        D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
        pd.pRootSignature = rootSig.Get();
        pd.CS = {cs->GetBufferPointer(), cs->GetBufferSize()};
        ComPtr<ID3D12PipelineState> pso;
        check(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso)), "CreateComputePipelineState");
        return pso;
    }

    void create_pipeline() {
        D3D12_DESCRIPTOR_RANGE srv{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
        D3D12_DESCRIPTOR_RANGE uav{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3, 0, 0, 0};
        D3D12_ROOT_PARAMETER rp[3]{};
        rp[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        rp[0].Constants = {0, 0, 4};
        rp[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[1].DescriptorTable = {1, &srv};
        rp[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        rp[2].DescriptorTable = {1, &uav};
        for (auto& p : rp) p.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
        D3D12_ROOT_SIGNATURE_DESC rsd{3, rp, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
        ComPtr<ID3DBlob> blob, err;
        check(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err), "SerializeRootSignature");
        check(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rootSig)),
              "CreateRootSignature");
        packPso = compute_pso(kPackHlsl, "pack");
        unpackPso = compute_pso(kUnpackHlsl, "unpack");
        zeroPso = compute_pso(kZeroHlsl, "zero");

        // The two slots past the out-plane UAVs pad tables that start near
        // the end, so every table reads three descriptors inside the heap.
        const UINT slots = outUavSlot() + 3 + 2;
        D3D12_DESCRIPTOR_HEAP_DESC hd{D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, slots,
                                      D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, 0};
        check(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)), "CreateDescriptorHeap");
        inc = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

        auto make_srv = [&](ID3D12Resource* r, DXGI_FORMAT f, UINT slot) {
            D3D12_SHADER_RESOURCE_VIEW_DESC d{};
            d.Format = f;
            d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
            d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
            d.Texture2D.MipLevels = 1;
            dev->CreateShaderResourceView(r, &d, cpu(slot));
        };
        auto make_uav = [&](ID3D12Resource* r, DXGI_FORMAT f, UINT slot) {
            D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
            d.Format = f;
            d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
            dev->CreateUnorderedAccessView(r, nullptr, &d, cpu(slot));
        };
        for (UINT p = 0; p < 3; ++p) make_srv(inPlanes[p].Get(), DXGI_FORMAT_R8_UNORM, kInR + p);
        make_uav(color.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, kColorUav);
        make_uav(mv.Get(), DXGI_FORMAT_R16G16_FLOAT, kMvUav);
        make_uav(depth.Get(), DXGI_FORMAT_R32_FLOAT, kDepthUav);
        for (uint32_t i = 0; i < count; ++i) make_srv(outs[i].Get(), DXGI_FORMAT_R8G8B8A8_UNORM, kOutSrv + i);
        for (UINT p = 0; p < 3; ++p) make_uav(outPlanes[p].Get(), DXGI_FORMAT_R8_UNORM, outUavSlot() + p);
        // Padding slots get a valid (unused) view too.
        make_uav(outPlanes[0].Get(), DXGI_FORMAT_R8_UNORM, outUavSlot() + 3);
        make_uav(outPlanes[0].Get(), DXGI_FORMAT_R8_UNORM, outUavSlot() + 4);
    }

    void bind(ID3D12PipelineState* pso, UINT srvSlot, UINT uavSlot) {
        ID3D12DescriptorHeap* heaps[] = {heap.Get()};
        list->SetDescriptorHeaps(1, heaps);
        list->SetComputeRootSignature(rootSig.Get());
        list->SetPipelineState(pso);
        const uint32_t consts[4] = {w, h, 0, 0};
        list->SetComputeRoot32BitConstants(0, 4, consts, 0);
        list->SetComputeRootDescriptorTable(1, gpu(srvSlot));
        list->SetComputeRootDescriptorTable(2, gpu(uavSlot));
    }

    void dispatch() { list->Dispatch((w + 7) / 8, (h + 7) / 8, 1); }

    void clear_guides() {
        begin();
        bind(zeroPso.Get(), kInR, kMvUav);
        dispatch();
        D3D12_RESOURCE_BARRIER b[2] = {transition(mv.Get(), kUav, kSrv), transition(depth.Get(), kUav, kSrv)};
        list->ResourceBarrier(2, b);
        submit();
        wait_gpu();
    }

    void init_ngx(const std::wstring& runtimeDir, const std::wstring& logDir, uint32_t& mfMax) {
        const wchar_t* paths[] = {runtimeDir.c_str()};
        NVSDK_NGX_FeatureCommonInfo info{};
        info.PathListInfo.Path = paths;
        info.PathListInfo.Length = 1;
        info.LoggingInfo.MinimumLoggingLevel =
            env_set("DLSSG_PROBE_TRACE") ? NVSDK_NGX_LOGGING_LEVEL_ON : NVSDK_NGX_LOGGING_LEVEL_OFF;
        check_ngx(NVSDK_NGX_D3D12_Init_with_ProjectID(kProjectId, NVSDK_NGX_ENGINE_TYPE_CUSTOM, "0.1",
                                                      logDir.c_str(), dev.Get(), &info),
                  "NVSDK_NGX_D3D12_Init_with_ProjectID");
        ngxUp = true;
        check_ngx(NVSDK_NGX_D3D12_GetCapabilityParameters(&params), "GetCapabilityParameters");

        int available = 0;
        if (NVSDK_NGX_FAILED(params->Get(NVSDK_NGX_Parameter_FrameGeneration_Available, &available)) || !available) {
            int needsDriver = 0;
            params->Get(NVSDK_NGX_Parameter_FrameGeneration_NeedsUpdatedDriver, &needsDriver);
            throw std::runtime_error(std::string("DLSS Frame Generation not available on this GPU/driver") +
                                     (needsDriver ? " (driver update needed)" : ""));
        }
        unsigned int m = 0;
        params->Get(NVSDK_NGX_DLSSG_Parameter_MultiFrameCountMax, &m);
        if (m == 0) throw std::runtime_error("DLSS Frame Generation reports no generated frames on this GPU");
        mfMax = m;
        // Capped, not refused: RTX 40 reports 1 (2x only), RTX 50 reports 5
        // (up to 6x). A 3x profile on a 40-series card should interpolate at
        // 2x, not stop interpolating with mpv saying "could not init VS".
        if (count > m) count = m;
    }

    void create_feature() {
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
        cp.NativeBackbufferFormat = DXGI_FORMAT_R8G8B8A8_UNORM;
        cp.RenderWidth = w;
        cp.RenderHeight = h;
        cp.DynamicResolutionScaling = false;
        begin();
        check_ngx(NGX_D3D12_CREATE_DLSSG(list.Get(), 1, 1, &fg, params, &cp), "NGX_D3D12_CREATE_DLSSG");
        submit();
        wait_gpu();
    }

    void evaluate(ID3D12Resource* out, uint32_t index, bool reset) {
        NVSDK_NGX_D3D12_DLSSG_Eval_Params ep{};
        ep.pBackbuffer = color.Get();
        ep.pDepth = depth.Get();
        ep.pMVecs = mv.Get();
        ep.pOutputInterpFrame = out;

        NVSDK_NGX_DLSSG_Opt_Eval_Params op{};
        op.multiFrameCount = count;
        op.multiFrameIndex = index;
        // A still camera. The matrices only have to be a consistent
        // perspective projection and its inverse.
        const float n = 0.1f, f = 1000.0f;
        const float aspect = static_cast<float>(w) / static_cast<float>(h);
        const float zs = f / (f - n), zt = -n * zs;
        const float proj[4][4] = {{1.0f / aspect, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, zs, 1}, {0, 0, zt, 0}};
        const float inv[4][4] = {{aspect, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 0, 1.0f / zt}, {0, 0, 1, -zs / zt}};
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) {
                const float id = r == c ? 1.0f : 0.0f;
                op.cameraViewToClip[r][c] = proj[r][c];
                op.clipToCameraView[r][c] = inv[r][c];
                op.clipToLensClip[r][c] = id;
                op.clipToPrevClip[r][c] = id;
                op.prevClipToClip[r][c] = id;
            }
        op.mvecScale[0] = 1.0f / static_cast<float>(w);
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
        op.motionVectorsInvalidValue = 3.402823466e38f;
        op.backbufferSubrectSize = {w, h};
        op.outputInterpSubrectSize = {w, h};
        op.mvecsSubrectSize = {w, h};
        op.depthSubrectSize = {w, h};
        params->Set(NVSDK_NGX_DLSSG_Parameter_BackbufferFrameID, static_cast<unsigned long long>(frameId));
        check_ngx(NGX_D3D12_EVALUATE_DLSSG(list.Get(), fg, params, &ep, &op), "NGX_D3D12_EVALUATE_DLSSG");
    }

    ~Impl() {
        if (queue && fence && evt) {
            try { wait_gpu(); } catch (...) {}
        }
        if (fg) NVSDK_NGX_D3D12_ReleaseFeature(fg);
        if (params) NVSDK_NGX_D3D12_DestroyParameters(params);
        if (ngxUp) NVSDK_NGX_D3D12_Shutdown1(dev.Get());
        if (evt) CloseHandle(evt);
    }
};

Interpolator::Interpolator(uint32_t width, uint32_t height, uint32_t multi, const std::wstring& runtimeDir,
                           const std::wstring& logDir)
    : impl_(nullptr), width_(width), height_(height), multi_(multi) {
    if (multi < 2) throw std::invalid_argument("multi must be >= 2");
    impl_ = new Impl;
    Impl& m = *impl_;
    try {
        m.w = width;
        m.h = height;
        m.count = multi - 1;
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

        // Before anything sized by the generated-frame count: NGX may lower it.
        trace("init_ngx");
        m.init_ngx(runtimeDir, logDir, mfMax_);
        multi_ = m.count + 1;

        constexpr auto uavFlag = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        for (auto& p : m.inPlanes) p = m.texture(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_NONE, kSrv);
        m.color = m.texture(DXGI_FORMAT_R8G8B8A8_UNORM, uavFlag, kSrv);
        m.mv = m.texture(DXGI_FORMAT_R16G16_FLOAT, uavFlag, kUav);
        m.depth = m.texture(DXGI_FORMAT_R32_FLOAT, uavFlag, kUav);
        for (uint32_t i = 0; i < m.count; ++i) m.outs.push_back(m.texture(DXGI_FORMAT_R8G8B8A8_UNORM, uavFlag, kUav));
        for (auto& p : m.outPlanes) p = m.texture(DXGI_FORMAT_R8_UNORM, uavFlag, kUav);

        const D3D12_RESOURCE_DESC pd = m.inPlanes[0]->GetDesc();
        UINT64 planeBytes = 0;
        m.dev->GetCopyableFootprints(&pd, 0, 1, 0, &m.planeFp, nullptr, nullptr, &planeBytes);
        m.planeSlot = align_up(planeBytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
        m.upload = m.buffer(D3D12_HEAP_TYPE_UPLOAD, m.planeSlot * 3, D3D12_RESOURCE_STATE_GENERIC_READ);
        check(m.upload->Map(0, nullptr, reinterpret_cast<void**>(&m.uploadPtr)), "Map(upload)");
        m.readback = m.buffer(D3D12_HEAP_TYPE_READBACK, m.planeSlot * 3 * m.count, kCopyDst);
        check(m.readback->Map(0, nullptr, reinterpret_cast<void**>(&m.readbackPtr)), "Map(readback)");

        D3D12_QUERY_HEAP_DESC qh{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2, 0};
        check(m.dev->CreateQueryHeap(&qh, IID_PPV_ARGS(&m.queries)), "CreateQueryHeap");
        m.queryReadback = m.buffer(D3D12_HEAP_TYPE_READBACK, 2 * sizeof(uint64_t), kCopyDst);
        check(m.queue->GetTimestampFrequency(&m.tsFreq), "GetTimestampFrequency");

        trace("create_pipeline");
        m.create_pipeline();
        m.clear_guides();
        trace("create_feature");
        m.create_feature();
        trace("ready");
    } catch (...) {
        delete impl_;
        impl_ = nullptr;
        throw;
    }
}

Interpolator::~Interpolator() { delete impl_; }

bool Interpolator::push(const Planes& in, bool reset, const Sink& sink, Timings* t) {
    Impl& m = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    const bool fresh = reset || !m.havePrev;
    const UINT pitch = m.planeFp.Footprint.RowPitch;

    // 1. Plane rows into the upload heap: plain copies, no per-pixel work.
    for (int p = 0; p < 3; ++p) {
        uint8_t* dst = m.uploadPtr + m.planeSlot * p;
        const uint8_t* src = in.data[p];
        for (uint32_t y = 0; y < m.h; ++y) std::memcpy(dst + size_t(y) * pitch, src + y * in.stride[p], m.w);
    }
    const double uploadMs = ms_since(t0);

    m.begin();
    m.list->EndQuery(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0);
    {
        D3D12_RESOURCE_BARRIER b[3];
        for (int p = 0; p < 3; ++p) b[p] = transition(m.inPlanes[p].Get(), kSrv, kCopyDst);
        m.list->ResourceBarrier(3, b);
        for (int p = 0; p < 3; ++p) {
            D3D12_TEXTURE_COPY_LOCATION dst{m.inPlanes[p].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
            dst.SubresourceIndex = 0;
            D3D12_TEXTURE_COPY_LOCATION src{m.upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
            src.PlacedFootprint = m.planeFp;
            src.PlacedFootprint.Offset = m.planeSlot * p;
            m.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
        }
        D3D12_RESOURCE_BARRIER toPack[4] = {
            transition(m.inPlanes[0].Get(), kCopyDst, kSrv), transition(m.inPlanes[1].Get(), kCopyDst, kSrv),
            transition(m.inPlanes[2].Get(), kCopyDst, kSrv), transition(m.color.Get(), kSrv, kUav)};
        m.list->ResourceBarrier(4, toPack);
    }

    // 2. Planes -> RGBA backbuffer.
    m.bind(m.packPso.Get(), kInR, kColorUav);
    m.dispatch();
    {
        auto b = transition(m.color.Get(), kUav, kSrv);
        m.list->ResourceBarrier(1, &b);
    }

    // 3. One evaluate per generated frame.
    for (uint32_t i = 0; i < m.count; ++i) m.evaluate(m.outs[i].Get(), i + 1, fresh);

    // 4. Each generated frame back to planes, and into the readback heap.
    if (!fresh) {
        for (uint32_t i = 0; i < m.count; ++i) {
            auto b = transition(m.outs[i].Get(), kUav, kSrv);
            m.list->ResourceBarrier(1, &b);
            m.bind(m.unpackPso.Get(), kOutSrv + i, m.outUavSlot());
            m.dispatch();
            D3D12_RESOURCE_BARRIER toCopy[4] = {transition(m.outPlanes[0].Get(), kUav, kCopySrc),
                                                transition(m.outPlanes[1].Get(), kUav, kCopySrc),
                                                transition(m.outPlanes[2].Get(), kUav, kCopySrc),
                                                transition(m.outs[i].Get(), kSrv, kUav)};
            m.list->ResourceBarrier(4, toCopy);
            for (int p = 0; p < 3; ++p) {
                D3D12_TEXTURE_COPY_LOCATION src{m.outPlanes[p].Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
                src.SubresourceIndex = 0;
                D3D12_TEXTURE_COPY_LOCATION dst{m.readback.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
                dst.PlacedFootprint = m.planeFp;
                dst.PlacedFootprint.Offset = m.planeSlot * (3 * i + p);
                m.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
            }
            D3D12_RESOURCE_BARRIER back[3] = {transition(m.outPlanes[0].Get(), kCopySrc, kUav),
                                              transition(m.outPlanes[1].Get(), kCopySrc, kUav),
                                              transition(m.outPlanes[2].Get(), kCopySrc, kUav)};
            m.list->ResourceBarrier(3, back);
        }
    }
    m.list->EndQuery(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 1);
    m.list->ResolveQueryData(m.queries.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, m.queryReadback.Get(), 0);
    m.submit();
    m.wait_gpu();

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

    const auto tr = std::chrono::steady_clock::now();
    if (!fresh)
        for (uint32_t i = 0; i < m.count; ++i)
            for (int p = 0; p < 3; ++p) sink(i, p, m.readbackPtr + m.planeSlot * (3 * i + p), pitch);
    const double readbackMs = ms_since(tr);

    m.havePrev = true;
    ++m.frameId;
    if (t) {
        t->uploadMs = uploadMs;
        t->gpuMs = gpuMs;
        t->readbackMs = readbackMs;
        t->totalMs = ms_since(t0);
    }
    return !fresh;
}

}  // namespace dlssg_probe
