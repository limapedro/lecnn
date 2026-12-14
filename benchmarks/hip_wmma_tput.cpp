// Raw WMMA throughput probe (register-only loop) via hiprtc.
// Compares wave32 WMMA issue rate against our Vulkan coop-matrix GEMM numbers
// (Vulkan subgroupSize=64 on this driver). If wave32 is much faster, a ROCm
// (hiprtc) backend for GEMM conv becomes attractive despite hipcc host breakage.
//
// Build (from repo root, MSVC):
//   cl /EHsc /D__HIP_PLATFORM_AMD__=1 /I <ROCM_SDK>\include benchmarks\hip_wmma_tput.cpp
//      /Fe:benchmarks\hip_wmma_tput.exe <ROCM_SDK>\lib\amdhip64.lib <ROCM_SDK>\lib\hiprtc.lib
// where <ROCM_SDK> = ...\site-packages\_rocm_sdk_core (see hip_wmma_probe.cpp).
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>

static const char* kKernel = R"(
typedef __fp16 hvec16 __attribute__((vector_size(16 * sizeof(__fp16))));
typedef float fvec8 __attribute__((vector_size(8 * sizeof(float))));
// Each warp: fragments filled once, then ITERS dependent WMMA accumulates.
// Dependent chain measures issue-to-issue latency*throughput of one pipeline.
extern "C" __global__ void wmma_loop(float* out, int iters) {
    hvec16 a, b;
    for (int i = 0; i < 16; i++) { a[i] = (__fp16)1.0f; b[i] = (__fp16)1.0f; }
    fvec8 c = {0,0,0,0,0,0,0,0};
    for (int i = 0; i < iters; i++) {
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
    }
    if (c[0] == 12345.0f) out[threadIdx.x] = c[0]; // never true; keeps acc live
}
)";

int main() {
    hiprtcProgram prog;
    hiprtcResult r = hiprtcCreateProgram(&prog, kKernel, "tput.cpp", 0, NULL, NULL);
    if (r != HIPRTC_SUCCESS) { printf("create failed %d\n", (int)r); return 1; }
    const char* opts[] = { "--offload-arch=gfx1102" };
    r = hiprtcCompileProgram(prog, 1, opts);
    if (r != HIPRTC_SUCCESS) {
        size_t sz = 0; hiprtcGetProgramLogSize(prog, &sz);
        char* log = (char*)malloc(sz + 1); hiprtcGetProgramLog(prog, log);
        printf("compile failed:\n%s\n", log);
        return 2;
    }
    size_t cs = 0; hiprtcGetCodeSize(prog, &cs);
    void* cubin = malloc(cs); hiprtcGetCode(prog, (char*)cubin);
    hipModule_t mod; hipModuleLoadData(&mod, cubin);
    hipFunction_t fn; hipModuleGetFunction(&fn, mod, "wmma_loop");
    float* dout; hipMalloc(&dout, 4096);
    const int blocks = 256, iters = 200000;
    int iters_v = iters;
    // warmup
    void* args[] = { &dout, &iters_v };
    hipModuleLaunchKernel(fn, blocks, 1, 1, 32, 1, 1, 0, 0, args, 0);
    hipDeviceSynchronize();
    struct timespec t0, t1;
    timespec_get(&t0, TIME_UTC);
    hipModuleLaunchKernel(fn, blocks, 1, 1, 32, 1, 1, 0, 0, args, 0);
    hipDeviceSynchronize();
    timespec_get(&t1, TIME_UTC);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    // FLOPs: blocks * iters * (2*16*16*16) ; dependent chain per warp
    double flops = (double)blocks * iters * 2.0 * 16 * 16 * 16;
    printf("wave32 WMMA dependent-loop: %d blocks x %d iters in %.2f ms -> %.2f TFLOPS (issue-bound, 1 chain/warp)\n",
           blocks, iters, ms, flops / ms / 1e9);
    return 0;
}
