// Probe: does the RDNA3 INT4 WMMA builtin (__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32)
// exist and run on this RX 7600? hipcc's host pass is broken by a VS18-vs-ROCm
// <cmath> conflict, so this uses hiprtc (device-only JIT) + HIP driver launch.
// Build (MSVC): cl /EHsc benchmarks\hip_wmma_probe.cpp
//   /I %ROCM_SDK%\include %ROCM_SDK%\lib\amdhip64.lib %ROCM_SDK%\lib\hiprtc.lib
// where %ROCM_SDK% = python -c "import _rocm_sdk_core" path (see benchmarks/README in file).
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>

static const char* kKernel = R"(
typedef unsigned int uvec2 __attribute__((vector_size(2 * sizeof(unsigned int))));
typedef int ivec8 __attribute__((vector_size(8 * sizeof(int))));
extern "C" __global__ void probe_iu4(const unsigned int* A, const unsigned int* B, int* C) {
    uvec2 a = { A[threadIdx.x * 2], A[threadIdx.x * 2 + 1] };
    uvec2 b = { B[threadIdx.x * 2], B[threadIdx.x * 2 + 1] };
    ivec8 c = {0,0,0,0,0,0,0,0};
    ivec8 r = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, true);
    for (int i = 0; i < 8; i++) C[threadIdx.x * 8 + i] = r[i];
}
)";

static void check(hipError_t e, const char* what) {
    if (e != hipSuccess) { printf("%s failed: %d %s\n", what, (int)e, hipGetErrorString(e)); }
}

int main() {
    hiprtcProgram prog;
    hiprtcResult r = hiprtcCreateProgram(&prog, kKernel, "probe.cpp", 0, NULL, NULL);
    printf("hiprtcCreateProgram=%d\n", (int)r);
    if (r != HIPRTC_SUCCESS) return 1;
    const char* opts[] = { "--offload-arch=gfx1102" };
    r = hiprtcCompileProgram(prog, 1, opts);
    if (r != HIPRTC_SUCCESS) {
        size_t sz = 0; hiprtcGetProgramLogSize(prog, &sz);
        char* log = (char*)malloc(sz + 1);
        hiprtcGetProgramLog(prog, log);
        printf("compile failed (%d):\n%s\n", (int)r, log);
        free(log);
        return 2;
    }
    printf("hiprtc compiled OK (iu4 builtin exists for gfx1102)\n");
    size_t cubinSize = 0;
    hiprtcGetCodeSize(prog, &cubinSize);
    void* cubin = malloc(cubinSize);
    hiprtcGetCode(prog, (char*)cubin);

    uint32_t hA[64], hB[64];
    for (int i = 0; i < 64; i++) { hA[i] = 0x11111111u; hB[i] = 0x11111111u; }
    uint32_t *dA, *dB; int32_t* dC;
    hipMalloc(&dA, sizeof(hA)); hipMalloc(&dB, sizeof(hB)); hipMalloc(&dC, 32 * 8 * sizeof(int32_t));
    hipMemcpy(dA, hA, sizeof(hA), hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, sizeof(hB), hipMemcpyHostToDevice);
    hipMemset(dC, 0, 32 * 8 * sizeof(int32_t));

    hipModule_t mod;
    check(hipModuleLoadData(&mod, cubin), "hipModuleLoadData");
    hipFunction_t fn;
    check(hipModuleGetFunction(&fn, mod, "probe_iu4"), "hipModuleGetFunction");
    void* args[] = { &dA, &dB, &dC };
    check(hipModuleLaunchKernel(fn, 1, 1, 1, 32, 1, 1, 0, 0, args, 0), "hipModuleLaunchKernel");
    hipError_t err = hipDeviceSynchronize();
    printf("run err=%d (%s)\n", (int)err, hipGetErrorString(err));
    int32_t hC[256] = {0};
    hipMemcpy(hC, dC, sizeof(hC), hipMemcpyDeviceToHost);
    long long sum = 0; for (int i = 0; i < 256; i++) sum += hC[i];
    printf("C checksum=%lld first=%d\n", sum, hC[0]);
    return err != hipSuccess;
}
