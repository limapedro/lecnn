#include "rocm_backend_internal.h"
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* All kernels are JIT-compiled with hiprtc at context creation (the hipcc
 * host pass is currently broken by a VS18-vs-ROCm <cmath> conflict on
 * Windows; hiprtc device-only compilation avoids it entirely). */
static const char* kKernels = R"(
extern "C" __global__ void convert_f32_to_f16(const float* in, unsigned short* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2half(in[i]);
}
extern "C" __global__ void convert_f16_to_f32(const unsigned short* in, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(in[i]);
}
extern "C" __global__ void k_relu(float* x, unsigned long long n, float alpha) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (x[i] < 0.0f) x[i] *= alpha;
}
extern "C" __global__ void k_add(const float* a, const float* b, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] + b[i];
}
extern "C" __global__ void k_mul(const float* a, const float* b, float* out, unsigned long long n) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] * b[i];
}
extern "C" __global__ void k_clamp(float* x, unsigned long long n, float lo, float hi) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] = fminf(fmaxf(x[i], lo), hi);
}
extern "C" __global__ void k_pixelshuffle(const float* in, float* out,
                                          unsigned int N, unsigned int Cin, unsigned int H, unsigned int W,
                                          unsigned int r) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int Cout = Cin / (r * r);
    unsigned int HWo = H * r * W * r;
    unsigned int total = N * Cout * HWo;
    if (idx >= total) return;
    unsigned int ox = idx % (W * r);
    unsigned int t = idx / (W * r);
    unsigned int oy = t % (H * r);
    unsigned int nc = t / (H * r);
    unsigned int co = nc % Cout;
    unsigned int n = nc / Cout;
    unsigned int ic = ((co * r) + (oy % r)) * r + (ox % r);
    out[idx] = in[((n * Cin + ic) * H + oy / r) * W + ox / r];
}
#include <rocwmma/rocwmma.hpp>
extern "C" __global__ void conv_gemm_f16(const __half* W, const __half* X, float* C,
                                         int cout, int hwout, int ktot, int cin, int hin, int win,
                                         int hout, int wout, int kh, int kw, int ph, int pw) {
    __shared__ __half As[64 * 16];
    __shared__ __half Bs[16 * 64];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = (warp >> 1) * 32;
    const int wn = (warp & 1) * 32;
    const int m0 = blockIdx.x * 64;
    const int n0 = blockIdx.y * 64;
    rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) rocwmma::fill_fragment(acc[i][j], 0.0f);
    rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, __half, rocwmma::row_major> Af;
    rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, __half, rocwmma::row_major> Bf;
    for (int k0 = 0; k0 < ktot; k0 += 16) {
        for (int idx = tid; idx < 1024; idx += 128) {
            int m = idx >> 4, kk = idx & 15;
            As[m * 16 + kk] = W[(m0 + m) * ktot + k0 + kk];
        }
        for (int idx = tid; idx < 1024; idx += 128) {
            int kk = idx >> 6, nn = idx & 63;
            int kg = k0 + kk;
            int ic = kg / (kh * kw);
            int s = kg - ic * kh * kw;
            int ky = s / kw, kx = s - ky * kw;
            int pix = n0 + nn;
            int oy = pix / wout, ox = pix - oy * wout;
            int iy = oy - ph + ky, ix = ox - pw + kx;
            __half v = __half(0.0f);
            if (iy >= 0 && ix >= 0 && iy < hin && ix < win)
                v = X[(ic * hin + iy) * win + ix];
            Bs[kk * 64 + nn] = v;
        }
        __syncthreads();
        for (int mi = 0; mi < 2; mi++) {
            rocwmma::load_matrix_sync(Af, &As[(wm + mi * 16) * 16], 16);
            for (int ni = 0; ni < 2; ni++) {
                rocwmma::load_matrix_sync(Bf, &Bs[wn + ni * 16], 64);
                rocwmma::mma_sync(acc[mi][ni], Af, Bf, acc[mi][ni]);
            }
        }
        __syncthreads();
    }
    for (int mi = 0; mi < 2; mi++)
        for (int ni = 0; ni < 2; ni++)
            rocwmma::store_matrix_sync(C + (m0 + wm + mi * 16) * hwout + n0 + wn + ni * 16, acc[mi][ni], hwout, rocwmma::mem_row_major);
}
extern "C" __global__ void k_bias_add(float* x, const float* b, unsigned long long n, unsigned int hw) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    x[i] += b[i / hw];
}
extern "C" __global__ void k_copy_bytes(unsigned char* dst, unsigned long long dst_off,
                                        const unsigned char* src, unsigned long long src_off,
                                        unsigned long long nbytes) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nbytes) return;
    dst[dst_off + i] = src[src_off + i];
}
)";

struct rocm_ctx {
    hipModule_t module;
    hipFunction_t fn_convert32, fn_convert16, fn_relu, fn_add, fn_mul, fn_clamp, fn_ps, fn_copy, fn_convgemm, fn_biasadd;
    hip_buffer_t* all;
    hipEvent_t ev_start, ev_stop;
    double last_gpu_ms;
    char arch[32];
};

static hipFunction_t get_fn(hipModule_t mod, const char* name) {
    hipFunction_t fn = NULL;
    if (hipModuleGetFunction(&fn, mod, name) != hipSuccess) return NULL;
    return fn;
}

rocm_ctx* rocm_create_ctx(char* name_out, size_t name_cap) {
    rocm_ctx* c = (rocm_ctx*)calloc(1, sizeof(rocm_ctx));
    if (!c) return NULL;
    int dev = 0;
    if (hipSetDevice(dev) != hipSuccess) { free(c); return NULL; }
    hipDeviceProp_t props;
    if (hipGetDeviceProperties(&props, dev) != hipSuccess) { free(c); return NULL; }
    if (name_out && name_cap) snprintf(name_out, name_cap, "%s (ROCm/HIP, %s)", props.name, props.gcnArchName);
    snprintf(c->arch, sizeof(c->arch), "%s", props.gcnArchName);
    /* strip any :sramecc/+:xnack suffixes for hiprtc --offload-arch */
    for (char* p = c->arch; *p; p++) if (*p == ':') { *p = '\0'; break; }
    char arch_opt[64];
    snprintf(arch_opt, sizeof(arch_opt), "--offload-arch=%s", c->arch);
    char inc_opt[512];
    snprintf(inc_opt, sizeof(inc_opt), "-I%s", LEC_ROCWMMA_INCLUDE_DIR);
    char inc_opt2[512];
    snprintf(inc_opt2, sizeof(inc_opt2), "-I%s", LEC_ROCM_SDK_INCLUDE);
    hiprtcProgram prog;
    if (hiprtcCreateProgram(&prog, kKernels, "lecnn_kernels.cpp", 0, NULL, NULL) != HIPRTC_SUCCESS) { free(c); return NULL; }
    const char* opts[] = { arch_opt, inc_opt, inc_opt2, "-std=c++17" };
    hiprtcResult r = hiprtcCompileProgram(prog, 4, opts);
    if (r != HIPRTC_SUCCESS) {
        size_t sz = 0; hiprtcGetProgramLogSize(prog, &sz);
        char* log = (char*)malloc(sz + 1);
        hiprtcGetProgramLog(prog, log);
        fprintf(stderr, "[lecnn-rocm] hiprtc compile failed:\n%s\n", log);
        free(log); free(c); return NULL;
    }
    size_t csz = 0; hiprtcGetCodeSize(prog, &csz);
    void* cubin = malloc(csz);
    hiprtcGetCode(prog, (char*)cubin);
    if (hipModuleLoadData(&c->module, cubin) != hipSuccess) { free(cubin); free(c); return NULL; }
    free(cubin);
    c->fn_convert32 = get_fn(c->module, "convert_f32_to_f16");
    c->fn_convert16 = get_fn(c->module, "convert_f16_to_f32");
    c->fn_relu = get_fn(c->module, "k_relu");
    c->fn_add = get_fn(c->module, "k_add");
    c->fn_mul = get_fn(c->module, "k_mul");
    c->fn_clamp = get_fn(c->module, "k_clamp");
    c->fn_ps = get_fn(c->module, "k_pixelshuffle");
    c->fn_copy = get_fn(c->module, "k_copy_bytes");
    c->fn_convgemm = get_fn(c->module, "conv_gemm_f16");
    c->fn_biasadd = get_fn(c->module, "k_bias_add");
    if (!c->fn_convert32 || !c->fn_convert16 || !c->fn_relu || !c->fn_add || !c->fn_mul || !c->fn_clamp || !c->fn_ps || !c->fn_copy) {
        fprintf(stderr, "[lecnn-rocm] missing kernel symbols\n");
        rocm_destroy_ctx(c); return NULL;
    }
    hipEventCreate(&c->ev_start);
    hipEventCreate(&c->ev_stop);
    return c;
}
void rocm_destroy_ctx(rocm_ctx* c) {
    if (!c) return;
    hip_buffer_t* b = c->all;
    while (b) { hip_buffer_t* nx = b->next_all; hipFree(b->ptr); free(b); b = nx; }
    if (c->ev_start) hipEventDestroy(c->ev_start);
    if (c->ev_stop) hipEventDestroy(c->ev_stop);
    if (c->module) hipModuleUnload(c->module);
    free(c);
}
hip_buffer_t* rocm_buffer_acquire(rocm_ctx* c, size_t bytes) {
    if (!c) return NULL;
    for (hip_buffer_t* b = c->all; b; b = b->next_all)
        if (!b->in_use && b->size == bytes) { b->in_use = 1; return b; }
    hip_buffer_t* b = (hip_buffer_t*)calloc(1, sizeof(hip_buffer_t));
    if (!b) return NULL;
    if (hipMalloc(&b->ptr, bytes ? bytes : 1) != hipSuccess) { free(b); return NULL; }
    b->size = bytes; b->in_use = 1; b->next_all = c->all; c->all = b;
    return b;
}
void rocm_buffer_release(rocm_ctx* c, hip_buffer_t* b) { (void)c; if (b) b->in_use = 0; }
lecnn_status rocm_upload(rocm_ctx* c, hip_buffer_t* dst, const void* host, size_t bytes) {
    (void)c;
    return hipMemcpy(dst->ptr, host, bytes, hipMemcpyHostToDevice) == hipSuccess ? LECNN_OK : LECNN_ERR_BACKEND;
}
lecnn_status rocm_download(rocm_ctx* c, const hip_buffer_t* src, void* host, size_t bytes) {
    (void)c;
    return hipMemcpy(host, src->ptr, bytes, hipMemcpyDeviceToHost) == hipSuccess ? LECNN_OK : LECNN_ERR_BACKEND;
}
lecnn_status rocm_timing_start(rocm_ctx* c) { return hipEventRecord(c->ev_start, 0) == hipSuccess ? LECNN_OK : LECNN_ERR_BACKEND; }
lecnn_status rocm_timing_stop(rocm_ctx* c) {
    if (hipEventRecord(c->ev_stop, 0) != hipSuccess) return LECNN_ERR_BACKEND;
    if (hipDeviceSynchronize() != hipSuccess) return LECNN_ERR_BACKEND;
    float ms = 0;
    hipEventElapsedTime(&ms, c->ev_start, c->ev_stop);
    c->last_gpu_ms = ms;
    return LECNN_OK;
}
double rocm_last_gpu_ms(rocm_ctx* c) { return c ? c->last_gpu_ms : 0.0; }

static lecnn_status launch1d(rocm_ctx* c, hipFunction_t fn, uint64_t n, void** args) {
    (void)c;
    uint32_t blocks = (uint32_t)((n + 255) / 256);
    if (!blocks) blocks = 1;
    return hipModuleLaunchKernel(fn, blocks, 1, 1, 256, 1, 1, 0, 0, args, 0) == hipSuccess ? LECNN_OK : LECNN_ERR_BACKEND;
}
lecnn_status rocm_dispatch_convert_f32_to_f16(rocm_ctx* c, hip_buffer_t* in, hip_buffer_t* out, uint64_t n) {
    void* args[] = { &in->ptr, &out->ptr, &n };
    return launch1d(c, c->fn_convert32, n, args);
}
lecnn_status rocm_dispatch_convert_f16_to_f32(rocm_ctx* c, hip_buffer_t* in, hip_buffer_t* out, uint64_t n) {
    void* args[] = { &in->ptr, &out->ptr, &n };
    return launch1d(c, c->fn_convert16, n, args);
}
lecnn_status rocm_dispatch_relu(rocm_ctx* c, hip_buffer_t* buf, uint64_t n, float alpha) {
    void* p = buf->ptr;
    void* args[] = { &p, &n, &alpha };
    return launch1d(c, c->fn_relu, n, args);
}
lecnn_status rocm_dispatch_add(rocm_ctx* c, hip_buffer_t* a, hip_buffer_t* b, hip_buffer_t* out, uint64_t n) {
    void* args[] = { &a->ptr, &b->ptr, &out->ptr, &n };
    return launch1d(c, c->fn_add, n, args);
}
lecnn_status rocm_dispatch_mul(rocm_ctx* c, hip_buffer_t* a, hip_buffer_t* b, hip_buffer_t* out, uint64_t n) {
    void* args[] = { &a->ptr, &b->ptr, &out->ptr, &n };
    return launch1d(c, c->fn_mul, n, args);
}
lecnn_status rocm_dispatch_clamp(rocm_ctx* c, hip_buffer_t* buf, uint64_t n, float lo, float hi) {
    void* p = buf->ptr;
    void* args[] = { &p, &n, &lo, &hi };
    return launch1d(c, c->fn_clamp, n, args);
}
lecnn_status rocm_dispatch_pixelshuffle(rocm_ctx* c, hip_buffer_t* in, hip_buffer_t* out,
                                        uint32_t n_, uint32_t cin, uint32_t h, uint32_t w, uint32_t r) {
    void* args[] = { &in->ptr, &out->ptr, &n_, &cin, &h, &w, &r };
    uint64_t total = (uint64_t)n_ * (cin / (r * r)) * h * r * w * r;
    return launch1d(c, c->fn_ps, total, args);
}
lecnn_status rocm_dispatch_conv_gemm_f16(rocm_ctx* c, hip_buffer_t* w, hip_buffer_t* x, hip_buffer_t* out,
                                         uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                         uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw) {
    if (!c->fn_convgemm) return LECNN_ERR_UNSUPPORTED;
    uint32_t ktot = cin * kh * kw, hwout = hout * wout;
    if ((cout % 64) || (hwout % 64) || (ktot % 16)) return LECNN_ERR_UNSUPPORTED;
    int32_t iph = ph, ipw = pw;
    int icin = (int)cin, ihin = (int)hin, iwin = (int)win, ihout = (int)hout, iwout = (int)wout;
    int ictot = (int)ktot, ihw = (int)hwout, icout = (int)cout, ikh = (int)kh, ikw = (int)kw;
    void* args[] = { &w->ptr, &x->ptr, &out->ptr, &icout, &ihw, &ictot, &icin, &ihin, &iwin, &ihout, &iwout, &ikh, &ikw, &iph, &ipw };
    return hipModuleLaunchKernel(c->fn_convgemm, cout / 64, hwout / 64, 1, 128, 1, 1, 0, 0, args, 0) == hipSuccess ? LECNN_OK : LECNN_ERR_BACKEND;
}
lecnn_status rocm_dispatch_bias_add(rocm_ctx* c, hip_buffer_t* data, hip_buffer_t* bias, uint64_t n, uint32_t hw) {
    if (!c->fn_biasadd) return LECNN_ERR_UNSUPPORTED;
    void* dp = data->ptr; void* bp = bias->ptr;
    void* args[] = { &dp, &bp, &n, &hw };
    return launch1d(c, c->fn_biasadd, n, args);
}
lecnn_status rocm_dispatch_copy_bytes(rocm_ctx* c, hip_buffer_t* dst, size_t dst_off,
                                      const hip_buffer_t* src, size_t src_off, size_t bytes) {
    void* dp = dst->ptr; void* sp = src->ptr;
    uint64_t doff = dst_off, soff = src_off, nb = bytes;
    void* args[] = { &dp, &doff, &sp, &soff, &nb };
    return launch1d(c, c->fn_copy, bytes, args);
}
