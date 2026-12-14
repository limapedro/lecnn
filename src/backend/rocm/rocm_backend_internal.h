#pragma once
#include "lecnn/tensor.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct rocm_ctx rocm_ctx;
typedef struct hip_buffer {
    void* ptr;
    size_t size;
    int in_use;
    struct hip_buffer* next_all;
} hip_buffer_t;

rocm_ctx* rocm_create_ctx(char* name_out, size_t name_cap);
void rocm_destroy_ctx(rocm_ctx* ctx);
hip_buffer_t* rocm_buffer_acquire(rocm_ctx* ctx, size_t bytes);
void rocm_buffer_release(rocm_ctx* ctx, hip_buffer_t* b);
lecnn_status rocm_upload(rocm_ctx* ctx, hip_buffer_t* dst, const void* host, size_t bytes);
lecnn_status rocm_download(rocm_ctx* ctx, const hip_buffer_t* src, void* host, size_t bytes);
lecnn_status rocm_timing_start(rocm_ctx* ctx);
lecnn_status rocm_timing_stop(rocm_ctx* ctx); /* syncs; sets last_gpu_ms */
double rocm_last_gpu_ms(rocm_ctx* ctx);

lecnn_status rocm_dispatch_convert_f32_to_f16(rocm_ctx* ctx, hip_buffer_t* in, hip_buffer_t* out, uint64_t n);
lecnn_status rocm_dispatch_convert_f16_to_f32(rocm_ctx* ctx, hip_buffer_t* in, hip_buffer_t* out, uint64_t n);
lecnn_status rocm_dispatch_relu(rocm_ctx* ctx, hip_buffer_t* buf, uint64_t n, float alpha);
lecnn_status rocm_dispatch_add(rocm_ctx* ctx, hip_buffer_t* a, hip_buffer_t* b, hip_buffer_t* out, uint64_t n);
lecnn_status rocm_dispatch_mul(rocm_ctx* ctx, hip_buffer_t* a, hip_buffer_t* b, hip_buffer_t* out, uint64_t n);
lecnn_status rocm_dispatch_clamp(rocm_ctx* ctx, hip_buffer_t* buf, uint64_t n, float lo, float hi);
lecnn_status rocm_dispatch_pixelshuffle(rocm_ctx* ctx, hip_buffer_t* in, hip_buffer_t* out,
                                        uint32_t n_, uint32_t cin, uint32_t h, uint32_t w, uint32_t r);
lecnn_status rocm_dispatch_copy_bytes(rocm_ctx* ctx, hip_buffer_t* dst, size_t dst_off,
                                      const hip_buffer_t* src, size_t src_off, size_t bytes);
#ifdef __cplusplus
}
#endif
