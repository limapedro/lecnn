#pragma once
#include "lecnn/tensor.h"
#include <vulkan/vulkan.h>
typedef struct vk_ctx vk_ctx;
typedef struct vk_block vk_block;
typedef struct vk_buffer {
    VkBuffer buffer;
    VkDeviceMemory memory;
    size_t size;
    size_t offset; /* byte offset within buffer (sub-allocated) */
    vk_block* blk; /* non-NULL: sub-allocation of a pool block */
    struct vk_buffer* next_free; /* pool freelist link when idle */
    int in_use;
    int retired; /* 1=destroy at batch end (dedicated), 2=quarantined suballoc */
    uint32_t retire_batch; /* batch seq at release; sweepable once that batch completed */
} vk_buffer;
vk_ctx* vk_create_ctx(char* name_out, size_t name_cap);
void vk_destroy_ctx(vk_ctx* ctx);
vk_buffer* vk_buffer_acquire(vk_ctx* ctx, size_t bytes); /* exact-size reuse */
void vk_buffer_release(vk_ctx* ctx, vk_buffer* b);        /* returns to pool */
void vk_buffer_free_all(vk_ctx* ctx);                     /* destroy pool + live */
double vk_last_gpu_ms(vk_ctx* ctx);
void vk_timing_reset(vk_ctx* ctx); /* zero the accumulated GPU time (call before execute) */
lecnn_status vk_batch_begin(vk_ctx* ctx);
lecnn_status vk_batch_end(vk_ctx* ctx);
lecnn_status vk_copy_device(vk_ctx* ctx, vk_buffer* dst, const vk_buffer* src, size_t bytes);
lecnn_status vk_copy_region(vk_ctx* ctx, vk_buffer* dst, size_t dst_off, const vk_buffer* src, size_t src_off, size_t bytes);
lecnn_status vk_upload(vk_ctx* ctx, vk_buffer* dst, const void* host, size_t bytes);
lecnn_status vk_download(vk_ctx* ctx, const vk_buffer* src, void* host, size_t bytes);
/* Download several buffers with ONE submission (offsets/sizes arrays, host = concatenated). */
lecnn_status vk_download_many(vk_ctx* ctx, const vk_buffer** srcs, const size_t* sizes, uint32_t n, void* host);
lecnn_status vk_dispatch_conv(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias,
                              vk_buffer* out, uint32_t n, uint32_t cin, uint32_t h, uint32_t wd,
                              uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                              int32_t ph, int32_t pw, uint32_t relu, uint32_t groups);
lecnn_status vk_dispatch_conv_winograd(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                       uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                       uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                       uint32_t relu, uint32_t groups, uint32_t dil_h, uint32_t dil_w);
lecnn_status vk_dispatch_conv_dil(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                 uint32_t n, uint32_t cin, uint32_t h, uint32_t wd, uint32_t cout,
                                 uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                                 uint32_t relu, uint32_t groups, uint32_t dil_h, uint32_t dil_w);
/* Tiled FP16-input direct conv (dense stride-1): in/w are FP16 buffers,
 * bias+output FP32. Returns UNSUPPORTED when the coop/GEMM prerequisites
 * (shaderFloat16 feature) are absent — pipeline is null then. */
lecnn_status vk_dispatch_conv_tiled_f16(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias,
                                        vk_buffer* out, uint32_t n, uint32_t cin, uint32_t h, uint32_t wd,
                                        uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw, uint32_t relu);
/* Direct FP16 conv (any shape): in/w FP16, bias/out FP32. */
lecnn_status vk_dispatch_conv_f16_direct(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                         uint32_t n, uint32_t cin, uint32_t h, uint32_t wd,
                                         uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                                         int32_t ph, int32_t pw, uint32_t relu, uint32_t groups);
/* INT4 weight-only conv: wpacked holds nibbles packed 8-per-uint32. */
lecnn_status vk_dispatch_conv_int4(vk_ctx* ctx, vk_buffer* in, vk_buffer* wpacked,
                                   vk_buffer* scales, vk_buffer* bias, vk_buffer* out,
                                   uint32_t n, uint32_t cin, uint32_t h, uint32_t wd,
                                   uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                                   int32_t ph, int32_t pw, uint32_t relu, uint32_t dil_h, uint32_t dil_w);
/* INT8 weight-only conv: int8 weights dequantized in-shader, FP32 activations. */
lecnn_status vk_dispatch_conv_int8w(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* scales,
                                    vk_buffer* bias, vk_buffer* out,
                                    uint32_t n, uint32_t cin, uint32_t h, uint32_t wd,
                                    uint32_t cout, uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw,
                                    int32_t ph, int32_t pw, uint32_t relu, uint32_t groups,
                                    uint32_t dil_h, uint32_t dil_w);
/* Cooperative-matrix FP16 GEMM: C[M,N](f32) = A[M,K](f16) * B[K,N](f16).
 * Requires M,N,K divisible by 16 and VK_KHR_cooperative_matrix. */
lecnn_status vk_dispatch_gemm_coop_f16(vk_ctx* ctx, vk_buffer* A, vk_buffer* B, vk_buffer* C,
                                       uint32_t M, uint32_t N, uint32_t K);
int vk_has_coop_matrix(vk_ctx* ctx);
lecnn_status vk_dispatch_pixelshuffle(vk_ctx* ctx, vk_buffer* in, vk_buffer* out,
                                      uint32_t n, uint32_t cin, uint32_t h, uint32_t w,
                                      uint32_t r, uint32_t cout);
lecnn_status vk_dispatch_relu(vk_ctx* ctx, vk_buffer* buf, uint64_t count, float alpha);
lecnn_status vk_dispatch_add(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_mul(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_clamp(vk_ctx* ctx, vk_buffer* buf, uint64_t count, float lo, float hi);
lecnn_status vk_dispatch_sub(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_div(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_ew4(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint64_t count, uint32_t mode, float alpha, float beta);
lecnn_status vk_dispatch_gap(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint32_t n, uint32_t cin, uint32_t hw);
lecnn_status vk_dispatch_layernorm_ch(vk_ctx* ctx, vk_buffer* in, vk_buffer* gamma, vk_buffer* beta, vk_buffer* out,
                                      uint64_t count, uint32_t cin, uint32_t hw, float eps);
lecnn_status vk_dispatch_binary_bcast(vk_ctx* ctx, vk_buffer* a, vk_buffer* b, vk_buffer* out, uint32_t mode,
                                      const int64_t* ashape, int32_t adims, const int64_t* bshape, int32_t bdims,
                                      const int64_t* oshape, int32_t odims);
lecnn_status vk_dispatch_slice_ch(vk_ctx* ctx, vk_buffer* in, vk_buffer* out,
                                  uint32_t n, uint32_t cin, uint32_t h, uint32_t w, uint32_t cout, uint32_t c0);
lecnn_status vk_dispatch_channel_shuffle(vk_ctx* ctx, vk_buffer* in, vk_buffer* out,
                                         uint32_t n, uint32_t channels, uint32_t h, uint32_t w, uint32_t g);
lecnn_status vk_dispatch_act(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count, uint32_t mode);
lecnn_status vk_dispatch_pool(vk_ctx* ctx, vk_buffer* in, vk_buffer* out,
                             uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                             uint32_t kh, uint32_t kw, uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, uint32_t n, uint32_t mode);
lecnn_status vk_dispatch_softmax_ch(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint32_t cin, uint32_t hw, uint32_t n);
lecnn_status vk_dispatch_channel_affine(vk_ctx* ctx, vk_buffer* in, vk_buffer* scale, vk_buffer* shift, vk_buffer* out,
                                        uint64_t count, uint32_t cin, uint32_t hw);
lecnn_status vk_dispatch_resize(vk_ctx* ctx, vk_buffer* in, vk_buffer* out,
                                uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout, uint32_t n, uint32_t mode);
lecnn_status vk_dispatch_transpose(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count,
                                   const uint32_t* idim, const uint32_t* perm);
lecnn_status vk_dispatch_linear(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias, vk_buffer* out,
                                uint32_t bsz, uint32_t m, uint32_t k);
lecnn_status vk_dispatch_bias_add(vk_ctx* ctx, vk_buffer* data, vk_buffer* bias, uint64_t count, uint32_t hw);
/* GPU backward-conv pieces (FP16 activations/weights, F32 grads out). */
lecnn_status vk_dispatch_gradw_gemm_f16(vk_ctx* ctx, vk_buffer* gout, vk_buffer* x, vk_buffer* gw,
                                        uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                        uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw);
lecnn_status vk_dispatch_gradx_gemm_f16(vk_ctx* ctx, vk_buffer* w, vk_buffer* gout, vk_buffer* gimg,
                                        uint32_t cout, uint32_t ktot, uint32_t hwout);
lecnn_status vk_dispatch_gradw_sgemm(vk_ctx* ctx, vk_buffer* gout, vk_buffer* x, vk_buffer* gw,
                                     uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                     uint32_t cout, uint32_t kh, uint32_t kw, int32_t ph, int32_t pw);
lecnn_status vk_dispatch_gradx_sgemm(vk_ctx* ctx, vk_buffer* w, vk_buffer* gout, vk_buffer* gimg,
                                     uint32_t cout, uint32_t ktot, uint32_t hwout);
lecnn_status vk_dispatch_reduce_bias_grad_f32(vk_ctx* ctx, vk_buffer* gout, vk_buffer* gb, uint32_t cout, uint32_t hw);
lecnn_status vk_dispatch_col2im(vk_ctx* ctx, vk_buffer* gimg, vk_buffer* gx,
                                uint32_t cin, uint32_t hin, uint32_t win, uint32_t hout, uint32_t wout,
                                uint32_t kh, uint32_t kw, int32_t ph, int32_t pw);
lecnn_status vk_dispatch_reduce_bias_grad(vk_ctx* ctx, vk_buffer* gout, vk_buffer* gb, uint32_t cout, uint32_t hw);
lecnn_status vk_dispatch_convert_f32_to_f16(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_convert_f16_to_f32(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count);
lecnn_status vk_dispatch_convert_i8_to_f32(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count, float scale);
lecnn_status vk_dispatch_dequant_weights(vk_ctx* ctx, vk_buffer* src, vk_buffer* scales, vk_buffer* out,
                                         uint64_t count, uint32_t per_oc, uint32_t mode);
lecnn_status vk_dispatch_convert_f32_to_i8(vk_ctx* ctx, vk_buffer* in, vk_buffer* out, uint64_t count, float scale);
/* INT4xINT8 coop GEMM (Wave64/subgroup64 only): packedW = int4 nibbles 8/word,
 * act = int8 [K,N], out = int32 scratch [M,N]. Then dequant_i32 epilogue. */
/* INT8 implicit-GEMM conv: W int8 [cout,Ktot], act int8 [cin,H,W] -> int32 scratch. */
lecnn_status vk_dispatch_conv_gemm_int8(vk_ctx* ctx, vk_buffer* w, vk_buffer* act, vk_buffer* outI32,
                                        uint32_t cin, uint32_t hin, uint32_t win,
                                        uint32_t cout, uint32_t kh, uint32_t kw,
                                        int32_t ph, int32_t pw);
/* Fused-epilogue INT4 conv (wave32): direct accumulator dequant+bias+relu. */
lecnn_status vk_dispatch_conv_gemm_int4_fused(vk_ctx* ctx, vk_buffer* packedW, vk_buffer* act,
                                              vk_buffer* wscales, vk_buffer* bias, vk_buffer* out,
                                              uint32_t cin, uint32_t hin, uint32_t win,
                                              uint32_t cout, uint32_t kh, uint32_t kw,
                                              int32_t ph, int32_t pw, float act_scale, uint32_t relu);
/* Fused-epilogue INT8 conv (wave32): direct accumulator dequant+bias+relu. */
lecnn_status vk_dispatch_conv_gemm_int8_fused(vk_ctx* ctx, vk_buffer* w, vk_buffer* act,
                                              vk_buffer* wscales, vk_buffer* bias, vk_buffer* out,
                                              uint32_t cin, uint32_t hin, uint32_t win,
                                              uint32_t cout, uint32_t kh, uint32_t kw,
                                              int32_t ph, int32_t pw, float act_scale, uint32_t relu);
lecnn_status vk_dispatch_dequant_i32(vk_ctx* ctx, vk_buffer* acc, vk_buffer* wscales, vk_buffer* bias,
                                     vk_buffer* out, uint64_t count, uint32_t hw, float act_scale, uint32_t relu);
int vk_subgroup_size(vk_ctx* ctx);
/* Implicit-GEMM FP16 conv (no bias/relu — epilogue via separate kernels):
 * in/w FP16 [1,Cin,H,W] / [Cout,Ktot], out FP32 [1,Cout,HWout]. Stride 1. */
/* Fused-epilogue variant (wave32): bias+relu applied via direct accumulator access. */
lecnn_status vk_dispatch_conv_gemm_f16_fused(vk_ctx* ctx, vk_buffer* in, vk_buffer* w, vk_buffer* bias,
                                             vk_buffer* out, uint32_t cin, uint32_t hin, uint32_t win,
                                             uint32_t cout, uint32_t kh, uint32_t kw,
                                             int32_t ph, int32_t pw, uint32_t relu);
