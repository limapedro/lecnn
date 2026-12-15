#pragma once
#include "lecnn/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif
/* CPU reference ops (F32, NCHW). These define correctness for every backend.
 * Vulkan kernels must match these within tolerance (tests enforce it). */
lecnn_status lecnn_cpu_conv2d(const lecnn_tensor* in, const lecnn_tensor* w,
                              const lecnn_tensor* b, lecnn_tensor* out,
                              uint32_t stride_h, uint32_t stride_w,
                              int32_t pad_h, int32_t pad_w,
                              uint32_t groups, uint32_t relu);
lecnn_status lecnn_cpu_conv2d_dil(const lecnn_tensor* in, const lecnn_tensor* w,
                              const lecnn_tensor* b, lecnn_tensor* out,
                              uint32_t stride_h, uint32_t stride_w,
                              int32_t pad_h, int32_t pad_w,
                              uint32_t groups, uint32_t relu, uint32_t dil_h, uint32_t dil_w);
lecnn_status lecnn_cpu_relu(lecnn_tensor* t, float alpha); /* in-place; alpha=0 -> ReLU */
lecnn_status lecnn_cpu_pixelshuffle(const lecnn_tensor* in, lecnn_tensor* out, uint32_t r);
lecnn_status lecnn_cpu_add(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_mul(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_sub(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_div(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_binary_bcast(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out, int mode); /* 0 add 1 mul 2 sub 3 div */
lecnn_status lecnn_cpu_clamp(const lecnn_tensor* in, lecnn_tensor* out, float lo, float hi);
/* Concatenate along channel axis (axis=1, NCHW, requires matching N,H,W). */
lecnn_status lecnn_cpu_concat(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
/* Extended ops. mode for act: 0 sigmoid, 1 silu, 2 gelu(tanh), 3 mish, 4 tanh, 5 hardswish. */
lecnn_status lecnn_cpu_act(const lecnn_tensor* in, lecnn_tensor* out, int mode);
lecnn_status lecnn_cpu_pool2d(const lecnn_tensor* in, lecnn_tensor* out, uint32_t kh, uint32_t kw,
                              uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, int is_max, int ceil_mode, int count_include_pad);
lecnn_status lecnn_cpu_global_avgpool(const lecnn_tensor* in, lecnn_tensor* out);
lecnn_status lecnn_cpu_softmax_ch(const lecnn_tensor* in, lecnn_tensor* out);
lecnn_status lecnn_cpu_channel_affine(const lecnn_tensor* in, const float* scale, const float* shift, lecnn_tensor* out);
lecnn_status lecnn_cpu_resize(const lecnn_tensor* in, lecnn_tensor* out, int bilinear); /* out shape preset */
lecnn_status lecnn_cpu_reshape(const lecnn_tensor* in, lecnn_tensor* out);              /* out shape preset */
lecnn_status lecnn_cpu_linear(const lecnn_tensor* in, const lecnn_tensor* w, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_transpose(const lecnn_tensor* in, lecnn_tensor* out, const int* perm);
lecnn_status lecnn_cpu_slice_ch(const lecnn_tensor* in, lecnn_tensor* out, int64_t c0, int64_t c1);
lecnn_status lecnn_cpu_channel_shuffle(const lecnn_tensor* in, lecnn_tensor* out, uint32_t groups);
lecnn_status lecnn_cpu_layernorm_ch(const lecnn_tensor* in, const float* gamma, const float* beta, float eps, lecnn_tensor* out);
#ifdef __cplusplus
}
#endif
