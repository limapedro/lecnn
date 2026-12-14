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
lecnn_status lecnn_cpu_relu(lecnn_tensor* t, float alpha); /* in-place; alpha=0 -> ReLU */
lecnn_status lecnn_cpu_pixelshuffle(const lecnn_tensor* in, lecnn_tensor* out, uint32_t r);
lecnn_status lecnn_cpu_add(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_mul(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
lecnn_status lecnn_cpu_clamp(const lecnn_tensor* in, lecnn_tensor* out, float lo, float hi);
/* Concatenate along channel axis (axis=1, NCHW, requires matching N,H,W). */
lecnn_status lecnn_cpu_concat(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out);
#ifdef __cplusplus
}
#endif
