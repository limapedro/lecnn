#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lecnn_status {
    LECNN_OK = 0,
    LECNN_ERR_INVALID_ARGUMENT = 1,
    LECNN_ERR_OUT_OF_MEMORY = 2,
    LECNN_ERR_IO = 3,
    LECNN_ERR_UNSUPPORTED = 4,
    LECNN_ERR_BACKEND = 5,
    LECNN_ERR_INVALID_MODEL = 6,
} lecnn_status;

typedef enum lecnn_dtype {
    LECNN_F32 = 0,
    LECNN_F16 = 1,
    LECNN_I8  = 2,
    LECNN_U8  = 3,
    LECNN_I4  = 4,   /* packed, 2 per byte; semantics defined by quant kernels */
    LECNN_FP8 = 5,   /* E4M3 or E5M2 must be recorded in tensor flags/metadata */
    LECNN_FP4 = 6,   /* experimental; format recorded in metadata */
} lecnn_dtype;

typedef enum lecnn_layout {
    LECNN_LAYOUT_NCHW = 0,  /* canonical logical layout */
    LECNN_LAYOUT_NHWC = 1,  /* physical alternative; kernels choose */
    LECNN_LAYOUT_PACKED_CH = 2, /* channels packed (e.g. pack-8) */
} lecnn_layout;

/* tensor flags */
#define LECNN_TENSOR_WEIGHT     (1u << 0) /* persistent weight, uploaded once   */
#define LECNN_TENSOR_FP8_E5M2   (1u << 1) /* FP8 flavour (default E4M3)         */
#define LECNN_TENSOR_HAS_SCALES (1u << 2) /* per-channel scales in scales[]     */

#define LECNN_MAX_DIMS 4
#define LECNN_MAX_SCALES 4096

typedef struct lecnn_tensor {
    float*   data;          /* host/CPU data (F32 in v0.1; NULL if device-only transient) */
    int32_t  dims;
    int64_t  shape[LECNN_MAX_DIMS];    /* logical NCHW */
    int64_t  strides[LECNN_MAX_DIMS];  /* element strides, contiguous NCHW */
    lecnn_dtype dtype;
    lecnn_layout layout;
    size_t   size_bytes;
    uint32_t flags;
    float*   scales;                 /* optional per-output-channel scales (owned) */
    uint32_t num_scales;
    void*    device_buffer;          /* backend-owned (Vulkan), do not touch */
    void*    device_buffer2;         /* backend-owned auxiliary (e.g. scales) */
    uint32_t version;                /* bump via lecnn_tensor_mark_dirty after host edits */
    uint32_t device_version;         /* backend-owned: version currently on device */
} lecnn_tensor;

static inline size_t lecnn_dtype_size(lecnn_dtype dt) {
    switch (dt) {
        case LECNN_F32: return 4;
        case LECNN_F16: return 2;
        case LECNN_I8: case LECNN_U8: case LECNN_FP8: return 1;
        case LECNN_I4: case LECNN_FP4: return 1; /* packed byte holds two values */
        default: return 4;
    }
}

static inline int64_t lecnn_tensor_numel(const lecnn_tensor* t) {
    if (!t || t->dims == 0) return 0;
    int64_t n = 1;
    for (int32_t i = 0; i < t->dims; i++) n *= t->shape[i];
    return n;
}

/* Create a contiguous NCHW tensor. data_out may be NULL to allocate empty */
lecnn_status lecnn_tensor_create(lecnn_tensor* t, lecnn_dtype dtype,
                                 int32_t dims, const int64_t* shape);
void lecnn_tensor_release(lecnn_tensor* t);          /* frees host data + scales only */
void lecnn_tensor_recompute_strides(lecnn_tensor* t);
lecnn_status lecnn_tensor_resize(lecnn_tensor* t, int32_t dims, const int64_t* shape);
/* Set shape/strides/size without allocating host data (device-only tensors). */
lecnn_status lecnn_tensor_resize_nodata(lecnn_tensor* t, int32_t dims, const int64_t* shape);
void lecnn_tensor_fill(lecnn_tensor* t, float value);            /* F32 only in v0.1 */
void lecnn_tensor_fill_random(lecnn_tensor* t, float scale, uint32_t* seed); /* deterministic, F32 */

/* After modifying host data of a tensor already uploaded to a device,
 * call this so executors re-upload it on next use (e.g. trainer packing). */
void lecnn_tensor_mark_dirty(lecnn_tensor* t);

/* FP16 <-> FP32 bit conversions (round-to-nearest-even). */
uint16_t lecnn_float_to_half(float f);
float lecnn_half_to_float(uint16_t h);

#ifdef __cplusplus
}
#endif
