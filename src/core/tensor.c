#include "lecnn/tensor.h"

void lecnn_tensor_recompute_strides(lecnn_tensor* t) {
    if (!t) return;
    int64_t stride = 1;
    for (int32_t i = t->dims - 1; i >= 0; i--) {
        t->strides[i] = stride;
        stride *= t->shape[i] > 0 ? t->shape[i] : 0;
    }
}
static int dims_valid(int32_t dims, const int64_t* shape) {
    if (dims < 1 || dims > LECNN_MAX_DIMS || !shape) return 0;
    for (int32_t i = 0; i < dims; i++) if (shape[i] <= 0) return 0;
    return 1;
}
lecnn_status lecnn_tensor_create(lecnn_tensor* t, lecnn_dtype dtype,
                                 int32_t dims, const int64_t* shape) {
    if (!t || !dims_valid(dims, shape)) return LECNN_ERR_INVALID_ARGUMENT;
    memset(t, 0, sizeof(*t));
    t->dtype = dtype; t->dims = dims; t->layout = LECNN_LAYOUT_NCHW;
    for (int32_t i = 0; i < dims; i++) t->shape[i] = shape[i];
    lecnn_tensor_recompute_strides(t);
    /* I4/FP4: two values per byte */
    int64_t n = lecnn_tensor_numel(t);
    t->size_bytes = (dtype == LECNN_I4 || dtype == LECNN_FP4)
        ? (size_t)((n + 1) / 2) : (size_t)n * lecnn_dtype_size(dtype);
    t->data = (float*)calloc(1, t->size_bytes ? t->size_bytes : 1);
    if (!t->data) return LECNN_ERR_OUT_OF_MEMORY;
    return LECNN_OK;
}
lecnn_status lecnn_tensor_resize(lecnn_tensor* t, int32_t dims, const int64_t* shape) {
    if (!t || !dims_valid(dims, shape)) return LECNN_ERR_INVALID_ARGUMENT;
    if (t->data && t->dims == dims && memcmp(t->shape, shape, (size_t)dims * sizeof(int64_t)) == 0) return LECNN_OK;
    int64_t tmp[LECNN_MAX_DIMS]; /* snapshot: shape may alias t->shape (in-place ops) */
    for (int32_t i = 0; i < dims; i++) tmp[i] = shape[i];
    free(t->data); t->data = NULL;
    for (int32_t i = 0; i < LECNN_MAX_DIMS; i++) { t->shape[i] = 0; t->strides[i] = 0; }
    t->dims = dims;
    for (int32_t i = 0; i < dims; i++) t->shape[i] = tmp[i];
    lecnn_tensor_recompute_strides(t);
    int64_t n = lecnn_tensor_numel(t);
    t->size_bytes = (size_t)n * lecnn_dtype_size(t->dtype);
    t->data = (float*)calloc(1, t->size_bytes ? t->size_bytes : 1);
    return t->data ? LECNN_OK : LECNN_ERR_OUT_OF_MEMORY;
}
lecnn_status lecnn_tensor_resize_nodata(lecnn_tensor* t, int32_t dims, const int64_t* shape) {
    if (!t || !dims_valid(dims, shape)) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t tmp[LECNN_MAX_DIMS]; /* snapshot: shape may alias t->shape (in-place ops) */
    for (int32_t i = 0; i < dims; i++) tmp[i] = shape[i];
    free(t->data); t->data = NULL;
    for (int32_t i = 0; i < LECNN_MAX_DIMS; i++) { t->shape[i] = 0; t->strides[i] = 0; }
    t->dims = dims;
    for (int32_t i = 0; i < dims; i++) t->shape[i] = tmp[i];
    lecnn_tensor_recompute_strides(t);
    int64_t n = lecnn_tensor_numel(t);
    t->size_bytes = (t->dtype == LECNN_I4 || t->dtype == LECNN_FP4)
        ? (size_t)((n + 1) / 2) : (size_t)n * lecnn_dtype_size(t->dtype);
    return LECNN_OK;
}
void lecnn_tensor_release(lecnn_tensor* t) {
    if (!t) return;
    free(t->data); free(t->scales);
    memset(t, 0, sizeof(*t));
}
void lecnn_tensor_fill(lecnn_tensor* t, float v) {
    if (!t || !t->data || t->dtype != LECNN_F32) return;
    int64_t n = lecnn_tensor_numel(t);
    for (int64_t i = 0; i < n; i++) t->data[i] = v;
}
void lecnn_tensor_mark_dirty(lecnn_tensor* t) { if (t) t->version++; }
uint16_t lecnn_float_to_half(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFF) - 112;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u | (mant ? 0x200u : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        uint32_t m = mant | 0x800000u;
        int shift = 14 - exp;
        uint32_t h = m >> shift;
        if ((m >> (shift - 1)) & 1u) h++;
        return (uint16_t)(sign | h);
    }
    uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
    if (mant & 0x1000u) h++;
    return (uint16_t)h;
}
float lecnn_half_to_float(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    int exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (!mant) { bits = sign; }
        else { /* subnormal -> normalize */
            int e = -14;
            uint32_t m = mant;
            while (!(m & 0x400u)) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((uint32_t)(exp - 15 + 127) << 23) | (mant << 13);
    }
    float f; memcpy(&f, &bits, 4); return f;
}
void lecnn_tensor_fill_random(lecnn_tensor* t, float scale, uint32_t* seed) {
    if (!t || !t->data || t->dtype != LECNN_F32 || !seed) return;
    int64_t n = lecnn_tensor_numel(t);
    for (int64_t i = 0; i < n; i++) {
        *seed = (*seed * 1664525u) + 1013904223u; /* LCG, deterministic */
        float u = (float)((*seed >> 8) & 0xFFFFFFu) / 16777216.0f; /* [0,1) */
        t->data[i] = (u * 2.0f - 1.0f) * scale;
    }
}
