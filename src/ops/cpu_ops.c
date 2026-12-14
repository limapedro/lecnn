#include "lecnn/ops.h"

static int is4(const lecnn_tensor* t) { return t && t->dims == 4; }

lecnn_status lecnn_cpu_conv2d(const lecnn_tensor* in, const lecnn_tensor* w,
                              const lecnn_tensor* b, lecnn_tensor* out,
                              uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                              uint32_t groups, uint32_t relu) {
    if (!is4(in) || !is4(w) || !out || sh == 0 || sw == 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], Cin = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t Cout = w->shape[0], KH = w->shape[2], KW = w->shape[3];
    if (w->shape[1] * (int64_t)groups != Cin) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t Hout = (H + 2 * ph - KH) / (int64_t)sh + 1;
    int64_t Wout = (W + 2 * pw - KW) / (int64_t)sw + 1;
    if (Hout <= 0 || Wout <= 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t oshape[4] = {N, Cout, Hout, Wout};
    lecnn_status st = lecnn_tensor_resize(out, 4, oshape);
    if (st != LECNN_OK) return st;
    int64_t cin_per_g = Cin / groups, cout_per_g = Cout / groups;
    for (int64_t n = 0; n < N; n++)
    for (int64_t oc = 0; oc < Cout; oc++) {
        int64_t g = oc / cout_per_g;
        for (int64_t oy = 0; oy < Hout; oy++)
        for (int64_t ox = 0; ox < Wout; ox++) {
            float acc = b ? b->data[oc] : 0.0f;
            for (int64_t ic = 0; ic < cin_per_g; ic++) {
                int64_t ich = g * cin_per_g + ic;
                for (int64_t ky = 0; ky < KH; ky++)
                for (int64_t kx = 0; kx < KW; kx++) {
                    int64_t iy = (int64_t)oy * sh + ky - ph;
                    int64_t ix = (int64_t)ox * sw + kx - pw;
                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                    float iv = in->data[((n * Cin + ich) * H + iy) * W + ix];
                    float wv = w->data[((oc * cin_per_g + ic) * KH + ky) * KW + kx];
                    acc += iv * wv;
                }
            }
            if (relu && acc < 0.0f) acc = 0.0f;
            out->data[((n * Cout + oc) * Hout + oy) * Wout + ox] = acc;
        }
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_relu(lecnn_tensor* t, float alpha) {
    if (!t || !t->data) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t n = lecnn_tensor_numel(t);
    for (int64_t i = 0; i < n; i++) if (t->data[i] < 0) t->data[i] *= alpha;
    return LECNN_OK;
}
lecnn_status lecnn_cpu_pixelshuffle(const lecnn_tensor* in, lecnn_tensor* out, uint32_t r) {
    if (!is4(in) || !out || r == 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], C = in->shape[1], H = in->shape[2], W = in->shape[3];
    if (C % ((int64_t)r * r) != 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t Co = C / ((int64_t)r * r), Ho = H * r, Wo = W * r;
    int64_t s[4] = {N, Co, Ho, Wo};
    lecnn_status st = lecnn_tensor_resize(out, 4, s);
    if (st != LECNN_OK) return st;
    for (int64_t n = 0; n < N; n++)
    for (int64_t c = 0; c < Co; c++)
    for (int64_t h = 0; h < H; h++)
    for (int64_t w = 0; w < W; w++)
    for (uint32_t i = 0; i < r; i++)
    for (uint32_t j = 0; j < r; j++) {
        int64_t ic = (c * r + i) * r + j;
        out->data[((n * Co + c) * Ho + (h * r + i)) * Wo + (w * r + j)] =
            in->data[((n * C + ic) * H + h) * W + w];
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_add(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!a || !b || !out || !a->data || !b->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dims != b->dims || memcmp(a->shape, b->shape, (size_t)a->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_status st = lecnn_tensor_resize(out, a->dims, a->shape);
    if (st != LECNN_OK) return st;
    int64_t n = lecnn_tensor_numel(a);
    for (int64_t i = 0; i < n; i++) out->data[i] = a->data[i] + b->data[i];
    return LECNN_OK;
}
lecnn_status lecnn_cpu_mul(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!a || !b || !out || !a->data || !b->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dims != b->dims || memcmp(a->shape, b->shape, (size_t)a->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_status st = lecnn_tensor_resize(out, a->dims, a->shape);
    if (st != LECNN_OK) return st;
    int64_t n = lecnn_tensor_numel(a);
    for (int64_t i = 0; i < n; i++) out->data[i] = a->data[i] * b->data[i];
    return LECNN_OK;
}
lecnn_status lecnn_cpu_concat(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!a || !b || !out || !a->data || !b->data || a->dims != 4 || b->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->shape[0] != b->shape[0] || a->shape[2] != b->shape[2] || a->shape[3] != b->shape[3]) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dtype != b->dtype) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t s[4] = { a->shape[0], a->shape[1] + b->shape[1], a->shape[2], a->shape[3] };
    /* preserve out dtype (may be F16 etc.) */
    lecnn_dtype odt = out->dtype;
    lecnn_status st = lecnn_tensor_resize(out, 4, s);
    if (st != LECNN_OK) return st;
    out->dtype = odt;
    out->size_bytes = (size_t)lecnn_tensor_numel(out) * lecnn_dtype_size(odt);
    int64_t plane_a = a->shape[1] * a->shape[2] * a->shape[3];
    int64_t plane_b = b->shape[1] * b->shape[2] * b->shape[3];
    size_t esz = lecnn_dtype_size(odt);
    for (int64_t n = 0; n < a->shape[0]; n++) {
        char* dst = (char*)out->data + (size_t)n * (plane_a + plane_b) * esz;
        memcpy(dst, (const char*)a->data + (size_t)n * plane_a * esz, (size_t)plane_a * esz);
        memcpy(dst + (size_t)plane_a * esz, (const char*)b->data + (size_t)n * plane_b * esz, (size_t)plane_b * esz);
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_clamp(const lecnn_tensor* in, lecnn_tensor* out, float lo, float hi) {
    if (!in || !out || !in->data || lo > hi) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, in->dims, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t n = lecnn_tensor_numel(in);
    for (int64_t i = 0; i < n; i++) {
        float v = in->data[i];
        out->data[i] = v < lo ? lo : (v > hi ? hi : v);
    }
    return LECNN_OK;
}
