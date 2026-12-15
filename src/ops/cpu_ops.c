#include "lecnn/ops.h"
#include <math.h>

static int is4(const lecnn_tensor* t) { return t && t->dims == 4; }

lecnn_status lecnn_cpu_conv2d_dil(const lecnn_tensor* in, const lecnn_tensor* w,
                              const lecnn_tensor* b, lecnn_tensor* out,
                              uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                              uint32_t groups, uint32_t relu, uint32_t dh, uint32_t dw) {
    if (!is4(in) || !is4(w) || !out || sh == 0 || sw == 0 || dh == 0 || dw == 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], Cin = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t Cout = w->shape[0], KH = w->shape[2], KW = w->shape[3];
    if (w->shape[1] * (int64_t)groups != Cin) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t KH_eff = (KH - 1) * (int64_t)dh + 1, KW_eff = (KW - 1) * (int64_t)dw + 1;
    int64_t Hout = (H + 2 * ph - KH_eff) / (int64_t)sh + 1;
    int64_t Wout = (W + 2 * pw - KW_eff) / (int64_t)sw + 1;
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
                    int64_t iy = (int64_t)oy * sh + ky * (int64_t)dh - ph;
                    int64_t ix = (int64_t)ox * sw + kx * (int64_t)dw - pw;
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
lecnn_status lecnn_cpu_conv2d(const lecnn_tensor* in, const lecnn_tensor* w,
                              const lecnn_tensor* b, lecnn_tensor* out,
                              uint32_t sh, uint32_t sw, int32_t ph, int32_t pw,
                              uint32_t groups, uint32_t relu) {
    return lecnn_cpu_conv2d_dil(in, w, b, out, sh, sw, ph, pw, groups, relu, 1, 1);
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
lecnn_status lecnn_cpu_sub(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!a || !b || !out || !a->data || !b->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dims != b->dims || memcmp(a->shape, b->shape, (size_t)a->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_status st = lecnn_tensor_resize(out, a->dims, a->shape);
    if (st != LECNN_OK) return st;
    int64_t n = lecnn_tensor_numel(a);
    for (int64_t i = 0; i < n; i++) out->data[i] = a->data[i] - b->data[i];
    return LECNN_OK;
}
lecnn_status lecnn_cpu_div(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!a || !b || !out || !a->data || !b->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dims != b->dims || memcmp(a->shape, b->shape, (size_t)a->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_status st = lecnn_tensor_resize(out, a->dims, a->shape);
    if (st != LECNN_OK) return st;
    int64_t n = lecnn_tensor_numel(a);
    for (int64_t i = 0; i < n; i++) out->data[i] = a->data[i] / b->data[i];
    return LECNN_OK;
}
/* Broadcast binary op, mode 0 add 1 mul 2 sub 3 div. Right-aligned dims. */
lecnn_status lecnn_cpu_binary_bcast(const lecnn_tensor* a, const lecnn_tensor* b, lecnn_tensor* out, int mode) {
    if (!a || !b || !out || !a->data || !b->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (a->dims > 4 || b->dims > 4) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t as[4] = {1, 1, 1, 1}, bs[4] = {1, 1, 1, 1}, os[4];
    for (int k = 0; k < a->dims; k++) as[4 - a->dims + k] = a->shape[k];
    for (int k = 0; k < b->dims; k++) bs[4 - b->dims + k] = b->shape[k];
    int odims = a->dims > b->dims ? a->dims : b->dims;
    for (int d = 0; d < 4; d++) {
        if (as[d] == bs[d]) os[d] = as[d];
        else if (as[d] == 1) os[d] = bs[d];
        else if (bs[d] == 1) os[d] = as[d];
        else return LECNN_ERR_INVALID_ARGUMENT;
    }
    lecnn_status st = lecnn_tensor_resize(out, odims, os + (4 - odims));
    if (st != LECNN_OK) return st;
    int64_t total = 1; for (int d = 0; d < 4; d++) total *= os[d];
    for (int64_t i = 0; i < total; i++) {
        int64_t rem = i;
        int64_t oc[4];
        for (int d = 3; d >= 0; d--) { oc[d] = rem % os[d]; rem /= os[d]; }
        int64_t ai = 0, bi = 0;
        int64_t astr = 1, bstr = 1;
        for (int d = 3; d >= 0; d--) {
            ai += (as[d] == 1 ? 0 : oc[d]) * astr; astr *= as[d];
            bi += (bs[d] == 1 ? 0 : oc[d]) * bstr; bstr *= bs[d];
        }
        float av = a->data[ai], bv = b->data[bi], r;
        r = mode == 0 ? av + bv : mode == 1 ? av * bv : mode == 2 ? av - bv : av / bv;
        out->data[i] = r;
    }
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
/* --- extended zoo ops (F32 NCHW unless noted). CPU is the correctness oracle. --- */
static float act_eval(int mode, float x) {
    switch (mode) {
        case 0: return 1.0f / (1.0f + expf(-x));                                            /* sigmoid */
        case 1: return x / (1.0f + expf(-x));                                              /* silu */
        case 2: { float t = tanhf(0.79788456f * (x + 0.044715f * x * x * x));               /* gelu-tanh */
                  return 0.5f * x * (1.0f + t); }
        case 3: return x * tanhf(logf(1.0f + expf(x)));                                    /* mish */
        case 4: return tanhf(x);                                                           /* tanh */
        case 5: { float h = x < -3.0f ? 0.0f : (x > 3.0f ? 1.0f : x / 6.0f + 0.5f);            /* hardswish */
                  return x * h; }
        case 6: return erff(x); /* exact on CPU; GPU uses A&S 7.1.26 approximation */
        case 7: return x > 20.0f ? x : log1pf(expf(x)); /* softplus */
    }
    return x;
}
lecnn_status lecnn_cpu_act(const lecnn_tensor* in, lecnn_tensor* out, int mode) {
    if (!in || !out || !in->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, in->dims, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t n = lecnn_tensor_numel(in);
    for (int64_t i = 0; i < n; i++) out->data[i] = act_eval(mode, in->data[i]);
    return LECNN_OK;
}
lecnn_status lecnn_cpu_pool2d(const lecnn_tensor* in, lecnn_tensor* out, uint32_t kh, uint32_t kw,
                              uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, int is_max, int ceil_mode, int count_include_pad) {
    if (!is4(in) || !out || !in->data || !kh || !kw || !sh || !sw) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], C = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t Ho, Wo;
    if (ceil_mode) {
        Ho = (H + 2 * (int64_t)ph - (int64_t)kh + (int64_t)sh - 1) / (int64_t)sh + 1;
        Wo = (W + 2 * (int64_t)pw - (int64_t)kw + (int64_t)sw - 1) / (int64_t)sw + 1;
        while (Ho > 1 && (Ho - 1) * (int64_t)sh >= H + ph) Ho--;
        while (Wo > 1 && (Wo - 1) * (int64_t)sw >= W + pw) Wo--;
    } else {
        Ho = (H + 2 * (int64_t)ph - (int64_t)kh) / (int64_t)sh + 1;
        Wo = (W + 2 * (int64_t)pw - (int64_t)kw) / (int64_t)sw + 1;
    }
    if (Ho <= 0 || Wo <= 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t s[4] = {N, C, Ho, Wo};
    lecnn_status st = lecnn_tensor_resize(out, 4, s);
    if (st != LECNN_OK) return st;
    for (int64_t n = 0; n < N; n++) for (int64_t c = 0; c < C; c++)
    for (int64_t oy = 0; oy < Ho; oy++) for (int64_t ox = 0; ox < Wo; ox++) {
        float acc = is_max ? -3.4e38f : 0.0f;
        float cnt = 0.0f;
        for (uint32_t ky = 0; ky < kh; ky++) for (uint32_t kx = 0; kx < kw; kx++) {
            int64_t iy = oy * (int64_t)sh + ky - ph, ix = ox * (int64_t)sw + kx - pw;
            if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
            float v = in->data[((n * C + c) * H + iy) * W + ix];
            if (is_max) { if (v > acc) acc = v; } else { acc += v; cnt += 1.0f; }
        }
        if (!is_max) acc = count_include_pad ? acc / (float)(kh * kw) : (cnt > 0 ? acc / cnt : 0.0f);
        out->data[((n * C + c) * Ho + oy) * Wo + ox] = acc;
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_global_avgpool(const lecnn_tensor* in, lecnn_tensor* out) {
    if (!is4(in) || !out || !in->data) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], C = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t s[4] = {N, C, 1, 1};
    lecnn_status st = lecnn_tensor_resize(out, 4, s);
    if (st != LECNN_OK) return st;
    for (int64_t nc = 0; nc < N * C; nc++) {
        const float* p = in->data + nc * H * W;
        float acc = 0.0f;
        for (int64_t i = 0; i < H * W; i++) acc += p[i];
        out->data[nc] = acc / (float)(H * W);
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_softmax_ch(const lecnn_tensor* in, lecnn_tensor* out) {
    if (!is4(in) || !out || !in->data) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, 4, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t N = in->shape[0], C = in->shape[1], HW = in->shape[2] * in->shape[3];
    for (int64_t nc = 0; nc < N; nc++) for (int64_t i = 0; i < HW; i++) {
        float mx = -3.4e38f;
        for (int64_t c = 0; c < C; c++) { float v = in->data[((nc * C + c) * HW) + i]; if (v > mx) mx = v; }
        float sum = 0.0f;
        for (int64_t c = 0; c < C; c++) {
            float e = expf(in->data[((nc * C + c) * HW) + i] - mx);
            out->data[((nc * C + c) * HW) + i] = e; sum += e;
        }
        float inv = 1.0f / sum;
        for (int64_t c = 0; c < C; c++) out->data[((nc * C + c) * HW) + i] *= inv;
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_channel_affine(const lecnn_tensor* in, const float* scale, const float* shift, lecnn_tensor* out) {
    if (!is4(in) || !out || !in->data || !scale || !shift) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, 4, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t N = in->shape[0], C = in->shape[1], HW = in->shape[2] * in->shape[3];
    for (int64_t nc = 0; nc < N * C; nc++) {
        float sc = scale[nc % C], sh = shift[nc % C];
        float* o = out->data + nc * HW;
        const float* p = in->data + nc * HW;
        for (int64_t i = 0; i < HW; i++) o[i] = p[i] * sc + sh;
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_resize(const lecnn_tensor* in, lecnn_tensor* out, int bilinear) {
    if (!is4(in) || !out || !in->data) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], C = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t Ho = out->shape[2], Wo = out->shape[3]; /* caller (infer) set target shape first */
    if (out->dims != 4 || Ho <= 0 || Wo <= 0 || out->shape[0] != N || out->shape[1] != C) return LECNN_ERR_INVALID_ARGUMENT;
    float sy = (float)H / (float)Ho, sx = (float)W / (float)Wo;
    for (int64_t n = 0; n < N; n++) for (int64_t c = 0; c < C; c++)
    for (int64_t oy = 0; oy < Ho; oy++) for (int64_t ox = 0; ox < Wo; ox++) {
        float v;
        if (!bilinear) {
            int64_t iy = (int64_t)(oy * sy), ix = (int64_t)(ox * sx);
            if (iy >= H) iy = H - 1; if (ix >= W) ix = W - 1;
            v = in->data[((n * C + c) * H + iy) * W + ix];
        } else { /* align_corners=false (ONNX default, half-pixel centers) */
            float fy = (oy + 0.5f) * sy - 0.5f, fx = (ox + 0.5f) * sx - 0.5f;
            int64_t y0 = (int64_t)floorf(fy), x0 = (int64_t)floorf(fx);
            float wy = fy - (float)y0, wx = fx - (float)x0;
            int64_t ya = y0 < 0 ? 0 : (y0 >= H ? H - 1 : y0), yb = y0 + 1 < 0 ? 0 : (y0 + 1 >= H ? H - 1 : y0 + 1);
            int64_t xa = x0 < 0 ? 0 : (x0 >= W ? W - 1 : x0), xb = x0 + 1 < 0 ? 0 : (x0 + 1 >= W ? W - 1 : x0 + 1);
            const float* base = in->data + (n * C + c) * H * W;
            float v00 = base[ya * W + xa], v01 = base[ya * W + xb], v10 = base[yb * W + xa], v11 = base[yb * W + xb];
            v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
        }
        out->data[((n * C + c) * Ho + oy) * Wo + ox] = v;
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_reshape(const lecnn_tensor* in, lecnn_tensor* out) {
    if (!in || !out || !in->data || out->dims == 0) return LECNN_ERR_INVALID_ARGUMENT;
    if (lecnn_tensor_numel(in) != lecnn_tensor_numel(out)) return LECNN_ERR_INVALID_ARGUMENT;
    /* out shape already set by infer from the stored slot shape; just copy data */
    lecnn_status st = lecnn_tensor_resize(out, out->dims, out->shape);
    if (st != LECNN_OK) return st;
    memcpy(out->data, in->data, (size_t)lecnn_tensor_numel(in) * 4);
    return LECNN_OK;
}
lecnn_status lecnn_cpu_linear(const lecnn_tensor* in, const lecnn_tensor* w, const lecnn_tensor* b, lecnn_tensor* out) {
    if (!in || !w || !out || !(in->dims == 2 || (in->dims == 4 && in->shape[2] == 1 && in->shape[3] == 1)) || w->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
    /* weight slot written as [out,in,1,1] by converter (dims padded to 4) */
    int64_t B = in->shape[0], K = in->shape[1], M = w->shape[0];
    if (w->shape[1] != K) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t s[4] = {B, M, 1, 1};
    lecnn_status st = lecnn_tensor_resize(out, 2, s);
    if (st != LECNN_OK) return st;
    for (int64_t i = 0; i < B; i++) for (int64_t m = 0; m < M; m++) {
        float acc = b ? b->data[m] : 0.0f;
        const float* wp = w->data + m * K;
        const float* xp = in->data + i * K;
        for (int64_t k = 0; k < K; k++) acc += xp[k] * wp[k];
        out->data[i * M + m] = acc;
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_transpose(const lecnn_tensor* in, lecnn_tensor* out, const int* perm) {
    if (!is4(in) || !out || !in->data || !perm) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t is[4] = {in->shape[0], in->shape[1], in->shape[2], in->shape[3]};
    int64_t os[4];
    for (int d = 0; d < 4; d++) { if (perm[d] < 0 || perm[d] > 3) return LECNN_ERR_INVALID_ARGUMENT; os[d] = is[perm[d]]; }
    lecnn_status st = lecnn_tensor_resize(out, 4, os);
    if (st != LECNN_OK) return st;
    int64_t ostr[4]; ostr[3] = 1; for (int d = 2; d >= 0; d--) ostr[d] = ostr[d + 1] * os[d + 1];
    int64_t istr[4]; istr[3] = 1; for (int d = 2; d >= 0; d--) istr[d] = istr[d + 1] * is[d + 1];
    int64_t total = lecnn_tensor_numel(in);
    for (int64_t i = 0; i < total; i++) {
        int64_t rem = i, src = 0;
        int idx[4];
        for (int d = 0; d < 4; d++) { idx[d] = (int)(rem / ostr[d]); rem %= ostr[d]; }
        for (int d = 0; d < 4; d++) src += idx[d] * istr[perm[d]];
        out->data[i] = in->data[src];
    }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_slice_ch(const lecnn_tensor* in, lecnn_tensor* out, int64_t c0, int64_t c1) {
    if (!is4(in) || !out || !in->data || c0 < 0 || c1 <= c0 || c1 > in->shape[1]) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], H = in->shape[2], W = in->shape[3];
    int64_t s[4] = {N, c1 - c0, H, W};
    lecnn_status st = lecnn_tensor_resize(out, 4, s);
    if (st != LECNN_OK) return st;
    int64_t HW = H * W;
    for (int64_t n = 0; n < N; n++)
        memcpy(out->data + n * (c1 - c0) * HW, in->data + (n * in->shape[1] + c0) * HW,
               (size_t)(c1 - c0) * HW * sizeof(float));
    return LECNN_OK;
}
lecnn_status lecnn_cpu_channel_shuffle(const lecnn_tensor* in, lecnn_tensor* out, uint32_t g) {
    if (!is4(in) || !out || !in->data || g == 0 || (in->shape[1] % g) != 0) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, 4, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t N = in->shape[0], C = in->shape[1], HW = in->shape[2] * in->shape[3];
    int64_t cg = C / g;
    for (int64_t n = 0; n < N; n++)
        for (int64_t oc = 0; oc < C; oc++) {
            int64_t a = oc / g, b = oc % g;      /* out channel oc <- in channel b*cg + a */
            int64_t ic_ = b * cg + a;
            memcpy(out->data + (n * C + oc) * HW, in->data + (n * C + ic_) * HW, (size_t)HW * sizeof(float));
        }
    return LECNN_OK;
}
lecnn_status lecnn_cpu_layernorm_ch(const lecnn_tensor* in, const float* gamma, const float* beta, float eps, lecnn_tensor* out) {
    if (!is4(in) || !out || !in->data || !gamma || !beta) return LECNN_ERR_INVALID_ARGUMENT;
    if (in != out) {
        lecnn_status st = lecnn_tensor_resize(out, 4, in->shape);
        if (st != LECNN_OK) return st;
    }
    int64_t N = in->shape[0], C = in->shape[1], HW = in->shape[2] * in->shape[3];
    for (int64_t n = 0; n < N; n++) for (int64_t i = 0; i < HW; i++) {
        float sum = 0.0f, sums = 0.0f;
        for (int64_t c = 0; c < C; c++) { float v = in->data[(n * C + c) * HW + i]; sum += v; sums += v * v; }
        float mean = sum / (float)C;
        float var = sums / (float)C - mean * mean;
        if (var < 0.0f) var = 0.0f;
        float inv = 1.0f / sqrtf(var + eps);
        for (int64_t c = 0; c < C; c++) {
            float v = in->data[(n * C + c) * HW + i];
            out->data[(n * C + c) * HW + i] = (v - mean) * inv * gamma[c] + beta[c];
        }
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
