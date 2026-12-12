#include "lecnn/training.h"
#include <math.h>
void lecnn_backward_relu(const float* input, const float* grad_out, float* grad_in, int64_t n, float alpha) {
    for (int64_t i = 0; i < n; i++) grad_in[i] = grad_out[i] * (input[i] > 0 ? 1.0f : alpha);
}
lecnn_status lecnn_backward_pixelshuffle(const float* grad_out, int64_t n, int64_t c, int64_t hout, int64_t wout, uint32_t r, float* grad_in) {
    if (!grad_out || !grad_in || r == 0 || hout % r || wout % r) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t h = hout / r, w = wout / r;
    for (int64_t nn = 0; nn < n; nn++)
    for (int64_t cc = 0; cc < c; cc++)
    for (int64_t i = 0; i < h; i++)
    for (int64_t j = 0; j < w; j++)
    for (uint32_t a = 0; a < r; a++)
    for (uint32_t b = 0; b < r; b++) {
        int64_t ic = ((cc * r + a) * r + b);
        grad_in[((nn * (c * r * r) + ic) * h + i) * w + j] =
            grad_out[((nn * c + cc) * hout + (i * r + a)) * wout + (j * r + b)];
    }
    return LECNN_OK;
}
lecnn_status lecnn_backward_conv2d(const lecnn_tensor* in, const lecnn_tensor* w, const lecnn_tensor* gout,
                                   lecnn_tensor* gin, lecnn_tensor* gw, lecnn_tensor* gb,
                                   uint32_t sh, uint32_t sw, int32_t ph, int32_t pw, uint32_t groups) {
    if (!in || !w || !gout || sh == 0 || sw == 0) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t N = in->shape[0], Cin = in->shape[1], H = in->shape[2], W = in->shape[3];
    int64_t Cout = w->shape[0], KH = w->shape[2], KW = w->shape[3];
    int64_t Hout = gout->shape[2], Wout = gout->shape[3];
    int64_t cin_per_g = Cin / groups, cout_per_g = Cout / groups;
    if (gin) { lecnn_tensor_resize(gin, 4, in->shape); lecnn_tensor_fill(gin, 0); }
    if (gw) { lecnn_tensor_resize(gw, 4, w->shape); lecnn_tensor_fill(gw, 0); }
    if (gb) { int64_t bs[4] = { Cout, 1, 1, 1 }; lecnn_tensor_resize(gb, 4, bs); lecnn_tensor_fill(gb, 0); }
    for (int64_t n = 0; n < N; n++)
    for (int64_t oc = 0; oc < Cout; oc++) {
        int64_t g = oc / cout_per_g;
        for (int64_t oy = 0; oy < Hout; oy++)
        for (int64_t ox = 0; ox < Wout; ox++) {
            float go = gout->data[((n * Cout + oc) * Hout + oy) * Wout + ox];
            if (gb) gb->data[oc] += go;
            for (int64_t ic = 0; ic < cin_per_g; ic++) {
                int64_t ich = g * cin_per_g + ic;
                for (int64_t ky = 0; ky < KH; ky++)
                for (int64_t kx = 0; kx < KW; kx++) {
                    int64_t iy = (int64_t)oy * sh + ky - ph;
                    int64_t ix = (int64_t)ox * sw + kx - pw;
                    if (iy < 0 || iy >= H || ix < 0 || ix >= W) continue;
                    int64_t iidx = ((n * Cin + ich) * H + iy) * W + ix;
                    int64_t widx = ((oc * cin_per_g + ic) * KH + ky) * KW + kx;
                    if (gw) gw->data[widx] += go * in->data[iidx];
                    if (gin) gin->data[iidx] += go * w->data[widx];
                }
            }
        }
    }
    return LECNN_OK;
}
float lecnn_l1_loss_grad(const float* pred, const float* target, int64_t n, float* grad) {
    if (!pred || !target || n <= 0) return 0;
    double s = 0;
    for (int64_t i = 0; i < n; i++) { float d = pred[i] - target[i]; s += fabsf(d); if (grad) grad[i] = (d > 0 ? 1.0f : (d < 0 ? -1.0f : 0.0f)) / (float)n; }
    return (float)(s / n);
}
struct lecnn_adamw { int64_t n; float lr, b1, b2, eps, wd; uint64_t t; float* m; float* v; };
lecnn_adamw* lecnn_adamw_create(int64_t n, float lr, float b1, float b2, float eps, float wd) {
    if (n <= 0) return NULL;
    lecnn_adamw* o = (lecnn_adamw*)calloc(1, sizeof(*o)); if (!o) return NULL;
    o->n = n; o->lr = lr; o->b1 = b1; o->b2 = b2; o->eps = eps; o->wd = wd;
    o->m = (float*)calloc((size_t)n, sizeof(float)); o->v = (float*)calloc((size_t)n, sizeof(float));
    if (!o->m || !o->v) { free(o->m); free(o->v); free(o); return NULL; }
    return o;
}
void lecnn_adamw_destroy(lecnn_adamw* o) { if (!o) return; free(o->m); free(o->v); free(o); }
void lecnn_adamw_step(lecnn_adamw* o, float* p, const float* g) {
    if (!o || !p || !g) return;
    o->t++;
    float bc1 = 1.0f - powf(o->b1, (float)o->t), bc2 = 1.0f - powf(o->b2, (float)o->t);
    for (int64_t i = 0; i < o->n; i++) {
        o->m[i] = o->b1 * o->m[i] + (1 - o->b1) * g[i];
        o->v[i] = o->b2 * o->v[i] + (1 - o->b2) * g[i] * g[i];
        float mh = o->m[i] / bc1, vh = o->v[i] / bc2;
        p[i] -= o->lr * (mh / (sqrtf(vh) + o->eps) + o->wd * p[i]);
    }
}
