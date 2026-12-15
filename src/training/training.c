#include "lecnn/training.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double tr_now_ms(void) {
    struct timespec ts; timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static int tr_prof(void) {
    static int p = -1;
    if (p < 0) p = getenv("LECNN_PROFILE") ? 1 : 0;
    return p;
}
#ifdef LECNN_WITH_VULKAN
#include "../core/context_internal.h"
#include "vk_backend_internal.h"
#endif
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

/* ---------------- graph trainer ---------------- */
float lecnn_mse_loss_grad(const float* pred, const float* target, int64_t n, float* grad_out) {
    if (!pred || !target || n <= 0) return 0.0f;
    double s = 0;
    for (int64_t i = 0; i < n; i++) { float d = pred[i] - target[i]; s += (double)d * d; if (grad_out) grad_out[i] = 2.0f * d / (float)n; }
    return (float)(s / n);
}
float lecnn_charbonnier_loss_grad(const float* pred, const float* target, int64_t n, float eps, float* grad_out) {
    if (!pred || !target || n <= 0) return 0.0f;
    double s = 0;
    for (int64_t i = 0; i < n; i++) {
        float d = pred[i] - target[i];
        float denom = sqrtf(d * d + eps * eps);
        s += denom;
        if (grad_out) grad_out[i] = d / denom / (float)n;
    }
    return (float)(s / n);
}
float lecnn_ragan_loss_grad(const float* Cr, const float* Cf, int64_t n,
                            int for_discriminator, float* grad_Cr, float* grad_Cf) {
    if (!Cr || !Cf || n <= 0) return 0.0f;
    double s = 0;
    for (int64_t i = 0; i < n; i++) {
        float diff = Cr[i] - Cf[i];               /* >0: real relatively more real */
        float ad = fabsf(diff);
        float sp_neg = log1pf(expf(-ad)) + (diff < 0 ? -diff : 0.0f); /* softplus(-diff) */
        float sp_pos = log1pf(expf(-ad)) + (diff > 0 ? diff : 0.0f);  /* softplus(+diff) */
        float p = 1.0f / (1.0f + expf(-diff));    /* sigmoid(-diff) */
        if (for_discriminator) {
            s += 2.0 * sp_neg;
            if (grad_Cr) grad_Cr[i] = -2.0f * p / (float)n;
            if (grad_Cf) grad_Cf[i] = 2.0f * p / (float)n;
        } else {
            s += 2.0 * sp_pos;
            if (grad_Cr) grad_Cr[i] = 2.0f * (1.0f - p) / (float)n;
            if (grad_Cf) grad_Cf[i] = -2.0f * (1.0f - p) / (float)n;
        }
    }
    return (float)(s / n);
}

struct lecnn_trainer {
    lecnn_graph* graph;
    uint32_t nslots;
    lecnn_loss_kind loss_kind;
    float loss_eps;
    lecnn_adamw** opts;    /* per weight/bias slot, NULL otherwise */
    float** masters;       /* FP32 master weights per param slot */
    float** pgrads;        /* FP32 param grads per param slot */
    float** grads;         /* per-slot activation grads (lazy) */
    int64_t* grad_n;       /* numel each grads[i] is sized for */
};

static float* slot_as_f32(lecnn_tensor* t, lecnn_tensor* tmp) {
    if (t->dtype == LECNN_F32) return t->data;
    memset(tmp, 0, sizeof(*tmp));
    if (lecnn_tensor_create(tmp, LECNN_F32, t->dims, t->shape) != LECNN_OK) return NULL;
    int64_t n = lecnn_tensor_numel(t);
    if (t->dtype == LECNN_F16) {
        const uint16_t* h = (const uint16_t*)t->data;
        for (int64_t i = 0; i < n; i++) tmp->data[i] = lecnn_half_to_float(h[i]);
    } else if (t->dtype == LECNN_I8) {
        float sc = (t->scales && t->num_scales > 0) ? t->scales[0] : 1.0f;
        const int8_t* q = (const int8_t*)t->data;
        for (int64_t i = 0; i < n; i++) tmp->data[i] = (float)q[i] * sc;
    } else { lecnn_tensor_release(tmp); return NULL; }
    return tmp->data;
}
static float* ensure_grad(lecnn_trainer* tr, uint32_t slot) {
    lecnn_tensor* t = &tr->graph->slots[slot];
    int64_t n = lecnn_tensor_numel(t);
    if (!tr->grads[slot] || tr->grad_n[slot] != n) {
        free(tr->grads[slot]);
        tr->grads[slot] = (float*)calloc((size_t)(n ? n : 1), sizeof(float));
        tr->grad_n[slot] = n;
        if (!tr->grads[slot]) return NULL;
    }
    return tr->grads[slot];
}
static int grad_add(lecnn_trainer* tr, uint32_t slot, const float* src, int64_t n);
#ifdef LECNN_WITH_VULKAN
static double g_bwd_gpu_ms = 0, g_bwd_cpu_ms = 0;
static int g_bwd_gpu_calls = 0, g_bwd_cpu_calls = 0;
/* GPU FP16 conv backward via GEMMs. Returns 1=done, 0=fallback to CPU, -1=error. */
static int trainer_gpu_backward_conv(lecnn_trainer* tr, lecnn_context* ctx, lecnn_node* nd,
                                     const float* go, const float* out_act) {
    double tb0 = tr_prof() ? tr_now_ms() : 0;
    if (ctx->backend != LECNN_BACKEND_VULKAN || !ctx->vk) return 0;
    vk_ctx* vk = (vk_ctx*)ctx->vk;
    lecnn_graph* g = tr->graph;
    lecnn_tensor* in_t = &g->slots[nd->inputs[0]];
    lecnn_tensor* w_t = &g->slots[nd->weight];
    lecnn_tensor* out_t = &g->slots[nd->output];
    int is16 = (in_t->dtype == LECNN_F16 && w_t->dtype == LECNN_F16);
    int is32 = (in_t->dtype == LECNN_F32 && w_t->dtype == LECNN_F32);
    if (!is16 && !is32) return 0;
    if (nd->stride_h != 1 || nd->stride_w != 1 || (nd->groups > 1) || in_t->shape[0] != 1) return 0;
    if (nd->kernel_h > 1 || nd->kernel_w > 1) return 0; /* dilation not in backward kernels */
    if (!in_t->device_buffer || !w_t->device_buffer) return 0;
    uint32_t cin = (uint32_t)in_t->shape[1], hin = (uint32_t)in_t->shape[2], win = (uint32_t)in_t->shape[3];
    uint32_t cout = (uint32_t)w_t->shape[0], kh = (uint32_t)w_t->shape[2], kw = (uint32_t)w_t->shape[3];
    uint32_t hout = (uint32_t)out_t->shape[2], wout = (uint32_t)out_t->shape[3];
    uint32_t ktot = cin * kh * kw, hwout = hout * wout;
    /* Coop FP16 backward only at %64 shapes; otherwise FP32 SGEMM backward
       (bounds-guarded tiles, any shape) with FP16->FP32 convert scratches. */
    int coop_ok = is16 && !((cout % 64) || (ktot % 64) || (hwout % 64));
    int use_sgemm = !coop_ok;
    /* masked gout (fused relu); FP16-packed (coop) or FP32 (sgemm) upload */
    int64_t gon = lecnn_tensor_numel(out_t);
    void* pack = malloc((size_t)gon * (coop_ok ? 2 : 4));
    if (!pack) return -1;
    for (int64_t i = 0; i < gon; i++) {
        float v = go[i];
        if (nd->relu && out_act[i] <= 0.0f) v = 0.0f;
        if (coop_ok) ((uint16_t*)pack)[i] = lecnn_float_to_half(v);
        else ((float*)pack)[i] = v;
    }
    vk_buffer* goutb = vk_buffer_acquire(vk, (size_t)gon * (coop_ok ? 2 : 4));
    vk_buffer* xbuf32 = (use_sgemm && is16) ? vk_buffer_acquire(vk, (size_t)cin * hin * win * 4) : NULL;
    vk_buffer* wbuf32 = (use_sgemm && is16) ? vk_buffer_acquire(vk, (size_t)cout * ktot * 4) : NULL;
    vk_buffer* gwbuf = vk_buffer_acquire(vk, (size_t)cout * ktot * 4);
    vk_buffer* gimg = vk_buffer_acquire(vk, (size_t)ktot * hwout * 4);
    vk_buffer* gxbuf = vk_buffer_acquire(vk, (size_t)cin * hin * win * 4);
    vk_buffer* gbbuf = (nd->bias != UINT32_MAX) ? vk_buffer_acquire(vk, (size_t)cout * 4) : NULL;
    int ok = goutb && gwbuf && gimg && gxbuf && (!nd->bias || nd->bias == UINT32_MAX || gbbuf) &&
             (coop_ok || !is16 || (xbuf32 && wbuf32));
    lecnn_status st = LECNN_ERR_BACKEND;
    /* One GPU batch for all backward kernels, then one bulk download. */
    int want_gw = ok && tr->pgrads[nd->weight] != NULL;
    int want_gb = ok && nd->bias != UINT32_MAX && tr->pgrads[nd->bias] != NULL;
    vk_buffer* xsrc = (vk_buffer*)in_t->device_buffer;
    vk_buffer* wsrc = (vk_buffer*)w_t->device_buffer;
    if (ok && vk_batch_begin(vk) != LECNN_OK) ok = 0;
    if (ok && use_sgemm && is16) { /* FP16 acts/weights -> FP32 scratches for SGEMM backward */
        if (vk_dispatch_convert_f16_to_f32(vk, xsrc, xbuf32, (uint64_t)cin * hin * win) != LECNN_OK ||
            vk_dispatch_convert_f16_to_f32(vk, wsrc, wbuf32, (uint64_t)cout * ktot) != LECNN_OK) ok = 0;
        else { xsrc = xbuf32; wsrc = wbuf32; }
    }
    if (ok && vk_upload(vk, goutb, pack, (size_t)gon * (coop_ok ? 2 : 4)) == LECNN_OK)
        st = coop_ok ? vk_dispatch_gradw_gemm_f16(vk, goutb, xsrc, gwbuf,
                                        cin, hin, win, hout, wout, cout, kh, kw, nd->pad_h, nd->pad_w)
                  : vk_dispatch_gradw_sgemm(vk, goutb, xsrc, gwbuf,
                                        cin, hin, win, hout, wout, cout, kh, kw, nd->pad_h, nd->pad_w);
    if (ok && st == LECNN_OK && want_gb) {
        lecnn_status gst = coop_ok ? vk_dispatch_reduce_bias_grad(vk, goutb, gbbuf, cout, hwout)
                                : vk_dispatch_reduce_bias_grad_f32(vk, goutb, gbbuf, cout, hwout);
        if (gst != LECNN_OK) { ok = 0; st = gst; }
    }
    if (ok && st == LECNN_OK) {
        st = coop_ok ? vk_dispatch_gradx_gemm_f16(vk, wsrc, goutb, gimg, cout, ktot, hwout)
                  : vk_dispatch_gradx_sgemm(vk, wsrc, goutb, gimg, cout, ktot, hwout);
        if (st == LECNN_OK) st = vk_dispatch_col2im(vk, gimg, gxbuf, cin, hin, win, hout, wout, kh, kw, nd->pad_h, nd->pad_w);
        if (st != LECNN_OK) ok = 0;
    }
    if (vk_batch_end(vk) != LECNN_OK) ok = 0;
    if (ok) {
        const vk_buffer* srcs[3]; size_t sizes[3]; uint32_t ndl = 0;
        size_t gw_bytes = (size_t)cout * ktot * 4, gb_bytes = (size_t)cout * 4, gx_bytes = (size_t)cin * hin * win * 4;
        if (want_gw) { srcs[ndl] = gwbuf; sizes[ndl++] = gw_bytes; }
        if (want_gb) { srcs[ndl] = gbbuf; sizes[ndl++] = gb_bytes; }
        srcs[ndl] = gxbuf; sizes[ndl++] = gx_bytes;
        size_t tot = gw_bytes + gb_bytes + gx_bytes;
        float* host = (float*)malloc(tot);
        if (!host || vk_download_many(vk, srcs, sizes, ndl, host) != LECNN_OK) {
            ok = 0;
        } else {
            size_t off = 0;
            if (want_gw) {
                int64_t wn = (int64_t)cout * ktot;
                for (int64_t i = 0; i < wn; i++) tr->pgrads[nd->weight][i] += host[i];
                off += gw_bytes / 4;
            }
            if (want_gb) {
                for (uint32_t i = 0; i < cout; i++) tr->pgrads[nd->bias][i] += host[off + i];
                off += gb_bytes / 4;
            }
            ok = grad_add(tr, nd->inputs[0], host + off, (int64_t)cin * hin * win);
        }
        free(host);
    }
    vk_batch_end(vk); /* restore non-batching state on all paths */
    if (xbuf32) vk_buffer_release(vk, xbuf32);
    if (wbuf32) vk_buffer_release(vk, wbuf32);
    if (goutb) vk_buffer_release(vk, goutb);
    if (gwbuf) vk_buffer_release(vk, gwbuf);
    if (gimg) vk_buffer_release(vk, gimg);
    if (gxbuf) vk_buffer_release(vk, gxbuf);
    if (gbbuf) vk_buffer_release(vk, gbbuf);
    free(pack);
    if (tr_prof()) g_bwd_gpu_ms += tr_now_ms() - tb0;
    if (!ok) return (st == LECNN_ERR_UNSUPPORTED) ? 0 : -1;
    g_bwd_gpu_calls++;
    return 1;
}
#endif

static int grad_add(lecnn_trainer* tr, uint32_t slot, const float* src, int64_t n) {
    float* g = ensure_grad(tr, slot);
    if (!g) return 0;
    for (int64_t i = 0; i < n; i++) g[i] += src[i];
    return 1;
}

lecnn_trainer* lecnn_trainer_create(lecnn_graph* graph, float lr, float weight_decay) {
    if (!graph) return NULL;
    lecnn_trainer* tr = (lecnn_trainer*)calloc(1, sizeof(*tr));
    if (!tr) return NULL;
    tr->graph = graph;
    tr->nslots = graph->slot_count;
    tr->opts = (lecnn_adamw**)calloc(tr->nslots, sizeof(void*));
    tr->masters = (float**)calloc(tr->nslots, sizeof(void*));
    tr->pgrads = (float**)calloc(tr->nslots, sizeof(void*));
    tr->grads = (float**)calloc(tr->nslots, sizeof(void*));
    tr->grad_n = (int64_t*)calloc(tr->nslots, sizeof(int64_t));
    if (!tr->opts || !tr->masters || !tr->pgrads || !tr->grads || !tr->grad_n) { lecnn_trainer_destroy(tr); return NULL; }
    for (uint32_t s = 0; s < tr->nslots; s++) {
        lecnn_tensor* t = &graph->slots[s];
        if (!(t->flags & LECNN_TENSOR_WEIGHT)) continue;
        if (t->dtype == LECNN_I4 || t->dtype == LECNN_I8) { lecnn_trainer_destroy(tr); return NULL; }
        int64_t n = lecnn_tensor_numel(t);
        tr->masters[s] = (float*)malloc((size_t)(n ? n : 1) * sizeof(float));
        tr->pgrads[s] = (float*)calloc((size_t)(n ? n : 1), sizeof(float));
        tr->opts[s] = lecnn_adamw_create(n, lr, 0.9f, 0.999f, 1e-8f, weight_decay);
        if (!tr->masters[s] || !tr->pgrads[s] || !tr->opts[s]) { lecnn_trainer_destroy(tr); return NULL; }
        if (t->dtype == LECNN_F16) {
            const uint16_t* h = (const uint16_t*)t->data;
            for (int64_t i = 0; i < n; i++) tr->masters[s][i] = lecnn_half_to_float(h[i]);
        } else if (t->data) memcpy(tr->masters[s], t->data, (size_t)n * sizeof(float));
    }
    return tr;
}
void lecnn_trainer_destroy(lecnn_trainer* tr) {
    if (!tr) return;
    if (tr->opts) for (uint32_t s = 0; s < tr->nslots; s++) lecnn_adamw_destroy(tr->opts[s]);
    if (tr->masters) for (uint32_t s = 0; s < tr->nslots; s++) free(tr->masters[s]);
    if (tr->pgrads) for (uint32_t s = 0; s < tr->nslots; s++) free(tr->pgrads[s]);
    if (tr->grads) for (uint32_t s = 0; s < tr->nslots; s++) free(tr->grads[s]);
    free(tr->opts); free(tr->masters); free(tr->pgrads); free(tr->grads); free(tr->grad_n);
    free(tr);
}

void lecnn_trainer_set_loss(lecnn_trainer* tr, lecnn_loss_kind kind, float eps) {
    if (!tr) return;
    tr->loss_kind = kind;
    tr->loss_eps = eps > 0 ? eps : 1e-3f;
}
static float trainer_accumulate_impl(lecnn_trainer* tr, lecnn_context* ctx, const lecnn_tensor* target, const float* grad_out) {
    if (!tr || !ctx || (target == NULL) == (grad_out == NULL)) return -1.0f;
    if (target && !target->data) return -1.0f;
    double tp0 = tr_prof() ? tr_now_ms() : 0, tp1, tp2, tp3;
    lecnn_graph* g = tr->graph;
    /* pack masters -> compute slots */
    for (uint32_t s = 0; s < tr->nslots; s++) {
        if (!tr->masters[s]) continue;
        lecnn_tensor* t = &g->slots[s];
        int64_t n = lecnn_tensor_numel(t);
        if (t->dtype == LECNN_F16) {
            uint16_t* h = (uint16_t*)t->data;
            for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(tr->masters[s][i]);
        } else if (t->data) memcpy(t->data, tr->masters[s], (size_t)n * sizeof(float));
        lecnn_tensor_mark_dirty(t); /* force device re-upload on next forward */
    }
    /* zero activation grads */
    for (uint32_t s = 0; s < tr->nslots; s++)
        if (tr->grads[s]) memset(tr->grads[s], 0, (size_t)tr->grad_n[s] * sizeof(float));
    tp1 = tr_prof() ? tr_now_ms() : 0;
    if (lecnn_graph_forward_save(ctx, g) != LECNN_OK) return -1.0f;
    tp2 = tr_prof() ? tr_now_ms() : 0;

    lecnn_tensor* out_t = &g->slots[g->output_slot];
    lecnn_tensor tmp_out; memset(&tmp_out, 0, sizeof(tmp_out));
    float* out_f32 = slot_as_f32(out_t, &tmp_out);
    if (!out_f32) return -1.0f;
    int64_t on = lecnn_tensor_numel(out_t);
    if (target && on != lecnn_tensor_numel(target)) { lecnn_tensor_release(&tmp_out); return -1.0f; }
    float* gout = ensure_grad(tr, g->output_slot);
    if (!gout) { lecnn_tensor_release(&tmp_out); return -1.0f; }
    float loss = 0.0f;
    if (grad_out) {
        memcpy(gout, grad_out, (size_t)on * sizeof(float));
    } else if (tr->loss_kind == LECNN_LOSS_MSE) {
        loss = lecnn_mse_loss_grad(out_f32, target->data, on, gout);
    } else if (tr->loss_kind == LECNN_LOSS_CHARBONNIER) {
        loss = lecnn_charbonnier_loss_grad(out_f32, target->data, on, tr->loss_eps, gout);
    } else {
        loss = lecnn_l1_loss_grad(out_f32, target->data, on, gout);
    }

    /* reverse traversal */
    for (uint32_t ni = g->node_count; ni-- > 0;) {
        lecnn_node* nd = &g->nodes[ni];
        float* go = tr->grads[nd->output];
        if (!go) continue; /* unused output (dead node) */
        lecnn_tensor* in_t = &g->slots[nd->inputs[0]];
        lecnn_tensor tin, tw, tout_act;
        memset(&tin, 0, sizeof(tin)); memset(&tw, 0, sizeof(tw)); memset(&tout_act, 0, sizeof(tout_act));
        float* in_f32 = slot_as_f32(in_t, &tin);
        float* out_act = slot_as_f32(&g->slots[nd->output], &tout_act);
        if (!in_f32 || !out_act) { lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); lecnn_tensor_release(&tmp_out); return -1.0f; }
        int64_t gon = lecnn_tensor_numel(&g->slots[nd->output]);
        switch (nd->op) {
            case LECNN_OP_CONV2D: {
#ifdef LECNN_WITH_VULKAN
                {
                    int gr = trainer_gpu_backward_conv(tr, ctx, nd, go, out_act);
                    if (gr > 0) { lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); break; }
                    if (gr < 0) { lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); lecnn_tensor_release(&tmp_out); return -1.0f; }
                    g_bwd_cpu_calls++;
                }
#endif
                /* fused relu mask from post-activation (monotonic) */
                float* gconv = go;
                float* masked = NULL;
                if (nd->relu) {
                    masked = (float*)malloc((size_t)gon * sizeof(float));
                    for (int64_t i = 0; i < gon; i++) masked[i] = out_act[i] > 0.0f ? go[i] : 0.0f;
                    gconv = masked;
                }
                lecnn_tensor* w_t = &g->slots[nd->weight];
                float* w_f32 = slot_as_f32(w_t, &tw);
                if (!w_f32) { free(masked); lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); lecnn_tensor_release(&tmp_out); return -1.0f; }
                lecnn_tensor in_wrap = *in_t, w_wrap = *w_t, go_wrap = g->slots[nd->output];
                if (in_t->dtype != LECNN_F32) { in_wrap.data = in_f32; in_wrap.dtype = LECNN_F32; lecnn_tensor_recompute_strides(&in_wrap); }
                if (w_t->dtype != LECNN_F32) { w_wrap.data = w_f32; w_wrap.dtype = LECNN_F32; lecnn_tensor_recompute_strides(&w_wrap); }
                go_wrap.data = gconv; go_wrap.dtype = LECNN_F32;
                lecnn_tensor gin_t, gw_t, gb_t;
                memset(&gin_t, 0, sizeof(gin_t)); memset(&gw_t, 0, sizeof(gw_t)); memset(&gb_t, 0, sizeof(gb_t));
                lecnn_tensor* bt = (nd->bias != UINT32_MAX) ? &g->slots[nd->bias] : NULL;
                lecnn_status st = lecnn_backward_conv2d(&in_wrap, &w_wrap, &go_wrap, &gin_t, &gw_t, bt ? &gb_t : NULL,
                                                        nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups ? nd->groups : 1);
                int ok = (st == LECNN_OK);
                if (ok) ok = grad_add(tr, nd->inputs[0], gin_t.data, lecnn_tensor_numel(&gin_t));
                if (ok && tr->pgrads[nd->weight]) {
                    int64_t wn = lecnn_tensor_numel(&gw_t);
                    for (int64_t i = 0; i < wn; i++) tr->pgrads[nd->weight][i] += gw_t.data[i];
                }
                if (ok && bt && tr->pgrads[nd->bias]) {
                    int64_t bn = lecnn_tensor_numel(&gb_t);
                    for (int64_t i = 0; i < bn; i++) tr->pgrads[nd->bias][i] += gb_t.data[i];
                }
                lecnn_tensor_release(&gin_t); lecnn_tensor_release(&gw_t); lecnn_tensor_release(&gb_t);
                free(masked);
                if (!ok) { lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); lecnn_tensor_release(&tmp_out); return -1.0f; }
                break;
            }
            case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: {
                float alpha = nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f;
                float* tmp = (float*)malloc((size_t)gon * sizeof(float));
                lecnn_backward_relu(in_f32, go, tmp, gon, alpha);
                grad_add(tr, nd->inputs[0], tmp, gon);
                free(tmp);
                break;
            }
            case LECNN_OP_CLAMP: {
                float* tmp = (float*)malloc((size_t)gon * sizeof(float));
                for (int64_t i = 0; i < gon; i++) tmp[i] = (in_f32[i] >= nd->alpha && in_f32[i] <= nd->beta) ? go[i] : 0.0f;
                grad_add(tr, nd->inputs[0], tmp, gon);
                free(tmp);
                break;
            }
            case LECNN_OP_PIXELSHUFFLE: {
                lecnn_tensor* ot = &g->slots[nd->output];
                int64_t in_n = lecnn_tensor_numel(in_t);
                float* tmp = (float*)calloc((size_t)in_n, sizeof(float));
                lecnn_backward_pixelshuffle(go, ot->shape[0], ot->shape[1], ot->shape[2], ot->shape[3], nd->upscale, tmp);
                grad_add(tr, nd->inputs[0], tmp, in_n);
                free(tmp);
                break;
            }
            case LECNN_OP_ADD: {
                grad_add(tr, nd->inputs[0], go, gon);
                grad_add(tr, nd->inputs[1], go, gon);
                break;
            }
            case LECNN_OP_MUL: {
                lecnn_tensor tb; memset(&tb, 0, sizeof(tb));
                float* b_f32 = slot_as_f32(&g->slots[nd->inputs[1]], &tb);
                if (!b_f32) { lecnn_tensor_release(&tb); lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act); lecnn_tensor_release(&tmp_out); return -1.0f; }
                float* ta = (float*)malloc((size_t)gon * sizeof(float));
                float* tbb = (float*)malloc((size_t)gon * sizeof(float));
                for (int64_t i = 0; i < gon; i++) { ta[i] = go[i] * b_f32[i]; tbb[i] = go[i] * in_f32[i]; }
                grad_add(tr, nd->inputs[0], ta, gon);
                grad_add(tr, nd->inputs[1], tbb, gon);
                free(ta); free(tbb);
                lecnn_tensor_release(&tb);
                break;
            }
            case LECNN_OP_CONCAT: {
                lecnn_tensor* at = in_t;
                lecnn_tensor* bt2 = &g->slots[nd->inputs[1]];
                int64_t plane_a = at->shape[1] * at->shape[2] * at->shape[3];
                int64_t plane_b = bt2->shape[1] * bt2->shape[2] * bt2->shape[3];
                float* ga = ensure_grad(tr, nd->inputs[0]);
                float* gb2 = ensure_grad(tr, nd->inputs[1]);
                if (ga && gb2) {
                    for (int64_t n = 0; n < at->shape[0]; n++) {
                        for (int64_t i = 0; i < plane_a; i++) ga[n * plane_a + i] += go[n * (plane_a + plane_b) + i];
                        for (int64_t i = 0; i < plane_b; i++) gb2[n * plane_b + i] += go[n * (plane_a + plane_b) + plane_a + i];
                    }
                }
                break;
            }
        }
        lecnn_tensor_release(&tin); lecnn_tensor_release(&tw); lecnn_tensor_release(&tout_act);
    }
    lecnn_tensor_release(&tmp_out);
    if (tr_prof()) {
        tp3 = tr_now_ms();
        fprintf(stderr, "[train-prof] pack=%.3f fwd=%.3f loss+bwd=%.3f ms\n", tp1 - tp0, tp2 - tp1, tp3 - tp2);
    }
    return loss;
}

float lecnn_trainer_accumulate(lecnn_trainer* tr, lecnn_context* ctx,
                               const lecnn_tensor* target, const float* grad_out) {
    return trainer_accumulate_impl(tr, ctx, target, grad_out);
}
void lecnn_trainer_apply(lecnn_trainer* tr) {
    if (!tr) return;
    if (tr_prof()) {
        fprintf(stderr, "[train-prof] gpu-bwd convs=%d calls=%d (cpu-fallback convs=%d)\n",
                g_bwd_gpu_calls, (int)g_bwd_gpu_ms, g_bwd_cpu_calls);
        g_bwd_gpu_ms = 0; g_bwd_cpu_ms = 0; g_bwd_gpu_calls = 0; g_bwd_cpu_calls = 0;
    }
    for (uint32_t s = 0; s < tr->nslots; s++) {
        if (!tr->masters[s]) continue;
        int64_t n = lecnn_tensor_numel(&tr->graph->slots[s]);
        lecnn_adamw_step(tr->opts[s], tr->masters[s], tr->pgrads[s]);
        memset(tr->pgrads[s], 0, (size_t)n * sizeof(float));
    }
}
const float* lecnn_trainer_input_grad(const lecnn_trainer* tr, int64_t* numel_out) {
    if (!tr) return NULL;
    uint32_t s = tr->graph->input_slot;
    if (numel_out) *numel_out = tr->grad_n[s];
    return tr->grads[s];
}
float lecnn_trainer_step(lecnn_trainer* tr, lecnn_context* ctx, const lecnn_tensor* target) {
    double t0 = tr_prof() ? tr_now_ms() : 0;
    float loss = trainer_accumulate_impl(tr, ctx, target, NULL);
    if (loss < 0) return loss;
    double t1 = tr_prof() ? tr_now_ms() : 0;
    lecnn_trainer_apply(tr);
    if (tr_prof()) fprintf(stderr, "[train-prof] apply=%.3f ms (accumulate %.3f)\n", tr_now_ms() - t1, t1 - t0);
    return loss;
}
