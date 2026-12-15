#include "context_internal.h"
#include "lecnn/ops.h"
#include "lecnn/quantization.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef LECNN_WITH_VULKAN
#include "vk_backend_internal.h"
#endif

static double now_ms(void) {
    struct timespec ts;
#if defined(_WIN32)
    /* MSVC clock() ticks at ~15.6ms — far too coarse for GPU timings.
       timespec_get(TIME_UTC) has sub-microsecond resolution. */
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
#endif
}
lecnn_status lecnn_context_create(lecnn_context** out, lecnn_backend_kind backend) {
    if (!out) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_context* ctx = (lecnn_context*)calloc(1, sizeof(*ctx));
    if (!ctx) return LECNN_ERR_OUT_OF_MEMORY;
    ctx->backend = backend;
    if (backend == LECNN_BACKEND_VULKAN) {
#ifdef LECNN_WITH_VULKAN
        ctx->vk = vk_create_ctx(ctx->device_name, sizeof(ctx->device_name));
        if (!ctx->vk) { free(ctx); return LECNN_ERR_BACKEND; }
#else
        free(ctx); return LECNN_ERR_BACKEND;
#endif
    } else {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "CPU reference");
    }
    *out = ctx;
    return LECNN_OK;
}
void lecnn_context_destroy(lecnn_context* ctx) {
    if (!ctx) return;
#ifdef LECNN_WITH_VULKAN
    if (ctx->vk) vk_destroy_ctx((vk_ctx*)ctx->vk);
#endif
    free(ctx);
}
lecnn_backend_kind lecnn_context_backend(const lecnn_context* ctx) { return ctx ? ctx->backend : LECNN_BACKEND_CPU; }
const char* lecnn_context_device_name(const lecnn_context* ctx) { return ctx ? ctx->device_name : "none"; }
double lecnn_context_last_execute_ms(const lecnn_context* ctx) { return ctx ? ctx->last_execute_ms : 0.0; }
double lecnn_context_last_gpu_ms(const lecnn_context* ctx) { return ctx ? ctx->last_gpu_ms : 0.0; }

/* shape inference for one node into slots[out]; assumes inputs shaped.
 * device_only: intermediates get shape metadata without host allocation
 * (Vulkan path allocates device buffers from the pool instead). */
static lecnn_status infer(lecnn_graph* g, const lecnn_node* nd, int device_only) {
    lecnn_tensor* in = &g->slots[nd->inputs[0]];
    lecnn_tensor* out = &g->slots[nd->output];
    switch (nd->op) {
        case LECNN_OP_CONV2D: {
            const lecnn_tensor* w = &g->slots[nd->weight];
            int64_t dh = nd->kernel_h ? nd->kernel_h : 1, dw = nd->kernel_w ? nd->kernel_w : 1;
            int64_t khe = (w->shape[2] - 1) * dh + 1, kwe = (w->shape[3] - 1) * dw + 1;
            int64_t ho = (in->shape[2] + 2 * nd->pad_h - khe) / (int64_t)nd->stride_h + 1;
            int64_t wo = (in->shape[3] + 2 * nd->pad_w - kwe) / (int64_t)nd->stride_w + 1;
            int64_t s[4] = { in->shape[0], w->shape[0], ho, wo };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: case LECNN_OP_CLAMP:
            return device_only ? lecnn_tensor_resize_nodata(out, in->dims, in->shape) : lecnn_tensor_resize(out, in->dims, in->shape);
        case LECNN_OP_PIXELSHUFFLE: {
            int64_t r = nd->upscale;
            int64_t s[4] = { in->shape[0], in->shape[1] / (r * r), in->shape[2] * r, in->shape[3] * r };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_ADD: case LECNN_OP_MUL: case LECNN_OP_SUB: case LECNN_OP_DIV: {
            const lecnn_tensor* b = &g->slots[nd->inputs[1]];
            if (in->dims > 4 || b->dims > 4) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t as[4] = {1, 1, 1, 1}, bs[4] = {1, 1, 1, 1}, os[4];
            for (int k = 0; k < in->dims; k++) as[4 - in->dims + k] = in->shape[k];
            for (int k = 0; k < b->dims; k++) bs[4 - b->dims + k] = b->shape[k];
            for (int d = 0; d < 4; d++) {
                if (as[d] == bs[d]) os[d] = as[d];
                else if (as[d] == 1) os[d] = bs[d];
                else if (bs[d] == 1) os[d] = as[d];
                else return LECNN_ERR_INVALID_ARGUMENT;
            }
            int odims = in->dims > b->dims ? in->dims : b->dims;
            return device_only ? lecnn_tensor_resize_nodata(out, odims, os + (4 - odims))
                               : lecnn_tensor_resize(out, odims, os + (4 - odims));
        }
        case LECNN_OP_CONCAT: {
            const lecnn_tensor* b = &g->slots[nd->inputs[1]];
            if (nd->axis != 1 || in->dims != 4 || b->dims != 4 || in->shape[0] != b->shape[0] ||
                in->shape[2] != b->shape[2] || in->shape[3] != b->shape[3]) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], in->shape[1] + b->shape[1], in->shape[2], in->shape[3] };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_MAXPOOL2D: case LECNN_OP_AVGPOOL2D: {
            if (in->dims != 4 || !nd->kernel_h || !nd->kernel_w) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t ho, wo;
            if (nd->groups & 1u) { /* pool flags in groups: bit0=ceil_mode, bit1=count_include_pad */
                ho = (in->shape[2] + 2 * nd->pad_h - nd->kernel_h + (int64_t)nd->stride_h - 1) / (int64_t)nd->stride_h + 1;
                wo = (in->shape[3] + 2 * nd->pad_w - nd->kernel_w + (int64_t)nd->stride_w - 1) / (int64_t)nd->stride_w + 1;
                while (ho > 1 && (ho - 1) * (int64_t)nd->stride_h >= in->shape[2] + nd->pad_h) ho--;
                while (wo > 1 && (wo - 1) * (int64_t)nd->stride_w >= in->shape[3] + nd->pad_w) wo--;
            } else {
                ho = (in->shape[2] + 2 * nd->pad_h - nd->kernel_h) / (int64_t)nd->stride_h + 1;
                wo = (in->shape[3] + 2 * nd->pad_w - nd->kernel_w) / (int64_t)nd->stride_w + 1;
            }
            if (ho <= 0 || wo <= 0) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], in->shape[1], ho, wo };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_SLICE_CH: {
            if (in->dims != 4 || nd->kernel_w <= nd->kernel_h || nd->kernel_w > (uint32_t)in->shape[1]) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], (int64_t)(nd->kernel_w - nd->kernel_h), in->shape[2], in->shape[3] };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_CHANNEL_SHUFFLE: {
            if (in->dims != 4 || !nd->upscale || in->shape[1] % nd->upscale) return LECNN_ERR_INVALID_ARGUMENT;
            return device_only ? lecnn_tensor_resize_nodata(out, 4, in->shape) : lecnn_tensor_resize(out, 4, in->shape);
        }
        case LECNN_OP_GLOBAL_AVGPOOL: {
            int64_t s[4] = { in->shape[0], in->shape[1], 1, 1 };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_SIGMOID: case LECNN_OP_SILU: case LECNN_OP_GELU: case LECNN_OP_MISH:
        case LECNN_OP_TANH: case LECNN_OP_HARDSWISH: case LECNN_OP_ERF: case LECNN_OP_SOFTPLUS:
        case LECNN_OP_SOFTMAX_CH: case LECNN_OP_CHANNEL_AFFINE: case LECNN_OP_LAYERNORM_CH:
            return device_only ? lecnn_tensor_resize_nodata(out, in->dims, in->shape) : lecnn_tensor_resize(out, in->dims, in->shape);
        case LECNN_OP_RESIZE: {
            if (in->dims != 4 || !nd->kernel_h || !nd->kernel_w) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], in->shape[1], nd->kernel_h, nd->kernel_w };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_RESHAPE: {
            /* target shape comes from the output slot as stored in the model file
               (converter resolves -1 against the example input shape). */
            int32_t td = out->dims;
            int64_t ts[4] = { out->shape[0], out->shape[1], out->shape[2], out->shape[3] };
            if (td <= 0 || td > 4) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t tn = 1; for (int k = 0; k < td; k++) { if (ts[k] <= 0) return LECNN_ERR_INVALID_ARGUMENT; tn *= ts[k]; }
            if (tn != lecnn_tensor_numel(in)) return LECNN_ERR_INVALID_ARGUMENT;
            return device_only ? lecnn_tensor_resize_nodata(out, td, ts) : lecnn_tensor_resize(out, td, ts);
        }
        case LECNN_OP_LINEAR: {
            const lecnn_tensor* w = &g->slots[nd->weight];
            /* inputs may be true 2D [B,K] or padded [B,K,1,1] (converter convention) */
            if (!(in->dims == 2 || (in->dims == 4 && in->shape[2] == 1 && in->shape[3] == 1)) || w->shape[1] != in->shape[1]) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], w->shape[0], 1, 1 };
            return device_only ? lecnn_tensor_resize_nodata(out, 2, s) : lecnn_tensor_resize(out, 2, s);
        }
        case LECNN_OP_TRANSPOSE: {
            if (in->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
            int perm[4]; for (int k = 0; k < 4; k++) perm[k] = (int)((nd->upscale >> (2 * k)) & 3u);
            int seen[4] = {0, 0, 0, 0};
            int64_t s[4];
            for (int k = 0; k < 4; k++) { if (perm[k] > 3 || seen[perm[k]]) return LECNN_ERR_INVALID_ARGUMENT; seen[perm[k]] = 1; s[k] = in->shape[perm[k]]; }
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
    }
    return LECNN_ERR_UNSUPPORTED;
}
#ifdef LECNN_WITH_VULKAN
/* Upload-if-stale helper for weight/bias slots: reuses the cached device
 * buffer when the tensor version is unchanged, re-uploads after mark_dirty. */
static vk_buffer* upload_weight(vk_ctx* vk, lecnn_tensor* t) {
    vk_buffer* b = (vk_buffer*)t->device_buffer;
    if (b && t->device_version == t->version && b->size >= t->size_bytes) return b;
    if (!b || b->size < t->size_bytes) {
        if (b) vk_buffer_release(vk, b);
        b = vk_buffer_acquire(vk, t->size_bytes);
        t->device_buffer = b;
    }
    if (!b || vk_upload(vk, b, t->data, t->size_bytes) != LECNN_OK) return NULL;
    t->device_version = t->version;
    return b;
}
/* INT4 weights repacked to 8-per-uint32 words on device (version-cached in
 * t->device_buffer; scales cached in t->device_buffer2). Returns packed
 * buffer or NULL. Used by both the fused GEMM path and dequant-to-FP32. */
static vk_buffer* pack_int4_weights(vk_ctx* vk, lecnn_tensor* w) {
    vk_buffer* wpbuf = (vk_buffer*)w->device_buffer;
    if (wpbuf && w->device_version == w->version) return wpbuf;
    if (wpbuf) { vk_buffer_release(vk, wpbuf); wpbuf = NULL; w->device_buffer = NULL; }
    int64_t wn = lecnn_tensor_numel(w);
    uint32_t nwords = (uint32_t)((wn + 7) / 8);
    uint32_t* words = (uint32_t*)calloc(nwords, sizeof(uint32_t));
    if (!words) return NULL;
    const uint8_t* pk = (const uint8_t*)w->data;
    for (int64_t i2 = 0; i2 < wn; i2++) {
        uint32_t nib = (i2 & 1) ? ((pk[i2 >> 1] >> 4) & 0xFu) : (pk[i2 >> 1] & 0xFu);
        words[i2 >> 3] |= nib << (((uint32_t)i2 & 7u) * 4u);
    }
    wpbuf = vk_buffer_acquire(vk, (size_t)nwords * 4);
    lecnn_status us = (!wpbuf || vk_upload(vk, wpbuf, words, (size_t)nwords * 4) != LECNN_OK) ? LECNN_ERR_BACKEND : LECNN_OK;
    free(words);
    if (us != LECNN_OK) { if (wpbuf) vk_buffer_release(vk, wpbuf); return NULL; }
    w->device_buffer = wpbuf;
    w->device_version = w->version;
    return wpbuf;
}
/* Scales buffer for a quantized weight slot (device_buffer2, version-checked
 * against the same version counter the caller captured before upload_weight). */
static vk_buffer* upload_scales(vk_ctx* vk, lecnn_tensor* w, int was_stale) {
    vk_buffer* sbuf = (vk_buffer*)w->device_buffer2;
    if (sbuf && !was_stale) return sbuf;
    if (sbuf) { vk_buffer_release(vk, sbuf); sbuf = NULL; w->device_buffer2 = NULL; }
    sbuf = vk_buffer_acquire(vk, (size_t)w->shape[0] * 4);
    if (!sbuf || vk_upload(vk, sbuf, w->scales, (size_t)w->shape[0] * 4) != LECNN_OK) return NULL;
    w->device_buffer2 = sbuf;
    return sbuf;
}
#endif

/* Convert any F32/F16 tensor to a fresh F32 temp (zero-init dst first). */
static lecnn_status tensor_to_f32(const lecnn_tensor* src, lecnn_tensor* dst) {
    lecnn_status st = lecnn_tensor_create(dst, LECNN_F32, src->dims, src->shape);
    if (st != LECNN_OK) return st;
    int64_t n = lecnn_tensor_numel(src);
    if (src->dtype == LECNN_F32) { memcpy(dst->data, src->data, (size_t)n * 4); }
    else if (src->dtype == LECNN_F16) {
        const uint16_t* h = (const uint16_t*)src->data;
        for (int64_t i = 0; i < n; i++) dst->data[i] = lecnn_half_to_float(h[i]);
    } else if (src->dtype == LECNN_I8 || src->dtype == LECNN_U8) {
        float scale = (src->scales && src->num_scales > 0) ? src->scales[0] : 1.0f;
        const int8_t* q = (const int8_t*)src->data;
        for (int64_t i = 0; i < n; i++) dst->data[i] = (float)q[i] * scale;
    } else { lecnn_tensor_release(dst); return LECNN_ERR_UNSUPPORTED; }
    return LECNN_OK;
}
/* Write F32 values into dst tensor storage (F32 copy or F16 pack). */
static void f32_write_to_tensor(const float* src, lecnn_tensor* dst) {
    int64_t n = lecnn_tensor_numel(dst);
    if (!dst->data) dst->data = (float*)calloc(1, dst->size_bytes ? dst->size_bytes : 4);
    if (dst->dtype == LECNN_F16) {
        uint16_t* h = (uint16_t*)dst->data;
        for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(src[i]);
    } else if (dst->dtype == LECNN_I8) {
        float scale = (dst->scales && dst->num_scales > 0) ? dst->scales[0] : 1.0f;
        int8_t* q = (int8_t*)dst->data;
        for (int64_t i = 0; i < n; i++) {
            float v = src[i] / scale;
            long iv = lrintf(v);
            if (iv < -128) iv = -128; else if (iv > 127) iv = 127;
            q[i] = (int8_t)iv;
        }
    } else if (dst->data) memcpy(dst->data, src, (size_t)n * 4);
}

/* Precomputed last-use table: slot -> last node index consuming it
   (UINT32_MAX if never consumed). Built once per execute (was O(N^2) rescans). */
static uint32_t* build_last_use_table(const lecnn_graph* g) {
    uint32_t* lut = (uint32_t*)malloc((g->slot_count ? g->slot_count : 1) * sizeof(uint32_t));
    if (!lut) return NULL;
    for (uint32_t s = 0; s < g->slot_count; s++) lut[s] = UINT32_MAX;
    for (uint32_t i = 0; i < g->node_count; i++) {
        const lecnn_node* n = &g->nodes[i];
        for (uint32_t k = 0; k < n->input_count; k++)
            if (n->inputs[k] < g->slot_count) lut[n->inputs[k]] = i;
    }
    return lut;
}

static lecnn_status graph_execute_impl(lecnn_context* ctx, lecnn_graph* graph, int save_acts, const uint32_t* last_use_lut);
static lecnn_status execute_guarded(lecnn_context* ctx, lecnn_graph* graph, int save_acts) {
    uint32_t* lut = build_last_use_table(graph);
    lecnn_status st = lut ? graph_execute_impl(ctx, graph, save_acts, lut) : LECNN_ERR_OUT_OF_MEMORY;
    free(lut);
    if (st != LECNN_OK && ctx && ctx->backend == LECNN_BACKEND_VULKAN) {
        /* Mid-graph error returns skip vk_batch_end; always restore a usable
           batching state so one bad node cannot poison the context. */
#ifdef LECNN_WITH_VULKAN
        vk_batch_end((vk_ctx*)ctx->vk);
#endif
    }
    return st;
}
lecnn_status lecnn_graph_execute(lecnn_context* ctx, lecnn_graph* graph) { return execute_guarded(ctx, graph, 0); }
lecnn_status lecnn_graph_forward_save(lecnn_context* ctx, lecnn_graph* graph) { return execute_guarded(ctx, graph, 1); }
static lecnn_status graph_execute_impl(lecnn_context* ctx, lecnn_graph* graph, int save_acts, const uint32_t* last_use_lut) {
    if (!ctx || !graph || graph->input_slot >= graph->slot_count) return LECNN_ERR_INVALID_ARGUMENT;
    double t0 = now_ms();
    lecnn_tensor* input = &graph->slots[graph->input_slot];
    if (!input->data || input->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
    /* ensure input dtype F32 host data exists */
    for (uint32_t i = 0; i < graph->node_count; i++) {
        lecnn_node* nd = &graph->nodes[i];
        lecnn_status st = infer(graph, nd, ctx->backend == LECNN_BACKEND_VULKAN);
        if (st != LECNN_OK) {
            if (getenv("LECNN_DEBUG")) fprintf(stderr, "[infer] node %u op=%d failed status=%d in_dims=%d in_shape=%lldx%lldx%lldx%lld w_dims=%d w_shape=%lldx%lldx%lldx%lld w_slot=%u\n",
                i, (int)nd->op, (int)st, graph->slots[nd->inputs[0]].dims,
                (long long)graph->slots[nd->inputs[0]].shape[0], (long long)graph->slots[nd->inputs[0]].shape[1],
                (long long)graph->slots[nd->inputs[0]].shape[2], (long long)graph->slots[nd->inputs[0]].shape[3],
                nd->weight != UINT32_MAX ? graph->slots[nd->weight].dims : -1,
                nd->weight != UINT32_MAX ? (long long)graph->slots[nd->weight].shape[0] : -1LL,
                nd->weight != UINT32_MAX ? (long long)graph->slots[nd->weight].shape[1] : -1LL,
                nd->weight != UINT32_MAX ? (long long)graph->slots[nd->weight].shape[2] : -1LL,
                nd->weight != UINT32_MAX ? (long long)graph->slots[nd->weight].shape[3] : -1LL,
                nd->weight);
            ctx->last_execute_ms = now_ms() - t0; return st;
        }
    }
#ifdef LECNN_WITH_VULKAN
    if (ctx->backend == LECNN_BACKEND_VULKAN) {
        vk_ctx* vk = (vk_ctx*)ctx->vk;
        vk_timing_reset(vk);
        static int prof = -1;
        if (prof < 0) prof = getenv("LECNN_PROFILE") ? 1 : 0;
        double tp = now_ms();
        if (vk_batch_begin(vk) != LECNN_OK) return LECNN_ERR_BACKEND;
        if (prof) fprintf(stderr, "[prof] infer+begin %.3f ms\n", now_ms() - tp);
        /* upload input + weights lazily; persistent weights cached in device_buffer */
        lecnn_tensor* inp = &graph->slots[graph->input_slot];
        vk_buffer* inbuf = inp->device_buffer;
        if (!inbuf || ((vk_buffer*)inbuf)->size < inp->size_bytes) {
            if (inbuf) vk_buffer_release(vk, (vk_buffer*)inbuf);
            inbuf = vk_buffer_acquire(vk, inp->size_bytes);
            if (!inbuf) return LECNN_ERR_BACKEND;
            inp->device_buffer = inbuf;
        }
        if (vk_upload(vk, inbuf, inp->data, inp->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
        for (uint32_t i = 0; i < graph->node_count; i++) {
            lecnn_node* nd = &graph->nodes[i];
            lecnn_tensor* in = &graph->slots[nd->inputs[0]];
            lecnn_tensor* out = &graph->slots[nd->output];
            double node_t0 = now_ms();
            if (getenv("LECNN_DEBUG")) fprintf(stderr, "[node] %u op=%d in=%lldx%lldx%lldx%lld w=%u b=%u\n", i, (int)nd->op,
                (long long)in->shape[0], (long long)in->shape[1], (long long)in->shape[2], (long long)in->shape[3],
                nd->weight, nd->bias);
            /* free host data of transient to save CPU RAM during GPU path */
            if (!save_acts && nd->op != LECNN_OP_RELU && nd->op != LECNN_OP_LEAKY_RELU && nd->op != LECNN_OP_CLAMP) {
                free(out->data); out->data = NULL;
                int64_t on = lecnn_tensor_numel(out);
                out->size_bytes = (out->dtype == LECNN_I4 || out->dtype == LECNN_FP4)
                    ? (size_t)((on + 1) / 2) : (size_t)on * lecnn_dtype_size(out->dtype);
            }
            vk_buffer* outbuf = (vk_buffer*)out->device_buffer;
            int in_place = (nd->op == LECNN_OP_RELU || nd->op == LECNN_OP_LEAKY_RELU || nd->op == LECNN_OP_CLAMP ||
                            nd->op == LECNN_OP_SIGMOID || nd->op == LECNN_OP_SILU || nd->op == LECNN_OP_GELU ||
                            nd->op == LECNN_OP_MISH || nd->op == LECNN_OP_TANH || nd->op == LECNN_OP_HARDSWISH ||
                            nd->op == LECNN_OP_ERF || nd->op == LECNN_OP_SOFTPLUS || nd->op == LECNN_OP_SOFTMAX_CH ||
                            nd->op == LECNN_OP_CHANNEL_AFFINE || nd->op == LECNN_OP_LAYERNORM_CH);
            if (in_place && in == out) outbuf = (vk_buffer*)in->device_buffer;
            else {
                if (outbuf && ((vk_buffer*)outbuf)->size < out->size_bytes) { vk_buffer_release(vk, (vk_buffer*)outbuf); outbuf = NULL; }
                if (!outbuf) { outbuf = vk_buffer_acquire(vk, out->size_bytes); out->device_buffer = outbuf; }
                if (!outbuf) return LECNN_ERR_BACKEND;
            }
            vk_buffer* inbuf2 = (vk_buffer*)in->device_buffer;
            if (!inbuf2 && in->data) { /* constant/weight slot used as a node input (e.g. binary-op operand) */
                inbuf2 = vk_buffer_acquire(vk, in->size_bytes);
                if (!inbuf2 || vk_upload(vk, inbuf2, in->data, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                in->device_buffer = inbuf2;
            }
            if (!inbuf2) return LECNN_ERR_BACKEND;
            /* dtype normalization scratch state (conv): cinbuf = effective activation buffer */
            vk_buffer* cinbuf = inbuf2;
            vk_buffer* coutbuf = outbuf;
            vk_buffer* scratch_in = NULL;
            vk_buffer* scratch_out = NULL;
            vk_buffer* wbuf_override = NULL; /* FP32-dequantized quantized weights (fast FP32 kernels) */
            int need_out_convert = 0;
            lecnn_dtype eff_in_dt = in->dtype;
            switch (nd->op) {
                case LECNN_OP_CONV2D: {
                    lecnn_tensor* w = &graph->slots[nd->weight];
                    /* normalize activation dtype to the weight's compute dtype via scratch convert */
                    if (w->dtype == LECNN_F16 && in->dtype == LECNN_F32) {
                        scratch_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 2);
                        if (!scratch_in || vk_dispatch_convert_f32_to_f16(vk, inbuf2, scratch_in, (uint64_t)lecnn_tensor_numel(in)) != LECNN_OK) return LECNN_ERR_BACKEND;
                        cinbuf = scratch_in; eff_in_dt = LECNN_F16;
                    } else if (w->dtype != LECNN_F16 && in->dtype == LECNN_F16) {
                        scratch_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        if (!scratch_in || vk_dispatch_convert_f16_to_f32(vk, inbuf2, scratch_in, (uint64_t)lecnn_tensor_numel(in)) != LECNN_OK) return LECNN_ERR_BACKEND;
                        cinbuf = scratch_in; eff_in_dt = LECNN_F32;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) { /* kernels produce F32; convert back after switch */
                        scratch_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scratch_out) return LECNN_ERR_BACKEND;
                        coutbuf = scratch_out; need_out_convert = 1;
                    }
                    if (w->dtype == LECNN_I8 || w->dtype == LECNN_I4) {
                        /* Quantized weights: fused INT8 GEMM when acts are INT8 and
                           eligible; otherwise dequantize weights to FP32 scratch
                           (tiny kernel) and run the fast FP32 kernels. */
                        /* 3x3 stride-1 quantized convs go dequantize->FP32 Winograd
                           (measured faster than coop INT8 GEMM at ResNet shapes);
                           fused INT8 GEMM serves 1x1 and other kernels. */
                        int fused_ok = in->dtype == LECNN_I8 && nd->kernel_h <= 1 && nd->kernel_w <= 1 &&
                            nd->stride_h == 1 && nd->stride_w == 1 && (nd->groups <= 1) &&
                            in->shape[0] == 1 && in->scales && in->num_scales >= 1 && w->scales &&
                            !(w->shape[2] == 3 && w->shape[3] == 3);
                        if (!fused_ok && w->scales && w->num_scales >= (uint32_t)w->shape[0]) {
                            if (in->dtype == LECNN_I8) {
                                scratch_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                                float isc = (in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                                if (!scratch_in || vk_dispatch_convert_i8_to_f32(vk, inbuf2, scratch_in, (uint64_t)lecnn_tensor_numel(in), isc) != LECNN_OK) return LECNN_ERR_BACKEND;
                                cinbuf = scratch_in; eff_in_dt = LECNN_F32;
                            }
                            int qstale = (!w->device_buffer2 || w->device_version != w->version);
                            vk_buffer* srcb = (w->dtype == LECNN_I4) ? pack_int4_weights(vk, w) : upload_weight(vk, w);
                            vk_buffer* scb = srcb ? upload_scales(vk, w, qstale) : NULL;
                            uint32_t per_oc = (uint32_t)(w->shape[1] * w->shape[2] * w->shape[3]);
                            uint64_t wn = (uint64_t)w->shape[0] * per_oc;
                            vk_buffer* deq = (srcb && scb) ? vk_buffer_acquire(vk, (size_t)wn * 4) : NULL;
                            if (deq && vk_dispatch_dequant_weights(vk, srcb, scb, deq, wn, per_oc,
                                                                    w->dtype == LECNN_I4 ? 1 : 0) == LECNN_OK)
                                wbuf_override = deq;
                            else if (deq) vk_buffer_release(vk, deq);
                        }
                    }
                    if (w->dtype == LECNN_F16 && eff_in_dt == LECNN_F16) { /* FP16 coop-matrix GEMM (1x1) */
                        uint32_t M = (uint32_t)w->shape[0], K = (uint32_t)in->shape[1];
                        uint32_t HW = (uint32_t)(in->shape[2] * in->shape[3]);
                        int dil1 = (nd->kernel_h <= 1 && nd->kernel_w <= 1); /* GEMM/tiled gathers assume dilation 1 */
                        int eligible = dil1 && vk_has_coop_matrix(vk) && nd->weight != UINT32_MAX &&
                            w->shape[2] == 1 && w->shape[3] == 1 && nd->stride_h == 1 && nd->stride_w == 1 &&
                            nd->pad_h == 0 && nd->pad_w == 0 && (nd->groups <= 1) &&
                            in->shape[0] == 1 &&
                            (M % 16 == 0) && (HW % 16 == 0) && (K % 16 == 0);
                        if (eligible && nd->bias != UINT32_MAX) {
                            vk_buffer* wbuf16 = upload_weight(vk, w);
                            if (!wbuf16) return LECNN_ERR_BACKEND;
                            lecnn_tensor* bt = &graph->slots[nd->bias];
                            vk_buffer* bbuf16 = upload_weight(vk, bt);
                            if (!bbuf16) return LECNN_ERR_BACKEND;
                            if (vk_dispatch_gemm_coop_f16(vk, wbuf16, cinbuf, coutbuf, M, HW, K) != LECNN_OK) return LECNN_ERR_BACKEND;
                            if (vk_dispatch_bias_add(vk, coutbuf, bbuf16, (uint64_t)lecnn_tensor_numel(out), HW) != LECNN_OK) return LECNN_ERR_BACKEND;
                            if (nd->relu && vk_dispatch_relu(vk, coutbuf, (uint64_t)lecnn_tensor_numel(out), 0.0f) != LECNN_OK) return LECNN_ERR_BACKEND;
                            break;
                        }
                        if (eligible && nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                        /* Implicit-GEMM FP16 conv (any k, stride 1; bias via epilogue kernel). */
                        if (dil1 && nd->bias != UINT32_MAX && (nd->groups <= 1) && nd->stride_h == 1 && nd->stride_w == 1 &&
                            in->shape[0] == 1) {
                            vk_buffer* wbuf16 = upload_weight(vk, w);
                            if (!wbuf16) return LECNN_ERR_BACKEND;
                            lecnn_tensor* bt = &graph->slots[nd->bias];
                            vk_buffer* bbuf16 = upload_weight(vk, bt);
                            if (!bbuf16) return LECNN_ERR_BACKEND;
                            lecnn_status gs = vk_dispatch_conv_gemm_f16_fused(vk, cinbuf, wbuf16, bbuf16, coutbuf,
                                (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w, nd->relu);
                            if (gs == LECNN_OK) break;
                            if (gs != LECNN_ERR_UNSUPPORTED) return gs;
                            /* UNSUPPORTED (shape/subgroup): fall through to tiled FP16. */
                        }
                        /* Tiled FP16 direct conv (dense stride-1, any k<=5, bias fused in-shader). */
                        if (dil1 && nd->bias != UINT32_MAX && (nd->groups <= 1) && nd->stride_h == 1 && nd->stride_w == 1 &&
                            w->shape[2] <= 5 && w->shape[3] <= 5 && (w->shape[0] % 4 == 0)) {
                            vk_buffer* wbuf16 = upload_weight(vk, w);
                            if (!wbuf16) return LECNN_ERR_BACKEND;
                            lecnn_tensor* bt = &graph->slots[nd->bias];
                            vk_buffer* bbuf16 = upload_weight(vk, bt);
                            if (!bbuf16) return LECNN_ERR_BACKEND;
                            if (vk_dispatch_conv_tiled_f16(vk, cinbuf, wbuf16, bbuf16, coutbuf,
                                (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w, nd->relu) == LECNN_OK) break;
                            /* UNSUPPORTED (no shaderFloat16 pipeline): fall through to CPU fallback */
                        }
                        /* Direct FP16 conv (odd shapes, e.g. cout=3 tail conv) before CPU fallback. */
                        if (dil1 && nd->bias != UINT32_MAX) {
                            vk_buffer* wbuf16 = upload_weight(vk, w);
                            lecnn_tensor* bt = &graph->slots[nd->bias];
                            vk_buffer* bbuf16 = upload_weight(vk, bt);
                            if (wbuf16 && bbuf16 &&
                                vk_dispatch_conv_f16_direct(vk, cinbuf, wbuf16, bbuf16, coutbuf,
                                    (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                    (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                    nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu,
                                    nd->groups ? nd->groups : 1) == LECNN_OK) break;
                        }
                        /* Fallback: flush batch, CPU conv on dequantized temps, upload result. */
                        if (getenv("LECNN_PROFILE")) fprintf(stderr, "[prof] FP16 conv CPU fallback node %u (w=%d in=%d eff=%d cout=%lld cin=%lld k=%lldx%lld)\n",
                            i, (int)w->dtype, (int)in->dtype, (int)eff_in_dt,
                            (long long)w->shape[0], (long long)in->shape[1], (long long)w->shape[2], (long long)w->shape[3]);
                        {
                            lecnn_tensor fin, fw, fo;
                            memset(&fin, 0, sizeof(fin)); memset(&fw, 0, sizeof(fw)); memset(&fo, 0, sizeof(fo));
                            if (!in->data) in->data = (float*)calloc(1, in->size_bytes);
                            if (!in->data || vk_download(vk, inbuf2, in->data, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                            lecnn_status s2 = tensor_to_f32(in, &fin);
                            if (!s2) s2 = tensor_to_f32(w, &fw);
                            const lecnn_tensor* bb = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                            if (!s2) s2 = lecnn_cpu_conv2d_dil(&fin, &fw, bb, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                            if (!s2) { f32_write_to_tensor(fo.data, out); s2 = vk_upload(vk, outbuf, out->data, out->size_bytes); }
                            lecnn_tensor_release(&fin); lecnn_tensor_release(&fw); lecnn_tensor_release(&fo);
                            if (s2 != LECNN_OK) return s2;
                            need_out_convert = 0; /* host already packed to out dtype */
                            break;
                        }
                    }
                    if (!wbuf_override && w->dtype == LECNN_I4) { /* INT4 weight-only conv (dense) */
                        if (!w->scales || w->num_scales < (uint32_t)w->shape[0] || nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        vk_buffer* bbuf4 = upload_weight(vk, bt);
                        if (!bbuf4) return LECNN_ERR_BACKEND;
                        int q_stale = (!w->device_buffer || w->device_version != w->version);
                        vk_buffer* wpbuf = pack_int4_weights(vk, w);
                        if (!wpbuf) return LECNN_ERR_OUT_OF_MEMORY;
                        vk_buffer* sbuf = upload_scales(vk, w, q_stale);
                        if (!sbuf) return LECNN_ERR_BACKEND;
                        if (eff_in_dt == LECNN_I8 && nd->kernel_h <= 1 && nd->kernel_w <= 1 && nd->stride_h == 1 && nd->stride_w == 1 && (nd->groups <= 1) &&
                            in->shape[0] == 1 && in->scales && in->num_scales >= 1) {
                            lecnn_status fs = vk_dispatch_conv_gemm_int4_fused(vk, wpbuf, cinbuf, sbuf, bbuf4, coutbuf,
                                (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w, in->scales[0], nd->relu);
                            if (fs == LECNN_OK) break;
                            if (fs != LECNN_ERR_UNSUPPORTED) return fs;
                        }
                        if (eff_in_dt == LECNN_I8 || nd->groups > 1) {
                            /* Fallback: flush, dequantize both, CPU conv, upload. (ocb kernel handles dilation) */
                            {
                                lecnn_tensor fin, dw4, fo4;
                                memset(&fin, 0, sizeof(fin)); memset(&dw4, 0, sizeof(dw4)); memset(&fo4, 0, sizeof(fo4));
                                if (!in->data) in->data = (float*)calloc(1, in->size_bytes);
                                if (!in->data || vk_download(vk, inbuf2, in->data, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                                lecnn_status s2 = tensor_to_f32(in, &fin);
                                if (!s2) s2 = lecnn_tensor_create(&dw4, LECNN_F32, w->dims, w->shape);
                                if (!s2) {
                                    lecnn_dequantize_int4_per_channel((const uint8_t*)w->data, lecnn_tensor_numel(w),
                                                                      (uint32_t)w->shape[0], w->scales, dw4.data);
                                    s2 = lecnn_cpu_conv2d_dil(&fin, &dw4, bt, &fo4, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                                }
                                if (!s2) { f32_write_to_tensor(fo4.data, out); s2 = vk_upload(vk, outbuf, out->data, out->size_bytes); }
                                lecnn_tensor_release(&fin); lecnn_tensor_release(&dw4); lecnn_tensor_release(&fo4);
                                if (s2 != LECNN_OK) return s2;
                                need_out_convert = 0;
                                break;
                            }
                        }
                        if (vk_dispatch_conv_int4(vk, cinbuf, wpbuf, sbuf, bbuf4, coutbuf,
                            (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                            (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                            nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu,
                            nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1) != LECNN_OK) return LECNN_ERR_BACKEND;
                        break;
                    }
                    if (!wbuf_override && w->dtype == LECNN_I8) { /* INT8xINT8 coop implicit GEMM (any k, stride 1) */
                        if (!w->scales || w->num_scales < (uint32_t)w->shape[0] || nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        vk_buffer* bbuf8 = upload_weight(vk, bt);
                        vk_buffer* sbuf8 = (vk_buffer*)w->device_buffer2;
                        int q8_stale = (!sbuf8 || w->device_version != w->version);
                        vk_buffer* wbuf8 = upload_weight(vk, w);
                        if (q8_stale) {
                            if (sbuf8) { vk_buffer_release(vk, sbuf8); sbuf8 = NULL; w->device_buffer2 = NULL; }
                            sbuf8 = vk_buffer_acquire(vk, (size_t)w->shape[0] * 4);
                            if (!sbuf8 || vk_upload(vk, sbuf8, w->scales, (size_t)w->shape[0] * 4) != LECNN_OK) return LECNN_ERR_BACKEND;
                            w->device_buffer2 = sbuf8;
                        }
                        if (!bbuf8 || !wbuf8) return LECNN_ERR_BACKEND;
                        if (eff_in_dt == LECNN_I8 && nd->kernel_h <= 1 && nd->kernel_w <= 1 && nd->stride_h == 1 && nd->stride_w == 1 && (nd->groups <= 1) &&
                            in->shape[0] == 1 && in->scales && in->num_scales >= 1) {
                            lecnn_status fs = vk_dispatch_conv_gemm_int8_fused(vk, wbuf8, cinbuf, sbuf8, bbuf8, coutbuf,
                                (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w, in->scales[0], nd->relu);
                            if (fs == LECNN_OK) break;
                            if (fs != LECNN_ERR_UNSUPPORTED) return fs;
                        }
                        if (eff_in_dt == LECNN_F32) { /* INT8 weights x FP32 activations: direct dequant kernel */
                            lecnn_status ws = vk_dispatch_conv_int8w(vk, cinbuf, wbuf8, sbuf8, bbuf8, coutbuf,
                                (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu,
                                nd->groups ? nd->groups : 1,
                                nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                            if (ws == LECNN_OK) break;
                            if (ws != LECNN_ERR_UNSUPPORTED) return ws;
                        }
                        /* CPU fallback */
                        {
                            lecnn_tensor fin, dw8, fo8;
                            memset(&fin, 0, sizeof(fin)); memset(&dw8, 0, sizeof(dw8)); memset(&fo8, 0, sizeof(fo8));
                            if (!in->data) in->data = (float*)calloc(1, in->size_bytes);
                            if (!in->data || vk_download(vk, inbuf2, in->data, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                            lecnn_status s2 = tensor_to_f32(in, &fin);
                            if (!s2) s2 = lecnn_tensor_create(&dw8, LECNN_F32, w->dims, w->shape);
                            if (!s2) {
                                lecnn_dequantize_int8_per_channel((const int8_t*)w->data, lecnn_tensor_numel(w),
                                                                  (uint32_t)w->shape[0], w->scales, dw8.data);
                                s2 = lecnn_cpu_conv2d_dil(&fin, &dw8, bt, &fo8, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                            }
                            if (!s2) { f32_write_to_tensor(fo8.data, out); s2 = vk_upload(vk, outbuf, out->data, out->size_bytes); }
                            lecnn_tensor_release(&fin); lecnn_tensor_release(&dw8); lecnn_tensor_release(&fo8);
                            if (s2 != LECNN_OK) return s2;
                            need_out_convert = 0;
                            break;
                        }
                    }
                    vk_buffer* wbuf = wbuf_override ? wbuf_override : upload_weight(vk, w);
                    if (!wbuf) return LECNN_ERR_BACKEND;
                    vk_buffer* bbuf = NULL;
                    if (nd->bias != UINT32_MAX) {
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        bbuf = upload_weight(vk, bt);
                        if (!bbuf) return LECNN_ERR_BACKEND;
                    } else { static vk_buffer* zero_buf = NULL; (void)zero_buf; /* bias required by shader; graphs always provide one */ return LECNN_ERR_INVALID_ARGUMENT; }
                    uint32_t dilh = nd->kernel_h ? nd->kernel_h : 1, dilw = nd->kernel_w ? nd->kernel_w : 1;
                    static int no_wino = -1;
                    if (no_wino < 0) no_wino = getenv("LECNN_NO_WINOGRAD") ? 1 : 0;
                    if (!no_wino && dilh == 1 && dilw == 1 && w->shape[2] == 3 && w->shape[3] == 3) {
                        lecnn_status wst = vk_dispatch_conv_winograd(vk, cinbuf, wbuf, bbuf, coutbuf,
                            (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                            (uint32_t)w->shape[0], 3, 3,
                            nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu, nd->groups ? nd->groups : 1, 1, 1);
                        if (wst == LECNN_OK) { if (wbuf_override) vk_buffer_release(vk, wbuf_override); break; }
                        if (wst != LECNN_ERR_UNSUPPORTED) return wst;
                    }
                    lecnn_status cds = (dilh > 1 || dilw > 1)
                        ? vk_dispatch_conv_dil(vk, cinbuf, wbuf, bbuf, coutbuf,
                            (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                            (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                            nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu, nd->groups ? nd->groups : 1, dilh, dilw)
                        : vk_dispatch_conv(vk, cinbuf, wbuf, bbuf, coutbuf,
                            (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                            (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                            nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu, nd->groups ? nd->groups : 1);
                    if (cds != LECNN_OK) return LECNN_ERR_BACKEND;
                    if (wbuf_override) vk_buffer_release(vk, wbuf_override);
                    break;
                }
                case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: case LECNN_OP_CLAMP: {
                    if (in->dtype == LECNN_I8 || out->dtype == LECNN_I8) {
                        /* FP32 kernels: dequantize -> act -> requantize */
                        vk_buffer* scr = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        float osc = (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f;
                        if (!scr || vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr, (uint64_t)lecnn_tensor_numel(in), isc) != LECNN_OK) return LECNN_ERR_BACKEND;
                        lecnn_status ds = nd->op == LECNN_OP_CLAMP
                            ? vk_dispatch_clamp(vk, scr, (uint64_t)lecnn_tensor_numel(out), nd->alpha, nd->beta)
                            : vk_dispatch_relu(vk, scr, (uint64_t)lecnn_tensor_numel(out), nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f);
                        if (ds == LECNN_OK && out->dtype == LECNN_I8)
                            ds = vk_dispatch_convert_f32_to_i8(vk, scr, outbuf, (uint64_t)lecnn_tensor_numel(out), osc);
                        else if (ds == LECNN_OK && out->dtype == LECNN_F32)
                            ds = vk_copy_device(vk, outbuf, scr, (size_t)lecnn_tensor_numel(out) * 4);
                        vk_buffer_release(vk, scr);
                        if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                        break;
                    }
                    /* out slot may be distinct: device-to-device copy (batch-safe) */
                    if (in != out) {
                        if (vk_copy_device(vk, outbuf, inbuf2, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                    }
                    if (nd->op == LECNN_OP_CLAMP) {
                        if (vk_dispatch_clamp(vk, outbuf, (uint64_t)lecnn_tensor_numel(out), nd->alpha, nd->beta) != LECNN_OK) return LECNN_ERR_BACKEND;
                    } else {
                        float a = nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f;
                        if (vk_dispatch_relu(vk, outbuf, (uint64_t)lecnn_tensor_numel(out), a) != LECNN_OK) return LECNN_ERR_BACKEND;
                    }
                    break;
                }
                case LECNN_OP_PIXELSHUFFLE: {
                    uint32_t r = nd->upscale;
                    if (in->dtype == LECNN_I8 || out->dtype == LECNN_I8) {
                        vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                        vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                        if (in->dtype == LECNN_I8) {
                            scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                            float isc = (in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                            if (!scr_in || vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) != LECNN_OK) return LECNN_ERR_BACKEND;
                            srcb = scr_in;
                        }
                        if (out->dtype == LECNN_I8) {
                            scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                            if (!scr_out) return LECNN_ERR_BACKEND;
                            dstb = scr_out;
                        }
                        lecnn_status ds = vk_dispatch_pixelshuffle(vk, srcb, dstb, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                            (uint32_t)in->shape[2], (uint32_t)in->shape[3], r, (uint32_t)out->shape[1]);
                        if (ds == LECNN_OK && scr_out)
                            ds = vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out),
                                                               (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f);
                        if (scr_in) vk_buffer_release(vk, scr_in);
                        if (scr_out) vk_buffer_release(vk, scr_out);
                        if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                        break;
                    }
                    if (vk_dispatch_pixelshuffle(vk, inbuf2, outbuf, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                        (uint32_t)in->shape[2], (uint32_t)in->shape[3], r, (uint32_t)out->shape[1]) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_ADD: case LECNN_OP_MUL: case LECNN_OP_SUB: case LECNN_OP_DIV: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    vk_buffer* bbuf = (vk_buffer*)bt->device_buffer;
                    if (!bbuf) {
                        if (!bt->data) { bt->data = (float*)calloc(1, bt->size_bytes); }
                        bbuf = vk_buffer_acquire(vk, bt->size_bytes);
                        if (!bbuf || vk_upload(vk, bbuf, bt->data, bt->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                        bt->device_buffer = bbuf;
                    }
                    /* F16 activations: kernels are FP32; conv-style scratch converts */
                    vk_buffer* scr_in = NULL; vk_buffer* scr_b = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* abuf = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        abuf = scr_in;
                    }
                    if (bt->dtype == LECNN_F16 || bt->dtype == LECNN_I8) {
                        scr_b = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(bt) * 4);
                        float bsc = (bt->dtype == LECNN_I8 && bt->scales && bt->num_scales > 0) ? bt->scales[0] : 1.0f;
                        if (!scr_b || (bt->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, bbuf, scr_b, (uint64_t)lecnn_tensor_numel(bt), bsc) : vk_dispatch_convert_f16_to_f32(vk, bbuf, scr_b, (uint64_t)lecnn_tensor_numel(bt))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        bbuf = scr_b;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    int same_shape = in->dims == bt->dims &&
                        memcmp(in->shape, bt->shape, (size_t)in->dims * sizeof(int64_t)) == 0;
                    lecnn_status ds;
                    if (same_shape) {
                        ds = nd->op == LECNN_OP_ADD ? vk_dispatch_add(vk, abuf, bbuf, dstb, (uint64_t)lecnn_tensor_numel(out))
                            : nd->op == LECNN_OP_MUL ? vk_dispatch_mul(vk, abuf, bbuf, dstb, (uint64_t)lecnn_tensor_numel(out))
                            : nd->op == LECNN_OP_SUB ? vk_dispatch_sub(vk, abuf, bbuf, dstb, (uint64_t)lecnn_tensor_numel(out))
                            : vk_dispatch_div(vk, abuf, bbuf, dstb, (uint64_t)lecnn_tensor_numel(out));
                    } else {
                        uint32_t bmode = nd->op == LECNN_OP_ADD ? 0 : nd->op == LECNN_OP_MUL ? 1 : nd->op == LECNN_OP_SUB ? 2 : 3;
                        ds = vk_dispatch_binary_bcast(vk, abuf, bbuf, dstb, bmode,
                            in->shape, in->dims, bt->shape, bt->dims, out->shape, out->dims);
                    }
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_b) vk_buffer_release(vk, scr_b);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_CONCAT: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    vk_buffer* bbufc = (vk_buffer*)bt->device_buffer;
                    if (!bbufc || in->dtype != bt->dtype || in->dtype != out->dtype) return LECNN_ERR_BACKEND;
                    size_t esz = lecnn_dtype_size(in->dtype);
                    int64_t H = in->shape[2], W = in->shape[3];
                    int64_t Ca = in->shape[1], Cb = bt->shape[1], Co = Ca + Cb;
                    for (int64_t n = 0; n < in->shape[0]; n++) {
                        if (vk_copy_region(vk, outbuf, (size_t)(n * Co * H * W) * esz, inbuf2, (size_t)(n * Ca * H * W) * esz,
                                           (size_t)(Ca * H * W) * esz) != LECNN_OK) return LECNN_ERR_BACKEND;
                        if (vk_copy_region(vk, outbuf, (size_t)(n * Co * H * W + Ca * H * W) * esz, bbufc,
                                           (size_t)(n * Cb * H * W) * esz, (size_t)(Cb * H * W) * esz) != LECNN_OK) return LECNN_ERR_BACKEND;
                    }
                    break;
                }
                case LECNN_OP_SIGMOID: case LECNN_OP_SILU: case LECNN_OP_GELU: case LECNN_OP_MISH:
                case LECNN_OP_TANH: case LECNN_OP_HARDSWISH: case LECNN_OP_ERF: case LECNN_OP_SOFTPLUS: {
                    static const uint32_t mode_of[16] = {0,0,0,0,0,0,0,0,0,0,0,0,1,2,3,4};
                    uint32_t mode = nd->op == LECNN_OP_HARDSWISH ? 5 : (nd->op == LECNN_OP_ERF ? 6 : (nd->op == LECNN_OP_SOFTPLUS ? 7 : mode_of[nd->op]));
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_act(vk, srcb, dstb, (uint64_t)lecnn_tensor_numel(in), mode);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_MAXPOOL2D: case LECNN_OP_AVGPOOL2D: case LECNN_OP_GLOBAL_AVGPOOL: {
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    uint32_t mode = nd->op == LECNN_OP_MAXPOOL2D ? 0 : (nd->op == LECNN_OP_AVGPOOL2D ? (((nd->groups >> 1) & 1u) ? 3 : 1) : 2);
                    uint32_t kh = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? (uint32_t)in->shape[2] : nd->kernel_h;
                    uint32_t kw = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? (uint32_t)in->shape[3] : nd->kernel_w;
                    uint32_t sh = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? 1 : nd->stride_h;
                    uint32_t sw = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? 1 : nd->stride_w;
                    int32_t ph = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? 0 : nd->pad_h;
                    int32_t pw = nd->op == LECNN_OP_GLOBAL_AVGPOOL ? 0 : nd->pad_w;
                    lecnn_status ds = nd->op == LECNN_OP_GLOBAL_AVGPOOL
                        ? vk_dispatch_gap(vk, srcb, dstb, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                                          (uint32_t)(in->shape[2] * in->shape[3]))
                        : vk_dispatch_pool(vk, srcb, dstb,
                            (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                            (uint32_t)out->shape[2], (uint32_t)out->shape[3],
                            kh, kw, sh, sw, ph, pw, (uint32_t)in->shape[0], mode);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_SOFTMAX_CH: {
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_softmax_ch(vk, srcb, dstb, (uint32_t)in->shape[1],
                        (uint32_t)(in->shape[2] * in->shape[3]), (uint32_t)in->shape[0]);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_CHANNEL_AFFINE: {
                    if (nd->weight == UINT32_MAX || nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                    vk_buffer* sbuf = upload_weight(vk, &graph->slots[nd->weight]);
                    vk_buffer* shbuf = upload_weight(vk, &graph->slots[nd->bias]);
                    if (!sbuf || !shbuf) return LECNN_ERR_BACKEND;
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_channel_affine(vk, srcb, sbuf, shbuf, dstb,
                        (uint64_t)lecnn_tensor_numel(in), (uint32_t)in->shape[1], (uint32_t)(in->shape[2] * in->shape[3]));
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_LAYERNORM_CH: {
                    if (nd->weight == UINT32_MAX || nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                    vk_buffer* gbuf = upload_weight(vk, &graph->slots[nd->weight]);
                    vk_buffer* bbuf = upload_weight(vk, &graph->slots[nd->bias]);
                    if (!gbuf || !bbuf) return LECNN_ERR_BACKEND;
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_layernorm_ch(vk, srcb, gbuf, bbuf, dstb,
                        (uint64_t)lecnn_tensor_numel(in), (uint32_t)in->shape[1],
                        (uint32_t)(in->shape[2] * in->shape[3]), nd->alpha);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_RESIZE: {
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_resize(vk, srcb, dstb,
                        (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                        (uint32_t)out->shape[2], (uint32_t)out->shape[3], (uint32_t)in->shape[0], nd->upscale);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_SLICE_CH: {
                    /* raw copy works for any dtype (byte-exact channel blocks) */
                    size_t esz = lecnn_dtype_size(in->dtype);
                    int64_t HW = in->shape[2] * in->shape[3];
                    for (int64_t nn = 0; nn < in->shape[0]; nn++) {
                        if (vk_copy_region(vk, outbuf, (size_t)(nn * (nd->kernel_w - nd->kernel_h) * HW) * esz,
                                           inbuf2, (size_t)(nn * in->shape[1] + nd->kernel_h) * HW * esz,
                                           (size_t)(nd->kernel_w - nd->kernel_h) * HW * esz) != LECNN_OK) return LECNN_ERR_BACKEND;
                    }
                    break;
                }
                case LECNN_OP_CHANNEL_SHUFFLE: {
                    if (in->dtype == LECNN_F16) {
                        vk_buffer* scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        vk_buffer* scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_in || !scr_out ||
                            vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in)) != LECNN_OK ||
                            vk_dispatch_channel_shuffle(vk, scr_in, scr_out, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                                (uint32_t)in->shape[2], (uint32_t)in->shape[3], nd->upscale) != LECNN_OK ||
                            vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out)) != LECNN_OK)
                            return LECNN_ERR_BACKEND;
                        vk_buffer_release(vk, scr_in); vk_buffer_release(vk, scr_out);
                    } else {
                        if (vk_dispatch_channel_shuffle(vk, inbuf2, outbuf, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                            (uint32_t)in->shape[2], (uint32_t)in->shape[3], nd->upscale) != LECNN_OK) return LECNN_ERR_BACKEND;
                    }
                    break;
                }
                case LECNN_OP_RESHAPE: {
                    size_t bytes = (size_t)lecnn_tensor_numel(in) * lecnn_dtype_size(in->dtype);
                    if (in != out && vk_copy_device(vk, outbuf, inbuf2, bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_LINEAR: {
                    lecnn_tensor* w = &graph->slots[nd->weight];
                    vk_buffer* wbuf = upload_weight(vk, w);
                    vk_buffer* bbuf = NULL;
                    if (nd->bias != UINT32_MAX) { bbuf = upload_weight(vk, &graph->slots[nd->bias]); if (!bbuf) return LECNN_ERR_BACKEND; }
                    if (!wbuf) return LECNN_ERR_BACKEND;
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_linear(vk, srcb, wbuf, bbuf, dstb,
                        (uint32_t)in->shape[0], (uint32_t)w->shape[0], (uint32_t)in->shape[1]);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_TRANSPOSE: {
                    uint32_t perm[4]; for (int k = 0; k < 4; k++) perm[k] = (nd->upscale >> (2 * k)) & 3u;
                    uint32_t idim[4] = { (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3] };
                    vk_buffer* scr_in = NULL; vk_buffer* scr_out = NULL;
                    vk_buffer* srcb = inbuf2; vk_buffer* dstb = outbuf;
                    if (in->dtype == LECNN_F16 || in->dtype == LECNN_I8) {
                        scr_in = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(in) * 4);
                        float isc = (in->dtype == LECNN_I8 && in->scales && in->num_scales > 0) ? in->scales[0] : 1.0f;
                        if (!scr_in || (in->dtype == LECNN_I8 ? vk_dispatch_convert_i8_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in), isc) : vk_dispatch_convert_f16_to_f32(vk, inbuf2, scr_in, (uint64_t)lecnn_tensor_numel(in))) != LECNN_OK) return LECNN_ERR_BACKEND;
                        srcb = scr_in;
                    }
                    if (out->dtype == LECNN_F16 || out->dtype == LECNN_I8) {
                        scr_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scr_out) return LECNN_ERR_BACKEND;
                        dstb = scr_out;
                    }
                    lecnn_status ds = vk_dispatch_transpose(vk, srcb, dstb, (uint64_t)lecnn_tensor_numel(in), idim, perm);
                    if (ds == LECNN_OK && scr_out) ds = out->dtype == LECNN_I8 ? vk_dispatch_convert_f32_to_i8(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out), (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f) : vk_dispatch_convert_f32_to_f16(vk, scr_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (scr_in) vk_buffer_release(vk, scr_in);
                    if (scr_out) vk_buffer_release(vk, scr_out);
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
            }
            if (prof) { double dtn = now_ms() - node_t0; if (dtn > 20.0) fprintf(stderr, "[prof] node %u op=%d took %.1f ms\n", i, (int)nd->op, dtn); }
            if (need_out_convert && scratch_out) {
                lecnn_status cst = out->dtype == LECNN_I8
                    ? vk_dispatch_convert_f32_to_i8(vk, scratch_out, outbuf, (uint64_t)lecnn_tensor_numel(out),
                                                    (out->scales && out->num_scales > 0) ? out->scales[0] : 1.0f)
                    : vk_dispatch_convert_f32_to_f16(vk, scratch_out, outbuf, (uint64_t)lecnn_tensor_numel(out));
                if (cst != LECNN_OK) return LECNN_ERR_BACKEND;
            }
            if (scratch_in) vk_buffer_release(vk, scratch_in);
            if (scratch_out) vk_buffer_release(vk, scratch_out);
            /* liveness: release inputs (non-weight, non-output) after last use */
            for (uint32_t k = 0; k < nd->input_count; k++) {
                uint32_t s = nd->inputs[k];
                if (s == graph->output_slot) continue;
                if (graph->slots[s].flags & LECNN_TENSOR_WEIGHT) continue;
                if (!save_acts && last_use_lut[s] == i && s != nd->output) {
                    if (graph->slots[s].device_buffer) vk_buffer_release(vk, (vk_buffer*)graph->slots[s].device_buffer);
                    graph->slots[s].device_buffer = NULL;
                    if (s != graph->input_slot) { free(graph->slots[s].data); graph->slots[s].data = NULL; }
                }
            }
        }
        if (prof) fprintf(stderr, "[prof] record nodes %.3f ms\n", now_ms() - tp);
        tp = now_ms();
        if (vk_batch_end(vk) != LECNN_OK) return LECNN_ERR_BACKEND;
        ctx->last_gpu_ms = vk_last_gpu_ms(vk);
        if (prof) fprintf(stderr, "[prof] batch_end(submit+wait) %.3f ms gpu=%.3f\n", now_ms() - tp, ctx->last_gpu_ms);
        tp = now_ms();
        if (save_acts) { /* bring every intermediate activation back to host for backward (one bulk download) */
            uint32_t ndl = 0; size_t tot = 0;
            for (uint32_t si = 0; si < graph->slot_count; si++) {
                lecnn_tensor* sl = &graph->slots[si];
                if (sl->flags & LECNN_TENSOR_WEIGHT) continue;
                if (!sl->device_buffer || sl->dims == 0) continue;
                ndl++; tot += sl->size_bytes ? sl->size_bytes : 4;
            }
            if (ndl) {
                const vk_buffer** srcs = (const vk_buffer**)malloc(ndl * sizeof(void*));
                size_t* sizes = (size_t*)malloc(ndl * sizeof(size_t));
                uint32_t* slot_idx = (uint32_t*)malloc(ndl * sizeof(uint32_t));
                float* host = (float*)malloc(tot ? tot : 4);
                if (!srcs || !sizes || !slot_idx || !host) { free(srcs); free(sizes); free(slot_idx); free(host); return LECNN_ERR_OUT_OF_MEMORY; }
                uint32_t k = 0;
                for (uint32_t si = 0; si < graph->slot_count; si++) {
                    lecnn_tensor* sl = &graph->slots[si];
                    if (sl->flags & LECNN_TENSOR_WEIGHT) continue;
                    if (!sl->device_buffer || sl->dims == 0) continue;
                    srcs[k] = (vk_buffer*)sl->device_buffer;
                    sizes[k] = sl->size_bytes ? sl->size_bytes : 4;
                    slot_idx[k] = si; k++;
                }
                lecnn_status dst = vk_download_many(vk, srcs, sizes, ndl, host);
                if (dst != LECNN_OK) { free(srcs); free(sizes); free(slot_idx); free(host); return LECNN_ERR_BACKEND; }
                size_t offb = 0;
                for (uint32_t j = 0; j < ndl; j++) {
                    lecnn_tensor* sl = &graph->slots[slot_idx[j]];
                    if (!sl->data) sl->data = (float*)calloc(1, sizes[j]);
                    if (!sl->data) { free(srcs); free(sizes); free(slot_idx); free(host); return LECNN_ERR_OUT_OF_MEMORY; }
                    memcpy(sl->data, (char*)host + offb, sizes[j]);
                    offb += sizes[j];
                }
                free(srcs); free(sizes); free(slot_idx); free(host);
            }
        }
        lecnn_tensor* out = &graph->slots[graph->output_slot];
        if (!out->data) out->data = (float*)calloc(1, out->size_bytes ? out->size_bytes : 4);
        if (!out->data || vk_download(vk, (vk_buffer*)out->device_buffer, out->data, out->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
        if (prof) fprintf(stderr, "[prof] download %.3f ms\n", now_ms() - tp);
        /* release output device buffer back to pool (host copy is authoritative now) */
        vk_buffer_release(vk, (vk_buffer*)out->device_buffer); out->device_buffer = NULL;
        ctx->last_execute_ms = now_ms() - t0;
        return LECNN_OK;
    }
#endif
    /* CPU path */
    for (uint32_t i = 0; i < graph->node_count; i++) {
        lecnn_node* nd = &graph->nodes[i];
        lecnn_tensor* in = &graph->slots[nd->inputs[0]];
        lecnn_tensor* out = &graph->slots[nd->output];
        lecnn_status st = LECNN_OK;
        /* Generic dtype conversion for non-conv ops (quantized/FP16 tensors go
           through F32 temps; CPU ops are FP32-only). */
        lecnn_tensor fin, fout, b2t;
        memset(&fin, 0, sizeof(fin)); memset(&fout, 0, sizeof(fout)); memset(&b2t, 0, sizeof(b2t));
        const lecnn_tensor* bt2 = nd->input_count > 1 ? &graph->slots[nd->inputs[1]] : NULL;
        lecnn_tensor* real_out = out;
        int converted = 0;
        if (nd->op != LECNN_OP_CONV2D && nd->op != LECNN_OP_CONCAT && (in->dtype != LECNN_F32 || out->dtype != LECNN_F32 ||
            (bt2 && bt2->dtype != LECNN_F32))) {
            converted = 1;
            if (in->dtype != LECNN_F32) { st = tensor_to_f32(in, &fin); if (!st) in = &fin; }
            if (bt2 && bt2->dtype != LECNN_F32 && nd->op != LECNN_OP_CONCAT) {
                st = tensor_to_f32(bt2, &b2t);
                if (!st) bt2 = &b2t;
            }
            if (!st && out->dtype != LECNN_F32) {
                out = &fout;
                if (nd->op == LECNN_OP_RESIZE || nd->op == LECNN_OP_RESHAPE)
                    st = lecnn_tensor_resize(&fout, real_out->dims, real_out->shape);
            }
            if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
        }
        switch (nd->op) {
            case LECNN_OP_CONV2D: {
                const lecnn_tensor* w = &graph->slots[nd->weight];
                const lecnn_tensor* b = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                /* CPU conv writes FP32: route through a temp when out slot is quantized */
                lecnn_tensor fot; memset(&fot, 0, sizeof(fot));
                lecnn_tensor* conv_out = (out->dtype == LECNN_F32) ? out : &fot;
                if (w->dtype == LECNN_F16 || in->dtype == LECNN_F16) { /* FP16 oracle: dequantize, conv, requantize out */
                    lecnn_tensor fin, fw, fo;
                    memset(&fin, 0, sizeof(fin)); memset(&fw, 0, sizeof(fw)); memset(&fo, 0, sizeof(fo));
                    st = tensor_to_f32(in, &fin);
                    if (!st) st = tensor_to_f32(w, &fw);
                    if (!st) st = lecnn_cpu_conv2d_dil(&fin, &fw, b, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                    if (!st) {
                        st = lecnn_tensor_resize(conv_out, fo.dims, fo.shape);
                        if (!st) f32_write_to_tensor(fo.data, conv_out);
                    }
                    lecnn_tensor_release(&fin); lecnn_tensor_release(&fw); lecnn_tensor_release(&fo);
                } else if (w->dtype == LECNN_I4) { /* dequantize weights (+I8 acts), then reference conv */
                    if (!w->scales) { st = LECNN_ERR_INVALID_ARGUMENT; break; }
                    lecnn_tensor dw, fin;
                    memset(&dw, 0, sizeof(dw)); memset(&fin, 0, sizeof(fin));
                    const lecnn_tensor* cin = in;
                    if (in->dtype == LECNN_I8) { st = tensor_to_f32(in, &fin); if (!st) cin = &fin; }
                    if (!st) {
                        st = lecnn_tensor_create(&dw, LECNN_F32, w->dims, w->shape);
                        if (!st) {
                            lecnn_dequantize_int4_per_channel((const uint8_t*)w->data, lecnn_tensor_numel(w),
                                                              (uint32_t)w->shape[0], w->scales, dw.data);
                            st = lecnn_cpu_conv2d_dil(cin, &dw, b, conv_out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                        }
                    }
                    free(dw.data); free(fin.data);
                } else if (w->dtype == LECNN_I8) { /* dequantize INT8 weights (per-channel) + acts */
                    if (!w->scales) { st = LECNN_ERR_INVALID_ARGUMENT; break; }
                    lecnn_tensor dw, fin;
                    memset(&dw, 0, sizeof(dw)); memset(&fin, 0, sizeof(fin));
                    const lecnn_tensor* cin = in;
                    if (in->dtype == LECNN_I8 || in->dtype == LECNN_F16) { st = tensor_to_f32(in, &fin); if (!st) cin = &fin; }
                    if (!st) {
                        st = lecnn_tensor_create(&dw, LECNN_F32, w->dims, w->shape);
                        if (!st) {
                            lecnn_dequantize_int8_per_channel((const int8_t*)w->data, lecnn_tensor_numel(w),
                                                              (uint32_t)w->shape[0], w->scales, dw.data);
                            st = lecnn_cpu_conv2d_dil(cin, &dw, b, conv_out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                        }
                    }
                    free(dw.data); free(fin.data);
                } else {
                    st = lecnn_cpu_conv2d_dil(in, w, b, conv_out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu, nd->kernel_h ? nd->kernel_h : 1, nd->kernel_w ? nd->kernel_w : 1);
                }
                if (conv_out != out) {
                    if (!st) f32_write_to_tensor(fot.data, out);
                    lecnn_tensor_release(&fot);
                }
                break;
            }
            case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: {
                if (in != out && in->data) { st = lecnn_tensor_resize(out, in->dims, in->shape); if (!st && in->data) memcpy(out->data, in->data, in->size_bytes); }
                st = lecnn_cpu_relu(out, nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f);
                break;
            }
            case LECNN_OP_CLAMP: st = lecnn_cpu_clamp(in, out, nd->alpha, nd->beta); break;
            case LECNN_OP_PIXELSHUFFLE: st = lecnn_cpu_pixelshuffle(in, out, nd->upscale); break;
            case LECNN_OP_ADD: case LECNN_OP_MUL: case LECNN_OP_SUB: case LECNN_OP_DIV: {
                const lecnn_tensor* b2 = bt2;
                int same = in->dims == b2->dims && memcmp(in->shape, b2->shape, (size_t)in->dims * sizeof(int64_t)) == 0;
                if (same) {
                    st = nd->op == LECNN_OP_ADD ? lecnn_cpu_add(in, b2, out)
                       : nd->op == LECNN_OP_MUL ? lecnn_cpu_mul(in, b2, out)
                       : nd->op == LECNN_OP_SUB ? lecnn_cpu_sub(in, b2, out)
                       : lecnn_cpu_div(in, b2, out);
                } else {
                    int md = nd->op == LECNN_OP_ADD ? 0 : nd->op == LECNN_OP_MUL ? 1 : nd->op == LECNN_OP_SUB ? 2 : 3;
                    st = lecnn_cpu_binary_bcast(in, b2, out, md);
                }
                break;
            }
            case LECNN_OP_ERF: st = lecnn_cpu_act(in, out, 6); break;
            case LECNN_OP_SOFTPLUS: st = lecnn_cpu_act(in, out, 7); break;
            case LECNN_OP_LAYERNORM_CH: {
                const lecnn_tensor* gm = &graph->slots[nd->weight];
                const lecnn_tensor* bt2 = &graph->slots[nd->bias];
                st = lecnn_cpu_layernorm_ch(in, gm->data, bt2->data, nd->alpha, out);
                break;
            }
            case LECNN_OP_CONCAT: st = lecnn_cpu_concat(in, bt2, out); break;
            case LECNN_OP_SIGMOID: st = lecnn_cpu_act(in, out, 0); break;
            case LECNN_OP_SILU: st = lecnn_cpu_act(in, out, 1); break;
            case LECNN_OP_GELU: st = lecnn_cpu_act(in, out, 2); break;
            case LECNN_OP_MISH: st = lecnn_cpu_act(in, out, 3); break;
            case LECNN_OP_TANH: st = lecnn_cpu_act(in, out, 4); break;
            case LECNN_OP_HARDSWISH: st = lecnn_cpu_act(in, out, 5); break;
            case LECNN_OP_MAXPOOL2D: st = lecnn_cpu_pool2d(in, out, nd->kernel_h, nd->kernel_w, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, 1, (int)(nd->groups & 1u), 0); break;
            case LECNN_OP_AVGPOOL2D: st = lecnn_cpu_pool2d(in, out, nd->kernel_h, nd->kernel_w, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, 0, (int)(nd->groups & 1u), (int)((nd->groups >> 1) & 1u)); break;
            case LECNN_OP_GLOBAL_AVGPOOL: st = lecnn_cpu_global_avgpool(in, out); break;
            case LECNN_OP_SLICE_CH: st = lecnn_cpu_slice_ch(in, out, nd->kernel_h, nd->kernel_w); break;
            case LECNN_OP_CHANNEL_SHUFFLE: st = lecnn_cpu_channel_shuffle(in, out, nd->upscale); break;
            case LECNN_OP_SOFTMAX_CH: st = lecnn_cpu_softmax_ch(in, out); break;
            case LECNN_OP_CHANNEL_AFFINE: {
                const lecnn_tensor* sc = &graph->slots[nd->weight];
                const lecnn_tensor* sh = &graph->slots[nd->bias];
                st = lecnn_cpu_channel_affine(in, sc->data, sh->data, out);
                break;
            }
            case LECNN_OP_RESIZE: st = lecnn_cpu_resize(in, out, nd->upscale == 1); break;
            case LECNN_OP_RESHAPE: st = lecnn_cpu_reshape(in, out); break;
            case LECNN_OP_LINEAR: {
                const lecnn_tensor* w = &graph->slots[nd->weight];
                const lecnn_tensor* b = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                st = lecnn_cpu_linear(in, w, b, out);
                break;
            }
            case LECNN_OP_TRANSPOSE: {
                int perm[4]; for (int k = 0; k < 4; k++) perm[k] = (int)((nd->upscale >> (2 * k)) & 3u);
                st = lecnn_cpu_transpose(in, out, perm);
                break;
            }
        }
        if (converted) {
            if (!st && out != real_out) {
                if (fout.dims) { lecnn_tensor_resize(real_out, fout.dims, fout.shape); }
                if (fout.data) f32_write_to_tensor(fout.data, real_out);
            }
            lecnn_tensor_release(&fin); lecnn_tensor_release(&fout); lecnn_tensor_release(&b2t);
        }
        if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
        for (uint32_t k = 0; k < nd->input_count; k++) {
            uint32_t s = nd->inputs[k];
            if (s == graph->output_slot || (graph->slots[s].flags & LECNN_TENSOR_WEIGHT)) continue;
            if (!save_acts && last_use_lut[s] == i && s != nd->output && s != graph->input_slot) {
                free(graph->slots[s].data); graph->slots[s].data = NULL;
            }
        }
    }
    ctx->last_execute_ms = now_ms() - t0;
    return LECNN_OK;
}
