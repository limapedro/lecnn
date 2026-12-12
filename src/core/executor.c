#include "context_internal.h"
#include "lecnn/ops.h"
#include <time.h>
#ifdef LECNN_WITH_VULKAN
#include "vk_backend_internal.h"
#endif

static double now_ms(void) {
    struct timespec ts;
#if defined(_WIN32)
    /* timespec via clock() fallback handled below */
    (void)ts;
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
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

/* shape inference for one node into slots[out]; assumes inputs shaped */
static lecnn_status infer(lecnn_graph* g, const lecnn_node* nd) {
    lecnn_tensor* in = &g->slots[nd->inputs[0]];
    lecnn_tensor* out = &g->slots[nd->output];
    switch (nd->op) {
        case LECNN_OP_CONV2D: {
            const lecnn_tensor* w = &g->slots[nd->weight];
            int64_t ho = (in->shape[2] + 2 * nd->pad_h - w->shape[2]) / (int64_t)nd->stride_h + 1;
            int64_t wo = (in->shape[3] + 2 * nd->pad_w - w->shape[3]) / (int64_t)nd->stride_w + 1;
            int64_t s[4] = { in->shape[0], w->shape[0], ho, wo };
            return lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU:
            return lecnn_tensor_resize(out, in->dims, in->shape);
        case LECNN_OP_PIXELSHUFFLE: {
            int64_t r = nd->upscale;
            int64_t s[4] = { in->shape[0], in->shape[1] / (r * r), in->shape[2] * r, in->shape[3] * r };
            return lecnn_tensor_resize(out, 4, s);
        }
        case LECNN_OP_ADD: {
            const lecnn_tensor* b = &g->slots[nd->inputs[1]];
            if (memcmp(in->shape, b->shape, (size_t)in->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
            return lecnn_tensor_resize(out, in->dims, in->shape);
        }
    }
    return LECNN_ERR_UNSUPPORTED;
}
/* last node index consuming slot (UINT32_MAX if output/weight/persistent) */
static uint32_t last_use(const lecnn_graph* g, uint32_t slot) {
    uint32_t last = UINT32_MAX;
    for (uint32_t i = 0; i < g->node_count; i++) {
        const lecnn_node* n = &g->nodes[i];
        for (uint32_t k = 0; k < n->input_count; k++) if (n->inputs[k] == slot) last = i;
    }
    return last;
}

lecnn_status lecnn_graph_execute(lecnn_context* ctx, lecnn_graph* graph) {
    if (!ctx || !graph || graph->input_slot >= graph->slot_count) return LECNN_ERR_INVALID_ARGUMENT;
    double t0 = now_ms();
    lecnn_tensor* input = &graph->slots[graph->input_slot];
    if (!input->data || input->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
    /* ensure input dtype F32 host data exists */
    for (uint32_t i = 0; i < graph->node_count; i++) {
        lecnn_node* nd = &graph->nodes[i];
        lecnn_status st = infer(graph, nd);
        if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
    }
#ifdef LECNN_WITH_VULKAN
    if (ctx->backend == LECNN_BACKEND_VULKAN) {
        vk_ctx* vk = (vk_ctx*)ctx->vk;
        /* upload input + weights lazily; persistent weights cached in device_buffer */
        lecnn_tensor* inp = &graph->slots[graph->input_slot];
        vk_buffer* inbuf = inp->device_buffer;
        if (!inbuf || ((vk_buffer*)inbuf)->size != inp->size_bytes) {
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
            /* free host data of transient to save CPU RAM during GPU path */
            if (nd->op != LECNN_OP_RELU && nd->op != LECNN_OP_LEAKY_RELU) { free(out->data); out->data = NULL; out->size_bytes = (size_t)lecnn_tensor_numel(out) * 4; }
            vk_buffer* outbuf = (vk_buffer*)out->device_buffer;
            int in_place = (nd->op == LECNN_OP_RELU || nd->op == LECNN_OP_LEAKY_RELU);
            if (in_place && in == out) outbuf = (vk_buffer*)in->device_buffer;
            else {
                if (outbuf && ((vk_buffer*)outbuf)->size != out->size_bytes) { vk_buffer_release(vk, (vk_buffer*)outbuf); outbuf = NULL; }
                if (!outbuf) { outbuf = vk_buffer_acquire(vk, out->size_bytes); out->device_buffer = outbuf; }
                if (!outbuf) return LECNN_ERR_BACKEND;
            }
            vk_buffer* inbuf2 = (vk_buffer*)in->device_buffer;
            if (!inbuf2) return LECNN_ERR_BACKEND;
            switch (nd->op) {
                case LECNN_OP_CONV2D: {
                    if (nd->groups != 1) { /* CPU fallback for grouped (e.g. depthwise) */
                        const lecnn_tensor* w = &graph->slots[nd->weight];
                        const lecnn_tensor* b = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                        if (!in->data) { in->data = (float*)calloc(1, in->size_bytes); vk_download(vk, inbuf2, in->data, in->size_bytes); }
                        lecnn_status s2 = lecnn_cpu_conv2d(in, w, b, out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                        if (s2 != LECNN_OK) return s2;
                        if (vk_upload(vk, outbuf, out->data, out->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                        break;
                    }
                    lecnn_tensor* w = &graph->slots[nd->weight];
                    vk_buffer* wbuf = (vk_buffer*)w->device_buffer;
                    if (!wbuf) {
                        wbuf = vk_buffer_acquire(vk, w->size_bytes);
                        if (!wbuf || vk_upload(vk, wbuf, w->data, w->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                        w->device_buffer = wbuf;
                    }
                    vk_buffer* bbuf = NULL;
                    if (nd->bias != UINT32_MAX) {
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        bbuf = (vk_buffer*)bt->device_buffer;
                        if (!bbuf) {
                            bbuf = vk_buffer_acquire(vk, bt->size_bytes);
                            if (!bbuf || vk_upload(vk, bbuf, bt->data, bt->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                            bt->device_buffer = bbuf;
                        }
                    } else { static vk_buffer* zero_buf = NULL; (void)zero_buf; /* bias required by shader; graphs always provide one */ return LECNN_ERR_INVALID_ARGUMENT; }
                    if (vk_dispatch_conv(vk, inbuf2, wbuf, bbuf, outbuf,
                        (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                        (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                        nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: {
                    /* out slot may be distinct; handled by copy below if needed */
                    if (in != out) {
                        if (vk_upload(vk, outbuf, in->data ? in->data : (out->data = (float*)calloc(1, in->size_bytes)), in->size_bytes) != LECNN_OK && !in->data) return LECNN_ERR_BACKEND;
                        if (!in->data) { in->data = (float*)calloc(1, in->size_bytes); vk_download(vk, inbuf2, in->data, in->size_bytes); vk_upload(vk, outbuf, in->data, in->size_bytes); }
                    }
                    float a = nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f;
                    if (vk_dispatch_relu(vk, outbuf, (uint64_t)lecnn_tensor_numel(out), a) != LECNN_OK) return LECNN_ERR_BACKEND;
                    if (in != out && out->data) { /* keep host copy coherent for later CPU fallback */ }
                    break;
                }
                case LECNN_OP_PIXELSHUFFLE: {
                    uint32_t r = nd->upscale;
                    if (vk_dispatch_pixelshuffle(vk, inbuf2, outbuf, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                        (uint32_t)in->shape[2], (uint32_t)in->shape[3], r, (uint32_t)out->shape[1]) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_ADD: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    vk_buffer* bbuf = (vk_buffer*)bt->device_buffer;
                    if (!bbuf) {
                        if (!bt->data) { bt->data = (float*)calloc(1, bt->size_bytes); }
                        bbuf = vk_buffer_acquire(vk, bt->size_bytes);
                        if (!bbuf || vk_upload(vk, bbuf, bt->data, bt->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                        bt->device_buffer = bbuf;
                    }
                    if (vk_dispatch_add(vk, inbuf2, bbuf, outbuf, (uint64_t)lecnn_tensor_numel(out)) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
            }
            /* liveness: release inputs (non-weight, non-output) after last use */
            for (uint32_t k = 0; k < nd->input_count; k++) {
                uint32_t s = nd->inputs[k];
                if (s == graph->output_slot) continue;
                if (graph->slots[s].flags & LECNN_TENSOR_WEIGHT) continue;
                if (last_use(graph, s) == i && s != nd->output) {
                    if (graph->slots[s].device_buffer) vk_buffer_release(vk, (vk_buffer*)graph->slots[s].device_buffer);
                    graph->slots[s].device_buffer = NULL;
                    if (s != graph->input_slot) { free(graph->slots[s].data); graph->slots[s].data = NULL; }
                }
            }
        }
        lecnn_tensor* out = &graph->slots[graph->output_slot];
        if (!out->data) out->data = (float*)calloc(1, out->size_bytes ? out->size_bytes : 4);
        if (!out->data || vk_download(vk, (vk_buffer*)out->device_buffer, out->data, out->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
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
        switch (nd->op) {
            case LECNN_OP_CONV2D: {
                const lecnn_tensor* w = &graph->slots[nd->weight];
                const lecnn_tensor* b = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                st = lecnn_cpu_conv2d(in, w, b, out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                break;
            }
            case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: {
                if (in != out && in->data) { st = lecnn_tensor_resize(out, in->dims, in->shape); if (!st && in->data) memcpy(out->data, in->data, in->size_bytes); }
                st = lecnn_cpu_relu(out, nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f);
                break;
            }
            case LECNN_OP_PIXELSHUFFLE: st = lecnn_cpu_pixelshuffle(in, out, nd->upscale); break;
            case LECNN_OP_ADD: st = lecnn_cpu_add(in, &graph->slots[nd->inputs[1]], out); break;
        }
        if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
        for (uint32_t k = 0; k < nd->input_count; k++) {
            uint32_t s = nd->inputs[k];
            if (s == graph->output_slot || (graph->slots[s].flags & LECNN_TENSOR_WEIGHT)) continue;
            if (last_use(graph, s) == i && s != nd->output && s != graph->input_slot) {
                free(graph->slots[s].data); graph->slots[s].data = NULL;
            }
        }
    }
    ctx->last_execute_ms = now_ms() - t0;
    return LECNN_OK;
}
