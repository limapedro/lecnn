#include "context_internal.h"
#include "lecnn/ops.h"
#include "lecnn/quantization.h"
#include <time.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef LECNN_WITH_VULKAN
#include "vk_backend_internal.h"
#endif
#ifdef LECNN_WITH_ROCM
#include "rocm_backend_internal.h"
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
    } else if (backend == LECNN_BACKEND_ROCM) {
#ifdef LECNN_WITH_ROCM
        ctx->rocm = rocm_create_ctx(ctx->device_name, sizeof(ctx->device_name));
        if (!ctx->rocm) { free(ctx); return LECNN_ERR_BACKEND; }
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
#ifdef LECNN_WITH_ROCM
    if (ctx->rocm) rocm_destroy_ctx((rocm_ctx*)ctx->rocm);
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
            int64_t ho = (in->shape[2] + 2 * nd->pad_h - w->shape[2]) / (int64_t)nd->stride_h + 1;
            int64_t wo = (in->shape[3] + 2 * nd->pad_w - w->shape[3]) / (int64_t)nd->stride_w + 1;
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
        case LECNN_OP_ADD: case LECNN_OP_MUL: {
            const lecnn_tensor* b = &g->slots[nd->inputs[1]];
            if (memcmp(in->shape, b->shape, (size_t)in->dims * sizeof(int64_t))) return LECNN_ERR_INVALID_ARGUMENT;
            return device_only ? lecnn_tensor_resize_nodata(out, in->dims, in->shape) : lecnn_tensor_resize(out, in->dims, in->shape);
        }
        case LECNN_OP_CONCAT: {
            const lecnn_tensor* b = &g->slots[nd->inputs[1]];
            if (nd->axis != 1 || in->dims != 4 || b->dims != 4 || in->shape[0] != b->shape[0] ||
                in->shape[2] != b->shape[2] || in->shape[3] != b->shape[3]) return LECNN_ERR_INVALID_ARGUMENT;
            int64_t s[4] = { in->shape[0], in->shape[1] + b->shape[1], in->shape[2], in->shape[3] };
            return device_only ? lecnn_tensor_resize_nodata(out, 4, s) : lecnn_tensor_resize(out, 4, s);
        }
    }
    return LECNN_ERR_UNSUPPORTED;
}
#ifdef LECNN_WITH_ROCM
static hip_buffer_t* rocm_upload_weight(rocm_ctx* rc, lecnn_tensor* t) {
    hip_buffer_t* b = (hip_buffer_t*)t->device_buffer;
    if (b && t->device_version == t->version && b->size == t->size_bytes) return b;
    if (!b || b->size != t->size_bytes) {
        if (b) rocm_buffer_release(rc, b);
        b = rocm_buffer_acquire(rc, t->size_bytes);
        t->device_buffer = b;
    }
    if (!b || rocm_upload(rc, b, t->data, t->size_bytes) != LECNN_OK) return NULL;
    t->device_version = t->version;
    return b;
}
#endif
#ifdef LECNN_WITH_VULKAN
/* Upload-if-stale helper for weight/bias slots: reuses the cached device
 * buffer when the tensor version is unchanged, re-uploads after mark_dirty. */
static vk_buffer* upload_weight(vk_ctx* vk, lecnn_tensor* t) {
    vk_buffer* b = (vk_buffer*)t->device_buffer;
    if (b && t->device_version == t->version && b->size == t->size_bytes) return b;
    if (!b || b->size != t->size_bytes) {
        if (b) vk_buffer_release(vk, b);
        b = vk_buffer_acquire(vk, t->size_bytes);
        t->device_buffer = b;
    }
    if (!b || vk_upload(vk, b, t->data, t->size_bytes) != LECNN_OK) return NULL;
    t->device_version = t->version;
    return b;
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
    } else if (dst->data) memcpy(dst->data, src, (size_t)n * 4);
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

static lecnn_status graph_execute_impl(lecnn_context* ctx, lecnn_graph* graph, int save_acts);
lecnn_status lecnn_graph_execute(lecnn_context* ctx, lecnn_graph* graph) { return graph_execute_impl(ctx, graph, 0); }
lecnn_status lecnn_graph_forward_save(lecnn_context* ctx, lecnn_graph* graph) { return graph_execute_impl(ctx, graph, 1); }
static lecnn_status graph_execute_impl(lecnn_context* ctx, lecnn_graph* graph, int save_acts) {
    if (!ctx || !graph || graph->input_slot >= graph->slot_count) return LECNN_ERR_INVALID_ARGUMENT;
    double t0 = now_ms();
    lecnn_tensor* input = &graph->slots[graph->input_slot];
    if (!input->data || input->dims != 4) return LECNN_ERR_INVALID_ARGUMENT;
    /* ensure input dtype F32 host data exists */
    for (uint32_t i = 0; i < graph->node_count; i++) {
        lecnn_node* nd = &graph->nodes[i];
        lecnn_status st = infer(graph, nd, ctx->backend != LECNN_BACKEND_CPU);
        if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
    }
#ifdef LECNN_WITH_ROCM
    if (ctx->backend == LECNN_BACKEND_ROCM) {
        rocm_ctx* rc = (rocm_ctx*)ctx->rocm;
        lecnn_tensor* inp = &graph->slots[graph->input_slot];
        hip_buffer_t* inbuf = (hip_buffer_t*)inp->device_buffer;
        if (!inbuf || inbuf->size != inp->size_bytes) {
            if (inbuf) rocm_buffer_release(rc, inbuf);
            inbuf = rocm_buffer_acquire(rc, inp->size_bytes);
            if (!inbuf) return LECNN_ERR_BACKEND;
            inp->device_buffer = inbuf;
        }
        if (rocm_upload(rc, inbuf, inp->data, inp->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
        rocm_timing_start(rc);
        for (uint32_t i = 0; i < graph->node_count; i++) {
            lecnn_node* nd = &graph->nodes[i];
            lecnn_tensor* in = &graph->slots[nd->inputs[0]];
            lecnn_tensor* out = &graph->slots[nd->output];
            hip_buffer_t* outbuf = (hip_buffer_t*)out->device_buffer;
            if (!outbuf || outbuf->size != out->size_bytes) {
                if (outbuf) rocm_buffer_release(rc, outbuf);
                outbuf = rocm_buffer_acquire(rc, out->size_bytes);
                out->device_buffer = outbuf;
            }
            hip_buffer_t* inbuf2 = (hip_buffer_t*)in->device_buffer;
            if (!outbuf || !inbuf2) return LECNN_ERR_BACKEND;
            lecnn_status st = LECNN_OK;
            switch (nd->op) {
                case LECNN_OP_CONV2D: { /* FP16 rocWMMA implicit GEMM if eligible, else CPU fallback */
                    lecnn_tensor* w = &graph->slots[nd->weight];
                    if (w->dtype == LECNN_F16 && nd->stride_h == 1 && nd->stride_w == 1 && (nd->groups <= 1) &&
                        in->shape[0] == 1 && out->dtype == LECNN_F32 && nd->bias != UINT32_MAX &&
                        (in->dtype == LECNN_F16 || in->dtype == LECNN_F32)) {
                        hip_buffer_t* xbuf = inbuf2;
                        hip_buffer_t* scr = NULL;
                        lecnn_status gst = LECNN_OK;
                        if (in->dtype == LECNN_F32) {
                            scr = rocm_buffer_acquire(rc, (size_t)lecnn_tensor_numel(in) * 2);
                            if (!scr || rocm_dispatch_convert_f32_to_f16(rc, inbuf2, scr, (uint64_t)lecnn_tensor_numel(in)) != LECNN_OK) gst = LECNN_ERR_BACKEND;
                            else xbuf = scr;
                        }
                        hip_buffer_t* wbuf = NULL;
                        hip_buffer_t* bbuf = NULL;
                        if (gst == LECNN_OK) {
                            wbuf = rocm_upload_weight(rc, w);
                            bbuf = rocm_upload_weight(rc, &graph->slots[nd->bias]);
                            if (!wbuf || !bbuf) gst = LECNN_ERR_BACKEND;
                        }
                        if (gst == LECNN_OK) {
                            gst = rocm_dispatch_conv_gemm_f16(rc, wbuf, xbuf, outbuf,
                                (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)out->shape[2], (uint32_t)out->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w);
                            if (gst == LECNN_OK)
                                gst = rocm_dispatch_bias_add(rc, outbuf, bbuf, (uint64_t)lecnn_tensor_numel(out),
                                                             (uint32_t)(out->shape[2] * out->shape[3]));
                            if (gst == LECNN_OK && nd->relu)
                                gst = rocm_dispatch_relu(rc, outbuf, (uint64_t)lecnn_tensor_numel(out), 0.0f);
                        }
                        if (scr) rocm_buffer_release(rc, scr);
                        if (gst == LECNN_OK) break;
                        if (gst != LECNN_ERR_UNSUPPORTED) { ctx->last_execute_ms = now_ms() - t0; return gst; }
                        /* UNSUPPORTED: fall through to CPU fallback below */
                    }
                    /* CPU fallback for ROCm conv */
                    if (!in->data) in->data = (float*)calloc(1, in->size_bytes ? in->size_bytes : 4);
                    st = rocm_download(rc, inbuf2, in->data, in->size_bytes);
                    if (st == LECNN_OK) {
                        lecnn_tensor fin, fw, fo;
                        memset(&fin, 0, sizeof(fin)); memset(&fw, 0, sizeof(fw)); memset(&fo, 0, sizeof(fo));
                        const lecnn_tensor* bb = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                        if (w->dtype == LECNN_I4) {
                            st = tensor_to_f32(in, &fin);
                            if (!st) st = lecnn_tensor_create(&fw, LECNN_F32, w->dims, w->shape);
                            if (!st) {
                                lecnn_dequantize_int4_per_channel((const uint8_t*)w->data, lecnn_tensor_numel(w),
                                                                  (uint32_t)w->shape[0], w->scales, fw.data);
                                st = lecnn_cpu_conv2d(&fin, &fw, bb, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                            }
                        } else {
                            st = tensor_to_f32(in, &fin);
                            if (!st) st = tensor_to_f32(w, &fw);
                            if (!st) st = lecnn_cpu_conv2d(&fin, &fw, bb, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                        }
                        if (!st) { f32_write_to_tensor(fo.data, out); st = rocm_upload(rc, outbuf, out->data, out->size_bytes); }
                        lecnn_tensor_release(&fin); lecnn_tensor_release(&fw); lecnn_tensor_release(&fo);
                    }
                    break;
                }
                case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: case LECNN_OP_CLAMP: {
                    hip_buffer_t* tgt = outbuf;
                    if (in != out) st = rocm_dispatch_copy_bytes(rc, outbuf, 0, inbuf2, 0, in->size_bytes);
                    else tgt = inbuf2;
                    if (st == LECNN_OK) {
                        if (nd->op == LECNN_OP_CLAMP) st = rocm_dispatch_clamp(rc, tgt, (uint64_t)lecnn_tensor_numel(out), nd->alpha, nd->beta);
                        else st = rocm_dispatch_relu(rc, tgt, (uint64_t)lecnn_tensor_numel(out),
                                                     nd->op == LECNN_OP_LEAKY_RELU ? nd->alpha : 0.0f);
                    }
                    break;
                }
                case LECNN_OP_ADD: case LECNN_OP_MUL: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    hip_buffer_t* bbuf = (hip_buffer_t*)bt->device_buffer;
                    if (!bbuf && (bt->flags & LECNN_TENSOR_WEIGHT)) {
                        bbuf = rocm_buffer_acquire(rc, bt->size_bytes);
                        if (bbuf && rocm_upload(rc, bbuf, bt->data, bt->size_bytes) == LECNN_OK) bt->device_buffer = bbuf;
                        else bbuf = NULL;
                    }
                    if (!bbuf) { st = LECNN_ERR_BACKEND; break; }
                    st = nd->op == LECNN_OP_ADD
                        ? rocm_dispatch_add(rc, inbuf2, bbuf, outbuf, (uint64_t)lecnn_tensor_numel(out))
                        : rocm_dispatch_mul(rc, inbuf2, bbuf, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    break;
                }
                case LECNN_OP_PIXELSHUFFLE:
                    st = rocm_dispatch_pixelshuffle(rc, inbuf2, outbuf, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                                                    (uint32_t)in->shape[2], (uint32_t)in->shape[3], nd->upscale);
                    break;
                case LECNN_OP_CONCAT: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    hip_buffer_t* bbufc = (hip_buffer_t*)bt->device_buffer;
                    if (!bbufc || in->dtype != bt->dtype) { st = LECNN_ERR_BACKEND; break; }
                    size_t esz = lecnn_dtype_size(in->dtype);
                    int64_t H = in->shape[2], W = in->shape[3];
                    int64_t Ca = in->shape[1], Cb = bt->shape[1], Co = Ca + Cb;
                    for (int64_t n = 0; n < in->shape[0] && st == LECNN_OK; n++) {
                        st = rocm_dispatch_copy_bytes(rc, outbuf, (size_t)(n * Co * H * W) * esz, inbuf2,
                                                      (size_t)(n * Ca * H * W) * esz, (size_t)(Ca * H * W) * esz);
                        if (st == LECNN_OK)
                            st = rocm_dispatch_copy_bytes(rc, outbuf, (size_t)(n * Co * H * W + Ca * H * W) * esz, bbufc,
                                                          (size_t)(n * Cb * H * W) * esz, (size_t)(Cb * H * W) * esz);
                    }
                    break;
                }
                default: st = LECNN_ERR_UNSUPPORTED; break;
            }
            if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
            if (!save_acts) {
                for (uint32_t k = 0; k < nd->input_count; k++) {
                    uint32_t s = nd->inputs[k];
                    if (s == graph->output_slot || (graph->slots[s].flags & LECNN_TENSOR_WEIGHT)) continue;
                    if (last_use(graph, s) == i && s != nd->output) {
                        if (graph->slots[s].device_buffer) rocm_buffer_release(rc, (hip_buffer_t*)graph->slots[s].device_buffer);
                        graph->slots[s].device_buffer = NULL;
                        if (s != graph->input_slot) { free(graph->slots[s].data); graph->slots[s].data = NULL; }
                    }
                }
            }
        }
        if (save_acts) {
            for (uint32_t si = 0; si < graph->slot_count; si++) {
                lecnn_tensor* sl = &graph->slots[si];
                if (sl->flags & LECNN_TENSOR_WEIGHT) continue;
                hip_buffer_t* bb = (hip_buffer_t*)sl->device_buffer;
                if (!bb || sl->dims == 0) continue;
                if (!sl->data) sl->data = (float*)calloc(1, sl->size_bytes ? sl->size_bytes : 4);
                if (!sl->data || rocm_download(rc, bb, sl->data, sl->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
            }
        }
        if (rocm_timing_stop(rc) != LECNN_OK) return LECNN_ERR_BACKEND;
        ctx->last_gpu_ms = rocm_last_gpu_ms(rc);
        lecnn_tensor* out = &graph->slots[graph->output_slot];
        if (!save_acts) {
            if (!out->data) out->data = (float*)calloc(1, out->size_bytes ? out->size_bytes : 4);
            if (!out->data || rocm_download(rc, (hip_buffer_t*)out->device_buffer, out->data, out->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
            rocm_buffer_release(rc, (hip_buffer_t*)out->device_buffer);
            out->device_buffer = NULL;
        }
        ctx->last_execute_ms = now_ms() - t0;
        return LECNN_OK;
    }
#endif
#ifdef LECNN_WITH_VULKAN
    if (ctx->backend == LECNN_BACKEND_VULKAN) {
        vk_ctx* vk = (vk_ctx*)ctx->vk;
        static int prof = -1;
        if (prof < 0) prof = getenv("LECNN_PROFILE") ? 1 : 0;
        double tp = now_ms();
        if (vk_batch_begin(vk) != LECNN_OK) return LECNN_ERR_BACKEND;
        if (prof) fprintf(stderr, "[prof] infer+begin %.3f ms\n", now_ms() - tp);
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
            if (!save_acts && nd->op != LECNN_OP_RELU && nd->op != LECNN_OP_LEAKY_RELU && nd->op != LECNN_OP_CLAMP) {
                free(out->data); out->data = NULL;
                int64_t on = lecnn_tensor_numel(out);
                out->size_bytes = (out->dtype == LECNN_I4 || out->dtype == LECNN_FP4)
                    ? (size_t)((on + 1) / 2) : (size_t)on * lecnn_dtype_size(out->dtype);
            }
            vk_buffer* outbuf = (vk_buffer*)out->device_buffer;
            int in_place = (nd->op == LECNN_OP_RELU || nd->op == LECNN_OP_LEAKY_RELU || nd->op == LECNN_OP_CLAMP);
            if (in_place && in == out) outbuf = (vk_buffer*)in->device_buffer;
            else {
                if (outbuf && ((vk_buffer*)outbuf)->size != out->size_bytes) { vk_buffer_release(vk, (vk_buffer*)outbuf); outbuf = NULL; }
                if (!outbuf) { outbuf = vk_buffer_acquire(vk, out->size_bytes); out->device_buffer = outbuf; }
                if (!outbuf) return LECNN_ERR_BACKEND;
            }
            vk_buffer* inbuf2 = (vk_buffer*)in->device_buffer;
            if (!inbuf2) return LECNN_ERR_BACKEND;
            /* dtype normalization scratch state (conv): cinbuf = effective activation buffer */
            vk_buffer* cinbuf = inbuf2;
            vk_buffer* coutbuf = outbuf;
            vk_buffer* scratch_in = NULL;
            vk_buffer* scratch_out = NULL;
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
                    if (out->dtype == LECNN_F16) { /* kernels produce F32; convert back after switch */
                        scratch_out = vk_buffer_acquire(vk, (size_t)lecnn_tensor_numel(out) * 4);
                        if (!scratch_out) return LECNN_ERR_BACKEND;
                        coutbuf = scratch_out; need_out_convert = 1;
                    }
                    if (w->dtype == LECNN_F16 && eff_in_dt == LECNN_F16) { /* FP16 coop-matrix GEMM (1x1) */
                        uint32_t M = (uint32_t)w->shape[0], K = (uint32_t)in->shape[1];
                        uint32_t HW = (uint32_t)(in->shape[2] * in->shape[3]);
                        int eligible = vk_has_coop_matrix(vk) && nd->weight != UINT32_MAX &&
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
                        if (nd->bias != UINT32_MAX && (nd->groups <= 1) && nd->stride_h == 1 && nd->stride_w == 1 &&
                            in->shape[0] == 1) {
                            vk_buffer* wbuf16 = upload_weight(vk, w);
                            if (!wbuf16) return LECNN_ERR_BACKEND;
                            lecnn_tensor* bt = &graph->slots[nd->bias];
                            vk_buffer* bbuf16 = upload_weight(vk, bt);
                            if (!bbuf16) return LECNN_ERR_BACKEND;
                            lecnn_status gs = vk_dispatch_conv_gemm_f16(vk, cinbuf, wbuf16, coutbuf,
                                (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                                nd->pad_h, nd->pad_w);
                            if (gs == LECNN_OK) {
                                uint32_t HWo = (uint32_t)(out->shape[2] * out->shape[3]);
                                gs = vk_dispatch_bias_add(vk, coutbuf, bbuf16, (uint64_t)lecnn_tensor_numel(out), HWo);
                                if (gs == LECNN_OK && nd->relu)
                                    gs = vk_dispatch_relu(vk, coutbuf, (uint64_t)lecnn_tensor_numel(out), 0.0f);
                                if (gs != LECNN_OK) return gs;
                                break;
                            }
                            if (gs != LECNN_ERR_UNSUPPORTED) return gs;
                            /* UNSUPPORTED (shape/subgroup): fall through to tiled FP16. */
                        }
                        /* Tiled FP16 direct conv (dense stride-1, any k<=5, bias fused in-shader). */
                        if (nd->bias != UINT32_MAX && (nd->groups <= 1) && nd->stride_h == 1 && nd->stride_w == 1 &&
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
                        /* Fallback: flush batch, CPU conv on dequantized temps, upload result. */
                        {
                            lecnn_tensor fin, fw, fo;
                            memset(&fin, 0, sizeof(fin)); memset(&fw, 0, sizeof(fw)); memset(&fo, 0, sizeof(fo));
                            if (!in->data) in->data = (float*)calloc(1, in->size_bytes);
                            if (!in->data || vk_download(vk, inbuf2, in->data, in->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                            lecnn_status s2 = tensor_to_f32(in, &fin);
                            if (!s2) s2 = tensor_to_f32(w, &fw);
                            const lecnn_tensor* bb = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                            if (!s2) s2 = lecnn_cpu_conv2d(&fin, &fw, bb, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                            if (!s2) { f32_write_to_tensor(fo.data, out); s2 = vk_upload(vk, outbuf, out->data, out->size_bytes); }
                            lecnn_tensor_release(&fin); lecnn_tensor_release(&fw); lecnn_tensor_release(&fo);
                            if (s2 != LECNN_OK) return s2;
                            need_out_convert = 0; /* host already packed to out dtype */
                            break;
                        }
                    }
                    if (w->dtype == LECNN_I4) { /* INT4 weight-only conv (dense) */
                        if (!w->scales || w->num_scales < (uint32_t)w->shape[0] || nd->bias == UINT32_MAX) return LECNN_ERR_INVALID_ARGUMENT;
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        vk_buffer* bbuf4 = upload_weight(vk, bt);
                        if (!bbuf4) return LECNN_ERR_BACKEND;
                        vk_buffer* wpbuf = (vk_buffer*)w->device_buffer;
                        if (!wpbuf) {
                            int64_t wn = lecnn_tensor_numel(w);
                            uint32_t nwords = (uint32_t)((wn + 7) / 8);
                            uint32_t* words = (uint32_t*)calloc(nwords, sizeof(uint32_t));
                            if (!words) return LECNN_ERR_OUT_OF_MEMORY;
                            const uint8_t* pk = (const uint8_t*)w->data;
                            for (int64_t i2 = 0; i2 < wn; i2++) {
                                uint32_t nib = (i2 & 1) ? ((pk[i2 >> 1] >> 4) & 0xFu) : (pk[i2 >> 1] & 0xFu);
                                words[i2 >> 3] |= nib << (((uint32_t)i2 & 7u) * 4u);
                            }
                            wpbuf = vk_buffer_acquire(vk, (size_t)nwords * 4);
                            lecnn_status us = (!wpbuf || vk_upload(vk, wpbuf, words, (size_t)nwords * 4) != LECNN_OK) ? LECNN_ERR_BACKEND : LECNN_OK;
                            free(words);
                            if (us != LECNN_OK) return us;
                            w->device_buffer = wpbuf;
                        }
                        vk_buffer* sbuf = (vk_buffer*)w->device_buffer2;
                        if (!sbuf) {
                            sbuf = vk_buffer_acquire(vk, (size_t)w->shape[0] * 4);
                            if (!sbuf || vk_upload(vk, sbuf, w->scales, (size_t)w->shape[0] * 4) != LECNN_OK) return LECNN_ERR_BACKEND;
                            w->device_buffer2 = sbuf;
                        }
                        if (in->dtype == LECNN_I8) { /* INT4xINT8 coop-matrix GEMM path (1x1) */
                            uint32_t M4 = (uint32_t)w->shape[0], K4 = (uint32_t)in->shape[1];
                            uint32_t HW4 = (uint32_t)(in->shape[2] * in->shape[3]);
                            int coop_ok = vk_has_coop_matrix(vk) && vk_subgroup_size(vk) == 64 &&
                                w->shape[2] == 1 && w->shape[3] == 1 && nd->stride_h == 1 && nd->stride_w == 1 &&
                                nd->pad_h == 0 && nd->pad_w == 0 && (nd->groups <= 1) && in->shape[0] == 1 &&
                                in->scales && in->num_scales >= 1 &&
                                (M4 % 64 == 0) && (HW4 % 64 == 0) && (K4 % 64 == 0);
                            if (coop_ok) {
                                vk_buffer* scratch = vk_buffer_acquire(vk, (size_t)M4 * HW4 * 4);
                                if (!scratch) return LECNN_ERR_BACKEND;
                                lecnn_status gs = vk_dispatch_gemm_int4_coop(vk, wpbuf, cinbuf, scratch, M4, HW4, K4);
                                if (gs == LECNN_OK)
                                    gs = vk_dispatch_dequant_i32(vk, scratch, sbuf, bbuf4, coutbuf,
                                                                 (uint64_t)lecnn_tensor_numel(out), HW4, in->scales[0], nd->relu);
                                vk_buffer_release(vk, scratch);
                                if (gs == LECNN_OK) break;
                                if (gs != LECNN_ERR_UNSUPPORTED) return gs;
                            }
                            /* Implicit-GEMM INT4 conv (any k, stride 1). */
                            if (nd->stride_h == 1 && nd->stride_w == 1 && (nd->groups <= 1) &&
                                in->shape[0] == 1) {
                                uint32_t M4b = (uint32_t)w->shape[0], HW4b = (uint32_t)(out->shape[2] * out->shape[3]);
                                vk_buffer* scratch = vk_buffer_acquire(vk, (size_t)M4b * HW4b * 4);
                                if (!scratch) return LECNN_ERR_BACKEND;
                                lecnn_status gs = vk_dispatch_conv_gemm_int4(vk, wpbuf, cinbuf, scratch,
                                    (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                                    M4b, (uint32_t)w->shape[2], (uint32_t)w->shape[3], nd->pad_h, nd->pad_w);
                                if (gs == LECNN_OK)
                                    gs = vk_dispatch_dequant_i32(vk, scratch, sbuf, bbuf4, coutbuf,
                                                                 (uint64_t)lecnn_tensor_numel(out), HW4b, in->scales[0], nd->relu);
                                vk_buffer_release(vk, scratch);
                                if (gs == LECNN_OK) break;
                                if (gs != LECNN_ERR_UNSUPPORTED) return gs;
                            }
                            /* Fallback: flush, dequantize both, CPU conv, upload. */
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
                                    s2 = lecnn_cpu_conv2d(&fin, &dw4, bt, &fo4, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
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
                            nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu) != LECNN_OK) return LECNN_ERR_BACKEND;
                        break;
                    }
                    vk_buffer* wbuf = upload_weight(vk, w);
                    if (!wbuf) return LECNN_ERR_BACKEND;
                    vk_buffer* bbuf = NULL;
                    if (nd->bias != UINT32_MAX) {
                        lecnn_tensor* bt = &graph->slots[nd->bias];
                        bbuf = upload_weight(vk, bt);
                        if (!bbuf) return LECNN_ERR_BACKEND;
                    } else { static vk_buffer* zero_buf = NULL; (void)zero_buf; /* bias required by shader; graphs always provide one */ return LECNN_ERR_INVALID_ARGUMENT; }
                    if (vk_dispatch_conv(vk, cinbuf, wbuf, bbuf, coutbuf,
                        (uint32_t)in->shape[0], (uint32_t)in->shape[1], (uint32_t)in->shape[2], (uint32_t)in->shape[3],
                        (uint32_t)w->shape[0], (uint32_t)w->shape[2], (uint32_t)w->shape[3],
                        nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->relu, nd->groups ? nd->groups : 1) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_RELU: case LECNN_OP_LEAKY_RELU: case LECNN_OP_CLAMP: {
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
                    if (vk_dispatch_pixelshuffle(vk, inbuf2, outbuf, (uint32_t)in->shape[0], (uint32_t)in->shape[1],
                        (uint32_t)in->shape[2], (uint32_t)in->shape[3], r, (uint32_t)out->shape[1]) != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_ADD: case LECNN_OP_MUL: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    vk_buffer* bbuf = (vk_buffer*)bt->device_buffer;
                    if (!bbuf) {
                        if (!bt->data) { bt->data = (float*)calloc(1, bt->size_bytes); }
                        bbuf = vk_buffer_acquire(vk, bt->size_bytes);
                        if (!bbuf || vk_upload(vk, bbuf, bt->data, bt->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
                        bt->device_buffer = bbuf;
                    }
                    lecnn_status ds = nd->op == LECNN_OP_ADD
                        ? vk_dispatch_add(vk, inbuf2, bbuf, outbuf, (uint64_t)lecnn_tensor_numel(out))
                        : vk_dispatch_mul(vk, inbuf2, bbuf, outbuf, (uint64_t)lecnn_tensor_numel(out));
                    if (ds != LECNN_OK) return LECNN_ERR_BACKEND;
                    break;
                }
                case LECNN_OP_CONCAT: {
                    lecnn_tensor* bt = &graph->slots[nd->inputs[1]];
                    vk_buffer* bbufc = (vk_buffer*)bt->device_buffer;
                    if (!bbufc || in->dtype != bt->dtype) return LECNN_ERR_BACKEND;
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
            }
            if (need_out_convert && scratch_out) {
                if (vk_dispatch_convert_f32_to_f16(vk, scratch_out, outbuf, (uint64_t)lecnn_tensor_numel(out)) != LECNN_OK) return LECNN_ERR_BACKEND;
            }
            if (scratch_in) vk_buffer_release(vk, scratch_in);
            if (scratch_out) vk_buffer_release(vk, scratch_out);
            /* liveness: release inputs (non-weight, non-output) after last use */
            for (uint32_t k = 0; k < nd->input_count; k++) {
                uint32_t s = nd->inputs[k];
                if (s == graph->output_slot) continue;
                if (graph->slots[s].flags & LECNN_TENSOR_WEIGHT) continue;
                if (!save_acts && last_use(graph, s) == i && s != nd->output) {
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
        if (save_acts) { /* bring every intermediate activation back to host for backward */
            for (uint32_t si = 0; si < graph->slot_count; si++) {
                lecnn_tensor* sl = &graph->slots[si];
                if (sl->flags & LECNN_TENSOR_WEIGHT) continue;
                if (!sl->device_buffer || sl->dims == 0) continue;
                if (!sl->data) sl->data = (float*)calloc(1, sl->size_bytes ? sl->size_bytes : 4);
                if (!sl->data || vk_download(vk, (vk_buffer*)sl->device_buffer, sl->data, sl->size_bytes) != LECNN_OK) return LECNN_ERR_BACKEND;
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
        switch (nd->op) {
            case LECNN_OP_CONV2D: {
                const lecnn_tensor* w = &graph->slots[nd->weight];
                const lecnn_tensor* b = nd->bias != UINT32_MAX ? &graph->slots[nd->bias] : NULL;
                if (w->dtype == LECNN_F16 || in->dtype == LECNN_F16) { /* FP16 oracle: dequantize, conv, requantize out */
                    lecnn_tensor fin, fw, fo;
                    memset(&fin, 0, sizeof(fin)); memset(&fw, 0, sizeof(fw)); memset(&fo, 0, sizeof(fo));
                    st = tensor_to_f32(in, &fin);
                    if (!st) st = tensor_to_f32(w, &fw);
                    if (!st) st = lecnn_cpu_conv2d(&fin, &fw, b, &fo, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                    if (!st) {
                        if (out->dtype == LECNN_F16) {
                            st = lecnn_tensor_resize(out, fo.dims, fo.shape);
                            if (!st) f32_write_to_tensor(fo.data, out);
                        } else {
                            st = lecnn_tensor_resize(out, fo.dims, fo.shape);
                            if (!st && out->data) memcpy(out->data, fo.data, (size_t)lecnn_tensor_numel(&fo) * 4);
                        }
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
                            st = lecnn_cpu_conv2d(cin, &dw, b, out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
                        }
                    }
                    free(dw.data); free(fin.data);
                } else {
                    st = lecnn_cpu_conv2d(in, w, b, out, nd->stride_h, nd->stride_w, nd->pad_h, nd->pad_w, nd->groups, nd->relu);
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
            case LECNN_OP_ADD: st = lecnn_cpu_add(in, &graph->slots[nd->inputs[1]], out); break;
            case LECNN_OP_MUL: st = lecnn_cpu_mul(in, &graph->slots[nd->inputs[1]], out); break;
            case LECNN_OP_CONCAT: st = lecnn_cpu_concat(in, &graph->slots[nd->inputs[1]], out); break;
        }
        if (st != LECNN_OK) { ctx->last_execute_ms = now_ms() - t0; return st; }
        for (uint32_t k = 0; k < nd->input_count; k++) {
            uint32_t s = nd->inputs[k];
            if (s == graph->output_slot || (graph->slots[s].flags & LECNN_TENSOR_WEIGHT)) continue;
            if (!save_acts && last_use(graph, s) == i && s != nd->output && s != graph->input_slot) {
                free(graph->slots[s].data); graph->slots[s].data = NULL;
            }
        }
    }
    ctx->last_execute_ms = now_ms() - t0;
    return LECNN_OK;
}
