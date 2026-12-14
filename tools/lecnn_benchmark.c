#include "lecnn/lecnn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* Single-conv benchmark: 1x64x128x128 <- 3x3 conv (dense + depthwise), CPU vs Vulkan.
 * Usage: lecnn_benchmark [--iters 20] */
static lecnn_status run_once(lecnn_backend_kind be, int iters, double* avg_ms, int depthwise) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    uint32_t seed = 99; lecnn_tensor_fill_random(&g->slots[in], 0.1f, &seed);
    int64_t ws[4] = { 64, depthwise ? 1 : 64, 3, 3 }, bs[4] = { 64, 1, 1, 1 };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_F32, 4, ws);
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    lecnn_tensor_fill_random(&g->slots[wi], 0.01f, &seed);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = depthwise ? 64 : 1; nd.relu = 1;
    lecnn_graph_add_node(g, &nd);
    g->input_slot = in; g->output_slot = o;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, be);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    *avg_ms = iters ? tot / iters : 0;
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (1x64x128x128, 3x3 %s conv+relu)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", depthwise ? "depthwise" : "dense",
           lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx), depthwise ? "depthwise" : "dense");
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* Many-node graph: 8 residual blocks (16 convs + 8 adds) at 1x32x128x128.
 * This is where per-node submit+sync used to dominate; batched dispatch should win. */
static lecnn_status run_chain(lecnn_backend_kind be, int iters, double* avg_ms) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 32, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    uint32_t seed = 7; lecnn_tensor_fill_random(&g->slots[in], 0.1f, &seed);
    g->input_slot = in;
    uint32_t cur = in;
    for (int i = 0; i < 8; i++) lecnn_model_add_residual_block(g, cur, 32, &seed, &cur);
    g->output_slot = cur;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, be);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    *avg_ms = iters ? tot / iters : 0;
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (8 residual blocks, 1x32x128x128)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", "chain",
           lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx));
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* INT4 weight-only dense conv: same shapes as dense bench, weights packed
 * int4 (8x smaller than FP32). Reports GPU time for kernel comparison. */
static lecnn_status run_int4(lecnn_backend_kind be, int iters, double* avg_ms) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    uint32_t seed = 99; lecnn_tensor_fill_random(&g->slots[in], 0.1f, &seed);
    g->input_slot = in;
    int64_t ws[4] = { 64, 64, 3, 3 };
    lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
    lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
    lecnn_tensor_fill_random(&wf, 0.01f, &seed);
    int64_t wn = lecnn_tensor_numel(&wf);
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_I4, 4, ws);
    lecnn_quantize_int4_per_channel(wf.data, wn, 64, (uint8_t*)g->slots[wi].data,
                                    (g->slots[wi].scales = (float*)malloc(64 * sizeof(float))));
    g->slots[wi].num_scales = 64;
    g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
    lecnn_tensor_release(&wf);
    int64_t bs[4] = { 64, 1, 1, 1 };
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
    lecnn_graph_add_node(g, &nd);
    g->output_slot = o;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, be);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    *avg_ms = iters ? tot / iters : 0;
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (1x64x128x128, INT4 weights %.1f KB vs FP32 %.0f KB)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", "int4",
           lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx),
           (double)g->slots[wi].size_bytes / 1024.0, (double)(64 * 64 * 9 * 4) / 1024.0);
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
int main(int argc, char** argv) {
    int iters = 20;
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], "--iters")) iters = atoi(argv[i + 1]);
    double a, b;
    if (run_once(LECNN_BACKEND_CPU, iters, &a, 0) == LECNN_OK) {}
    if (run_once(LECNN_BACKEND_VULKAN, iters, &b, 0) == LECNN_OK) {
        printf("(includes per-dispatch host sync in v0.1; treat as upper bound)\n");
    } else printf("Vulkan unavailable on this machine.\n");
    printf("-- depthwise --\n");
    if (run_once(LECNN_BACKEND_CPU, iters, &a, 1) == LECNN_OK) {}
    if (run_once(LECNN_BACKEND_VULKAN, iters, &b, 1) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- INT4 weight-only --\n");
    if (run_int4(LECNN_BACKEND_CPU, iters, &a) == LECNN_OK) {}
    if (run_int4(LECNN_BACKEND_VULKAN, iters, &b) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- residual chain (batched dispatch) --\n");
    if (run_chain(LECNN_BACKEND_VULKAN, iters, &b) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    return 0;
}
