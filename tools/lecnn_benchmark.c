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
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (1x64x128x128, 3x3 %s conv+relu)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", depthwise ? "depthwise" : "dense",
           lecnn_context_device_name(ctx), *avg_ms, depthwise ? "depthwise" : "dense");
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
    return 0;
}
