#include "lecnn/lecnn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
/* (sqrtf used below) */
/* Single-conv benchmark: 1x64x128x128 <- 3x3 conv (dense + depthwise), CPU vs Vulkan.
 * Usage: lecnn_benchmark [--iters 20] */
static lecnn_status run_once_c(lecnn_backend_kind be, int iters, double* avg_ms, int depthwise, uint32_t cout_ch);
static lecnn_status run_once(lecnn_backend_kind be, int iters, double* avg_ms, int depthwise) {
    return run_once_c(be, iters, avg_ms, depthwise, 64);
}
static lecnn_status run_once_c(lecnn_backend_kind be, int iters, double* avg_ms, int depthwise, uint32_t cout_ch) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    uint32_t seed = 99; lecnn_tensor_fill_random(&g->slots[in], 0.1f, &seed);
    int64_t ws[4] = { (int64_t)cout_ch, depthwise ? 1 : 64, 3, 3 }, bs[4] = { (int64_t)cout_ch, 1, 1, 1 };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_F32, 4, ws);
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    lecnn_tensor_fill_random(&g->slots[wi], 0.01f, &seed);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = depthwise ? 64 : 1; nd.relu = 1;
    (void)cout_ch;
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
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (1x64x128x128 ->%u, 3x3 %s conv+relu)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", depthwise ? "depthwise" : "dense",
           lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx), cout_ch, depthwise ? "depthwise" : "dense");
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
#ifdef LECNN_WITH_VULKAN
#include "vk_backend_internal.h"
static uint16_t f32_to_f16(float f) {
    uint32_t x; memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFF) - 112;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u); /* inf/nan */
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
/* Cooperative-matrix FP16 GEMM prototype (internal Vulkan path):
 * verify small case vs CPU, then time large shapes -> TFLOPS. */
static void run_coop_gemm(void) {
    char name[160] = {0};
    vk_ctx* vk = vk_create_ctx(name, sizeof(name));
    if (!vk) { printf("coop GEMM: no Vulkan context\n"); return; }
    if (!vk_has_coop_matrix(vk)) { printf("coop GEMM: VK_KHR_cooperative_matrix pipeline unavailable\n"); vk_destroy_ctx(vk); return; }
    /* correctness: 128x128x64 (exercises tile128 kernel) */
    {
        const int M = 128, N = 128, K = 64;
        float *A = malloc((size_t)M * K * 4), *B = malloc((size_t)K * N * 4), *C = malloc((size_t)M * N * 4);
        uint16_t *Ah = malloc((size_t)M * K * 2), *Bh = malloc((size_t)K * N * 2);
        uint32_t seed = 5;
        for (int i = 0; i < M * K; i++) { A[i] = ((rand() / (float)RAND_MAX) - 0.5f) * 0.2f; Ah[i] = f32_to_f16(A[i]); }
        for (int i = 0; i < K * N; i++) { B[i] = ((rand() / (float)RAND_MAX) - 0.5f) * 0.2f; Bh[i] = f32_to_f16(B[i]); }
        (void)seed;
        vk_buffer* ba = vk_buffer_acquire(vk, (size_t)M * K * 2);
        vk_buffer* bb = vk_buffer_acquire(vk, (size_t)K * N * 2);
        vk_buffer* bc = vk_buffer_acquire(vk, (size_t)M * N * 4);
        vk_upload(vk, ba, Ah, (size_t)M * K * 2);
        vk_upload(vk, bb, Bh, (size_t)K * N * 2);
        lecnn_status st = vk_dispatch_gemm_coop_f16(vk, ba, bb, bc, M, N, K);
        if (st == LECNN_OK) {
            vk_download(vk, bc, C, (size_t)M * N * 4);
            double mx = 0; int bad = 0, first_i = -1, first_j = -1;
            for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
                double acc = 0; for (int k = 0; k < K; k++) acc += (double)A[i * K + k] * B[k * N + j];
                double d = fabs(acc - C[i * N + j]); if (d > mx) mx = d;
                if (d > 1e-3) { bad++; if (first_i < 0) { first_i = i; first_j = j; } }
            }
            printf("coop GEMM verify 128x128x64: max diff vs CPU = %g, bad=%d/%d first=(%d,%d)\n", mx, bad, M * N, first_i, first_j);
            for (int ii = 0; ii < M; ii += 16) {
                double acc = 0; for (int k = 0; k < K; k++) acc += (double)A[ii * K + k] * B[k * N + 0];
                printf("  row %2d col0: got %9.5f expect %9.5f\n", ii, C[ii * N + 0], acc);
            }
        } else printf("coop GEMM dispatch failed status %d\n", (int)st);
        free(A); free(B); free(C); free(Ah); free(Bh);
    }
    /* timing: 2048^3 and 1x1-conv shape M=64,N=16384,K=64 */
    const struct { uint32_t M, N, K; int iters; } shapes[] = {
        { 2048, 2048, 2048, 5 }, { 64, 16384, 64, 20 }, { 256, 16384, 256, 10 }
    };
    for (size_t s = 0; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        uint32_t M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
        vk_buffer* ba = vk_buffer_acquire(vk, (size_t)M * K * 2);
        vk_buffer* bb = vk_buffer_acquire(vk, (size_t)K * N * 2);
        vk_buffer* bc = vk_buffer_acquire(vk, (size_t)M * N * 4);
        if (!ba || !bb || !bc) { printf("coop GEMM alloc failed\n"); break; }
        /* single-shot uploads of patterned data */
        uint16_t* Ah = (uint16_t*)malloc((size_t)M * K * 2);
        uint16_t* Bh = (uint16_t*)malloc((size_t)K * N * 2);
        for (size_t i = 0; i < (size_t)M * K; i++) Ah[i] = f32_to_f16(0.01f);
        for (size_t i = 0; i < (size_t)K * N; i++) Bh[i] = f32_to_f16(0.01f);
        vk_upload(vk, ba, Ah, (size_t)M * K * 2);
        vk_upload(vk, bb, Bh, (size_t)K * N * 2);
        free(Ah); free(Bh);
        double tot = 0;
        for (int it = 0; it < shapes[s].iters; it++) {
            struct timespec ts0, ts1;
            timespec_get(&ts0, TIME_UTC);
            lecnn_status st = vk_dispatch_gemm_coop_f16(vk, ba, bb, bc, M, N, K);
            timespec_get(&ts1, TIME_UTC);
            if (st != LECNN_OK) { printf("coop GEMM bench dispatch failed\n"); break; }
            tot += (ts1.tv_sec - ts0.tv_sec) * 1e3 + (ts1.tv_nsec - ts0.tv_nsec) / 1e6;
        }
        double ms = tot / shapes[s].iters;
        printf("coop GEMM FP16 M=%u N=%u K=%u: %.3f ms  %.2f TFLOPS (naive 1-tile/wave kernel)\n",
               M, N, K, ms, 2.0 * M * N * K / ms / 1e9);
    }
    vk_destroy_ctx(vk);
}
#endif /* LECNN_WITH_VULKAN */

/* 1x1 conv 64->64 at 128x128: FP32 (tiled direct) vs FP16 (coop-matrix GEMM). */
static lecnn_status run_conv1x1(lecnn_backend_kind be, int fp16, int iters, double* avg_ms) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], fp16 ? LECNN_F16 : LECNN_F32, 4, ish);
    uint32_t seed = 99;
    if (!fp16) lecnn_tensor_fill_random(&g->slots[in], 0.1f, &seed);
    else {
        int64_t n = lecnn_tensor_numel(&g->slots[in]);
        uint16_t* h = (uint16_t*)g->slots[in].data;
        for (int64_t i = 0; i < n; i++) { seed = seed * 1664525u + 1013904223u; h[i] = lecnn_float_to_half(((float)((seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f) * 0.1f); }
    }
    g->input_slot = in;
    int64_t ws[4] = { 64, 64, 1, 1 };
    uint32_t wi = lecnn_graph_add_weight(g, fp16 ? LECNN_F16 : LECNN_F32, 4, ws);
    if (!fp16) lecnn_tensor_fill_random(&g->slots[wi], 0.02f, &seed);
    else {
        lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
        lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
        lecnn_tensor_fill_random(&wf, 0.02f, &seed);
        uint16_t* h = (uint16_t*)g->slots[wi].data;
        int64_t n = lecnn_tensor_numel(&wf);
        for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
        lecnn_tensor_release(&wf);
    }
    int64_t bs[4] = { 64, 1, 1, 1 };
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 0; nd.groups = 1; nd.relu = 1;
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
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (1x1 conv 64->64 @128x128)\n",
           be == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", fp16 ? "fp16" : "fp32",
           lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx));
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* FP16 3x3 conv 64->64 @128x128 via tiled-FP16 kernel (gpu time proves path). */
static lecnn_status run_f16_3x3_be(lecnn_backend_kind be, int iters, double* avg_ms) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_F16, 4, ish);
    uint32_t seed = 99;
    {
        int64_t n = lecnn_tensor_numel(&g->slots[in]);
        uint16_t* h = (uint16_t*)g->slots[in].data;
        for (int64_t i = 0; i < n; i++) { seed = seed * 1664525u + 1013904223u; h[i] = lecnn_float_to_half(((float)((seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f) * 0.1f); }
    }
    g->input_slot = in;
    int64_t ws[4] = { 64, 64, 3, 3 };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
    {
        lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
        lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
        lecnn_tensor_fill_random(&wf, 0.02f, &seed);
        uint16_t* h = (uint16_t*)g->slots[wi].data;
        int64_t n = lecnn_tensor_numel(&wf);
        for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
        lecnn_tensor_release(&wf);
    }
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
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (FP16 3x3 conv 64->64 @128x128)\n",
           "vulkan", "fp16-3x3", lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx));
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* INT4 weights x INT8 activations conv 64->64 @128x128 via coop GEMM (k=1 or 3). */
static lecnn_status run_int4_1x1_k(int iters, double* avg_ms, int ksize) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_I8, 4, ish);
    uint32_t seed = 99;
    {
        int64_t n = lecnn_tensor_numel(&g->slots[in]);
        int8_t* q = (int8_t*)g->slots[in].data;
        for (int64_t i = 0; i < n; i++) {
            seed = seed * 1664525u + 1013904223u;
            float v = ((float)((seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f) * 0.5f;
            long iv = lroundf(v / 0.01f);
            if (iv > 127) iv = 127; if (iv < -127) iv = -127;
            q[i] = (int8_t)iv;
        }
        g->slots[in].scales = (float*)malloc(sizeof(float));
        g->slots[in].scales[0] = 0.01f;
        g->slots[in].num_scales = 1;
        g->slots[in].flags |= LECNN_TENSOR_HAS_SCALES;
    }
    g->input_slot = in;
    int64_t ws[4] = { 64, 64, ksize, ksize };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_I4, 4, ws);
    {
        lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
        lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
        lecnn_tensor_fill_random(&wf, 0.08f, &seed);
        g->slots[wi].scales = (float*)malloc(64 * sizeof(float));
        lecnn_quantize_int4_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                        (uint8_t*)g->slots[wi].data, g->slots[wi].scales);
        g->slots[wi].num_scales = 64;
        g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
        lecnn_tensor_release(&wf);
    }
    int64_t bs[4] = { 64, 1, 1, 1 };
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = ksize / 2; nd.groups = 1; nd.relu = 1;
    lecnn_graph_add_node(g, &nd);
    g->output_slot = o;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    *avg_ms = iters ? tot / iters : 0;
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (INT4xINT8 %dx%d conv 64->64 @128x128)\n",
           "vulkan", ksize == 1 ? "int4i8" : "int4i8-3x3", lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx), ksize, ksize);
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* End-to-end FP16 ESPCN (720p -> 2880p): F32 input, F16 activations between
 * convs (executor converts), PixelShuffle out. Compare: torch FP16 ESPCN
 * measured 8.08 ms GPU-only (benchmarks/compare_pytorch.py). */
static uint32_t add_f16_weight(lecnn_graph* g, uint32_t cin, uint32_t cout, uint32_t k, uint32_t* seed) {
    int64_t ws[4] = { (int64_t)cout, (int64_t)cin, (int64_t)k, (int64_t)k };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
    lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
    lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
    float fan = sqrtf(2.0f / (float)(cin * k * k));
    lecnn_tensor_fill_random(&wf, fan, seed);
    uint16_t* h = (uint16_t*)g->slots[wi].data;
    int64_t n = lecnn_tensor_numel(&wf);
    for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
    lecnn_tensor_release(&wf);
    return wi;
}
static lecnn_status run_espcn_fp16(int64_t W, int64_t H, int iters) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 3, H, W };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++)
                g->slots[in].data[((c * H) + y) * W + x] = (float)(x % 256) / 255.0f * 0.5f + (float)(y % 256) / 255.0f * 0.25f;
    g->input_slot = in;
    uint32_t seed = 12345, cur = in;
    const struct { uint32_t cin, cout, k; int out_f16; } layers[3] = {
        { 3, 64, 5, 1 }, { 64, 32, 3, 1 }, { 32, 48, 3, 0 }
    };
    for (int li = 0; li < 3; li++) {
        uint32_t wi = add_f16_weight(g, layers[li].cin, layers[li].cout, layers[li].k, &seed);
        int64_t bs[4] = { (int64_t)layers[li].cout, 1, 1, 1 };
        uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
        uint32_t o = lecnn_graph_add_slot(g);
        if (layers[li].out_f16) g->slots[o].dtype = LECNN_F16;
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = cur;
        nd.weight = wi; nd.bias = bi; nd.output = o;
        nd.stride_h = nd.stride_w = 1;
        nd.pad_h = nd.pad_w = (int32_t)(layers[li].k / 2);
        nd.groups = 1; nd.relu = li < 2 ? 1 : 0;
        lecnn_graph_add_node(g, &nd);
        cur = o;
    }
    {
        uint32_t o = lecnn_graph_add_slot(g);
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
        nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = 4;
        lecnn_graph_add_node(g, &nd);
        cur = o;
    }
    g->output_slot = cur;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    printf("espcn-fp16 %lldx%lld->%lldx%lld: avg %.2f ms/iter (wall) gpu=%.2f ms\n",
           (long long)W, (long long)H, (long long)W * 4, (long long)H * 4,
           iters ? tot / iters : 0, lecnn_context_last_gpu_ms(ctx));
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* ESRGAN (C=32, blocks=4, scale4) at 720p: F32 graph vs FP16-converted weights. */
static lecnn_status run_esrgan(int64_t W, int64_t H, int iters, int fp16) {
    lecnn_graph* g = NULL;
    if (lecnn_model_build_esrgan(&g, 4, 32, 4, 42) != LECNN_OK) return LECNN_ERR_INVALID_MODEL;
    if (fp16) { /* convert weight slots F32 -> packed F16 in place */
        for (uint32_t s = 0; s < g->slot_count; s++) {
            lecnn_tensor* t = &g->slots[s];
            if (!(t->flags & LECNN_TENSOR_WEIGHT) || t->dims != 4 || t->shape[0] < 2) continue;
            if (t->shape[2] == 1 && t->shape[3] == 1 && t->shape[1] == 1) continue; /* bias */
            int64_t n = lecnn_tensor_numel(t);
            float* old = t->data;
            uint16_t* h = (uint16_t*)malloc((size_t)n * 2);
            for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(old[i]);
            free(old);
            t->data = (float*)h;
            t->dtype = LECNN_F16;
            t->size_bytes = (size_t)n * 2;
        }
    }
    lecnn_tensor* in = &g->slots[g->input_slot];
    int64_t ish[4] = { 1, 3, H, W };
    lecnn_tensor_resize(in, 4, ish);
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++)
                in->data[((c * H) + y) * W + x] = (float)(x % 256) / 255.0f * 0.5f + (float)(y % 256) / 255.0f * 0.25f;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) { printf("esrgan execute failed status=%d at iter %d\n", (int)st, i); break; }
        tot += lecnn_context_last_execute_ms(ctx);
    }
    printf("esrgan-%s C=32 blocks=4 %lldx%lld->%lldx%lld: avg %.2f ms/iter (wall) gpu=%.2f ms\n",
           fp16 ? "fp16" : "fp32", (long long)W, (long long)H, (long long)W * 4, (long long)H * 4,
           iters ? tot / iters : 0, lecnn_context_last_gpu_ms(ctx));
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return st;
}
/* INT8 weights x INT8 activations 3x3 conv 64->64 @128x128 via coop GEMM. */
static lecnn_status run_int8_3x3(int iters, double* avg_ms) {
    lecnn_graph* g = lecnn_graph_create();
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 64, 128, 128 };
    lecnn_tensor_create(&g->slots[in], LECNN_I8, 4, ish);
    uint32_t seed = 99;
    {
        int64_t n = lecnn_tensor_numel(&g->slots[in]);
        int8_t* q = (int8_t*)g->slots[in].data;
        for (int64_t i = 0; i < n; i++) {
            seed = seed * 1664525u + 1013904223u;
            float v = ((float)((seed >> 8) & 0xFFFFFFu) / 16777216.0f * 2.0f - 1.0f) * 0.5f;
            long iv = lroundf(v / 0.01f);
            if (iv > 127) iv = 127; if (iv < -127) iv = -127;
            q[i] = (int8_t)iv;
        }
        g->slots[in].scales = (float*)malloc(sizeof(float));
        g->slots[in].scales[0] = 0.01f;
        g->slots[in].num_scales = 1;
        g->slots[in].flags |= LECNN_TENSOR_HAS_SCALES;
    }
    g->input_slot = in;
    int64_t ws[4] = { 64, 64, 3, 3 };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_I8, 4, ws);
    {
        lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
        lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
        lecnn_tensor_fill_random(&wf, 0.08f, &seed);
        g->slots[wi].scales = (float*)malloc(64 * sizeof(float));
        lecnn_quantize_int8_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                        (int8_t*)g->slots[wi].data, g->slots[wi].scales);
        g->slots[wi].num_scales = 64;
        g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
        lecnn_tensor_release(&wf);
    }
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
    lecnn_status st = lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
    if (st) { lecnn_graph_destroy(g); return st; }
    double tot = 0;
    for (int i = 0; i < iters; i++) {
        st = lecnn_graph_execute(ctx, g);
        if (st) break;
        tot += lecnn_context_last_execute_ms(ctx);
    }
    *avg_ms = iters ? tot / iters : 0;
    printf("%-8s %-9s device=%-38s avg %.3f ms/iter (wall) gpu=%.3f ms (INT8xINT8 3x3 conv 64->64 @128x128)\n",
           "vulkan", "int8i8", lecnn_context_device_name(ctx), *avg_ms, lecnn_context_last_gpu_ms(ctx));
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
    printf("-- dense 128ch (SGEMM128 tile) --\n");
    if (run_once_c(LECNN_BACKEND_VULKAN, iters, &b, 0, 128) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- depthwise --\n");
    if (run_once(LECNN_BACKEND_CPU, iters, &a, 1) == LECNN_OK) {}
    if (run_once(LECNN_BACKEND_VULKAN, iters, &b, 1) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- INT4 weight-only --\n");
    if (run_int4(LECNN_BACKEND_CPU, iters, &a) == LECNN_OK) {}
    if (run_int4(LECNN_BACKEND_VULKAN, iters, &b) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- residual chain (batched dispatch) --\n");
    if (run_chain(LECNN_BACKEND_VULKAN, iters, &b) != LECNN_OK) printf("Vulkan unavailable on this machine.\n");
    printf("-- 1x1 conv FP32 vs FP16 (coop GEMM) --\n");
    if (run_conv1x1(LECNN_BACKEND_VULKAN, 0, iters, &b) != LECNN_OK) printf("Vulkan unavailable.\n");
    if (run_conv1x1(LECNN_BACKEND_VULKAN, 1, iters, &b) != LECNN_OK) printf("Vulkan unavailable.\n");
    if (run_f16_3x3_be(LECNN_BACKEND_VULKAN, iters, &b) != LECNN_OK) printf("Vulkan unavailable.\n");
    if (run_int4_1x1_k(iters, &b, 1) != LECNN_OK) printf("Vulkan unavailable.\n");
    if (run_int4_1x1_k(iters, &b, 3) != LECNN_OK) printf("Vulkan unavailable.\n");
    if (run_int8_3x3(iters, &b) != LECNN_OK) printf("Vulkan unavailable.\n");
    printf("-- ESRGAN end-to-end --\n");
    if (run_esrgan(1280, 720, 2, 0) != LECNN_OK) printf("ESRGAN FP32 unavailable.\n");
    if (run_esrgan(1280, 720, 2, 1) != LECNN_OK) printf("ESRGAN FP16 unavailable.\n");
    printf("-- ESPCN end-to-end FP16 --\n");
    if (run_espcn_fp16(1280, 720, iters > 3 ? 3 : iters) != LECNN_OK) printf("Vulkan unavailable.\n");
#ifdef LECNN_WITH_VULKAN
    printf("-- cooperative-matrix FP16 GEMM (prototype) --\n");
    run_coop_gemm();
#endif
    return 0;
}
