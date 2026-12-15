#include "lecnn/lecnn.h"
#include <math.h>
#include <stdio.h>
static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); fails++; } else printf("ok: %s\n", msg); } while (0)

static double maxdiff(const lecnn_tensor* a, const lecnn_tensor* b) {
    int64_t n = lecnn_tensor_numel(a); double m = 0;
    for (int64_t i = 0; i < n; i++) { double d = fabs((double)a->data[i] - b->data[i]); if (d > m) m = d; }
    return m;
}
static void fill_input(lecnn_graph* g, int64_t h, int64_t w) {
    lecnn_tensor* in = &g->slots[g->input_slot];
    int64_t s[4] = { 1, 3, h, w };
    lecnn_tensor_resize(in, 4, s);
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < h; y++)
            for (int64_t x = 0; x < w; x++)
                in->data[((c * h) + y) * w + x] = (float)((x + y * 2 + c * 7) % 13) / 13.0f - 0.5f;
}
static lecnn_status run_espcn(lecnn_backend_kind backend, lecnn_graph** gout, int64_t h, int64_t w) {
    lecnn_graph* g = NULL;
    lecnn_status st = lecnn_model_build_espcn(&g, 2, 8, 16, 42);
    if (st) return st;
    fill_input(g, h, w);
    lecnn_context* ctx = NULL;
    st = lecnn_context_create(&ctx, backend);
    if (st) { lecnn_graph_destroy(g); return st; }
    st = lecnn_graph_execute(ctx, g);
    printf("  backend=%s device=%s time=%.3f ms\n", backend == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu",
           lecnn_context_device_name(ctx), lecnn_context_last_execute_ms(ctx));
    lecnn_context_destroy(ctx);
    *gout = g;
    return st;
}
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    /* 1. ESPCN CPU golden */
    lecnn_graph *gc = NULL, *gv = NULL;
    CHECK(run_espcn(LECNN_BACKEND_CPU, &gc, 16, 16) == LECNN_OK, "ESPCN CPU runs");
    if (gc) {
        lecnn_tensor* o = &gc->slots[gc->output_slot];
        CHECK(o->shape[1] == 3 && o->shape[2] == 32 && o->shape[3] == 32, "ESPCN output shape 1x3x32x32");
    }
    /* 2. Vulkan vs CPU (skip if no device) */
    lecnn_status vks = run_espcn(LECNN_BACKEND_VULKAN, &gv, 16, 16);
    if (vks == LECNN_OK && gc && gv) {
        double d = maxdiff(&gc->slots[gc->output_slot], &gv->slots[gv->output_slot]);
        printf("  CPU-vs-Vulkan max diff = %g\n", d);
        CHECK(d < 1e-4, "Vulkan ESPCN matches CPU reference (<1e-4)");
    } else {
        printf("SKIP: Vulkan backend unavailable (status %d)\n", (int)vks);
    }
    /* 3. Serialization round-trip */
    if (gc) {
        CHECK(lecnn_model_save(gc, "test_espcn.lecnn") == LECNN_OK, "model save");
        lecnn_graph* gl = NULL;
        CHECK(lecnn_model_load(&gl, "test_espcn.lecnn") == LECNN_OK, "model load");
        if (gl) {
            fill_input(gl, 16, 16);
            lecnn_context* ctx = NULL; lecnn_context_create(&ctx, LECNN_BACKEND_CPU);
            CHECK(lecnn_graph_execute(ctx, gl) == LECNN_OK, "loaded model executes");
            double d = maxdiff(&gc->slots[gc->output_slot], &gl->slots[gl->output_slot]);
            CHECK(d < 1e-6, "round-trip output identical");
            lecnn_context_destroy(ctx); lecnn_graph_destroy(gl);
        }
        remove("test_espcn.lecnn");
    }
    /* 4. INT8 per-channel quantization error bound */
    {
        uint32_t seed = 7; lecnn_tensor t; int64_t s[4] = { 16, 8, 3, 3 };
        lecnn_tensor_create(&t, LECNN_F32, 4, s); lecnn_tensor_fill_random(&t, 0.1f, &seed);
        double err = lecnn_quantize_roundtrip_max_error(t.data, lecnn_tensor_numel(&t), 16);
        printf("  INT8 round-trip max err = %g (max|w|<=0.1, bound ~0.1/127)\n", err);
        CHECK(err > 0 && err < 0.001, "INT8 per-channel quantization sane");
        lecnn_tensor_release(&t);
    }
    /* 5. AdamW reduces a quadratic loss */
    {
        float p = 0.0f; lecnn_adamw* o = lecnn_adamw_create(1, 0.05f, 0.9f, 0.999f, 1e-8f, 0.0f);
        for (int i = 0; i < 200; i++) { float g = 2.0f * (p - 3.0f); lecnn_adamw_step(o, &p, &g); }
        printf("  AdamW fitted p=%f (target 3)\n", p);
        CHECK(fabsf(p - 3.0f) < 0.05f, "AdamW converges");
        lecnn_adamw_destroy(o);
    }
    /* 6. Backward: pixelshuffle inverse + conv gradcheck (finite diff) */
    {
        float in[16]; for (int i = 0; i < 16; i++) in[i] = (float)(i + 1);
        float back[16];
        /* in = [1,4,2,2] --PixelShuffle r=2--> [1,1,4,4]; backward must invert */
        lecnn_tensor ti, to; int64_t s[4] = {1,4,2,2};
        lecnn_tensor_create(&ti, LECNN_F32, 4, s); memcpy(ti.data, in, sizeof(in));
        lecnn_tensor_create(&to, LECNN_F32, 4, (int64_t[]){1,1,1,1});
        lecnn_cpu_pixelshuffle(&ti, &to, 2);
        lecnn_backward_pixelshuffle(to.data, 1, 1, 4, 4, 2, back);
        CHECK(memcmp(in, back, sizeof(in)) == 0, "PixelShuffle backward inverts forward");
        lecnn_tensor_release(&ti); lecnn_tensor_release(&to);
    }
    {
        /* scalar conv gradcheck: L = sum(conv(x,w)) ; dL/dw via backward vs finite diff */
        lecnn_tensor x, w, b, y, gw;
        memset(&x,0,sizeof(x)); memset(&w,0,sizeof(w)); memset(&b,0,sizeof(b)); memset(&y,0,sizeof(y)); memset(&gw,0,sizeof(gw));
        lecnn_tensor_create(&x, LECNN_F32, 4, (int64_t[]){1,1,3,3});
        lecnn_tensor_create(&w, LECNN_F32, 4, (int64_t[]){1,1,2,2});
        lecnn_tensor_create(&b, LECNN_F32, 4, (int64_t[]){1,1,1,1});
        lecnn_tensor_create(&y, LECNN_F32, 4, (int64_t[]){1,1,1,1});
        for (int i = 0; i < 9; i++) x.data[i] = 0.1f * (i + 1);
        for (int i = 0; i < 4; i++) w.data[i] = 0.2f * (i - 1);
        lecnn_cpu_conv2d(&x, &w, &b, &y, 1, 1, 0, 0, 1, 0);
        lecnn_tensor gout = y; /* grad_out = 1 everywhere (sum loss) */
        lecnn_tensor_fill(&gout, 1.0f); /* y is 1x1x2x2 after real conv; fill its actual numel */
        lecnn_backward_conv2d(&x, &w, &y, NULL, &gw, NULL, 1, 1, 0, 0, 1);
        float orig = w.data[1]; float eps = 1e-3f; double num;
        w.data[1] = orig + eps; lecnn_tensor yo; memset(&yo,0,sizeof(yo)); lecnn_tensor_create(&yo, LECNN_F32, 4, (int64_t[]){1,1,1,1});
        lecnn_cpu_conv2d(&x, &w, &b, &yo, 1, 1, 0, 0, 1, 0); double lp = 0; for (int i = 0; i < lecnn_tensor_numel(&yo); i++) lp += yo.data[i];
        w.data[1] = orig - eps; lecnn_cpu_conv2d(&x, &w, &b, &yo, 1, 1, 0, 0, 1, 0); double lm = 0; for (int i = 0; i < lecnn_tensor_numel(&yo); i++) lm += yo.data[i];
        w.data[1] = orig; num = (lp - lm) / (2 * eps);
        printf("  conv gradcheck analytic=%f numeric=%f\n", gw.data[1], num);
        CHECK(fabs(gw.data[1] - num) < 1e-3, "Conv backward weight grad matches finite diff");
        lecnn_tensor_release(&x); lecnn_tensor_release(&w); lecnn_tensor_release(&b); lecnn_tensor_release(&y); lecnn_tensor_release(&gw); lecnn_tensor_release(&yo);
    }
    /* 7. Depthwise (grouped) conv + pointwise + PixelShuffle: CPU vs Vulkan */
    {
        lecnn_graph* dc = NULL; lecnn_graph* dv = NULL;
        /* build twice with same seed/input via lambda-like block */
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 12, 12};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 5; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t cur, seed = 11;
            lecnn_graph_add_conv(g, in, 8, 8, 3, 8, 1, &seed, &cur);       /* depthwise */
            lecnn_graph_add_conv(g, cur, 8, 16, 1, 1, 1, &seed, &cur);     /* pointwise */
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
            nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = 2;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: depthwise Vulkan unavailable\n"); lecnn_graph_destroy(g); dv = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "depthwise graph CPU runs" : "depthwise graph Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) dc = g; else dv = g;
        }
        if (dc && dv) {
            double d = maxdiff(&dc->slots[dc->output_slot], &dv->slots[dv->output_slot]);
            printf("  depthwise CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan depthwise conv matches CPU (<1e-4)");
        }
        if (dc) lecnn_graph_destroy(dc);
        if (dv) lecnn_graph_destroy(dv);
    }
    /* 8. Residual SR (EDSR-lite): CPU vs Vulkan */
    {
        lecnn_graph* rc = NULL; lecnn_graph* rv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = NULL;
            lecnn_model_build_residual_sr(&g, 2, 16, 2, 42);
            fill_input(g, 16, 16);
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: residual Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "residual SR CPU runs" : "residual SR Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) rc = g; else rv = g;
        }
        if (rc && rv) {
            double d = maxdiff(&rc->slots[rc->output_slot], &rv->slots[rv->output_slot]);
            printf("  residual CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan residual SR matches CPU (<1e-4)");
        }
        if (rc) lecnn_graph_destroy(rc);
        if (rv) lecnn_graph_destroy(rv);
    }
    /* 9. Mul + Clamp graph: CPU vs Vulkan */
    {
        lecnn_graph* mc = NULL; lecnn_graph* mv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 4, 8, 8};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 3; lecnn_tensor_fill_random(&g->slots[in], 0.8f, &sd);
            g->input_slot = in;
            uint32_t cur, seed = 21;
            lecnn_graph_add_conv(g, in, 4, 4, 3, 1, 0, &seed, &cur);
            /* clamp(cur, -0.25, 0.25) -> cslot */
            uint32_t cslot = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CLAMP; nd.input_count = 1; nd.inputs[0] = cur;
            nd.weight = nd.bias = UINT32_MAX; nd.output = cslot; nd.alpha = -0.25f; nd.beta = 0.25f;
            lecnn_graph_add_node(g, &nd);
            /* mul(cslot, in) -> output (gating-style) */
            uint32_t o = lecnn_graph_add_slot(g);
            memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_MUL; nd.input_count = 2; nd.inputs[0] = cslot; nd.inputs[1] = in;
            nd.weight = nd.bias = UINT32_MAX; nd.output = o;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: mul/clamp Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "mul+clamp graph CPU runs" : "mul+clamp graph Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) mc = g; else mv = g;
        }
        if (mc && mv) {
            double d = maxdiff(&mc->slots[mc->output_slot], &mv->slots[mv->output_slot]);
            printf("  mul+clamp CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan mul+clamp matches CPU (<1e-4)");
        }
        if (mc) lecnn_graph_destroy(mc);
        if (mv) lecnn_graph_destroy(mv);
    }
    /* 10. INT4 weight-only conv: quantization error bound + CPU vs Vulkan */
    {
        uint32_t seed = 31;
        lecnn_tensor wf; int64_t ws[4] = {16, 8, 3, 3};
        lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
        lecnn_tensor_fill_random(&wf, 0.08f, &seed);
        double err4 = lecnn_quantize_int4_roundtrip_max_error(wf.data, lecnn_tensor_numel(&wf), 16);
        printf("  INT4 round-trip max err = %g (max|w|<=0.08, bound ~0.08/7)\n", err4);
        CHECK(err4 > 0 && err4 < 0.012, "INT4 per-channel quantization sane");
        /* packed weights + scales */
        int64_t wn = lecnn_tensor_numel(&wf);
        uint8_t* packed = (uint8_t*)malloc((size_t)((wn + 1) / 2));
        float* scales = (float*)malloc(16 * sizeof(float));
        lecnn_quantize_int4_per_channel(wf.data, wn, 16, packed, scales);
        float* deq = (float*)malloc((size_t)wn * sizeof(float));
        lecnn_dequantize_int4_per_channel(packed, wn, 16, scales, deq);

        lecnn_graph* ic = NULL; lecnn_graph* iv = NULL; lecnn_graph* if32 = NULL;
        for (int pass = 0; pass < 3; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 17; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t wi;
            if (pass == 2) { /* FP32 reference with dequantized weights */
                wi = lecnn_graph_add_weight(g, LECNN_F32, 4, ws);
                memcpy(g->slots[wi].data, deq, (size_t)wn * 4);
            } else {
                wi = lecnn_graph_add_weight(g, LECNN_I4, 4, ws);
                free(g->slots[wi].data);
                g->slots[wi].data = (float*)malloc((size_t)((wn + 1) / 2));
                memcpy(g->slots[wi].data, packed, (size_t)((wn + 1) / 2));
                g->slots[wi].scales = (float*)malloc(16 * sizeof(float));
                memcpy(g->slots[wi].scales, scales, 16 * sizeof(float));
                g->slots[wi].num_scales = 16;
                g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
            }
            int64_t bs[4] = {16, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = (pass == 1) ? LECNN_BACKEND_VULKAN : LECNN_BACKEND_CPU;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: INT4 Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "INT4 conv CPU runs" : (pass == 1 ? "INT4 conv Vulkan runs" : "INT4 FP32-ref runs"));
            lecnn_context_destroy(ctx);
            if (pass == 0) ic = g; else if (pass == 1) iv = g; else if32 = g;
        }
        if (ic && iv) {
            double d = maxdiff(&ic->slots[ic->output_slot], &iv->slots[iv->output_slot]);
            printf("  INT4 CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan INT4 conv matches CPU dequant reference (<1e-4)");
        }
        if (iv && if32) {
            double d = maxdiff(&iv->slots[iv->output_slot], &if32->slots[if32->output_slot]);
            printf("  INT4 vs FP32(dequant) max diff = %g\n", d);
            CHECK(d < 1e-4, "INT4 Vulkan == FP32 conv on dequantized weights");
        }
        free(packed); free(scales); free(deq);
        lecnn_tensor_release(&wf);
        if (ic) lecnn_graph_destroy(ic);
        if (iv) lecnn_graph_destroy(iv);
        if (if32) lecnn_graph_destroy(if32);
    }
    /* 11. FP16 1x1 conv via cooperative-matrix GEMM: CPU oracle vs Vulkan */
    {
        lecnn_graph* fc = NULL; lecnn_graph* fv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 8, 8};
            lecnn_tensor_create(&g->slots[in], LECNN_F16, 4, ish);
            uint32_t sd = 19;
            {   /* fill packed f16 from f32 random */
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                uint16_t* h = (uint16_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    h[i] = lecnn_float_to_half((u * 2.0f - 1.0f) * 0.3f);
                }
            }
            g->input_slot = in;
            int64_t ws[4] = {32, 64, 1, 1};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 23; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                float* fd = wf.data;
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(fd[i]);
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {32, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);   /* dtype F32 (GEMM output) */
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 0; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: FP16 Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "FP16 1x1 conv CPU runs" : "FP16 1x1 conv Vulkan (coop GEMM) runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) fc = g; else fv = g;
        }
        if (fc && fv) {
            double d = maxdiff(&fc->slots[fc->output_slot], &fv->slots[fv->output_slot]);
            printf("  FP16 coop-GEMM CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-3, "Vulkan FP16 coop GEMM matches CPU oracle (<1e-3)");
        }
        if (fc) lecnn_graph_destroy(fc);
        if (fv) lecnn_graph_destroy(fv);
    }
    /* 12. FP16 3x3 conv (tiled FP16 kernel): CPU oracle vs Vulkan */
    {
        lecnn_graph* fc = NULL; lecnn_graph* fv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 16, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F16, 4, ish);
            uint32_t sd = 29;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                uint16_t* h = (uint16_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    h[i] = lecnn_float_to_half((u * 2.0f - 1.0f) * 0.3f);
                }
            }
            g->input_slot = in;
            int64_t ws[4] = {32, 16, 3, 3};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 37; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {32, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: FP16 3x3 Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "FP16 3x3 conv CPU runs" : "FP16 3x3 conv Vulkan (tiled) runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) fc = g; else fv = g;
        }
        if (fc && fv) {
            double d = maxdiff(&fc->slots[fc->output_slot], &fv->slots[fv->output_slot]);
            printf("  FP16 3x3 tiled CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-3, "Vulkan FP16 3x3 tiled conv matches CPU oracle (<1e-3)");
        }
        if (fc) lecnn_graph_destroy(fc);
        if (fv) lecnn_graph_destroy(fv);
    }
    /* 13. INT4 weights x INT8 activations coop-matrix GEMM (1x1): CPU vs Vulkan */
    {
        lecnn_graph* ic2 = NULL; lecnn_graph* iv2 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_I8, 4, ish);
            uint32_t sd = 41;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                int8_t* q = (int8_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    float v = (u * 2.0f - 1.0f) * 0.5f;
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
            int64_t ws[4] = {64, 64, 1, 1};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_I4, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 43; lecnn_tensor_fill_random(&wf, 0.08f, &s2);
                g->slots[wi].scales = (float*)malloc(64 * sizeof(float));
                lecnn_quantize_int4_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                                (uint8_t*)g->slots[wi].data, g->slots[wi].scales);
                g->slots[wi].num_scales = 64;
                g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {64, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 0; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: INT4 coop Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "INT4xINT8 CPU runs" : "INT4xINT8 Vulkan coop GEMM runs");
            if (pass == 1) printf("  (gpu=%.3f ms)\n", lecnn_context_last_gpu_ms(ctx));
            lecnn_context_destroy(ctx);
            if (pass == 0) ic2 = g; else iv2 = g;
        }
        if (ic2 && iv2) {
            double d = maxdiff(&ic2->slots[ic2->output_slot], &iv2->slots[iv2->output_slot]);
            printf("  INT4xINT8 coop CPU-vs-Vulkan max diff = %g\n", d);
            {
                lecnn_tensor* co = &ic2->slots[ic2->output_slot];
                lecnn_tensor* vo = &iv2->slots[iv2->output_slot];
                int shown = 0;
                for (int64_t i = 0; i < lecnn_tensor_numel(co) && shown < 8; i++) {
                    double dd = fabs((double)co->data[i] - vo->data[i]);
                    if (dd > 2e-3) { printf("    idx %lld (oc=%lld px=%lld): cpu=%.5f vk=%.5f\n",
                        (long long)i, (long long)(i / 256), (long long)(i % 256), co->data[i], vo->data[i]); shown++; }
                }
                printf("    sample oc0px0: cpu=%.5f vk=%.5f | oc63px255: cpu=%.5f vk=%.5f\n",
                       co->data[0], vo->data[0], co->data[64 * 256 - 1], vo->data[64 * 256 - 1]);
                for (int probe_oc = 1; probe_oc <= 3; probe_oc++) {
                    float target = vo->data[probe_oc * 256];
                    int best = -1; double bd = 1e30;
                    for (int64_t i = 0; i < lecnn_tensor_numel(co); i++) {
                        double dd = fabs((double)co->data[i] - target);
                        if (dd < bd) { bd = dd; best = (int)i; }
                    }
                    printf("    vk oc%dpx0=%.5f matches cpu idx %d (oc=%d px=%d) diff=%g\n",
                           probe_oc, target, best, best / 256, best % 256, bd);
                }
            }
            CHECK(d < 2e-3, "Vulkan INT4xINT8 coop GEMM matches CPU oracle (<2e-3)");
        }
        if (ic2) lecnn_graph_destroy(ic2);
        if (iv2) lecnn_graph_destroy(iv2);
    }
    /* 14. FP16 3x3 implicit GEMM (64ch): CPU oracle vs Vulkan */
    {
        lecnn_graph* fc = NULL; lecnn_graph* fv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F16, 4, ish);
            uint32_t sd = 53;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                uint16_t* h = (uint16_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    h[i] = lecnn_float_to_half((u * 2.0f - 1.0f) * 0.3f);
                }
            }
            g->input_slot = in;
            int64_t ws[4] = {64, 64, 3, 3};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 59; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {64, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: FP16 implicit GEMM Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "FP16 implicit-GEMM CPU runs" : "FP16 implicit-GEMM Vulkan runs");
            if (pass == 1) printf("  (gpu=%.3f ms)\n", lecnn_context_last_gpu_ms(ctx));
            lecnn_context_destroy(ctx);
            if (pass == 0) fc = g; else fv = g;
        }
        if (fc && fv) {
            double d = maxdiff(&fc->slots[fc->output_slot], &fv->slots[fv->output_slot]);
            printf("  FP16 implicit-GEMM CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-3, "Vulkan FP16 implicit GEMM matches CPU oracle (<1e-3)");
        }
        if (fc) lecnn_graph_destroy(fc);
        if (fv) lecnn_graph_destroy(fv);
    }
    /* 15. INT4xINT8 implicit GEMM 3x3: CPU oracle vs Vulkan */
    {
        lecnn_graph* ic3 = NULL; lecnn_graph* iv3 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_I8, 4, ish);
            uint32_t sd = 61;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                int8_t* q = (int8_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    float v = (u * 2.0f - 1.0f) * 0.5f;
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
            int64_t ws[4] = {64, 64, 3, 3};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_I4, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 67; lecnn_tensor_fill_random(&wf, 0.08f, &s2);
                g->slots[wi].scales = (float*)malloc(64 * sizeof(float));
                lecnn_quantize_int4_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                                (uint8_t*)g->slots[wi].data, g->slots[wi].scales);
                g->slots[wi].num_scales = 64;
                g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {64, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: INT4 implicit Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "INT4 implicit CPU runs" : "INT4 implicit Vulkan runs");
            if (pass == 1) printf("  (gpu=%.3f ms)\n", lecnn_context_last_gpu_ms(ctx));
            lecnn_context_destroy(ctx);
            if (pass == 0) ic3 = g; else iv3 = g;
        }
        if (ic3 && iv3) {
            double d = maxdiff(&ic3->slots[ic3->output_slot], &iv3->slots[iv3->output_slot]);
            printf("  INT4 implicit CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 2e-3, "Vulkan INT4 implicit GEMM matches CPU oracle (<2e-3)");
        }
        if (ic3) lecnn_graph_destroy(ic3);
        if (iv3) lecnn_graph_destroy(iv3);
    }
    /* 16. FP16 chaining: F32 in -> FP16 conv (out F16) -> FP16 1x1 conv (out F32) */
    {
        lecnn_graph* fc = NULL; lecnn_graph* fv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 71; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t cur = in;
            /* conv1: 3x3 F16 weights, F16 output slot */
            {
                int64_t ws[4] = {64, 64, 3, 3};
                uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 73; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
                lecnn_tensor_release(&wf);
                int64_t bs[4] = {64, 1, 1, 1};
                uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
                uint32_t o = lecnn_graph_add_slot(g);
                g->slots[o].dtype = LECNN_F16;
                lecnn_node nd; memset(&nd, 0, sizeof(nd));
                nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = cur;
                nd.weight = wi; nd.bias = bi; nd.output = o;
                nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
                lecnn_graph_add_node(g, &nd);
                cur = o;
            }
            /* conv2: 1x1 F16 weights, F32 output */
            {
                int64_t ws[4] = {64, 64, 1, 1};
                uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 79; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
                lecnn_tensor_release(&wf);
                int64_t bs[4] = {64, 1, 1, 1};
                uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
                uint32_t o = lecnn_graph_add_slot(g);
                lecnn_node nd; memset(&nd, 0, sizeof(nd));
                nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = cur;
                nd.weight = wi; nd.bias = bi; nd.output = o;
                nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 0; nd.groups = 1; nd.relu = 1;
                lecnn_graph_add_node(g, &nd);
                cur = o;
            }
            g->output_slot = cur;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: FP16 chain Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "FP16 chain CPU runs" : "FP16 chain Vulkan runs");
            if (pass == 1) printf("  (gpu=%.3f ms)\n", lecnn_context_last_gpu_ms(ctx));
            lecnn_context_destroy(ctx);
            if (pass == 0) fc = g; else fv = g;
        }
        if (fc && fv) {
            double d = maxdiff(&fc->slots[fc->output_slot], &fv->slots[fv->output_slot]);
            printf("  FP16 chain CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-2, "Vulkan FP16 chain matches CPU oracle (<1e-2)");
        }
        if (fc) lecnn_graph_destroy(fc);
        if (fv) lecnn_graph_destroy(fv);
    }
    /* 17. Concat (channel) of two branches: CPU vs Vulkan */
    {
        lecnn_graph* cc = NULL; lecnn_graph* cv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 83; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t seed = 89, ca, cb, cat;
            lecnn_graph_add_conv(g, in, 8, 16, 3, 1, 1, &seed, &ca);
            lecnn_graph_add_conv(g, in, 8, 8, 3, 1, 0, &seed, &cb);
            lecnn_graph_add_concat(g, ca, cb, &cat);
            g->output_slot = cat;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: concat Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "concat CPU runs" : "concat Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) cc = g; else cv = g;
        }
        if (cc && cv) {
            lecnn_tensor* co = &cc->slots[cc->output_slot];
            CHECK(co->shape[1] == 24 && co->shape[2] == 16, "concat output shape 1x24x16x16");
            double d = maxdiff(co, &cv->slots[cv->output_slot]);
            printf("  concat CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan concat matches CPU (<1e-4)");
        }
        if (cc) lecnn_graph_destroy(cc);
        if (cv) lecnn_graph_destroy(cv);
    }
    /* 18. Training loop: tiny ESPCN learns x2 nearest upscaling (loss must drop) */
    {
        lecnn_graph* g = NULL;
        lecnn_model_build_espcn(&g, 2, 16, 8, 42);
        lecnn_tensor* in = &g->slots[g->input_slot];
        int64_t ish[4] = {1, 3, 8, 8};
        lecnn_tensor_resize(in, 4, ish);
        uint32_t sd = 97; lecnn_tensor_fill_random(in, 0.5f, &sd);
        /* target: nearest-neighbour x2 of input */
        lecnn_tensor tgt; memset(&tgt, 0, sizeof(tgt));
        lecnn_tensor_create(&tgt, LECNN_F32, 4, (int64_t[]){1, 3, 16, 16});
        for (int64_t c = 0; c < 3; c++)
            for (int64_t y = 0; y < 16; y++)
                for (int64_t x = 0; x < 16; x++)
                    tgt.data[((c * 16) + y) * 16 + x] = in->data[((c * 8) + y / 2) * 8 + x / 2];
        lecnn_trainer* tr = lecnn_trainer_create(g, 0.01f, 0.0f);
        CHECK(tr != NULL, "trainer created");
        lecnn_context* ctx = NULL;
        lecnn_context_create(&ctx, LECNN_BACKEND_CPU);
        float first = -1, last = -1;
        for (int step = 0; step < 300; step++) {
            float loss = lecnn_trainer_step(tr, ctx, &tgt);
            if (step == 0) first = loss;
            last = loss;
        }
        printf("  training loss: first=%.5f last=%.5f\n", first, last);
        CHECK(first > 0 && last > 0 && last < 0.6f * first, "ESPCN training loss decreases >40% in 300 steps");
        lecnn_context_destroy(ctx);
        lecnn_trainer_destroy(tr);
        lecnn_tensor_release(&tgt);
        lecnn_graph_destroy(g);
    }
    /* 19. Mixed-precision training: FP16 compute weights (Vulkan fwd) + FP32 master */
    {
        lecnn_graph* g = lecnn_graph_create();
        uint32_t in = lecnn_graph_add_slot(g);
        int64_t ish[4] = {1, 3, 16, 16};
        lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
        uint32_t sd = 101; lecnn_tensor_fill_random(&g->slots[in], 0.5f, &sd);
        g->input_slot = in;
        uint32_t cur = in, seed = 103;
        const struct { uint32_t cin, cout, k, relu; } ls[2] = { {3, 16, 3, 1}, {16, 12, 3, 0} };
        for (int li = 0; li < 2; li++) {
            int64_t ws[4] = { (int64_t)ls[li].cout, (int64_t)ls[li].cin, (int64_t)ls[li].k, (int64_t)ls[li].k };
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
            lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
            lecnn_tensor_fill_random(&wf, 0.08f, &seed);
            uint16_t* h = (uint16_t*)g->slots[wi].data;
            int64_t n = lecnn_tensor_numel(&wf);
            for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
            lecnn_tensor_release(&wf);
            int64_t bs[4] = { (int64_t)ls[li].cout, 1, 1, 1 };
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = cur;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = ls[li].relu;
            lecnn_graph_add_node(g, &nd);
            cur = o;
        }
        {
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
            nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = 2;
            lecnn_graph_add_node(g, &nd);
            cur = o;
        }
        g->output_slot = cur;
        lecnn_tensor tgt; memset(&tgt, 0, sizeof(tgt));
        lecnn_tensor_create(&tgt, LECNN_F32, 4, (int64_t[]){1, 3, 32, 32});
        for (int64_t c = 0; c < 3; c++)
            for (int64_t y = 0; y < 32; y++)
                for (int64_t x = 0; x < 32; x++)
                    tgt.data[((c * 32) + y) * 32 + x] = g->slots[in].data[((c * 16) + y / 2) * 16 + x / 2];
        lecnn_trainer* tr = lecnn_trainer_create(g, 0.01f, 0.0f);
        CHECK(tr != NULL, "mixed-precision trainer created");
        lecnn_context* ctx = NULL;
        lecnn_status cst = lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
        if (cst == LECNN_OK && tr) {
            float first = -1, last = -1;
            for (int step = 0; step < 200; step++) {
                float loss = lecnn_trainer_step(tr, ctx, &tgt);
                if (loss < 0) { last = -1; break; }
                if (step == 0) first = loss;
                last = loss;
            }
            printf("  mixed-precision (FP16 fwd) loss: first=%.5f last=%.5f\n", first, last);
            CHECK(first > 0 && last > 0 && last < 0.6f * first, "FP16-compute training loss decreases >40%");
        } else printf("SKIP: mixed-precision training Vulkan unavailable\n");
        if (ctx) lecnn_context_destroy(ctx);
        lecnn_trainer_destroy(tr);
        lecnn_tensor_release(&tgt);
        lecnn_graph_destroy(g);
    }
    /* 20. ESRGAN generator graph (RRDB x2, scale2): CPU vs Vulkan forward */
    {
        lecnn_graph* ec = NULL; lecnn_graph* ev = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = NULL;
            lecnn_model_build_esrgan(&g, 2, 16, 2, 42);
            lecnn_tensor* in = &g->slots[g->input_slot];
            int64_t ish[4] = {1, 3, 16, 16};
            lecnn_tensor_resize(in, 4, ish);
            uint32_t sd = 107; lecnn_tensor_fill_random(in, 0.3f, &sd);
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: ESRGAN Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "ESRGAN CPU runs" : "ESRGAN Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) ec = g; else ev = g;
        }
        if (ec && ev) {
            lecnn_tensor* co = &ec->slots[ec->output_slot];
            CHECK(co->shape[1] == 3 && co->shape[2] == 32 && co->shape[3] == 32, "ESRGAN output shape 1x3x32x32");
            double d = maxdiff(co, &ev->slots[ev->output_slot]);
            printf("  ESRGAN CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan ESRGAN forward matches CPU (<1e-4)");
        }
        if (ec) lecnn_graph_destroy(ec);
        if (ev) lecnn_graph_destroy(ev);
    }
    /* 21. RaGAN alternating training smoke test (tiny ESRGAN-G + patch-D) */
    {
        lecnn_graph* G = NULL;
        lecnn_model_build_esrgan(&G, 2, 8, 1, 42);
        lecnn_tensor* gin = &G->slots[G->input_slot];
        int64_t gish[4] = {1, 3, 16, 16};
        lecnn_tensor_resize(gin, 4, gish);
        uint32_t gsd = 109; lecnn_tensor_fill_random(gin, 0.5f, &gsd);
        /* HR target: nearest x2 */
        lecnn_tensor hr; memset(&hr, 0, sizeof(hr));
        lecnn_tensor_create(&hr, LECNN_F32, 4, (int64_t[]){1, 3, 32, 32});
        for (int64_t c = 0; c < 3; c++)
            for (int64_t y = 0; y < 32; y++)
                for (int64_t x = 0; x < 32; x++)
                    hr.data[((c * 32) + y) * 32 + x] = gin->data[((c * 16) + y / 2) * 16 + x / 2];
        /* D graph: conv3->16 relu, conv16->16 relu, conv16->1 (score map) */
        lecnn_graph* D = lecnn_graph_create();
        uint32_t din = lecnn_graph_add_slot(D);
        int64_t dish[4] = {1, 3, 32, 32};
        lecnn_tensor_create(&D->slots[din], LECNN_F32, 4, dish);
        D->input_slot = din;
        uint32_t dcur = din, dseed = 113;
        const struct { uint32_t cin, cout, relu; } dl[3] = { {3, 16, 1}, {16, 16, 1}, {16, 1, 0} };
        for (int li = 0; li < 3; li++) {
            lecnn_graph_add_conv(D, dcur, dl[li].cin, dl[li].cout, 3, 1, dl[li].relu, &dseed, &dcur);
        }
        D->output_slot = dcur;

        /* GAN stability: D lr < G lr, adversarial term weighted 0.1 vs L1 fidelity.
         * (Unweighted RaGAN on this toy setup saturates D and diverges G —
         *  real ESRGAN training adds many more stabilizers; this is a smoke test.) */
        lecnn_trainer* trG = lecnn_trainer_create(G, 0.003f, 0.0f);
        lecnn_trainer* trD = lecnn_trainer_create(D, 0.001f, 0.0f);
        lecnn_context* ctx = NULL;
        lecnn_context_create(&ctx, LECNN_BACKEND_CPU);
        int ok = (trG && trD && ctx);
        double d_first = 0, d_last = 0, g_first = 0, l1_first = 0, l1_last = 0;
        const int ITERS = 30;
        float* fake = (float*)malloc((size_t)3 * 32 * 32 * 4);
        float* Cr = (float*)malloc((size_t)32 * 32 * 4);
        float* Cf = (float*)malloc((size_t)32 * 32 * 4);
        float* gCrD = (float*)malloc((size_t)32 * 32 * 4);
        float* gCfD = (float*)malloc((size_t)32 * 32 * 4);
        float* gCfG = (float*)malloc((size_t)32 * 32 * 4);
        float* gCrG = (float*)malloc((size_t)32 * 32 * 4);
        for (int it = 0; ok && it < ITERS; it++) {
            /* G forward (fake) */
            if (lecnn_graph_forward_save(ctx, G) != LECNN_OK) { ok = 0; break; }
            memcpy(fake, G->slots[G->output_slot].data, (size_t)3 * 32 * 32 * 4);
            /* D scores: real */
            memcpy(D->slots[din].data, hr.data, (size_t)3 * 32 * 32 * 4);
            if (lecnn_graph_forward_save(ctx, D) != LECNN_OK) { ok = 0; break; }
            memcpy(Cr, D->slots[D->output_slot].data, (size_t)32 * 32 * 4);
            /* D scores: fake */
            memcpy(D->slots[din].data, fake, (size_t)3 * 32 * 32 * 4);
            if (lecnn_graph_forward_save(ctx, D) != LECNN_OK) { ok = 0; break; }
            memcpy(Cf, D->slots[D->output_slot].data, (size_t)32 * 32 * 4);
            float dl = lecnn_ragan_loss_grad(Cr, Cf, 32 * 32, 1, gCrD, gCfD);
            float gl = lecnn_ragan_loss_grad(Cr, Cf, 32 * 32, 0, gCrG, gCfG);
            /* D update: accumulate real + fake, apply */
            memcpy(D->slots[din].data, hr.data, (size_t)3 * 32 * 32 * 4);
            if (lecnn_trainer_accumulate(trD, ctx, NULL, gCrD) < 0) { ok = 0; break; }
            memcpy(D->slots[din].data, fake, (size_t)3 * 32 * 32 * 4);
            if (lecnn_trainer_accumulate(trD, ctx, NULL, gCfD) < 0) { ok = 0; break; }
            int64_t ign = 0;
            const float* d_in_grad = lecnn_trainer_input_grad(trD, &ign);
            float* ggrad = (float*)malloc((size_t)ign * sizeof(float));
            memcpy(ggrad, d_in_grad, (size_t)ign * sizeof(float));
            for (int64_t gi = 0; gi < ign; gi++) ggrad[gi] *= 0.1f; /* lambda_gan */
            lecnn_trainer_apply(trD);
            /* G update: L1 fidelity + adversarial (grad wrt fake image = D input grad) */
            float l1 = lecnn_trainer_accumulate(trG, ctx, &hr, NULL);
            if (l1 < 0) { free(ggrad); ok = 0; break; }
            if (lecnn_trainer_accumulate(trG, ctx, NULL, ggrad) < 0) { free(ggrad); ok = 0; break; }
            free(ggrad);
            lecnn_trainer_apply(trG);
            if (it % 10 == 0) printf("  gan it=%d D=%.4f G=%.4f L1=%.4f\n", it, dl, gl, l1);
            if (it == 0) { d_first = dl; g_first = gl; l1_first = l1; }
            if (it >= ITERS - 10) { d_last += dl / 10.0; l1_last += l1 / 10.0; }
            if (!isfinite(dl) || !isfinite(gl) || !isfinite(l1)) { ok = 0; break; }
        }
        printf("  GAN smoke: D loss first=%.4f last10=%.4f | G ragan first=%.4f | G L1 first=%.4f last10=%.4f\n",
               d_first, d_last, g_first, l1_first, l1_last);
        CHECK(ok, "RaGAN alternating steps run without error");
        CHECK(ok && l1_last > 0 && l1_last < l1_first, "GAN training: G L1 fidelity improves");
        free(fake); free(Cr); free(Cf); free(gCrD); free(gCfD); free(gCfG); free(gCrG);
        if (ctx) lecnn_context_destroy(ctx);
        lecnn_trainer_destroy(trG);
        lecnn_trainer_destroy(trD);
        lecnn_tensor_release(&hr);
        lecnn_graph_destroy(G);
        lecnn_graph_destroy(D);
    }
    /* 22. GPU FP16 conv backward: one trainer step CPU vs Vulkan must agree */
    {
        lecnn_graph* gcpu = NULL; lecnn_graph* gvk = NULL;
        lecnn_trainer* trc = NULL; lecnn_trainer* trv = NULL;
        lecnn_tensor tgt; memset(&tgt, 0, sizeof(tgt));
        lecnn_tensor_create(&tgt, LECNN_F32, 4, (int64_t[]){1, 64, 16, 16});
        uint32_t tsd = 131; lecnn_tensor_fill_random(&tgt, 0.3f, &tsd);
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F16, 4, ish);
            uint32_t sd = 137;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                uint16_t* h = (uint16_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    h[i] = lecnn_float_to_half((u * 2.0f - 1.0f) * 0.3f);
                }
            }
            g->input_slot = in;
            int64_t ws[4] = {64, 64, 3, 3};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 139; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                uint16_t* h = (uint16_t*)g->slots[wi].data;
                int64_t n = lecnn_tensor_numel(&wf);
                for (int64_t i = 0; i < n; i++) h[i] = lecnn_float_to_half(wf.data[i]);
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {64, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_trainer* tr = lecnn_trainer_create(g, 0.01f, 0.0f);
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status cst = lecnn_context_create(&ctx, be);
            if (pass == 1 && (cst != LECNN_OK || !tr)) { printf("SKIP: GPU backward Vulkan unavailable\n"); lecnn_graph_destroy(g); lecnn_trainer_destroy(tr); g = NULL; break; }
            float loss = lecnn_trainer_step(tr, ctx, &tgt);
            printf("[pass %d] one-step loss=%.6f gpu=%.3fms\n", pass, loss, lecnn_context_last_gpu_ms(ctx));
            /* forward again to compare updated outputs */
            lecnn_graph_execute(ctx, g);
            lecnn_context_destroy(ctx);
            if (pass == 0) { gcpu = g; trc = tr; } else { gvk = g; trv = tr; }
        }
        if (gcpu && gvk) {
            double d = maxdiff(&gcpu->slots[gcpu->output_slot], &gvk->slots[gvk->output_slot]);
            printf("  GPU-backward one-step output agreement diff = %g\n", d);
            CHECK(d < 5e-3, "GPU FP16 backward matches CPU backward (one-step output agreement)");
        }
        lecnn_trainer_destroy(trc); lecnn_trainer_destroy(trv);
        if (gcpu) lecnn_graph_destroy(gcpu);
        if (gvk) lecnn_graph_destroy(gvk);
        lecnn_tensor_release(&tgt);
    }
    /* 25. INT8xINT8 implicit GEMM 3x3: CPU vs Vulkan */
    {
        lecnn_graph* ic8 = NULL; lecnn_graph* iv8 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_I8, 4, ish);
            uint32_t sd = 61;
            {
                int64_t n = lecnn_tensor_numel(&g->slots[in]);
                int8_t* q = (int8_t*)g->slots[in].data;
                for (int64_t i = 0; i < n; i++) {
                    sd = sd * 1664525u + 1013904223u;
                    float u = (float)((sd >> 8) & 0xFFFFFFu) / 16777216.0f;
                    float v = (u * 2.0f - 1.0f) * 0.5f;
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
            int64_t ws[4] = {64, 64, 3, 3};
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_I8, 4, ws);
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
                uint32_t s2 = 67; lecnn_tensor_fill_random(&wf, 0.08f, &s2);
                g->slots[wi].scales = (float*)malloc(64 * sizeof(float));
                lecnn_quantize_int8_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                                (int8_t*)g->slots[wi].data, g->slots[wi].scales);
                g->slots[wi].num_scales = 64;
                g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES;
                lecnn_tensor_release(&wf);
            }
            int64_t bs[4] = {64, 1, 1, 1};
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: INT8 Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "INT8 conv CPU runs" : "INT8 conv Vulkan runs");
            if (pass == 1) printf("  (gpu=%.3f ms)\n", lecnn_context_last_gpu_ms(ctx));
            lecnn_context_destroy(ctx);
            if (pass == 0) ic8 = g; else iv8 = g;
        }
        if (ic8 && iv8) {
            double d = maxdiff(&ic8->slots[ic8->output_slot], &iv8->slots[iv8->output_slot]);
            printf("  INT8 CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 2e-3, "Vulkan INT8 implicit GEMM matches CPU oracle (<2e-3)");
        }
        if (ic8) lecnn_graph_destroy(ic8);
        if (iv8) lecnn_graph_destroy(iv8);
    }
    /* 26. FP32 SGEMM 128-row tile conv: CPU vs Vulkan */
    {
        lecnn_graph* sc = NULL; lecnn_graph* sv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 64, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 149; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t seed = 151, cur;
            lecnn_graph_add_conv(g, in, 64, 128, 3, 1, 1, &seed, &cur);
            g->output_slot = cur;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: SGEMM128 Vulkan unavailable\n"); lecnn_graph_destroy(g); g = NULL; break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "SGEMM128 CPU runs" : "SGEMM128 Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) sc = g; else sv = g;
        }
        if (sc && sv) {
            double d = maxdiff(&sc->slots[sc->output_slot], &sv->slots[sv->output_slot]);
            printf("  SGEMM128 CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan SGEMM128 conv matches CPU (<1e-4)");
        }
        if (sc) lecnn_graph_destroy(sc);
        if (sv) lecnn_graph_destroy(sv);
    }
    /* 27. Zoo ops chain: conv -> silu -> maxpool -> gelu -> avgpool -> mish ->
       channel_affine -> resize(bilinear) -> transpose -> reshape -> linear ->
       softmax-ish head. Exercises every new op CPU vs Vulkan end-to-end. */
    {
        lecnn_graph *zc = NULL, *zv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 4, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 201; lecnn_tensor_fill_random(&g->slots[in], 0.5f, &sd);
            g->input_slot = in; g->slots[in].data[0] = 1.5f; /* exercise exp overflow-ish ranges mildly */
            uint32_t cur, seed = 203;
            lecnn_graph_add_conv(g, in, 4, 8, 3, 1, 0, &seed, &cur); /* 1x8x16x16 */
            lecnn_node nd; uint32_t o;
            memset(&nd, 0, sizeof(nd)); nd.input_count = 1; nd.weight = nd.bias = UINT32_MAX;
            /* silu */ o = lecnn_graph_add_slot(g); nd.op = LECNN_OP_SILU; nd.inputs[0] = cur; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* maxpool 2x2 s2 */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_MAXPOOL2D; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.kernel_h = nd.kernel_w = 2; nd.stride_h = nd.stride_w = 2; lecnn_graph_add_node(g, &nd); cur = o;
            /* gelu */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_GELU; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* avgpool 2x2 s2 pad1 */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_AVGPOOL2D; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.kernel_h = nd.kernel_w = 2; nd.stride_h = nd.stride_w = 2; nd.pad_h = nd.pad_w = 1; lecnn_graph_add_node(g, &nd); cur = o;
            /* mish */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_MISH; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* sigmoid */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_SIGMOID; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* tanh */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_TANH; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* hardswish */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_HARDSWISH; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* erf */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_ERF; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* sub/div by a constant tensor slot of matching shape [1,8,5,5] */
            uint32_t cst = lecnn_graph_add_slot(g);
            lecnn_tensor_create(&g->slots[cst], LECNN_F32, 4, (int64_t[]){1, 8, 5, 5});
            for (int k = 0; k < 200; k++) g->slots[cst].data[k] = 0.25f + 0.01f * (k % 7);
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_SUB; nd.input_count = 2; nd.inputs[0] = cur; nd.inputs[1] = cst; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_DIV; nd.input_count = 2; nd.inputs[0] = cur; nd.inputs[1] = cst; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* channel_affine: scale/shift weight slots */
            uint32_t ws = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8,1,1,1});
            uint32_t wb = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8,1,1,1});
            for (int k = 0; k < 8; k++) { g->slots[ws].data[k] = 0.5f + 0.1f * k; g->slots[wb].data[k] = -0.05f * k; }
            g->slots[ws].flags |= LECNN_TENSOR_WEIGHT; g->slots[wb].flags |= LECNN_TENSOR_WEIGHT;
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_CHANNEL_AFFINE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = ws; nd.bias = wb; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* resize bilinear to 7x9 */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_RESIZE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.kernel_h = 7; nd.kernel_w = 9; nd.upscale = 1; lecnn_graph_add_node(g, &nd); cur = o;
            /* resize nearest to 5x5 */ o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_RESIZE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.kernel_h = 5; nd.kernel_w = 5; nd.upscale = 0; lecnn_graph_add_node(g, &nd); cur = o;
            /* transpose NCHW -> NHWC-packed perm 0,2,3,1 : upscale = 0 | 2<<2 | 3<<4 | 1<<6 */
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_TRANSPOSE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = 0u | (2u << 2) | (3u << 4) | (1u << 6); lecnn_graph_add_node(g, &nd); cur = o;
            /* reshape to [1, 200] (1*5*5*8) — stored shape on output slot */
            o = lecnn_graph_add_slot(g);
            lecnn_tensor_create(&g->slots[o], LECNN_F32, 2, (int64_t[]){1, 200});
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_RESHAPE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* linear 200 -> 8 */
            uint32_t lw = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8, 200, 1, 1});
            uint32_t lb = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8, 1, 1, 1});
            { uint32_t s2 = 211; lecnn_tensor_fill_random(&g->slots[lw], 0.1f, &s2); lecnn_tensor_fill_random(&g->slots[lb], 0.1f, &s2); }
            g->slots[lw].flags |= LECNN_TENSOR_WEIGHT; g->slots[lb].flags |= LECNN_TENSOR_WEIGHT;
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_LINEAR; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = lw; nd.bias = lb; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            /* reshape [1,8,1,1] then softmax_ch (trivial HW=1 case) */
            o = lecnn_graph_add_slot(g); lecnn_tensor_create(&g->slots[o], LECNN_F32, 4, (int64_t[]){1, 8, 1, 1});
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_RESHAPE; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; lecnn_graph_add_node(g, &nd); cur = o;
            o = lecnn_graph_add_slot(g); memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_SOFTMAX_CH; nd.input_count = 1; nd.inputs[0] = cur; nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.axis = 1; lecnn_graph_add_node(g, &nd); cur = o;
            /* global avg pool on a fresh branch shape not needed; final output = softmax */
            g->output_slot = cur;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: zoo-ops Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "zoo-ops chain CPU runs" : "zoo-ops chain Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) zc = g; else zv = g;
        }
        if (zc && zv) {
            double d = maxdiff(&zc->slots[zc->output_slot], &zv->slots[zv->output_slot]);
            printf("  zoo-ops CPU-vs-Vulkan max diff = %g (out shape %lldx%lldx%lldx%lld)\n", d,
                   (long long)zv->slots[zv->output_slot].shape[0], (long long)zv->slots[zv->output_slot].shape[1],
                   (long long)zv->slots[zv->output_slot].shape[2], (long long)zv->slots[zv->output_slot].shape[3]);
            CHECK(d < 1e-3, "Vulkan zoo-ops chain matches CPU (<1e-3)");
            /* softmax rows sum to 1 */
            float ssum = 0; for (int k = 0; k < 8; k++) ssum += zv->slots[zv->output_slot].data[k];
            CHECK(fabsf(ssum - 1.0f) < 1e-3, "softmax_ch output sums to 1");
        }
        if (zc) lecnn_graph_destroy(zc);
        if (zv) lecnn_graph_destroy(zv);
    }
    /* 27b. Isolation: ERF / SUB / DIV single-op graphs */
    {
        static const lecnn_op iso_ops[3] = { LECNN_OP_ERF, LECNN_OP_SUB, LECNN_OP_DIV };
        static const char* iso_names[3] = { "ERF", "SUB", "DIV" };
        for (int oi = 0; oi < 3; oi++) {
            lecnn_graph *ic = NULL, *iv = NULL;
            for (int pass = 0; pass < 2; pass++) {
                lecnn_graph* g = lecnn_graph_create();
                uint32_t in = lecnn_graph_add_slot(g);
                int64_t ish[4] = {1, 4, 8, 8};
                lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
                uint32_t sd = 401 + oi; lecnn_tensor_fill_random(&g->slots[in], 1.5f, &sd);
                g->input_slot = in;
                uint32_t cur = in;
                if (iso_ops[oi] != LECNN_OP_ERF) {
                    uint32_t cst = lecnn_graph_add_slot(g);
                    lecnn_tensor_create(&g->slots[cst], LECNN_F32, 4, ish);
                    for (int k = 0; k < 256; k++) g->slots[cst].data[k] = 0.5f + 0.01f * (k % 5);
                    uint32_t o = lecnn_graph_add_slot(g);
                    lecnn_node nd; memset(&nd, 0, sizeof(nd));
                    nd.op = iso_ops[oi]; nd.input_count = 2; nd.inputs[0] = in; nd.inputs[1] = cst;
                    nd.weight = nd.bias = UINT32_MAX; nd.output = o;
                    lecnn_graph_add_node(g, &nd); cur = o;
                } else {
                    uint32_t o = lecnn_graph_add_slot(g);
                    lecnn_node nd; memset(&nd, 0, sizeof(nd));
                    nd.op = LECNN_OP_ERF; nd.input_count = 1; nd.inputs[0] = in;
                    nd.weight = nd.bias = UINT32_MAX; nd.output = o;
                    lecnn_graph_add_node(g, &nd); cur = o;
                }
                g->output_slot = cur;
                lecnn_context* ctx = NULL;
                lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
                lecnn_status st = lecnn_context_create(&ctx, be);
                if (pass == 1 && st != LECNN_OK) { lecnn_graph_destroy(g); break; }
                st = lecnn_graph_execute(ctx, g);
                if (st != LECNN_OK) printf("  %s pass %d status %d\n", iso_names[oi], pass, (int)st);
                lecnn_context_destroy(ctx);
                if (pass == 0) ic = g; else iv = g;
            }
            if (ic && iv) {
                double d = maxdiff(&ic->slots[ic->output_slot], &iv->slots[iv->output_slot]);
                printf("  %s isolation CPU-vs-Vulkan max diff = %g\n", iso_names[oi], d);
                char msg[64]; snprintf(msg, sizeof(msg), "Vulkan %s matches CPU", iso_names[oi]);
                CHECK(d < 1e-4, msg);
            }
            if (ic) lecnn_graph_destroy(ic);
            if (iv) lecnn_graph_destroy(iv);
        }
    }
    /* 27c. Regression: FP32 conv at partial-tile shapes (16ch@40x40, 64->128@28x28).
       The shared-memory tiled kernel corrupted oc-groups>=1 in edge workgroups
       on AMDVLK; these shapes now take the direct kernel and must match CPU. */
    {
        static const int64_t rshapes[2][4] = { {16, 16, 40, 40}, {64, 128, 28, 28} };
        for (int rs = 0; rs < 2; rs++) {
            lecnn_graph *rc2 = NULL, *rv2 = NULL;
            for (int pass = 0; pass < 2; pass++) {
                lecnn_graph* g = lecnn_graph_create();
                uint32_t in = lecnn_graph_add_slot(g);
                int64_t ish[4] = {1, rshapes[rs][0], rshapes[rs][2], rshapes[rs][3]};
                lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
                uint32_t sd = 501 + rs; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
                g->input_slot = in;
                uint32_t seed = 503 + rs, cur;
                lecnn_graph_add_conv(g, in, (uint32_t)rshapes[rs][0], (uint32_t)rshapes[rs][1], 3, 1, 1, &seed, &cur);
                g->output_slot = cur;
                lecnn_context* ctx = NULL;
                lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
                lecnn_status st = lecnn_context_create(&ctx, be);
                if (pass == 1 && st != LECNN_OK) { printf("SKIP: regression Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
                st = lecnn_graph_execute(ctx, g);
                CHECK(st == LECNN_OK, pass == 0 ? "regression conv CPU runs" : "regression conv Vulkan runs");
                lecnn_context_destroy(ctx);
                if (pass == 0) rc2 = g; else rv2 = g;
            }
            if (rc2 && rv2) {
                double d = maxdiff(&rc2->slots[rc2->output_slot], &rv2->slots[rv2->output_slot]);
                printf("  regression %lldx%lldx%lldx%lldx%lld CPU-vs-Vulkan max diff = %g\n",
                       (long long)rshapes[rs][0], (long long)rshapes[rs][1], (long long)rshapes[rs][2], (long long)rshapes[rs][3], (long long)3, d);
                CHECK(d < 1e-4, "Vulkan conv matches CPU at partial-tile shape (<1e-4)");
            }
            if (rc2) lecnn_graph_destroy(rc2);
            if (rv2) lecnn_graph_destroy(rv2);
        }
    }
    /* 27d. Dilated conv (dilation 2, pad 2) CPU vs Vulkan */
    {
        lecnn_graph *qc = NULL, *qv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 601; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t wsl = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8, 8, 3, 3});
            uint32_t bsl = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){8, 1, 1, 1});
            { uint32_t s2 = 603; lecnn_tensor_fill_random(&g->slots[wsl], 0.2f, &s2); lecnn_tensor_fill_random(&g->slots[bsl], 0.1f, &s2); }
            g->slots[wsl].flags |= LECNN_TENSOR_WEIGHT; g->slots[bsl].flags |= LECNN_TENSOR_WEIGHT;
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wsl; nd.bias = bsl; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 2; nd.kernel_h = nd.kernel_w = 2; nd.groups = 1; /* dilation */
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: dilation Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "dilated conv CPU runs" : "dilated conv Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) qc = g; else qv = g;
        }
        if (qc && qv) {
            double d = maxdiff(&qc->slots[qc->output_slot], &qv->slots[qv->output_slot]);
            printf("  dilation CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan dilated conv matches CPU (<1e-4)");
        }
        if (qc) lecnn_graph_destroy(qc);
        if (qv) lecnn_graph_destroy(qv);
    }
    /* 27e. ChannelShuffle + SliceCh CPU vs Vulkan */
    {
        lecnn_graph *sc2 = NULL, *sv2 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 8, 8};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 701; lecnn_tensor_fill_random(&g->slots[in], 0.4f, &sd);
            g->input_slot = in;
            lecnn_node nd; uint32_t o;
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_CHANNEL_SHUFFLE; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = nd.bias = UINT32_MAX; o = lecnn_graph_add_slot(g); nd.output = o; nd.upscale = 4;
            lecnn_graph_add_node(g, &nd);
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_SLICE_CH; nd.input_count = 1; nd.inputs[0] = o;
            nd.weight = nd.bias = UINT32_MAX; uint32_t o2 = lecnn_graph_add_slot(g); nd.output = o2;
            nd.kernel_h = 2; nd.kernel_w = 6;
            lecnn_graph_add_node(g, &nd);
            /* layernorm over channels (4ch after slice) */
            uint32_t lg = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){4, 1, 1, 1});
            uint32_t lb2 = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){4, 1, 1, 1});
            for (int k = 0; k < 4; k++) { g->slots[lg].data[k] = 0.5f + 0.25f * k; g->slots[lb2].data[k] = -0.1f * k; }
            g->slots[lg].flags |= LECNN_TENSOR_WEIGHT; g->slots[lb2].flags |= LECNN_TENSOR_WEIGHT;
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_LAYERNORM_CH; nd.input_count = 1; nd.inputs[0] = o2;
            nd.weight = lg; nd.bias = lb2; uint32_t o3 = lecnn_graph_add_slot(g); nd.output = o3; nd.alpha = 1e-5f;
            lecnn_graph_add_node(g, &nd);
            /* softplus */
            memset(&nd, 0, sizeof(nd)); nd.op = LECNN_OP_SOFTPLUS; nd.input_count = 1; nd.inputs[0] = o3;
            nd.weight = nd.bias = UINT32_MAX; uint32_t o4 = lecnn_graph_add_slot(g); nd.output = o4;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o4;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: shuffle/slice Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "shuffle+slice CPU runs" : "shuffle+slice Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) sc2 = g; else sv2 = g;
        }
        if (sc2 && sv2) {
            double d = maxdiff(&sc2->slots[sc2->output_slot], &sv2->slots[sv2->output_slot]);
            printf("  shuffle+slice CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-6, "Vulkan shuffle+slice matches CPU (<1e-6)");
        }
        if (sc2) lecnn_graph_destroy(sc2);
        if (sv2) lecnn_graph_destroy(sv2);
    }
    /* 27f. INT8 weight-only conv (FP32 activations) CPU vs Vulkan */
    {
        lecnn_graph *qc8 = NULL, *qv8 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 801; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_I8, 4, (int64_t[]){16, 8, 3, 3});
            uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){16, 1, 1, 1});
            { uint32_t s2 = 803; lecnn_tensor_fill_random(&g->slots[bi], 0.1f, &s2);
              /* quantize a temp FP32 weight tensor properly via the API */
              lecnn_tensor wf8; int64_t wsh[4] = {16, 8, 3, 3};
              lecnn_tensor_create(&wf8, LECNN_F32, 4, wsh);
              lecnn_tensor_fill_random(&wf8, 0.08f, &s2);
              g->slots[wi].scales = (float*)malloc(16 * sizeof(float));
              lecnn_quantize_int8_per_channel(wf8.data, 16 * 8 * 9, 16,
                                              (int8_t*)g->slots[wi].data, g->slots[wi].scales);
              lecnn_tensor_release(&wf8);
              g->slots[wi].num_scales = 16; g->slots[wi].flags |= LECNN_TENSOR_HAS_SCALES; }
            g->slots[wi].flags |= LECNN_TENSOR_WEIGHT;
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = wi; nd.bias = bi; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: INT8W Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "INT8W conv CPU runs" : "INT8W conv Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) qc8 = g; else qv8 = g;
        }
        if (qc8 && qv8) {
            double d = maxdiff(&qc8->slots[qc8->output_slot], &qv8->slots[qv8->output_slot]);
            printf("  INT8W CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan INT8W conv matches CPU (<1e-4)");
        }
        if (qc8) lecnn_graph_destroy(qc8);
        if (qv8) lecnn_graph_destroy(qv8);
    }
    /* 27g. Quantized chain: conv(I8w,F32in)->I8act -> conv(I8w,I8act fused)->F32 CPU vs Vulkan */
    {
        lecnn_graph *qc9 = NULL, *qv9 = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {1, 8, 16, 16};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 901; lecnn_tensor_fill_random(&g->slots[in], 0.3f, &sd);
            g->input_slot = in;
            /* conv1: I8 weights 8->64 3x3 pad1 relu, output I8 scale 0.05 */
            uint32_t w1 = lecnn_graph_add_weight(g, LECNN_I8, 4, (int64_t[]){64, 8, 3, 3});
            uint32_t b1 = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){64, 1, 1, 1});
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, (int64_t[]){64, 8, 3, 3});
                uint32_t s2 = 903; lecnn_tensor_fill_random(&wf, 0.08f, &s2);
                g->slots[w1].scales = (float*)malloc(64 * sizeof(float));
                lecnn_quantize_int8_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                                (int8_t*)g->slots[w1].data, g->slots[w1].scales);
                g->slots[w1].num_scales = 64; g->slots[w1].flags |= LECNN_TENSOR_HAS_SCALES | LECNN_TENSOR_WEIGHT;
                lecnn_tensor_release(&wf);
                lecnn_tensor_fill_random(&g->slots[b1], 0.05f, &s2);
            }
            uint32_t mid = lecnn_graph_add_slot(g);
            lecnn_tensor_create(&g->slots[mid], LECNN_I8, 4, (int64_t[]){1, 64, 16, 16});
            g->slots[mid].scales = (float*)malloc(sizeof(float)); g->slots[mid].scales[0] = 0.05f;
            g->slots[mid].num_scales = 1; g->slots[mid].flags |= LECNN_TENSOR_HAS_SCALES;
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = w1; nd.bias = b1; nd.output = mid;
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = 1; nd.groups = 1; nd.relu = 1;
            lecnn_graph_add_node(g, &nd);
            /* conv2: I8 weights 64->64 1x1, I8 in -> F32 out */
            uint32_t w2 = lecnn_graph_add_weight(g, LECNN_I8, 4, (int64_t[]){64, 64, 1, 1});
            uint32_t b2 = lecnn_graph_add_weight(g, LECNN_F32, 4, (int64_t[]){64, 1, 1, 1});
            {
                lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
                lecnn_tensor_create(&wf, LECNN_F32, 4, (int64_t[]){64, 64, 1, 1});
                uint32_t s2 = 907; lecnn_tensor_fill_random(&wf, 0.05f, &s2);
                g->slots[w2].scales = (float*)malloc(64 * sizeof(float));
                lecnn_quantize_int8_per_channel(wf.data, lecnn_tensor_numel(&wf), 64,
                                                (int8_t*)g->slots[w2].data, g->slots[w2].scales);
                g->slots[w2].num_scales = 64; g->slots[w2].flags |= LECNN_TENSOR_HAS_SCALES | LECNN_TENSOR_WEIGHT;
                lecnn_tensor_release(&wf);
                lecnn_tensor_fill_random(&g->slots[b2], 0.05f, &s2);
            }
            uint32_t o = lecnn_graph_add_slot(g);
            memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = mid;
            nd.weight = w2; nd.bias = b2; nd.output = o;
            nd.stride_h = nd.stride_w = 1; nd.groups = 1; nd.relu = 0;
            lecnn_graph_add_node(g, &nd);
            g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: quant-chain Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "quant chain CPU runs" : "quant chain Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) qc9 = g; else qv9 = g;
        }
        if (qc9 && qv9) {
            double d = maxdiff(&qc9->slots[qc9->output_slot], &qv9->slots[qv9->output_slot]);
            printf("  quant-chain CPU-vs-Vulkan max diff = %g\n", d);
            /* bound: conv1 step 0.05 -> per-element err <=0.025, conv2 sums 64 terms w_deq<=~0.05 => <=~0.08 */
            CHECK(d < 0.15, "Vulkan quant chain matches CPU (<0.15, quant-boundary flips allowed)");
        }
        if (qc9) lecnn_graph_destroy(qc9);
        if (qv9) lecnn_graph_destroy(qv9);
    }
    /* 28. GlobalAvgPool + format-v5 save/load round-trip of a zoo graph */
    {
        lecnn_graph *pc = NULL, *pv = NULL;
        for (int pass = 0; pass < 2; pass++) {
            lecnn_graph* g = lecnn_graph_create();
            uint32_t in = lecnn_graph_add_slot(g);
            int64_t ish[4] = {2, 3, 4, 5};
            lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
            uint32_t sd = 301; lecnn_tensor_fill_random(&g->slots[in], 0.7f, &sd);
            g->input_slot = in;
            uint32_t o = lecnn_graph_add_slot(g);
            lecnn_node nd; memset(&nd, 0, sizeof(nd));
            nd.op = LECNN_OP_GLOBAL_AVGPOOL; nd.input_count = 1; nd.inputs[0] = in;
            nd.weight = nd.bias = UINT32_MAX; nd.output = o;
            lecnn_graph_add_node(g, &nd); g->output_slot = o;
            lecnn_context* ctx = NULL;
            lecnn_backend_kind be = pass == 0 ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;
            lecnn_status st = lecnn_context_create(&ctx, be);
            if (pass == 1 && st != LECNN_OK) { printf("SKIP: GAP Vulkan unavailable\n"); lecnn_graph_destroy(g); break; }
            st = lecnn_graph_execute(ctx, g);
            CHECK(st == LECNN_OK, pass == 0 ? "GAP CPU runs" : "GAP Vulkan runs");
            lecnn_context_destroy(ctx);
            if (pass == 0) pc = g; else pv = g;
        }
        if (pc && pv) {
            double d = maxdiff(&pc->slots[pc->output_slot], &pv->slots[pv->output_slot]);
            printf("  GAP CPU-vs-Vulkan max diff = %g\n", d);
            CHECK(d < 1e-4, "Vulkan GAP matches CPU (<1e-4)");
            CHECK(lecnn_model_save(pc, "test_gap.lecnn") == LECNN_OK, "v5 model save");
            lecnn_graph* gl = NULL;
            CHECK(lecnn_model_load(&gl, "test_gap.lecnn") == LECNN_OK, "v5 model load");
            if (gl) {
                lecnn_tensor* lin = &gl->slots[gl->input_slot];
                int64_t lsh[4] = {2, 3, 4, 5};
                lecnn_tensor_resize(lin, 4, lsh);
                uint32_t sd = 301; lecnn_tensor_fill_random(lin, 0.7f, &sd); /* same seed/data as pc */
                lecnn_context* ctx = NULL; lecnn_context_create(&ctx, LECNN_BACKEND_CPU);
                CHECK(lecnn_graph_execute(ctx, gl) == LECNN_OK, "v5 loaded GAP executes");
                double d2 = maxdiff(&pc->slots[pc->output_slot], &gl->slots[gl->output_slot]);
                CHECK(d2 < 1e-6, "v5 round-trip identical");
                lecnn_context_destroy(ctx); lecnn_graph_destroy(gl);
            }
            remove("test_gap.lecnn");
        }
        if (pc) lecnn_graph_destroy(pc);
        if (pv) lecnn_graph_destroy(pv);
    }
    if (gc) lecnn_graph_destroy(gc);
    if (gv) lecnn_graph_destroy(gv);
    printf(fails ? "\n%d FAILURES\n" : "\nALL TESTS PASSED\n", fails);
    return fails ? 1 : 0;
}
