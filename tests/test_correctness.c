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
    if (gc) lecnn_graph_destroy(gc);
    if (gv) lecnn_graph_destroy(gv);
    printf(fails ? "\n%d FAILURES\n" : "\nALL TESTS PASSED\n", fails);
    return fails ? 1 : 0;
}
