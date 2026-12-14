#include "lecnn/lecnn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
/* Train a small ESPCN on synthetic super-resolution pairs (procedural HR
 * images, LR = nearest downsample). Full-image steps; loss printed periodically.
 *
 * Usage: train_espcn [--backend cpu|vulkan] [--steps 200] [--width 64]
 *                    [--height 64] [--scale 2] [--lr 0.01] [--out model.lecnn]
 *
 * Note: mixed-precision training (FP16 compute weights + FP32 master) is
 * exercised in tests/test_correctness.c (test 19); this example trains the
 * F32-graph ESPCN with the graph trainer on the selected backend. */
static int64_t argi(int argc, char** argv, const char* name, int64_t dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atoll(argv[i + 1]);
    return dflt;
}
static double argd(int argc, char** argv, const char* name, double dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atof(argv[i + 1]);
    return dflt;
}
static const char* args(int argc, char** argv, const char* name, const char* dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return argv[i + 1];
    return dflt;
}
/* Procedural HR image: gradients + checker + sine waves (deterministic). */
static void gen_hr(lecnn_tensor* hr, int64_t W, int64_t H, uint32_t seed) {
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) {
                float v = 0.5f
                    + 0.25f * sinf((float)(x * 3 + seed) * 0.11f)
                    + 0.25f * cosf((float)(y * 2 + c * 17 + seed) * 0.13f)
                    + (((x / 8) + (y / 8)) % 2 ? 0.15f : -0.15f)
                    + (float)c * 0.05f;
                hr->data[((c * H) + y) * W + x] = v;
            }
}
int main(int argc, char** argv) {
    int64_t W = argi(argc, argv, "--width", 64) * 2;   /* HR width (LR arg is half) */
    int64_t H = argi(argc, argv, "--height", 64) * 2;
    int64_t scale = argi(argc, argv, "--scale", 2);
    int64_t steps = argi(argc, argv, "--steps", 200);
    float lr = (float)argd(argc, argv, "--lr", 0.01);
    const char* be = args(argc, argv, "--backend", "cpu");
    const char* out_path = args(argc, argv, "--out", NULL);
    int64_t LW = W / scale, LH = H / scale;

    int fp16 = argi(argc, argv, "--fp16", 0) != 0;
    lecnn_graph* g = NULL;
    if (fp16) {
        /* Manual ESPCN with FP16 weight slots (trainer keeps FP32 masters and
         * packs FP16 compute weights each step; Vulkan backend required for
         * the FP16 kernels, CPU backend dequantizes in the oracle path). */
        g = lecnn_graph_create();
        uint32_t in = lecnn_graph_add_slot(g);
        int64_t ish0[4] = { 1, 3, 1, 1 };
        lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish0);
        g->input_slot = in;
        uint32_t cur = in, seed = 42;
        const struct { uint32_t cin, cout, k, relu; } ls[3] = {
            { 3, 32, 5, 1 }, { 32, 16, 3, 1 }, { 16, (uint32_t)(3 * scale * scale), 3, 0 }
        };
        for (int li = 0; li < 3; li++) {
            int64_t ws[4] = { (int64_t)ls[li].cout, (int64_t)ls[li].cin, (int64_t)ls[li].k, (int64_t)ls[li].k };
            uint32_t wi = lecnn_graph_add_weight(g, LECNN_F16, 4, ws);
            lecnn_tensor wf; memset(&wf, 0, sizeof(wf));
            lecnn_tensor_create(&wf, LECNN_F32, 4, ws);
            lecnn_tensor_fill_random(&wf, sqrtf(2.0f / (float)(ls[li].cin * ls[li].k * ls[li].k)), &seed);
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
            nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = (int32_t)(ls[li].k / 2);
            nd.groups = 1; nd.relu = ls[li].relu;
            lecnn_graph_add_node(g, &nd);
            cur = o;
        }
        uint32_t o = lecnn_graph_add_slot(g);
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
        nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = (uint32_t)scale;
        lecnn_graph_add_node(g, &nd);
        g->output_slot = o;
    } else if (lecnn_model_build_espcn(&g, (uint32_t)scale, 32, 16, 42) != LECNN_OK) { printf("build failed\n"); return 1; }
    lecnn_tensor* in = &g->slots[g->input_slot];
    int64_t ish[4] = { 1, 3, LH, LW };
    lecnn_tensor_resize(in, 4, ish);

    lecnn_tensor hr; memset(&hr, 0, sizeof(hr));
    lecnn_tensor_create(&hr, LECNN_F32, 4, (int64_t[]){1, 3, H, W});

    lecnn_trainer* tr = lecnn_trainer_create(g, lr, 0.0f);
    lecnn_context* ctx = NULL;
    lecnn_backend_kind backend = !strcmp(be, "vulkan") ? LECNN_BACKEND_VULKAN : LECNN_BACKEND_CPU;
    if (lecnn_context_create(&ctx, backend) != LECNN_OK) {
        printf("backend %s unavailable, falling back to CPU\n", be);
        backend = LECNN_BACKEND_CPU;
        if (lecnn_context_create(&ctx, backend) != LECNN_OK) return 1;
    }
    printf("train_espcn: %lldx%lld -> %lldx%lld scale=%lld backend=%s device=%s lr=%g steps=%lld\n",
           (long long)LW, (long long)LH, (long long)W, (long long)H, (long long)scale,
           backend == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", lecnn_context_device_name(ctx), lr, (long long)steps);
    double t_tot = 0;
    for (int64_t step = 0; step < steps; step++) {
        gen_hr(&hr, W, H, (uint32_t)(step / 50) * 7u + 3u);
        /* LR = nearest downsample of HR */
        for (int64_t c = 0; c < 3; c++)
            for (int64_t y = 0; y < LH; y++)
                for (int64_t x = 0; x < LW; x++)
                    in->data[((c * LH) + y) * LW + x] = hr.data[((c * H) + y * scale) * W + x * scale];
        struct timespec t0, t1;
        timespec_get(&t0, TIME_UTC);
        float loss = lecnn_trainer_step(tr, ctx, &hr);
        timespec_get(&t1, TIME_UTC);
        double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
        t_tot += ms;
        if (loss < 0) { printf("step %lld failed\n", (long long)step); return 1; }
        if (step % 20 == 0 || step == steps - 1)
            printf("  step %lld loss=%.5f (%.2f ms/step)\n", (long long)step, loss, ms);
    }
    printf("done: avg %.2f ms/step\n", t_tot / (double)steps);
    if (out_path) {
        if (lecnn_model_save(g, out_path) == LECNN_OK) printf("saved %s\n", out_path);
        else printf("save failed\n");
    }
    lecnn_context_destroy(ctx);
    lecnn_trainer_destroy(tr);
    lecnn_tensor_release(&hr);
    lecnn_graph_destroy(g);
    return 0;
}
