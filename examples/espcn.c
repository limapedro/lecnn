#include "lecnn/lecnn.h"
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
/* ESPCN demo: synthetic gradient input, deterministic weights.
 * Usage: espcn_demo [--width 1280] [--height 720] [--scale 4]
 *                   [--backend vulkan|cpu] [--iters 3] [--out file.ppm] */
static int64_t argi(int argc, char** argv, const char* name, int64_t dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atoll(argv[i + 1]);
    return dflt;
}
static const char* args(int argc, char** argv, const char* name, const char* dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return argv[i + 1];
    return dflt;
}
int main(int argc, char** argv) {
    int64_t W = argi(argc, argv, "--width", 1280), H = argi(argc, argv, "--height", 720);
    int64_t scale = argi(argc, argv, "--scale", 4);
    int64_t iters = argi(argc, argv, "--iters", 3);
    const char* be = args(argc, argv, "--backend", "vulkan");
    const char* out_path = args(argc, argv, "--out", NULL);
    lecnn_backend_kind backend = !strcmp(be, "cpu") ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN;

    const char* load_path = args(argc, argv, "--load", NULL);
    lecnn_graph* g = NULL;
    if (load_path) {
        if (lecnn_model_load(&g, load_path) != LECNN_OK) { printf("load failed: %s\n", load_path); return 1; }
        printf("loaded model %s (%u slots, %u nodes)\n", load_path, g->slot_count, g->node_count);
    } else if (lecnn_model_build_espcn(&g, (uint32_t)scale, 64, 32, 12345) != LECNN_OK) { printf("build failed\n"); return 1; }
    lecnn_tensor* in = &g->slots[g->input_slot];
    int64_t s[4] = { 1, 3, H, W };
    lecnn_tensor_resize(in, 4, s);
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++)
                in->data[((c * H) + y) * W + x] = (float)(x % 256) / 255.0f * 0.5f + (float)(y % 256) / 255.0f * 0.25f + (float)c * 0.05f;
    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, backend);
    if (st != LECNN_OK) {
        printf("Backend '%s' unavailable (status %d); falling back to CPU.\n", be, (int)st);
        backend = LECNN_BACKEND_CPU;
        st = lecnn_context_create(&ctx, backend);
        if (st != LECNN_OK) return 1;
    }
    printf("LeCNN v%s | backend=%s device=%s\n", "0.1.0", backend == LECNN_BACKEND_VULKAN ? "vulkan" : "cpu", lecnn_context_device_name(ctx));
    printf("Input 1x3x%lld x %lld -> output 1x3x%lld x %lld (scale %lldx)\n",
           (long long)H, (long long)W, (long long)(H * scale), (long long)(W * scale), (long long)scale);
    double total = 0;
    for (int64_t i = 0; i < iters; i++) {
        /* re-fill after first run (input slot data is preserved, but be explicit) */
        st = lecnn_graph_execute(ctx, g);
        if (st != LECNN_OK) { printf("execute failed status %d\n", (int)st); return 1; }
        double ms = lecnn_context_last_execute_ms(ctx); total += ms;
        lecnn_tensor* o = &g->slots[g->output_slot];
        double sum = 0, mn = 1e30, mx = -1e30;
        int64_t n = lecnn_tensor_numel(o);
        for (int64_t k = 0; k < n; k++) { float v = o->data[k]; sum += v; if (v < mn) mn = v; if (v > mx) mx = v; }
        printf("iter %lld: %.2f ms  out mean=%.6f min=%.4f max=%.4f\n", (long long)i + 1, ms, sum / n, mn, mx);
    }
    printf("avg %.2f ms (%.1f fps) -- includes host sync each iteration\n", total / iters, 1000.0 / (total / iters));
    if (out_path) {
        lecnn_tensor* o = &g->slots[g->output_slot];
        FILE* f = fopen(out_path, "wb");
        if (f) {
            fprintf(f, "P6\n%lld %lld\n255\n", (long long)o->shape[3], (long long)o->shape[2]);
            int64_t C = o->shape[1], OH = o->shape[2], OW = o->shape[3];
            for (int64_t y = 0; y < OH; y++) for (int64_t x = 0; x < OW; x++) {
                unsigned char px[3];
                for (int64_t c = 0; c < 3 && c < C; c++) {
                    float v = o->data[((c * OH) + y) * OW + x];
                    v = v < 0 ? 0 : v > 1 ? 1 : v;
                    px[c] = (unsigned char)(v * 255.0f);
                }
                fwrite(px, 1, 3, f);
            }
            fclose(f);
            printf("wrote %s\n", out_path);
        }
    }
    /* Note: any Vulkan buffers in graph slots belong to ctx's pool and are
       freed by lecnn_context_destroy; destroy ctx BEFORE the graph. */
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return 0;
}
