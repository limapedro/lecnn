/* lecnn_run: load a .lecnn model, run it on a deterministic synthetic input,
 * print wall/GPU timing and output statistics (checksum for cross-checks).
 *
 * Usage: lecnn_run model.lecnn N C H W iters [--cpu]
 * Input pattern (must match benchmarks/bench_models.py):
 *   v(i) = ((i*37 + 11) % 251) / 127.5f - 1.0f   (i = flat NHWC-order index) */
#include "lecnn/lecnn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts; timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    if (argc < 7) { printf("usage: lecnn_run model.lecnn N C H W iters [--cpu]\n"); return 2; }
    const char* path = argv[1];
    int64_t N = atoll(argv[2]), C = atoll(argv[3]), H = atoll(argv[4]), W = atoll(argv[5]);
    int iters = atoi(argv[6]);
    int cpu = 0; const char* dump = NULL;
    for (int a = 7; a < argc; a++) {
        if (!strcmp(argv[a], "--cpu")) cpu = 1;
        else if (!strncmp(argv[a], "--dump=", 7)) dump = argv[a] + 7;
    }

    lecnn_graph* g = NULL;
    if (lecnn_model_load(&g, path) != LECNN_OK) { printf("load failed: %s\n", path); return 1; }
    lecnn_tensor* in = &g->slots[g->input_slot];
    int64_t ish[4] = { N, C, H, W };
    if (lecnn_tensor_resize(in, 4, ish) != LECNN_OK) { printf("resize failed\n"); return 1; }
    int64_t numel = lecnn_tensor_numel(in);
    for (int64_t i = 0; i < numel; i++)
        in->data[i] = (float)(((i * 37 + 11) % 251)) / 127.5f - 1.0f;

    lecnn_context* ctx = NULL;
    lecnn_status st = lecnn_context_create(&ctx, cpu ? LECNN_BACKEND_CPU : LECNN_BACKEND_VULKAN);
    if (st != LECNN_OK) { printf("context failed status=%d\n", (int)st); return 1; }

    double wall_tot = 0, gpu_tot = 0;
    int64_t on = 0; double osum = 0, omn = 0, omx = 0;
    for (int it = 0; it < iters + 1; it++) { /* first iter = warmup */
        double t0 = now_ms();
        st = lecnn_graph_execute(ctx, g);
        double t1 = now_ms();
        if (st != LECNN_OK) { printf("execute failed status=%d at iter %d\n", (int)st, it); return 1; }
        if (it == 0) continue;
        wall_tot += t1 - t0;
        gpu_tot += lecnn_context_last_gpu_ms(ctx);
        lecnn_tensor* o = &g->slots[g->output_slot];
        on = lecnn_tensor_numel(o);
        osum = 0; omn = 1e30; omx = -1e30;
        /* output may be any dims; host data is F32 after execute (downloaded) */
        for (int64_t i = 0; i < on; i++) {
            double v = o->data[i];
            osum += v; if (v < omn) omn = v; if (v > omx) omx = v;
        }
    }
    lecnn_tensor* o = &g->slots[g->output_slot];
    if (dump) {
        FILE* f = fopen(dump, "wb");
        if (f) { fwrite(o->data, sizeof(float), (size_t)on, f); fclose(f); }
    }
    printf("lecnn_run %s mode=%s in=%lldx%lldx%lldx%lld iters=%d wall=%.3f ms gpu=%.3f ms "
           "out_dims=%d shape=%lldx%lldx%lldx%lld mean=%.8g min=%.6g max=%.6g sum=%.8g\n",
           path, cpu ? "cpu" : "vulkan",
           (long long)N, (long long)C, (long long)H, (long long)W, iters,
           wall_tot / iters, gpu_tot / iters,
           o->dims, (long long)o->shape[0], (long long)o->shape[1],
           (long long)o->shape[2], (long long)o->shape[3],
           on ? osum / on : 0, omn, omx, osum);
    lecnn_context_destroy(ctx);
    lecnn_graph_destroy(g);
    return 0;
}
