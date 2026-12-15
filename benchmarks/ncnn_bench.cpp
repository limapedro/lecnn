// NCNN (Vulkan) ESPCN benchmark / correctness check.
// Build (after building ncnn with -DNCNN_VULKAN=ON):
//   cl /EHsc benchmarks\ncnn_bench.cpp /I <ncnn-src>\src /I <ncnn-build>\src
//      <ncnn-build>\src\Release\ncnn.lib /Fe:benchmarks\ncnn_bench.exe
// Usage: ncnn_bench <param> <bin> <W> <H> <iters> [fp16]
#include "net.h"
#include "mat.h"
#include "gpu.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static double now_ms() {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

int main(int argc, char** argv) {
    if (argc < 6) { printf("usage: ncnn_bench <param> <bin> <W> <H> <iters> [fp16] [in_blob] [out_blob] [C]\n"); return 2; }
    const char* param = argv[1];
    const char* bin = argv[2];
    int W = atoi(argv[3]), H = atoi(argv[4]), iters = atoi(argv[5]);
    int fp16 = argc > 6 ? atoi(argv[6]) : 0;
    const char* in_blob = argc > 7 ? argv[7] : "data";
    const char* out_blob = argc > 8 ? argv[8] : "output";
    int C = argc > 9 ? atoi(argv[9]) : 3;

    ncnn::Net net;
    ncnn::Option opt;
    opt.use_vulkan_compute = true;
    opt.num_threads = 1;
    if (fp16) {
        opt.use_fp16_storage = true;
        opt.use_fp16_arithmetic = true;
        opt.use_fp16_packed = true;
    }
    net.opt = opt;
    net.set_vulkan_device(0);
    if (net.load_param(param) != 0) { printf("load_param failed\n"); return 1; }
    if (net.load_model(bin) != 0) { printf("load_model failed\n"); return 1; }

    ncnn::Mat in(W, H, C);
    for (int c = 0; c < C; c++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                in[c * H * W + y * W + x] = (x % 256) / 255.0f * 0.5f + (y % 256) / 255.0f * 0.25f + c * 0.05f;

    double tot = 0;
    ncnn::Mat out;
    for (int i = 0; i < iters + 2; i++) {
        double t0 = now_ms();
        ncnn::Extractor ex = net.create_extractor();
        ex.set_light_mode(false);
        if (ex.input(in_blob, in) != 0) { printf("input failed\n"); return 1; }
        if (ex.extract(out_blob, out) != 0) { printf("extract failed\n"); return 1; }
        double t1 = now_ms();
        if (i >= 2) tot += t1 - t0;
    }
    double sum = 0, mn = 1e30, mx = -1e30;
    int64_t n = (int64_t)out.w * out.h * out.c;
    float* p = (float*)out.data;
    /* out may be fp16-packed when fp16 storage is on; convert via ncnn Mat access */
    for (int64_t i = 0; i < n; i++) {
        float v = p[i];
        sum += v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    printf("ncnn %s %dx%d->%dx%d: avg %.2f ms/iter out mean=%.6f min=%.4f max=%.4f (shape %dx%dx%d)\n",
           fp16 ? "fp16" : "fp32", W, H, out.w, out.h, tot / iters, sum / n, mn, mx, out.w, out.h, out.c);
    return 0;
}
