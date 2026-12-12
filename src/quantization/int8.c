#include "lecnn/quantization.h"
#include <math.h>
lecnn_status lecnn_quantize_int8_per_channel(const float* w, int64_t numel, uint32_t cout, int8_t* q, float* scales) {
    if (!w || !q || !scales || cout == 0 || numel <= 0 || numel % cout) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t per = numel / cout;
    for (uint32_t c = 0; c < cout; c++) {
        float mx = 0.0f;
        for (int64_t i = 0; i < per; i++) { float a = fabsf(w[c * per + i]); if (a > mx) mx = a; }
        float scale = mx > 0 ? mx / 127.0f : 1.0f;
        scales[c] = scale;
        for (int64_t i = 0; i < per; i++) {
            float v = w[c * per + i] / scale;
            long iv = lroundf(v);
            if (iv > 127) iv = 127; if (iv < -127) iv = -127;
            q[c * per + i] = (int8_t)iv;
        }
    }
    return LECNN_OK;
}
void lecnn_dequantize_int8_per_channel(const int8_t* q, int64_t numel, uint32_t cout, const float* scales, float* out) {
    if (!q || !scales || !out || cout == 0) return;
    int64_t per = numel / (int64_t)cout;
    for (int64_t i = 0; i < numel; i++) out[i] = (float)q[i] * scales[i / per];
}
double lecnn_quantize_roundtrip_max_error(const float* w, int64_t numel, uint32_t cout) {
    if (!w || cout == 0) return 0;
    int8_t* q = (int8_t*)malloc((size_t)numel);
    float* s = (float*)malloc(cout * sizeof(float));
    float* d = (float*)malloc((size_t)numel * sizeof(float));
    if (!q || !s || !d) { free(q); free(s); free(d); return -1; }
    lecnn_quantize_int8_per_channel(w, numel, cout, q, s);
    lecnn_dequantize_int8_per_channel(q, numel, cout, s, d);
    double mx = 0; for (int64_t i = 0; i < numel; i++) { double e = fabs((double)w[i] - d[i]); if (e > mx) mx = e; }
    free(q); free(s); free(d);
    return mx;
}
