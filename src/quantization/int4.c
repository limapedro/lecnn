#include "lecnn/quantization.h"
#include <math.h>
static int unpack_nibble(const uint8_t* p, int64_t i) {
    uint8_t b = p[i >> 1];
    int v = (i & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
    return v >= 8 ? v - 16 : v;
}
lecnn_status lecnn_quantize_int4_per_channel(const float* w, int64_t numel, uint32_t cout, uint8_t* packed_out, float* scales_out) {
    if (!w || !packed_out || !scales_out || cout == 0 || numel <= 0 || numel % cout) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t per = numel / cout;
    int64_t nbytes = (numel + 1) / 2;
    memset(packed_out, 0, (size_t)nbytes);
    for (uint32_t c = 0; c < cout; c++) {
        float mx = 0.0f;
        for (int64_t i = 0; i < per; i++) { float a = fabsf(w[c * per + i]); if (a > mx) mx = a; }
        float scale = mx > 0 ? mx / 7.0f : 1.0f;
        scales_out[c] = scale;
        for (int64_t i = 0; i < per; i++) {
            long q = lroundf(w[c * per + i] / scale);
            if (q > 7) q = 7; if (q < -7) q = -7;
            int64_t idx = c * per + i;
            uint8_t nib = (uint8_t)((uint32_t)q & 0xFu);
            if (idx & 1) packed_out[idx >> 1] |= (uint8_t)(nib << 4);
            else packed_out[idx >> 1] |= nib;
        }
    }
    return LECNN_OK;
}
void lecnn_dequantize_int4_per_channel(const uint8_t* packed, int64_t numel, uint32_t cout, const float* scales, float* out) {
    if (!packed || !scales || !out || cout == 0) return;
    int64_t per = numel / (int64_t)cout;
    for (int64_t i = 0; i < numel; i++) out[i] = (float)unpack_nibble(packed, i) * scales[i / per];
}
double lecnn_quantize_int4_roundtrip_max_error(const float* w, int64_t numel, uint32_t cout) {
    if (!w || cout == 0) return 0;
    uint8_t* p = (uint8_t*)malloc((size_t)((numel + 1) / 2));
    float* s = (float*)malloc(cout * sizeof(float));
    float* d = (float*)malloc((size_t)numel * sizeof(float));
    if (!p || !s || !d) { free(p); free(s); free(d); return -1; }
    lecnn_quantize_int4_per_channel(w, numel, cout, p, s);
    lecnn_dequantize_int4_per_channel(p, numel, cout, s, d);
    double mx = 0; for (int64_t i = 0; i < numel; i++) { double e = fabs((double)w[i] - d[i]); if (e > mx) mx = e; }
    free(p); free(s); free(d);
    return mx;
}
