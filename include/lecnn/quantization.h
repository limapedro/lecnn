#pragma once
#include "lecnn/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif
/* v0.1 quantization utilities (CPU reference; INT8 kernels are Phase 5).
 * Symmetric per-output-channel quantization for a conv weight [Cout,Cin,..]:
 * scale[c] = max|w[c]| / 127, q = round(w/scale) clamped to [-127,127]. */
/* quant_out must hold numel bytes (int8). scales_out holds Cout floats. */
lecnn_status lecnn_quantize_int8_per_channel(const float* w, int64_t numel,
                                             uint32_t cout, int8_t* quant_out,
                                             float* scales_out);
/* dequant_out[c][...] = quant * scales[per-channel index by stride]. */
void lecnn_dequantize_int8_per_channel(const int8_t* q, int64_t numel,
                                       uint32_t cout, const float* scales,
                                       float* dequant_out);
/* Max absolute error of a round trip; useful in tests/tools. */
double lecnn_quantize_roundtrip_max_error(const float* w, int64_t numel, uint32_t cout);
#ifdef __cplusplus
}
#endif
