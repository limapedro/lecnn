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

/* INT4 weight-only quantization (the RDNA3 path: no native INT4 ALU exists,
 * weights are packed 2-per-byte and unpacked+dequantized in-shader).
 * Symmetric per-output-channel: scale[c]=max|w[c]|/7, q in [-7,7],
 * packed two values per byte (even index = low nibble, 4-bit two's complement). */
lecnn_status lecnn_quantize_int4_per_channel(const float* w, int64_t numel,
                                             uint32_t cout, uint8_t* packed_out,
                                             float* scales_out);
void lecnn_dequantize_int4_per_channel(const uint8_t* packed, int64_t numel,
                                       uint32_t cout, const float* scales,
                                       float* dequant_out);
double lecnn_quantize_int4_roundtrip_max_error(const float* w, int64_t numel, uint32_t cout);
#ifdef __cplusplus
}
#endif
