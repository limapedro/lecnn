#pragma once
#include "lecnn/backend.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Native .lecnn binary format: header, slots (+weight data), nodes.
 * See docs/FORMAT.md. Format version 4, F32/F16/INT4 weights, NCHW. */
lecnn_status lecnn_model_save(const lecnn_graph* graph, const char* path);
lecnn_status lecnn_model_load(lecnn_graph** out, const char* path);

/* Build the ESPCN super-resolution graph:
 * Conv(3->c1) ReLU Conv(c1->c2) ReLU Conv(c2->3*r^2) PixelShuffle(r)
 * Weights are deterministic pseudo-random (seed) — replace via load/save
 * or by overwriting slot data for real trained weights.
 * Input/output slot shapes are inferred per execution from the input. */
lecnn_status lecnn_model_build_espcn(lecnn_graph** out, uint32_t scale,
                                     uint32_t c1, uint32_t c2, uint32_t seed);

/* Append Conv(cin->cout, k, groups, fused ReLU?) with deterministic weights.
 * Depthwise conv is groups==cin==cout. Exposed for building custom CNNs. */
lecnn_status lecnn_graph_add_conv(lecnn_graph* g, uint32_t in, uint32_t cin, uint32_t cout,
                                  uint32_t k, uint32_t groups, uint32_t relu,
                                  uint32_t* seed, uint32_t* out_slot);

/* Append channel-axis (axis=1) concatenation of two activations. */
lecnn_status lecnn_graph_add_concat(lecnn_graph* g, uint32_t a, uint32_t b, uint32_t* out_slot);

/* Append an EDSR-style residual block:
 *   y = input + Conv3x3(ReLU(Conv3x3(input)))   (channels preserved)
 * `channels` is authoritative (input slot shape may be a placeholder). */
lecnn_status lecnn_model_add_residual_block(lecnn_graph* g, uint32_t input,
                                            uint32_t channels, uint32_t* seed,
                                            uint32_t* out_slot);

/* EDSR-lite super-resolution graph:
 * Conv(3->C) [ResidualBlock x N] Conv(C->3*r^2) PixelShuffle(r) */
lecnn_status lecnn_model_build_residual_sr(lecnn_graph** out, uint32_t scale,
                                           uint32_t channels, uint32_t blocks,
                                           uint32_t seed);

/* Append one ESRGAN RRDB block (5 convs, dense concats, residual scale beta
 * folded into the last conv's weights):
 *   out = x + beta * Conv3x3(concat(x, lrelu(conv), lrelu(conv), ...))        */
lecnn_status lecnn_model_add_rrdb_block(lecnn_graph* g, uint32_t input,
                                        uint32_t channels, float beta, float leak,
                                        uint32_t* seed, uint32_t* out_slot);

/* ESRGAN generator (inference graph):
 * Conv(3->C) [RRDB x N] Conv(C->C) +skip Conv/PixelShuffle x log2(scale)
 * Conv(C->3). scale must be 2 or 4. Deterministic seeded weights. */
lecnn_status lecnn_model_build_esrgan(lecnn_graph** out, uint32_t scale,
                                      uint32_t channels, uint32_t blocks,
                                      uint32_t seed);
#ifdef __cplusplus
}
#endif
