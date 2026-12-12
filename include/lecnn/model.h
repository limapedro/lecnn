#pragma once
#include "lecnn/backend.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Native .lecnn binary format: header, slots (+weight data), nodes.
 * See docs/FORMAT.md. v0.1 = version 1, F32 weights, NCHW. */
lecnn_status lecnn_model_save(const lecnn_graph* graph, const char* path);
lecnn_status lecnn_model_load(lecnn_graph** out, const char* path);

/* Build the ESPCN super-resolution graph:
 * Conv(3->c1) ReLU Conv(c1->c2) ReLU Conv(c2->3*r^2) PixelShuffle(r)
 * Weights are deterministic pseudo-random (seed) — replace via load/save
 * or by overwriting slot data for real trained weights.
 * Input/output slot shapes are inferred per execution from the input. */
lecnn_status lecnn_model_build_espcn(lecnn_graph** out, uint32_t scale,
                                     uint32_t c1, uint32_t c2, uint32_t seed);
#ifdef __cplusplus
}
#endif
