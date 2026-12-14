#pragma once
#include "lecnn/tensor.h"
#include "lecnn/graph.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lecnn_backend_kind {
    LECNN_BACKEND_CPU = 0,
    LECNN_BACKEND_VULKAN = 1,
    LECNN_BACKEND_ROCM = 2,
} lecnn_backend_kind;

typedef struct lecnn_context lecnn_context;

/* If a Vulkan context is requested but no device exists, create fails. */
lecnn_status lecnn_context_create(lecnn_context** out, lecnn_backend_kind backend);
void lecnn_context_destroy(lecnn_context* ctx);
lecnn_backend_kind lecnn_context_backend(const lecnn_context* ctx);
/* e.g. "AMD Radeon RX 7600 (Vulkan 1.4)", "CPU reference". buf may be NULL. */
const char* lecnn_context_device_name(const lecnn_context* ctx);
/* Wall time (ms) of the last graph_execute (includes host sync for Vulkan). */
double lecnn_context_last_execute_ms(const lecnn_context* ctx);
/* GPU-side time (ms) of the last Vulkan batch (0 for CPU / unavailable). */
double lecnn_context_last_gpu_ms(const lecnn_context* ctx);

/* Execute graph: input host data is read from graph slot `input_slot`
 * (caller sets shape + data), output host data lands in `output_slot`.
 * Intermediate memory is planned/reused inside; no per-node allocation
 * escapes except the returned output tensor data. */
lecnn_status lecnn_graph_execute(lecnn_context* ctx, lecnn_graph* graph);
/* Forward pass that RETAINS all intermediate activations (host copies in
 * slots) for a subsequent backward pass. Used by the trainer. */
lecnn_status lecnn_graph_forward_save(lecnn_context* ctx, lecnn_graph* graph);

#ifdef __cplusplus
}
#endif
