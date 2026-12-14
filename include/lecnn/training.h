#pragma once
#include "lecnn/tensor.h"
#include "lecnn/graph.h"
#include "lecnn/backend.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Training primitives — CPU reference implementations in v0.1.
 * Vulkan backward kernels + graph autograd are Phase 7 (see README roadmap).
 * The signatures below are the contract those kernels will implement. */

/* grad_input[i] = grad_out[i] * (in[i] > 0 ? 1 : alpha); in may equal grad_input base only if distinct buffers. */
void lecnn_backward_relu(const float* input, const float* grad_out, float* grad_input,
                         int64_t numel, float alpha);
/* Inverse of PixelShuffle: [N,C*r*r,H,W] -> [N,C,H*r,W*r]. */
lecnn_status lecnn_backward_pixelshuffle(const float* grad_out, int64_t n, int64_t c,
                                         int64_t hout, int64_t wout, uint32_t r,
                                         float* grad_input);
/* Conv backward (naive reference): grad wrt input, weight, bias. Any output may be NULL.
 * Shapes must match the forward lecnn_cpu_conv2d call. */
lecnn_status lecnn_backward_conv2d(const lecnn_tensor* input, const lecnn_tensor* weight,
                                   const lecnn_tensor* grad_out,
                                   lecnn_tensor* grad_input, lecnn_tensor* grad_weight,
                                   lecnn_tensor* grad_bias,
                                   uint32_t stride_h, uint32_t stride_w,
                                   int32_t pad_h, int32_t pad_w, uint32_t groups);
/* L1 loss over numel; grad_out filled with sign(pred-target)/numel if non-NULL. */
float lecnn_l1_loss_grad(const float* pred, const float* target, int64_t numel, float* grad_out);

typedef struct lecnn_adamw lecnn_adamw;
lecnn_adamw* lecnn_adamw_create(int64_t num_params, float lr, float beta1, float beta2,
                                float eps, float weight_decay);
void lecnn_adamw_destroy(lecnn_adamw* opt);
/* In-place AdamW step on params with grads. timestep starts at 1. */
void lecnn_adamw_step(lecnn_adamw* opt, float* params, const float* grads);

/* Graph-level trainer (mixed precision by design):
 * - master weights are FP32 (one AdamW per weight/bias slot);
 * - each step packs master -> compute slots (F32 copy, or FP16 pack when the
 *   slot dtype is F16 — the FP16-default training path), runs forward_save,
 * - backpropagates in FP32 through the saved activations (F32 activation
 *   slots required; F16 inputs are dequantized on the fly),
 * - AdamW-steps the masters. Returns the L1 loss, or -1 on error.
 * The graph input slot must already hold this step's input; `target` is the
 * desired output-slot values (F32, same shape as the graph output). */
typedef struct lecnn_trainer lecnn_trainer;
lecnn_trainer* lecnn_trainer_create(lecnn_graph* graph, float lr, float weight_decay);
void lecnn_trainer_destroy(lecnn_trainer* tr);
float lecnn_trainer_step(lecnn_trainer* tr, lecnn_context* ctx, const lecnn_tensor* target);

typedef enum lecnn_loss_kind {
    LECNN_LOSS_L1 = 0,
    LECNN_LOSS_MSE = 1,
    LECNN_LOSS_CHARBONNIER = 2,
} lecnn_loss_kind;
void lecnn_trainer_set_loss(lecnn_trainer* tr, lecnn_loss_kind kind, float eps);
/* Forward+backward accumulating param grads WITHOUT the optimizer step.
 * Exactly one of target / grad_out must be non-NULL: target seeds the loss
 * gradient; grad_out (numel = output numel) seeds externally (GAN chaining). */
float lecnn_trainer_accumulate(lecnn_trainer* tr, lecnn_context* ctx,
                               const lecnn_tensor* target, const float* grad_out);
void lecnn_trainer_apply(lecnn_trainer* tr); /* AdamW step + zero param grads */
/* Grad wrt the graph input from the last accumulate (NULL if none). */
const float* lecnn_trainer_input_grad(const lecnn_trainer* tr, int64_t* numel_out);

/* Loss helpers (grad_out may be NULL). */
float lecnn_mse_loss_grad(const float* pred, const float* target, int64_t n, float* grad_out);
float lecnn_charbonnier_loss_grad(const float* pred, const float* target, int64_t n, float eps, float* grad_out);
/* Relativistic average GAN (RaGAN) losses over per-element scores Cr, Cf.
 * for_discriminator=1: L_D = 2*mean(softplus(-(Cr-Cf))); else
 * L_G = 2*mean(softplus(Cr-Cf)). Fills grads wrt Cr/Cf (either may be NULL). */
float lecnn_ragan_loss_grad(const float* Cr, const float* Cf, int64_t n,
                            int for_discriminator, float* grad_Cr, float* grad_Cf);
#ifdef __cplusplus
}
#endif
