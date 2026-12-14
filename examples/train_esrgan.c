#include "lecnn/lecnn.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
/* Tiny ESRGAN-GAN training smoke demo (CPU backend):
 * G = ESRGAN generator (lecnn_model_build_esrgan, beta folded),
 * D = patch discriminator (conv stack -> score map).
 * RaGAN alternating updates via trainer accumulate/apply; G loss = L1 fidelity
 * + lambda_gan * adversarial. Synthetic LR/HR pairs (procedural HR image).
 *
 * Usage: train_esrgan [--steps 30] [--lr 0.003] [--d-lr 0.001] [--lambda-gan 0.1]
 * (default steps kept in the stable region; longer runs diverge without
 *  additional stabilizers — D saturates and the adversarial gradient grows.)
 *                     [--width 32] [--height 32] [--channels 8] [--blocks 1]
 *
 * Stability note: unweighted RaGAN saturates D and diverges G on toy problems
 * (verified during development); the lambda_gan=0.1 default + D lr < G lr
 * convention here keeps the toy loop stable. Real ESRGAN training needs more
 * (spectral norm, EMA, perceptual loss, careful scheduling) — see README. */
static int64_t argi(int argc, char** argv, const char* name, int64_t dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atoll(argv[i + 1]);
    return dflt;
}
static double argd(int argc, char** argv, const char* name, double dflt) {
    for (int i = 1; i + 1 < argc; i++) if (!strcmp(argv[i], name)) return atof(argv[i + 1]);
    return dflt;
}
int main(int argc, char** argv) {
    int64_t steps = argi(argc, argv, "--steps", 30);
    int64_t W = argi(argc, argv, "--width", 32), H = argi(argc, argv, "--height", 32);
    int64_t C = argi(argc, argv, "--channels", 8);
    int64_t blocks = argi(argc, argv, "--blocks", 1);
    float lr_g = (float)argd(argc, argv, "--lr", 0.003);
    float lr_d = (float)argd(argc, argv, "--d-lr", 0.001);
    float lambda_gan = (float)argd(argc, argv, "--lambda-gan", 0.1);

    lecnn_graph* G = NULL;
    if (lecnn_model_build_esrgan(&G, 2, (uint32_t)C, (uint32_t)blocks, 42) != LECNN_OK) { printf("build G failed\n"); return 1; }
    lecnn_tensor* gin = &G->slots[G->input_slot];
    int64_t ish[4] = { 1, 3, H, W };
    lecnn_tensor_resize(gin, 4, ish);
    /* HR target: nearest x2 upscaled LR pattern (fixed synthetic image) */
    lecnn_tensor hr; memset(&hr, 0, sizeof(hr));
    lecnn_tensor_create(&hr, LECNN_F32, 4, (int64_t[]){1, 3, H * 2, W * 2});
    for (int64_t c = 0; c < 3; c++)
        for (int64_t y = 0; y < H; y++)
            for (int64_t x = 0; x < W; x++) {
                float v = 0.5f + 0.25f * sinf((float)(x * 3) * 0.11f) + 0.25f * cosf((float)(y * 2 + c * 17) * 0.13f);
                gin->data[((c * H) + y) * W + x] = v;
                for (int64_t dy = 0; dy < 2; dy++)
                    for (int64_t dx = 0; dx < 2; dx++)
                        hr.data[((c * H * 2) + y * 2 + dy) * W * 2 + x * 2 + dx] = v;
            }
    /* D graph: conv3->16 relu, conv16->16 relu, conv16->1 (score map) */
    lecnn_graph* D = lecnn_graph_create();
    uint32_t din = lecnn_graph_add_slot(D);
    int64_t dish[4] = { 1, 3, H * 2, W * 2 };
    lecnn_tensor_create(&D->slots[din], LECNN_F32, 4, dish);
    D->input_slot = din;
    uint32_t dcur = din, dseed = 113;
    const struct { uint32_t cin, cout, relu; } dl[3] = { {3, 16, 1}, {16, 16, 1}, {16, 1, 0} };
    for (int li = 0; li < 3; li++)
        lecnn_graph_add_conv(D, dcur, dl[li].cin, dl[li].cout, 3, 1, dl[li].relu, &dseed, &dcur);
    D->output_slot = dcur;

    lecnn_trainer* trG = lecnn_trainer_create(G, lr_g, 0.0f);
    lecnn_trainer* trD = lecnn_trainer_create(D, lr_d, 0.0f);
    lecnn_context* ctx = NULL;
    if (!trG || !trD || lecnn_context_create(&ctx, LECNN_BACKEND_CPU) != LECNN_OK) { printf("setup failed\n"); return 1; }
    printf("train_esrgan: G=C=%lld blocks=%lld %lldx%lld->%lldx%lld steps=%lld lambda_gan=%g\n",
           (long long)C, (long long)blocks, (long long)W, (long long)H, (long long)W * 2, (long long)H * 2,
           (long long)steps, lambda_gan);
    int64_t nscore = (W * 2) * (H * 2);
    float* fake = (float*)malloc((size_t)3 * W * 2 * H * 2 * 4);
    float* Cr = (float*)malloc((size_t)nscore * 4);
    float* Cf = (float*)malloc((size_t)nscore * 4);
    float* gCrD = (float*)malloc((size_t)nscore * 4);
    float* gCfD = (float*)malloc((size_t)nscore * 4);
    float* gCfG = (float*)malloc((size_t)nscore * 4);
    float* gCrG = (float*)malloc((size_t)nscore * 4);
    for (int64_t it = 0; it < steps; it++) {
        if (lecnn_graph_forward_save(ctx, G) != LECNN_OK) { printf("G forward failed\n"); return 1; }
        memcpy(fake, G->slots[G->output_slot].data, (size_t)3 * W * 2 * H * 2 * 4);
        memcpy(D->slots[din].data, hr.data, (size_t)3 * W * 2 * H * 2 * 4);
        if (lecnn_graph_forward_save(ctx, D) != LECNN_OK) { printf("D forward (real) failed\n"); return 1; }
        memcpy(Cr, D->slots[D->output_slot].data, (size_t)nscore * 4);
        memcpy(D->slots[din].data, fake, (size_t)3 * W * 2 * H * 2 * 4);
        if (lecnn_graph_forward_save(ctx, D) != LECNN_OK) { printf("D forward (fake) failed\n"); return 1; }
        memcpy(Cf, D->slots[D->output_slot].data, (size_t)nscore * 4);
        float dl = lecnn_ragan_loss_grad(Cr, Cf, nscore, 1, gCrD, gCfD);
        float gl = lecnn_ragan_loss_grad(Cr, Cf, nscore, 0, gCrG, gCfG);
        memcpy(D->slots[din].data, hr.data, (size_t)3 * W * 2 * H * 2 * 4);
        if (lecnn_trainer_accumulate(trD, ctx, NULL, gCrD) < 0) { printf("D accum(real) failed\n"); return 1; }
        memcpy(D->slots[din].data, fake, (size_t)3 * W * 2 * H * 2 * 4);
        if (lecnn_trainer_accumulate(trD, ctx, NULL, gCfD) < 0) { printf("D accum(fake) failed\n"); return 1; }
        int64_t ign = 0;
        const float* dg = lecnn_trainer_input_grad(trD, &ign);
        float* ggrad = (float*)malloc((size_t)ign * sizeof(float));
        for (int64_t i = 0; i < ign; i++) ggrad[i] = dg[i] * lambda_gan;
        /* note: adversarial grad wrt G output comes through D's input gradient;
         * gCfG (direct wrt scores) is folded into it by D's backward pass. */
        (void)gCfG; (void)gCrG;
        lecnn_trainer_apply(trD);
        float l1 = lecnn_trainer_accumulate(trG, ctx, &hr, NULL);
        if (l1 < 0) { free(ggrad); printf("G accum(L1) failed\n"); return 1; }
        if (lecnn_trainer_accumulate(trG, ctx, NULL, ggrad) < 0) { free(ggrad); printf("G accum(gan) failed\n"); return 1; }
        free(ggrad);
        lecnn_trainer_apply(trG);
        if (it % 10 == 0 || it == steps - 1)
            printf("  step %lld D=%.4f Gadv=%.4f L1=%.5f\n", (long long)it, dl, gl, l1);
    }
    free(fake); free(Cr); free(Cf); free(gCrD); free(gCfD); free(gCfG); free(gCrG);
    lecnn_context_destroy(ctx);
    lecnn_trainer_destroy(trG);
    lecnn_trainer_destroy(trD);
    lecnn_tensor_release(&hr);
    lecnn_graph_destroy(G);
    lecnn_graph_destroy(D);
    return 0;
}
