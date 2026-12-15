# 03 — INT8/INT4 integration plan for LeCNN

**Scope:** design only; no code changed. All claims verified against the
tree at `E:\2027\DeepLearning\lecnn` with `file:line` citations.
Target: Vulkan backend, RX 7600 (RDNA3, gfx1102-class, wave32-forced).

**Measured anchors used throughout** (`README.md:52-59`, 1×64×128×128):

| Path | 3×3 dense | 1×1 |
|---|---|---|
| FP32 SGEMM implicit | 0.85 ms | 0.78 ms |
| FP16 implicit GEMM | 0.67 ms | 0.22 ms |
| INT8×INT8 implicit GEMM | **0.47 ms** | — |
| INT4×INT8 implicit GEMM | 0.61 ms | **0.14 ms** |

i.e. on compute-bound 3×3, INT8 = 1.8× vs FP32 and 1.4× vs FP16; INT4×INT8
(unpack-to-INT8) is *slower* than INT8 there (0.61 vs 0.47 ms) but 5.6× vs
FP32 on 1×1. These three numbers drive every policy decision below.

---

## 1. Current state inventory

### 1.1 What exists

- **CPU quantizers (weights only, symmetric per-output-channel,
  max-abs):** INT8 `scale[c]=max|w[c]|/127`, clamp [−127,127]
  (`src/quantization/int8.c:3-19`, declared `include/lecnn/quantization.h:11-13`);
  INT4 `scale[c]=max|w[c]|/7`, clamp [−7,7], 2-per-byte host packing, even
  index = low nibble (`src/quantization/int4.c:8-28`). Matching CPU
  dequantizers (`int8.c:20-24`, `int4.c:29-33`) are the golden oracle.
- **Dtypes:** `LECNN_I8`, `LECNN_U8`, `LECNN_I4` (packed, 2/byte)
  (`include/lecnn/tensor.h:21-29`). `LECNN_FP8/FP4` exist as enum values
  only — no kernels.
- **Scales storage:** `lecnn_tensor.scales` + `num_scales` +
  `LECNN_TENSOR_HAS_SCALES` flag (`tensor.h:40,54-55`), cap
  `LECNN_MAX_SCALES 4096` (`tensor.h:43`). Persisted in `.lecnn` v5:
  header writes `num_scales` then `nsc` floats per slot
  (`src/core/model.c:22-24`), load at `model.c:56-62`;
  `docs/FORMAT.md:22-23` documents this (INT4 example). Scales are written
  for *every* slot but weight payload bytes only for `LECNN_TENSOR_WEIGHT`
  slots (`model.c:19`) — so an activation slot's scale survives save/load,
  its (transient) data does not. That asymmetry is fine and should be kept.
- **GPU kernels:**
  - Fused INT4×INT8 and INT8×INT8 implicit-GEMM conv, wave32-direct
    accumulator epilogue (`shaders/gemm/gemm_int4_conv_w32.comp`,
    `gemm_int8_conv_w32.comp`; dispatch `src/backend/vulkan/vk_backend.c:865-908`).
    Epilogue: `v = float(acc) * (act_scale * ws[r]) + bias[r]`, optional
    ReLU, **output is FP32** (`gemm_int4_conv_w32.comp:28-37`).
  - Wave64 two-kernel variants → INT32 scratch + `dequant_i32.comp`
    (same formula, `shaders/elementwise/dequant_i32.comp:14-15`).
  - Naive scalar INT4-weight × FP32-act conv: nibble dequant in-shader,
    FP32 accumulate (`shaders/convolution/conv_int4.comp:4-6,47`).
  - No INT8-activation-producing kernel, no quantize/requantize shader,
    no `convert_*_to_i8` / `convert_i8_to_*` (only F32↔F16 converts,
    `vk_backend.c:841-850`).

### 1.2 Dtype-combination matrix (Vulkan path, `src/core/executor.c`)

Conv dispatch is weight-dtype-driven. Activation normalization happens
*before* the switch but only for F32↔F16 (`executor.c:304-317`): F16 weights
+ F32 acts → scratch F32→F16 convert; non-F16 weights + F16 acts → scratch
F16→F32 convert. **There is no I8 normalization branch** — an I8 weight with
F32/F16 activations goes straight to the branches below.

| Weights | Activations | Path | Citation |
|---|---|---|---|
| F32 | F32 | direct/tiled/dilated FP32 conv | `executor.c:506-525` |
| F32 | F16→F32 scratch | same (in-place convert) | `executor.c:308-312` |
| F16 | F16 | coop 1×1 → implicit GEMM → tiled → direct; else CPU fallback | `executor.c:318-399` |
| F16 | F32→F16 scratch | same | `executor.c:304-307` |
| **I4** | **I8** (+`scales[0]≥1`, N=1, stride 1, dilation≤1, groups≤1) | fused coop GEMM if `cout%64==0 && hwout%64==0 && ktot%16==0`, else **CPU dequant fallback** | gate `executor.c:429-437`; shape gate `vk_backend.c:874` |
| I4 | I8 but ineligible (N>1, no scale, bad shape) **or dilation>1** | **CPU**: flush batch, download, dequant weights+acts, `lecnn_cpu_conv2d_dil`, re-upload | `executor.c:438-457` |
| I4 | F32 (or F16→F32 scratch) | naive `conv_int4.comp` (scalar, FP32 accum) — **no coopmat** | `executor.c:459-463` |
| **I8** | **I8** (+scale, N=1, stride 1, dilation≤1) | fused coop GEMM (same shape gates) | `executor.c:477-485`, `vk_backend.c:896` |
| I8 | I8 ineligible / F32 / F16 | **CPU dequant fallback — unconditionally, no GPU kernel exists** | `executor.c:486-504` |
| I8/I4 | any, `bias==UINT32_MAX` or `num_scales<cout` | hard error `LECNN_ERR_INVALID_ARGUMENT` | `executor.c:402,466` |

CPU-backend path mirrors this oracle-style: I4 (`executor.c:909-923`) and
I8 (`executor.c:924-938`) weights are dequantized to F32 temps and run
through the FP32 reference conv; I8 activations are dequantized with
**`scales[0]` only** (`executor.c:191-195`) — per-tensor activation scale
is the only representation the CPU oracle understands.

### 1.3 The latency cliffs

1. **Chain break after one quantized layer (the big one).** The fused
   kernels' epilogue writes FP32 (`gemm_int4_conv_w32.comp:36`). `infer()`
   never sets an output slot's dtype from the weight dtype
   (`executor.c:60-68` — it only resizes shape; dtype is whatever the slot
   was created with, F32 by default). So layer *n+1* of an INT8/INT4 chain
   sees FP32 activations: I4 weights degrade to the scalar naive kernel,
   I8 weights degrade to a full CPU round-trip (download → dequant → CPU
   conv → upload, `executor.c:490-499`). A 50-layer quantized graph today
   would run 1 layer on GPU and 49 on CPU.
2. **Shape cliff:** `cout%64`, `hwout%64`, `ktot%16` (`vk_backend.c:874,896`)
   — stride-2 downsample layers, odd tail channels (e.g. cout=3 output
   conv), small feature maps all fall to CPU. FP16 has tiled/direct
   fallbacks with weaker gates (`executor.c:355-380`); INT8/INT4 have none.
   Note `ktot%16` is lax vs the shader's K-tile of 64 — the load loop
   zero-fills (`gemm_int4_conv_w32.comp:49`), so the gate could be relaxed
   to `ktot%16` deliberately, but `cout/hwout%64` is structural (64×64 tile).
3. **Batch cliff:** fused path requires `N==1` (`executor.c:430,478`).
   Batched inference silently goes CPU for I8, naive for I4.
4. **Elementwise cliff:** every non-conv op treats buffers as FP32 —
   ReLU (`shaders/elementwise/relu.comp:3,8`), pool
   (`shaders/elementwise/pool.comp:4-5`), add/mul/act/GAP shaders are
   `float[]`. An I8 tensor fed to any of them is reinterpreted garbage;
   executor only splices F16↔F32 scratch converts around *some* ops
   (`executor.c:560-842`), never I8. Even if a conv emitted I8, the next
   ReLU would corrupt it.
5. **Stale-buffer bug (latent):** I4 packed weights and weight scales are
   uploaded only when `device_buffer==NULL` (`executor.c:406-428`) with no
   `version` check, unlike `upload_weight()` (`executor.c:168-179`) used for
   I8 weights. Re-quantizing a weight in place (PTQ pass after load,
   trainer pack step) would silently keep the old device copy. Must fix
   before any requantization workflow.

### 1.4 Activation quantization state: effectively absent

- **No producer.** Nothing in `src/` writes an I8 activation tensor except
  tests/benchmarks hand-filling slots: `tests/test_correctness.c:418-434`
  (scale hardcoded 0.01) and `tools/lecnn_benchmark.c:336-339,509-512`.
  There is no quantize op, no conversion kernel, no calibration code
  anywhere (grep for `calibrat`/`fake`/`requant` in `src/` returns only the
  fallback comments above).
- **Representation that does exist:** per-tensor symmetric scale,
  zero-point implicitly 0, stored as `scales[0]`/`num_scales=1` on the
  activation slot, passed to kernels as a single float push constant
  (`executor.c:434,482`; shader `p.act_scale`). Per-channel activation
  scales are *representable* in the tensor struct but every consumer
  ignores all but `[0]`.
- **Who inserts scales/dequants between layers today: nobody.** The
  executor's dtype normalization (`executor.c:304-317`) handles only
  F16↔F32. Dequantization exists only inside conv epilogues (fused:
  `act_scale × ws[oc]`) and in CPU fallbacks. Requantization between
  mismatched scales does not exist in any form.

### 1.5 Why native INT4 WMMA is not the plan

`docs/hardware/INT4_VULKAN.md:17-20,37-45`: no `VK_COMPONENT_TYPE_SINT4/UINT4`
in Vulkan 1.4.363 headers, no feature bit, no extension; the hand-built
`SPV_INTEL_int4` probe crashes AMDVLK at pipeline creation
(`INT4_VULKAN.md:57-73`). The current unpack-to-INT8-in-LDS design
(`gemm_int4_conv_w32.comp:49-55`: nibble → sign-extend → `int8_t` in
shared `As[]`, `coopMatMulAdd` over INT8→INT32 at `:100`) is the correct
and only shippable strategy on this driver — it matches llama.cpp's
RDNA3 INT8-coopmat1 approach (`INT4_VULKAN.md:399-418`). RDNA3 IU4 would
double matrix throughput (1024 vs 512 FLOPS/clk/CU, `INT4_VULKAN.md:434-435`)
but only matters for compute-bound dense GEMM — exactly where INT4 already
loses to INT8 today (§4).

---

## 2. PTQ pipeline design

### 2.1 Calibration hooks (new code, minimal executor surgery)

`lecnn_graph_forward_save` already downloads every intermediate activation
to host after a batched GPU run (`executor.c:220,864-871`) — that is the
calibration data tap, no new plumbing needed for the offline flow:

1. **Tool:** `tools/lecnn_calibrate.c` (or a Python driver driving
   `lecnn_run` per calibration sample — the existing
   `benchmarks/bench_models.py` pattern). Runs the FP32/FP16 graph over a
   calibration set (recommend 256–1024 representative samples; 512 default),
   collects per-slot activation histograms via `forward_save`.
2. **Observer:** per-slot running statistics — percentile-based observed
   range. v1 contract must match the existing kernel contract:
   **symmetric per-tensor, `scale = clip_range/127`** (the only thing
   `scales[0]` + `p.act_scale` can express). Asymmetric (zero-point) and
   per-channel activation scales are a v2 kernel+struct change (§3.4).
3. **Scale search:** MSE-optimal clip search over {max, 99.9th pct,
   99.99th pct} per tensor — pick the clip minimizing quantization MSE on
   the collected histogram. For ReLU-terminated tensors the lower clip is
   0 by construction (see folding rules).
4. **Graph rewrite (new host-side pass, `src/quantization/ptq.c`):**
   walks nodes in order, rewrites weight slots in place (quantize with
   existing `lecnn_quantize_int8/int4_per_channel`), sets output slots'
   dtypes + `scales[0]` per policy (§3.3), and records per-slot scales
   into the saved model (format already supports it, `model.c:22-24`).
   This pass is where BN-fold interaction is handled (§2.2).
5. **Validation:** run quantized graph CPU-vs-Vulkan (existing golden
   pattern, §6) and dump per-layer output drift vs FP32 graph. Layers
   exceeding a drift budget get demoted to FP16 (mixed-precision policy,
   §3.3) — iterate.

`forward_save` on CPU backend is free (activations already on host);
on Vulkan it costs one download of all intermediates per sample —
acceptable offline, and it exercises the exact kernels that will ship.

### 2.2 Scale propagation / folding rules per op

Notation: `s_x` = input activation scale, `sw[c]` = per-channel weight
scale, `s_y` = output activation scale chosen by calibration.
Conv integer math: `acc = Σ qx·qw` (INT32), real value
`acc · s_x · sw[c] + bias[c]`, requantized `qy = clamp(round(real/s_y))`.

| Op | Rule | Notes |
|---|---|---|
| **Conv (dense/1×1)** | Epilogue does `acc·(s_x·sw[c]) + bias[c]` then `/s_y` (§3.1). `sw[c]` absorbable post-BN-fold (below). | Bias stays FP32 in epilogue — already the case (`gemm_int4_conv_w32.comp:34`). INT32 overflow: worst case `ktot·127·127`; safe for ktot ≤ 133k symmetric (dense CNNs fine; depthwise ktot=9 trivial). |
| **BN-fold interaction** | Converter folds BN into preceding conv: `w' = w·s`, `b' = (b−mean)·s+β` (`tools/lecnn_convert.py:403-418`). **Quantize strictly after folding** — folded channels have wildly different ranges (that's the point of per-channel `sw[c]`), and pre-fold quantization would bake BN's per-channel rescale into activation ranges where per-tensor `s_y` can't follow. | Unfolded BN (ChannelAffine fallback, `lecnn_convert.py:419-424`) stays FP16/FP32 — never quantize through it in v1. |
| **ReLU / LeakyReLU** | ReLU: output range [0, max]; symmetric scale with clamp to [0,127] gives 1 extra bit vs signed — epilogue clamps negative to 0 *before* requantize (§3.1), calibration observes post-ReLU range. LeakyReLU: keep signed [−127,127], α is a float multiply on the dequantized value — force a requantize+dequantize boundary (FP32 island) in v1, or fold α into next conv's `sw` per-channel? α is scalar, can't fold into per-channel sw without changing input scale — leave as boundary. | Fused `nd->relu` already exists in epilogues. |
| **Clamp/ReLU6** | Clipping range is known exactly (`nd->alpha/beta`) → `s_y = beta/127` (or /255 if unsigned path adopted). Zero calibration error. MobileNetV2 hardswish-free ReLU6 (`docs/MODELS30.md:22`) is the friendliest quantization citizen in the zoo. | Clamp kernel is FP32 today (`executor.c:532-533`) — int-domain clamp is trivial once I8 elementwise exists (§3.2). |
| **Residual Add** | Two inputs with scales `s_a`, `s_b` → requantize both to common `s_y` (calibrated on the sum): `q = clamp(round(qa·s_a/s_y) + round(qb·s_b/s_y))`. Fixed-point ratio multipliers (§3.2) keep this in-register. `s_y` from observing the FP32 sum's range. | Add of two I8 tensors with *equal* scales is free (plain int add) — PTQ pass should snap scales to make branch adds equal where possible (scale-equalization, §2.3). |
| **Concat** | Inputs must share one scale to concat in int domain. Rule: quantize branches to a common scale = max of branch scales (sacrifice range on the smaller), or insert requantize on the smaller branch. DenseNet/RRDB heavily concat (`MODELS30.md:26,61`). | RRDB's β=0.2 residual fold (`src/core/model.c:185-194`) folds scalar into conv weights — quantize after, same as BN rule. |
| **MaxPool** | Scale-transparent: output scale = input scale, exact in int domain (max of quantized = quantize of max). Zero error. | Needs int pool kernel (§3.2); FP32 pool shader would reinterpret bytes. |
| **AvgPool / GAP** | Sum in INT32 (in int domain), divide by count, requantize with same scale: `qy = clamp(round(Σqx / n))`. Rounding (not truncation) matters; GAP output feeds Linear/Softmax usually in FP — consider FP32 boundary after GAP in v1 (GAP is bandwidth-trivial, error here propagates to logits). | `pool.comp` mode 2 is GAP; int variant §3.2. |
| **PixelShuffle/Resize/Slice/ChannelShuffle/Transpose** | Pure permutation — scale-transparent, need int-domain copies (byte copies, trivial). ESPCN/EDSR heads are PixelShuffle-terminated. | Permutation kernels are FP32-typed today; int variants are copy-only changes. |
| **Softmax/SiLU/GELU/Sigmoid/Mul (SE)** | FP32/FP16 islands in v1. SE gating (`sigmoid(FC(GAP(x)))·x`) multiplies two quantized tensors — int×int→requantize is doable but error-amplifying (§2.4); keep SE branch FP16. | Mul of activation×gate in int domain deferred to v2. |
| **Linear (classifier head)** | Last layer stays FP32/FP16 in v1 policy (§3.3). GAP→Linear in FP32 is ~free (one GEMV). | — |

### 2.3 Scale handling specifics in this codebase

- Weight scales: per-output-channel, `num_scales == cout`, device copy in
  `device_buffer2` (`executor.c:423-428,470-475`). PTQ pass writes them via
  the existing quantizers — no format change.
- Activation scales: per-tensor `scales[0]`, `num_scales=1`. The PTQ pass
  must run calibration *before* rewriting weights, because quantizing
  layer *n* changes the activation distribution at layer *n+1* (error
  compounding). Standard sequential approach: calibrate layer-by-layer,
  quantizing as it goes (each layer's observer sees the already-quantized
  predecessor's output). Implement as: repeated `forward_save` + rewrite
  per node index — O(layers) calibration runs, fine offline.
- **Scale equalization for residual adds:** when both branches' next conv
  is INT8, the PTQ pass can rescale branch *weights* per-channel so both
  branches arrive at the Add with the same `s_y` — free Add, at the cost
  of slightly worse weight quantization on one branch. Optional v1.1;
  the requantize-at-Add kernel (§3.2) makes it unnecessary, just slower
  by one pass over the tensor.

### 2.4 Accuracy risks per zoo family (`docs/MODELS30.md`)

25 of 30 models convert today (`MODELS30.md:103`); risk ranking for INT8 PTQ:

| Family (zoo #) | INT8 PTQ outlook | Why |
|---|---|---|
| VGG16-BN (7), SqueezeNet (10), GoogLeNet (11), AlexNet (12) | **Good** | Plain dense-conv stacks, BN-folded, large `ktot` averages quantization noise. AlexNet's 11×11 first conv is compute-heavy but well-conditioned. |
| ResNet-18/50, WideResNet (1–3) | **Good** (standard result) | Residual adds need the §2.2 requantize rule; bottleneck 1×1s are ideal INT8 GEMMs. First conv (7×7, cin=3) → FP16 policy exception. |
| ESPCN/SRCNN/EDSR-lite/DnCNN (25–29) | **Good–moderate** | Shallow, no BN (EDSR) or folded (DnCNN). SR is regression: PSNR, not accuracy — INT8 weight noise directly caps PSNR (~+0.1–0.3 dB loss typical; measure per §6). Output conv (cout=3·r²) stays FP16 (§3.3) — cheap insurance. |
| ESRGAN-G RRDB (28) | **Moderate** | Dense concat (2×–5× channel growth) forces common-scale concats; LeakyReLU α=0.2 boundaries. GAN generator error is perceptual — tolerant, but concat scale-snapping needs care. |
| DenseNet-121 (8) | **Moderate** | Concat-heavy feature reuse; later layers see wide concatenated inputs whose per-branch ranges differ. Common-scale concat loses range. Requantize-at-concat handles it. |
| ShuffleNetV2 (9) | **Moderate–bad** | Channel split/shuffle means branches carry disjoint channel groups; concat scale mismatch + small channel counts per branch amplify error. |
| MobileNetV2 (4) | **Moderate** | Inverted residuals: depthwise 3×3 (ktot=9, no averaging) + ReLU6 (helps). Depthwise weights have few elements per channel → per-channel scales noisy. |
| MobileNetV3-Small, MNASNet (5,14), RegNetY (13), EfficientNet-B0 (6) | **Bad for full-INT8; mixed-precision required** | SE blocks (sigmoid-gated rescale), hardswish, SiLU, depthwise — the known PTQ failure cluster. Policy: dense 1×1/3×3 in INT8, depthwise FP16, SE branches FP16 (§3.3). EfficientNet's per-channel ranges after BN-fold are extreme — per-channel weights mandatory, per-tensor acts borderline. |
| ConvNeXt-Tiny (15) | **Bad / blocked** | LayerNorm (T3, `MODELS30.md:33`), 7×7 depthwise, GELU — quantize last, after LN op lands; LN output ranges are the hard part. |
| U-Net, FCN/DeepLab (21,22,24) | **Moderate** | Skip-concat (U-Net) = concat-scale problem; segmentation heads are error-tolerant (mIoU moves slowly) but ASPP/dilated branches have no INT path at all today (§1.2 dilation cliff). |
| Fast-style (30), YOLOv5s (20) | **Moderate** / **bad** | Style: BN-unfolded paths + instance-norm-ish stats. YOLO: SiLU + SPPF concat + detection head sensitivity (small-object logits) — head stays FP16. |

**First/last layer rule (universal):** first conv (cin=3, input is
[0,1] image data — quantizing the *input* to I8 with a calibrated scale is
actually fine and standard) and the final conv/linear (cout=3 SR output,
1000-way logits) stay FP16. Cost is negligible (first/last convs are a
small fraction of FLOPs in every zoo model except SRCNN/ESPCN where the
3-conv net's first/last *are* the net — there, measure PSNR both ways;
ESPCN middle conv quantizes cleanly).

---

## 3. INT8 execution contracts to add/fix

### 3.1 Epilogue must be able to emit INT8 (the keystone change)

Current fused epilogue (`gemm_int4_conv_w32.comp:34-36`):
`c_data[...] = float(acc) * (act_scale * ws[r]) + bias[r]` (+ReLU).
New contract — add push constants `out_scale` (per-tensor v1) and an
`out_i8` flag; when set:

```
float v = float(acc) * (act_scale * ws[r]) + bias[r];
if (relu) v = max(v, 0);
q = clamp(round(v / out_scale), -127, 127);   // [0,127] if relu
out_i8[idx] = int8_t(q);
```

- Per-tensor `out_scale` = `scales[0]` of the output slot, uploaded by
  executor exactly like `act_scale` today (`executor.c:434`).
- Per-channel output scales (better accuracy, §3.4) = second push flag +
  scales buffer reuse (`device_buffer2` pattern already exists for
  weights). Recommend supporting per-channel from the start in the
  *shader* (one extra buffer bind), even if v1 PTQ only emits per-tensor —
  avoids a second round of kernel surgery.
- Same change in `gemm_int8_conv_w32.comp` epilogue and in
  `dequant_i32.comp` (add requantize mode) so the wave64 two-kernel path
  gains it too.
- Executor: when `out->dtype == LECNN_I8`, allocate the I8-sized buffer
  (already handled by size computation, `executor.c:275-276`), pass
  `out_scale`, and set `need_out_convert=0`. The existing F16-out scratch
  path (`executor.c:313-317,842`) is the template.
- CPU oracle: `tensor_to_f32` already reads I8 via `scales[0]`
  (`executor.c:191-195`) — chain output becomes consumable by CPU fallback
  and by `forward_save` download unchanged. **This one change fixes cliff
  #1 for the fused-eligible subset.**

### 3.2 Elementwise/requantize kernels (INT8 domain)

New shaders in `shaders/elementwise/`, following the convert-kernel pattern
(`vk_dispatch_convert_f32_to_f16`, `vk_backend.c:841-845`):

| Kernel | Contract | Used between |
|---|---|---|
| `quantize_i8.comp` | `q = clamp(round(x/s))`, s push float; also F16→I8 variant | graph input, FP16 island → INT8 chain |
| `dequantize_i8.comp` | `x = q·s` | INT8 chain → FP16 island/head |
| `requantize_i8.comp` | `q = clamp(round(q' · (s_in/s_out)))` — use float ratio in v1 (bandwidth-bound kernel, ALU is free); fixed-point multiplier (`M = round(s_in/s_out · 2³¹)`, int64 mul-shift) in v2 if profiling demands | mismatched-scale Add/Concat joins, pool outputs if scale changes |
| `relu_i8.comp`, `clamp_i8.comp` | int clamp/relu — trivially `max(q,0)` with scale unchanged; LeakyReLU needs float island (below) | in-chain activations |
| `add_i8.comp` | two-scale add: `clamp(round(qa·ra)+round(qb·rb))`, ratios as pushes | residual joins |
| `pool_i8.comp` | max: scale-transparent int max. avg/GAP: INT32 sum → `round(sum/n)` → clamp, same scale | downsampling in-chain |
| permutation int copies | byte-copy variants of pixelshuffle/resize/slice/shuffle/transpose kernels | SR heads, DenseNet |
| `mul_i8.comp` (v2) | `q = clamp(round(qa·qb·sa·sb/s_out))` | SE gating (deferred) |

Executor plumbing mirrors the F16 scratch-convert pattern
(`executor.c:560-842`): for each elementwise op, if input is I8, dispatch
the int variant; if mixed (one side I8, one FP32 — e.g. residual branch
not yet quantized), dequantize the I8 side to scratch FP32 rather than
requantizing the FP side (simpler, correct). Add a `LECNN_OP_QUANTIZE`/
`LECNN_OP_DEQUANTIZE` pseudo-op? **No** — keep the graph dtype-driven like
F16 today; the PTQ pass sets slot dtypes and the executor inserts
converts automatically. This matches the established design
(`README.md:143-145`: "executor auto-converts activations between dtypes
via scratch convert kernels, so mixed graphs compose").

LeakyReLU/SiLU/GELU/Sigmoid in-chain: dequantize→FP32 op→requantize
boundary (two cheap bandwidth-bound passes). Acceptable in v1; these ops
are already float-shader-bound.

### 3.3 Mixed-precision policy (which layers stay FP16/FP32)

PTQ pass tags each conv slot with a target dtype by heuristic, overridable
per-layer by the drift-budget loop (§2.1 step 5):

1. **FP32/FP16:** first conv (cin==3), last conv/linear, depthwise convs
   (groups==cin — no INT path exists, §4), any conv feeding/born-from
   SE/LN/softmax branches, LeakyReLU-adjacent SR convs in ESRGAN RRDB
   (measure first; they may demote cleanly).
2. **INT8:** dense 3×3 and 1×1 with `cout%64==0`, `N==1`, stride/dilation 1
   — the fused-eligible set. This is the bulk of FLOPs in ResNet/VGG/
   RegNet/DenseNet/SR bodies.
3. **INT4 (weights) × INT8 (acts):** 1×1 convs and depthwise-adjacent
   pointwise convs where bandwidth-bound (§4.2), and any INT8 conv in a
   size-constrained deployment profile. Never for first/last.
4. **Shape-ineligible INT8 candidates** (cout%64≠0 etc.): FP16 (has
   tiled/direct fallbacks) — do *not* accept the CPU cliff for a tail
   layer. Longer term, a tail-handling epilogue tile (§6 step 2) removes
   this demotion.

### 3.4 Contract extensions (v2, designed now, built later)

- **Asymmetric activations** (zero-point): needed for ReLU6-range tensors
  to use all 256 codes ([−128,127] signed-symmetric wastes the negative
  half post-ReLU — though the §3.1 relu-clamp to [0,127] already recovers
  the practical loss). Defer; symmetric+clamp is within 0.5 bit.
- **Per-channel activation scales:** buffer instead of push float; enables
  post-BN-fold per-channel act ranges for EfficientNet-class models.
  Shader change is small (§3.1); PTQ observer change is per-channel
  histograms. Schedule after v1 accuracy data says it's needed.
- **U8 activations:** enum exists (`tensor.h:25`); RDNA3 WMMA supports
  u8×s8 combos (probed: all sign combos → SINT32,
  `docs/hardware/INT4_VULKAN.md:95-97`). Only worth it if asymmetric lands.

### 3.5 Bandwidth wins beyond conv

The INT8 chain's real dividend is activation traffic: 4× less DRAM/L2
movement than FP32 for every elementwise/pool/permutation op between
convs (these are pure-bandwidth kernels — at 0.85 ms FP32 conv scale,
a 1×64×128×128 FP32 tensor pass costs ~4 MB read + 4 MB write; INT8
quarters that). Depthwise conv in INT8 (§4.2) is the biggest single
non-GEMM win: MobileNetV2/EfficientNet depthwise layers are
bandwidth-bound at FP32 rates comparable to dense conv time
(`README.md:58`: depthwise 3×3 FP32 0.40 ms vs PyTorch 0.391 ms — near
parity, i.e. both bandwidth/occupancy-bound, exactly what INT8 relieves).

---

## 4. INT4 specifics

### 4.1 Verification of current design (from shaders)

The prompt's hypothesis is **confirmed**: INT4 is weight-only; activations
are INT8 after in-LDS unpack.

- Host packing: 2 nibbles/byte (`int4.c:21-24`); executor repacks to
  8-per-uint32 device words on upload (`executor.c:409-422`) — same bytes,
  different word layout for the shader's `(wi&7)*4` shifts.
- Fused shader load: `q = (word >> ((wi&7)*4)) & 0xF; if (q>=8) q-=16;`
  written as `int8_t` into LDS `As[64*80]`
  (`gemm_int4_conv_w32.comp:49-55`); activations gathered im2col-style
  into LDS `Bs` as INT8 (`:57-74`); `coopMatMulAdd` INT8×INT8→INT32
  (`:90-99`); per-output-channel scales applied **only in the epilogue**
  (`:34`), multiplied by the single activation scale. The wave64 variant
  is identical in structure (`gemm_int4_coop_tiled64.comp:27-30`, INT32
  scratch out, `dequant_i32.comp` second pass).
- The naive kernel is the odd one out: FP32 activations, nibble×scale in
  registers, FP32 accumulate (`conv_int4.comp:47`) — it is a
  bandwidth kernel (8× weight-traffic saving per its header `:6`), not a
  WMMA kernel, and it is what every non-fused I4 graph actually runs.

### 4.2 Where INT4 wins vs loses (from measured numbers)

| Regime | Verdict | Evidence |
|---|---|---|
| Dense 3×3, compute-bound | **INT4 loses to INT8** (0.61 vs 0.47 ms; both beat FP32 0.85 / FP16 0.67) | unpack in LDS + INT8-rate WMMA: same matrix throughput as INT8, extra unpack work. Native IU4 would fix this but is unreachable (§1.5). |
| 1×1 conv | **INT4 wins big** (0.14 vs FP16 0.22 vs FP32 0.78 ms) | K=cin only; weight traffic dominates; 8× smaller weights + INT8 WMMA. Bottleneck/pointwise-heavy nets (ResNet50, RegNet, SqueezeNet, MobileNet pointwise) benefit most. |
| Depthwise | **No INT4 path exists today** — fused gate requires `groups<=1` (`executor.c:429`), naive kernel hardcodes `groups=1` in push (`vk_backend.c:778`) and ignores grouping in-shader | Depthwise is the canonical bandwidth-bound case INT4 should win (weights tiny anyway — traffic is *activations*, so INT8 acts matter more than I4 weights here; see §4.3). |
| Model size | **8× vs FP32, 4× vs INT8** (0.5 B/param + scales) | `README.md:88-89`. The deployment-size argument, independent of speed. |
| Batch=1 GEMV-like small shapes | INT4 wins (weight-streaming) | llama.cpp analogy (`INT4_VULKAN.md:426-431`): scalar `sdot` path is near-optimal when bandwidth-bound. LeCNN equivalent = naive kernel with INT8 acts (doesn't exist yet — naive is FP32-act only). |

### 4.3 Kernel work needed for INT4

1. **Group-wise scales (accuracy).** Per-channel INT4 (16 levels/channel)
   is harsh for depthwise/small-ktot layers. Group-wise along K
   (e.g. group=32 or 64 along `cin·kh·kw`): `num_scales = cout × (ktot/g)`.
   ⚠️ `LECNN_MAX_SCALES=4096` (`tensor.h:43`) caps this hard: cout=512,
   g=32, ktot=512 → 512×16=8192 > cap. Options: raise cap (scales are
   heap-allocated on tensor, cap only guards the struct? — check: `scales`
   is a pointer, `LECNN_MAX_SCALES` is not actually enforced on allocation
   anywhere in `src/core/`; it is documentation-by-constant. Raising it is
   free.) Size cost: FP32 scales are 4 B/group vs weights 0.5 B/elem —
   g=32 → +25% size (0.625 B/elem); g=64 → +12.5%; g=128 → +6%. Accuracy
   gain is large (this is the GPTQ/AWQ standard); **g=64 is the sweet
   spot** and aligns with the K-tile of 64.
   **Kernel cost is the catch:** with scales along K, the epilogue-only
   trick breaks — partial sums from different K-groups carry different
   scales. Options: (a) segment the K loop by group, scale accumulator
   into FP32 running sum at each boundary (extra barriers, ~free ALU);
   (b) dequantize weights to FP16 in LDS and use FP16 coopmat (loses the
   INT8-tensor-core rate, gains simplicity — the llama.cpp classic path,
   `INT4_VULKAN.md:390-397`). Recommend (a) in the fused shader: loop
   structure already steps K by 64 (`gemm_int4_conv_w32.comp:93-94`), so
   group boundaries at multiples of 64 are free.
2. **INT8-act depthwise kernel.** Scalar/LDS kernel: per output channel,
   9 taps × INT8 act × unpacked-nibble weight, INT32 accum, epilogue
   scale+bias+requantize (§3.1). Bandwidth math: FP32 depthwise 0.40 ms
   (`README.md:58`) → INT8 acts quarter the activation traffic; expect
   ≤0.15 ms. This is also the MobileNet/EfficientNet enabler.
3. **INT8-act naive dense kernel** (for shape-ineligible I4 graphs):
   take `conv_int4.comp`, change input to INT8 + `act_scale` push,
   INT32 accumulate. Kills the CPU cliff for odd shapes at scalar speed.
4. **Zero-point for weights?** No — symmetric weights + FP32 bias absorb
   the mean adequately at group=64 granularity. Skip.

### 4.4 INT4 accuracy guardrails

INT4 PTQ without QAT typically costs several points on classification
heads and visible PSNR on SR. Policy: INT4 only where §4.2 says it wins
*and* drift-budget loop (§2.1) confirms; default INT4 candidates =
1×1 pointwise layers in ResNet50/RegNet/MobileNetV2 expansions,
never depthwise (group scales help but ktot=9 is unforgiving), never
first/last, never SR output stages. INT4's primary v1 role is
**model-size** (8× shrink for edge deployment), with 1×1 speed as bonus.

---

## 5. QAT hooks

### 5.1 Current trainer state (verified limitations)

- **Trainer refuses quantized weights outright:**
  `lecnn_trainer_create` returns NULL if any weight slot is I4/I8
  (`src/training/training.c:267`).
- **Masters are FP32** (`training.c:135,269-276`); each accumulate packs
  masters → compute slots as F32 copy or F16 pack only
  (`training.c:300-309`) — no INT8/INT4 pack path, despite the quantizers
  existing.
- **Forward** is `lecnn_graph_forward_save` (`training.c:313`) — real
  executor path, so if compute slots held quantized weights/acts, QAT
  forward would automatically run the shipping kernels. Good bones.
- **Backward:** GPU path only for F16×F16 convs
  (`trainer_gpu_backward_conv` gate `training.c:178`); everything else
  falls to CPU `lecnn_backward_conv2d` on F32-wrapped tensors
  (`training.c:363-388`), with `slot_as_f32` dequantizing I8 activations
  via `scales[0]` only (`training.c:149-152`) and **not handling I4 at
  all** (returns NULL → training aborts, `training.c:153,344`).
  No INT8 GPU backward exists.

### 5.2 QAT design (fake-quant + STE, minimal trainer surgery)

QAT here means: FP32 masters + AdamW unchanged; the *compute* slots are
re-packed with fake-quantized values each step; backward uses the
straight-through estimator (gradient passes through quantizer where the
pre-quant value is inside the clamp range, zero outside).

1. **Weight fake-quant (pack step):** in the `training.c:300-309` pack
   loop, if slot is marked QAT-INT8/INT4, run
   `lecnn_quantize_int8/int4_per_channel(master)` → store packed +
   scales into the slot (slot dtype I8/I4), `mark_dirty`. Per-step cost:
   one pass over weights — negligible vs conv compute. Scales recomputed
   per step from current master max (or EMA — start with per-step max,
   it's the exact PTQ rule the kernels expect).
2. **Activation fake-quant:** two tiers.
   - *Tier 1 (weights-only QAT, recommended first):* activations stay
     FP32/FP16 in training; quantized weights run through the *naive I4*
     or a dequant-to-F32 copy. Trains W4/W8 robustness; inference-time
     act quantization error remains unmodeled (PTQ act scales still
     needed at export). Cheap, no executor change.
   - *Tier 2 (full W×A QAT):* compute slots' activations are I8. Forward
     runs real fused kernels (now emitting I8 after §3.1). Observer state
     (running min/max or percentile EMA) lives in the trainer struct
     alongside `masters` (`training.c:129-139`), updated in the pack step
     from `forward_save`'d activations, written into output slots'
     `scales[0]` before the next forward. This is the LSQ-style learned-
     scale hook: scale itself can be made differentiable later; v1 =
     observer-only.
3. **STE backward:** CPU backward already operates on dequantized F32
   wraps (`training.c:366-369`) — for QAT, the wraps must be the
   *fake-quantized* values (dequant of the packed slot), and the master
   gradient is the standard `gw` scaled by… STE identity: `∂L/∂w_master
   ≈ ∂L/∂w_dequant` where master ∈ clamp range, else 0. Implementation:
   mask `gw` (and `gin` at activation quantizers) by the in-range mask
   computed in the pack step (store a per-weight bool or recompute from
   master vs `127·scale`). ~30 lines in the conv backward case
   (`training.c:377-380` accumulate point). GPU FP16 backward stays
   as-is for FP16 tiers; QAT-INT8 training runs CPU backward in v1
   (correctness first; GPU INT8 backward — gradw via INT8 GEMMs with
   FP32 grads — is a later optimization, the FP16 GEMM backward shapes
   at `vk_backend.c:805-824` are the template).
4. **Gate change:** replace the hard refusal at `training.c:267` with:
   allow I4/I8 weight slots *iff* QAT mode enabled on the trainer;
   masters allocated FP32 from dequantized initial values.
5. **Loss/output:** SR training (L1/Charbonnier/RaGAN,
   `training.c:326-332`) is output-referred — QAT fine-tuning of
   ESPCN/EDSR/ESRGAN-G at INT8 is the highest-value QAT target (small
   nets, PSNR-recoverable). Classification QAT needs CE loss (not in
   trainer today — `lecnn_loss_kind` covers regression losses only);
   note as prerequisite for zoo-classifier QAT.

**Effort:** Tier 1 ≈ 2–3 days. Tier 2 ≈ 1–2 weeks incl. tests.
GPU INT8 backward: separate Phase-5 item, not on the critical path.

---

## 6. Concrete implementation sequence

Ordered by dependency. Estimates assume one engineer, RX 7600 test loop.
Golden references **already exist** and must be reused:
`tests/test_correctness.c` §10 (I4 naive, CPU-vs-Vulkan <1e-4, `:225-290`),
§13 (I4×I8 1×1 coop, <2e-3, `:411-494`), §15 (I4×I8 3×3 implicit,
`:556-617`), §25 (I8×I8 3×3, `:1013-1074`), plus round-trip error bounds
(`:69-75`, `:231-233`). Every new kernel below gets a numbered test in
the same style (CPU oracle vs Vulkan, same graph both backends).

| # | Step | Files | Effort | Test / acceptance |
|---|---|---|---|---|
| 0 | Fix stale I4/scale upload (version-check `device_buffer`/`device_buffer2` like `upload_weight`) | `src/core/executor.c:406-428` | 0.5 d | Re-quantize weight in place → output changes. |
| 1 | **INT8-emitting epilogues** (§3.1): `out_scale` push + I8 out buffer in fused I4/I8 w32 shaders, `dequant_i32.comp` requant mode; wave64 variants | `shaders/gemm/gemm_int4_conv_w32.comp`, `gemm_int8_conv_w32.comp`, `dequant_i32.comp`; `vk_backend.c:865-915`; `executor.c:429-485` | 2–3 d | New tests modeled on §13/§25: 2-layer INT8 chain (conv→conv) CPU-vs-Vulkan matches dequantized oracle <2e-3. Chain-break cliff gone for eligible shapes. |
| 2 | Relax + repair shape gates: tail tiles or FP16 demotion instead of CPU (interim: FP16 demotion at executor level for ineligible INT8/INT4 convs); batch>1 via loop over N in fused dispatch | `executor.c:429-504`, `vk_backend.c:874,896` | 3–5 d | Odd-shape INT8 conv (cout=48, N=2) runs GPU end-to-end, no download in profile log. |
| 3 | Elementwise INT8 kernels + executor dtype routing (§3.2): quantize/dequantize/requantize, relu/clamp/add/pool/permutation int variants | new `shaders/elementwise/*_i8.comp`; `vk_dispatch_*` additions `vk_backend_internal.h`; routing in `executor.c` elementwise cases | 4–6 d | Mixed graph (INT8 chain with ReLU/pool/Add/GAP islands) vs FP32-with-fake-quant CPU oracle, per-op tests. |
| 4 | INT8 depthwise + naive INT8-act I4 kernels (§4.3.2–3) | new shaders from `conv_int4.comp` template; `executor.c:401-463` gates broadened for groups | 3–4 d | MobileNetV2 block CPU-vs-Vulkan; depthwise timing ≤0.15 ms class. |
| 5 | **PTQ tooling:** observer callback in `forward_save` path; `src/quantization/ptq.c` (sequential calibrate→quantize→rewrite, §2.1–2.3); drift-budget demotion loop; CLI in `tools/lecnn_quantize.c` | new `ptq.c`, `tools/`; API in `include/lecnn/quantization.h` | 1–2 wk | ResNet-18 INT8 PTQ: report top-1 delta (target ≤1 pt), ESPCN PSNR delta (target ≤0.3 dB). Saved `.lecnn` round-trips scales (`model.c` already does). |
| 6 | Converter integration: `lecnn_convert.py --quantize int8/int4` flag = fold BN (existing `:403-418`) → export FP32 → call PTQ pass on load; per-layer policy table (§3.3) as converter defaults | `tools/lecnn_convert.py` | 2–3 d | `bench_models.py` quantized variant: 30-model table with Δaccuracy + speedup columns. |
| 7 | Group-wise INT4 (g=64) quantizer + segmented-accumulator fused shader (§4.3.1); raise `LECNN_MAX_SCALES` | `src/quantization/int4.c`, `gemm_int4_conv_w32.comp`, `tensor.h:43` | 4–6 d | I4-g64 vs I4-perchannel accuracy on ResNet-50/MobileNetV2; 1×1 timing parity with per-channel I4. |
| 8 | QAT Tier 1 (§5.2): trainer pack-hook fake-quant weights + STE mask; remove `training.c:267` refusal for QAT mode | `src/training/training.c:267,300-309,377-380` | 3–4 d | ESPCN QAT-int8 smoke: PSNR ≥ PTQ PSNR after N steps; gradcheck vs CPU STE oracle. |
| 9 | QAT Tier 2: activation observers in trainer + I8 compute slots (§5.2.2) | `training.c`, executor scale plumbing | 1 wk | ESRGAN-G / EDSR-lite QAT-INT8 fine-tune recovers ≥80% of PTQ PSNR loss. |
| 10 | Benchmarks + docs: extend `tools/lecnn_benchmark.c` (has I4/I8 harnesses `:80-124,493-552`), per-model quantized rows in `docs/MODELS30.md` style table, update `README.md` roadmap Phase 5 row | `benchmarks/`, `docs/` | 2 d | Published INT8/INT4 per-model numbers. |

### Expected speedups by model class (from measured kernels, §0 anchors)

Estimates assume steps 1–4 done (full INT8 chains, no CPU cliffs) and
dense-conv fraction from the FP32 zoo timings
(`docs/MODELS30.md:74-101`). Kernel-level ratios: INT8/FP32 = 1.8× (3×3),
INT4×INT8/FP32 = 5.6× (1×1), INT8 depthwise ≈ 2.5× (est. §4.3.2);
elementwise traffic ÷4. End-to-end will be lower (launches, converts at
islands, non-conv ops).

| Model class | Expected e2e vs FP32 | Basis |
|---|---|---|
| ResNet-18/50, WideResNet, VGG16 | 1.5–1.8× | dense 3×3/1×1 dominated; 0.47 vs 0.85 ms anchors |
| RegNetY, SqueezeNet, GoogLeNet | 1.8–2.5× | 1×1-heavy → INT4 pointwise path (0.14 ms anchor) |
| MobileNetV2/V3, EfficientNet-B0, MNASNet | 1.5–2.2× (mixed policy) | INT8 pointwise + INT8 depthwise; SE stays FP16 |
| DenseNet-121 | 1.4–1.7× | concat requantize passes tax the win |
| ESPCN / SRCNN / EDSR-lite (720p) | 1.5–2× GPU time | conv-dominated, but note wall-clock is download-bound on FRAMES (persistent staging already in); PSNR-gated |
| ESRGAN-G | 1.4–1.7× | RRDB dense 3×3s quantize; concat/leaky islands tax |
| FCN/DeepLab ResNet50 | 1.5× (backbone only) | dilated ASPP branches stay FP32 until dilation INT path lands |

The honest caveat (already in `README.md:87-88`): LeCNN FP32 SGEMM is
~4–6× behind MIOpen/hipBLASLt on dense conv (0.85 vs 0.179 ms). INT8
does not close the *kernel-maturity* gap; it changes the comparison
class — which is the competitive argument (§7), not a claim of beating
ROCm FP16 dense conv.

---

## 7. Competitive angle

1. **PyTorch-ROCm on this exact machine cannot run INT8 GEMM.**
   `torch._int_mm` crashes on the Windows ROCm 7.2.1 build
   (`docs/hardware/VULKAN.md:94-96`); FP16/FP32 GEMM via torch works
   (28–31 TFLOPS FP16) but there is no callable INT8 matmul to compare
   against, and ROCm has no INT4 path at any level — the only RDNA3 INT4
   surface is the HIP/LLVM intrinsic, which rocWMMA does not wrap for
   gfx11 and whose fragment mapping is undocumented
   (`docs/hardware/VULKAN.md:82-87`; `INT4_VULKAN.md:372-380`).
   LeCNN's INT8×INT8 (0.47 ms) and INT4×INT8 (0.61/0.14 ms) coop-matrix
   convolutions therefore occupy a capability cell that is *empty* in
   the local ROCm stack — and Vulkan is the only route to it on Windows
   AMD, which is precisely LeCNN's single-backend bet
   (`docs/hardware/VULKAN.md:98-108`).
2. **NCNN (Vulkan): INT8 only, no INT4.** NCNN's Vulkan coopmat path is
   FP16-gated; its quantization on Vulkan goes through FP16 dequant or
   packed-INT8 `sdot` shaders, with no INT4 cooperative-matrix support
   (same Vulkan component-type wall, `docs/hardware/INT4_VULKAN.md:420-424`).
   NCNN's mature Winograd/packed FP32 kernels beat LeCNN's FP32 direct
   convs today (ESPCN wall 79 ms vs 152 ms, `README.md:181-183`) — but
   at INT4 weights LeCNN offers 8× model-size reduction and 1×1 convs at
   0.14 ms that neither NCNN-Vulkan nor ROCm can execute at all. The
   moat is *capability and size*, not FP32 kernel maturity.
3. **llama.cpp validates the architecture.** The reference Vulkan
   quantized-GEMM implementation made the identical choice — unpack
   Q4→INT8 in LDS, INT8 coopmat1, wave32 forcing, per-group scales in the
   epilogue (`INT4_VULKAN.md:399-418`) — for LLMs. LeCNN's conv-shaped
   version of the same trick, extended with group scales (§4.3) and an
   INT8 activation chain (§3), is differentiated by being a *CNN graph
   engine*: quantization is a graph-level PTQ/QAT property (§2, §5),
   not a per-GEMM drop-in. ONNX-converter → PTQ → `.lecnn` (8× smaller,
   scales embedded) is a pipeline neither competitor offers for CNNs on
   RDNA3/Windows today.
4. **Honest limits of the moat:** (a) it is driver/build-specific —
   `torch._int_mm` may be fixed in a future ROCm Windows build, and
   `VK_EXT_cooperative_vector` (AMD co-authored, `INT4_VULKAN.md:217-224`)
   may eventually productize sub-byte matvec on AMDVLK; the §8.2 watch
   probes in `INT4_VULKAN.md:465-483` (unknown-component-type alarm) are
   the tripwire — implement them in step 0–1. (b) Dense FP32/FP16
   throughput still trails MIOpen 4–6×; quantization widens LeCNN's
   *relative* position only where competitors have no INT path.
   (c) INT4's edge over INT8 is size + 1×1 bandwidth, not dense-conv
   speed (§4.2) — marketing claims must respect the 0.61 vs 0.47 ms
   measured reality.

---

## Appendix — evidence index

- Quantizers/dequantizers: `src/quantization/int8.c`, `int4.c`;
  API `include/lecnn/quantization.h:7-31` (self-described "CPU reference;
  INT8 kernels are Phase 5" — now partially stale, kernels exist).
- Dispatch matrix: `src/core/executor.c:401-505` (Vulkan),
  `:909-941` (CPU oracle).
- Fused kernels: `shaders/gemm/gemm_int4_conv_w32.comp:28-55`,
  `gemm_int8_conv_w32.comp:28-48`; dispatch gates
  `src/backend/vulkan/vk_backend.c:874,896`.
- Naive INT4: `shaders/convolution/conv_int4.comp:4-47`.
- Scales/format: `include/lecnn/tensor.h:40-55`,
  `src/core/model.c:19-24,56-62`, `docs/FORMAT.md:22-23`.
- Trainer limits: `src/training/training.c:149-153,178,267,300-309`.
- BN folding: `tools/lecnn_convert.py:403-424`.
- Measured timings: `README.md:52-69`; zoo accuracy baseline:
  `docs/MODELS30.md:72-103`.
- INT4/Vulkan impossibility + falsification probe:
  `docs/hardware/INT4_VULKAN.md:17-73,433-441`;
  `docs/hardware/VULKAN.md:82-96`.
- Existing golden tests: `tests/test_correctness.c:69-75,225-290,411-494,556-617,1013-1074`.
- Roadmap status: `README.md:172,174` (Phase 5 quantization + Phase 7 QAT
  both "🚧 … pending" — this plan is their design input).
