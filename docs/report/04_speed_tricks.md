# 04 — CNN/Vulkan speed tricks for LeCNN (RX 7600 / RDNA3)

Survey grounded in the repo as read: `README.md`, `docs/TINYGRAD_STUDY.md`,
`docs/OP_BENCH.md`, `docs/MODELS30.md`, `docs/hardware/{RDNA,VULKAN,INT4_VULKAN}.md`,
`src/core/executor.c` (1012 lines, the whole dispatch brain),
`src/backend/vulkan/vk_backend.c`, `tools/lecnn_convert.py`, and the shader inventory
in `shaders/gemm/`, `shaders/convolution/`, `shaders/elementwise/`.

**Effort key:** S ≤ ~1 week, M = 2–5 weeks, L = 6+ weeks (including tests vs the CPU oracle).
**Gain key:** relative to the current kernel for the affected op, on RX 7600, unless stated
as model-level. All timings below are the repo's own same-machine numbers; remember the
README's caveat (`README.md:46-50`): run-to-run clock variance is ±30–50% on short kernels,
so small A/B deltas need locked clocks or many repetitions to be believed.

## 0. Baseline: what exists today (evidence for everything below)

| Area | Current state | Evidence |
|---|---|---|
| Conv kernels | FP32 implicit SGEMM tiled64 (BK=16, 64×64, 4×4/thread) + tiled128 variant; FP16/INT8/INT4 cooperative-matrix implicit GEMM (64×64 tiles, BK=64, padded LDS 72/80); tiled direct (FP32 disabled, FP16 live); direct OCB×4; INT4 naive; grouped/depthwise via direct | `shaders/gemm/sgemm_conv_tiled64.comp`, `sgemm_conv_tiled128.comp`, `gemm_coop_f16_tiled64.comp`, `gemm_conv_f16_tiled64.comp`, `gemm_int8_conv_w32.comp`, `shaders/convolution/conv{,_tiled,_tiled_f16,_f16_direct,_int4,_dil}.comp`; dispatch `vk_backend.c:704-933` |
| Epilogues | bias + optional ReLU only (`relu`: uint32 push). FP16 1×1 coop path even does bias+ReLU as *separate* kernels | `sgemm_conv_tiled64.comp:82-89`, `gemm_conv_f16_w32.comp` epilogue; `executor.c:327-336` vs fused `347-351` |
| Dispatch tiers | FP32: SGEMM (n==1, cout%64, HW%64, K%16) → direct. FP16: 1×1 coop GEMM → implicit GEMM fused → tiled → direct → CPU fallback. INT4/INT8 fused: **1×1 only in executor**, else CPU fallback | `executor.c:318-526`, `vk_backend.c:712-733,788-908` |
| Execution | Per-execute: full `infer()` + decision cascade + per-node buffer acquire/release + per-dispatch descriptor-set alloc; but one batched submission, async pipeline depth 4, persistent staging ring (64 slots), HOST_CACHED download staging, pipeline cache, 256 MB-block sub-allocator | `executor.c:227-243,251,860`; `vk_backend.c:66-127,244-301,479-594,641-675` |
| Graph | 30 node ops (`include/lecnn/graph.h:8-39`); converter folds BN into preceding conv, constant-folds size/arith chains; no DCE/CSE/layout propagation | `tools/lecnn_convert.py:101-141,395-424` |
| Precision | FP32/MODELS30 all-FP32; FP16 & INT8/INT4 conv paths exist but elementwise/act/pool kernels are FP32-only, so executor inserts scratch convert passes around them | `executor.c:304-317,555-592,608-838` |
| RDNA3 | `VK_EXT_subgroup_size_control` wave32 forcing + probed accumulator mapping; w32/w64 variants of coop kernels; padded LDS rows (72/80/20/68) | `vk_backend.c:677-692,1114-1193`; `benchmarks/probe_accmap.c` |
| Measured ceilings | FP16 coop GEMM 2048³ = 7.4 TFLOPS vs hipBLASLt 28–31 on same GPU; dense 3×3 FP32 0.85 ms / FP16 0.67 / INT8 0.47 / INT4 0.61 ms vs torch-ROCm FP32 0.179 / FP16 0.112 ms | `README.md:52-69,84-92` |

Model-level gaps that motivate the ranking: ResNet-18 5.7 vs 2.4 ms, ResNet-50 16.9 vs 6.3,
VGG16-BN 26.2 vs 6.7, WideResNet50-2 36.9 vs 7.8, ConvNeXt-Tiny 23.1 vs 12.4
(`docs/MODELS30.md:74-101`). LeCNN already *wins* on MobileNetV2/V3, EfficientNet-B0,
ShuffleNet, MNASNet, FCN, DeepLabV3 — so tricks that only help dense 3×3/1×1 at 64–512 ch
are worth more here than tricks for depthwise or pointwise stacks.

---

## 1. Winograd F(2×2,3×3) / F(4×4,3×3) for dense 3×3 stride-1 conv

**(a) What.** Replaces spatial convolution with: transform input tiles `d → BᵀdB`, transform
weights once `g → GgGᵀ` (offline), a batched GEMM over the transformed space, and an inverse
output transform `Aᵀ(·)A`. For tile F(m, r) the GEMM does (m+r−1)² multiplications per
(m×m) output tile instead of m²·r².

**(b) Expected gain on RX 7600.** F(2,3): 16 mults per 2×2 tile vs 36 direct = **2.25× fewer
multiplications**. F(4,3): 36 vs 144 = **4× fewer**. But transforms are pure ALU + extra
memory traffic, and the GEMM shrinks: effective gains are ~1.3–1.8× (F2) and ~1.5–2.2× (F4)
on transform-bound shapes, less on small cin. Dense 3×3 s1 is the dominant cost in
ResNet-18/50, VGG, WideResNet, DnCNN, ESPCN/EDSR/ESRGAN — exactly the models where LeCNN
trails torch, and exactly where NCNN (which ships Winograd) beats LeCNN on ESPCN 720p
(79 ms vs 152 ms wall, `README.md:181-183`). FP32 SGEMM 3×3 at 0.85 ms vs torch 0.179 ms:
even a 1.5× Winograd gain only closes part of a 4.7× kernel-maturity gap — Winograd is a
multiplier on a good GEMM, not a substitute for tuning (§2).

**(c) Current state: missing.** No Winograd shader or transform anywhere in `shaders/`
(closest is the tinygrad study noting tinygrad implements it as constant-matrix transforms,
`docs/TINYGRAD_STUDY.md:159`). Roadmap explicitly lists it as pending (`README.md:171`).
Eligible today: FP32 direct/SGEMM, FP16 implicit GEMM, tiled direct — all compute the full
9·cin·cout·HW MACs.

**(d) Sketch + effort: L.** Two sub-decisions dominate:
1. *Weight transform at upload:* precompute `Ĝ = GgGᵀ` per filter (16 or 36 values/filter
   instead of 9 — weight traffic grows 1.8×/4×, but weights are cached after first upload,
   `upload_weight` at `executor.c:168-179`, so amortised).
2. *GEMM structure:* the transformed problem is 16 (or 36) independent GEMMs
   `Ĝ[ξ] (cout×cin) × V[ξ] (cin×ntiles)`. Options: (i) materialise V with a transform kernel
   (extra activation-sized buffer, cin·16·HW/4 elems for F2 — traffic-heavy but reuses the
   existing coop GEMM almost unchanged, batched via grid.z=16); (ii) fuse the input transform
   into the B-tile load of a new coop kernel — each workgroup owns one ξ and computes its
   slice of BᵀdB on the fly from the 4×4 (F2) input tile. (ii) is the NCNN/cuDNN shape and
   avoids the V buffer, but needs a new kernel family + its w32 epilogue mapping re-probed.
   Output transform fuses into the epilogue (inverse transform is 2×2/4×4 linear combos of
   ξ-neighbours — awkward in coop-matrix layout where each lane holds scattered elements;
   a small separate shuffle/LDS step may be needed, which is the riskiest part).
   Start with F(2,3) FP16 (numerically benign, matches the coop path); add F(4,3) only behind
   an accuracy gate.

**(e) Risk.** Numerics: F4 in FP32/FP16 has visibly larger error (transform matrices contain
1/2, 2, 4, 1/4-ish terms; error grows with tile size and accumulation depth cin·16).
Shapes: requires stride 1, dilation 1, 3×3, dense — excludes stems (3→64), downsamplers,
depthwise, 1×1 (ResNet bottleneck 3×3s are eligible; the second 3×3 in basic blocks too).
Training backward does not reuse Winograd (grad-GEMMs stay as-is). Odd HW needs edge-tile
handling — note the FP32 tiled kernel is currently *disabled* for exactly this class of
edge-workgroup corruption (`vk_backend.c:723-727`); budget regression tests.

## 2. Implicit-GEMM tuning: swizzling, pipelining, BK, rasterization

**(a) What.** Four orthogonal upgrades to the existing tiled GEMMs:
- **LDS swizzling (XOR)** instead of row padding to kill bank conflicts on frag loads.
- **Frag-load-first software pipelining:** preload next K-step's coop fragments into registers
  before issuing the current `coopMatMulAdd`s, hiding LDS latency without a second LDS buffer.
- **Larger BK / deeper tiles:** fewer barriers per FLOP.
- **Workgroup rasterization (swizzled WG ordering):** order workgroup IDs so concurrently
  resident WGs share A/B panels → L2/infinity-cache reuse (the AMD blog's step 6,
  `docs/hardware/VULKAN.md:59-70`).

**(b) Expected gain.** This is the biggest *proven* headroom: FP16 GEMM 7.4 vs hipBLASLt
28–31 TFLOPS on this GPU (`README.md:63`), i.e. LeCNN runs at ~25% of the achievable
library number; hipBLASLt itself reaches only 63% of peak. Realistic tuning outcome:
**1.3–2× on all GEMM-bound convs** (dense 3×3, 1×1, and the training backward GEMMs),
worth more model-level than Winograd because it multiplies every path including INT8.

**(c) Current state: partial, with one important negative result.**
- Bank-conflict handling exists as *padding*: SGEMM strides 20/68 (`sgemm_conv_tiled64.comp:21-23`),
  coop strides 72/80. No XOR swizzle.
- Pipelining: coop tiled64 is **single-buffered by measurement** — header comment:
  "double-buffering measured slower on RDNA3 due to prefetch/compute interference"
  (`gemm_coop_f16_tiled64.comp:6-9`). But double-buffered variants *do* exist for plain GEMM
  (`gemm_coop_f16_bn128b.comp` — `As[2][…]`, `Bs[2][…]`; `gemm_coop_f16_tile128.comp`
  claims double-buffered too) and are not used by the conv kernels. Frag-load-first (register
  pipeline) has not been tried anywhere.
- BK: BK=64 conv, BK=16 SGEMM, BK=128 variant exists (`gemm_coop_f16_tiled64k128.comp`)
  but dispatch prefers BK64 — "measured within clock variance" (`vk_backend.c:926-929`).
- Rasterization: none. Dispatch is `(cout/64, hwout/64)` row-major (`vk_backend.c:798-803,880-885`);
  WGs launched early share neither A rows nor B columns predictably.
- LDS budget: 64 KB/WG on RDNA3 (`docs/hardware/RDNA.md:19-20`); current conv tiles use
  ~18 KB (64×72×2 B ×2 buffers), bn128 double-buffered ~53 KB — fits, but halves occupancy.

**(d) Sketch + effort: M per kernel family.** Order by expected value:
1. *Rasterization (S):* pure dispatch-side change — remap `gl_WorkGroupID` inside the shader:
   group WGs into swizzled blocks (e.g. 8×8 WG supertiles) so neighbours share panels.
   Zero pipeline changes; A/B test on dense 3×3 + 1×1 + GEMM 2048³.
2. *Frag-load-first (M):* restructure the K-loop in `gemm_conv_f16_tiled64.comp:86-104`:
   load frag(0); for each step { load frag(k+1); muladd frag(k) } — needs the next tile loaded
   into the *other* register set only, no extra LDS. This sidesteps the measured
   double-buffer regression (which polluted LDS/bandwidth) while hiding frag latency.
3. *XOR swizzle (M):* replace padded stride 72 with swizzled index `col ^ (row & 7)`×… —
   must match `coopMatLoad` row-major expectations; validate with the existing GEMM goldens.
4. *BK128/tile128 conv variants (M):* port the existing plain-GEMM tile shapes to implicit
   conv (gather B-tile), gated by LDS ≤ 64 KB check.

**(e) Risk.** The repo's own double-buffering regression warns that RDNA3 here punishes naive
pipelining; register pressure (tile128 already uses 512 threads / 8×4 frags) can spill and
*lose* performance. Clock variance (±30–50%) makes/brakes measurement — use the timestamp
path (`last_gpu_ms`) with many repetitions, and the 2048³ GEMM as the canary.

## 3. Kernel fusion beyond conv+ReLU

**(a) What.** Extend the conv epilogue from `bias + relu?` to a general elementwise descriptor
(residual add, scale, leaky/clamp, silu/gelu/hardswish/sigmoid, cast-out), and fuse
single-use elementwise *producers* into consumers (prologue). tinygrad gets this for free
because relu/bias/affine are ALU nodes around the reduce (`docs/TINYGRAD_STUDY.md:188,294-317`).

**(b) Expected gain.** Each unfused elementwise pass costs a full activation read+write
(~288 GB/s on this card ⇒ a 64×128×128 FP32 pass ≈ 8 MB traffic ≈ 0.03 ms + launch/teardown
host cost). Model-level: ResNet-18 has ~20 ReLUs + residual adds; MobileNetV3/EfficientNet
add silu/hardswish/SE mul-sigmoid chains. Realistic: **5–15% model time**, more on
pointwise-heavy nets. The bigger hidden cost today is *dtype scratch passes*: every
ADD/ACT/POOL on FP16 activations does convert-in → FP32 kernel → convert-out
(`executor.c:555-592,612-629,632-662` — this pattern repeats ~8 times). Fusing cast into the
epilogue removes two passes per transition.

**(c) Current state: partial.**
- Epilogue = bias + relu only, via one `uint32 relu` push constant
  (`include/lecnn/graph.h:52`; `sgemm_conv_tiled64.comp:86`, coop epilogues).
- **The converter does not even use it for ONNX models:** `Relu` after `Conv` emits a standalone
  `OP_RELU` node (`tools/lecnn_convert.py:425-435`), which at runtime costs a device copy +
  relu dispatch when slots differ (`executor.c:527-538`). Builders (`src/core/model.c:87`)
  do set fused relu. So ONNX ResNets pay a copy+pass per ReLU today.
- Activation kernels exist standalone (`shaders/elementwise/act.comp`, `elementwise4.comp`
  modes 10–17 incl. silu/gelu/hardswish) but no epilogue mode reaches them.
- Residual `ADD` is always its own vec4 dispatch (`vk_dispatch_add`, `vk_backend.c:965-970`).
- GAP is a separate, already-parallel kernel (`gap_reduce.comp`: 256 threads/(n,c) + LDS tree);
  softmax_ch separate.

**(d) Sketch + effort: S (act modes) → M (residual/GAP).**
1. Replace `relu` push with `{act_mode, alpha, beta}` (Mode enum mirroring `elementwise4.comp`
   modes 4–17) in all conv/GEMM epilogues; the branch is uniform per dispatch, cost ≈ one
   `exp`/`tanh` per output on silu/gelu — same as today but saved traffic.
2. Converter peephole: `Conv → (BN folded) → Relu/Leaky/Clip/SiLU/HardSwish` single-use →
   set conv epilogue mode, drop the node (guard: fan-out >1 keeps the node, tinygrad's rule).
3. Residual epilogue: conv dispatch already supports a 5th buffer slot (`b4` in
   `vk_backend.c:641-642`); in the direct-accumulator epilogue (wave32 mapping known,
   `gemm_conv_f16_w32.comp:22-38`) add `other[r·hw + c]` before activation. SGEMM's register
   acc[i][j] makes this equally easy. Mark in converter: `Conv(+Add)` → epilogue-add.
4. GAP-into-conv: only worth it for the classifier head pattern `conv→GAP`; needs partial-sum
   atomics or a split-K reduction — the existing parallel GAP already reads once, so fusion
   saves only the conv-output write. Low priority; skip unless profiling says so.

**(e) Risk.** Low. Main hazards: slot-aliasing bugs when dropping nodes (fan-out check via
existing `last_use`, `executor.c:209-216`), and transcendental-heavy epilogues (gelu `tanh`)
making the GEMM epilogue issue-bound on RDNA3's VALU — measure per mode; hardswish/silu are
cheaper (`act.comp:9-13`).

## 4. Channels-last / packed layouts vs NCHW

**(a) What.** NCNN-style packed activations (`C` packed ×4/×8 in the last/fastest dimension,
a.k.a. NHWC-blocked): loads/stores become vec4-contiguous, 1×1 conv becomes a clean GEMM,
depthwise touches 4–8 channels per load. Cost: one transpose/repack per layout transition.

**(b) Expected gain.** For depthwise/pointwise-heavy nets maybe 1.2–1.5× on those ops.
But note the counter-evidence in-repo: depthwise FP32 is already at parity with torch
(0.356 vs 0.334 ms, `docs/OP_BENCH.md:13`), MobileNetV3 *beats* torch 2.3 vs 6.0 ms, and
1×1 FP16 coop is 0.22 ms vs FP32 0.78 ms (`README.md:59`). The dense-conv gap (§2) is where
time is actually lost, and packed layout helps dense implicit GEMM only marginally (the
B-tile gather is already coalesced along pixels within a row).

**(c) Current state: missing, deliberately.** Canonical layout is NCHW contiguous everywhere
(`README.md:143`; tensor always recomputed contiguous). The converter's NHWC handling is a
*virtual* trick: inside a Transpose(0231)…Transpose(0312) region it keeps NCHW and aliases the
closing transpose away, because BN/LN/1×1 are layout-equivariant (`tools/lecnn_convert.py:202-204,645-661`).
A materialised `transpose.comp` exists for real cases (41× slower than torch on a pure
transpose — it's a naive one-thread-per-element kernel, `docs/OP_BENCH.md:30`).

**(d) Sketch + effort: L.** Layout propagation pass (assign NCHW or NHWC-packed per slot,
minimise transitions), packed variants of depthwise + 1×1 + elementwise, packed weight
prepacking (§9), stem/head converts. This doubles the kernel inventory and test matrix.

**(e) Risk.** High effort/risk, modest expected gain for *this* zoo. Recommendation: defer;
revisit only if a depthwise-heavy, latency-critical workload (ConvNeXt-style 7×7 DW +
pointwise stacks) becomes the priority. The cheaper 80% is §9 (prepacked weight panels
give coalesced GEMM loads without touching activation layout).

## 5. FFT convolution for large kernels

**(a) What.** Overlap-add FFT conv: transform tiles of input + kernel, pointwise complex
multiply-accumulate, inverse FFT. Complexity per output ~ O(log) vs O(k²).

**(b) Expected gain.** Real wins need: stride 1, k ≥ 5×5 (ideally ≥7×7), large HW, large
cin·cout. Almost none of LeCNN's zoo qualifies: ResNet stem is 7×7 **stride 2** (FFT would
compute the discarded 3/4 of outputs), AlexNet 11×11 is **stride 4**, ConvNeXt's 7×7 is
**depthwise** (per-channel FFTs lose to direct), GoogLeNet's 5×5s are a small FLOPs share,
and SR nets are 3×3 (Winograd territory). AlexNet total is 7.9 ms GPU
(`docs/MODELS30.md:76`) but conv1 is ~15% of its MACs at stride 4 — FFT-ineligible.

**(c) Current state: missing.** No FFT code in repo (grep: no hits in `shaders/`, `src/`).

**(d) Sketch + effort: L.** Needs: complex-valued buffers, a radix-2/3 FFT kernel family,
tile-size selection, overlap-add bookkeeping, and a dispatch heuristic. Weeks of work for
kernels the zoo doesn't have.

**(e) Risk.** Numerical error at large tile sizes, big scratch buffers, and the stride
problem above. **Rank last**; only reconsider for a future custom workload with dense
7×7+ stride-1 convs at large resolution (e.g. some restoration backbones).

## 6. Graph-level transforms

**(a) What.** BN folding, constant folding, dead-node elimination (DCE), common-subexpression
elimination (CSE), residual-add recognition, quantization-aware rewrites, layout propagation.

**(b) Expected gain.** BN folding is already captured (below). Remaining items are worth
mostly small model-level percentages — except **activation folding into conv** (§3, counted
there) and **concat avoidance** for DenseNet/U-Net (concat is a real copy today).

**(c) Current state:**
- **BN folding: done.** Converter folds inference BN into the preceding conv
  (`w' = w·s, b' = (b−mean)·s + β`, `tools/lecnn_convert.py:395-424`); non-conv BN degrades to
  a `CHANNEL_AFFINE` node. This is why ResNet-18 et al. convert cleanly (`docs/MODELS30.md:19`).
- **Constant folding: done (converter-side, partial).** Size/bound tensors and
  Add/Sub/Mul/Div/Cast/Shape/Gather/Slice/Concat over constants are evaluated at convert time
  (`lecnn_convert.py:101-141`). No runtime constant folding in `executor.c`.
- **DCE: missing.** Executor runs every node; `last_use` frees buffers but never skips compute
  (`executor.c:209-216,846-856`). ONNX exporter artifacts (dummy shape slots) are handled by
  aliasing/ignoring in the converter, but no general reachability prune.
- **CSE: missing.** No hash-consing; two identical subgraphs (e.g. duplicated branches in
  exported models) compute twice.
- **Residual adds:** recognised only incidentally (standalone ADD nodes); no conv-epilogue
  fusion (§3).
- **Concat+consumer:** `CONCAT` materialises (`executor.c:593-607`, per-batch `vk_copy_region`);
  a following conv cannot read the two segments directly.
- **Quantization-aware rewrites: missing.** Converter emits FP32 slots only
  (`lecnn_convert.py:190-198`); INT8/INT4 graphs must be built/desugared by hand. Per-channel
  quantizers exist (`src/quantization/int8.c`, `int4.c`) but no PTQ/calibration pass assigns
  dtypes/scales per node.

**(d) Sketch + effort: S–M.** All converter-side Python, cheapest total package in this report:
1. Reverse-reachability DCE from `output_slot` (S).
2. CSE via structural key `(op, inputs, weight, bias, params)` memoisation (S).
3. Act-fold peephole (§3d.2) and `Conv→Add` marking (§3d.3) (S, needs §3).
4. Split-K conv over concat segments: replace `Concat→Conv` with two convs writing disjoint
   cout slices only if the following op is channel-split-compatible — actually the useful
   transform is the dual: consumers that read channels generically (1×1 conv = two GEMMs +
   add of partials). More invasive (M); measure DenseNet/U-Net concat share first
   (`concat_ch` standalone 0.196 ms GPU, `docs/OP_BENCH.md:32`, is upload-inflated).

**(e) Risk.** Low for DCE/CSE (slot aliasing is the only hazard; the converter already aliases
slots for BN/Identity, `lecnn_convert.py:418,234-236`). Quant-aware rewrites are a product
decision (accuracy) more than an effort item — see §8.

## 7. Capture/replay execution plans + offline arena planning

**(a) What.** tinygrad's TinyJit discipline (`docs/TINYGRAD_STUDY.md:190-242,420-422`):
capture once per (graph, shapes, dtypes) — infer, choose shaders, plan all intermediate
offsets in one arena, record command buffers/descriptor sets — then replay with only new
input/weight buffers. Intermediates come from a liveness-planned static pool instead of
per-node runtime acquire/free.

**(b) Expected gain.** Host overhead is measurable in-repo: wall−GPU gaps of 0.75–0.9 ms on
ResNet-18 (6.63 vs 5.72), DnCNN (1.23 vs 0.64 — overhead ≈ GPU time!), YOLOv5-tiny
(1.53 vs 0.76) (`docs/MODELS30.md:80,93,101`); `docs/OP_BENCH.md:40` attributes the 1-node
wall/GPU gap to "fixed per-execute overhead (batch begin/end, uploads, download)".
Per-dispatch descriptor-set allocation alone (`vk_backend.c:645-662`: alloc + 5 writes +
update per dispatch) runs hundreds of times per model execute. For big GPU-bound models
(ESRGAN 152 ms) gain ≈ 0; for small/medium models and any repeated-inference serving loop,
**10–45% wall-time**, probability high.

**(c) Current state: partial — the bones are unusually good, the plan is not cached.**
Already have: single batched submission per execute, async batch pipeline (depth 4),
persistent staging ring, pipeline cache + prebuilt pipelines, versioned weight cache
(`upload_weight`, `executor.c:168-179`), a sub-allocator with coalescing free lists.
Missing (re-derived *every* execute): shape inference and the ~200-line dispatch decision
cascade (`executor.c:227-243,300-526`), per-node `vk_buffer_acquire/release` with first-fit
search (`vk_backend.c:244-301`), per-dispatch descriptor sets (above), `last_use()` rescanned
per node (O(nodes²) total, `executor.c:209-216`), input re-upload (necessary) plus
output download + buffer release (API-shaped, but could hand the caller the device buffer).

**(d) Sketch + effort: M.** As detailed in `docs/TINYGRAD_STUDY.md` R2: plan key =
(graph identity/version, input shape+dtype, device caps). Capture: run infer once, freeze
shader choices, compute liveness once, assign arena offsets into **one persistent arena
buffer** (offsets → stable `VkDescriptorBufferInfo`, so descriptor sets can be cached too),
record the batch command buffer. Replay: upload input into the arena's input offset (or bind
caller buffer if the API grows a device-buffer input), re-upload only dirty-version weights,
submit. Fall back to today's path on key mismatch (new shape ⇒ recapture). Keep
`save_acts`/training on the slow path initially.

**(e) Risk.** Medium. Hazards: async pending batches + buffer retirement
(`vk_backend.c:315-319` retire/quarantine logic exists precisely because recorded commands
reference buffers after recording) — a cached command buffer must pin its arena version;
weight mutation during training (`mark_dirty`) must invalidate plans; two contexts sharing a
graph. Mitigate by keying plans per-context and versioning on weight versions.

## 8. Precision tricks: FP16-everywhere, INT8 3×3, split-K, batched GEMM

**(a) What.** (i) Run the whole graph in FP16 instead of FP32-with-scratch-conversions.
(ii) Actually *use* the INT8/INT4 implicit GEMMs for 3×3 convs. (iii) Split-K GEMM for
skinny outputs. (iv) Batched GEMM over batch/graph branches.

**(b) Expected gain.**
- INT8 3×3: repo bench numbers `README.md:54-57` — FP32 SGEMM 0.85 ms → INT8 implicit
  **0.47 ms (1.8×)**, INT4×INT8 0.61 ms (1.4×), FP16 0.67 ms (1.27×). If those kernels ran
  in-model, dense-conv-heavy nets gain most of that.
- FP16-everywhere: 1×1 already shows 0.78 → 0.22 ms (3.5×). Removing per-node scratch
  converts (§3) is prerequisite; FP16 elementwise kernels don't exist yet (all FP32).
- Split-K: helps late-stage shapes (cin=512, HW=7×7: GEMM grid is 8×1 workgroups). Those
  layers are a small FLOPs share in ResNets; the classifier head is already fast
  (`linear_512_1000` 0.042 ms, `docs/OP_BENCH.md:33`). Narrow win.
- Batched GEMM: batch=1 throughout the zoo; batching helps throughput serving, not latency.
  Many guards hard-require `shape[0]==1` (`executor.c:325,341,429,477`).

**(c) Current state:**
- FP16 coop path is real but gated: 1×1 needs divisibility (`executor.c:322-326`), implicit
  needs `cout%64, hwout%64, ktot%16` (`vk_backend.c:796`), else tiled/direct/CPU fallback.
  Elementwise/act/pool/add all round-trip through FP32 scratch buffers on FP16 data.
  MODELS30 numbers are FP32 because the converter emits FP32 (`lecnn_convert.py:190-198`).
- **INT4/INT8 fused GEMMs are restricted to 1×1 in the executor** (`executor.c:429,477`:
  `kernel_h<=1`), with a CPU fallback for k>1 (`438-457,486-504`) — even though the shaders
  are fully generic implicit GEMMs (zero-filled gather, any k, `gemm_int8_conv_w32.comp`
  header) and the README's 0.47/0.61 ms 3×3 numbers come from calling them directly.
  The restriction looks like caution, not capability. **This is the cheapest large win in
  the report: verify correctness at 3×3 (pad borders, ktot%64) and relax the guard.**
  Note the INT8 path also needs INT8 *activations* — the graph must quantize activations
  somewhere; today nothing inserts quantize nodes (scales are read from the weight/input
  slots, `executor.c:430,478`). INT4-weight×FP32-act has a naive kernel
  (`conv_int4.comp`, `executor.c:459-463`) but the k>1 branch falls into CPU fallback first.
- Split-K: missing. Batched GEMM: missing (batch folded into grid.z only in direct kernels).

**(d) Sketch + effort.**
1. Relax INT4/INT8 guards to any-k stride-1 + divisibility, add border/odd-shape goldens (S).
2. FP16 graph mode: converter flag → quantize weights to F16, mark all slots F16; add FP16
   variants of `elementwise4`/`act`/`pool` (float16_t vec4; packed FP16 VALU does the rest)
   and drop the scratch-convert pattern when in/out dtypes match (M).
3. Activation quantize nodes for INT8 (per-tensor scale from a calibration pass — S kernel,
   M tooling; accuracy sign-off is the real cost).
4. Split-K for the coop conv GEMM: grid.z = splits, partial buffer + reduction epilogue (M).
5. Batch in grid.z for implicit GEMMs (S–M; only if a batched-serving use case appears).

**(e) Risk.** Accuracy: INT4×INT8 per-channel weights + per-tensor activations typically
costs 0.5–2% top-1 without calibration/QAT (roadmap admits calibration pending,
`README.md:172`). FP16: overflow in GAP/softmax accumulations if done in FP16 (keep
accumulators FP32 — the coop epilogues already do). Numerics infrastructure exists:
`src/quantization/` round-trip error helper.

## 9. Memory tricks: weight repacking, persistent workspace, zero-copy

**(a) What.** Prepack weights offline into GEMM-panel layout (blocked BM×BK panels,
vec4-contiguous) so tile loads are wide and coalesced; keep one persistent workspace arena
across executes; avoid staging copies on the input path.

**(b) Expected gain.** Weight-panel repacking: the FP16 conv A-tile load is scalar
(`float16_t` per element, `gemm_conv_f16_tiled64.comp:45-49`) while the plain coop GEMM
loads `f16vec4` (`gemm_coop_f16_tiled64.comp:24-41`). Repacking to vec4 panels plausibly
buys **10–30%** on load-bound GEMM steps, more at small BK. Workspace persistence is worth
mostly host time (first-fit + alloc churn) — subsumed by §7's arena. Zero-copy input upload:
input transfers are small next to compute except SR (720p FP32 input ≈ 11 MB ≈ 0.1 ms at
staging bandwidth vs 62 ms GPU) — negligible.

**(c) Current state: partial.**
- INT4 weights *are* repacked once (nibbles → uint32 words, cached in `device_buffer`,
  `executor.c:406-428`) — the pattern to copy. No panel repacking for FP32/FP16/INT8.
- Workspace: buffers persist in the pool/sub-allocator across executes (good), but freed
  chunks are *quarantined until batch end* (`vk_backend.c:248-250,317-319`), so intra-graph
  peak memory exceeds the liveness optimum an offline arena would give (§7).
- Transfers: persistent 64-slot staging ring + HOST_CACHED download staging already landed
  (the 11 ms/4 MB WC-readback fix, `vk_backend.c:94-126`; `docs/hardware/VULKAN.md:8-15`).
  Weights cached by version. Input re-uploaded every execute into a pooled buffer — fine.

**(d) Sketch + effort: M.** At weight-upload time (versioned, like INT4 repack), produce a
panel-packed copy: for the tiled64 kernel, store W as [cout/64][ktot/64][64×64] f16 panels
(and an INT8 analogue). Kernel tile-load then becomes `f16vec4` streaming loads; the im2col
B-tile stays gathered (can't prepack activations). Edge panels pad with zeros (the loaders
already zero-fill OOB). Persistent workspace comes free with §7; standalone, pinning slot
buffers across executes (skip release/reacquire for same-shape graphs) is an S micro-opt.

**(e) Risk.** Low–medium: extra weight memory (panels + original both resident unless the
original is dropped — drop it: host data remains the source of truth). Training updates must
repack on `mark_dirty` (version check exists). Cache-coherence of resident packed weights
across contexts is per-context by construction.

## 10. RDNA3-specific items

**(a) What.** Wave32 vs wave64 coop-matrix behaviour, LDS capacity/banking, async compute
queues, subgroup-size control, dual-issue/packed-math hints.

**(b) Expected gain.** Wave32 execution is already the single biggest measured RDNA3 win in
the repo (FP16 GEMM forced-wave32 = 7.4 TFLOPS `README.md:63`; naive wave64 coop GEMM was
0.87 TFLOPS, `docs/hardware/VULKAN.md:78-81`). Remaining items are worth single-digit to
~20% each, mostly by completing what's started.

**(c) Current state:**
- **Subgroup-size control: done and probed.** Driver defaults to wave64; LeCNN forces
  `requiredSubgroupSize=32` per pipeline (`vk_backend.c:683-685`, `make_pipeline_ss`),
  gated on `VK_EXT_subgroup_size_control` support (`force_wave32_ok`, `vk_backend.c:1181-1193`).
  Accumulator lane mappings for both widths were empirically probed
  (`benchmarks/probe_accmap.c`, headers in `gemm_conv_f16_w32.comp:22-27` vs
  `gemm_conv_f16_tiled64.comp:26-27`). w32 variants exist for FP16/INT8/INT4 conv GEMMs and
  backward GEMMs; dispatch prefers w32 (`vk_backend.c:798-803,880-885,920-921`).
  Inconsistency: the big plain-GEMM tiles (`tile128`, `bn128`, `k128`) are wave64-only and
  become unreachable under forcing — fine, since w32 tiled64 is preferred, but the inventory
  is misleading.
- **LDS:** 64 KB/WG budget (`docs/hardware/RDNA.md:19-20`); CU-mode vs WGP-mode placement is
  driver-chosen in Vulkan (`RDNA.md:23-24`). Current usage ~18 KB/conv WG — headroom for
  BK128 or double-buffering (§2), at occupancy cost.
- **Bank conflicts:** mitigated by padding (72/80/68/20 strides), not XOR swizzling (§2).
- **Async queues:** single queue (`vk_ctx.queue`, `vk_backend.c:70-71`), but uploads,
  dispatch and download all ride one batched command buffer with an async host pipeline
  (depth 4) — GPU-side overlap of transfer and compute within a batch is limited to what
  the AMD scheduler overlaps on one queue. A second (transfer-only) queue for next-frame
  input upload would need timeline semaphores and a queue-family probe; expected gain is
  small for single-image latency, real only for streaming video (a stated LeCNN niche).
- **Dual-issue (VOPD) / packed FP16 VALU:** compiler's problem; `float16_t` vec4 arithmetic
  in direct/tiled kernels should already hit `V_PK_*`. Uniform loop bounds/scalars kept in
  push constants help the scalar unit (`RDNA.md:13-14`) — already the style.
- **DPP/PERMLANE subgroup reductions** could speed GAP/softmax (currently LDS trees,
  `gap_reduce.comp`, `softmax_ch.comp`), but GAP is already parallel and not the bottleneck
  in-model; softmax_ch is used in few zoo models.

**(d) Sketch + effort.** Mostly S: (i) add w32 variants or delete wave64-only plain-GEMM
tiles to shrink the surface; (ii) sweep SGEMM/coop tile shapes under forced wave32 with a
locked-clock bench harness (the variance caveat, §0) — this is §2 measured properly;
(iii) prototype a second queue behind a feature flag only if a streaming use case lands (M).

**(e) Risk.** Low. Main trap: assuming VULKAN.md's generic "subgroup = 32 on RDNA"
(`docs/hardware/VULKAN.md:19-20`) — empirically the AMD Vulkan driver defaults compute to
64 and the ISA's WMMA is wave32-shaped (`README.md:84-85`); keep the probe (`vk_backend.c:1114-1122`)
and never dispatch coop kernels without checking the pipeline's forced size.

---

## Ranking: (expected gain × probability) / effort

Scoring: gain = model-level speedup on the affected zoo subset; probability = chance the
gain materialises on this hardware/driver without a rewrite; effort S/M/L per §0 key.
Scores are ordinal (1–5 per factor), for prioritisation discussion, not measurement.

| # | Trick | Gain | Prob. | Effort | Score | Why here (one line) |
|---|---|---|---|---|---|---|
| 1 | **Enable INT8/INT4 implicit GEMM for 3×3** (§8d.1) | 4 | 4 | S | **16** | Kernels + 1.4–1.8× bench numbers already exist; executor guard is the only blocker |
| 2 | **Epilogue act descriptor + converter act-fold** (§3d.1–2) | 3 | 5 | S | **15** | Every ONNX conv+ReLU currently pays copy+pass; silu/gelu unlock EfficientNet/YOLO fusion |
| 3 | **Capture/replay plans + arena + descriptor cache** (§7) | 3 | 5 | M | **7.5** | 10–45% wall on small/medium models; host overhead is proven in-repo, bones exist |
| 4 | **Implicit-GEMM tuning: rasterization → frag-load-first → swizzle/BK** (§2) | 5 | 3 | M | **7.5** | Largest ceiling (7.4 vs 28 TFLOPS) but RDNA3 already punished one naive attempt |
| 5 | **Graph pass pack: DCE + CSE + conv-add marking** (§6d.1–3, §3d.3) | 2 | 5 | S | **10**→*but small absolute gain* | Cheapest items in the report; do them alongside #2, don't staff them alone |
| 6 | **FP16-everywhere graph mode** (§8d.2) | 4 | 3 | M | **6** | 3.5× on 1×1s already visible; blocked on FP16 elementwise kernels + scratch-convert removal |
| 7 | **Weight panel repacking** (§9) | 2 | 4 | M | **4** | INT4 repack is the template; 10–30% of GEMM load time, no accuracy risk |
| 8 | **Winograd F(2,3), then F(4,3)** (§1) | 5 | 3 | L | **~3** | 2.25×/4× fewer multiplies on the dominant op, but L effort and epilogue-transform risk |
| 9 | **Split-K GEMM** (§8d.4) | 2 | 3 | M | **3** | Only late-stage/skinny shapes; small FLOPs share in this zoo |
| 10 | **Packed NHWC/channels-last** (§4) | 3 | 2 | L | **~1.5** | Zoo counter-evidence: DW at parity, MobileNet already winning; doubles kernel surface |
| 11 | **FFT conv** (§5) | 1 | 2 | L | **~0.7** | Zoo's large kernels are stride≥2 or depthwise — ineligible by construction |

### Suggested order of attack

1. **Week-scale frees:** §8d.1 (INT guards) + §3d.1–2 (act epilogue + converter fold) +
   §6 DCE/CSE. All S, all testable against existing goldens, compounds to maybe 1.3–2× on
   quantized/FP32 models respectively.
2. **Sensitivity first, then capture:** run a locked-clock tile/raster sweep (§2d.1, §10d.ii)
   to bank the free GEMM wins; in parallel, §7 capture/replay (M) since it changes executor
   structure that §8d.2 and §9 build on — do capture *before* FP16-everywhere so the new
   kernels land inside the plan cache.
3. **FP16-everywhere (§8d.2) + panel repacking (§9)** once plans exist.
4. **Winograd F(2,3) (§1)** as the one big-ticket item, FP16 first, F(4,3) behind an
   accuracy gate. Revisit packed layout (§4) / FFT (§5) only with a workload that demands them.

*Method note: where the repo's docs and code disagree in vintage (e.g. `docs/TINYGRAD_STUDY.md`
predates some executor features — broadcast ADD now exists at `executor.c:573-585`, pooling/GAP
nodes exist), this report follows the code. Line citations are to the tree as surveyed.*
