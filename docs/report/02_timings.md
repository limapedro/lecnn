# LeCNN timing analysis — RX 7600 (deep dive)

Sources: `docs/OP_BENCH.md` + `benchmarks/results_ops.json` (26 1-node ops),
`docs/MODELS30.md` + `benchmarks/results_models30.json` (26 models),
README measured table, plus **new profiling runs this session**:
`LECNN_PROFILE=1 lecnn_run.exe <model> 1 3 H W 3` on 8 converted models in
`benchmarks/tmp_bench/` (resnet18, mobilenet_v3_small, efficientnet_b0,
esrgan_g, deeplabv3_resnet50, fcn_resnet50, densenet121, espcn_x4) and
`lecnn_benchmark.exe --iters 5` (no profile env — clean run). All derived
numbers below were computed programmatically (python) from the two JSON
files; no code was modified.

Hardware reference: RX 7600, FP32 peak ≈ 21.9 TFLOPS, GDDR6 bandwidth
288 GB/s spec-sheet (224 GB/s is used as the conservative denominator in
roofline percentages below, per task brief; percentages vs 288 GB/s are
0.78× those quoted). README warns of ±30–50% clock variance on short
kernels — this session's re-runs were sometimes worse (see §4), so treat
any single sub-10 ms number as ±2× unless corroborated.

---

## 1. Op league table

### 1.1 Methodology caveat — what "GPU ms" actually contains

Verified in source, not just documented:

* One timestamp pair wraps the **whole batch**: `vkCmdWriteTimestamp(TOP)`
  in `vk_batch_begin`, `BOTTOM` at submit (`vk_backend.c:496,505`).
  `last_gpu_ms` is that pair's delta, accumulated over flushes.
* Input upload is recorded **inside** the batch
  (`vk_upload` → host `memcpy` to staging ring + `vkCmdCopyBuffer`,
  executor.c:262), so the PCIe staging→VRAM copy is *inside* GPU time.
  The host-side `memcpy` into staging is *not* (it lands in "record" time).
* Weights are **cached**: `upload_weight` skips re-upload when
  `device_version == version` (executor.c:168–170). Only `mark_dirty`
  (training) or first execute re-uploads weights. Steady-state model runs
  therefore contain **zero weight-transfer time** in GPU ms.
* Output download is **outside** the timestamps (after `vk_batch_end`,
  executor.c:875) but inside wall time.
* Torch times exclude all transfers and (for `transpose_0231`, a view op)
  may exclude materialisation entirely — see §1.3.

**Estimating the upload floor.** Ops whose kernel work is trivial all
cluster at ≈0.32–0.35 ms for a 4.19 MB input (maxpool 0.327, avgpool 0.328,
gap 0.324, batchnorm 0.328, softmax 0.352) regardless of kernel content —
that is the upload floor for 4.19 MB. GAP's kernel must read the full
4.19 MB (≈0.02–0.04 ms at 100–224 GB/s), so upload alone ≈0.29–0.31 ms,
i.e. **effective in-batch H2D copy ≈ 13.5 GB/s** (staging buffer is
HOST_VISIBLE|COHERENT; this is far below PCIe4 x16 peak — the staging
path, not the bus, is the limit). Cross-check: linear_512_1000
(2 KB input) floors at 0.042 ms, giving a fixed per-batch
timestamp/dispatch overhead of roughly 0.03–0.04 ms. Pure-kernel estimates
below use `pure ≈ gpu − input_bytes/13.5 GB/s` (serial copy-then-dispatch
in one command buffer). Sensitivity: at 20 GB/s the pure estimates for
small ops roughly double; the upload-bound *classification* is unchanged
because upload is ≥60% of measured GPU under any assumption in 13–25 GB/s.
Pure estimates are therefore **lower bounds** on kernel time.

### 1.2 League table (reference shapes from results_ops.json)

Classification: FAST ≪1× torch pure, PARITY 0.7–1.4×, SLOW >1.4×,
UPLOAD-BOUND = upload ≥60% of measured GPU (kernel verdict from pure est.).

| op | input | torch ms | lecnn GPU ms | pure est. ms | ratio GPU/torch | pure/torch | class |
|---|---|---:|---:|---:|---:|---:|---|
| conv1x1_64_128¹ | 64×128×128 | 0.286 | 0.347 | 0.036 | 1.21× | 0.13× | PARITY→FAST² |
| conv3x3_64_128¹ | 64×128×128 | 0.151 | 0.572 | 0.261 | 3.80× | 1.74× | **SLOW** |
| conv3x3_128_128 | 128×128×128 | 0.289 | 1.625 | 1.004 | 5.63× | 3.48× | **SLOW** |
| conv3x3_3to64 stem | 3×128×128 | 0.110 | 0.045 | 0.030 | 0.41× | 0.28× | FAST |
| dwconv3x3_64 | 64×128×128 | 0.334 | 0.356 | 0.045 | 1.07× | 0.14× | PARITY→FAST² |
| relu | 64×256×256 | 0.107 | 1.335 | 0.092 | 12.43× | 0.86× | UPLOAD-BOUND (parity kernel) |
| leakyrelu | 64×256×256 | 0.112 | 1.338 | 0.095 | 11.98× | 0.85× | UPLOAD-BOUND (parity) |
| sigmoid | 64×256×256 | 0.149 | 1.301 | 0.058 | 8.76× | 0.39× | UPLOAD-BOUND (fast) |
| silu | 64×256×256 | 0.148 | 1.638 | 0.395 | 11.06× | 2.67× | UPLOAD-BOUND, kernel SLOW |
| gelu | 64×256×256 | 0.117 | 2.233 | 0.990 | 19.09× | 8.47× | UPLOAD-BOUND, kernel **SLOW** |
| mish | 64×256×256 | 0.207 | 1.744 | 0.501 | 8.42× | 2.42× | UPLOAD-BOUND, kernel SLOW |
| tanh | 64×256×256 | 0.143 | 1.513 | 0.270 | 10.55× | 1.88× | UPLOAD-BOUND, kernel SLOW |
| hardswish | 64×256×256 | 0.145 | 1.586 | 0.343 | 10.91× | 2.36× | UPLOAD-BOUND, kernel SLOW |
| add | 64×256×256 | 0.107 | 1.303 | 0.060 | 12.15× | 0.56× | UPLOAD-BOUND (fast) |
| mul | 64×256×256 | 0.100 | 1.500 | 0.257 | 14.96× | 2.56× | UPLOAD-BOUND, kernel SLOW |
| maxpool2 | 64×128×128 | 0.075 | 0.327 | 0.016 | 4.38× | 0.22× | UPLOAD-BOUND (fast) |
| avgpool2 | 64×128×128 | 0.039 | 0.328 | 0.017 | 8.50× | 0.45× | UPLOAD-BOUND (fast) |
| gap | 64×128×128 | 0.049 | 0.324 | 0.013 | 6.64× | 0.27× | UPLOAD-BOUND (fast) |
| softmax_ch | 64×128×128 | 0.097 | 0.352 | 0.041 | 3.61× | 0.42× | UPLOAD-BOUND (fast) |
| resize_nearest_x2 | 64×128×128 | 0.101 | 0.363 | 0.052 | 3.58× | 0.52× | UPLOAD-BOUND (fast) |
| resize_bilinear_x2 | 64×128×128 | 0.155 | 0.370 | 0.059 | 2.39× | 0.38× | UPLOAD-BOUND (fast) |
| transpose_0231 | 32×128×128 | 0.004 | 0.180 | 0.025 | 41.67× | 5.71× | UPLOAD-BOUND; torch # is a view artefact⁴ |
| pixelshuffle2 | 128×128×128 | 0.099 | 0.866 | 0.245 | 8.73× | 2.47× | UPLOAD-BOUND, kernel SLOW |
| concat_ch | 32×128×128 | 0.063 | 0.196 | 0.041 | 3.13× | 0.65× | UPLOAD-BOUND (parity/fast) |
| linear_512_1000 | 512×1×1 | 0.146 | 0.042 | 0.042 | 0.29× | 0.29× | FAST |
| batchnorm_eval | 64×128×128 | 0.072 | 0.328 | 0.017 | 4.54× | 0.24× | UPLOAD-BOUND (fast; BN is folded in models anyway) |

¹ Naming trap in `bench_models.py:381-382`: `conv1x1_64_128` is actually
`Conv2d(64,64,1)` and `conv3x3_64_128` is `Conv2d(64,64,3)` — the suffix
is the input shape, not cout. FLOPS below use the true 64→64.
² "→FAST" means the pure estimate is implausibly good (see §3): treat
these two as "parity or better, upload-inflated measurement", not literal
0.13×.
⁴ Torch `permute` is a view; `torch_checksum_and_time` materialises it
only in the post-timing `.numpy()` conversion. 0.004 ms is not a kernel
time and the 41.67× ratio is meaningless. LeCNN's transpose is a real copy.

### 1.3 What the league actually says

* **The only unambiguous SLOW compute kernels are dense 3×3 conv** (pure
  1.74× and 3.48× vs MIOpen; the bigger shape is worse) and, among
  elementwise, **gelu (8.5× pure), silu/mish/hardswish/mul (~2.4–2.7× pure)**.
  Everything else elementwise/copy-like is parity-to-fast once upload is
  subtracted — the 8–19× headline ratios for activations are ~85–95%
  upload, not kernel inferiority.
* **1×1 conv and depthwise conv are not problems** at this shape
  (measured ratios 1.21×/1.07× *including* a 0.31 ms upload floor;
  pure kernel is at or below torch time). This is corroborated at model
  level (§2): every model LeCNN wins (MobileNetV3, ShuffleNet, MNASNet,
  EfficientNet, RegNet) is 1×1/depthwise-dominated, and every model it
  loses badly (ESRGAN 7.5×, WideResNet50 4.8×, VGG16 3.9×, ResNet50 2.7×)
  is dense-3×3-dominated.
* Stem conv (3→64) and linear head are genuinely FAST (0.41×, 0.29×
  measured, negligible upload) — small-K GEMM shapes suit the direct kernels.

---

## 2. Per-model breakdown (new profiler runs)

`LECNN_PROFILE=1` prints per-execute: infer+begin, record-nodes,
batch_end(submit+wait)+gpu, download. Steady-state = iters 1–3 (iter 0 is
pipeline creation + weight upload; see §4). **There are no per-node GPU
timestamps** — one timestamp pair per batch (vk_backend.c:496,505) — so
per-op dominance below is estimated from ONNX graph shapes × op times
(OP_BENCH pure estimates), and I flag it as estimation. No node exceeded
the 20 ms host-record print threshold in any steady iteration, and no
FP16 CPU fallbacks fired, in all 8 models.

| model | today wall/GPU (ms) | json wall/GPU | steady record | steady download | verdict |
|---|---|---|---|---|---|
| resnet18 | 10.42 / 9.48 | 6.63 / 5.72 | 0.51–0.68 | 0.12–0.15 | GPU-bound; record+download ≈11% |
| mobilenet_v3_small | 7.29 / 5.81 | 3.52 / 2.26 | 0.93–1.16 | 0.16 | GPU-bound (today); record ≈17% |
| efficientnet_b0 | 13.62 / 11.59 | 9.52 / 8.09 | 1.44–1.96 | 0.12–0.20 | GPU-bound; record ≈13% |
| esrgan_g | 146.4 / 144.3 | 154.2 / 152.4 | 0.62–1.06 | 0.87–0.93 | Pure GPU compute (98.6%) |
| deeplabv3_r50 | 64.7 / 54.4 | 53.9 / 43.6 | 2.2–11.1 ⚠ | 1.38–1.47 | GPU + sporadic record waits |
| fcn_resnet50 | 49.2 / 38.8 | 42.2 / 32.0 | 0.43–11.8 ⚠ | 1.58–1.81 | GPU + sporadic record waits |
| densenet121 | 57.0 / 39.1 | 53.8 / 40.9 | 10.6–17.4 ⚠ | 0.17–0.29 | **Record ≈30% of wall** |
| espcn_x4 | 2.81 / 1.07 | 2.25 / 0.56 | 0.32–0.56 | 0.92–0.95 | Download ≈ GPU time |

⚠ Record time varies 5–25× between steady iterations of the *same* model.
That variance is not pure recording cost: recording can block in
`pending_wait_oldest` via buffer-pool/flush paths (`vk_backend.c:282,558,673`
— pool allocation failure/wrap waits for the oldest pending batch), which
serialises host recording behind GPU execution. Median record is the
honest steady figure; the spikes are the tail.

**Where GPU time goes (shape×op estimate — no per-node GPU timestamps exist):**

* **resnet18** (20 convs, 3.63 GFLOP): dense 3×3 = 89% of conv FLOPs
  (25.5% at 64×56², 19.1% each at 128×28²/256×14²/512×7²), 7×7 stem 6.5%.
  At the pure-kernel conv rate measured in §3 (~4.6 TFLOPS at 128²) the
  convs alone predict ≈0.8 ms — yet GPU is 5.7–9.5 ms. The gap is
  small-spatial-size inefficiency (7×7 and 14×14 convs cannot fill the
  SGEMM tiles) plus 17 separate ReLU + 8 Add kernels each re-reading their
  tensors. Estimate: dense conv ≈60–75% of GPU, elementwise traffic ≈25–40%.
* **mobilenet_v3_small** (52 convs, 0.11 GFLOP, GPU 2.26 ms ⇒ 0.05 TFLOPS):
  *not* compute. 1×1 expansions dominate FLOPs but are tiny at 7²–28²;
  19 HardSwish + 14 ReLU + 9 sigmoid-mul SE triples (each: GAP read of the
  whole tensor + tiny elementwise) make it launch/traffic bound. It still
  beats torch 2.6× because ROCm pays the same per-kernel overheads worse.
* **efficientnet_b0** (81 convs, 0.77 GFLOP, 298 ONNX nodes, GPU 8.09 ms ⇒
  0.10 TFLOPS): the extreme case — 65 Sigmoid + 65 Mul SE pairs and 17 GAPs.
  FLOPs are irrelevant; time is tensor-traffic and kernel count. LeCNN wins
  vs torch (10.1 ms) only because MIOpen/ROCm is slower still on these shapes.
* **esrgan_g** (26 convs, 242 GFLOP, GPU 152 ms ⇒ 1.59 TFLOPS): the opposite
  extreme — genuinely compute-bound. Top-3 conv shapes (cin 512/352/192→160,
  3×3, @128²) = 82% of FLOPs. Concat traffic (16 concats, ≲0.5 GB total)
  is <3% at any plausible bandwidth. **>90% of GPU time is dense 3×3 conv.**
* **deeplabv3_resnet50** (61 convs, ≈82 GFLOP incl. dilated ASPP, GPU 43.6 ⇒
  1.88 TFLOPS vs torch's 0.19): dominated by the ASPP 2048→256 dilated 3×3
  (35% of FLOPs) + ResNet50 backbone 3×3s. LeCNN wins 10× because its direct
  dilated kernel avoids whatever pathological path ROCm takes for dilation
  (435 ms!) — this win is *torch's* bug-shaped loss, not LeCNN speed.
* **densenet121** (120 convs, 5.7 GFLOP, GPU 40.9 ms ⇒ **0.14 TFLOPS**):
  62 concats copying ever-growing dense tensors + 121 ReLUs + 120 mostly
  cout=32 convs at 56². Neither compute nor FLOP-bound: copy traffic and
  ~350 kernel launches. Plus the 10–17 ms host record time above.
* **espcn_x4** (3 convs, 1.21 GFLOP, GPU 0.56 ms ⇒ 2.17 TFLOPS): 87% of FLOPs
  in the two mid 3×3 convs @128². Healthiest TFLOPS of any model here.

`lecnn_benchmark --iters 5` (clean, this session) corroborates the conv
picture with internally-consistent paths: FP32 dense 3×3+ReLU 64→64 @128²
GPU 1.208 ms (note: 2.1× the ops-bench 0.572 ms — benchmark uses the
per-dispatch-sync v0.1 path and a fused-ReLU kernel selection, ops bench
uses batched lecnn_run; use trends within each harness, not across),
FP16 3×3 0.637 ms, INT4×INT8 3×3 0.499 ms, INT8×INT8 3×3 0.464 ms,
FP16 1×1 0.217 ms vs FP32 1×1 0.380 ms, depthwise 0.460 ms,
8-block residual chain (32ch@128², batched) 4.208 ms ⇒ 0.53 ms/block-pair.

---

## 3. Roofline analysis

Achieved rates computed from results_ops.json (traffic = minimal
read+write of FP32 tensors; FLOPs = 2·MACs):

| kernel | traffic (MB) | lecnn meas. GB/s | pure-est GB/s | torch GB/s | % of 224 GB/s (pure) | bound by |
|---|---:|---:|---:|---:|---:|---|
| relu (in-place) | 33.6 | 25 | 365⁴ | 312 | >100%⁴ | upload (measured) |
| add/mul | 50.3 | 34–39 | 196–838⁴ | 470–502 | —⁴ | upload (measured) |
| maxpool/avgpool/gap | 5.2 | 16 | 260–400⁴ | 70–136 | >100%⁴ | upload (measured) |
| resize_bilinear_x2 | 21.0 | 57 | 356⁴ | 135 | >100%⁴ | upload (measured) |
| concat_ch | 12.6 | 43 | 308⁴ | 134 | >100%⁴ | upload (measured) |
| transpose_0231 | 4.2 | 23 | 168 | (view) | 75% | upload (measured) |
| pixelshuffle2 | 16.8 | 19 | 69 | 169 | 31% | kernel (copy layout) |
| dwconv3x3_64 | 8.4 | 24 | 186 | 25 | 83% | upload (measured) |
| batchnorm (unfolded) | 8.4 | 26 | 494⁴ | 116 | >100%⁴ | upload (measured) |

⁴ Pure-estimate >224 GB/s is impossible — it means the 13.5 GB/s upload
fit is too pessimistic for these ops (upload likely ~20 GB/s, pure
kernel ~2× slower than the lower-bound estimate). The robust conclusion
is the *ordering*: measured GB/s (16–57) is 4–14× below peak for every
copy-class op, and ≥60% of that measured time is upload under any
assumption. In-model, these kernels run device-to-device (no upload),
so their true in-model rates are the pure-kernel rates — for relu/add/
pool/concat/resize those are parity-or-better vs torch (torch itself
hits 312–502 GB/s on the 256² elementwise ops, i.e. above the 224
denominator but under the 288 spec peak with L2 assistance).

Conv TFLOPS (measured op GPU includes upload; pure column subtracts it):

| path | shape | lecnn meas. | lecnn pure | torch | % FP32 peak (pure) |
|---|---|---:|---:|---:|---:|
| conv3×3 64→64 @128² | 1.21 GF | 2.11 TF | 4.6 TF | 8.02 TF | 21% |
| conv3×3 128→128 @128² | 4.83 GF | 2.97 TF | 4.8 TF | 16.74 TF | 22% |
| conv1×1 64→64 @128² | 0.27 GF | 0.39 TF | ~7 TF⁴ | 0.47 TF | —⁴ |
| dwconv 64 @128² | 0.02 GF | 0.05 TF | (mem-bound) | 0.06 TF | n/a |
| stem 3→64 3×3 | 0.06 GF | 1.26 TF | 1.9 TF | 0.51 TF | 9% |
| FP16 coop GEMM 2048³ (bench) | 17.2 GF | 7.46 TF | — | hipBLASLt 28–31 TF | 24% of hipBLASLt |
| FP16 3×3 implicit (bench) | 1.21 GF | 1.90 TF | — | — | — |
| INT8×INT8 3×3 (bench) | 1.21 GF | 2.60 TF | — | — | — |

**Memory-bound vs compute-bound verdicts:**
* Compute-bound (arithmetic intensity ≫ ridge): dense 3×3 conv — and it is
  *kernel*-bound, not hardware-bound: 21–22% of FP32 peak pure, vs MIOpen's
  37% (64ch) to 76% (128ch). The SGEMM tile/pipeline maturity gap the README
  describes is exactly this ~3.5× at 128ch.
* Memory/launch-bound: every elementwise, pool, resize, concat, transpose,
  pixelshuffle, depthwise, and SE-pattern op. In-model they run at pure-kernel
  rates (parity-class except gelu/silu/mish/hardswish/mul/pixelshuffle at
  2.4–8.5× pure-slow, and transpose whose torch comparator is void).
* The FP16 coop GEMM at 7.46 TFLOPS (naive 1-tile/wave kernel, 2048³) vs
  hipBLASLt 28–31 TFLOPS shows the same maturity gap in the *tensor* path —
  headroom exists without new hardware features.

---

## 4. Wall-vs-GPU gap at model level

From results_models30.json (26 models), wall/GPU: median 1.25×, mean 1.46×;
absolute gap median 1.09 ms. Computed correlations of the gap:
vs output size r=0.42, vs GPU time r=0.32, vs input size r=0.32,
**vs weight (.lecnn) size r=0.00**. Sorted by ratio, the worst are the
smallest-GPU models (espcn_x4 4.03×, edsr_lite 2.18×, yolov5_tiny 2.03×),
i.e. fixed costs don't amortise — the *ratio* correlates −0.50 with input
size and −0.33 with GPU time. Largest absolute gaps: densenet121 12.96 ms,
deeplabv3 10.27, fcn 10.17, convnext_tiny 4.74, fast_style 4.70.

Component evidence (profiler, §2) explains the gap completely — it is
**record + download + sync, not weights**:

1. **Weights are not re-uploaded per execute** (version-cached,
   executor.c:168–170; correlation with .lecnn size is 0.00 — vgg16 at
   1048 MB has a 1.09 ms gap, esrgan's 37 MB has 1.87 ms). The hypothesis
   "uploads of weights every execute" is **refuted** for steady state.
   What *does* happen once per model/context: iter-0 record time of
   12 ms (espcn) to 101 ms (esrgan_g) / 83 ms (densenet) — pipeline
   creation per kernel variant + first weight uploads. `lecnn_run`
   discards iter 0 as warmup, so **all published wall times exclude cold
   start**. That is a real deployment cost the benches hide.
2. **Record time** (steady): 0.3–2 ms for most models (~10–30 µs/node
   including descriptor/pool work), but 10–17 ms for densenet121 and
   spiky 0.4–11.8 ms for fcn/deeplab — recording blocks on pending-batch
   waits under pool pressure (§2). This fully accounts for densenet's
   suite-worst 12.96 ms gap despite a 4 KB output.
3. **Download**: measured ≈3.4–4 GB/s effective (espcn output 3.15 MB in
   0.93 ms; deeplab 5.51 MB in ~1.4 ms; esrgan 3.15 MB in ~0.9 ms) —
   HOST_CACHED readback, much slower than the 13.5 GB/s upload path.
   Dominates the gap whenever GPU time is small and output is large
   (espcn_x4: download 0.93 ms ≈ GPU 0.56–1.07 ms; fast_style's 12.6 MB
   output ≈ 3–4 ms of its 4.70 ms gap).
4. **Input upload** per execute is real but tiny at model level:
   0.6–0.8 MB classifiers ≈0.05 ms at 13.5 GB/s. It only dominates the
   1-node op benches (input = whole tensor, §1).
5. Sync/submit tail: `batch_end` wait exceeds reported GPU time by
   ~0.1–0.8 ms typically (submit + fence + timestamp reap).

Also note this session's re-runs vs the JSON: resnet18 GPU 9.48 vs 5.72 ms
(1.66×), mobilenet_v3_small 5.81 vs 2.26 (2.57×), espcn 1.07 vs 0.56 —
short-kernel clock behaviour is worse than the README's ±30–50% warning;
the 100+ ms models (esrgan, densenet) reproduce within ~5%. Model
*rankings* in the JSON are trustworthy; absolute sub-10 ms figures are not.

For the 1-node ops, wall/GPU of 3.6–47× decomposes the same way:
record ~0.3–0.5 ms fixed + input staging memcpy + output download
(e.g. relu: 16.8 MB output ≈4.8 ms at 3.5 GB/s — most of its 8.3 ms gap).

---

## 5. Top 10 optimization targets (ranked by expected model-level win)

| # | target | models hit | prize (est.) |
|---|---|---|---|
| 1 | **Dense 3×3 FP32 conv maturity** (SGEMM tiling/LDS swizzle/pipelining toward MIOpen; Winograd F(2×2,3×3) = 2.25× fewer FLOPs). Pure gap is 3.48× at 128ch, model gaps up to 7.5×. | esrgan_g, wide_resnet50_2, vgg16, resnet50/18, fast_style, unet, srcnn, alexnet, densenet (part) | ESRGAN GPU 152→~30–70 ms; wide_r50 36.9→~15; resnet50 16.9→~8; vgg 26.2→~12. Largest single prize in the suite (~120 ms on ESRGAN alone). |
| 2 | **Run converted dense convs on the FP16 coop/implicit path by default** (bench: FP16 3×3 0.637 ms vs FP32-path 1.208 ms in-harness; INT8×INT8 0.464 ms). Models30 graphs are FP32; the fast paths exist but aren't selected. | all dense-conv models above | ~1.5–2× on conv time if accuracy budget allows; overlaps #1 (pick one per model). |
| 3 | **Concat elimination for dense blocks** — write producer outputs directly into their slice of the concat tensor; no copy kernel, no extra traffic. | densenet121 (62 concats), esrgan_g (16), googlenet, unet_small | Densenet GPU 40.9 ms at 0.14 TF — traffic/launch bound; plausibly −30–50% GPU (≈12–20 ms) plus record relief. |
| 4 | **Host record path**: per-node recording cost + pool-pressure waits (`pending_wait_oldest` during record). Densenet steady record 10–17 ms; fcn/deeplab spikes to ~11 ms. Pre-allocate pool, cache descriptors, avoid waits mid-batch. | densenet121, deeplabv3, fcn, convnext, efficientnet (298 nodes) | Wall-only: densenet −10–17 ms (~25%), deeplab/fcn −5–10 ms tails. Pure wall win, zero GPU risk. |
| 5 | **SE-pattern fusion** (GAP→sigmoid→mul as epilogues of preceding/following convs): efficientnet has 65 sigmoid+65 mul+17 GAP; mobilenet_v3 9 SE triples. Each unfused SE re-reads whole tensors. | efficientnet_b0, mobilenet_v3_small, regnet, mnasnet | EfficientNet 8.09 ms at 0.10 TF is traffic-bound; −20–40% GPU plausible (≈2–3 ms), similar % mobilenet_v3. |
| 6 | **Activation kernel fixes**: gelu pure 8.5×, silu/mish/hardswish/mul ~2.4–2.7× vs torch (vec-math/approx: tanh-approx gelu, fused silu epilogue in conv). | convnext_tiny (gelu+LN), efficientnet (silu), yolov5 (silu), mobilenet_v3 (hardswish), shufflenet | ConvNeXt GPU 23.1 ms has gelu on every block; −10–25% on gelu/silu-heavy models. |
| 7 | **Conv+activation+bias fusion everywhere** (many graphs still pay separate relu/add kernels after convs whose kernels lack fused epilogues at some shapes). | resnet family (17 relu + 8 add), unet, vgg | Each unfused activation = full tensor read+write; resnet18 est. 25–40% of GPU is elementwise traffic (§2) — fusion recovers most of it. |
| 8 | **PixelShuffle/DepthToSpace vectorisation + fusion into producer conv epilogue** (pure 2.47× slow; no vec4 yet per OP_BENCH). | espcn, edsr_lite, esrgan_g (upsample), srcnn-adjacent SR models | At 720p→2880p the shuffle moves 177 MB; pure-kernel fix ≈2× on that traffic. Small at 128² bench shapes, large at deployment shapes. |
| 9 | **Download path** (3.4–4 GB/s HOST_CACHED readback): async/pipelined readback, or avoid download when output feeds another graph stage. | espcn/edsr/esrgan at 720p (177 MB output ≈45–55 ms), fast_style, segmentation models (5.5 MB ≈1.4 ms) | Wall-only: −40 ms class on 720p SR; −1–4 ms on seg/style models. GPU times unchanged — judge on wall. |
| 10 | **Cold-start**: pipeline-cache persistence + weight-upload overlap on first execute (iter-0 record 12–101 ms, currently excluded from all published wall times by warmup-discard). | every model, esp. esrgan/densenet/deeplab (65–101 ms) | No steady-state effect; removes 12–101 ms of first-frame latency. Matters for interactive/video use, invisible in current benches. |

Explicitly **not** targets, despite appearances: per-execute weight upload
(cached; §4), input upload at model level (≤0.8 MB, ≈0.05 ms), and the
elementwise kernels' headline 8–19× ratios (upload artefacts; §1). The
`lecnn_benchmark` ESPCN/ESRGAN 720p wall−GPU gaps (68 ms / 658 ms) should
not be used for target-setting: that run logs repeated 452–1888 MB buffer
allocation failures in the large-shape paths, so those two rows measure
fallback behaviour, not the kernels.

---

## Appendix: reproducibility

```
VK_ICD_FILENAMES=C:\Windows\System32\DriverStore\FileRepository\amdvlk.inf_amd64_1d6da6c2496b97d2\amd-vulkan64.json
LECNN_PROFILE=1 build\Release\lecnn_run.exe benchmarks\tmp_bench\<model>.lecnn 1 3 H W 3
build\Release\lecnn_benchmark.exe --iters 5   (without LECNN_PROFILE)
```
Model shapes: classification 224², segmentation/esrgan-bench 256²/128²,
esrgan_g bench input 128². JSON-derived tables recomputed with python
(stdlib + onnx shape inference for §2 FLOP shares). Known comparator
caveats: torch transpose time is a view artefact; torch deeplabv3 435 ms
reflects a pathological ROCm dilation path; 1-node op names
`conv*_64_128` are 64→64 (see §1.2 note ¹).
