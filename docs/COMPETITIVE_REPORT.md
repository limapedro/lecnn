# LeCNN Competitive Report — what it takes to beat PyTorch-ROCm and NCNN

*Synthesized from four sub-investigations (same directory):*
*`01_code_audit.md` (codebase), `02_timings.md` (measured op/model timings),*
*`03_quantization.md` (INT8/INT4 integration design), `04_speed_tricks.md` (optimization survey).*
*All numbers RX 7600 (RDNA3), FP32 unless noted. GPU = Vulkan timestamps; note the*
*methodology caveat in `02_timings.md §1.1` (in-batch input upload is inside GPU time).*

---

## 1. Where we stand today (measured, not claimed)

**26/30 canonical CNNs** convert from PyTorch/ONNX and match torch checksums to ~1e-6
(`docs/MODELS30.md`). The 4 failures are detection *postprocessing* graphs
(ReduceMin/Max/NMS) — backbones and heads already convert.

| Workload | LeCNN | PyTorch-ROCm | NCNN (Vulkan) | Verdict |
|---|---|---|---|---|
| ResNet-18 224² | 3.9 ms GPU (2.5 ms best run) | 2.7 ms | 3.0 ms FP32 / 1.44 ms FP16 wall | 🟡 near parity FP32; NCNN FP16 ahead |
| ResNet-18 pretrained INT8 PTQ | 2.6 ms GPU, cosine 0.9994, top-1 agrees | — (`_int_mm` crashes) | no INT4 | 🟢 moat working |
| ESPCN training step 128² | 3.8 ms (FP32), 5.5 ms (FP16) | 1.7 ms median | n/a (no training) | 🔴 2.2× behind; was 91 ms before GPU backward |
| ESPCN training step 256² | 10.8 ms | 2.9 ms median | n/a | 🔴 3.7× behind (host syncs/downloads scale with activations) |
| ConvNeXt-Tiny 224² | 23.1 ms | 12.4 ms | — | 🔴 1.9× behind |
| MobileNetV3-S 224² | **2.3 ms** | 6.0 ms | — | 🟢 2.6× ahead |
| EfficientNet-B0 224² | **8.1 ms** | 10.1 ms | — | 🟢 ahead |
| ShuffleNetV2 224² | **2.2 ms** | 7.1 ms | — | 🟢 3.2× ahead |
| FCN-ResNet50 256² | **32 ms** | 250 ms | — | 🟢 (torch dilation path is pathological) |
| DeepLabV3 256² | **43.6 ms** | 435 ms | — | 🟢 (same caveat) |
| Dense 3×3 conv 128ch | 1.63 ms | 0.29 ms | — | 🔴 5.6× behind (MIOpen) |
| FP16 GEMM 2048³ | 7.4 TFLOPS | 28–31 (hipBLASLt) | — | 🔴 4× behind |
| ESPCN 720p→2880p | ~130 ms wall / ~60 ms GPU (FP16) | 8.1 ms GPU (FP16) | 76.6 ms wall (FP16) | 🔴 behind both |
| ESRGAN C32b4 720p | ~1,400 ms wall / ~550–640 ms GPU (FP32) | 3,051 ms FP32 / 755 ms FP16 | — | 🟢 FP32 / 🟡 FP16 |

**Reading:** we already win where torch-ROCm is weak (depthwise/SE/segmentation shapes,
dilated convs) and lose where MIOpen/hipBLASLt are mature (dense 3×3 conv, big GEMMs).
NCNN's ESPCN lead (79 ms wall vs our ~130–150 ms) is Winograd + packed-kernel maturity.
Neither competitor can follow us into INT4 (see §4) — that is the strategic opening.

## 2. What limits us (audit + timings, condensed)

### Host side — every dispatch pays full price (`01_code_audit.md` #1, #4)
- Fresh descriptor set + global `vkCmdPipelineBarrier` + binds **per dispatch**
  (`vk_backend.c:641-668,541-549`). Warm recording ≈9 µs/op (ResNet-18: 0.58 ms host
  for ~66 ops) — pure GPU idle, 10–45% of wall on small/medium models.
- Error returns inside the Vulkan node loop skip `vk_batch_end`, poisoning the context
  (`executor.c:259-338`). One bad node bricks subsequent executes. **Fix first (S).**
- O(nodes) liveness rescans per node (O(N²) total), redundant shape inference and
  host frees per execute. Cheap fixes, do with the above.

### Silent CPU fallbacks (`01_code_audit.md` #2)
FP16/INT4/INT8 convs that miss fast-path eligibility silently download, run scalar CPU
conv, re-upload — mid-batch. Worst offender: **INT8/INT4 implicit GEMMs are restricted
to 1×1 in the executor** even though the 3×3 shaders exist and measure 0.47 ms (INT8)
vs 0.85 ms FP32 SGEMM. Relaxing the guard (after correctness checks) is the single
cheapest 1.4–1.8× available (`04_speed_tricks.md` rank #1).

### Kernel maturity (`02_timings.md`, `04_speed_tricks.md` #4/#8)
- Dense 3×3 pure ≈4.6–4.8 TFLOPS ≈ 21% of FP32 peak (MIOpen 37–76%). SGEMM tiling has
  proven headroom (7.4 vs 28–31 TFLOPS FP16 GEMM) but RDNA3 already punished naive
  LDS double-buffering — rasterization + frag-load-first pipelining first, swizzle/BK
  sweep second, Winograd F(2,3) as the big-ticket item (2.25× fewer multiplies).
- Elementwise activations (gelu/silu/mish/hardswish/mul) are genuinely 2.4–8.5× off
  pure-kernel; vec4 kernels landed but converter never folds Conv→activation, so every
  ReLU/SiLU is a separate copy+dispatch (`lecnn_convert.py`, `executor.c:527-538`).
  Epilogue act-descriptor + converter peephole = rank #2 trick.
- GAP fixed (parallel workgroup reduce, 4×). PixelShuffle/concat are copy-class,
  ~16–57 GB/s effective including upload floors; vectorize when convenient.

### Memory (`01_code_audit.md` #3)
Exact-fit cache retains every ≤256 MB size forever; suballoc chunks quarantined to
batch fence; depth-1 async. At 720p (236 MB activations, ~1.18 GB RRDB concat) peak =
live + quarantined + retained — the OOM-drain bubbles measured earlier. Capture/replay
with an offline liveness arena (`04_speed_tricks.md` §7) is the structural fix.

### Training (`01_code_audit.md` #5)
Backward covers 7–8 of 30 ops; the zoo ops silently yield zero grads. Fine for the
inference-first thesis; must be explicit (error, not silence) before users hit it.

## 3. Op league (condensed from `02_timings.md §1`)

| Class | Ops | Status vs torch |
|---|---|---|
| **Ahead** | depthwise conv, stem conv (3→64), MobileNet/EfficientNet-class graphs, dilated conv, FCN/DeepLab | parity to 10× |
| **Parity** | pools, GAP (post-fix), resize, softmax-ch, linear heads, concat, batchnorm(affine) | ±2× (upload-floor distorted) |
| **Behind** | dense 3×3 conv (1.7–3.5× pure, 5.6× at 128ch shape), big GEMM (4×), gelu-family elementwise (2.4–8.5× pure), pixelshuffle (copy-bound) | kernel maturity |

## 4. The moat: lower precision (from `03_quantization.md`)

**Why competitors can't just follow:**
- PyTorch-ROCm on this very machine: `torch._int_mm` **crashes** (0xC0000005);
  no INT4 path at all in ROCm stack.
- NCNN Vulkan: INT8 exists, **no INT4** (and their INT4 WMMA probe path is
  driver-blocked like ours: no SINT4/UINT4 coop-matrix component type in Vulkan;
  SPV_INTEL_int4 pipeline creation crashes AMDVLK — falsified and documented).
- Our workaround — unpack INT4 nibbles to INT8 in LDS, run INT8 coop-matrix — is
  measured fastest on 1×1 (0.14 ms vs 0.78 FP32) and viable on 3×3 (0.61 ms) today,
  with 8× weight-size reduction. llama.cpp independently validates the same trick.

**The blocker is not kernels, it's the chain contract** (`03_quantization.md §1`):
fused INT4×INT8/INT8×INT8 epilogues output **FP32**; `infer()` never propagates
quantized dtypes; there is no INT8-activation producer or requantize step anywhere.
So a quantized graph runs layer 1 on GPU, then degrades to scalar/CPU fallbacks.
Also flagged: I4 packed-weight uploads skip version checks (stale-weight bug),
I8×F32 has no GPU path, elementwise shaders are FP32-typed (I8 tensors would corrupt).

**Plan (from `03_quantization.md §6`, condensed):**
1. INT8-emitting epilogues + per-tensor activation scales on tensors (keystone).
2. Requantize kernels (scale-ratio, fused into following conv prologue where possible);
   INT8-tolerant elementwise/pool/GAP (accumulate int32, requantize once).
3. PTQ tool: calibrate with existing `forward_save`, quantize post-BN-fold, per-op
   folding rules (residual adds in int domain with scale alignment, SE in FP32 island),
   first/last-layer FP16 policy, depthwise INT8 (bandwidth-bound → big win).
4. INT4: group-wise scales (g=64) for accuracy, keep unpack-to-INT8; target
   bandwidth-bound layers (1×1 stacks, depthwise) first.
5. QAT tiers in trainer (fake-quant + STE) after PTQ; fix I4 upload versioning.
Expected: INT8 dense 3×3 1.8× vs FP32 today (0.47 vs 0.85 ms) before any kernel
tuning; INT4 1×1 5.6×. On MobileNet-class graphs (already winning in FP32) INT8
compounds the lead; on ResNet it closes most of the MIOpen gap without Winograd.

## 5. Roadmap to "beat them" (prioritized)

*Status update after the optimization session that followed this report:*
Phase 0 done (INT guards relaxed with bounds-guarded tiles, Conv→act folding via
epilogue/in-place reuse, error-path batch cleanup, liveness table). Phase 1 largely
done (INT8 chain end-to-end: dequant-to-FP32 path + fused GEMMs + PTQ tool +
pretrained ResNet-18 INT8 cosine 0.9994; INT4 needs group scales/QAT). FP32 GPU
backward landed (training 91→5.4 ms/step). Winograd F(2,3) landed (ResNet-18
5.5→2.5–3.9 ms GPU). Remaining: capture/replay + device-resident training,
GEMM tuning beyond rasterization, INT4 group scales, detection postprocess ops.

**Phase 0 — free wins (days):** error-path batch cleanup; enable INT8/INT4 3×3 guards
(+ correctness gates); converter Conv→act folding + epilogue act descriptor
(silu/gelu/mish/hardswish); DCE/CSE graph pass; last-use table; silent-fallback
warnings behind `LECNN_PROFILE` → make them loud in debug builds.

**Phase 1 — quantization chain (the moat):** steps 1–3 above; PTQ for ResNet-18,
MobileNetV3, EfficientNet-B0 with accuracy reports vs torch PTQ; INT4 weight-only
mode for 1×1/depthwise-heavy nets. Target: INT8 ResNet-18 ≤ torch FP32 time with
<1% top-1 delta on synthetic calibration; INT4 model files 8× smaller.

**Phase 2 — host overhead:** capture/replay execution plans (cache descriptor sets +
command buffers per graph/shape, tinygrad-TinyJit-style), offline liveness arena
(replaces runtime pool quarantine), shape-inference caching. Target: wall/GPU ≤1.15×
on classification zoo.

**Phase 3 — kernel maturity:** locked-clock GEMM tuning sweep (rasterization,
frag-load-first, BK/swizzle) → Winograd F(2,3) FP16 for stride-1 3×3 → panel
repacking. Target: dense 3×3 within 2× of MIOpen; ESPCN wall ≤ NCNN.

**Phase 4 — completeness:** detection postprocess ops (ReduceMin/Max, Gather,
top-k) for the last 4 zoo models; training backward for zoo ops (or explicit errors);
FP16-everywhere graph mode.

## 6. Risks / honest limits

- Winograd's 2.25× multiply reduction doesn't linearly translate (transform overhead
  measured in `04`); do GEMM tuning first — it's proven headroom on this driver.
- Benchmark variance on this machine is ±30–50% on short kernels; all targets above
  need locked-clock or many-iteration measurement to verify.
- INT8 PTQ accuracy on depthwise/SE-heavy nets is the known failure mode; the phase-1
  policy (FP16 islands) exists because of it. QAT is the fallback, not the plan A.
- NCNN comparison is ESPCN-only today; extend `ncnn_bench` to ResNet/MobileNet
  before claiming broader wins.

*Sub-reports: `docs/report/01_code_audit.md`, `02_timings.md`, `03_quantization.md`,*
*`04_speed_tricks.md`. Raw data: `benchmarks/results_*.json`, `docs/OP_BENCH.md`, `docs/MODELS30.md`.*
