# LeCNN

A minimal, inference-first deep-learning framework in **C11 + Vulkan**, specialized for
fast image-processing CNNs: super-resolution, restoration, deblurring, and video enhancement.

LeCNN is not a PyTorch clone. It is a small execution engine — tensors, a graph, a memory
planner, and GPU compute kernels — built around the handful of operators those workloads
actually need, with CPU reference implementations as the correctness oracle for every kernel.

**Status: v0.1.x — working end-to-end engine with training.** ESPCN, EDSR-lite and
ESRGAN generators run on Vulkan (CPU↔GPU outputs bit-compared in tests, diffs ~1e-7).
Precision paths: FP32 tiled conv, FP16 (tiled direct + cooperative-matrix implicit
GEMM), and INT4-weights×INT8-activations cooperative-matrix GEMM — all verified
against CPU references. Training: graph backward (CPU reference + GPU FP16 conv
backward via GEMMs), FP32-master mixed-precision AdamW, L1/MSE/Charbonnier losses,
and RaGAN alternating G/D updates (smoke-tested on a tiny ESRGAN). See
[Roadmap](#roadmap) for what is and isn't implemented yet, and `docs/hardware/`
for the RDNA 1–4 + Vulkan study behind the kernel choices.

## Quick start

Requirements: CMake ≥ 3.20, a C11 compiler, and (for the Vulkan backend) the
[Vulkan SDK](https://vulkan.lunarg.com/) with `glslc` or `glslangValidator` on
`VULKAN_SDK`. Without Vulkan the library builds CPU-only.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Run the ESPCN demo (720p input, 4× upscale, synthetic weights/input):

```sh
./build/Release/espcn_demo --backend vulkan --width 1280 --height 720 --scale 4 --iters 3
./build/Release/espcn_demo --backend cpu    --width 320  --height 240 --scale 4 --iters 1
./build/Release/lecnn_benchmark --iters 10
```

> Windows note: if `vulkan-1.dll` (the Vulkan loader) is not installed system-wide,
> place a loader next to the executable or add it to `PATH`. The loader is part of
> the Vulkan SDK runtime / your GPU driver install, and is not vendored here.

## Measured results (development machine)

AMD Radeon RX 7600 (RDNA3), Release build. GPU column = Vulkan timestamp queries
(kernel-only); wall includes host upload/download + sync. PyTorch-ROCm measured
same-day on this machine (`benchmarks/compare_pytorch.py`, torch 2.9.1+rocm7.2.1);
compare GPU↔GPU. Run-to-run clock variance on this machine is noticeable
(±30–50% on short kernels) — treat single digits as approximate.

| Workload (1×64×128×128 unless noted) | LeCNN GPU | PyTorch-ROCm GPU |
|---|---|---|
| Dense conv 3×3 FP32 (SGEMM implicit) | **0.85 ms** | 0.179 ms |
| Dense conv 3×3 FP16 (implicit GEMM) | **0.67 ms** | 0.112 ms |
| Dense conv 3×3 INT8×INT8 implicit GEMM | **0.47 ms** | — |
| Dense conv 3×3 INT4×INT8 implicit GEMM | **0.61 ms** | — |
| Depthwise conv 3×3 FP32 | 0.40 ms | 0.391 ms |
| 1×1 conv FP32 / FP16 (coop) / INT4×INT8 (coop) | 0.78 / **0.22 / 0.14 ms** | — |
| ESPCN 720p→2880p FP32 wall / FP16 GPU | 152 ms wall / 62 ms | FP32 14.5 ms / FP16 8.1 ms |
| ESPCN 720p→2880p (NCNN Vulkan, wall) | — | NCNN FP32 78.9 ms / FP16 76.6 ms |
| ESRGAN C32/b4 720p→2880p (FP32/FP16 wall) | ~1420–1500 / ~1500–1560 ms (GPU ~550–740 / ~480–610 ms) | FP32 3051 ms / FP16 755 ms |
| FP16 GEMM 2048³ (coop-matrix, wave32-forced) | 7.4 TFLOPS | hipBLASLt ≈ 28–31 TFLOPS |
| ResNet-18 (224²) | 3.9 ms GPU / 4.5 ms wall | 2.7 ms |
| MobileNetV3-Small (224²) | **1.7 ms GPU / 2.8 ms wall** | 4.8 ms |
| EfficientNet-B0 (224²) | **5.8 ms GPU / 7.4 ms wall** | 7.9 ms |
| FCN-ResNet50 (256²) | **24.9 ms GPU / 30.6 ms wall** | 234 ms |
| DeepLabV3-ResNet50 (256²) | **37.8 ms GPU / 46.9 ms wall** | 399 ms |
| ConvNeXt-Tiny (224²) | 21.4 ms GPU / 23.0 ms wall | 12.1 ms |
| ResNet-18 pretrained INT8 PTQ (cos 0.9994, top-1 agrees) | 2.6 ms GPU | — (torch `_int_mm` crashes here) |
| ResNet-18 pretrained INT4 PTQ (cos 0.844, needs group scales/QAT) | 4.1 ms GPU | — |

**30-model zoo:** 26/30 canonical CNNs (classification, segmentation, SR/restoration,
style, YOLO-style detection) convert from PyTorch/ONNX and match torch checksums —
full table in `docs/MODELS30.md`, per-op numbers in `docs/OP_BENCH.md`, harness in
`benchmarks/bench_models.py`. The 4 remaining failures are detection *postprocessing*
(ReduceMin/Max/NMS-area ops); backbones and heads convert. LeCNN beats PyTorch-ROCm
wall time on MobileNetV3, EfficientNet-B0, RegNet, ShuffleNet, MNASNet, FCN and
DeepLabV3 on this machine (ROCm is weak on several of these shapes); dense-conv
throughput (SGEMM paths) remains ~4–6× behind MIOpen.

History of the big wins: batched single-submission dispatch; persistent staging
(HOST_CACHED readback — write-combined download cost 11 ms/4 MB and most of
ESPCN's first 550 ms); shared-memory tiled conv + OC-blocking ×4;
cooperative-matrix implicit GEMM for FP16/INT8/INT4; FP32 SGEMM implicit GEMM;
wave32 subgroup forcing via `VK_EXT_subgroup_size_control` (the AMD Vulkan
driver defaults to wave64; forcing 32 matches RDNA's native WMMA shape);
direct accumulator-access fused epilogues (mapping probed empirically,
`benchmarks/probe_accmap.c`). Remaining gap vs PyTorch/hipBLASLt is kernel
maturity (tile sizes, LDS swizzling/pipelining), not API access. INT4 weights
are 8× smaller than FP32 (verified vs dequantized reference); native INT4
WMMA is not reachable through Vulkan on this driver — see the research
report `docs/hardware/INT4_VULKAN.md` (incl. the SPV_INTEL_int4 falsification
probe: module accepted, pipeline creation crashes AMDVLK).

## Usage

```c
#include <lecnn/lecnn.h>

lecnn_graph* graph = NULL;
lecnn_model_build_espcn(&graph, 4 /*scale*/, 64, 32, 12345 /*seed*/);

lecnn_tensor* in = &graph->slots[graph->input_slot];
int64_t shape[4] = {1, 3, 720, 1280};
lecnn_tensor_resize(in, 4, shape);
/* ... fill in->data with your image (NCHW, FP32) ... */

lecnn_context* ctx = NULL;
lecnn_context_create(&ctx, LECNN_BACKEND_VULKAN);
lecnn_graph_execute(ctx, graph);

lecnn_tensor* out = &graph->slots[graph->output_slot]; /* reads 1x3x2880x5120 */

lecnn_model_save(graph, "model.lecnn");   /* optional */
lecnn_context_destroy(ctx);               /* destroy ctx before graph */
lecnn_graph_destroy(graph);
```

Destroy the context **before** the graph: Vulkan buffers backing graph slots are
owned by the context's pool.

## Architecture

```
include/lecnn/     public C API (tensor, graph, backend, ops, model, quantization, training)
src/core/          tensor, graph, model (.lecnn format), executor (CPU + Vulkan paths)
src/ops/           CPU reference operators — the correctness oracle for all kernels
src/backend/vulkan/ device/queue setup, buffer pool, pipelines, dispatch (SPIR-V embedded)
src/quantization/  INT8/INT4 per-channel quantize/dequantize utilities
src/training/      graph trainer (FP32-master AdamW, FP16-packable compute weights,
                   L1/MSE/Charbonnier + RaGAN losses, GPU FP16 conv backward)
shaders/           GLSL compute shaders (conv tiled/FP16, coop-matrix GEMM FP16/INT4,
                   implicit conv, backward GEMMs, elementwise), compiled to SPIR-V
                   at build time and embedded
examples/          espcn_demo
tools/             lecnn_benchmark (per-op CPU vs Vulkan GPU-time + coop GEMM)
benchmarks/        compare_pytorch.py / rocm_ceiling.py (PyTorch-ROCm references)
tests/             correctness suite (22 groups): CPU↔Vulkan goldens for every kernel
                   path, .lecnn round-trip, gradcheck, INT4/FP16, training, RaGAN smoke
```

Key design points:

- **Canonical logical layout NCHW.** FP32 is the reference; FP16 and INT4-weight
  paths are first-class (executor auto-converts activations between dtypes via
  scratch convert kernels, so mixed graphs compose).
- **Graph executor with liveness-based reuse + batched dispatch.** One Vulkan
  submission per graph execution; intermediate buffers come from a size-keyed
  pool. Weight uploads are versioned (`lecnn_tensor_mark_dirty`) so training
  updates reach the device without leaking pool buffers.
- **Precision paths for conv** (auto-selected per node, CPU oracle-verified):
  FP32 direct/tiled · FP16 tiled direct · FP16 coop-matrix implicit GEMM ·
  INT4×INT8 coop-matrix implicit GEMM (nibbles unpacked to INT8 in LDS) ·
  INT4×FP32 naive kernel · grouped/depthwise direct. Fused Conv+ReLU where the
  kernel supports it; bias epilogue kernels otherwise.
- Operators: Conv2D (all variants above), ReLU, LeakyReLU, PixelShuffle, Add, Mul,
  Clamp, Concat — each with CPU reference + Vulkan kernel + golden test.
- **Training**: activation-saving forward, reverse-mode graph backward
  (CPU reference for all ops; GPU GEMM backward for eligible FP16 convs),
  FP32 master weights + AdamW, L1/MSE/Charbonnier losses, RaGAN alternating
  G/D updates via accumulate/apply + custom output gradients.
- **`.lecnn` native model format** (see `docs/FORMAT.md`): header, tensor slots with
  weight payloads, graph nodes. Save/load round-trips are covered by tests.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1. Foundation | C11 project, Vulkan init, tensors, allocators, first compute shader | ✅ v0.1 |
| 2. Inference engine | Graph, shape inference, model loader, CPU+vulkan executors, memory reuse | ✅ v0.1 (core subset) |
| 3. CNN optimization | Direct/1×1/depthwise conv, fusion, autotuning; bigger operator set | 🚧 tiled direct + grouped + fused ReLU, OC-blocking, Mul/Clamp/Concat, EDSR-lite + ESRGAN builders |
| 4. Advanced inference | Implicit GEMM, Winograd, packed layouts, FP16 paths, pipeline cache tuning | 🚧 implicit GEMM (FP32 SGEMM + FP16/INT8/INT4 coop, wave32-forced) done; Winograd + deeper pipelining pending |
| 5. Quantization | INT8 kernels, calibration/PTQ, INT4/FP8/FP4, mixed precision | 🚧 INT8×INT8 and INT4×INT8 coop GEMMs + FP16 paths done (verified); calibration tooling, FP8/FP4, QAT pending; native INT4 WMMA not exposed by Vulkan (see INT4_VULKAN.md) |
| 6. Model ecosystem | ONNX importer, Python bindings, converter tools | 🚧 ONNX importer (tools/lecnn_convert.py; ESPCN+ESRGAN round-trips verified vs torch) done; Python bindings pending |
| 7. Training | Vulkan backward kernels, autograd graph, FP16+FP32-master training, QAT | 🚧 graph trainer + GPU FP16 conv backward + RaGAN alternating updates + train_espcn demo done; perceptual/SSIM losses, QAT pending |
| 8. Extreme optimization | Per-arch kernels, auto precision selection, autotuning, multi-device | ⏳ (subgroup-size-adaptive dispatch done) |

Benchmarks vs PyTorch-ROCm on identical hardware are in
`benchmarks/compare_pytorch.py` (same-day measured, RX 7600), and vs NCNN
(Vulkan, built from source) via `benchmarks/ncnn_bench.cpp` +
`benchmarks/ncnn_espcn.py` (param/bin generated by hand; correctness verified
against torch). NCNN ESPCN wall ≈ 79 ms at 720p vs our ≈152 ms FP32 — NCNN's
mature Winograd/packed kernels are ahead of our current direct/GEMM paths on
this shape; closing that gap is kernel work, not API work.

## Hardware study

`docs/hardware/` contains the compiled RDNA 1–4 + Vulkan documentation study
(official ISA PDFs and Khronos/AMD pages downloaded to `sources/`, with
`fetch_sources.ps1` to re-download, and extraction scripts). Start with
`docs/hardware/RDNA.md` and `docs/hardware/VULKAN.md`.

## Development notes

- Build needs a GLSL compiler (`glslc` preferred, else `glslangValidator`); shaders in
  `shaders/` are compiled at build time and embedded as C arrays
  (`cmake/EmbedSpv.cmake` packs 4 bytes per `uint32` word — byte-per-word embedding
  produces invalid SPIR-V and was caught by exactly this).
- No Vulkan loader → `LECNN_WITH_VULKAN` auto-disables with a warning and the library
  builds CPU-only; tests then skip the Vulkan comparison.
- Validation layers help: `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation` caught a
  missing `vkEndCommandBuffer` during development.

## License

MIT — see [LICENSE](LICENSE).
