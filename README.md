# LeCNN

A minimal, inference-first deep-learning framework in **C11 + Vulkan**, specialized for
fast image-processing CNNs: super-resolution, restoration, deblurring, and video enhancement.

LeCNN is not a PyTorch clone. It is a small execution engine — tensors, a graph, a memory
planner, and GPU compute kernels — built around the handful of operators those workloads
actually need, with CPU reference implementations as the correctness oracle for every kernel.

**Status: v0.1.0 — first working prototype.** A complete ESPCN super-resolution network
(Conv→ReLU→Conv→ReLU→Conv→PixelShuffle) runs end-to-end on Vulkan, bit-compared against
the CPU reference (max diff ~7e-8 in tests). See [Roadmap](#roadmap) for what is and isn't
implemented yet.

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

AMD Radeon RX 7600, Release build. These are *v0.1 upper bounds* — the direct-convolution
kernel is naive and every dispatch currently synchronizes with the host. They are a
baseline to beat, not a claim of beating NCNN/PyTorch.

| Workload | CPU | Vulkan (wall) | Vulkan (GPU) | PyTorch-ROCm (GPU) |
|---|---|---|---|---|
| ESPCN 1280×720 → 5120×2880, scale 4 | — | ~152 ms | — | FP32 14.5 ms / FP16 8.1 ms |
| Single conv 1×64×128×128, 3×3, +ReLU | ~1870 ms | ~4.1 ms | **1.51 ms** | FP32 0.179 ms / FP16 0.112 ms |
| Single depthwise conv 1×64×128×128, 3×3 | ~15.8 ms | ~3.0 ms | **0.42 ms** | FP32 0.391 ms / FP16 0.385 ms |
| INT4 dense conv (same shapes) | ~1944 ms | ~6.6 ms | 3.02 ms | — |

PyTorch measured same-day on this machine with `benchmarks/compare_pytorch.py`
(torch 2.9.1+rocm7.2.1, RX 7600); LeCNN wall includes host upload/download + sync,
GPU column is from Vulkan timestamp queries, so compare GPU↔GPU.

History of the big wins so far: batched single-submission dispatch; persistent
staging (HOST_CACHED readback — write-combined download measured 11 ms/4 MB and
was most of ESPCN's first 550 ms); shared-memory tiled conv + OC-blocking ×4.
Remaining kernel gap vs PyTorch on dense conv (~8×) is the implicit-GEMM /
cooperative-matrix work — see `docs/hardware/` for the RDNA/Vulkan study that
drives it (RDNA3 WMMA 16×16×16 incl. INT4 at ISA level; Vulkan exposes
FP16/INT8 coop-matrix, INT4 = unpack→dot). INT4 weights are 8× smaller and
verified bit-comparable to dequantized FP32; the naive INT4 kernel is slower
than tiled FP32 at cache-resident sizes and needs its tiled version.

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
src/quantization/  INT8 per-channel quantize/dequantize utilities
src/training/      CPU-reference backward ops, L1 loss, AdamW optimizer
shaders/           GLSL compute shaders, compiled to SPIR-V at build time and embedded
examples/          espcn_demo
tools/             lecnn_benchmark (single-conv CPU vs Vulkan)
tests/             correctness suite: CPU↔Vulkan golden, .lecnn round-trip, gradcheck, AdamW
```

Key design points:

- **Canonical logical layout NCHW, FP32 reference.** Other dtypes/layouts are declared
  in the API (`lecnn_dtype`, `lecnn_layout`) but only F32/NCHW kernels exist in v0.1.
- **Graph executor with liveness-based reuse.** Intermediate tensors are freed after
  their last consumer; Vulkan buffers come from a size-keyed pool so steady-state
  inference does not reallocate per node.
- **Fused Conv+ReLU** is a single dispatch (`relu` flag in the conv shader).
- **Grouped convolution (incl. depthwise)** runs on Vulkan via the same conv shader
  (`groups` push constant); dense conv additionally uses output-channel blocking ×4.
- Operators so far: Conv2D (dense/grouped/depthwise/1×1), ReLU, LeakyReLU, PixelShuffle,
  Add, Mul, Clamp — each with CPU reference + Vulkan kernel + golden test where applicable.
- **`.lecnn` native model format** (see `docs/FORMAT.md`): header, tensor slots with
  weight payloads, graph nodes. Save/load round-trips are covered by tests.

## Roadmap

| Phase | Scope | Status |
|---|---|---|
| 1. Foundation | C11 project, Vulkan init, tensors, allocators, first compute shader | ✅ v0.1 |
| 2. Inference engine | Graph, shape inference, model loader, CPU+vulkan executors, memory reuse | ✅ v0.1 (core subset) |
| 3. CNN optimization | Direct/1×1/depthwise conv, fusion, autotuning; bigger operator set | 🚧 direct+grouped(depthwise)+1×1 conv on GPU, fused ReLU, Mul/Clamp ops, residual-block & EDSR-lite builders; tiled/Winograd GEMM pending |
| 4. Advanced inference | Implicit GEMM, Winograd, packed layouts, FP16 paths, pipeline cache tuning | ⏳ |
| 5. Quantization | INT8 kernels, calibration/PTQ, INT4/FP8/FP4, mixed precision | 🚧 INT4 weight-only GPU kernel (verified vs dequantized FP32) + CPU INT8/INT4 quantizers; FP16 path next |
| 6. Model ecosystem | ONNX importer, Python bindings, converter tools | ⏳ |
| 7. Training | Vulkan backward kernels, autograd graph, FP16+FP32-master training, QAT | 🚧 CPU reference backward + AdamW |
| 8. Extreme optimization | Per-arch kernels, auto precision selection, autotuning, multi-device | ⏳ |

Nothing in later phases is claimed as done. Benchmarks against NCNN/PyTorch/ONNX Runtime
under identical hardware/precision/quality are a project goal (§8 of the design proposal),
not a v0.1 result.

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
