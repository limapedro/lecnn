# Vulkan ↔ RDNA — what the API can reach, and how to use it

Distilled from the Khronos sources in `sources/` + live probes on the
development machine (RX 7600, AMD Vulkan driver, Vulkan 1.4 implementation).

## Compute basics that bite (Khronos compute-shader guide)

- Bindings/descriptors are the tax on every dispatch; transient staging
  buffer creation + `vkMapMemory` churn showed up in LeCNN profiling as
  multi-ms host overhead — persistent staging rings and permanently-mapped
  HOST_COHERENT buffers (writes) / HOST_CACHED buffers (reads; write-combined
  readback measured ~11 ms per 4 MB!) fixed it. Lesson: profile transfers
  separately from kernels (we now also record GPU timestamps per batch).
- One submission with barriers beats thousands of submit+wait pairs:
  LeCNN records a whole graph into one command buffer, one submit + wait.

## Subgroups = waves (Khronos subgroups guide)

- Vulkan subgroup size is implementation-defined per operation; on RDNA it is
  **32** (Wave32). Shuffle/ballot/reduce builtins map to DPP/PERMLANE/LDS ops.
- Cooperative matrix operations are **subgroup-scope**: every lane of the
  subgroup must execute them convergently (no divergence).

## Cooperative matrices (`VK_KHR_cooperative_matrix`, core in Vulkan 1.3+)

From the extension spec + Khronos tutorial in `sources/`:

- SPIR-V `coopmat` type: component type × scope × rows × cols × use
  (matrix A / B / accumulator). `cooperativeMatrixLoadKHR` /
  `cooperativeMatrixMulAddKHR` / store in GLSL (`GLSL_KHR_cooperative_matrix`).
- **Supported shapes/types must be queried** via
  `VkPhysicalDeviceCooperativeMatrixPropertiesKHR`; there is no universal
  shape. AMD RDNA3 exposes 16×16×16 tiles at subgroup scope (the tutorial's
  "AMD might be 64" warning is exactly why you query, not assume — on RDNA3
  the ISA's matrices are striped across a 32-lane wave).
- Component types in the core extension start at **8-bit integers and FP16**;
  FP8 types arrive via `VK_EXT_cooperative_matrix_maintenance1`-era extensions.
  **INT4 is not a cooperative-matrix component type** — RDNA3 silicon has
  `V_WMMA_..._IU4` / `V_DOT8_..._IU4` (see RDNA.md), but Vulkan does not
  (yet) expose INT4 matrix ops. INT4-on-Vulkan therefore means:
  unpack nibbles → INT8 (`SPV_KHR_integer_dot_product` sdot → `V_DOT4_I32_I8`)
  or unpack → FP16 convert → packed-FP16/WMMA FMA. Both are pure register work
  on top of an 8× weight-traffic saving — still a large win where weights stream.
- This machine probes: `shaderFloat16=1, shaderInt8=1, cooperative_matrix=1`
  (extension present), so an FP16 coop-matrix implicit-GEMM conv is buildable
  today; the properties query decides exact 16×16×16 layouts at runtime.

## FP16 shader arithmetic (`VK_KHR_shader_float16_int8` / core 1.2+)

- `shaderFloat16` feature enables `float16_t` in SPIR-V/GLSL
  (`GL_EXT_shader_explicit_arithmetic_types_float16`). On RDNA3 this lowers to
  a mix of packed-FP16 VALU (2× ALU rate) and WMMA for matrix-shaped work.
- Storage-only FP16 (load f16, convert, FP32 math) already halves weight
  traffic; full FP16 activations additionally halve activation traffic.
  PyTorch-ROCm on this GPU: dense conv FP16 0.112 ms vs FP32 0.179 ms
  (measured by `benchmarks/compare_pytorch.py`) — the matrix/packed path is
  worth ~1.6× there, and our naive kernels are far from either number yet.

## What the AMD FP16 GEMM blog teaches (applies to Vulkan kernels too)

<https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html>
(full text stripped to `sources/amd-rdna-fp16-gemm.txt`). Their 8 steps, in
one line each: (1) one wave/one tile is hopelessly slow — tile bigger;
(2) large tiles + 128-bit loads + double-buffered LDS + staged commit is the
big jump; (3) pad/permute LDS tiles to kill bank conflicts; (4) buffer
resource descriptors make OOB loads return zero (no edge-case branches);
(5) deepen K per barrier; (6) block-schedule for L2 reuse; (7) interleave
prefetch with WMMA; (8) revisit double buffering. hipBLASLt on a W7800 hits
56.9 of 90.4 peak FP16 TFLOPS (63%) — that's the class of target a
coop-matrix implicit-GEMM conv kernel should chase (scaled to Navi 33).

## LeCNN kernel roadmap implied by the above

1. ✅ done: tiled shared-memory FP32 direct conv (GPU 1.51 ms on the bench conv;
   torch FP32 0.179 ms — implicit GEMM still the gap).
2. Next: FP16 storage path (float16 weights/activations, FP32 accumulate) with
   the tiled kernel shape, then cooperative-matrix implicit GEMM (16×16×16)
   for dense conv — the RDNA3 matrix cores via `VK_KHR_cooperative_matrix`.
3. INT4: tiled kernel with in-register nibble→INT8 unpack feeding `sdot`
   (or →FP16 FMA), weights packed 8-per-word in LDS/global. Compression is
   already proven (matches dequantized FP32 to 3e-8); speed needs the tiling.
4. Training (FP16 default): same kernels serve forward; backward convs are
   GEMMs of the same shapes once autograd lands (see main README roadmap).
