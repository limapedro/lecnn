# RDNA 1 → 4 — compiled hardware notes for kernel design

Distilled from the official ISA guides in `sources/` (page counts above).
Numbers are from the ISA documents' instruction listings/mobility sections.

## Common skeleton (all RDNA generations)

- **CU (Compute Unit)** = 2 × SIMD32 vector units + scalar unit + LDS (local data
  share, the workgroup shared memory). **WGP (Work Group Processor)** = 2 CUs.
- **Wave32 and Wave64** both exist; RDNA's native strength is Wave32. A wave's
  matrix data is *striped across lanes in VGPRs* — one matrix is spread over the
  whole wave, it is not one matrix per lane (RDNA4 ISA §7.12, same model RDNA3).
- **Scalar unit** computes one value per wave; uniform values live in SGPRs
  (loop counters, base pointers — keep them uniform and the compiler keeps them scalar).
- **DPP (Data Parallel Processing)**: VALU ops can take an operand swizzled from
  other lanes (DPP8 arbitrary 8-lane permute, DPP16 preset 16-lane swizzles) for
  scan/reduction/shuffle work without LDS round-trips. +1 cycle latency.
- **PERMLANE16/X16/64**: explicit cross-lane permutes (basis of many reductions).
- **LDS budget**: a workgroup may use up to **64 KB** of LDS (RDNA3 ISA; GPUOpen
  FP16-GEMM blog works to the same budget). RDNA3+ also has **CU mode vs WGP mode**:
  CU mode runs 2 waves of a block on one CU's 2 SIMD32s over half the WGP LDS;
  WGP mode spreads 4 waves over the WGP's 4 SIMD32s over one contiguous LDS.
  (HIP exposes this as `-mcumode`; in Vulkan the driver picks — subgroup/wave
  placement is not directly controllable, so design for Wave32 + 64 KB LDS.)

## Packed math (the cheap-doubling trick, RDNA1+)

16-bit values can be packed two-per-VGPR and operated on in one instruction
(`V_PK_FMA_F16`, `V_PK_ADD_I16`, … — VOP3P encoding with OPSEL hi/lo halves).
This is the entry-level FP16/INT16 acceleration on every RDNA generation:
2× arithmetic per VALU slot without any matrix hardware.

## RDNA 1 (2019, Navi 10/14, gfx10xx)

- Wave32 introduced (vs Wave64-only GCN); redesigned CU with independent
  scalar datapath, larger instruction cache; ~1.25× IPC-per-clock goals.
- **No dot-product, no matrix instructions.** Best available low precision:
  packed FP16/INT16 (`V_PK_*_F16/I16`, `V_FMA_MIX_F32`).
- Kernel implication: FP32 or packed-FP16 VALU only.

## RDNA 2 (2020, RX 6000, gfx103x)

- Infinity Cache (last-level, e.g. 128 MB on RX 6900 XT) — large models stop
  being DRAM-bound on some parts; ray accelerators; 2× FP32 per CU vs RDNA1.
- **Dot-product ALU added** (ISA presence list): `V_DOT2_F32_F16`,
  `V_DOT2_F32_BF16`, `V_DOT2_I32_I16`, `V_DOT4_I32_I8` / `V_DOT4_U32_U8`
  (and `...C` carry-accumulate forms). Still **no matrix cores**.
- Kernel implication: INT8 inference via DOT4 packed dot products in VALU;
  FP16 via packed math / DOT2.

## RDNA 3 (2022+, RX 7000 — **our RX 7600**)

- **Dual-issue FP32**: VOPD encoding packs two independent VALU ops into one
  instruction executed in parallel (e.g. two FMAs) — this is where the
  "2× FP32" headline comes from. Wave32 only; strict VGPR-bank rules
  (SRCX0/SRCY0 must be in different banks, destinations one even/one odd).
  Compilers target this; hand-written GLSL benefits only indirectly.
- **AI matrix accelerators + WMMA** (ISA §7.5 presence list, VOP3P):
  `V_WMMA_F32_16X16X16_F16`, `V_WMMA_F16_16X16X16_F16`, BF16 variants,
  `V_WMMA_I32_16X16X16_IU8`, **`V_WMMA_I32_16X16X16_IU4`** — 16×16×16
  in one cooperative instruction across the 32 lanes of a wave.
  Plus `V_DOT8_I32_IU4` / `V_DOT8_U32_U4` (8×INT4 dot, scalar-style),
  `V_DOT4_I32_IU8`, `V_DOT2ACC_F32_F16`.
- Peak FP16 (matrix) on big RDNA3 parts: blog table — W7800 (gfx1100)
  90.4 TFLOPS peak FP16, hipBLASLt reaches 56.9 (63%); RX 9070 XT (RDNA4)
  195 peak / 136.6 (70%). Our Navi 33 part is far smaller but same ISA shape.

## RDNA 3.5 (2024, mobile APUs)

Same WMMA/dot menu as RDNA3 (ISA lists identical `V_WMMA_*_IU4`, `V_DOT8_*_IU4`),
plus block-scaled types in the broader ISA. Nothing kernel-structural changes
vs RDNA3 for our purposes.

## RDNA 4 (2025, RX 9070, gfx12xx)

- **FP8/BF8 enters VALU + WMMA**: formats FP8 E4M3 (bias 7, max 448) and BF8
  E5M2 (bias 15), `V_DOT4` with FP8/BF8 sources, packed FP8 math, CVT_PK/SR
  (incl. stochastic rounding) conversions (ISA §7.5–7.6).
- **Expanded WMMA**: same 16×16×16 FP16/BF16/INT8/INT4 set, plus
  `V_WMMA_F32_16X16X16_FP8_FP8` (and mixed FP8/BF8), a deeper
  `V_WMMA_I32_16X16X32_IU4`, and **sparse** SWMMAC variants (2:4 structured
  sparsity, K doubled per instruction).
- Kernel implication: FP8 matrix-core GEMM becomes a first-class target
  (AMD's blog Part 2 ports their RDNA3 FP16 kernel to FP8 on RDNA4).

## Structured sparsity note

SWMMAC (RDNA3.5/4 ISA) consumes A-matrices with 2 of every 4 elements zero —
half storage, double K per instruction. Not exposed via Vulkan cooperative
matrix in a form we can use today; noted for completeness.

## Generation × capability matrix

| Capability | RDNA1 | RDNA2 | RDNA3 | RDNA3.5 | RDNA4 |
|---|---|---|---|---|---|
| Packed FP16 VALU | ✓ | ✓ | ✓ | ✓ | ✓ |
| DOT2 FP16→F32 | – | ✓ | ✓ | ✓ | ✓ |
| DOT4 INT8→I32 | – | ✓ | ✓ | ✓ | ✓ |
| DOT8 INT4→I32 | – | – | ✓ | ✓ | ✓ |
| WMMA 16³ FP16 | – | – | ✓ | ✓ | ✓ |
| WMMA 16³ INT8 | – | – | ✓ | ✓ | ✓ |
| WMMA 16³ INT4 | – | – | ✓ | ✓ | ✓ |
| WMMA FP8 / BF8 | – | – | – | – | ✓ |
| Dual-issue VALU | – | – | ✓ | ✓ | ✓ |
| Infinity Cache | – | ✓ | (7600: no) | – | ✓ |

All dot/WMMA rows above are ISA-level facts from the downloaded guides
(counts: RDNA3 WMMA 58 hits / RDNA4 147 hits in extracted text;
RDNA2 dot-product list at ISA p.10; RDNA4 FP8 formats ISA §7.5).
