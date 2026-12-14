# INT4 matrix acceleration via Vulkan on AMD RDNA3 (RX 7600 / Navi 33)

Research date: 2026-12-14. Local SDK audited: Vulkan SDK **1.4.363.0**
(`C:\VulkanSDK\1.4.363.0\Include\vulkan\`). Target driver: AMDVLK (Windows,
proprietary Adrenalin Vulkan ICD) on Radeon RX 7600 (`gfx1102`-class).
Linux comparison driver: Mesa RADV.

Related in-repo docs: `VULKAN.md` (live driver probes on this machine),
`RDNA.md` (ISA facts). Current LeCNN INT4 path:
`shaders/gemm/gemm_int4_coop_tiled64.comp` (unpack nibbles → INT8 in LDS →
`coopMatMulAdd` INT8×INT8→INT32).

---

## 1. Executive summary

**Can we get native INT4 WMMA in Vulkan on the RX 7600 today? No — not
through any Vulkan extension the installed driver exposes, and not through
any ratified/provisional Khronos Vulkan extension as of Vulkan spec 1.4.363
(SDK) / 1.4.370 (latest spec text checked).**

The precise situation, because the user is half-right:

- **Silicon + ISA: yes, INT4 matrix exists.** RDNA3 has
  `V_WMMA_I32_16X16X16_IU4` (16×16×16, I32 accumulate) and `V_DOT8_I32_IU4`.
  AMD's own GPUOpen WMMA guide lists `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32/w64`
  alongside the FP16/BF16/IU8 intrinsics, with IU4 at **2× the IU8 rate**
  (1024 vs 512 FLOPS/clock/CU on RX 7900 XTX) [S12]. LeCNN already verified
  this intrinsic compiles+runs on gfx1102 (`VULKAN.md`).
- **SPIR-V: yes, an INT4 cooperative-matrix type now exists at the SPIR-V
  level.** `SPV_INTEL_int4` (SPIR-V WG approved 2025-03-12, board
  2025-04-25; contributors include AMD's Tobias Hector and Stu Smith) adds
  capabilities `Int4TypeINTEL` (5112) and `Int4CooperativeMatrixINTEL`
  (5114), permitting `OpTypeInt` width 4 as the component type of
  `OpTypeCooperativeMatrixKHR` used by `OpCooperativeMatrixMulAddKHR` [S7].
  The capability tokens are present in the installed SDK's SPIR-V headers.
- **Vulkan API layer: no.** There is **no `VkComponentTypeKHR` for SINT4/UINT4**
  (enumerated exhaustively in §3), **no feature struct/bits** gating an INT4
  coopmat capability, and **no extension name** to enable. `SPV_INTEL_int4`
  has not (yet) been given a Vulkan counterpart extension; we found no
  `VK_*` proposal for INT4 cooperative matrix in the Vulkan-Docs proposals.
  Without a Vulkan feature, a conforming driver must not accept shaders
  using `Int4CooperativeMatrixINTEL`, and neither AMDVLK nor RADV advertises
  any INT4 coopmat property (our live probe: 11 combos, all 16×16×16,
  FP16→F32/F16 and all INT8 sign combos→SINT32, nothing 4-bit — `VULKAN.md`).
- **What everybody actually does today: unpack-to-INT8 + INT8 cooperative
  matrix** (or FP16 coopmat, or `OpSDot` packed-int8). llama.cpp's Vulkan
  backend, the most relevant real-world project, does exactly this, now
  with a dedicated INT8 coopmat1 path for Q4/Q5/K-quant/MXFP4 types on
  RDNA3/RDNA4 (§6) [S18][S19].

So: "the GPU can do INT4 in Vulkan" is true at the ISA and (since 2025) at
the SPIR-V language level, but **false today at the Vulkan device-capability
level on AMD drivers**. This is a standards/driver plumbing gap, not a
silicon gap. §8 gives the runtime probes that would detect the gap closing.

### Falsification test — DONE 2026-12-14 (`benchmarks/int4_kernel.spvasm`, `benchmarks/spirv_int4_probe.c`)

Hand-assembled SPIR-V (spirv-as, target vulkan1.3) declaring
`Int4TypeINTEL` + `Int4CooperativeMatrixINTEL`, loading A/B fragments from
uint8 storage buffers, `OpCooperativeMatrixMulAddKHR` over width-4 signed
ints, storing int32. `spirv-val` passes it for Vulkan 1.3. On AMDVLK
(RX 7600, Adrenalin):

- `vkCreateShaderModule` → **VK_SUCCESS** (frontend accepts the capabilities
  and types — the surprising half).
- `vkCreateComputePipelines` → **process crash** (`0xC0000409`, driver abort
  during pipeline compilation; no VkResult returned).

Verdict: the SPIR-V door is open in AMD's frontend but the AMDVLK backend
compiler cannot lower INT4 cooperative matrix today — **not usable** for
execution, and attempting it crashes the host process. Re-test only on
major driver updates (watch for a `VK_COMPONENT_TYPE_*_4*` in SDK headers).

### One experiment worth doing (cheap falsification test)

Hand-assembling a SPIR-V module that declares `OpExtension "SPV_INTEL_int4"`,
capabilities `Int4TypeINTEL`+`Int4CooperativeMatrixINTEL`, and an
`OpCooperativeMatrixMulAddKHR` over width-4 `OpTypeInt` operands, and
feeding it to `vkCreateShaderModule` on our AMDVLK, will almost certainly
be rejected (unknown capability for the Vulkan environment / driver
compiler not implementing it). It costs an hour to confirm definitively;
if it unexpectedly works and lowers to `V_WMMA_..._IU4`, that changes
everything. See §8.3. Nobody should build LeCNN on this until tested.

---

## 2. What we probed locally (baseline facts)

From `VULKAN.md` (verified on this machine, RX 7600, AMD Vulkan driver,
Vulkan 1.4 implementation):

- `VK_KHR_cooperative_matrix` present and enabled;
  `shaderFloat16=1, shaderInt8=1`.
- `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` returns 11 combos,
  all 16×16×16 at subgroup scope: FP16×FP16→F32, FP16→FP16, and all
  UINT8/SINT8 sign combinations → SINT32. **No FP8, no INT4.**
- `VK_NV_cooperative_matrix2`-family extensions: not present.
- HIP/LLVM intrinsic `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` works for
  gfx1102 (all-ones fragments → 16), but rocWMMA doesn't wrap IU4 for gfx11,
  and the w32 fragment mapping is undocumented/hostile (only even lanes'
  nibbles matter — see `VULKAN.md`).

---

## 3. SDK header audit (Vulkan SDK 1.4.363.0) — exact identifiers

All quotes from `C:\VulkanSDK\1.4.363.0\Include\vulkan\vulkan_core.h`
unless noted. Grep counts verified 2026-12-14:
`VK_COMPONENT_TYPE_SINT4` = 0 hits, `VK_COMPONENT_TYPE_UINT4` = 0,
`VK_KHR_cooperative_matrix2` = 0, `VK_EXT_cooperative_matrix_maintenance2` = 0,
`VK_EXT_cooperative_vector` = 0 (predates spec 1.4.370, §4.5).

### 3.1 `VkComponentTypeKHR` — the complete list (lines 13512–13548)

```c
typedef enum VkComponentTypeKHR {
    VK_COMPONENT_TYPE_FLOAT16_KHR = 0,
    VK_COMPONENT_TYPE_FLOAT32_KHR = 1,
    VK_COMPONENT_TYPE_FLOAT64_KHR = 2,
    VK_COMPONENT_TYPE_SINT8_KHR = 3,
    VK_COMPONENT_TYPE_SINT16_KHR = 4,
    VK_COMPONENT_TYPE_SINT32_KHR = 5,
    VK_COMPONENT_TYPE_SINT64_KHR = 6,
    VK_COMPONENT_TYPE_UINT8_KHR = 7,
    VK_COMPONENT_TYPE_UINT16_KHR = 8,
    VK_COMPONENT_TYPE_UINT32_KHR = 9,
    VK_COMPONENT_TYPE_UINT64_KHR = 10,
    VK_COMPONENT_TYPE_BFLOAT16_KHR = 1000141000,
    VK_COMPONENT_TYPE_SINT8_PACKED_NV = 1000491000,
    VK_COMPONENT_TYPE_UINT8_PACKED_NV = 1000491001,
    VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT = 1000491002,
    VK_COMPONENT_TYPE_FLOAT8_E5M2_EXT = 1000491003,
    VK_COMPONENT_TYPE_FLOAT6_E2M3_EXT = 1000672000,
    VK_COMPONENT_TYPE_FLOAT6_E3M2_EXT = 1000672001,
    VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT = 1000672002,
    VK_COMPONENT_TYPE_FLOAT8_UNSIGNED_E8M0_EXT = 1000672003,
    VK_COMPONENT_TYPE_MXINT8_EXT = 1000672004,
```

Takeaways:

- The **only 4-bit component type is `VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT`**
  (OCP FP4, a *float*). There is no integer 4-bit type.
- `VK_COMPONENT_TYPE_SINT8_PACKED_NV` / `UINT8_PACKED_NV` are **four INT8s
  packed in a uint32** — "packed" refers to the 4×8-bit word layout used by
  SPIR-V `OpSDot`/`OpUDot` with `PackedVectorFormat4x8Bit`, and by
  cooperative-vector *input interpretation* (§4.4). Not INT4.
- `VK_COMPONENT_TYPE_MXINT8_EXT` is microscaling MXINT8 (8-bit integer with
  shared exponent), from `VK_EXT_shader_ocp_microscaling_types`. Not INT4.

### 3.2 `VK_KHR_cooperative_matrix` (ratified; promoted in Vulkan 1.4)

Lines 13507–13597: spec version 2, extension number registered 2023
(Vulkan 1.3.255 era), and per the Khronos Vulkan tutorial it is **promoted
to core in Vulkan 1.4** [S20] (the `...KHR` feature struct
`VkPhysicalDeviceCooperativeMatrixFeaturesKHR { cooperativeMatrix;
cooperativeMatrixRobustBufferAccess; }` at lines 13575–13580 remains the
enable struct in the 1.4.363 headers). Query:
`vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` returning
`VkCooperativeMatrixPropertiesKHR { MSize, NSize, KSize, AType, BType,
CType, ResultType, saturatingAccumulation, scope }` (lines 13561–13573).
Component types are exactly the `VkComponentTypeKHR` list above — the
extension adds no new types itself. **Supported min integer type: INT8.**

### 3.3 `VK_KHR_shader_integer_dot_product` (core since Vulkan 1.3)

Lines 12161–12167 (extension alias) and the canonical structs at lines
7823–7862. Properties (`VkPhysicalDeviceShaderIntegerDotProductProperties`)
enumerate acceleration of, per signedness class:
`...8Bit...`, `...4x8BitPacked...`, `...16Bit...`, `...32Bit...`,
`...64Bit...` — where `4x8BitPacked` means **four 8-bit components packed
into a 32-bit word** (fields
`integerDotProduct4x8BitPackedUnsignedAccelerated` etc., lines 7835–7837),
**not** eight 4-bit components. There is no 4-bit condition anywhere in the
struct. Same fields duplicated in `VkPhysicalDeviceVulkan13Properties`
(lines 7471–7500). This is the `OpSDot`/`OpUDot`/`OpSUDot` surface
(`SPV_KHR_integer_dot_product`, §5.2) — the *scalar-dot* INT8 path, which
on RDNA3 lowers to `V_DOT4_I32_I8` (or `V_DOT8` for FP16 dot), not to IU4.

### 3.4 `VK_NV_cooperative_matrix2` (NVIDIA-only; nothing AMD)

Lines 25758–25806: spec version 1, `VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME
"VK_NV_cooperative_matrix2"`, feature struct adds workgroup scope, flexible
dimensions, conversions, reductions, per-element ops, tensor addressing,
block loads. It reuses the same `VkComponentTypeKHR` A/B/C/result types —
no new component types, hence no INT4 either. Status: released Oct 2024,
**NVIDIA-only** [S15]. RADV has *limited* (workgroup-scope) support merged
for Mesa 25.1 [S16] — irrelevant for AMDVLK/Windows, and still no INT4 type.

### 3.5 `VK_EXT_cooperative_matrix_maintenance1` (in SDK 1.4.363)

Lines 26402–26453: spec version 1. Adds **no component types** — it adds
query granularity (`vkGetPhysicalDeviceCooperativeMatrixProperties2EXT`
with `VkPhysicalDeviceCooperativeMatrixInfo2EXT { scope, invocations,
subgroupSize, flags }`, granularity-based properties
`VkCooperativeMatrixProperties2EXT { MGranularity, NGranularity,
KGranularity, AType, BType, CType, ResultType }`), saturating accumulation
flag (`VK_COOPERATIVE_MATRIX_SATURATING_ACCUMULATION_BIT_EXT`), reductions,
conversions, per-element ops, get-coordinate. Proposal text describes
features only; no INT4 [S2]. Phoronix reported it landing in Vulkan
1.4.359 (Aug 2026) [S1]; it is in our 1.4.363 headers but **not advertised
by our AMDVLK** (probe shows no `_2` extensions; `VULKAN.md`).
There is **no `maintenance2`** in the SDK or spec (grep = 0).

### 3.6 `VK_NV_cooperative_vector` (in SDK) and `VK_EXT_cooperative_vector` (not yet)

NV (lines 23829–23909): spec version 4. `VkCooperativeVectorPropertiesNV`
(lines 23857–23866) has `inputType`, `inputInterpretation`,
`matrixInterpretation`, `biasInterpretation`, `resultType` — all
`VkComponentTypeKHR`. The required combinations (spec) are FP16, FP8
(E4M3/E5M2), and INT8 — including the `SINT8_PACKED` *input interpretation*
(row: `UINT32 | SINT8_PACKED | SINT8 | SINT32 | SINT32`, i.e. activations
supplied as packed uint32 words of 4×INT8) [S5]. **No INT4 matrix
interpretation.**

`VK_EXT_cooperative_vector` was added to the spec in **Vulkan 1.4.370**
(2026-12-04) [S3][S4] — after our SDK 1.4.363, hence absent from headers.
It promotes the NV cooperative-vector API to EXT with split
load/mul instructions (`SPV_EXT_cooperative_vector`, ordinary vector types),
worked on by NVIDIA, **AMD**, Imagination, Qualcomm, Google [S4].
Its mandatory type table is the same FP16/FP8/INT8 set [S5] — **still no
INT4**. AMD being a co-author makes future AMD driver support plausible,
but as of the 1.4.370 text there is no 4-bit integer matrix type in it.

### 3.7 `VK_NV_cooperative_matrix_decode_vector` (in SDK, NV-only)

Lines 26600–26608. Extends coopmat2's decode callback to decode *multiple
elements per callback* into the matrix component type [S6]. Conceptually
this is exactly "dequantize sub-byte (e.g. INT4) weights on load into an
FP16/INT8 coopmat" — NVIDIA's answer to quantized-weight loading — but it
is an NV vendor extension, the *matrix* type is still ≥8-bit, and AMDVLK
does not expose it. (Our workaround — manual unpack in LDS — is the portable
equivalent.)

### 3.8 `VK_EXT_shader_ocp_microscaling_types` (in SDK)

Lines 26468–26479: features `shaderFloat4`, `shaderFloat6`,
`shaderFloat8UnsignedE8M0`, `shaderMXInt8`. This is what brings
`VK_COMPONENT_TYPE_FLOAT4_E2M1_EXT` into the enum. FP4 ≠ INT4; and no AMD
driver support is known. Noted for completeness because "4-bit component
type in Vulkan" searches surface it.

### 3.9 `VK_QCOM_cooperative_matrix_conversion`

Line 18066ff. Qualcomm-specific conversion between coopmat uses/layouts.
Irrelevant to AMD; no new component types.

---

## 4. Candidate-by-candidate verdict table

| Mechanism | Status | Adds INT4 coopmat? | On RX 7600 / AMDVLK today? |
|---|---|---|---|
| `VK_KHR_cooperative_matrix` (core 1.4) | Ratified 2023, core 1.4 | No — min INT8/FP16 | **Yes** (FP16, INT8 combos; our workhorse) |
| `VK_KHR_cooperative_matrix2` | **Does not exist** (grep SDK+spec: 0) | — | — |
| `VK_NV_cooperative_matrix2` | Vendor-NV, Oct 2024 | No new types | No (NV-only; RADV limited Linux) |
| `VK_EXT_cooperative_matrix_maintenance1` | Ratified-era EXT, spec 1.4.359+, in SDK 1.4.363 | No new types | Not advertised by our AMDVLK |
| `VK_EXT_cooperative_matrix_maintenance2` | **Does not exist** | — | — |
| `VK_NV_cooperative_vector` | Vendor-NV, spec v4 | No (INT8 packed *input* only) | No |
| `VK_EXT_cooperative_vector` | New EXT, spec 1.4.370 (Dec 2026), AMD co-author | No (FP16/FP8/INT8 required set) | No driver yet; not in SDK 1.4.363 |
| `VK_NV_cooperative_matrix_decode_vector` | Vendor-NV, spec 1.4.352+ | No (decode *into* ≥8-bit types) | No |
| `VK_EXT_shader_ocp_microscaling_types` | EXT, in SDK | FP4 float only, not INT4 | No known AMD support |
| `VK_KHR_shader_integer_dot_product` | Core 1.3 | No — `4x8BitPacked` = 4×INT8 | Yes (via `OpSDot`, scalar path) |
| `SPV_INTEL_int4` (SPIR-V only) | Approved 2025-03/04 | **Yes — at SPIR-V level** (cap 5114) | No Vulkan feature/enum/driver exposure |

---

## 5. SPIR-V level detail

### 5.1 `SPV_KHR_cooperative_matrix` + `OpCooperativeMatrixMulAddKHR`

`OpTypeCooperativeMatrixKHR` takes a component type operand. In the base
extension that type is constrained to the Vulkan environment's types, i.e.
the `VkComponentTypeKHR` families (float16/32/64, int8/16/32/64, bfloat16,
later fp8/fp6/fp4-float/mxint8 via other extensions). `OpCooperativeMatrixMulAddKHR`
(opcode 4459 in the installed grammar) is how `coopMatMulAdd` reaches WMMA.

### 5.2 `SPV_INTEL_int4` — the one real INT4 coopmat door, but it's SPIR-V-only

From the registry spec [S7] (quoted/paraphrased):

- Status: SPIR-V WG approved 2025-03-12; Khronos board 2025-04-25.
  Contributors include **Tobias Hector, Stu Smith (AMD)**, Ben Ashbaugh
  (Intel), Jeff Bolz (NVIDIA), et al.
- Adds `Int4TypeINTEL` (5112): `OpTypeInt` with Width 4 is allowed; 4-bit
  scalars only in Private/Function storage; in other storage classes only
  inside even-count vectors, first of each pair in bits 0–3 of a byte.
- Adds `Int4CooperativeMatrixINTEL` (5114, implicitly declares
  `Int4TypeINTEL` + `CooperativeMatrixKHR`): *"`OpTypeCooperativeMatrixKHR`
  may have a Component Type of `OpTypeInt` with Width 4"*, usable with
  `OpCooperativeMatrixMulAddKHR` and `OpCooperativeMatrixLengthKHR`.
- Interaction noted in the installed grammar
  (`Include\spirv-headers\spirv.core.grammar.json`):
  `MatrixMultiplyAccumulateOperands` enumerants `MatrixAPackedInt4INTEL`
  (0x40) and `MatrixBPackedInt4INTEL` (0x80) exist for the mul-add operands.
- Tokens present in SDK headers: `Include\spirv-headers\spirv.hpp:1218-1219`
  (`CapabilityInt4TypeINTEL = 5112`, `CapabilityInt4CooperativeMatrixINTEL = 5114`),
  `spirv.h:1222-1223`, grammar lines 17858–17867. **But no `vk.xml`/Vulkan
  feature** maps a `VkComponentTypeKHR` to width-4 ints, and no Vulkan
  extension enables capability 5114. LLVM's SPIR-V target lists
  `SPV_INTEL_int4` as a known extension ("Adds support for 4-bit integer
  type, and allow this type to be used in cooperative matrices" [S8]) —
  that's the SYCL/OpenCL SPIR-V path, not Vulkan.

Implication: the *language* door is open and AMD put people on it, which
is why the user's belief is understandable. But until a Vulkan extension
(e.g. a future `VK_EXT_cooperative_matrix_maintenance2` or an INTEL/AMD
vendor extension) adds `VK_COMPONENT_TYPE_SINT4_KHR`/`UINT4_KHR` + a feature
bit, AMDVLK/RADV cannot legally expose it. We found **no such Vulkan
proposal** in Vulkan-Docs proposals as of this writing.

### 5.3 `SPV_KHR_integer_dot_product` — no 4-bit dot

`OpSDot`/`OpUDot`/`OpSUDot` (+`AccSat` variants) operate on integer vectors
or **4×8-bit packed into uint32** (`PackedVectorFormat4x8Bit`) [S9].
Components are 8/16/32/64-bit; there is no 4-bit `OpTypeInt` operand in the
dot instructions, and `SPV_INTEL_int4` does not extend them (its allowed
instruction list is constants/memory/function/conversion/composite +
coopmat mul-add/length + select/phi). So `sdot` can never consume nibbles
directly — hence everyone's unpack step. On RDNA3, packed INT8 `sdot`
lowers to `V_DOT4_I32_I8`; `V_DOT8_I32_IU4` exists in ISA but has no SPIR-V
dot opcode reaching it.

### 5.4 GLSL / glslang surface

- `GL_KHR_cooperative_matrix`: `coopmat<T, scope, rows, cols, use>` where T
  ∈ {float16_t/float, int8_t/uint8_t, int32_t/uint32_t, bfloat16_t, ...} per
  `GL_EXT_shader_explicit_arithmetic_types_*` availability [S10]. No int4
  type exists in GLSL (`int4_t` is not a GLSL type), and glslang has no
  4-bit coopmat component to emit. Even if a driver implemented
  `Int4CooperativeMatrixINTEL`, today's GLSL front-end could not express it;
  you'd hand-write SPIR-V (spirv-tools assembler) — another sign this path
  is not productized for Vulkan.
- `GL_EXT_cooperative_matrix_maintenance1` exists in glslang's changelog
  ("Implement `GL_EXT_cooperative_matrix_maintenance1`") [S11] — reductions/
  conversions/properties2, same component types as KHR.
- Slang's `CoopMat` documents A/B support: half, bf16, int8/uint8, FP8
  types → int32 accumulate [S10]. No int4.

---

## 6. AMD drivers: AMDVLK (Windows) vs Mesa RADV (Linux)

### AMDVLK (our driver)
- Exposes `VK_KHR_cooperative_matrix` (FP16 + INT8 combos on RDNA3; our
  probe §2). It is known to over-advertise on some GPUs and crash in
  `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` on e.g. Radeon 860M
  (RDNA3.5) [S13] — treat property queries defensively (LeCNN already does
  arch/feature gating in spirit; llama.cpp workarounds confirm: "AMD
  proprietary driver reporting support on all GPUs" [S18]).
- No `VK_AMD_*` matrix extension exists (AMD's Vulkan extensions are
  shader-core-properties, anti-lag, etc.). No INT4 anything advertised.
- AMDVLK is largely code-shared with RADV/ACO heritage, but the proprietary
  Windows ICD is what we ship against; RADV-on-Windows is an experimental
  Collabora port, not a product option for LeCNN [S14].

### Mesa RADV (Linux)
- `VK_KHR_cooperative_matrix` merged for **GFX11/RDNA3+** using RDNA3 WMMA
  intrinsics (Mesa 23.3 era; Phoronix: "only exposed for RDNA3 (GFX11) and
  newer") [S16]. Mesa matrix lists `VK_KHR_cooperative_matrix DONE (anv,
  radv/gfx11+)` [S16].
- RDNA4 coopmat support merged later (Mesa 25.x) [S16]; limited
  `VK_NV_cooperative_matrix2` (workgroup scope) support merged for Mesa 25.1
  [S16]. Components in all cases are the ≥8-bit `VkComponentTypeKHR` set.
  There is **no RADV INT4 coopmat property, NIR lowering, or issue/PR**
  advertising SINT4/UINT4 component types that we could find; RADV lowers
  coopmat to the same AMD WMMA intrinsics via NIR/ACO [S16].
- RADV-on-Windows (Collabora) exists experimentally [S14] but would not
  change the component-type conclusion, and is not our shipping target.

### AMD's own guidance points the same way
GPUOpen's RDNA3 WMMA blog (HIP intrinsics) is the only AMD-published INT4
matrix path: `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32/w64`, A/B fragments
2 VGPRs/lane packed 8×IU4 per VGPR, replication across half-waves [S12].
The ROCm optimization handbook's RDNA3 dense-WMMA-builtins page lists input
types `f16, bf16, iu8, iu4` [S17] — again the *compiler/HIP* surface.
`amd_matrix_instruction_calculator` (ROCm) generates register mappings for
RDNA3/RDNA4 WMMA including IU4 shapes [S17] — ISA-level tooling, no Vulkan
exposure. All consistent: **INT4 matrix = HIP/LLVM today; Vulkan = INT8.**

---

## 7. What real projects do for Q4/INT4 on Vulkan + RDNA

### 7.1 llama.cpp / ggml Vulkan backend (the reference implementation)

Two generations, both unpack-based:

1. **Classic path** (`mul_mm.comp`, current master [S19]): quantized weights
   (Q4_0 etc.) are dequantized *into shared memory* (`load_a_to_shmem` /
   `load_b_to_shmem`, `buf_a`/`buf_b` as `FLOAT_TYPEV2`), then either scalar
   dot (`dot_product_v2`) or coopmat (`GL_KHR_cooperative_matrix`,
   `coopmat<FLOAT_TYPE, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA>` +
   `coopMatLoad` from shmem + `coopMatMulAdd`) over FP16 operands. Requires
   `GL_EXT_shader_explicit_arithmetic_types_int16` etc. depending on type.
   So Q4 → FP16 in LDS → FP16 WMMA.

2. **INT8 coopmat1 path for RDNA3/RDNA4** (PR #27952, merged Sep 2026
   [S18]): a dedicated `mul_mmq_cm1.comp` + `mul_mmq_cm1_funcs.glsl` where
   nibbles are expanded to INT8 *packed uint32 words in LDS*
   (`buf_a_qs`/`buf_b_qs`, BK=32, BK_STEP=2–4, double-buffered prefetch),
   then:
   ```glsl
   coopmat<int8_t, gl_ScopeSubgroup, TM, TK, gl_MatrixUseA> cache_a;
   coopMatLoad(cache_a, buf_a_qs, ..., QPITCH, gl_CooperativeMatrixLayoutRowMajor);
   coopmat<int32_t, gl_ScopeSubgroup, TM, TN, gl_MatrixUseAccumulator> acc = ...;
   acc = coopMatMulAdd(cache_a, cache_b, acc);
   ```
   Scales are applied per-element from the INT32 accumulator inline
   (`cm1_accumulate`), with a magic-bias FP trick for wave≠32, hardcoded
   RDNA3-vs-RDNA4 accumulator element→row mapping, subgroup size forced to
   32 on AMD via `VK_EXT_subgroup_size_control`, and support gated on
   `device->coopmat_int_support && (arch == AMD_RDNA3 || arch == AMD_RDNA4)`
   probed from the KHR properties (not raw extension presence). Types covered:
   Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q3_K/Q4_K/Q5_K/Q6_K, IQ4_NL/IQ4_XS, MXFP4/NVFP4
   (via LUT expansion to INT8) — **every one unpacks to INT8 first** [S18].
   Reported gains on RX 7900 XTX for Q4_0 (Gemma, prompt+token) [S18][S21].

### 7.2 ncnn (Tencent)
Vulkan coopmat path is FP16-only in practice (`opt.use_fp16_storage ||
use_fp16_packed` gating, `support_cooperative_matrix_16_8_8` etc. shape
probes) [S22]; quantization on Vulkan goes through FP16 dequant or packed
INT8 `sdot` shaders. No INT4 coopmat (same wall).

### 7.3 The scalar fallback everyone shares
`VK_KHR_shader_integer_dot_product` + GLSL `dot()` on `i8vec4`/packed uint32
→ `OpSDot` → RDNA3 `V_DOT4_I32_I8`. This is the `mul_mat_vec` (GEMV) path in
llama.cpp and LeCNN's `conv_int4` kernel style. For memory-bound GEMV this
is near-optimal anyway (weight traffic dominates; INT4's 2× WMMA rate is
irrelevant when bandwidth-bound).

### 7.4 Throughput math (why unpack-to-INT8 is not leaving much on the table)
RDNA3 WMMA rates (per GPUOpen [S12]): FP16 512, IU8 512, **IU4 1024**
FLOPS/clk/CU. So native IU4 would double matrix throughput vs our INT8 path
*if compute-bound*. For LeCNN's conv-as-GEMM shapes at our sizes, weights
stream from L2/DRAM and unpack is LDS/register work — the 8× weight-traffic
saving (already captured) matters more than the last 2× of ALU. The gap
shows up only in large dense GEMM (prompt-processing-like), which is exactly
where llama.cpp's INT8 coopmat path still wins big vs FP16 dequant despite
"only" INT8 rate. Conclusion: optimize the INT8 path shape; don't wait for IU4.

---

## 8. Recommendation for LeCNN (ordered by feasibility)

### 8.1 Ship/optimize: unpack → INT8 coopmat (already our design; steal llama.cpp's tuning)
1. **Force wave32 subgroups on AMD** if `VK_EXT_subgroup_size_control`
   available (min≤32≤max): RDNA3 WMMA is natively wave32-shaped; our current
   Wave64 kernels work but waste fragment replication. (llama.cpp: "only
   force subgroup size 32 on AMD RDNA" [S18].) Note LeCNN's existing
   `gemm_int4_coop_tiled64.comp` is a Wave64 variant — a wave32 variant is
   the single highest-value kernel change available.
2. **Direct accumulator-element access instead of `coopMatStore` to shmem
   round-trips** for epilogues (scales/bias): probe `acc[e]` indexing
   (llama.cpp does this; requires knowing the driver's element mapping —
   RDNA3 interleaved vs RDNA4 blocked — via a runtime self-test, not docs).
3. **Packed-qs LDS layout**: store unpacked INT8 as packed uint32 words with
   pitch `BK_STEP*(BK/4)+pad`, double-buffered prefetch registers between
   barriers (llama.cpp `mul_mmq_cm1` structure [S18]) vs our current
   per-byte LDS unpack. Reduces LDS pressure and bank conflicts.
4. Keep scales epilogue-side or per-K-step-inline exactly as now; keep the
   `sdot` scalar kernel for GEMV/small-K shapes.

### 8.2 Runtime probes to add (detect the future, cheap)
In `vk_backend.c` device init, in addition to today's
`VK_KHR_cooperative_matrix` check:
- Enumerate **all** device extension names; log/flag presence of:
  `VK_EXT_cooperative_matrix_maintenance1`,
  `VK_NV_cooperative_matrix2`, `VK_NV_cooperative_vector`,
  `VK_EXT_cooperative_vector`, `VK_EXT_subgroup_size_control`,
  `VK_KHR_shader_integer_dot_product`.
- If maintenance1 present: call
  `vkGetPhysicalDeviceCooperativeMatrixProperties2EXT` with
  `VkPhysicalDeviceCooperativeMatrixInfo2EXT{scope=VK_SCOPE_SUBGROUP_KHR,
  subgroupSize=<actual>}` and record AType/BType as raw integers.
- In the KHR properties loop, **assert-scream if any AType/BType value is
  not in the known set** {0=FLOAT16,1=FLOAT32,3=SINT8,7=UINT8,10...} — a
  future `VK_COMPONENT_TYPE_SINT4_KHR`/`UINT4_KHR` (or packed-4-bit variant)
  appearing here is the trigger to implement the native path. Print unknown
  enum values numerically (don't rely on name tables).
- Query `VkPhysicalDeviceShaderIntegerDotProductProperties` and log
  `integerDotProduct4x8BitPacked*Accelerated` (remember: 4×INT8 packed).

### 8.3 One-off falsification experiment (do once, document result)
Hand-assemble (spirv-tools `spirv-as`) a minimal compute shader:
`OpExtension "SPV_INTEL_int4"`, `OpCapability Int4TypeINTEL` +
`Int4CooperativeMatrixINTEL` + `CooperativeMatrixKHR`, `OpTypeInt 4 0/1`,
`OpTypeCooperativeMatrixKHR` 16×16, `OpCooperativeMatrixMulAddKHR` →
`vkCreateShaderModule` on AMDVLK (and if available, RADV). Expected:
rejected. If accepted → disassemble driver SPIR-V→ISA (RGP/RGA or
`AMDVLK` debug) to check for `V_WMMA_..._IU4`. Record outcome in
`VULKAN.md`. Do **not** architect LeCNN around this unless it works *and*
is stable across driver versions.

### 8.4 Watch-list (revisit on driver/SDK updates)
- **`VK_EXT_cooperative_vector`** (spec 1.4.370+, AMD co-authored [S3][S4]):
  if AMDVLK/RADV implement it, per-invocation matvec with INT8-packed input
  interpretation could help GEMV/small-batch shapes — but its required type
  set has no INT4 [S5], so it's an optimization for decode, not the INT4 door.
- **A Vulkan promotion of `SPV_INTEL_int4`**: the thing to actually watch
  is a new `VkComponentTypeKHR` ≥ some value for 4-bit ints paired with a
  feature in a maintenance/coopmat extension. Check each Vulkan SDK bump:
  `grep -n "COMPONENT_TYPE.*4" vulkan_core.h` should stay FP4-only until then.
- RADV: monitor Mesa coopmat work — RADV sometimes lands vendor-feature
  support in NIR before AMDVLK exposes it; but LeCNN targets Windows/AMDVLK.

### 8.5 If native IU4 throughput ever becomes mandatory
The only proven route today is **HIP/LLVM**:
`__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` on gfx1102 (verified in-repo).
That conflicts with LeCNN's Vulkan-only strategy (`VULKAN.md` §Strategy) —
keep it as a benchmark ceiling / study reference, as we already do with
hipBLASLt numbers, not a shipping backend.

---

## 9. Sources

- [S1] Phoronix, "Vulkan 1.4.359 Expands Cooperative Matrix Capabilities"
  (VK_EXT_cooperative_matrix_maintenance1 landing):
  https://www.phoronix.com/news/Vulkan-1.4.359
- [S2] Khronos feature page, VK_EXT_cooperative_matrix_maintenance1 proposal:
  https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_cooperative_matrix_maintenance1.html
- [S3] Khronos Vulkan-Docs changelog, 1.4.370 (VK_EXT_cooperative_vector added):
  https://github.com/KhronosGroup/Vulkan-Docs/commit/main (ChangeLog.adoc, 2026-12-04 entry)
- [S4] Phoronix, "Vulkan 1.4.370 Debuts With Some Useful New Extensions"
  (VK_EXT_cooperative_vector worked on by NVIDIA, AMD, Imagination, Qualcomm, Google):
  https://www.phoronix.com/news/Vulkan-1.4.370
- [S5] Vulkan registry refpage, VkCooperativeVectorPropertiesEXT required type combinations:
  https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeVectorPropertiesEXT.html
  and proposal:
  https://docs.vulkan.org/features/latest/features/proposals/VK_EXT_cooperative_vector.html
- [S6] Khronos feature page, VK_NV_cooperative_matrix_decode_vector:
  https://docs.vulkan.org/features/latest/features/proposals/VK_NV_cooperative_matrix_decode_vector.html
- [S7] SPIRV-Registry, SPV_INTEL_int4 (approved 2025-03-12 / board 2025-04-25;
  capabilities 5112/5114):
  https://github.com/KhronosGroup/SPIRV-Registry/blob/main/extensions/INTEL/SPV_INTEL_int4.asciidoc
  (rendered: https://github.khronos.org/SPIRV-Registry/extensions/INTEL/SPV_INTEL_int4.html)
- [S8] LLVM SPIR-V usage guide, SPV_INTEL_int4 entry:
  https://llvm.org/docs/SPIRVUsage.html
- [S9] SPIRV-Registry, SPV_KHR_integer_dot_product:
  https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_integer_dot_product.html
  ; Vulkan face: https://docs.vulkan.org/features/latest/features/proposals/VK_KHR_shader_integer_dot_product.html
- [S10] GLSL_KHR_cooperative_matrix:
  https://docs.vulkan.org/glslext/latest/glslext/khr/GLSL_KHR_cooperative_matrix.html
  ; Slang CoopMat component support: https://docs.shader-slang.org/en/stable/external/core-module-reference/types/coopmat-04
- [S11] glslang CHANGES (GL_EXT_cooperative_matrix_maintenance1 implemented):
  https://github.com/KhronosGroup/glslang/blob/main/CHANGES.md
- [S12] GPUOpen, "How to accelerate AI applications on RDNA 3 using WMMA"
  (IU4 intrinsic, 1024 vs IU8 512 FLOPS/clk/CU, fragment packing):
  https://gpuopen.com/learn/wmma_on_rdna3
- [S13] GPUOpen-Drivers/AMDVLK issue #422 (coopmat properties crash on RDNA3.5):
  https://github.com/GPUOpen-Drivers/AMDVLK/issues/422
- [S14] Collabora, "Cracking Windows Open: Porting RADV to WIN32" (experimental):
  https://www.collabora.com/news-and-blog/news-and-events/cracking-windows-open-porting-radv-to-win32.html
- [S15] Vulkanised 2025 (Jeff Bolz, NVIDIA), Machine Learning in Vulkan with
  Cooperative Matrix 2 — KHR_coopmat (2023, widely supported) vs
  NV_cooperative_matrix2 (Oct 2024, NVIDIA-only):
  https://vulkan.org/user/pages/09.events/vulkanised-2025/T47-Jeff-Bolz-NVIDIA.pdf
- [S16] Phoronix RADV coopmat coverage: RDNA3 merge
  https://www.phoronix.com/news/RADV-VK_KHR_cooperative_matrix ;
  RDNA4 merge https://phoronix.com/news/RADV-Lands-RDNA4-Coop-Matrix ;
  limited NV coopmat2 https://phoronix.com/news/RADV-NV-Coperative-Matrix2 ;
  Mesa driver matrix https://mesamatrix.net/
- [S17] ROCm Optimization Guide, RDNA3 dense WMMA builtins (f16/bf16/iu8/iu4):
  https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html ;
  AMD Matrix Instruction Calculator: https://github.com/ROCm/amd_matrix_instruction_calculator
- [S18] llama.cpp PR #27952 patch, "vulkan: int8 coopmat1 matmul implementation
  for AMD RDNA3 and RDNA4" (mul_mmq_cm1.comp; unpack-to-INT8 LDS; wave32 forcing;
  Q4/K/MXFP4 coverage; AMD driver over-advertising workaround):
  https://github.com/ggml-org/llama.cpp/commit/70c4e1582e37e4fd94104eb09301711a0f2675bc.patch
- [S19] llama.cpp master, mul_mm.comp (classic dequant-to-shmem FP16 coopmat path):
  https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp
- [S20] Khronos Vulkan Tutorial, Working with Cooperative Matrices (requires
  1.3+, promoted to core in 1.4):
  https://docs.vulkan.org/tutorial/latest/Advanced_Vulkan_Compute/09_Specialized_Math/02_cooperative_matrices.html
- [S21] Freenode summary of llama.cpp RDNA3/4 INT8 coopmat gains (Q4_0, RX 7900 XTX):
  https://freenode.net/article/llama-cpp-speeds-amd-rdna3-4-inference-with-vulkan-int8-coopmat
- [S22] ncnn Vulkan convolution + coopmat gating (FP16 path):
  https://github.com/Tencent/ncnn/blob/master/src/layer/vulkan/convolution_vulkan.cpp

Local evidence (this repo / SDK): `docs/hardware/VULKAN.md` (live RX 7600
probes), `C:\VulkanSDK\1.4.363.0\Include\vulkan\vulkan_core.h` lines cited in
§3, `C:\VulkanSDK\1.4.363.0\Include\spirv-headers\spirv.hpp:1218-1219` and
`spirv.core.grammar.json` (Int4 capabilities/operands present in SPIR-V
grammar, absent from Vulkan headers).
