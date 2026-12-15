# 05 — RDNA3 (Navi 33 / gfx1102, RX 7600) kernel rules for Vulkan compute

Target: **AMD Radeon RX 7600**, Navi 33 XL, ISA `gfx1102`, 32 CUs = 16 WGPs,
2 shader engines, 8 GB GDDR6 on a 128-bit bus (288 GB/s), boost 2655 MHz /
game clock 2250 MHz. Vendor peaks: FP32 vector 21.7 TFLOPS, FP16 vector
21.7, FP16 matrix 43.5, INT8 matrix 43.5 TOPS, INT4 matrix 87 TOPS
[AMD product page]. This report turns the RDNA3 ISA, AMD's FP16-GEMM tuning
blog, LLVM/hardware references, live `vulkaninfo` probes on this machine, and
LeCNN's own measurements into concrete rules for the SGEMM / coop-GEMM /
direct-conv / elementwise kernels.

## Corrections to premises circulating in this repo

Three claims in the local notes / tasking do not survive checking. They matter
because kernels are sized against them:

1. **The RX 7600 *does* have an Infinity Cache — 32 MB.**
   `docs/hardware/RDNA.md:105` says "(7600: no)"; AMD's own product page lists
   "AMD Infinity Cache Technology: 32 MB" and an *effective* bandwidth of
   477 GB/s vs 288 GB/s raw GDDR6 [AMD RX 7600 product page]. Every RX 7000
   SKU has Infinity Cache at 16 MB per 64-bit memory channel; Navi 33's
   128-bit bus gives 2×16 MB = 32 MB [Tom's Hardware RDNA3 deep dive;
   Coelacanth's Dream MALL analysis]. The kernel consequence is not "no L3"
   but "**small** L3": 32 MB holds CNN activations/weights for small models
   entirely, but a 2048³ FP16 GEMM's operands (3×8 MB per operand pair =
   24 MB streamed repeatedly) do not stay resident — §3.
2. **The Vulkan LDS limit here is 32 KB per workgroup, not 64 KB.**
   The RDNA3 ISA allows one workgroup 64 KB of the 128 KB-per-WGP LDS
   [RDNA3 ISA §1.2.2.1]. But `vulkaninfo` on this machine (AMD proprietary
   driver 26.11.2 / LLPC) reports `maxComputeSharedMemorySize = 32768`, and
   the Vulkan Hardware Database report for this card agrees. Community
   testing on the same driver finds >32 KB up to 64 KB *happens* to work and
   >64 KB crashes — i.e. out-of-spec territory [GPUOpen forum thread,
   Mar 2025]. RADV/Mesa reports 64 KB. Rule: **size workgroups to ≤32 KB LDS
   for portability**; treat 33–64 KB as a driver-specific gamble (several
   existing LeCNN kernels — e.g. the double-buffered `bn128b` coop GEMM at
   ≈53 KB — are already in that gamble zone, `docs/report/04_speed_tricks.md`
   §2). Note the older local claim "64 KB/WG budget" (`RDNA.md:19-20`) is the
   ISA number, not the API contract on this driver.
3. **The AMD Vulkan driver's default subgroup is 64, not 32.**
   `docs/hardware/VULKAN.md:19-20` ("on RDNA it is 32") is the generic
   Khronos statement; locally, `vulkaninfo` reports `subgroupSize = 64`,
   `minSubgroupSize = 32`, `maxSubgroupSize = 64`, and LeCNN already forces
   `requiredSubgroupSize=32` per pipeline via `VK_EXT_subgroup_size_control`
   (`vk_backend.c:683-685`, `docs/report/04_speed_tricks.md:418-424`). Every
   performance statement below about "wave32" only applies when that forcing
   is actually compiled in and checked — the 0.87 TFLOPS naive coop GEMM
   (§1) is what you get otherwise.

---

## 1. Wave32 vs wave64, and why it is worth 8.5× in this repo

### Hardware shape

One CU = 2 SIMD32 units + scalar unit + its half of the WGP's LDS; one WGP =
2 CUs = 4 SIMD32s [RDNA3 ISA §1.2, §2.3; `RDNA.md:8-9`]. Each SIMD32 is a
physical 32-lane datapath. The ISA defines two wave sizes:

- **Wave32** — one instruction issue covers the whole wave, once.
- **Wave64** — "typically issue[s] each instruction twice: once for the low
  half (work-items 31–0) and then again for the high half (63–32)" for VALU
  and VMEM (LDS/texture/buffer) instructions; scalar ops issue once
  [RDNA3 ISA §2.1]. A wave64 is therefore *two sequential wave32 passes* on a
  32-lane SIMD, not a 64-lane datapath. Between the two passes, other waves'
  instructions may interleave, but the issue slots, VGPR-file bandwidth, and
  LDS ports are consumed twice for the same lane-count of work.

Consequences that compound:

- **VALU issue**: every FP32 FMA, address ALU op, and predicate costs 2 issue
  slots per 64 lanes instead of 1 per 32 — same throughput per lane as
  wave32 *only if* the second pass is never skipped and dual-issue (below)
  doesn't apply. But wave64 **cannot use VOPD dual-issue at all**: "It must
  not be used by wave64's. It is skipped for wave64" [RDNA3 ISA §7.6]. The
  headline 2× FP32 rate of RDNA3 (256 vs 128 FLOP/clk/CU) is a wave32-only
  feature. In wave64 you keep RDNA2-class FP32 throughput per lane and pay
  double issue.
- **Occupancy accounting**: a wave64 wave consumes registers for 64 lanes
  (alloc granule 8 VGPRs × 64 lanes = 512 DWORDs per unit, same bytes as
  wave32's 16×32) and occupies its SIMD for two passes; see §5.
- **Divergence granularity**: divergent branches serialize over 64 lanes
  instead of 32; masks/`EXEC` handling doubles.

### Matrix cores (WMMA) per wave size

RDNA3's AI accelerators execute `V_WMMA_*_16X16X16_*` (VOP3P): one issue
computes A(16×16)·B(16×16)+C ⇒ 16×16, i.e. 4096 FMA = 8192 FLOP, cooperatively
across a wave32. Measured on Navi 31 at locked clocks: ≈32–33 SIMD-cycles per
WMMA issue, i.e. **256 FLOP/clk per SIMD32, 512/clk per CU** [ROCm
Optimization Guide throughput table (cycle count 32); GPUOpen WMMA blog
(512 FLOPS/clk/CU FP16, 1024/clk/CU INT4); Chips&Cheese microbenchmarks].
Scaled to Navi 33: 32 CU × 512 × 2.655 GHz ≈ **43.5 TFLOPS FP16 matrix** —
exactly AMD's rated peak. INT8 WMMA has the same 32-cycle cost (43.5 TOPS);
INT4 WMMA is 16 cycles (87 TOPS) *at ISA level* — but see §4: Vulkan does not
expose INT4 coop-matrix component types.

The wave32 fragment layout is the awkward part [AMD FP16 GEMM blog §WMMA;
ROCm Optimization Guide "RDNA3 dense WMMA builtins"]:

- The 32 lanes split into two 16-lane halves that hold **replicated** A and B
  fragments: lane *i* and lane *i+16* carry identical operand data, and every
  lane holds **all 16 K values** for its row (16 FP16 = 8 VGPRs for an
  FP16 fragment on RDNA3, vs 8 elements / 4 VGPRs on RDNA4).
- The accumulator on RDNA3 uses 8 VGPRs per lane but **only every second
  element is used** (OPSEL selects low/high half): twice the registers of
  RDNA4 for the same 16×16 output tile. Register pressure, not LDS, is what
  capped AMD's own tile-size sweep (`252 → 205` VGPRs on gfx1100 in their
  Step 7, vs 138 on RDNA4 for the identical kernel) [AMD FP16 GEMM blog].

For wave64, the ISA/GPUOpen model adds a second replication tier (lanes
32–47, 48–63 copy lanes 0–15/16–31 again) and the C/D fragment shrinks to
4 VGPRs/lane [GPUOpen WMMA blog]. The ROCm handbook is blunter: RDNA3 WMMA
builtins "require `wavefrontsize32`" [ROCm Optimization Guide]. Either way,
a wave64 coop-matrix op on this silicon cannot be *cheaper* than a wave32
one: the same 16×16 tile is produced by twice the lane-issue, and every
non-matrix instruction around it (fragment LDS loads, address math, epilogue
stores) also issues twice. On top of that, the AMD Vulkan (LLPC) lowering of
`cooperativeMatrix` at subgroupSize=64 has historically scalarized badly
compared with the wave32 → `V_WMMA` path — LeCNN's own probe (§ below) is
consistent with a lowering penalty *on top of* the 2× issue penalty; the
exact split is driver-version-dependent and should be re-probed per driver.

### The measured 7.4 vs 0.87 TFLOPS

Two numbers from this repo are often quoted as "wave32 vs wave64":

- **0.87 TFLOPS @ 2048³ FP16** — naive coop-matrix GEMM, one 16×16 tile per
  subgroup, fragments loaded straight from global memory, default
  (wave64) subgroup. Verified correct vs CPU
  [`docs/hardware/VULKAN.md:78-81`].
- **7.46 TFLOPS @ 2048³ FP16** — forced-wave32, LDS-tiled 64×64 block,
  BK=64 padded LDS, `f16vec4` global loads, one barrier per K-step
  [`docs/report/02_timings.md:235,248`; `docs/report/04_speed_tricks.md:25-26,412-414`].

That 8.6× ratio is **not** a pure wave-size effect — it conflates three
changes, and kernel authors should attribute it correctly:

1. **Naive → tiled** is historically the biggest single jump (AMD's blog:
   Step 1 one-wave/one-tile 148 ms → Step 2 tiled+wide+double-buffered
   37 ms on gfx1100, 4.0×, *at fixed wave32*) [AMD FP16 GEMM blog Steps 1–2].
   Global-memory fragment loads at 16×16 per subgroup re-read each operand
   element from L2/DRAM for every tile; there is no LDS reuse at all.
2. **Wave64 → wave32-forced** removes the double-issue tax and, crucially,
   makes LLPC emit real `V_WMMA` instead of the wave64 coop-matrix lowering.
   The hardware-only expectation is ≥2×; LeCNN's conv-GEMM counterpoint
   (tiled64 at both widths, `gemm_conv_f16_tiled64` vs `gemm_conv_f16_w32`)
   is the clean comparison to keep re-running per driver.
3. **16-wide K steps → BK=64** amortizes barriers 4× (§2).

Even the good number, 7.4 TFLOPS, is only **17% of the 43.5 TFLOPS peak**
(hipBLASLt: 28–31 TFLOPS on this card [VULKAN.md:94-96] — itself only
~65–70% of peak, matching AMD's W7800 figures 56.9/90.4 = 63%). The gap is
the AMD blog's whole point: tiles, pipelining, rasterization, and
prefetch interleaving are worth another ~4× after wave32 is fixed.

**Rule:** force wave32 for *all* compute on this driver
(`VK_EXT_subgroup_size_control`, `requiredSubgroupSize=32`,
`computeFullSubgroups`), probe `gl_SubgroupSize` at runtime instead of
assuming, and never dispatch a coop-matrix kernel whose pipeline was
compiled at size 64. Wave64's only legitimate use here is as a fallback
code path for shapes the w32 kernels don't cover — and those paths should
be labeled (and benchmarked) as such.

---

## 2. LDS: capacity, banks, padding vs swizzle, barriers

### Capacity

- **128 KB per WGP**, as two 64 KB halves, one per CU; 64 banks total
  (per-CU 32 banks), each bank a 512×32-bit two-port RAM [RDNA3 ISA
  §1.2.2.1, Ch.12]. Allocation is in 1 KB blocks [ISA §3.3.4].
- **One workgroup ≤ 64 KB** (ISA), but **≤32 KB** as reported by AMDVLK
  `maxComputeSharedMemorySize` (see Corrections). Design to 32 KB.
- **CU mode vs WGP mode**: in CU mode a workgroup's waves live on one CU's
  two SIMD32s over that CU's 64 KB half (no cross-half access); in WGP mode
  they spread over all 4 SIMD32s sharing one contiguous allocation — but a
  single workgroup still caps at 64 KB ISA / 32 KB Vulkan-reported
  [ISA §2.3; AMD FP16 GEMM blog "CU Mode and WGP Mode"]. HIP exposes this
  as `-mcumode`; **Vulkan gives no control** — the driver picks. Design
  kernels to be correct and fast under either placement: don't rely on
  >2 waves per workgroup being co-resident on one CU, don't rely on block
  atomics or heavy inter-wave LDS exchange being cheap (WGP mode is the
  documented slow case for those [ROCm HIP hardware docs]).

For scale: LeCNN's current coop tile (`gemm_coop_f16_tiled64.comp`):
`As[64*72] + Bs[64*72]` FP16 = 2 × 9216 B = **18 KB/WG** — one WG per CU-half
with room to spare at the 32 KB API limit, ~1.8 WGs/CU-half if the driver
placed two. The SGEMM `tiled64` (`sgemm_conv_tiled64.comp`): `As[64*20] +
Bs[16*68]` FP32 = 5120 + 4352 = **9.5 KB/WG**; `tiled128` (8×4/thread):
10 240 + 4352 = **14.6 KB/WG**.

### Banks, broadcast, conflicts

Words map round-robin: word *w* → bank *w* mod 32 within the CU's half
(equivalently bytes 0x00–0x7F → banks 0–31, repeating every 128 B) [RDNA3
ISA §12.1; ROCm Optimization Guide LDS analysis]. Each bank serves one
32-bit access per cycle; a conflict (two lanes, same bank, different
addresses, same cycle) serializes. A `ds_read_b128` (16 B/lane) is phased:
per phase, 8 lanes × 16 B must hit distinct banks for conflict-free service
[CK-Tile LDS bank-conflict doc]. **Broadcast is free**: all lanes reading
the *same* address costs one bank access — this is what makes the RDNA3
WMMA replication pattern (lanes *i*, *i+16* reading identical fragments)
and uniform-value LDS reads cheap, and why LDS reductions should broadcast
the pivot rather than re-reading.

The canonical conflict: a tile stored `[row][k]` with row stride = 32 words
(128 B) puts every row's element *k* in the same bank. Fragment loads that
walk rows (one lane per row) then take 32 serialized cycles instead of 1.

### Padding (what LeCNN does) vs XOR swizzle, quantified

**Padding** adds dead columns so row starts rotate through banks:

- Coop FP16 tile, BK=64, stride 64→**72 elems** (144 B = 36 words): row
  starts shift by 36 mod 32 = 4 banks per row, cycling through all phases.
  Waste: (72−64)/64 = **12.5% of useful LDS** (11.1% of allocation):
  64 rows × 8 elems × 2 B = 1 KB wasted per tile, 2 KB per coop WG
  (2 KB of 18 KB = 11%). On the wider `Bs` of `bn128b` (stride 136 for
  128 useful) the waste is 6.25%.
- SGEMM FP32: `As` stride 16→20 (**25% waste**, 1 KB of 5 KB), `Bs`
  64→68 (**6.25%**, 272 B). Padding a *narrow* tile (BK=16) is proportionally
  expensive because the pad is a fixed number of banks, not a fraction.

**XOR swizzle** permutes column blocks within each row,
`col' = ((col/unit) ^ (row mod blocks))*unit + col%unit`, with `unit` =
fragment width (16 FP16 on RDNA3) and `blocks = BK/unit` [AMD FP16 GEMM
blog Step 3]. It costs **zero LDS** — but on RDNA3 at BK=16 the fragment is
the whole row (`blocks = 1`) and the permutation is the identity: **swizzle
is impossible for BK=16 tiles on RDNA3**, full stop. At BK=64 (`blocks=4`)
it becomes available. Two further practical constraints in Vulkan:

1. `coopMatLoad` from LDS assumes a plain row-major layout with a constant
   stride. XOR-swizzled tiles require *manual* fragment assembly (lane-
   indexed scalar/vector LDS reads into coopmat elements) — exactly the
   "free" part of the HIP blog, which has raw `__builtin` + `memcpy`
   fragments. In GLSL this risks LLPC scalarizing the fragment loads, and
   it forfeits the driver's WMMA fragment-load scheduling.
2. AMD measured padding vs permutation at BK=16: identical timings (the
   permutation did nothing), and at the deeper-K tile padding's 16 KB was
   better spent on K depth than saved. They kept padding [AMD FP16 GEMM
   blog Step 3, Table 7] — consistent with LeCNN's choice.

**Rule:** keep padding for coop tiles (stride = BK + BK/8 FP16 elems →
+4 banks/row rotation; for FP32 SGEMM stride BK+4 floats). Revisit XOR only
if a kernel goes manual-fragment (non-coopMatLoad) *and* BK ≥ 64 *and* LDS
is the binding occupancy constraint — measure, since conflict cost is
near-zero while only one K-slice is in flight per barrier anyway (AMD's
Step-3 null result).

One more padding subtlety: pad to a multiple of the 128-bit load width so
global→LDS stores stay `ds_write_b128`-friendly. Stride 72 FP16 = 144 B
keeps every row 16 B-aligned; stride 68 FP32 = 272 B likewise. A stride
like 66 FP16 would both misalign rows and push fragment loads across
phases.

### Barriers

`barrier()` (execution + memory for the workgroup) lowers to `S_BARRIER`
plus LGKM waits on outstanding LDS ops. Costs, in increasing order:

- Single-wave workgroup: no barrier resource allocated; the op is an
  `S_NOP` [ISA §2.3] — free. (Another reason small WGs of exactly 1–2
  waves are attractive for elementwise kernels.)
- Multi-wave: every wave waits for the slowest; cost ≈ straggler skew +
  drain of in-flight LDS ops + lost issue on the waiting SIMD. It is
  *not* a fixed cycle number — it is a synchronization point whose price
  is paid in idle issue slots.

The classic mitigation is arithmetic intensity *between* barriers:

- LeCNN SGEMM BK=16: 2 barriers per step, 16 MACs/thread×(4×4 or 8×4 acc)
  between them — barrier every 128–256 FMAs/thread.
- Coop BK=64: 1 barrier/step if staged correctly (LeCNN's tiled64 does
  2: load→barrier→MMA→barrier; the AMD blog's staged commit removes the
  second). Per K-step each wave issues 4 K-slices × (tiles_m×tiles_n)
  WMMA = 16 WMMA ≈ 16×32 = **512 cycles of matrix work per barrier**.
  That is the design target: ≥256 cycles of useful work per barrier.
- AMD's Step 5 (BK 16→64, barriers ÷4) was worth 1.04× on gfx1100 but
  1.45× on RDNA4 — barrier cost is real but second-order vs global-load
  latency once BK ≥ 32. Their Step 8 found **single-buffering beat
  double-buffering by 10–15%** at 63 KB tiles because halved LDS doubled
  occupancy (2→4 waves/SIMD) — directly relevant given our 32 KB API cap:
  a double-buffered 18 KB coop tile (36 KB) doesn't even fit the reported
  limit, while a single-buffered one leaves room for a second resident WG.
  LeCNN's note "double-buffering measured slower on RDNA3 due to
  prefetch/compute interference" (`gemm_coop_f16_tiled64.comp:8-9`) agrees.

**Rule:** BK=64 (or 32 minimum) for GEMM-shaped kernels; 1 barrier per
K-step via register-staged commit when the compiler cooperates; prefer
more resident WGs over a second LDS buffer at our LDS budget.

---

## 3. Cache hierarchy on Navi 33

Sizes for gfx1102 [AMD ROCm GPU specs table; Chips&Cheese RDNA3
microbenchmarks]:

| Level | Size | Line | Notes |
|---|---|---|---|
| L0 vector (per CU) | 32 KB | 128 B | 32-way assoc.; texture/buffer vector path |
| L0 scalar (per WGP) | 16 KB | 128 B | 4-way; uniform/scalar loads hit here (~15 ns) |
| L1 graphics / GL1 (per shader array) | 256 KB class | 128 B | gmem path shared across the SE's WGPs |
| L2 / GL2 (chip-wide) | **2 MB** | 128 B | 16-way; the tile-reuse cache that matters |
| L3 / Infinity Cache (MALL) | **32 MB** | 96 B* | *inferred from 2304 B/clk link ÷ 24 ch [Coelacanth] |
| DRAM | 8 GB GDDR6 | — | 288 GB/s raw; ≤477 GB/s effective with IC hits |

(AMD's spec table lists Graphics L1 = 256 KB and L0 Vector = 32 KB for the
RX 7600 specifically; some secondary databases still carry outdated
128 KB L1 figures from Navi 31's pre-launch leaks. The 2 MB L2 and 32 MB
Infinity Cache are unambiguous.)

What this means for GEMM tiling:

- **Reuse lives or dies in the 2 MB L2.** A 2048³ FP16 GEMM touches each
  8 MB operand ~2048/64 = 32 times (once per block-row/column strip).
  Naively rasterized (row-major block order), the ~16–32 concurrently
  resident blocks sweep *all* of B's column strips before reuse, evicting
  everything: DRAM traffic ≈ full re-streaming. AMD's Step 6 — grouping
  block assignment into **8-row groups** (CK `BlockToCTileMap_M00_N0_M01Adapt`,
  `GroupSize=8`) so concurrent blocks share overlapping A *and* B strips —
  was worth **1.64× on gfx1100** (35.4 → 21.7 ms) with zero resource change
  [AMD FP16 GEMM blog Step 6]. On Navi 33 the L2 is ⅓ of Navi 31's 6 MB, so
  the effect is *stronger*, and the group should be sized so the group's
  A-strip + B-strip working set fits ≲2 MB: for BK=64 FP16 tiles of
  64×64 blocks, a group of **8 block-rows × full-width sweep** keeps
  A-strip = 8·64 rows × K × 2 B… per K-step slice that's 8·64·64·2 = 64 KB
  of A and a B panel of 64·(group width)·2 B — sweep the group width to
  keep panels ≤ ~1 MB and let K stream through.
- **32 MB Infinity Cache** catches what L2 misses for *small* problems:
  whole CNN weight sets and activation tensors of typical zoo models
  (≤ a few MB/layer) will hit at ~477 GB/s effective rather than 288.
  Don't count on it for large GEMMs; do expect elementwise/direct-conv
  activation re-reads (e.g. im2col gather re-reading halo rows) to be
  cheaper than DRAM math suggests.
- **Line size 128 B** (§6): a warp that touches 32 scattered 4 B words
  pulls up to 32 lines through L1/L2 for 128 B of payload.

**Rule:** swizzled (grouped) block rasterization for every GEMM with
grid ≥ 8×8 blocks; group size tuned so A-panel+B-panel ≲ L2 (2 MB).
This is currently LeCNN's single largest known gap after wave32
(7.4 vs 28 TFLOPS ceiling; `docs/report/04_speed_tricks.md` §2).

---

## 4. Instruction efficiency: dual-issue, packed FP16, WMMA via Vulkan

### VOPD dual-issue (wave32 only)

RDNA3's "2× FP32" headline is **VOPD**: one 8-byte instruction encoding two
independent VALU ops executed in parallel [RDNA3 ISA §7.6]. It is a
*compiler* transformation (LLVM `GCNCreateVOPD` pairs adjacent independent
ops post-register-allocation when constraints check out [LLVM source]), not
a source-level feature. Constraints the pairing must satisfy — all are
reasons your paired ops might silently *not* dual-issue:

- legal for **wave32 only**; no DPP in either op;
- destinations: one even VGPR, one odd;
- `SRC0X`/`SRC0Y` in **different VGPR banks** (bank = VGPR# mod 4; on
  gfx11, LLVM additionally requires different *parity* for SRC0/SRC1 to
  avoid a forwarding defect [LLVM `AMDGPUBaseInfo.h`]);
- same for `SRC1X`/`SRC1Y`; at most one shared literal constant; each op
  ≤1 SGPR operand; ops independent (no RAW between them).

Practical upshot: dual-issue is **opportunistic, not guaranteed**. Chips&
Cheese measured AMD's own compiler pairing FP32 adds reliably but *failing*
to pair simple FMA chains in their OpenCL test [Chips&Cheese]. In Vulkan
the pairing is done by LLPC/LLVM on your SPIR-V: you help it by (a) forcing
wave32, (b) writing long runs of independent FP32 FMAs (register-blocked
tiles do this naturally — the 8×4 SGEMM inner loop is 32 independent
`acc[i][j] += a[i]*b[j]`), (c) avoiding DPP/shuffle ops in the same run,
(d) keeping operands in VGPRs (not immediates/SGPRs) so bank/parity
constraints are satisfiable. Measure via disassembly
(`VK_AMD_shader_ballot`… no — use LLPC `-dump-isa` / RGP instruction mix;
look for `v_dual_*`).

A VALU op "blocks the other pipe" when: it's ≥3-operand without a VOPD-legal
pairing (generic `v_fma_f32` VOP3 cannot pair unless decomposed), uses DPP,
is FP64/int64 (quarter/half rate pipes), or its register banks collide with
its would-be partner. WMMA occupies the matrix pipe and *can* overlap VALU
address/prefetch work — AMD's Step 7 exploits exactly this by interleaving
global prefetches between WMMA issues (1.27× on gfx1100) [AMD FP16 GEMM blog
Step 7]. Conversely, back-to-back WMMA with a RAW dependence through the
accumulator wants a `V_NOP` or independent op between issues when D of one
is A/B of the next [ISA §7.9]; the normal GEMM pattern (distinct acc tiles)
avoids this.

### Packed FP16 (the non-matrix doubling)

`V_PK_FMA_F16` & friends (VOP3P) do two FP16 FMAs per lane per instruction:
**256 FLOP/clk/CU** single-issue, vs FP32's 128 single-issue / 256 dual-issue
[rocprofiler-compute RDNA peak table; Chips&Cheese: packed FP16 at double
rate, but *not* dual-issuable except for the two `V_DUAL_DOT2ACC` forms —
hence AMD's FP16-vector peak = FP32 peak = 21.7 TFLOPS on this card, not
2×]. Measured on Navi 31: packed-FP16 FMA ≈1.8× faster than FP32 FMA, ≈2.3×
slower than WMMA; packed INT8 `V_DOT4` (128 `v_dot4` per 4096-product block
in 32 instr, half-rate issue ≈63 cycles) ≈2× slower than WMMA
[j0nsh1n RDNA3 measurements]. Per-CU ceilings on Navi 33 (×32 CU ×2.655 GHz):

| Path | FLOP/clk/CU | Navi 33 peak | Use for |
|---|---|---|---|
| FP32 FMA (VOPD) | 256 | 21.7 TF | SGEMM kernels |
| Packed FP16 FMA | 256 | 21.7 TF | direct conv, elementwise FP16 |
| INT8 DOT4 (VALU) | ~256 ops | ~21.7 TOPS | INT8 direct/elementwise fallback |
| **WMMA FP16/INT8** | **512** | **43.5 TF/TOPS** | coop GEMM/conv |
| WMMA INT4 (ISA only) | 1024 | 87 TOPS | *not exposed by Vulkan* |

Coop-matrix **does** already exploit the matrix pipe — `coopMatMulAdd`
lowers to `V_WMMA`, not to packed VALU. Packed math is what you get for
*non*-matrix FP16 work: make direct-conv and elementwise kernels operate on
`float16_t` vec4s (SPIR-V `OpFma` on f16x2 → `v_pk_fma_f16`) rather than
scalar-convert-to-f32, or you pay converts + FP32 rate for the same math.

INT4 note (repeated from `docs/hardware/VULKAN.md:36-43`, still true):
silicon has `V_WMMA_I32_16X16X16_IU4` and `V_DOT8_I32_IU4` [ISA Table 33],
but Vulkan coop-matrix has no INT4 component type and AMDVLK exposes none.
LeCNN's path — unpack nibbles in-register → INT8 coop-matrix — is correct;
the unpack cost is pure VALU and must be hidden under WMMA latency via
interleaving (§7 checklist).

### What Vulkan coop-matrix gives us on this driver

Probed live (see `docs/hardware/VULKAN.md:74-77` and local `vulkaninfo`):
`VK_KHR_cooperative_matrix` rev 2 present, **11 shape/type combos, all
16×16×16, subgroup scope**: FP16×FP16→F32, FP16→FP16, and all UINT8/SINT8
sign combinations →SINT32. No FP8, no INT4, no `_2` extensions.
Restrictions that bite in practice:

- **Alignment/layout**: `coopMatLoad`/`coopMatStore` with
  `gl_CooperativeMatrixLayoutRowMajor` and explicit stride — stride in
  elements, row starts should be ≥16 B aligned for `ds_read_b128` fragment
  loads (our 72-FP16 = 144 B stride satisfies this; a stride of, e.g.,
  68 FP16 = 136 B also does; anything ≡2 mod 8 elements does not).
  Global-side vec4 loads require the base pointer + K/N offsets to be
  16 B aligned — enforce `K%8==0` FP16 (or pad allocations to 256 B).
- **Convergence**: every lane of the subgroup executes the op; divergent
  early-outs around `coopMatMulAdd` are UB-adjacent (results undefined),
  not just slow. Pad shapes instead of branching.
- **Fragment opacity**: treat coopmat values as opaque; index-assignment
  (`acc[i]=…`) in initialization loops is fine, but runtime-indexed
  fragment arrays force scratch spills (§5). Fully unroll tile loops with
  constant indices.
- **Accumulator-as-output**: FP16→F32 is the GEMM default (better numerics
  over long K, same 32-cycle cost); FP16→FP16 acc saves epilogue converts
  but accumulates rounding — fine for inference, wrong for training
  accumulators over large K.

---

## 5. Occupancy: VGPR limits, the 8×4 SGEMM epilogue, spills

### The calculator for gfx1102

- Architected VGPRs per wave: **≤256** [ISA §3.3.2], allocated in blocks of
  **16 (wave32) / 8 (wave64)** on gfx1102 — *not* the 24/12 blocks of
  gfx1100/1101, whose VGPR file is 1536/SIMD. Navi 33's file is
  **1024 VGPRs per SIMD32** (512 KiB per WGP ÷ 4 SIMD) [LLVM
  `getTotalNumVGPRs`: `IsWave32 ? 1024 : 512` without `FeatureGFX11FullVGPRs`,
  which gfx1102 lacks; AMD spec table VGPR File 512 KiB].
- Wave slots per SIMD: **16 max** (RDNA2/3) [GPUOpen Occupancy Explained].
- SGPRs: 106 architected + 16 TTMP per wave, fixed allocation — do not
  affect occupancy on RDNA [GPUOpen].

```
waves/SIMD (wave32) = min(16, floor(1024 / round_up(vgpr_used, 16)))
waves/SIMD (wave64) = min(16, floor(512  / round_up(vgpr_used,  8)))   [64-lane waves]
LDS bound:  resident WGs per WGP = floor(32768 / lds_per_wg)  [Vulkan-reported cap]
            also ≤ floor(131072 / lds_per_wg) hardware, ≤32 WGs/WGP (ISA)
actual waves/SIMD = min(vgpr_bound, lds_bound × waves_per_wg/4, 16)
```

Wave32 VGPR-bound quick table (gfx1102):

| VGPRs/lane (after round-up) | ≤64 | 80 | 96 | 112 | 128 | 144 | 160 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|
| waves/SIMD | 16 | 12 | 10 | 9 | 8 | 7 | 6 | 5 | 4 |

AMD's blog shows the same curve biting on RDNA3 generally: 205 VGPRs → the
kernel was LDS-bound at 2 waves/SIMD anyway, but at 32 KB LDS (Step 2 tile)
*registers* bound RDNA3 to 8 waves/SIMD vs RDNA4's 12 [AMD FP16 GEMM blog
Steps 2,5,7].

### What the register-blocked epilogues cost

- SGEMM 4×4 (`tiled64`): 16 acc + 8 operand regs (`a[4],b[4]`) + addressing ≈
  40–64 VGPRs → 16 waves/SIMD VGPR-wise; LDS 9.5 KB/WG × 8 waves/WG(w32,
  256 thr) = 76 KB/WGP → **LDS-bound at ⌊32/9.5⌋=3 WGs/WGP reported-cap**
  (hardware would allow ~13 but then run into the 16-wave/SIMD cap:
  3 WGs = 24 waves/WGP = 6/SIMD… the Vulkan 32 KB cap is the binding number
  here, yet another reason §2's caveat matters).
- SGEMM 8×4 (`tiled128`): **32 acc registers** + 12 operand + bias/epilogue
  addressing (~8 scalar-indexed loads). Realistically 80–112 VGPRs →
  9–12 waves/SIMD VGPR-bound, and the epilogue's 32 scalar stores are
  *uncoalesced* if not re-tiled (each thread stores 8 rows × 4 cols strided
  by `hwout` — see §6). The 8×4 tile buys 2× FMA/register vs 4×4
  (32 FMA per 12 operand loads vs 16 per 8) but pays occupancy and an
  epilogue that, at low arithmetic intensity for skinny convs, can dominate.
  Rule: 8×4 only when K is large (ktot ≥ 512); 4×4 (or 4×2) for shallow
  layers.
- Coop 2×2×16³ per subgroup (current tiled64): 4 acc × 8 VGPR = 32 VGPR
  (RDNA3 w32 acc cost, §1) + A/B fragments 16 + addresses ≈ 64–96 → 10–16
  waves/SIMD; not register-bound. The bn128 2×4-accumulator variant doubles
  acc to 64 VGPRs → ~80–128 total → 8–12 waves/SIMD, *and* its 53 KB LDS
  breaks the reported cap — that kernel is occupancy-bound twice over.

### Spills on AMDVLK/LLPC

When live values exceed 256 VGPRs, LLPC spills to a scratch buffer
(private memory) — loads/stores through L1/L2 *inside the inner loop*,
typically catastrophic (5–20×) and, worse, the spill traffic generates
LGKM waits that serialize with the next barrier. Triggers specific to our
kernels: runtime-indexed `acc[]` arrays (non-constant loop indices),
dynamic-indexed coopmat fragment arrays, live epilogue temporaries
(bias vector + act params) held across the K loop, and unrolled-by-hand
8×4 tiles with predicates. Defenses: constant-index everything in inner
loops, hoist epilogue values' addresses (not values) before the loop,
keep `float acc[8][4]` loops `#pragma unroll` with literal bounds, and
check the compiled ISA (`spill` count in LLPC dump / RGP "VGPR spills")
for every new kernel variant. A kernel with *any* spill in its K-loop is
wrong regardless of its TFLOPS on one shape.

---

## 6. Memory coalescing: 128 B lines, vec4 loads, stride waste

- Global (vector) path: cacheline **128 B** through L0/L1; a warp's loads
  coalesce into 128 B transactions. A wave32 issuing 32×4 B scalar loads of
  *consecutive* addresses = 1 transaction of 128 B. The same wave issuing
  32 strided-4 B loads (stride ≥128 B) = 32 transactions for 128 B useful —
  **32× bandwidth waste**. FP32 vec4 (128-bit) loads move 16 B/lane:
  32 lanes = 512 B = 4 lines per instruction, 4× fewer instructions and
  tag lookups than scalar for the same traffic; FP16 vec4 = 8 elems/lane.
  This is why AMD's blog Step 2 ("wider copies… one 128-bit access") is a
  4× step by itself, and why LeCNN's coop loader uses `f16vec4` global
  loads (good) — but then **splits them into 4 scalar LDS stores**
  (`As[o]=v.x; As[o+1]=v.y; …`). `v.x/v.y/v.z/v.w` extraction compiles to
  register shuffles + 4× `ds_write` scalar stores where one `ds_write_b128`
  would do. Prefer storing the vec4 into LDS as a vec4 (`f16vec4` shared
  array / vec4 assignment) so LLPC emits wide DS ops — check the ISA.
- **Write coalescing matters symmetrically**: GPUOpen's RDNA guide asks for
  "coalesced 256-byte blocks per wave" on stores. SGEMM epilogues storing
  `c_data[(row)*hwout + col]` with 4 consecutive cols/thread and threads
  mapped 16-wide in x: a wave covers 2 rows × 64 cols = addresses in 2
  lines per row-half… actually coalesced enough *if* thread x maps to
  consecutive cols. The 8-row dimension stores 8 scalar stores strided by
  `hwout`×4 B — each is a separate partial-line transaction unless L2
  merges them (it does merge full lines eventually, at tag cost). Transpose
  the epilogue through LDS (write acc to LDS row-major, read back coalesced
  vec4) when `hwout` is large.
- **Transpose kernel** (`transpose.comp`): one thread/element, scalar
  load+store. When the permuted layout puts a non-unit-stride input dim
  innermost, consecutive threads read with stride = that dim's input
  stride (e.g. 64–1024 elements) — pure gather, 32 lines/warp. This kernel
  is bandwidth-capped at ~1/32 of peak in that perm and is a prime
  candidate for an LDS-tiled transpose (32×32 FP32 tile through LDS with
  padded stride, vec4 global loads/stores) — expected 8–16× on transposing
  perms, ~1× on layout-preserving ones. Detect the perm class at dispatch
  and pick kernels accordingly.
- **Pixelshuffle** (`pixelshuffle.comp`): loads use `ox/r` — consecutive
  threads hit the same input word `r` times then jump 4 B: the load is a
  broadcast+step pattern, coalescing to `32/r` distinct words per warp per
  line touched — L1-resident after first touch, so real DRAM waste is
  ~1×, but *instruction* efficiency is poor (scalar loads, `%`/`/` per
  thread — integer div is ~20+ cycles; hoist to per-workgroup constants,
  use shifts when `r` is a power of two, or one thread per output vec4
  with `r` unrolled). Stores are fully coalesced. Rule: never leave `%`
  or `/` by a runtime value in a per-element kernel body when the divisor
  is loop-invariant per thread-block — strength-reduce or precompute.
- **Im2col gather in SGEMM's B-tile load** has the same shape: per-element
  div/mod (`kg/(kh*kw)`, `pix/wout`…) in the loader. It's amortized over
  BK=16 K-steps × 64-wide tile, but the divisions execute per element per
  step. Precompute (ic,ky,kx) tables per K-index in LDS once per dispatch
  (they don't change across steps), or specialize kh=kw=3/1 dispatch
  variants where the mapping is affine with small constants.

---

## 7. Async compute: ACEs, queue families, synchronization cost

Hardware: RDNA3 has **2 ACE (asynchronous compute engine) micro-engines**
(`ME_ID 1 & 2` in `HW_ID2` [ISA §3.4.8]) plus SDMA copy engines; the
command processor dispatches kernels from ACE queues onto WGPs
concurrently with graphics work [ROCm Programming Guide CP/ACE]. GPUOpen's
RDNA Performance Guide: async-compute queues "will not be blocked by the
fixed-function hardware," overlap best with small (64-thread) workgroups,
and degrade when the concurrent work is export-heavy [GPUOpen RDNA Perf
Guide].

What this machine's driver actually exposes (`vulkaninfo`, RX 7600,
2026-12):

| Family | Flags | Queues | Likely engine |
|---|---|---|---|
| 0 | GRAPHICS\|COMPUTE\|TRANSFER\|SPARSE | 8 | graphics + ACE pool |
| 1 | COMPUTE\|TRANSFER\|SPARSE | 8 | compute-only (ACE) |
| 2 | TRANSFER\|SPARSE | 1 | SDMA copy |
| 3/4 | VIDEO_ENCODE / VIDEO_DECODE | 1 each | VCN |

So **yes, concurrent queues are usable from one app**: take queue 0 from
family 0 (or family 1's compute queue for a pure-compute stream) for the
main graph, a family-2 (SDMA) queue for host→device transfers, and
optionally a second family-1 queue as a parallel compute stream. Caveats,
all measured wisdom rather than spec:

- The 8 queues in a family are not 8 independent hardware engines — there
  are 2 ACEs + graphics pipe. Extra queues buy *scheduling flexibility*
  (a small latency-critical kernel can jump ahead), not 8× parallelism.
  Total throughput is still 32 CUs.
- Cross-queue ordering costs semaphores/fences. A timeline-semaphore
  signal/wait chain is heavier than an in-queue `vkCmdPipelineBarrier`
  (which on AMDVLK is often just an LGKM/memory fence at the dispatch
  level). For a dependent chain (upload → conv → download), one queue +
  barriers is the right default; a second queue pays only when work is
  *independent* (next-frame upload while current frame computes — exactly
  LeCNN's streaming niche, `docs/report/04_speed_tricks.md:432-437`).
- Within one queue, dependent dispatches still pipeline: AMD's scheduler
  overlaps the tail of one kernel with the head of the next when resources
  allow, unless a full-device barrier intervenes. Keep
  `VK_ACCESS_*` scopes as tight as correctness allows; a
  `MEMORY_READ|WRITE` device-wide barrier between every layer serializes
  the whole graph.
- GPUOpen's async guidance (64-thread workgroups overlap best, small
  dispatches pipeline better than they async) maps to our reality: don't
  split a saturated GEMM across two queues expecting speedup — it will
  just time-slice the same CUs with extra sync overhead. *Do* overlap
  transfer-bound prefetches with compute-bound kernels.

Current LeCNN state is a single queue, one batched command buffer per
graph, depth-4 host pipeline (`docs/report/04_speed_tricks.md:432-435`) —
sane default. The one upgrade worth prototyping: SDMA-family queue for
next-image upload + timeline semaphore, gated to streaming/batch paths.

---

## 8. AMDVLK / LLPC driver quirks that affect kernel perf

Consolidated from local notes (`docs/hardware/VULKAN.md`,
`docs/report/04_speed_tricks.md` §10) and probes:

1. **Subgroup default 64, subgroup-size control required** — see
   Corrections. `minSubgroupSize=32`, `maxSubgroupSize=64`,
   `VK_EXT_subgroup_size_control` rev 2 present, `computeFullSubgroups`
   supported. Force 32 per compute pipeline; assert at dispatch.
2. **`maxComputeSharedMemorySize = 32768`** despite 64 KB ISA capability
   (see Corrections). Kernels sized >32 KB LDS work on this driver build
   in practice (up to 64 KB) but are non-portable and crash >64 KB. Decide
   consciously per kernel; document which mode each kernel is in.
3. **Coop-matrix shapes**: 11 combos, all 16×16×16 subgroup-scope (§4).
   Query `VkPhysicalDeviceCooperativeMatrixPropertiesKHR` at init; don't
   hardcode. `_2`/maintenance2/vector extensions absent on this build
   (some maintenance1 features probed present in newer `vulkaninfo` —
   re-probe per driver before relying on conversions/reductions).
4. **Barrier cost is in the fence, not the `S_BARRIER`**: GLSL `barrier()`
   = execution + memory semantics; LLPC emits the barrier + LGKM drain.
   Two barriers per K-step where one suffices (unstaged commit) doubled
   synchronization overhead measurably in AMD's Step 1→2 (148→37 ms
   combined with tiling; barrier count 2→1 of the four changes).
5. **Descriptor churn is host-time**: local profiling showed transient
   staging-buffer creation + map churn at multi-ms scale per dispatch
   batch [`VULKAN.md:8-13`]. LLPC validates/updates descriptor sets on
   `vkCmdBindDescriptorSets`; per-dispatch `vkUpdateDescriptorSets` for
   the same buffers is pure overhead. Persistent sets + descriptor
   indexing (supported) + one recorded graph per model shape is the
   established LeCNN pattern — keep it; cache `VkDescriptorSet`s per
   (kernel, buffer-tuple).
6. **Push constants: 256 B reported** (`maxPushConstantsSize`), 128 B+ is
   the safe portable assumption (Vulkan core minimum guarantee is 128 B
   for all implementations; this driver reports 256). LeCNN kernels use
   ≤64 B — fine — but note LLPC may reserve push-constant space for its
   own use in some pipeline configurations; keep structs ≤128 B and
   scalar-uniform (uniform values → SGPRs → scalar unit, freeing VALU
   `RDNA.md:13-14`).
7. **Host-coherent vs host-cached mapped memory**: measured ~11 ms per
   4 MB for write-combined (HOST_COHERENT) *readback* vs fast
   HOST_CACHED reads [`VULKAN.md:11-13`]. Keep uploads in coherent,
   downloads in cached staging — already LeCNN practice; don't regress it
   in async-queue work (§7).
8. **Wave64 coop-matrix lowering is a cliff, not a slope** (§1): the
   0.87 TFLOPS number is driver lowering + double issue compounded.
   Any new driver update should re-run the w32/w64 canary GEMM before
   trusting kernel rankings.
9. **No `VK_KHR_cooperative_vector`, no FP8 coop types** on this build —
   INT4/FP8 paths must go through unpack→INT8/FP16 (§4), however good the
   silicon numbers look.

---

## Kernel rules checklist (LeCNN: SGEMM / coop-GEMM / direct / elementwise)

1. **Force wave32** (`requiredSubgroupSize=32`) on every compute pipeline;
   assert `gl_SubgroupSize==32` for coop kernels. Wave64 = fallback only,
   benchmarked separately. (ISA §2.1, §7.6; local 7.4 vs 0.87 TFLOPS.)
2. **Budget LDS ≤32 KB/WG** (AMDVLK-reported cap), not the ISA's 64 KB,
   unless a kernel is deliberately flagged driver-specific. 128 KB/WGP HW.
3. **BK ≥ 64 for GEMM shapes** (32 minimum): ≥512 cycles of WMMA work per
   barrier. BK=16 SGEMM only for shallow-K layers.
4. **One barrier per K-step**: register-stage next tile, commit to the
   idle LDS buffer after the MMA fold; needs double-buffering or
   read-before-write barrier — pick by occupancy math, single-buffer
   usually wins at ≤32 KB.
5. **Pad LDS strides** to rotate banks: FP16 stride BK+8 elems
   (72 for BK=64), FP32 stride BK+4 (20 for BK=16, 68 for BN=64). Keep
   strides 16 B-aligned. XOR swizzle only with manual fragments + BK≥64.
6. **Grouped rasterization** for GEMM grids ≥8×8: 8-row groups,
   A-panel+B-panel ≲2 MB L2. Worth ~1.6× on Navi 31; more here (2 MB L2).
7. **Vec4 (128-bit) global loads everywhere** traffic matters;
   `f16vec4` global→LDS must stay vec4 in LDS (avoid the
   `v.x/v.y/v.z/v.w` scalar-store split).
8. **128 B line = 32 FP32 / 64 FP16 consecutive elements per transaction.**
   Any warp-wide strided access pattern is a 32× waste until tiled through
   LDS (transpose) or strength-reduced (pixelshuffle, im2col indices).
9. **Fully unroll inner loops with constant indices** (acc arrays,
   coopmat fragments). Runtime indexing → scratch spills → inner-loop
   L1 traffic. Check LLPC spill counts and `v_dual_*` emission per kernel.
10. **SGEMM register tile**: 4×4 default; 8×4 (32 acc VGPRs) only for
    ktot ≥ ~512. Epilogue through LDS when `hwout` large (coalesced vec4
    stores), else direct scalar stores acceptable for small outputs.
11. **Occupancy check before tuning**: `waves/SIMD = min(16, ⌊1024/
    roundup16(VGPR)⌋, LDS-bound)`; gfx1102 file = 1024 VGPR/SIMD32,
    granule 16. Aim ≥8 waves/SIMD for latency-bound kernels; ≥4 suffices
    for WMMA-fold kernels with deep BK.
12. **Packed FP16 for non-matrix math**: `float16_t` vec ops → `V_PK_*`
    at 256 FLOP/clk/CU. Never scalar-convert to FP32 for inner loops.
    INT8 fallback path = `V_DOT4` via `sdot` (half-rate, ~½ WMMA rate).
13. **Coop-matrix**: 16×16×16 only, FP16→F32 accumulate default, subgroup-
    scope convergence (no divergence), 16 B-aligned strides/offsets,
    shapes padded not branched. INT4 = unpack→INT8 in-register, interleaved
    under WMMA latency.
14. **Interleave prefetches inside the MMA fold** (one global load every
    ~2 WMMA issues, hoisted address arithmetic) — worth ~1.27× after
    tiling+rasterization are done [AMD blog Step 7]. Order: wave32 →
    tile/BK → rasterize → interleave → buffer-count revisit.
15. **Help VOPD**: long runs of independent F32 FMAs, VGPR operands,
    no DPP/shuffles mid-run, wave32. Verify with disassembly; don't assume.
16. **One queue + one recorded command buffer per graph** as default;
    barriers scoped tight (no device-wide fences between layers).
    Second (SDMA/compute) queue only for independent streaming upload,
    timeline semaphores, never to split a saturated GEMM.
17. **Persistent descriptors + ≤128 B push constants + uniform scalars**
    (→SGPR/scalar unit). Host staging: coherent writes, cached reads;
    never per-dispatch buffer creation.
18. **Infinity Cache is 32 MB, L2 is 2 MB**: small-model tensors live in
    IC (~477 GB/s effective); large GEMM operands stream — design
    rasterization for L2, not IC.
19. **Divisions/modulos by runtime values are banned in per-element
    bodies** (transpose/pixelshuffle/im2col loaders): precompute tables
    in LDS, specialize 1×1/3×3 convs, or shift-reduce power-of-two cases.
20. **Measure per driver**: re-probe subgroup size, coop shapes, LDS cap,
    queue families, and the w32/w64 canary on every AMDVLK update;
    rankings from `docs/report/02_timings.md` are driver-snapshot-specific.

## Sources

Local (this repo):

- `docs/hardware/RDNA.md`, `docs/hardware/VULKAN.md` — distilled ISA/Vulkan
  notes + live probes (coop shapes, 0.87 TFLOPS naive GEMM).
- `docs/hardware/sources/rdna3-isa.pdf` (609 pp.) — §1.2/§2.1/§2.3 (WGP/LDS/
  wave model), §3.3.2 (VGPR ≤256, granules), §7.4–7.9 (packed math, VOPD
  rules, WMMA table), §12.1 (LDS banks), §3.4.8 (ACE `ME_ID`).
- `docs/hardware/sources/amd-rdna-fp16-gemm.txt` — AMD ROCm blog, Steps 1–8
  (tiling 4.0×, padding vs swizzle, K-depth, rasterization 1.64×,
  interleaving 1.27×, single-buffer 1.10–1.15×; VGPR/LDS tables).
- `docs/report/02_timings.md`, `04_speed_tricks.md` — LeCNN measurements
  (7.46 TFLOPS w32 coop GEMM, host overhead, queue state).
- `shaders/gemm/sgemm_conv_tiled{64,128}.comp`,
  `shaders/gemm/gemm_coop_f16_tiled64.comp`, `…_bn128b.comp`,
  `shaders/elementwise/transpose.comp`, `shaders/pixelshuffle/pixelshuffle.comp`
  — kernel shapes/padding analyzed above.
- Live `vulkaninfo` on this machine (RX 7600, driver 26.11.2): queue
  families (8+8+1…), `maxComputeSharedMemorySize=32768`,
  `maxPushConstantsSize=256`, subgroup 32–64, coop-matrix features.

Web:

- AMD RX 7600 product page — 32 MB Infinity Cache, 477 GB/s effective,
  43.5 TFLOPS FP16 matrix peaks: https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7600.html
- RDNA3 ISA reference (web rendition): https://docs.amd.com/api/khub/documents/UkT_UPQL21KfKAMUBFnZTw/content
- AMD FP16 GEMM blog: https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html
- ROCm Optimization Guide, RDNA3 WMMA builtins + throughput (32-cycle
  WMMA) + LDS bank analysis + HIP GEMM patterns:
  https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna3-dense-wmma-builtins.html
- GPUOpen WMMA blog (512 FLOP/clk/CU, w32/w64 fragments):
  https://gpuopen.com/learn/wmma_on_rdna3/ · Occupancy Explained:
  https://gpuopen.com/learn/occupancy-explained/ · RDNA Performance Guide:
  https://gpuopen.com/learn/rdna-performance-guide/
- Chips&Cheese, Microbenchmarking RDNA3 (VOPD behavior, cache sizes/latencies,
  packed-FP16 vs dual-issue): https://chipsandcheese.com/p/microbenchmarking-amds-rdna-3-graphics-architecture
- LLVM AMDGPU (VGPR file 1024 vs 1536 per target, VOPD bank/parity rules):
  https://github.com/llvm/llvm-project (AMDGPUBaseInfo.h, GCNCreateVOPD.cpp)
- AMD ROCm GPU specifications table (gfx1102: L2 2 MiB, IC 32 MiB, VGPR
  file 512 KiB/WGP): https://rocmdocs.amd.com/en/develop/reference/gpu-specs.html
- CK-Tile LDS bank conflicts (ds_read_b128 phasing, XOR preshuffle):
  https://rocm.docs.amd.com/projects/composable_kernel/en/develop/conceptual/ck_tile/hardware/lds_bank_conflicts.html
- rocprofiler-compute RDNA peak rates (VOPD/packed ceilings per CU):
  https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/conceptual/rdna/system-speed-of-light.html
- Navi 33 cache/MALL details: https://www.coelacanth-dream.com/posts/2023/02/09/rdna_3-mem_ch-mall_size/
  and Tom's Hardware RDNA3 deep dive (32 MB IC on RX 7600).
- Measured VALU-vs-WMMA ratios on Navi 31:
  https://github.com/j0nsh1n/rdna3-fp8/blob/main/measurements/shader-throughput.md
- AMDVLK 32 KB LDS report-vs-reality discussion (GPUOpen forum, Mar 2025):
  community thread on >32 KB behavior up to the 64 KB ISA cap.
