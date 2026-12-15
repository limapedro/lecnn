# LeCNN Code Audit — Performance & Robustness Limits

**Scope:** `src/core/executor.c`, `src/backend/vulkan/vk_backend.c` (~1,400 lines),
`src/ops/cpu_ops.c`, `src/training/training.c`, `src/core/{model,tensor,graph}.c`,
`shaders/`, `tools/lecnn_convert.py`, `tests/test_correctness.c`. RX 7600 (RDNA3,
subgroupSize=64 reported, `force_wave32_ok=1`, coop-matrix + shaderFloat16 present —
verified by probe, §3).
**Method:** source inspection with file:line citations; one live profile run
(ResNet-18, §3.3). No code modified.

## Executive summary — top 5 issues by impact

| # | Issue | Evidence | Severity / Effort |
|--:|---|---|---|
| 1 | **Per-dispatch host cost + global barrier per dispatch.** Every `vk_dispatch_*` allocates a fresh descriptor set, updates it, records a full-device `vkCmdPipelineBarrier`, binds pipeline+set, pushes constants. Measured warm host recording ≈0.58 ms for ResNet-18 (~66 dispatch/copy ops ≈ 9 µs each); this is pure GPU idle time and dominates small graphs/kernels. | `vk_backend.c:641-668`, barrier `:541-549`, also per copy `:601` | **High** / M–L |
| 2 | **Silent CPU fallbacks inside Vulkan execute.** FP16/INT4/INT8 convs that miss the fast-path eligibility matrix download the activation, run a scalar CPU conv, re-upload — mid-batch, with a synchronous submit per fallback. Only visible with `LECNN_PROFILE`. Users get CPU speed with no error. | `executor.c:381-399, 438-457, 486-504` | **High** / M |
| 3 | **VRAM retention & quarantine blow up at 720p+.** Exact-fit cache retains every ≤256 MB size forever; sub-allocator chunks released mid-batch are quarantined (unreusable) until the batch fence sweeps; 256 MB block granularity. A 64-ch F32 720p activation is 236 MB; an RRDB concat tensor (320 ch) is ≈1.18 GB. Peak = live + quarantined + retained. | `vk_backend.c:251-252, 318, 336-347, 501` | **High** / M |
| 4 | **Error paths leak batch state.** Dozens of `return LECNN_ERR_*` inside the Vulkan node loop exit without `vk_batch_end`, scratch/buffer cleanup, or liveness release. The next execute then fails at `vk_batch_begin` (`batching` still set) — one bad node poisons the context. | `executor.c:259-292, 338, 524`; `vk_backend.c:480` | **High** / S–M |
| 5 | **Training backward covers 7 of 30 ops; the rest silently produce zero grads.** Reverse traversal handles only CONV2D/RELU/LEAKY/CLAMP/PIXELSHUFFLE/ADD/MUL/CONCAT. Pools, all zoo activations, LN/affine, resize, transpose, linear, sub/div, softmax, GAP… fall through with no input/param grad. `ADD`/`MUL` backward also assume identical shapes (no broadcast). | `training.c:346-447` | **High** (training) / L |

Honourable mentions: raw-struct v5 serialization with no load-time validation
(`model.c:28,65`); batch=1 gating on every GEMM/coop fast path
(`executor.c:325,341,430,478`); several dead pipelines/shaders still compiled and
created per context (`vk_backend.c:723-727, 1256, 1281`).

---

## 1. Executor overheads (`src/core/executor.c`, 1,017 lines)

### 1.1 Re-inference on every execute
- Full shape-inference sweep over all nodes at every `graph_execute_impl`:
  `executor.c:227-243` calling `infer()` (`:56-164`, a 30-case switch).
  Warm ResNet-18 cost measured 0.009–0.022 ms (`[prof] infer+begin`, §3.3) —
  small for 49 nodes, but it is pure repeat work: shapes only change when the
  input slot is resized. No shape caching/invalidation flag exists.
- Side effect: `infer` on the Vulkan path calls `lecnn_tensor_resize_nodata`,
  which **frees host data and zeroes shape** for every output slot
  (`tensor.c:44-54`) — then the node loop *again* frees it
  (`executor.c:272-277`, redundant `free(out->data)` per node).

### 1.2 O(nodes) liveness scan per node → O(N²)
- `last_use()` (`executor.c:209-216`) rescans **all** nodes × inputs.
  Called for every input of every node (`:851` Vulkan, `:1010` CPU).
  Cost is O(N²·inputs): trivial at N=49 (~2.4k iterations), but ESRGAN-style
  graphs (hundreds of nodes, `model.c:198-232` RRDB builder × blocks) pay
  quadratically, every execute. A precomputed last-use table is a few lines.
  Severity **Med** / Effort **S**.

### 1.3 Per-node host churn
- `getenv("LECNN_DEBUG")` evaluated **per node** (`executor.c:268`) plus a
  shape-print; `LECNN_PROFILE` is cached in a function-static (`:248-249`),
  `LECNN_DEBUG` is not.
- Host `free`/recompute of `size_bytes` per node (`:272-277`).
- Output/input host buffers: `calloc` at `:869` (every slot, save-acts path),
  `:874` (output, every execute), `:388/443/490` (fallback temps).
  `lecnn_tensor_create` uses `calloc` (zero-fill) then overwrites
  (`tensor.c:27`; `tensor_to_f32` `executor.c:183-197` allocates + zero-fills
  via `tensor_create`, then copies/converts over it).
- Save-acts (training forward) downloads **every** non-weight slot to freshly
  calloc'd host memory (`executor.c:864-871`) — O(total activation bytes)
  PCIe + host RAM per step, no reuse across steps.

### 1.4 Upload-if-stale is inconsistent
- Weights: `upload_weight` (`executor.c:168-179`) correctly checks
  `device_version == version` and size.
- **Graph input is re-uploaded unconditionally every execute** (`:262`),
  staging-ring `memcpy` + `vkCmdCopyBuffer` (`vk_backend.c:587-593`) even if
  unchanged since last execute.
- Binary-op second operand: uploaded only if `device_buffer == NULL`,
  **version never checked** (`executor.c:548-554`) → stale data after host
  edits/`mark_dirty`. CONCAT is worse: it *requires* a pre-existing device
  buffer and errors mid-graph otherwise (`:595-596`).
- INT4 packed weights + scales: cached by presence only (`:406-428`,
  `if (!wpbuf)`), ignoring `version` → stale after any host-side requantize
  (the trainer's repack path, `training.c:304-308`, only fixes plain
  `upload_weight` slots).

### 1.5 Dtype-normalization scatter (FP16 tax)
Conv is the only op with a designed dtype story (`executor.c:300-399`:
activations converted to weight dtype via scratch buffers `:304-312`, F32
scratch output + convert-back `:313-317, 841-843`).
Every other op **duplicates** the same pattern inline — acquire F32 scratch
in, convert, run F32 kernel, convert back, release ×2:

| Op | Location |
|---|---|
| ADD/MUL/SUB/DIV (+bcast) | `executor.c:558-590` (up to 3 extra dispatches) |
| Activations (sigmoid…softplus) | `:614-628` |
| Pool/GAP | `:634-661` |
| Softmax-ch | `:667-682` |
| Channel-affine | `:692-707` |
| LayerNorm-ch | `:717-732` |
| Resize | `:739-755` |
| Linear | `:799-814` |
| Transpose | `:822-836` |
| Channel-shuffle | `:770-779` |

An FP16 elementwise node therefore costs **3 dispatches + 2 scratch
acquire/release cycles + 2 full activation round-trips through F32 buffers**
instead of 1 dispatch. Buffer acquire itself is a linear scan of the whole
allocation list (`vk_backend.c:251-252`). Severity **High for FP16 graphs** /
Effort **M** (native-F16 elementwise kernels already exist for conv; the
ew4/act shaders are F32).

### 1.6 Other executor notes
- `prof` sampled with a function-`static` (`:248`) — shared across contexts,
  cannot be toggled at runtime.
- CPU reference path (`:884-1016`) re-does the same `last_use` scans and,
  for quantised/FP16 conv, allocates 3 temp tensors per node (`:893-941`).
  `cpu_ops.c` is scalar, single-threaded, no blocking — it is a correctness
  oracle only, but it is also the silent fallback target (§5.1).

---

## 2. Buffer pool & sub-allocator (`vk_backend.c:136-366`)

### 2.1 Two tiers
- **Dedicated exact-fit tier:** `vk_buffer_acquire` first scans `c->all` for a
  free buffer with `size == bytes` exactly (`vk_backend.c:251-252`) — O(cache)
  per acquire, and reuse requires byte-exact size matches, so distinct
  activation sizes each pin their own buffer forever (≤256 MB;
  comment `:302-305` admits "retains every distinct activation size forever").
- **Sub-allocator tier:** allocations ≤64 MB carve 256 MB blocks
  (first-fit over blocks × free chunks, 255 B alignment) (`:253-271`);
  free chunks are malloc'd/coalesced nodes (`:184-202`).

### 2.2 Retire/quarantine timing
- `vk_buffer_release` during batching (or with pending batches) does **not**
  return memory: suballoc chunks become `retired=2` quarantine, >256 MB
  dedicated become `retired=1` destroy-pending (`:317-325`).
- Sweep happens only at `pending_wait_oldest` (`:448`), full reap at
  `pending_reap(full)` (`:463-469`), i.e. effectively at `vk_batch_end`
  (`:531`). **Within one batch, freed chunks are unreusable** — acquisition
  must carve new blocks. Since a whole execute is normally one batch
  (flush only every 32 uploads, `:582`), peak VRAM ≈ live set + everything
  freed earlier in the same execute.
- ≤256 MB dedicated buffers are the exception: marked `in_use=0` immediately
  (`:327-329`), reusable sight-unseen under a queue-order argument.
- Cross-execute retention: exact-fit cache + suballoc blocks persist for the
  lifetime of the context. Only full reaps trim fully-free blocks
  (`pool_trim_blocks`, `:225-241`) and >256 MB free dedicated buffers
  (`:211-219, 468`). Partially-free 256 MB blocks are never returned.
  Weights persist via `device_buffer` on slots (`executor.c:168-179`).

### 2.3 OOM recovery (tiered, reasonable)
`vk_buffer_acquire` failure path (`vk_backend.c:273-300`): trim fully-free
blocks (no GPU wait) → trim idle large buffers → wait oldest pending batch
only, retry → last resort full drain (`vk_batch_end`/`pending_wait_all`) →
retry dedicated, then suballoc block. This is well-structured; the risk is
not recovery logic but that quarantine (§2.2) makes OOM likely in the first
place. Async depth is deliberately 1 (`:501`: "deeper pipelines pin too much
VRAM at 720p"), so recovery waits are frequent under pressure.

### 2.4 VRAM footprint estimate at 720p
1280×720 = 921,600 px.

| Tensor | F32 | F16 |
|---|--:|--:|
| 64 ch | 236 MB (dedicated tier, cached forever) | 118 MB |
| 128 ch | 472 MB (>256 MB → destroyed/recreated per batch cycle) | 236 MB |
| 320 ch (RRDB concat before conv5, `model.c:165-184`) | 1.18 GB | 590 MB |

An ESRGAN/RRDB forward at 720p with 64 base channels holds, simultaneously:
several 236 MB-class intermediates + growing concat tensors (up to ~1.2 GB)
+ quarantined chunks from earlier nodes in the same batch + retained
exact-fit cache from previous executes (different input size ⇒ different
sizes ⇒ *additional* pinned buffers) + weights. On an 8 GB RX 7600 this is
the difference between fitting and the §2.3 drain loop. The code comments
acknowledge the failure mode (`vk_backend.c:302-305, 501`) but the mitigations
(retire >256 MB, depth-1 pipeline) trade allocation churn for footprint.
Severity **High** / Effort **M** (liveness-planned arena would fix quarantine;
needs the §1.2 precompute anyway).

---

## 3. Dispatch path cost (`vk_backend.c:541-675`)

### 3.1 Per-dispatch sequence
`dispatch()` (`:641-675`), used by every kernel:
1. `vkAllocateDescriptorSets` — **fresh set per dispatch** (`:650`);
   pool is 8192 sets (`:1221`), reset only at batch begin when queue idle
   (`:485-486`) or full reap (`:465`).
2. `vkUpdateDescriptorSets` for up to 5 bindings (`:662`).
3. **`batch_barrier(cmd)` — unconditional global memory barrier** before every
   dispatch in batching mode (`:664`): all compute+transfer stages →
   compute+transfer, `SHADER_READ|WRITE` both sides (`:541-549`).
   `vk_copy_region` barriers too (`:601`), so CONCAT = 2 barriers
   (`executor.c:601-604`), distinct-slot RELU = copy(barrier)+dispatch(barrier).
4. `vkCmdBindPipeline` + `vkCmdBindDescriptorSets` + `vkCmdPushConstants` +
   `vkCmdDispatch` (`:665-668`). No state caching: pipeline rebind even when
   the previous dispatch used the same pipeline.
5. Non-batched mode: `submit_wait` (`vkQueueWaitIdle`) **plus**
   `pending_wait_all(1)` full reap per dispatch (`:670-674`).

The global barrier per dispatch serialises stages that a per-buffer/access-scoped
barrier would allow to overlap, and is recorded even between independent kernels.

### 3.2 Upload path
32 uploads per batch trigger `batch_flush_async` (`:582-585` →
`submit_current_batch`, which waits the oldest pending batch first `:501-504`).
Staging is a 64-slot ring of permanently-mapped buffers (`:98-101, 552-579`),
each grown to the largest upload it has seen and never shrunk; hazard waits
when the ring wraps (`:557-559`). Every upload is host `memcpy` + copy cmd
(`:589-592`). First execute of a 20-conv model uploads input + 20 weights +
biases ≈ 40+ uploads ⇒ multiple forced flushes+waits.

### 3.3 Measured: ResNet-18 profile (this machine)
Command: `VK_ICD_FILENAMES=<AMDVLK> LECNN_PROFILE=1 build\Release\lecnn_run.exe
benchmarks\tmp_bench\resnet18.lecnn 1 3 224 224 3`.
Device probe: `subgroupSize=64, shaderFloat16=1, cooperative_matrix=1,
subgroup_size_control=1 (min 32)`.

Model parsed from file header: **49 nodes** = 20×CONV2D, 17×RELU, 8×ADD,
1×MAXPOOL, 1×GAP, 1×RESHAPE, 1×LINEAR. With separate RELU output slots
(`executor.c:529-531` copy-then-dispatch), warm dispatch/copy count ≈
20 + 17×2 + 8 + 1 + 1 + 1(reshaped copy) + 1 ≈ **66 recorded ops** (F32 model:
no dtype-convert dispatches; weights cached after iter 1).

| iter | infer+begin | record nodes | batch_end (submit+wait) | gpu (timestamps) | download |
|---|--:|--:|--:|--:|--:|
| 1 (warmup) | 0.201 ms | 28.917 ms | 19.315 ms | 19.002 ms | 0.518 ms |
| 2 | 0.022 ms | 0.568 ms | 9.707 ms | 9.544 ms | 0.117 ms |
| 3 | 0.009 ms | 0.580 ms | 9.603 ms | 9.402 ms | 0.161 ms |
| 4 | 0.015 ms | 0.592 ms | 9.760 ms | 9.437 ms | 0.154 ms |

Reported: `wall=10.452 ms gpu=9.461 ms` ⇒ **host-side ≈ 1.0 ms ≈ 9.5 %** of
wall (record 0.58 + download ~0.15 + infer/submit gaps), GPU idle during
recording. Per-op host cost ≈ 0.58 ms / 66 ≈ **9 µs/dispatch** (descriptor
alloc+update, barrier record, 3 binds, executor bookkeeping). For ResNet-18
that is acceptable; for small kernels (late-layer 7×7 convs, elementwise on
small tensors, training's non-batched dispatches §3.1.5) host time exceeds
kernel time. First-iteration record (28.9 ms) shows cold-start cost of
buffer/block/staging allocation inside the record loop — buffer creation is
on the recording path, not preallocated.

Note the async pipeline rarely overlaps: depth is 1 (`vk_backend.c:501`), and
`vk_batch_end` does `pending_wait_all` (`:531`), so recording of execute *k*
cannot overlap GPU work of execute *k−1* except across mid-execute flushes.

Severity **High** / Effort **M–L** (descriptor-set cache keyed by buffer
tuple, barrier only on actual hazard, pipeline-bind caching are incremental).

---

## 4. Kernel inventory

Selection happens in `executor.c` (conv, `:301-525`) → `vk_dispatch_*`
(`vk_backend.c:704-1081`). RX 7600 relevant facts: `subgroup_size=64`,
`force_wave32_ok=1` (requiredSubgroupSize=32 pipelines created).

### 4.1 CONV2D paths by weight dtype

| Path | Guard (executor / backend) | Kernel(s) | Notes |
|---|---|---|---|
| FP32 SGEMM implicit GEMM tiled128 | grp1, s1, n=1, cout%128, HW%64, Ktot%16 (`vk:712-722`) | `sgemm_conv_tiled128.comp` | First choice when eligible |
| FP32 SGEMM tiled64 | same, cout%64 (`vk:719-721`) | `sgemm_conv_tiled64.comp` | |
| FP32 direct (OCB×4) | fallback (`vk:730-733`) | `conv.comp` | `ocb=4` iff grp1∧cout%4 |
| FP32 dilated direct | dil>1 (`vk:736-748`) | `conv_dil.comp` | |
| FP32 shared-mem tiled | — | `conv_tiled.comp` | **DISABLED** — corrupts outputs at partial edge workgroups (wout%16≠0, oc-groups≥1) on AMDVLK (`vk:723-727`). Pipeline still created (`:1243`), never dispatched. |
| FP16 1×1 coop-matrix GEMM | dil1, 1×1, s1, p0, grp≤1, n=1, M/HW/K %16 (`executor:322-326`); bias+separate bias_add+relu dispatches (`:334-335`) | `gemm_coop_f16*.comp` 6 variants selected `vk:916-933`: w32-tiled (preferred w/ force_wave32), tile128, bn128b, tiled64, tiled, plain-16 | No-bias eligible case **errors** (`executor:338`) |
| FP16 implicit GEMM fused | dil1 s1 grp≤1 n=1 bias; cout%64 HW%64 K%16 (`vk:788-804`) | `gemm_conv_f16_w32` / `gemm_conv_f16_tiled64` | UNSUPPORTED falls through (`executor:351-353`) |
| FP16 tiled direct | dil1 s1 grp≤1 bias, k≤5, cout%4 (`executor:356-357`; `vk:753`) | `conv_tiled_f16.comp` | UNSUPPORTED (no shaderFloat16) falls through |
| FP16 direct | dil1 + bias (`executor:370-380`) | `conv_f16_direct.comp` | Odd shapes (cout=3 tail) |
| FP16 → CPU fallback | everything else | `lecnn_cpu_conv2d_dil` | §5.1 |
| INT4 direct | else-branch (`executor:459-462`) | `conv_int4.comp` | needs scales+bias (`:402`) |
| INT4 implicit GEMM fused | I8 act, 1≤k, s1, grp≤1, n=1 (`executor:429-437`; `vk:865-886`) | `gemm_int4_conv_w32` / `gemm_int4_conv_tiled64` | |
| INT4 → CPU fallback | I8 act **or** k>1 missed GEMM, or dilated (`executor:438-457`) | CPU dequant conv | Note: condition also catches k>1 non-GEMM shapes |
| INT8 implicit GEMM fused | I8 act, s1, grp≤1, n=1 (`executor:477-485`; `vk:887-908`) | `gemm_int8_conv_w32` / `gemm_int8_conv_tiled64` | w64 requires subgroup 64 |
| INT8 → CPU fallback | **all** non-GEMM cases (`executor:486-504`) | CPU | No GPU direct INT8 conv wired in executor |
| INT8 non-fused GEMM→i32 | — | `vk_dispatch_conv_gemm_int8` (`vk:851-864`) | **Dead API**: no caller in executor/training (only fused variant used) |

### 4.2 Other ops
One shader per op, all funnelled through `dispatch()` (§3.1): relu/add/mul/
clamp/sub/div first try fused `elementwise4.comp` (4-wide, `vk:941-945, 959-1003`),
falling back to single-op shaders only when `count%4 != 0`; `act.comp` similarly
behind ew4 modes 10–17 (`:1031-1038`). Pool, GAP, softmax-ch, channel-affine,
resize, transpose, linear, layernorm-ch, pixelshuffle,
channel-shuffle: single dedicated dispatch each (`vk:934-1081`). CONCAT and
SLICE_CH have **no dispatch**: executor issues per-batch `vk_copy_region`
(`executor.c:600-605, 762-766`); SLICE_CH via raw copies also handles any dtype.

### 4.3 Dead / fallback-only pipelines (still compiled + created per context)
Created in `vk_create_ctx` (`vk:1242-1302`), ~50 pipelines per context:

| Pipeline | Status |
|---|---|
| `pipe_conv_tiled` | Disabled, never dispatched (`vk:723-727, 1243`) |
| `pipe_gemm_coop_k128` | Created (`:1256`), never selected in `vk:916-933` |
| `pipe_gemm_int4` (coop INT4 tiled64 shader) | Created (`:1281`), no dispatcher references it |
| `pipe_slice_ch` + `vk_dispatch_slice_ch` (`:1019-1024`) | Executor uses copy regions instead |
| `vk_dispatch_dequant_i32` (`:910-915`) + `pipe_dequant` | No caller; fused GEMM epilogues bypass it |
| `pipe_relu/add/mul/clamp/sub/div/act` single shaders | Fallback only when count%4≠0 (ew4 path `:959-1038`) |
| `pipe_gemm_coop` (plain 16×16) | Last-resort in selection chain (`vk:932`) |

Cost: 51 shaders compiled at build (`CMakeLists.txt:39-90`), ~50
`vkCreateComputePipelines` per context creation with an **empty, never-persisted
pipeline cache** (`vk:1240-1241`) — every process pays full shader compile.
Severity **Med** / Effort **S** (delete or lazy-create).

---

## 5. Correctness & robustness risks

### 5.1 Silent fallbacks inside Vulkan execute (correctness-preserving, perf-toxic)
Three near-identical blocks: download activation to host (`vk_download`,
which itself ends the batch, `vk:607-609`), `tensor_to_f32` both operands,
scalar `lecnn_cpu_conv2d_dil`, upload result:
FP16 `executor.c:385-398`, INT4 `:440-456`, INT8 `:487-503`.
No status/signal to caller; only an `LECNN_PROFILE` stderr line for FP16
(`:382-384`). Effects: batch broken mid-graph, subsequent nodes re-record into
a new batch; this node's `vk_upload` runs non-batched ⇒ synchronous
submit+wait (`vk:593-594`). A model can be 10–100× slower than expected with
no diagnostic. Severity **High** / Effort **S** (return a distinct status or
surface a fallback counter on the context).

### 5.2 Mid-graph hard errors
- Eligible FP16 1×1 coop conv **without bias** → `ERR_INVALID_ARGUMENT`
  (`executor.c:338`); FP32 conv without bias → same (`:513`, dead `zero_buf`
  code). Models must always carry a bias slot (converter synthesises zero
  bias, `lecnn_convert.py:216-218, 387`) — an API-built graph without one fails
  *after* batch begin and input upload.
- INT4/INT8 conv without per-channel scales or bias → error (`:402, 466`).
- CONCAT with un-uploaded second operand or dtype mismatch → `ERR_BACKEND` (`:596`).
- Buffer-acquire failure (OOM) mid-node → `ERR_BACKEND` (`:284, 292, 306…`).
- All of the above return **without ending the batch or releasing scratch**
  (§ExecSummary #4): `batching` stays 1, so the next execute fails at
  `vk_batch_begin` (`vk_backend.c:480`). Recovery requires destroying the context.
- `infer` failures (bad shapes, unsupported op) are caught pre-batch
  (`executor.c:227-243`) — the one clean path, but only when `LECNN_DEBUG`
  logging is also paid per node.

### 5.3 Format v5 (`model.c`, `lecnn_convert.py:731-745`)
- **Raw struct serialization:** nodes written/read as `fwrite(n, sizeof(*n))`
  (`model.c:28, 65`); converter packs `"<13i2f4i"` = 76 B explicitly assuming
  "no padding since every field is 4-byte aligned" (`lecnn_convert.py:14-17`).
  Any compiler/ABI/packing change silently corrupts interop. Header/slot
  fields are native-endian `fwrite`s (`model.c:13-24`) — little-endian x86
  assumed, unstated in the loader.
- **No load validation:** version must equal 5 (`model.c:38`) but slot/node
  counts have no sanity bound (`:40-42`); dtype/dims/flags taken unchecked
  (`:47`) — `dims > 4` would overrun `shape[4]`/`strides[4]` in
  `lecnn_tensor_recompute_strides` (`tensor.c:3-10`, loop over `dims`);
  `bytes` is trusted as payload size without cross-check vs shape×dtype
  (`:51-55`); `nsc` unbounded despite `LECNN_MAX_SCALES=4096` (`tensor.h:43`;
  `model.c:56-62`); node slot indices unchecked (`graph.c:36-46` is a plain
  append) — a corrupt file yields wild slot reads at execute (`executor.c:57-58`).
- Version is all-or-nothing: no migration path (only `version==5` accepted).
- Converter writes `nsc=0` always (`lecnn_convert.py:742`): quantised (INT4/INT8)
  models cannot be produced by the converter at all — only FP32, and several
  gaps: asymmetric padding rejected (`:379-380, 442-443`), Softmax only axis=1
  (`:493-494`), Resize only spatial/nearest-linear (`:611-631`), Slice only
  channel axis step1 (`:301-302`), Concat only axis=1 (`:562-563`),
  Transpose only 4D (`:643-644`), Gemm α/β≠1/transA rejected (`:669-672`),
  MatMul only 2D weights (`:712-721`), ConvTranspose only k=stride pad0
  (`:350-353`). Anything else raises and produces **no output file**.
- `lecnn_tensor_resize` (host path) computes `size_bytes` **without** the
  I4/FP4 packing special-case that `create`/`resize_nodata` have
  (`tensor.c:40` vs `:25-26, 52-53`) — CPU-path I4 tensors get 2× size.

### 5.4 Batch=1 and dims≤4 assumptions
- GPU fast paths gated on `shape[0]==1`: coop GEMM `executor.c:325`, implicit
  FP16 `:341`, INT4 GEMM `:430`, INT8 GEMM `:478`, SGEMM `vk_backend.c:712`,
  GPU backward `training.c:179`. With N>1: FP16 still has tiled/direct,
  INT4 has direct, **INT8 always falls to CPU** (§4.1), FP32 uses direct conv.
  No test exercises N>1 on these paths (§7).
- `LECNN_MAX_DIMS=4` (`tensor.h:42`); graph entry requires `dims==4`
  (`executor.c:225`) — a 2-D-input model (plain MLP) cannot be a graph input
  even though LINEAR accepts 2-D internally (`:150`). Most ops require
  `dims==4` explicitly (`:94,100,116,121,133,155`; `cpu_ops.c:4,148,313`).
  5-D patterns (channel-shuffle in ShuffleNetV2) are special-cased in the
  converter (`lecnn_convert.py:587-605`) rather than represented.
- `g_set_layout` is a **global** (`vk_backend.c:676, 1234`): a second Vulkan
  context overwrites it and destroying either context nulls it (`:1378`) —
  concurrent contexts are broken by construction. Severity **Med**.
- `lecnn_graph_destroy` never releases device buffers (documented hazard,
  `graph.c:10-14`): destroying a graph before its context leaks GPU memory
  until context death; destroying context first leaves dangling
  `device_buffer` pointers in slots.

---

## 6. Training path (`src/training/training.c`)

### Implemented
- CPU scalar backward: conv2d gradcheck-verified (`training.c:25-59`),
  pixelshuffle inverse (`:10-24`), relu (`:7-9`). Losses: MSE/L1/Charbonnier/
  RaGAN (`:60-127`), AdamW CPU (`:66-86`), FP32-master mixed precision for
  F16/F32 weights (`:252-309`).
- Graph trainer reverse traversal (`:335-449`) for: **CONV2D, RELU,
  LEAKY_RELU, CLAMP, PIXELSHUFFLE, ADD, MUL, CONCAT** — 8 of 30 ops.
- GPU FP16 conv backward (`:170-242`): gradW GEMM + bias-reduce + gradX GEMM +
  col2im (`vk_backend.c:805-839`), gated on F16 in/out, stride1, grp≤1, n=1,
  device buffers present, cout/Ktot/HWout %64 (`training.c:178-185`) — else
  silent CPU fallback to the scalar kernel. Even on the GPU path, gout is
  packed on host (`:188-194`), and gw/gb/gx are downloaded to host mallocs and
  accumulated in scalar loops (`:206-232`); every dispatch is **non-batched**
  ⇒ submit+`vkQueueWaitIdle` per dispatch (`vk_backend.c:670-674`).
- Per-step cost: all master weights repacked to host slots + `mark_dirty`
  every accumulate (`training.c:300-309`) ⇒ full weight re-upload each forward;
  per-node `slot_as_f32` temp allocations (`:141-155`) and malloc'd grad
  temps (`:359, 392, 399, 423-424`).

### Missing / broken
- **22 ops have no backward at all** — they fall through the switch silently
  (`training.c:346-447`), so inputs above them receive **zero grad** (no error):
  MAXPOOL/AVGPOOL/GAP, SIGMOID/SILU/GELU/MISH/TANH/HARDSWISH/ERF/SOFTPLUS,
  SOFTMAX_CH, CHANNEL_AFFINE, LAYERNORM_CH, RESIZE, RESHAPE, LINEAR (no weight
  or input grad!), TRANSPOSE, SLICE_CH, CHANNEL_SHUFFLE, SUB, DIV.
  Any zoo model (the converter's target) is therefore untrainable beyond the
  first such node — gradients simply vanish.
- ADD backward copies `go` to both inputs assuming equal shapes (`:414-417`);
  MUL backward indexes B by `gon` (`:425`) — broadcast graphs (supported in
  forward, `executor.c:76-91`) corrupt/misread in backward.
- CONCAT backward assumes axis=1 layout via plane sizes (`training.c:432-445`) —
  consistent with forward, but silently wrong if shapes drift.
- Trainer construction **rejects the whole graph** if any weight slot is
  I4/I8 (`training.c:267`), and `slot_as_f32` returns NULL for I4/U8/FP8/FP4
  (`:153`) ⇒ -1 loss mid-training.
- CPU conv backward is a naive 7-deep scalar loop (`:36-57`) — no im2col/GEMM;
  it is the fallback for every non-F16/odd-shape case.

Severity **High** for any training beyond ESPCN-shaped graphs / Effort **L**
(per-op backward for 22 ops, most trivially derivable from the CPU forward ops).

---

## 7. Build & dev friction

### 7.1 Shader embedding (3-place manual sync)
Adding a shader requires touching: `CMakeLists.txt:39-90` (`SHADER_DEFS`
list, 51 entries), `#include "*_comp_spv.h"` block (`vk_backend.c:5-55`), and a
`make_pipeline` call (`:1242-1302`). Compilation: glslc else glslangValidator
else **silently build CPU-only** (warning only, `CMakeLists.txt:33-36`);
SPIR-V hex-packed into `uint32_t` headers in the build dir via
`cmake/EmbedSpv.cmake:3-5`. No precompiled SPIR-V is checked in, so a missing
Vulkan SDK makes the Vulkan backend vanish without a build failure.
`VkPipelineCache` is created empty and never loaded/saved (`vk_backend.c:1240-1241`)
— ~50 pipeline creations (incl. driver shader compile) on **every** context
creation, which is also why first-execute record time spikes (§3.3).
Severity **Med** / Effort **M** (generate lists from directory glob; cache file).

### 7.2 Test coverage (`tests/test_correctness.c`, 1,411 lines, single binary)
One `ctest` entry (`CMakeLists.txt:139-142`); ~28 numbered sections, CPU-vs-Vulkan
max-diff checks with per-class tolerances. Vulkan-absent passes print `SKIP`
and **do not fail** (e.g. `:51-53`) — CI without a GPU is green while testing
nothing GPU-side.

Covered well: ESPCN/depthwise/residual/ESRGAN forwards, INT4 & INT8 & FP16-conv
paths (§11–16, 25), SGEMM128 (`:1079-1108`), zoo chain in one graph
(`:1109-1187`), dilated conv, shuffle/slice/LN/softplus (`:1312-1359`), GAP+v5
round-trip (`:1360-1406`), training smoke tests (ESPCN CPU, FP16 mixed, RaGAN,
GPU-backward one-step agreement `:948-1012`), partial-tile FP32 regression
(`:1238-1273`).

Gaps:
- **Batch N>1** on any conv path (only GAP uses N=2, `:1366`); GEMM/coop
  variants at N>1, and their CPU fallbacks, untested.
- **FP16 non-conv ops**: zoo chain is F32-only — the executor's F16 scratch
  convert blocks for act/pool/softmax/affine/LN/resize/linear/transpose
  (§1.5) have no test.
- SGEMM **64** (only 128 tested), coop tile128/bn128/k128/plain variants
  (tests use 64-ch shapes that select w32 paths), INT4 direct (non-GEMM) path,
  INT8 with stride≠1 / k≠3 / grouped, FP16 conv with stride2/dilation/grouped,
  no-bias conv (error path), FP16 CPU-fallback shapes (cout=3 is mentioned in
  a comment `executor.c:369` but no test forces the fallback).
- Odd/partial shapes for GEMM-family kernels (guards are `%64/%16`; a shape
  just below a guard exercises fallback — only FP32 direct is regression-tested).
- Backward: gradcheck only for conv weights + pixelshuffle inverse; no
  backward test for relu/clamp/add/mul/concat graph paths, none for the 22
  missing ops (they would fail — §6), no broadcast backward test.
- Robustness: no corrupt/truncated model load tests, no OOM injection, no
  multi-context test (would catch §5.4 global), no error-path tests
  (mid-graph failures, §5.2), no CPU-fallback-in-Vulkan detection test.
- No performance regression gate: timings print but never assert.

### 7.3 Other friction
- `LECNN_DEBUG`/`LECNN_PROFILE` env-string checks scattered in hot loops
  (`executor.c:231, 248-249, 268, 382`); profile output goes to stderr
  unformatted, node-level entries only for >20 ms nodes (`:840`).
- Benchmark corpus under `benchmarks/tmp_bench/` is generated artefacts
  (`.lecnn`/`.onnx` pairs) with no script-checked provenance in-repo beyond
  `bench_models.py`; reproduced profile above used the checked-in file.
- Diagnostics: `fprintf(stderr,…)` from the Vulkan layer on routine paths
  (subgroup query `vk_backend.c:1121-1122, 1150-1154` on every context create).

---

## Appendix — evidence index

| Claim | Primary citation |
|---|---|
| Per-dispatch descriptor alloc + global barrier | `vk_backend.c:541-549, 641-668` |
| Tiled FP32 kernel disabled (AMDVLK corruption) | `vk_backend.c:723-727` |
| CPU fallback (×3) in Vulkan execute | `executor.c:381-399, 438-457, 486-504` |
| Quarantine-until-fence; exact-fit retention | `vk_backend.c:251-252, 315-329, 336-347` |
| Depth-1 async pipeline (720p VRAM comment) | `vk_backend.c:501` |
| O(N²) liveness | `executor.c:209-216, 851` |
| Batch=1 fast-path gates | `executor.c:325, 341, 430, 478`; `vk_backend.c:712` |
| Backward covers 8/30 ops | `training.c:346-447` |
| Raw-struct v5 + unvalidated load | `model.c:28, 38-67`; `lecnn_convert.py:14-17` |
| ResNet-18: 49 nodes, wall 10.45 ms / gpu 9.46 ms | §3.3 live run; header parse (20 conv/17 relu/8 add/1 pool/1 GAP/1 reshape/1 linear) |
