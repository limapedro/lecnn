# 06 — Vulkan zero-copy, low-overhead dispatch & async execution (AMDVLK / Windows, RX 7600)

**Scope:** techniques for eliminating staging copies, descriptor-set churn,
per-dispatch barriers, and synchronous tails in LeCNN's Vulkan backend.
**HW/driver target:** RX 7600 (Navi 33, RDNA3), AMD proprietary Vulkan ICD on
Windows (AMDVLK lineage). **Method:** source inspection of current
`src/backend/vulkan/vk_backend.c`, prior reports `01_code_audit.md`,
`02_timings.md`, `04_speed_tricks.md` (§7/§9), Vulkan spec/extension docs
(1.1–1.4) and AMD release notes via web search. No code modified, no new
benchmarks run — where a number is driver-specific and unverified on this
machine it is flagged **[probe]**.

**Confidence flags used below:** `[verified]` = confirmed in AMD release
notes / Khronos docs; `[likely]` = strong indirect evidence, probe before
committing; `[uncertain]` = must probe on the target machine, do not design
around it.

---

## 0. Baseline: the profile this report optimises against

| Fact | Evidence |
|---|---|
| Device is created at Vulkan **1.1** (`app.apiVersion = VK_API_VERSION_1_1`), only `VK_KHR_cooperative_matrix` + `VK_EXT_subgroup_size_control` enabled, **one queue**, first COMPUTE-capable queue family wins | `vk_backend.c:1087, 1194-1214, 1096-1108` |
| Every dispatch: fresh descriptor set alloc + update (≤5 writes), unconditional global barrier, bind pipeline + set, push constants, `vkCmdDispatch` | `dispatch()` `vk_backend.c:641-675`; barrier `:541-549` |
| Measured warm host recording ≈ **9 µs/dispatch** (0.58 ms / ~66 ops on ResNet-18); record+download ≈10% of wall there, 13–30% on EfficientNet-B0/DenseNet-121 | `01_code_audit.md` §3.3; `02_timings.md` §2 (record 0.3–2 ms typical, 10–17 ms DenseNet-121) |
| Upload path: host `memcpy` into a 64-slot ring of permanently-mapped **HOST_VISIBLE\|HOST_COHERENT sysmem** staging buffers, then `vkCmdCopyBuffer` staging→DEVICE_LOCAL. In-batch effective H2D ≈ **13.5 GB/s** (far below PCIe 4.0 x8 peak ≈16 GB/s payload, far below VRAM 288 GB/s) | `vk_backend.c:550-595` (type select `:572`); `02_timings.md` §1.1 |
| Download path: `vkCmdCopyBuffer` into dedicated **HOST_VISIBLE\|HOST_CACHED** staging (flush+invalidate around it), then host `memcpy`. Measured ≈ **3.4–4 GB/s** effective at model level | `vk_backend.c:606-640` (type `:623`); `02_timings.md` §4 |
| Wall/GPU median **1.25×** (mean 1.46×) over 26 models; gap correlates with output size (r=0.42), **not** weight size (r=0.00 — weights are version-cached) | `02_timings.md` §4; `executor.c:168-179` |
| Async pipeline depth is effectively **1** batch (`submit_current_batch` waits oldest first), despite 4-slot pending arrays; `vk_batch_end` does `pending_wait_all` | `vk_backend.c:500-533` (depth comment `:501`) |
| Descriptor pool 8192 sets, reset only at idle full-reap; command pool from `begin_cmd` is `ONE_TIME_SUBMIT`, allocated+freed per batch/non-batched op | `vk_backend.c:1218-1222, 367-376, 465, 485-486` |
| Pipeline cache created empty, **never loaded/saved** — ~50 pipelines recompiled per context (cold start 12–101 ms, hidden by warmup-discard in benches) | `vk_backend.c:1240-1241`; `01_code_audit.md` §4.3; `02_timings.md` §4/§5#10 |
| Allocator: exact-fit dedicated cache (≤256 MB retained forever) + 256 MB/≤64 MB sub-alloc blocks, mid-batch releases quarantined until fence sweep → intra-execute peak = live + quarantined + retained; tiered OOM recovery exists | `vk_backend.c:244-347`; `01_code_audit.md` §2 |
| In-repo measurement: reading **uncached/write-combined host-visible memory ≈11 ms/4 MB (~0.36 GB/s)** — the reason HOST_CACHED download staging exists and is "~50× faster to read" | `vk_backend.c:121-122` comment |

Two consequences frame everything below:

1. **Steady-state weight upload is not a problem** (cached). Zero-copy work
   only matters for the per-execute input (small: 0.6–0.8 MB classifiers,
   ~11 MB for 720p×3ch FP32 SR) and per-execute output (up to ~177 MB for
   720p→2880p SR). `04_speed_tricks.md` §9 already sized input zero-copy at
   "negligible" for SR compute-bound cases; §2 below re-derives where it
   *does* matter (1-node/elementwise-shape graphs, streaming).
2. The proven, measured overheads are **host recording (9 µs/dispatch)** and
   **synchronous tails** (batch_end wait + download serialised after GPU).
   Techniques that only move GPU-side copies around (BAR residency, direct
   host SSBOs) fight the wrong enemy unless they also remove a record/submit
   step — several are net-negative on this profile (§1, §2).

### 0.1 Probe first (30 minutes, settles most `[uncertain]` flags)

Before implementing anything in §1–§7, dump on the target machine
(vulkaninfo or a 50-line probe in `vk_create_ctx` behind `LECNN_PROFILE`):

- `deviceName`, `apiVersion`, `driverVersion`, all device extensions →
  presence of `VK_KHR_push_descriptor`, `VK_EXT_descriptor_indexing` /
  1.2 features, `VK_KHR_synchronization2` / 1.3 features,
  `VK_KHR_buffer_device_address`, `VK_EXT_external_memory_host`,
  `VK_EXT_memory_budget`, `VK_KHR_timeline_semaphore`, `VK_EXT_descriptor_buffer`.
- `VkPhysicalDeviceMemoryProperties`: heaps (sizes! — is the BAR heap
  256 MB or full-8 GB ReBAR?), types with flags → which of
  {DEVICE_LOCAL-only, HOST_VISIBLE\|COHERENT sysmem,
  HOST_VISIBLE\|CACHED sysmem, DEVICE_LOCAL\|HOST_VISIBLE\|HOST_COHERENT (BAR),
  DEVICE_LOCAL\|HOST_VISIBLE\|HOST_COHERENT\|HOST_CACHED (ReBAR-visible)} exist.
- `VkPhysicalDeviceQueueFamilyProperties` for **every** family: flags +
  `queueCount` → is there a TRANSFER-only or COMPUTE-only family, and how
  many queues per family? (§5 hinges entirely on this.)
- Limits: `maxMemoryAllocationSize`, `maxMemoryAllocationCount`,
  `minImportedHostPointerAlignment`, `maxPushDescriptors`,
  `nonCoherentAtomSize`, descriptor-indexing limits if 1.2+.

LeCNN currently probes only subgroup/coop/FP16 (`vk_backend.c:1113-1193`);
none of the above is logged today.

---

## 1. Zero-copy input

### 1a. Persistently-mapped staging ring buffer read **directly** by the first kernel

**What.** Skip `vkCmdCopyBuffer` staging→VRAM for the graph input: declare
the staging slot itself an SSBO (add `STORAGE_BUFFER_BIT` to its usage,
`vk_backend.c:566`) and point the first kernel's input descriptor at it
(offset 0). Host `memcpy` (already paid, `:589`) becomes the only transfer.

**When sysmem-over-PCIe is fast enough.** The GPU reads the input over PCIe
from DRAM, at whatever the DMA/coherence path sustains for shader loads
compared with the 13.5 GB/s measured for copy-engine reads of the same
memory (`02_timings.md` §1.1). Two sub-cases matter:

- **First layer only (recommended candidate).** The input is re-read many
  times (a stem conv reads each input element `cout×kh×kw` times
  logically), but the working set is small and L2/Infinity-Cache resident
  after first touch: 224²×3 FP32 = 0.6 MB; even 720p×3 FP32 = 11 MB is
  near the RX 7600's 16 MB Infinity Cache `[likely — verify cache size for
  Navi 33 SKU]`. Subsequent tile loads then hit cache, not PCIe. The copy
  being removed moves each byte **once** at 13.5 GB/s; saving it is worth
  `bytes/13.5 GB/s` minus the first-pass PCIe read cost at shader-load
  bandwidth. For a 0.6 MB classifier input that is ≤45 µs saved (~0.5% of
  ResNet-18 wall); for 11 MB SR input ~0.8 ms saved against ~62–152 ms GPU
  (~1%) — but the *host* also saves one `vkCmdCopyBuffer` record (~1–3 µs,
  negligible). **Real win only for upload-bound shapes:** the 1-node op
  benches where upload is ≥60% of measured GPU (`02_timings.md` §1.2) and
  any future streaming path where the caller already wrote into pinned
  memory.
- **All layers (reject).** Intermediates are produced on-GPU. Leaving them
  in sysmem would put every kernel's reads *and writes* over PCIe:
  elementwise kernels that run at ~200–360 GB/s pure from VRAM
  (`02_timings.md` §3) would collapse to PCIe load/store bandwidth.
  This is strictly worse than today's device-local intermediates; there is
  no profile in the repo where it wins.

**Caveats.**
- Coherence: the ring is HOST_COHERENT (`:572`), so no `vkFlushMappedMemoryRanges`
  is needed before the copy-free read — with a non-coherent type a flush
  would be required (see §1d). On AMD Windows the HOST_VISIBLE\|COHERENT
  sysmem type is uncached/write-combined from the CPU side (GPUOpen memory
  guide `[verified]`); host `memcpy` into it is sequential-write friendly,
  which is the current pattern already.
- Hazard tracking already exists: ring slots are not reused while a pending
  batch may read them (`staging_acquire` wait, `:557-559`). Direct SSBO
  reads extend the slot's live range to the first kernel's completion —
  same mechanism, no new hazard class, but the slot must be retired by
  fence, not by copy completion (same batch, so equivalent today).
- The first kernel's shader layout is unchanged (still an SSBO at binding
  0/1); only the `VkBuffer`+offset in the descriptor changes. No shader
  work. This is the cheapest zero-copy variant available.
- **ReBAR/BAR variant (mostly reject):** writing the input *directly into
  VRAM* through a DEVICE_LOCAL\|HOST_VISIBLE\|HOST_COHERENT BAR mapping
  removes both copies but replaces a DRAM-speed `memcpy` + 13.5 GB/s DMA
  with CPU writes over PCIe posted writes into an uncached window. AMD's
  own guidance: BAR memory is for "small uploads" / descriptor updates,
  peak write performance below system memory `[verified — Vulkan spec
  memory chapter; GPUOpen "Using Vulkan Device Memory"]`. The BAR heap is
  **256 MB without ReBAR; with Smart Access Memory/ReBAR enabled it grows
  to the full framebuffer** `[verified — AMD GPUOpen SAM article; Microsoft
  ReBAR DDI docs]`. `[probe]` which regime this machine is in — it changes
  the heap sizes in §0.1 but not the conclusion: GPU reads of BAR memory
  are VRAM-speed (it *is* VRAM), CPU writes are the slow side, and the
  current sysmem+DMA path already achieves 13.5 GB/s. BAR upload only wins
  if measured CPU→BAR sequential write bandwidth exceeds the DMA path's
  effective 13.5 GB/s, which published AMD guidance suggests it will not
  for bulk data. Do not build on it without a micro-benchmark (§8).

**Expected gain (LeCNN profile):** 0–2% model wall typical; up to ~60% of
GPU time on upload-bound 1-node/elementwise shapes. **Effort: S**
(usage flag + descriptor source switch for node-0 input + a gate on
input size). **Probability: high** that it's neutral-to-positive for the
first layer; **low** that BAR-direct beats sysmem+DMA.

### 1b. `VK_EXT_external_memory_host`: caller's host pointer as device memory

**What.** Import an existing page-aligned host allocation as `VkDeviceMemory`
(`VkImportMemoryHostPointerInfoEXT`, handle type `HOST_ALLOCATION`), bind it
to a buffer, use as SSBO directly. No engine-owned staging copy at all —
the caller's tensor storage *is* the GPU-visible buffer
(Vulkan spec, memory chapter "Host External Memory", 1.1+).

**AMDVLK/Windows support.** The extension was authored by AMD and landed in
AMDVLK (Linux) in 2018 `[verified — Phoronix/AMDVLK release notes]`. On
**Windows**, AMD proprietary driver reports for current GPUs (e.g. Radeon
890M, driver 25.8.1) list `VK_EXT_external_memory_host` r.1 with
`minImportedHostPointerAlignment = 4096` `[verified — vulkan.gpuinfo.org
device report, AMD Windows]`. For the RX 7600 on Windows specifically:
`[likely]` present (same driver family), `[probe]` required — consumer
discrete reports should be checked, since `[uncertain]` whether the
Windows UMD accepts *arbitrary private* `VirtualAlloc` pointers vs only
certain allocations; the spec explicitly allows implementations to fail
import with `VK_ERROR_INVALID_EXTERNAL_HANDLE_KHR` for platform reasons.

**Fit to LeCNN — the catch is ownership/alignment, not the extension:**
- LeCNN tensor data comes from `calloc`/`malloc` (`01_code_audit.md` §1.3,
  `tensor.c:27`) — **not** page-aligned, not registered/pinned. Import
  requires `minImportedHostPointerAlignment` (typically 4096) alignment of
  both pointer and size. Ordinary LeCNN host tensors fail this.
- The API would have to grow a "pinned input" entry point
  (`VirtualAlloc`/`posix_memalign` a dedicated buffer, hand the caller the
  pointer to fill), or the engine must copy into its own aligned buffer —
  at which point it degenerates to §1a with extra import machinery.
- Lifetime: the host allocation must outlive the imported `VkDeviceMemory`
  and must not be freed/moved while GPU work is pending; same allocation
  imported twice into one device is not guaranteed (spec issue #6).
- Imported memory is still sysmem-over-PCIe for GPU reads — same bandwidth
  story as §1a, minus the engine's own `memcpy`.

**Expected gain:** only in a streaming/capture use case where an external
producer (camera, decoder, another library) already fills pinned memory —
then it removes the staging `memcpy` too (≈DRAM bandwidth, ~10–20 GB/s,
plus record). For the current `graph_execute(host_ptr)` API: **zero**.
**Effort: M** (API + alignment + lifetime rules), **probability of
materialising gain today: low**. Park it behind the streaming API (§2b);
probe support now, implement later if that API lands.

### 1c. Which memory type, concretely (AMD Windows)

From AMD's GPUOpen Vulkan memory guide `[verified]`, Windows AMD exposes:

| Heap | Type flags | CPU view | GPU view | LeCNN use today |
|---|---|---|---|---|
| 0 | DEVICE_LOCAL | unmappable | full speed | compute buffers (`:148,171`) |
| 1 | HOST_VISIBLE\|HOST_COHERENT (sysmem) | **uncached, write-combined; reads very slow** | reads over PCIe | staging ring (`:572`) |
| 1 | HOST_VISIBLE\|HOST_COHERENT\|HOST_CACHED (sysmem) | cached, fast reads | reads over PCIe (must snoop CPU cache) | download staging (`:623`) |
| 2 (256 MB, or full VRAM w/ ReBAR) | DEVICE_LOCAL\|HOST_VISIBLE\|HOST_COHERENT (BAR) | VRAM over PCIe, write-combined | **full VRAM speed** | *unused* |

`find_memory` (`:129-135`) takes the **first** type matching the requested
flags — LeCNN never requests the BAR type, so it is invisible in practice
today. Any §1a/§2a experiment must request types by exact flag set and
assert the returned heap, or it will silently benchmark the wrong memory.

### 1d. Coherent vs non-coherent + flush/invalidate costs

- Spec invariant (1.0+): every memory type is one of {device-only,
  HOST_VISIBLE\|HOST_COHERENT, HOST_VISIBLE\|HOST_CACHED}. Non-coherent
  (the CACHED type) requires `vkFlushMappedMemoryRanges` after host writes
  before GPU reads, and `vkInvalidateMappedMemoryRanges` after GPU writes
  before host reads, at `nonCoherentAtomSize` granularity (report queries
  it via `VkPhysicalDeviceLimits`; typically 64–256 B on desktop
  `[probe]`). Cost is proportional to bytes dirtied (cache writeback /
  invalidate) — i.e. RAM-bandwidth-class, ~1–2 orders below the transfer
  costs it enables here. LeCNN already pays invalidate on download
  (`:636`) and issues a (currently useless) flush before the download copy
  (`:630` — nothing was host-written; harmless no-op on the cached type,
  removable).
- **On the task's "VK_KHR_coherent_memory":** no ratified extension by
  that name exists in Vulkan 1.1–1.4 as of writing `[verified against
  Khronos extension registry]` — the likely intended referents are
  (i) HOST_COHERENT memory types above, and (ii)
  **`VK_AMD_device_coherent_memory`** `[verified — extension page]`: adds
  DEVICE_COHERENT/DEVICE_UNCACHED types where *device* accesses are
  automatically visible to other device accesses. That is the **opposite
  axis** (device↔device coherence, e.g. for breadcrumb/debug buffers);
  AMD's own text says it is "expected to have lower performance… useful
  particularly for debugging". It does **not** give host↔device relaxation
  and must not be used for staging. For LeCNN §1a/§2a the coherent sysmem
  type (already selected) is the right tool; flush/invalidate overhead on
  the CACHED type is small enough that type preference should be driven by
  access pattern (write-only staging → COHERENT/WC; read-heavy readback →
  CACHED), exactly as today.

---

## 2. Zero-copy output

### 2a. Last kernel writes directly to host-visible SSBO; host reads after fence

**What.** Allocate the graph output in HOST_VISIBLE sysmem (CACHED type
for fast CPU read) and bind it as the final kernel's output SSBO. Removes
the `vkCmdCopyBuffer` VRAM→staging copy (`vk_backend.c:632-637`) and one
full pass over the output bytes.

**Why it is likely net-negative on RX 7600/Windows.**
- Every store of the last kernel becomes a PCIe posted write to DRAM
  instead of a VRAM store. Stores are coalesced per wavefront, but latency
  is PCIe-class and there is no copy engine to hide it behind kernel
  execution — the epilogue stalls on store buffers. For compute-shaped
  final kernels (conv+GEMM epilogues write once per output, scattered
  across accumulators) this taxes the kernel itself, not just the tail.
- The CPU side is fine **only** on the CACHED sysmem type (fast reads);
  on the COHERENT/WC type CPU reads collapse to the in-repo measured
  ~0.36 GB/s (`:121-122`) — catastrophic. On BAR memory CPU reads are
  likewise uncached. So the only viable variant is
  HOST_VISIBLE\|HOST_CACHED sysmem output, with an invalidate after the
  fence (already the pattern at `:636`).
- The copy it removes is measured at 3.4–4 GB/s effective
  (`02_timings.md` §4) — but much of that measurement is fixed
  submit/fence overhead on small outputs (0.9 ms for 3.15 MB). At large
  outputs (177 MB SR) the DMA copy is ~45 ms of pure PCIe transfer that
  *overlaps nothing* today; writing directly saves that pass but moves
  the same bytes through shader stores at unknown (likely lower)
  bandwidth. Net is an empirical question with a negative prior.

**Verdict:** micro-benchmark only (§8): a copy-shaped and a conv-shaped
final kernel writing (a) VRAM + DMA copy to cached staging vs
(b) cached sysmem directly, measuring kernel time and time-to-host-visible.
Expected: (b) wins only for tiny outputs where fixed overhead dominates,
and even there margin is ≤0.1–0.2 ms. **Effort: S to test, M to adopt
safely** (type assertion, invalidate, fallback). Probability of a
material win: **low**. The overlap variant (§2b) dominates it.

### 2b. Async readback overlapped with the next execute (double-buffered outputs)

**What.** Keep today's DMA-to-cached-staging copy, but pipeline it: the
download copy for execute *k* is recorded into staging slot *k mod 2*
(and the output tensor buffer) while execute *k+1*'s compute runs, repaid
by waiting on a fence/timeline value instead of `vkQueueWaitIdle`
(`submit_wait`, `:377-388`) + immediate CPU `memcpy` (`:637`). This is the
standard double-buffered readback; on a single queue the copy still
serialises *on the GPU timeline* with compute (same engine queue), but the
CPU-side `memcpy` and the fence wait leave the critical path of execute
*k+1*'s recording — which is where LeCNN currently loses it:
`vk_download` forces `vk_batch_end` → `pending_wait_all(1)` (`:607-613`),
which also blocks the *next* execute's record. Combined with the depth-1
async pipeline (`:501`), recording of execute *k+1* cannot start until
*k*'s download finishes.

**Expected gain.** Wall-only, equal to (download + batch_end tail) when
streaming back-to-back executes: ~1–4 ms on segmentation/style models,
~45 ms-class on 720p SR output (`02_timings.md` §5#9), ~0 for one-shot
calls (the caller still waits eventually — honesty: total latency to
*usable host data* is unchanged for a single execute; throughput in a
stream improves). It also *requires* ≥2 output buffers in the API or an
async-execute handle; today's synchronous `graph_execute` signature has
nowhere to put the overlap. Coordinate with §6 (capture/replay): a
replayable plan makes double-buffering natural (two arena/output slots).

**AMDVLK notes.** Nothing exotic needed on one queue: fence per readback
slot (LeCNN already has an 8-fence ring, `:112,1223-1226`) — timeline
semaphores (§5) make slot management cleaner but are not a prerequisite.
**Effort: M** (API shape is the work, Vulkan is the easy part).
Probability: **high** for streaming workloads, **zero** for one-shot —
size the effort to whether a streaming caller exists.

---

## 3. Descriptor overhead

Current cost per dispatch (`:641-668`): `vkAllocateDescriptorSets` +
build ≤5 `VkWriteDescriptorSet` + `vkUpdateDescriptorSets` +
`vkCmdBindDescriptorSets`. Pool of 8192 sets (`:1218-1222`) reset only when
idle (`:465,485-486`), so async batches accumulate sets — the pool is sized
for exactly this churn. This whole block is part of the measured ~9 µs.
Decomposition is unmeasured; `[likely]` descriptor alloc+update is
2–4 µs of it on AMDVLK (validation-free driver still hashes/copies 5×16 B
descriptors and bumps pool state), barrier recording + 3 binds the rest.
All §3 options should be A/B'd against a `dispatch()`-only micro-bench
(§8) rather than assumed.

### 3a. Update-once descriptor set cache keyed by buffer tuple

**What.** Cache `VkDescriptorSet` by `(b0..b4)` identity (buffer handle +
offset + size per binding). Key observation: pooled/sub-allocated buffers are
reused with *identical* handles for the same graph shape every execute
(`vk_buffer_acquire`, `:244-301`), and weights persist in slots
(`executor.c:168-179`) — so in steady state the tuple set is tiny
(~#distinct buffer tuples in the graph). `vkAllocateDescriptorSets` +
update happen once per tuple; subsequent dispatches are a hash lookup +
`vkCmdBindDescriptorSets`.

**Constraints.** A set recorded into a submitted-but-running batch must
not be *updated* (spec: descriptors in pending command buffers are
immutable) — but it may be **bound repeatedly**. Cache entries are
write-once: create+update on first sight, never mutate after. Eviction
only when the owning `vk_buffer` is destroyed (`buffer_destroy`, `:306-314`
— must drop cache entries referencing it). Descriptor pool reset (`:465`)
invalidates all cached sets — either stop resetting (pool has
`FREE_DESCRIPTOR_SET_BIT`, `:1220`; free individually on evict) or flush
the cache at reset. Simplest correct scheme: free-list per set, no pool
reset in steady state, reset only at context teardown.

**No extension, no layout change, no shader change.** Works at Vulkan 1.1.
**Expected gain:** removes alloc+update from the 9 µs (est. 2–4 µs ×
50–350 dispatches = 0.1–1.4 ms/execute; DenseNet-scale graphs at the top
end). **Effort: S–M** (hash map + eviction hooks + pool-reset removal).
Probability: **high** — this is the lowest-risk item in §3. Subsumed by
§6 capture/replay if that lands first (arena offsets are stable by
construction there), but worth doing standalone as it de-risks §6.

### 3b. Push descriptors (`VK_KHR_push_descriptor`, core in 1.4)

**What.** `vkCmdPushDescriptorSetKHR` writes descriptors directly into the
command buffer at record time; no pool, no set allocation, no update call.
One host call with stack-built `VkWriteDescriptorSet[]` replaces
alloc+update+bind (bind still needed once per layout? No — the push *is*
the bind for that set).

**AMDVLK/Windows support.** `[verified]` AMD added `VK_KHR_push_descriptor`
in Adrenalin **22.5.2 (May 2022)** Windows release notes. Current drivers
on RX 7600 will have it; probe `maxPushDescriptors` and enable as
extension (or core 1.4 if the device reports 1.4 and LeCNN raises
`apiVersion`, `:1087`). Promoted to core in Vulkan 1.4 `[verified —
extension page]`.

**Costs/caveats specific to LeCNN.**
- A push-descriptor set layout **cannot** back allocated sets: LeCNN needs
  a *second* `VkDescriptorSetLayout` with
  `VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT` and a matching
  second `VkPipelineLayout`, and **all ~50 pipelines must be recreated**
  against it (`make_pipeline_ss`, `:677-692` — layout is baked at pipeline
  creation). That is a mechanical but wide change touching context
  creation (`:1227-1302`) and shader-module/pipeline bookkeeping; the
  `g_set_layout` global (`:676,1234`) must become two layouts (and it is
  already a multi-context hazard per `01_code_audit.md` §5.4).
- Record-time cost does not vanish, it moves: the driver copies the pushed
  descriptors into command-buffer-driven storage. On AMDVLK this is
  generally cheaper than pool alloc+update+bind, but `[uncertain]` by how
  much for 5 SSBOs — measure (§8).
- Pushed resources must stay alive until execution completes — same rule
  as sets; LeCNN's retire/quarantine machinery (`:315-347`) already
  guarantees this.

**Expected gain:** similar target to §3a (alloc+update portion), probably
slightly better (no hash lookup, no pool bookkeeping) but with layout
surgery. **Effort: M. Probability: high** it is ≥ §3a; choose **one** of
§3a/§3b, not both. §3a first (no layout churn, works if push descriptors
turn out slow on this driver).

### 3c. Descriptor indexing / bindless (`VK_EXT_descriptor_indexing`, core 1.2)

**What.** One giant array binding of SSBOs, allocated once, updated
(update-after-bind / partially-bound) as buffers come and go; shaders index
`buffers[idx]` with a per-dispatch index (push constant). Binding becomes
a single `vkCmdBindDescriptorSets` for the whole context; per-dispatch
descriptor work → zero.

**AMDVLK/Windows support.** Descriptor indexing is core in Vulkan 1.2;
AMD Windows drivers report Vulkan 1.4 with conformance 1.4.x on current
GPUs `[verified — vulkan.gpuinfo.org AMD reports]`, so the features exist.
`[uncertain]`: *performance* of non-uniform indexing on AMDVLK. AMD
hardware historically handles dynamically-uniform indices cheaply, but
non-uniform SSBO indexing in the proprietary driver has been reported
inconsistent across generations (software fallback paths exist in some
stacks). LeCNN's indices would be wave-uniform (one idx per dispatch, from
push constants) — the friendly case — but this must be benchmarked per
kernel family, not assumed (§8).

**Fit.** Every shader's `layout(set=0,binding=N)` SSBO declarations become
array accesses; 51 shaders + SPIR-V rebuild. Buffers need stable indices
for the context lifetime (slot allocator over descriptor array; 8192-entry
array ≈ a few MB of descriptor memory — fine). This is the cleanest
end-state for §6 capture/replay (plan = index assignment), but as a
standalone step it is the most invasive option in §3 for a gain that §3a
mostly captures without touching shaders.

**Expected gain:** ≈ §3a/§3b on host side; possible small GPU-side loss
if the driver takes a slow path for indexed SSBO loads in GEMM inner loops.
**Effort: L. Probability of net win over §3a: low-medium.** Defer;
revisit only as part of §6.

### 3d. Buffer Device Address (BDA) — the alternative bindless

**What.** Enable `VK_KHR_buffer_device_address` (core 1.2): `vkGetBufferDeviceAddress`
per buffer, pass raw `uint64` addresses (5×8 B = 40 B push constants —
fits the existing 128 B push range, `:1235`), shaders dereference via
`buffer_reference` (`GL_EXT_buffer_reference2` / SPIR-V physical storage
buffer). One dummy 1-element SSBO stays bound for compatibility or none
at all. Descriptors per dispatch: **zero**.

**AMDVLK/Windows support.** `[verified]` AMD Windows drivers have exposed
BDA since the RDNA era (it underpins VKD3D-Proton/DXVK on AMD Windows);
RX 7600 + current driver: `[likely]` fully supported incl.
`bufferDeviceAddress` feature. `[probe]` enablement + a GEMM-tile
throughput A/B — BDA loads in inner loops historically perform at parity
with SSBO descriptors on AMD, but cooperative-matrix kernels with many
buffer refs should be spot-checked.

**Fit vs §3c.** Same shader-rewrite surface as descriptor indexing
(every binding becomes a `buffer_reference` parameter), so same L effort;
but no descriptor array management, no index allocator, and push-constant
addresses are *already stable* for pooled buffers (address = base +
`vk_buffer.offset`, `:656`). BDA also composes with §6 trivially (plan
stores addresses). If a shader rewrite is ever done, BDA is the better
target than descriptor indexing for this codebase. As a standalone
host-overhead fix it loses to §3a/§3b on effort.

### 3e. Descriptor pools: enlarge, don't reset

Already 8192 (`:1221`). With §3a the pool stops being hot; without it,
the relevant knob is pool *reset frequency*, not size: resets at `:465`
(full reap) and `:485-486` (batch begin when idle) force re-allocation of
every set each execute. If §3a/§3b is not adopted, simply growing the pool
and resetting lazily (e.g. only on `VK_ERROR_OUT_OF_POOL_MEMORY`, with
free-list fallback) is an S-class partial fix — but gains are capped by
the per-dispatch alloc+update calls remaining. Note the pool is also the
reason `dispatch()` non-batched mode must full-reap after every op
(`:670-674`) — a latent correctness/perf coupling §3a removes.

---

## 4. Barrier reduction

Current: `batch_barrier` (`:541-549`) is a **global memory barrier**
(srcStage=TRANSFER|COMPUTE, dstStage=COMPUTE|TRANSFER,
SHADER_READ|WRITE both sides, no buffer ranges) recorded before **every**
dispatch (`:664`) and every device copy (`:601`). Concat pays ≥2
(`executor.c:601-604`). Even when the previous kernel wrote a buffer the
next kernel doesn't read, the barrier drains/invalidates across the whole
device scope.

### 4a. Per-buffer hazard tracking (planned — endorse and scope it)

**What.** Track per-`vk_buffer` last-access (stage + access mask) in the
recording state; before a dispatch/copy, emit a `VkBufferMemoryBarrier`
only for buffers with a true hazard (WAR/RAW/WAW vs recorded accesses),
with `srcAccessMask`/`dstAccessMask` narrowed to the actual pair
(e.g. SHADER_WRITE→SHADER_READ for a producer→consumer chain,
TRANSFER_WRITE→SHADER_READ after `vk_upload` `:592`).

**Expected gain, honestly split:**
- *Host:* barrier record is one call either way; per-buffer adds a small
  CPU bookkeeping pass (≤5 buffers/dispatch — trivial). Gain ≈ 0 host-side.
- *GPU:* `[uncertain]` on a single AMD queue. The hardware executes
  compute dispatches largely serially per queue (GRBM scheduling); a
  global barrier mainly costs a pipeline drain of in-flight waves and
  cache flush/invalidate even when unnecessary. For back-to-back kernels
  with **no** dependency (independent branches, elementwise after an
  unrelated conv), removing it lets the scheduler overlap tail/head waves
  — worth up to a few µs per unneeded barrier on small kernels, ~0 on
  large GEMMs that saturate the device anyway. Across 50–350 dispatches
  with many small elementwise kernels (EfficientNet SE chains:
  GAP→sigmoid→mul, `02_timings.md` §2) this is plausibly 2–8% GPU time —
  `[probe]` by toggling (`batch_barrier` → no-op) in a scratch build and
  comparing `last_gpu_ms` on the model suite. That experiment is cheap
  and should precede the full hazard tracker.
- *Correctness:* tracking must cover host writes via staging (TRANSFER),
  device copies (TRANSFER_READ/WRITE), and dispatch reads/writes from the
  *actual* binding roles in `dispatch()` (`b0..b4` — but roles differ per
  kernel! e.g. conv: b0=in-read, b3=out-write; GEMM: b0=w-read, b3=out-write).
  Hazard state must be keyed on the dispatch's declared read/write sets,
  not buffer position. LeCNN's `vk_dispatch_*` wrappers know the roles;
  `dispatch()`'s flat b0..b4 signature (`:641-642`) does not — the tracker
  needs role masks passed through, or conservative "all buffers
  read+written" assumptions that forfeit most of the win. Budget for this
  plumbing.

**With Vulkan 1.0 barriers this is fully expressible today** (buffer
barriers with offset/size from `vk_buffer.offset/size`, `:656`).
**Effort: M** (as planned). Probability: high for correctness-neutral
record; medium for measurable GPU gain — measure first (no-op experiment).

### 4b. `VK_KHR_synchronization2` (core 1.3): `vkCmdPipelineBarrier2`

**What.** `VkMemoryBarrier2`/`VkBufferMemoryBarrier2` with per-barrier
stage+access (`VK_PIPELINE_STAGE_2_*`, `VK_ACCESS_2_*`), `vkQueueSubmit2`
with per-semaphore stage masks. Subsumes §4a's expressiveness and adds:
BY_REGION dependency flags for buffers `[uncertain value for LeCNN]`,
semaphore signal-stage control (§5), and cleaner shader-coherent
semantics.

**AMDVLK/Windows support.** `[verified]` `VK_KHR_synchronization2` landed
in AMDVLK **2021.Q1.5** (Linux open-source lineage, Vulkan 1.2.170
headers). Windows proprietary driver is the same codebase lineage and
current reports show Vulkan 1.4 conformance `[likely]` feature-present;
`[probe]` `synchronization2` feature bit. Enabling it requires raising
`apiVersion` to 1.3 (or enabling the KHR extension) at instance/device
creation (`:1087,1194-1212`) — device creation changes are the same work
needed for §3b/§3c/§5 anyway; do them together.

**Expected gain beyond §4a:** small. AMDVLK historically lowers sync2
barriers to the same underlying fence/flush sequences as classic barriers;
the win is API clarity and future-proofing, plus `vkQueueSubmit2` stage
masks if multi-queue work (§5) happens `[uncertain — driver-dependent]`.
**Do §4a on classic barriers first; migrate to sync2 when raising the
API version for other reasons.** Combined effort M (sync2 migration
itself S once hazard tracking exists).

### 4c. Semaphores between subqueues (execution dependencies)

Within one queue, command-buffer ordering is implicit and free — this is
what §4a exploits. Semaphores only enter when work is split across queues
(§5) or command buffers submitted separately (already the case across
batch flushes, `:500-519`, where queue order still applies since it's the
same queue). There is no intra-queue use case for semaphore chaining in
LeCNN's graph (strictly sequential nodes); see §5 for the multi-queue
version. (`vkCmdExecuteCommands` secondaries are not a dependency
mechanism — §6.)

---

## 5. Async compute: multiple queues, timeline semaphores

Current state: **one queue** (`c->queue`, `:70,1214`), one family, priority
1.0 (`:1198-1200`). All uploads, dispatches and the download copy share
it, in one batched command buffer per execute.

### 5a. What queue families does the AMD Windows driver actually expose?

This is the gating unknown. `[verified]` hardware: Navi 33 has dedicated
ASE/ACE compute engines and SDMA copy engines; Linux amdgpu exposes
graphics+compute+SDMA rings behind it. `[uncertain]` what the **Windows**
proprietary driver presents via `vkGetPhysicalDeviceQueueFamilyProperties`:
historically AMD Windows Vulkan exposed a small number of families
(typically one GRAPHICS|COMPUTE|TRANSFER family, possibly a separate
COMPUTE and/or TRANSFER family), often with `queueCount = 1`. Recent
driver notes ("Expose more Queues by default", AMDVLK 2025.Q2.1 Linux)
suggest this is improving `[likely]` on current Windows drivers too.
**Probe (§0.1) decides everything in this section.** If only one queue
exists, §5 is moot on Windows — a real possibility that must be faced
before estimating.

### 5b. Splitting uploads to a transfer queue, overlapped with compute

**What.** Record `vkCmdCopyBuffer` uploads on a TRANSFER-capable queue
with smaller/earlier submission; signal a (timeline) semaphore; compute
queue waits on it. In a streaming loop this overlaps upload of execute
*k+1* (input + any weight updates) with compute of *k*, and within one
execute overlaps weight upload with… nothing useful (first use is
immediately after, on the critical path).

**Expected gain for LeCNN's profile:** steady-state single-image
inference: **~0** (input upload is ≤0.8 MB ≈ 50 µs, already inside the
batch; the dependency chain input→conv1 makes overlap impossible within
one execute). Streaming (back-to-back executes): hides the input upload
and lets recording of batch *k+2* proceed while *k+1* computes — worth
roughly the upload+record time per frame (~0.1–0.6 ms), and it is the
GPU-side half of §2b. Independent-branch graphs (Inception/branchy heads)
could overlap branches on a compute queue — LeCNN's zoo is overwhelmingly
sequential chains; gain ≈ 0 there.

**Caveats.** Two queues on one AMD GPU still contend in the hardware
scheduler; a transfer queue helps only if the driver maps it to SDMA
rather than time-slicing the same engine `[uncertain — probe with a
copy-vs-compute overlap micro-bench]`. Queue-family *priority*
(`VkDeviceQueueCreateInfo.pQueuePriorities`, currently 1.0) is a hint the
AMD WDDM driver may largely ignore under WDDM's own scheduling; treat as
no-op `[likely]`. Cross-queue buffer hazards need
`VK_SHARING_MODE_CONCURRENT` or explicit ownership transfers
(`vkCmdReleaseMemory/barrier` queue-family fields) — concurrent mode on
some drivers forces uncached/slow paths; ownership transfer adds barriers
that eat part of the gain. Timeline semaphores (below) are the clean sync
mechanism.

### 5c. Timeline semaphores vs the current fence ring

**What.** `VK_KHR_timeline_semaphore` (core 1.2): a semaphore carrying a
monotonic `uint64` counter; submits signal/wait on values; host can wait
via `vkWaitSemaphores`. Replaces the 8-fence ring + pending arrays
(`:106-116, 1223-1226`, `pend_fence/pend_seq` bookkeeping in
`pending_wait_oldest`, `:433-451`) with: one timeline per queue pair,
value = batch sequence (LeCNN already keeps `batch_seq`, `:113`), host
wait = `vkWaitSemaphores(value)`, retire sweep = compare against counter.

**Support.** Core 1.2 `[verified]`; AMD Windows 1.4-conformance drivers
expose it `[likely; probe feature]`. Linux kernel timeline syncobj
concerns in old AMDVLK notes do not apply to Windows WDDM.

**Gain:** not raw speed — it *simplifies* §2b and §5b (one counter
orders upload/compute/readback across queues without fence-slot
recycling bugs under depth>1), and enables the deeper async pipeline that
depth-1 (`:501`) currently forbids. The depth limit itself is a VRAM
policy (comment `:501`: deeper pins too much at 720p), not a fence
limitation — timeline semaphores don't change the memory math.
**Effort: M** bundled with §2b/§5b; **S** as a drop-in replacement for the
fence ring on the single queue (value-per-batch, reap by counter) if code
simplification is wanted first. Probability of *correctness* benefit:
high; of speed benefit alone: low.

---

## 6. Command-buffer reuse / capture-replay

Current: one primary CB per batch, `ONE_TIME_SUBMIT`, freed after reap
(`begin_cmd` `:367-376`, `pending_reap` `:457-470`). Recording cost
(~9 µs/dispatch, §0) is paid **every execute**, plus first-execute
allocation inside the record loop (28.9 ms cold record on ResNet-18,
`01_code_audit.md` §3.3).

### 6a. Record once per (graph, shape), resubmit (+ refill inputs)

**What** (the plan-cache design already sketched in `04_speed_tricks.md`
§7 — this section is the Vulkan-mechanics half): cache a recorded primary
CB per plan key (graph version, input shape+dtype, device). Replay =
host `memcpy` into the fixed input offset (staging slot or arena slot —
the CB's copy/dispatch commands reference fixed addresses), re-upload
only dirty-version weights (their buffers must also be plan-stable), then
`vkQueueSubmit` the cached CB **without re-recording**. Push constants and
descriptor bindings are baked at record time — valid because plan buffers
(offsets in one persistent arena) and shapes are fixed by the key.

**Vulkan mechanics, precisely:**
- The CB must **not** be created with `ONE_TIME_SUBMIT` (drop the flag at
  `:373` for_cached CBs_) and must not be reset between submits if
  resubmitted as-is. The command pool already has
  `RESET_COMMAND_BUFFER_BIT` (`:1216`) — needed only on recapture.
- A CB can be resubmitted only after its previous execution completes
  (fence/timeline-gated) — the existing pending-batch machinery
  (`:433-451`) extends naturally: plan CBs are just long-lived pending
  entries.
- **Inputs cannot be inside the cached CB as host writes** — staging
  `memcpy` stays host-side (as today), landing in a plan-fixed staging
  slot before submit. With §1a the staging slot *is* the input SSBO and
  the CB contains no copy at all for the input. Weight uploads on
  `mark_dirty` (training) must either break the plan key or be recorded
  as a small pre-CB submitted before the plan CB on the same queue
  (queue order = happens-before; a barrier per §4a between them if the
  weight buffer was read by a prior execution — queue order alone does
  **not** give memory visibility across submissions without a barrier/
  semaphore; spec: visibility requires a barrier or semaphore signal/wait
  between the two submissions. LeCNN's current single-CB-per-execute
  design dodges this; split submissions must insert one. Cost: one
  barrier per replay-with-weight-update, zero on the common path.)
- Timestamps: `vkCmdWriteTimestamp` + `vkCmdResetQueryPool` in a cached CB
  (`:495-496,505`) — reset-query-pool inside a replayed CB is legal and
  self-contained; keep it.

**Expected gain:** eliminates steady-state recording entirely:
0.5–2 ms/execute typical (`02_timings.md` §2 record column), 10–17 ms on
DenseNet-121 (record there includes pool-pressure waits — the arena half
of the plan fixes those too; the CB half alone does not). Wall/GPU ratio
1.25× → ~1.05–1.1× on small/medium models — the single largest *wall*
win available. `04_speed_tricks.md` §7 estimates 10–45% for
small/medium models; that stands.
**Effort: L** (plan keying/invalidation, arena, executor restructuring —
`04_speed_tricks.md` §7d). Probability: **high** (bones exist: batched
submission, versioned weights, sub-allocator). This is the umbrella under
which §3a (or §3b) and §4a become *capture-time* costs paid once.

### 6b. Secondary command buffers (`vkCmdExecuteCommands`)

**What.** Record per-node (or per-node-group) secondary CBs once, execute
them from a primary via `vkCmdExecuteCommands` each replay.

**Assessment for LeCNN: skip.** Secondaries exist to parallelise
*recording* across threads (graphics firewalls, inheritance state) or to
reuse sub-work. LeCNN recording is single-threaded and cheap relative to
the plan-cache win; `[uncertain]` but historically AMDVLK secondary
execution carries per-call overhead and some drivers have had outright
slow paths for many-secondaries-per-submit. It also complicates the
barrier story (inheritance info, no query/timestamp niceties in
secondaries for compute-only use they're fine, but state resets between
nodes need care). Primary-CB capture (§6a) gets the same replay benefit
with less driver risk. Revisit only if multi-threaded recording ever
becomes the bottleneck (it is not: 9 µs/dispatch single-threaded).

### 6c. Driver profiling markers (`VK_EXT_debug_utils` / `vkCmdBeginLabel`)

**What.** `VK_EXT_debug_utils` labels around dispatches for RGP/RenderDoc
capture. Cost on AMDVLK: label recording is a host-side string copy into
the CB when the extension is enabled at device creation; execution cost
≈0 unless a capture tool is attached `[likely]`. **Guidance:** gate behind
an env/flag, never in the default build path; do not use as a benchmark
instrument (use the existing timestamp pool `:1304-1309` — note it wraps
the whole batch only, `02_timings.md` §1.1; per-node timestamps in a
*captured* plan are nearly free at capture time and would fix the
"no per-node GPU times" gap noted repeatedly in `02_timings.md` §2 — add
optional per-node timestamp pairs to plan capture, read back on demand).

### 6d. Pipeline cache persistence

**What.** `vkGetPipelineCacheData` → save blob keyed by driver/device next
to the executable (or `%LOCALAPPDATA%`), load at `vkCreatePipelineCache`
(`:1240-1241`, currently empty `cci`). Validate blob header (driver UUID)
on load; fall back silently on mismatch.

**Gain:** cold-start only — removes most of the 12–101 ms first-execute
record spike (`02_timings.md` §5#10) across process restarts. Zero
steady-state effect. **Effort: S. Probability: high.** Note AMDVLK
pipeline cache blobs can be large (~50 pipelines); cap file size and
version the filename by driver version string. Also consider lazy pipeline
creation (dead pipelines per `01_code_audit.md` §4.3 still compile every
context) — orthogonal S.

---

## 7. Memory: budgets, dedicated allocations, WDDM churn

### 7a. `VK_EXT_memory_budget` — make OOM diagnosable before it happens

**What.** `vkGetPhysicalDeviceMemoryProperties2` + budget extension
returns per-heap `usage`/`budget` (driver's current allocation vs its
allowance — on Windows this reflects WDDM segment accounting, including
paged-out residency, better than static heap sizes).

**Support.** `[likely]` on AMD Windows; `[probe]`. Extension is old
(1.1-era) and widely shipped.

**Use in LeCNN.** Log budget at the OOM-recovery tiers
(`vk_buffer_acquire` failure path, `:273-300`) and in `LECNN_PROFILE`:
heap0 usage/budget at acquire-failure time distinguishes (i) true VRAM
exhaustion, (ii) allocator-retained-but-free memory (cache/quarantine —
budget usage high, but `pool_trim_*` can recover), (iii) other-process
pressure. Today failure is reported as bare `bytes=` (`:150,143`) with no
heap context — the "mysterious OOM at ~free-memory-exhaustion"
(`01_code_audit.md` §2.3) is exactly the case this diagnoses. Also query
before creating a 256 MB sub-alloc block (`:269`) when near budget:
prefer trimming over allocating.
**Effort: S** (query + log + one branch). Gain: robustness/debuggability,
not speed. Probability: high it explains the mystery OOMs; see §7d.

### 7b. Dedicated allocations (`VK_KHR_dedicated_allocation`, core 1.1)

**What.** `VkMemoryDedicatedAllocateInfo` hints the driver to give the
resource its own allocation (no suballocation aliasing). Inverse hint:
`preferDedicatedAllocation` in buffer create (1.3/`VK_KHR_maintenance5`
era flags — check version).

**Fit:** for LeCNN's >256 MB dedicated tier (`:210,322-326`) and for
256 MB sub-alloc blocks (`:269`), a dedicated allocation lets WDDM evict/
page *that block* independently and may avoid driver-side allocation
splitting surprises; for small sub-allocations it would be harmful
(allocation-count explosion — spec guarantees only 4096 allocations;
`compat` requires honouring `VkPhysicalDeviceLimits.maxMemoryAllocationCount`
`[probe]`). Expected steady-state speed gain: **~0**; possible tail-latency
win under memory pressure (fewer driver-internal page faults). **Effort:
S** (chain the struct for the two large paths, gated by feature probe).
Probability of measurable gain: low; include only if §7d shows
paging-induced stalls. Note: dedicated allocations on Windows interact
with the 4 GB-per-allocation ceiling discussed in §7d — irrelevant at
256 MB.

### 7c. Suballocation alignment & block sizing (existing custom allocator)

LeCNN already does the right shape (256 MB blocks, 255 B alignment,
`:253-271`); AMD guidance is 256 MB per `vkAllocateMemory` for
DEVICE_LOCAL, ≤64 MB for the BAR heap `[verified — GPUOpen memory guide]`.
Remaining knobs, all S-class and mostly robustness:
- Alignment 255 B (`:254`) vs `VkMemoryRequirements.alignment` per buffer
  (currently ignored — `mr.alignment` is fetched at `:145,168` but only
  `mr.size` used). If a future kernel needs 256 B-aligned SSBO offsets
  (vec4 FP16 panels, §9 of `04_speed_tricks.md`), honour `mr.alignment`
  (rounded up to 256 B) now at zero cost.
- Block-size adaptivity: at 720p SR the live set is multiple 236 MB-class
  tensors (`01_code_audit.md` §2.4); 256 MB blocks force dedicated tier
  churn. A liveness-planned arena (§6a, `04_speed_tricks.md` §7) subsumes
  this — do not micro-tune blocks standalone.

### 7d. Windows/WDDM allocation behaviour — the mysterious OOM

Facts `[verified]`:
- On Windows, each `vkAllocateMemory` maps to WDDM allocations; the OS
  video-memory manager **overcommits and pages allocations between VRAM
  and sysmem** when the DEVICE_LOCAL heap is exhausted — allocation
  *succeeds*, execution then page-faults allocations in/out (severe
  hitching), and hard failure (`VK_ERROR_OUT_OF_DEVICE_MEMORY`) arrives
  only when RAM+pagefile commit is also exhausted. AMD's guide states
  this explicitly ("hidden paging… no method to directly query if the OS
  is migrating allocations in Vulkan" — `VK_EXT_memory_budget`, §7a, is
  the closest signal: budget shrinks as paging residency grows).
- Heap sizes reported by Vulkan on Windows are **per-process maxima
  including shared/paged space**, not physical VRAM; other GPU processes
  (desktop compositor, browser) consume from the same pool invisibly.
- Single-allocation size: `maxMemoryAllocationSize` limit applies
  (spec; commonly ~4 GB on Windows drivers `[verified — Khronos forum
  reports of <4 GB Windows caps vs >4 GB Linux]`). LeCNN's largest single
  tensors (~1.18 GB RRDB concat, `01_code_audit.md` §2.4) are under it,
  but a 4K-upscaled activation could approach structural limits — the
  sub-alloc block cap (256 MB) already avoids the issue for ≤64 MB
  requests; dedicated >256 MB requests go through `buffer_create`
  unchecked against `maxMemoryAllocationSize` — add the query+assert (S).

**Reading LeCNN's symptom through this lens:** "OOM at ~free-memory
exhaustion" with the tiered recovery at `:273-300` firing is consistent
with (a) WDDM paging pressure from *other* processes shrinking the
effective budget, (b) LeCNN's own retained cache (exact-fit dedicated
buffers ≤256 MB never trimmed except fully-free blocks / >256 MB tier,
`:211-241,468`), and (c) the 64-slot staging ring: each slot grows to the
largest upload it has seen and **never shrinks** (`:563-577`) — 64 slots ×
largest-ever upload can pin hundreds of MB of *host commit* (sysmem heap),
which under WDDM counts against the same commit budget. (c) is LeCNN's
own doing and cheap to fix: cap ring slots to a sane working set (e.g.
grow-on-demand to 8 slots resident, destroy-on-shrink when a slot exceeds
4× median), or reuse one slot per in-flight batch. Diagnose with §7a
logging before/after. **Effort: S (ring cap) + S (budget logging).**
Probability ring-cap frees meaningful commit: medium (depends on largest
uploads in the failing workload).

### 7e. Maintenance extensions — mostly irrelevant, two exceptions

- `VK_KHR_maintenance4` (core 1.3): zero-init workgroup memory, buffer
  device address robustness — no LeCNN use.
- `VK_KHR_maintenance5` (core 1.4, `04_speed_tricks`-era drivers add it):
  `vkCmdPipelineBarrier2` adjacency, buffer creation alignment hints,
  `VkBufferCreateInfo` restrictions reporting. Marginal: could replace
  the hand-rolled alignment in §7c. `[uncertain]` value; skip.
- `VK_KHR_maintenance6`+: inline uniform blocks, grid/image robustness —
  no use. **Verdict: do not chase maintenance extensions; they do not
  address any measured LeCNN cost.** The API-version raise to 1.3 (for
  §4b/§5c) incidentally brings maintenance4 — harmless.

---

## 8. Micro-benchmarks to run before committing (each ≤1 day)

Ordered by decision value; all against current `submit_wait`/timestamp
machinery or a scratch probe binary, locked clocks where possible
(clock variance caveat, `04_speed_tricks.md` §0):

1. **Barrier no-op test** (§4a): build with `batch_barrier` disabled
   (incorrect results expected — timing only), compare `last_gpu_ms` +
   wall on ResNet-18 / EfficientNet-B0 / DenseNet-121 / ESPCN. Decides
   whether per-buffer barriers are worth M effort.
2. **Descriptor micro-bench** (§3): dispatch-only loop (tiny kernel,
   batched) measuring host µs for (a) current alloc+update+bind,
   (b) §3a cache hit path, (c) push descriptors. Decides §3a vs §3b.
3. **Sysmem SSBO read bandwidth** (§1a): first-layer-shaped kernel
   (3ch input, cout=64) reading from staging-ring SSBO vs VRAM SSBO,
   at 224² and 720p. Decides zero-copy input.
4. **BAR write bandwidth** (§1a): sequential `memcpy` into BAR mapping
   vs sysmem staging + DMA copy, 0.6 MB and 11 MB. Only if (3) is
   positive; expected to kill the BAR idea.
5. **Direct-write output** (§2a): final kernel writing to cached-sysmem
   SSBO vs VRAM+DMA readback, small (1 MB) and large (177 MB) outputs,
   measuring time-to-host-visible. Expected negative; cheap to confirm.
6. **Queue-family overlap probe** (§5): if a TRANSFER queue exists,
   copy-engine upload overlapping a compute kernel on the compute queue
   vs serialised — measures whether AMD maps them to distinct engines.
7. **Extension/memory-type/queue dump** (§0.1) — do this first; it may
   delete half the list above.

---

## 9. Ranked recommendations for LeCNN

Scoring: Gain = expected wall/GPU improvement on LeCNN's actual profile
(§0), Probability = chance it materialises on RX 7600/AMDVLK-Windows
without a rewrite, Effort S/M/L per `04_speed_tricks.md` key
(S ≤1 wk, M 2–5 wk, L 6+ wk incl. tests). Score = gain×prob/effort
(ordinal 1–5 scales, for prioritisation only).

| # | Technique (§) | Gain | Prob. | Effort | Score | Why here |
|---|---|---|---|---|---|---|
| 1 | **Descriptor-set cache, update-once by buffer tuple** (§3a) | 3 | 5 | S | **15** | Removes alloc+update from every dispatch (≤350/execute) with zero shader/layout changes; pooled buffers make tuples stable. Do first, standalone. |
| 2 | **Capture/replay plan CBs + arena** (§6a) | 5 | 4 | L→*M incremental* | **~7** | Largest wall win (kills all steady-state recording, 0.5–17 ms/execute; `04 §7`). Ranked below #1 only on effort; absorbs #1/#3/#4 as capture-time costs. Start after #1 proves the record-cost model. |
| 3 | **Per-buffer hazard barriers** (§4a) | 3 | 3 | M | **3** | GPU-tail win unproven until the no-op experiment (§8.1) — run that first; if positive, this becomes #2. Classic barriers suffice; sync2 (§4b) later. |
| 4 | **Pipeline-cache persistence + lazy pipelines** (§6d) | 1 | 5 | S | **5** | Kills 12–101 ms cold start across restarts; zero steady-state effect but nearly free. Bundle with #1. |
| 5 | **Memory-budget logging + staging-ring cap + align assertions** (§7a/§7c/§7d) | 1* | 4 | S | **4** | *Robustness, not speed: diagnoses the mystery OOM, caps host-commit pinned by 64 grown ring slots. Bundle with #1/#4. |
| 6 | **Push descriptors** (§3b) *[verified present since Adrenalin 22.5.2]* | 3 | 4 | M | **3** | Only if §8.2 shows it beats the §3a cache hit path enough to justify dual layouts + 50 pipeline rebuilds. Pick one of §3a/§3b. |
| 7 | **Async double-buffered readback** (§2b) | 3† | 4 | M | **3** | †Streaming workloads only (hides 1–45 ms download); zero for one-shot API. Do together with timeline semaphores (§5c) if/when a streaming caller exists. |
| 8 | **Zero-copy input, first layer via staging SSBO** (§1a) | 1 | 4 | S | **4** | ≤45 µs on classifiers, ~1% on SR; real only for upload-bound shapes. Cheap, but validate with §8.3 (sysmem read BW unknown). No BAR variant. |
| 9 | **Timeline semaphores** (§5c) | 1 | 4 | S–M | **2** | Simplification/enabler for #7 and deeper pipelining; no standalone speed. Adopt when #7 lands or when raising API version. |
| 10 | **Multi-queue transfer/compute split** (§5b) | 2† | 2 | M | **4†** | †Entirely gated on the §0.1 queue probe and SDMA mapping `[uncertain]`. Streaming-only gain. Probe, don't build speculatively. |
| 11 | **Sync2 barriers/submit2** (§4b) *[verified in AMDVLK since 2021.Q1.5]* | 1 | 3 | S (after §4a) | **1** | Do during the 1.3 API raise for #9; expect clarity, not speed, on AMDVLK. |
| 12 | **BDA bindless** (§3d) | 2 | 3 | L | **1** | Best end-state *if* shaders are ever rewritten (inside §6's L), poor standalone ROI vs #1. |
| 13 | **`VK_EXT_external_memory_host` input** (§1b) *[likely present on AMD Windows, 4096 alignment]* | 1† | 2 | M | **1** | †Only if an external pinned-memory producer appears; current malloc'd tensors can't be imported. Probe support, defer implementation. |
| 14 | **Descriptor indexing bindless** (§3c) | 2 | 2 | L | **0.7** | Same shader surface as BDA with `[uncertain]` AMDVLK non-uniform perf. Dominated by #12. |
| 15 | **Direct host-visible output SSBO** (§2a) | 1 | 1 | M | **0.3** | Likely net-negative: PCIe stores in the epilogue vs DMA copy; COHERENT/CACHED type trap (0.36 GB/s reads). Bench (§8.5) to bury it properly. |
| 16 | **BAR-resident input/intermediates** (§1a) | 0 | 1 | M | **0** | CPU writes over PCIe into WC BAR vs 13.5 GB/s DMA path; AMD guidance contradicts bulk use. Reject pending §8.4 surprise. |

### Suggested order of attack

1. **Probes + S-bundle (week-scale):** §0.1 dump; §8.1 barrier no-op test;
   then §3a descriptor cache + §6d pipeline-cache persistence + §7a/§7d
   logging/ring-cap. All independent, all verifiable against existing
   goldens, compounds to removing most of the non-GPU wall on
   small/medium models.
2. **Measure, then barriers:** if §8.1 shows ≥3% GPU on ≥half the suite,
   do §4a hazard tracking (classic barriers). Raise `apiVersion` to 1.3
   in the same change window to enable §4b/§5c later.
3. **Capture/replay (§6a)** as the structural project — it is where §3a's
   cache, §4a's barriers, and the arena become capture-time-only costs.
   Include optional per-node timestamps in captured plans (§6c).
4. **Streaming-dependent items** (§2b + §5c + §5b-if-probe-allows +
   §1b-if-producer-exists) only when a streaming/pinned-memory caller is
   on the roadmap; §1a zero-copy input can ride along cheaply if §8.3
   is positive.
5. **Explicitly skip:** BAR residency, all-layer sysmem residency,
   direct host-visible output (pending §8.5 burial), descriptor
   indexing as a standalone step, secondary CBs, maintenance-extension
   chasing.

---

## References (from memory + web verification; version flags)

- Vulkan spec 1.1–1.4: memory chapter (memory types, coherent/cached
  invariants, host external memory), synchronization (classic barriers;
  `VK_KHR_synchronization2` promoted to 1.3), `VK_KHR_timeline_semaphore`
  (promoted 1.2), `VK_EXT_descriptor_indexing` (promoted 1.2),
  `VK_KHR_buffer_device_address` (promoted 1.2), `VK_KHR_push_descriptor`
  (promoted 1.4), `VK_KHR_dedicated_allocation` (promoted 1.1),
  `VK_EXT_memory_budget`, `VK_EXT_external_memory_host` (r.1, 2017),
  `VK_AMD_device_coherent_memory` (not ratified; device-side coherence).
- AMD GPUOpen: "Using Vulkan Device Memory" (Windows heap/type table,
  256 MB block guidance, hidden paging); "How to get the most out of Smart
  Access Memory" (ReBAR = full-framebuffer BAR heap; BAR is WC/uncached
  for CPU; UPLOAD heap caveats).
- AMD Windows Vulkan release notes: `VK_KHR_push_descriptor` added
  22.5.2 (May 2022) `[verified]`; Vulkan 1.2 driver 20.1.2; expanded
  extension support through 26.x (2026) incl. descriptor heap/maintenance
  10/11 `[verified — amd.com release-note index]`.
- AMDVLK (Linux) release history: `VK_KHR_synchronization2` +
  `VK_KHR_sampler_ycbcr_conversion` in 2021.Q1.5 `[verified — Phoronix]`;
  `VK_EXT_external_memory_host` Feb 2018 `[verified]`; "Expose more
  Queues by default" 2025.Q2.1 `[verified]`; Vulkan 1.4 headers
  2024.Q4.3 `[verified]`. Windows proprietary driver shares lineage —
  flagged `[likely]` wherever this report extrapolates Linux→Windows.
- vulkan.gpuinfo.org device reports (AMD Windows, driver 25.8.1):
  `VK_EXT_external_memory_host` present, `minImportedHostPointerAlignment
  = 4096`, Vulkan 1.4.x conformance `[verified for reported GPUs;
  RX 7600-specific report should be pulled in §0.1]`.
- Microsoft Learn: WDDM Resizable BAR support (BAR resized to full VRAM
  under WDDM v2+ when firmware/OS agree) `[verified]`.
- In-repo: `docs/report/01_code_audit.md` (§2 allocator, §3 dispatch
  costs), `02_timings.md` (§1.1 13.5 GB/s upload floor, §4 download
  3.4–4 GB/s & wall/GPU stats, §5 targets), `04_speed_tricks.md` (§7
  capture/replay, §9 zero-copy sizing), `src/backend/vulkan/vk_backend.c`
  (all line citations inline).
