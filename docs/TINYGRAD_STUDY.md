# Tinygrad study: what a static-graph C/Vulkan CNN framework can borrow

Scope: the tinygrad checkout at
`C:\Users\multi\AppData\Local\Temp\opencode\tinygrad-src`, read against LeCNN at
`E:\2027\DeepLearning\lecnn`. Goal: concrete ideas for LeCNN (static graph, C API,
NCHW, Vulkan compute dispatch, fused conv epilogues), not a tinygrad tutorial.

## 0. Caveats about this checkout (path mapping)

The brief named some paths that do not exist in this checkout; the equivalents are:

| Brief path | Actual location in this checkout |
|---|---|
| `tinygrad/engine/schedule.py` | Scheduling now lives in `tinygrad/codegen/rangeify.py` (`get_kernel_graph`, fusion/staging decisions) plus `tinygrad/codegen/__init__.py:create_schedule` (topological linearisation of kernels, ~l.550-604) and `tinygrad/codegen/prepare.py:prepare_rangeify` (l.262). `tinygrad/engine/` only has `jit.py`, `realize.py`, `worker.py`. |
| `tinygrad/codegen/linearizer`, `kernel.py` | No such files. The old linearizer is `tinygrad/codegen/late/linearizer.py` (`linearize`, `add_control_flow`); per-kernel options are `tinygrad/codegen/opt/postrange.py` + `opt/heuristic.py` + `opt/search.py` (BEAM). |
| `tinygrad/tensor.py` conv/pool APIs | `tensor.py` (~525 lines) is mostly the `Tensor` wrapper, export/realize plumbing. The actual op definitions live in `tinygrad/mixin/{op,elementwise,movement,reduce}.py`, which `Tensor` and `UOp` share via `Mixin`. Citations below point at the mixin files where the code actually is. |
| `tinygrad/uop/ops.py` Op enum | The `Ops` enum itself is in `tinygrad/uop/__init__.py` (l.13-95); `ops.py` defines `UOp`, shape/dtype rules, and `AxisType`. |

Everything below cites the checkout's real paths and line numbers.

## 1. The primitive op set

Source of truth: `tinygrad/uop/__init__.py:13-139` (`class Ops`, `class GroupOp`). A `UOp` is a hash-consed node `(op, src, arg)` (`tinygrad/uop/ops.py:239-242`):
`op` from the enum, `src` child `UOp`s, `arg` an op-specific payload (shape tuple,
dtype, index, channel, `ParamArg`, ...). Shape and dtype are *derived* from the node by total rules (`dtype_from_uop`, ops.py:133-191; `_shape`, ops.py:326-421), not stored per node. That is the whole design: a tiny typed DAG, everything else is rewrites over it.

### 1.1 Movement ops (views; no data motion by themselves)

Defined as `GroupOp.Movement` (`uop/__init__.py:112`): `RESHAPE, EXPAND, PERMUTE, PAD, SHRINK`. Semantics (shape rules in ops.py:393-412, `marg` arg convention ops.py:764-768):

- `RESHAPE(new_shape)` — reinterpret row-major order with a new shape; requires
  equal element count (provably, unless symbolic).
- `PERMUTE(order)` — axis permutation (transpose); `order` must be a permutation.
- `EXPAND(prepended_shape)` — add leading broadcast axes of the given sizes
  (stride-0 axes); output shape is `prepended + src.shape` (ops.py:399).
- `PAD((before,after) per axis)` — grow shape; padded region reads a fill value
  (`0`, dtype-min for max-pool, or `Invalid` which gates the load in codegen).
- `SHRINK((offset,size) per axis)` — crop/strided window; the workhorse for
  slicing, pooling windows, and conv taps.
- `UNSHARD(axes)` — movement-like op that *joins* per-device/per-thread shards
  back into one logical tensor (cross-device and in-kernel fragments);
  ops.py:413, l.652-664. Irrelevant to LeCNN except as the inverse of a split.

Movement ops are pure shape/index arithmetic on the parent. They only become real work when a consumer needs a materialised, contiguous buffer (see §4). Adjacent movement ops are algebraically merged (`tinygrad/uop/movement.py:5-31`: merge SHRINKs, merge RESHAPEs, merge PERMUTEs, drop no-ops).

### 1.2 ALU ops (elementwise math; `GroupOp.ALU`, uop/__init__.py:97-103)

Unary: `EXP2` (2^x), `LOG2`, `SIN`, `SQRT`, `RECIP` (1/x), `NEG`, `TRUNC` (trunc-to-int semantics; float transcendentals are decomposed later if the renderer lacks them).

Binary: `ADD`, `SUB`, `MUL`, `DIV` (float), `FDIV` (floor-divide, result float),
`MOD`, `TRUNCDIV`, `TRUNCMOD`, `MAX`, `POW`, `SHL`, `SHR` (int shifts), `XOR`,
`OR`, `AND`, comparisons `CMPLT`, `CMPNE`, `CMPEQ` (result dtype bool),
`THREEFRY` (integer hash used for Philox-style RNG).

Ternary: `WHERE(cond, x, y)` (select; cond must be bool), `MULACC(a,b,c)` = a*b+c (fused multiply-add exposed as a primitive so renderers can emit FMA / WMMA-accumulate).

Key grouping facts (uop/__init__.py:101-137): `ALU = Unary ∪ Binary ∪ Ternary`; binary/ternary are *broadcastable* (right-aligned shape broadcast, ops.py:97-109);
`Reduce = {ADD, MUL, MAX}` is the only set allowed as a reduction op (l.133);
`Commutative`/`Associative`/`Idempotent` sets drive rewrite rules. There is no
`MIN` primitive — min is `-MAX(-x)` by construction in the mixins.

### 1.3 Reduce ops

- `REDUCE(op, num_leading_axes)` — reduce the first `num_leading_axes` axes of
  its (already permuted) input with `op ∈ {ADD, MUL, MAX}`; output shape drops
  those axes (ops.py:414-418). `identity_element` (ops.py:67) gives the seed:
  `ADD→0, MUL→1, MAX→dtype.min`.
- `ALLREDUCE(op, devices)` — same reduction across devices (multi-GPU shard join).

Everything higher-level (sum, mean, max-pool, conv's accumulation, softmax, norms, losses) is `REDUCE` over some `ADD/MUL/MAX` plus movement ops (§2).

### 1.4 Load/store, buffers, consts

- `CONST(value)` — scalar constant; dtype derived from the Python type
  (ops.py:184-190), with a special `Invalid` value that poisons/gates loads
  (used for padded-out-of-bounds lanes; symbolic.py:65-68).
- `LOAD(indexed_buffer[, gate])` — read from memory into the ALU domain.
- `STORE(dst_index, value[, gate])` — write; the only side-effecting data op
  (`GroupOp.Effect = {STORE, CALL, BARRIER}`, uop/__init__.py:121).
- `INDEX(buffer, idx...)` — a buffer view at a symbolic index tuple; movement
  ops on an INDEX are pushed into the index arithmetic instead of copying
  (`codegen/prepare.py:72-100`, `pm_mops`).
- `BUFFER` / `ALLOC` / `EXTERN` — storage definitions: bound buffer, fresh
  unbound allocation, externally-linked storage (uop/__init__.py:19-20). All
  carry a `ParamArg` (ops.py:27-50): slot, dtype, addrspace, device, optional
  image shape / real `Buffer`.
- `PARAM` / `REFPARAM` — kernel arguments (by value / by reference-to-buffer).
- `STACK` — build a vector/tuple of child values (also how shapes and
  vectorised lanes are represented); `INDEX` into a `STACK` selects a lane.
- `STAGE(value, ranges..., opts)` — *the* materialisation marker: "compute this
  into storage of `opts.addrspace` (GLOBAL/LOCAL/REG) now". Inserted by the
  scheduler (§4) and lowered to `STORE`+`LOAD` pairs or local-memory buffers.
- `COPY` — cross-device transfer (never same-device; same-device is `STAGE`).
- `CONTIGUOUS_BACKWARD`, `DETACH` — autograd-only markers (detach gradient;
  force a copy in the backward pass only). No forward kernel.
- `GETADDR` — device address of a buffer as an integer (HCQ/host kernels).

### 1.5 Cast/bitcast and vector/matrix ops

- `CAST(dtype)` — numeric conversion (arg = target dtype, ops.py:181-183).
- `BITCAST(dtype)` — reinterpret bits; shape-changing when itemsize changes
  (ops.py:380-386). Used for F16↔F32 packing tricks and bool-as-u8 storage.
- `WMMA(a, b, acc, arg)` — tensor-core warp matrix-multiply-accumulate on
  register tiles (ops.py:613-615); output dtype = acc dtype.
- `MULACC` (above) is the scalar/tile fallback shape of the same idea.

### 1.6 Control-flow / program-structure ops (codegen IR, not tensor IR)

These appear only after scheduling lowers a tensor graph into a kernel program (`GroupOp` in uop/__init__.py:109-114; `full_rewrite_to_sink`, codegen/__init__.py:275-398):

- `RANGE(axis_type, axis_id)` — a loop/`SPECIAL` dimension; `AxisType` =
  `DEVICE, GLOBAL, LOCAL, WARP, WEAK, LOOP, UPCAST, PLACEHOLDER` (ops.py:18-24).
  `WEAK` ranges are the not-yet-assigned logical iteration space of a kernel;
  codegen turns them into GLOBAL (thread grid), LOCAL (workgroup), UPCAST
  (per-thread unrolled), or LOOP.
- `SPECIAL` — hardware `gidx/lidx` range after lowering (`codegen/gpudims.py`).
- `BARRIER`, `IF`/`ENDIF` (gated stores on backends without predication),
  `END` (close ranges), `BACKEDGE` (while-loop form), `AFTER` (ordering edge:
  "consumers run after these producers" — the scheduler's dependency glue,
  uop/__init__.py:33), `SINK` (kernel body root), `CALL` (kernel invocation
  with buffer args), `PROGRAM`/`LINEAR`/`SOURCE`/`BINARY` (compiled kernel
  pipeline stages), `NATIVE` (backend-specific intrinsic snippet, e.g. atomics
  in the embedding backward kernel, nn/__init__.py:354), `NOOP`,
  `REWRITE_ERROR`, `PYLITERAL` (pattern-matcher literal leaves).

Takeaway for LeCNN: the *tensor-level* primitive set a frontend needs is small — 5 movement ops + ~25 ALU ops + 1 reduce + cast/bitcast + const/load/store. Everything else is codegen plumbing that a Vulkan backend would generate directly (workgroup dims, barriers, subgroup intrinsics) instead of naming.

## 2. How high-level calls decompose

All of these are plain Python in the mixins over the primitives above; there is no conv/pool opcode anywhere. `nn/__init__.py` layers are equally thin:
`Conv2d.__call__` is one line delegating to `Tensor.conv2d`
(nn/__init__.py:110); `Linear` is `x.linear(w.transpose(), b)` (l.178);
`BatchNorm` computes stats with `mean`/arithmetic then calls
`x.batchnorm(...)` (l.52-60); losses in `mixin/op.py` are compositions of
`log/exp2/recip/sum/where` (e.g. binary cross-entropy l.1741,
`sparse_categorical_crossentropy` l.1775-1782).

### 2.1 `_pool` — the shared window-view primitive

`MovementMixin._pool(k, stride, dilation)` (`mixin/movement.py:605-623`) turns
*any* sliding-window op into pure views: `repeat` (reshape+expand), `shrink_to`,
`reshape` (split each spatial axis into `(window, positions, stride)`), more
`shrink_to`s to drop the stride lane, then `permute` to move window axes last.
Zero kernels, zero copies — the output is a view whose window axes are exactly the axes a following `REDUCE` will consume. `unfold` is `_pool` + permute (l.648). Padding for pooling/conv is applied *before* `_pool` via `PAD` (with dtype-min fill for max-pool, 0 otherwise).

### 2.2 `conv2d` = pad + `_pool` view + broadcast MUL + REDUCE(ADD)

`mixin/op.py:1616-1624`:

```python
x = self.pad(padding_)._pool(HW, stride, dilation)          # view: (bs, cin, oyx..., kh, kw) x = x.reshape(bs, groups, cin, 1, *oyx, *HW) \
     .expand(bs, groups, cin, rcout, *oyx, *HW) \            # EXPAND: broadcast over cout
     .permute(...)                                           # (bs, groups, rcout, oyx, cin, HW)
ret = (x * weight.reshape(1, groups, rcout, *[1]*len(oyx), cin, *HW)) \
        .sum([-1-i for i in range(1+len(oyx))], keepdim=True) # REDUCE ADD over cin,HW
return ret if bias is None else ret.add(bias.reshape(1,-1,1,1))
```

So a conv is: one `PAD` view, one `_pool` view chain, one broadcast `EXPAND`, one elementwise `MUL` (with a reshaped-weight view), one `REDUCE(ADD)`, one broadcast `ADD` for bias. The *kernel* work is the MUL+REDUCE; everything else is index arithmetic that codegen folds into the load addresses (see §4). Variants confirm the pattern: Winograd (`mixin/op.py:1445-1481`) is the same primitives with two separable constant-matrix transforms (expressed as broadcast CONST `MUL`+`ADD` over permuted views) around a smaller GEMM-shaped reduce; `conv_transpose2d` (l.1652-1663) is reshapes/pads/shrinks + a plain
`conv2d`; `image_conv2d` (l.1500-1581) pre-packs NHWC views then does
`(x*w).sum((-4,-3,-2,-1))`.

### 2.3 `max_pool2d` / `avg_pool2d` = pad + `_pool` view + REDUCE

`mixin/op.py:1391-1392`: `pooled = self.pad(pads, value=dtype.min)._pool(k,s,d);
return pooled.max(axis)` — i.e. `REDUCE(MAX)` over the window axes. Avg-pool (l.1345-1352) is `REDUCE(ADD)` then divide by the count; with
`count_include_pad=False` it pools a ones-tensor the same way and divides
elementwise. Global average pooling is just `mean(axis=(H,W))` — one REDUCE.

### 2.4 Activations and norms = ALU chains (+ REDUCE for stats)

- `relu` = `(self > 0).where(self, 0)` — `CMPLT`+`WHERE` over a CONST
  (`mixin/elementwise.py:686`). `relu6`, `hardswish`, `hardsigmoid` similarly
  compose `MAX`/`WHERE`/add/mul (l.700-729). Sigmoid is
  `(1 + (x * -1/log2(e)).exp2()).reciprocal()` (l.698) — hence `EXP2`/`RECIP`
  as primitives instead of a sigmoid opcode.
- `batchnorm` (mixin/op.py:1714-1719): `(x - mean) * invstd * weight + bias`
  with per-channel reshapes to `(1,C,1,1)` — four broadcastable ALU ops.
  Training-mode stats in `nn.BatchNorm.calc_stats` (nn/__init__.py:41-50) are
  two `REDUCE(ADD)`s (mean, then mean of squares of centred x) — two full
  passes, explicitly noted in the code comment.
- `layernorm`/`rmsnorm` (mixin/op.py:1680-1697): `mean` REDUCE + sub +
  `square().mean().add(eps).rsqrt()` + mul. `GroupNorm`/`InstanceNorm` are
  `reshape → layernorm → reshape` + broadcast affine (nn/__init__.py:201-234).
- Losses: softmax-cross-entropy stacks `log_softmax` (max-REDUCE, sub, EXP2,
  sum-REDUCE, LOG2), one-hot via `WHERE`, then a final sum (l.1775-1782).

**Pattern:** the *only* ops that ever force a kernel boundary are `REDUCE` and materialisation points (§4). Elementwise ALU chains (bias add, relu, scale, batchnorm affine) are free to fuse into the surrounding kernel as epilogue/ prologue arithmetic — in tinygrad they fuse *automatically* because they are just DAG nodes between the reduce and the store.

## 3. The JIT model (`TinyJit`)

`tinygrad/engine/jit.py`. Three-call lifecycle (`_TinyJit.__call__`, l.119-169):

1. **Call 1 (`cnt==0`, "ignore")**: run the Python function normally, realise
   outputs. No capture.
2. **Call 2 (`cnt==1`, "capture")**: re-run with `capturing.append(self)`
   (l.132). During capture, `Tensor.realize` (`tensor.py:276-279`) does not
   execute; instead each export is recorded via `add_export`
   (jit.py:103-105): the graph is lowered to a `LINEAR` program (the scheduler
   output, §4) with `NO_MEMORY_PLANNER=1`. Then:
   - bound `Variable`s are frozen to their capture values, *except* input
     variables which stay symbolic (l.142);
   - non-input storage becomes fresh `ALLOC`s (l.152) — the plan owns its
     intermediates; input buffers become `PARAM`s (l.153), captured/live
     buffers become `EXTERN`s (l.154);
   - `compile_linear(memory_plan_rewrite(linear), beam=JITBEAM, cache=SCACHE>=2)`
     (l.157) compiles every kernel (with BEAM search if enabled) and runs the
     memory planner that assigns offsets into a shared arena;
   - an optional `prune` pass (l.144-146, `prune_exports` l.14-27) runs kernels
     whose outputs are not reachable from the returned tensors once, at capture
     time only, and drops them from the plan.
3. **Calls ≥3 (`cnt>=2`, "exec")**: `CapturedJit.__call__` (l.59-72) links the
   cached `LINEAR` to the *new* input buffers and runs it. No Python-level
   graph traversal, no re-scheduling, no re-compilation.

Static-graph assumptions (enforced, not just hoped):

- **Same argument names** (l.163) and **same input views**: `_prepare_jit_inputs`
  (l.76-93) replaces every storage an input reaches with an `EXTERN` slot and
  records `(view, bound-variables)` per input (`expected_input_info`, l.92);
  a mismatch raises `JitError` (l.164-165). Different *values* are fine;
  different shapes/view-structure are not — unless the difference is a bound
  `Variable` (symbolic dimension), which stays symbolic in the compiled kernels
  and is supplied per-call via `var_vals` (l.70-71).
- **Inputs must already be realised buffers** (l.83: "JIT inputs must be real
  buffers; use .clone()"), and **no duplicate/aliased inputs** (l.87). Aliasing
  that appears *later* (an input buffer that is also a captured intermediate)
  is handled by an explicit staging copy (l.62-65).
- **Return must be Tensors/tuples/dicts of Tensors** (l.31-36, checked at
  capture). Scalar/control-flow returns are rejected.
- **No nested TinyJit** (l.130), duplicate inputs rejected (l.87).
- The captured plan is a *closed buffer set*: intermediates are plan-owned
  `ALLOC`s with planner-assigned offsets; only `PARAM` (inputs), `EXTERN`
  (held live buffers), and scalar `Variable`s vary per call (l.147-158).
  `free_intermediates` (l.74) drops the linked form but keeps the compiled
  linear.

Per-shape caching: there is exactly **one** `CapturedJit` per decorated function instance. A new input shape whose *view structure* or bound-variable set differs fails the `expected_input_info` check — the user must call
`.reset()` (l.107-110, zeroes the counter so the next two calls re-capture).
Symbolic shapes (`Variable`) give shape-genericity *within* one capture: the kernels are compiled with `vmin/vmax` ranges and re-bound per call. This is the same keying idea as tinygrad's schedule cache (§4): the *body hash* plus config decides reuse; runtime values never do.

For LeCNN the analogy is direct: LeCNN's graph is already static (nodes + slots, `include/lecnn/graph.h:19-44`), shapes are inferred per-execute (`src/core/executor.c:151-155`), and dispatch decisions (which conv shader, scratch conversions, buffer acquire/release) are re-derived every run. TinyJit's contribution is the *discipline*: capture once under a shape/view key, freeze intermediates into a planned arena, replay with only input-buffer and scalar substitutions.

## 4. The scheduler: fusion and materialisation points

Pipeline: `Tensor.realize`/`Tensor.export` (`tensor.py:276-279`) →
`create_linear` (`codegen/__init__.py:718-738`) →
`lower_sink_to_linear` (l.623-649) → `prepare_rangeify` →
`get_kernel_graph` (`codegen/rangeify.py:192-204`) → `create_schedule`
(codegen/__init__.py:550-604) → `LINEAR` (ordered `CALL`s) →
`compile_linear` → `run_linear` (`engine/realize.py:229-234`).

### 4.1 `get_kernel_graph` (the fusion decisions), rangeify.py:192-204

1. `count_uses` (l.72-88) walks the DAG backwards assigning each node a "use":
   - the *root* sink is a use; movement ops and `REDUCE` are always distinct
     uses (a reduce boundary is a fusion boundary — you cannot fuse *through*
     a reduction into its producer, only into its consumer epilogue);
   - if a node receives **>1 distinct use**, it is *staged* (materialised):
     `x.stage(StageOpts(..., removable=True))` (l.77). This is the classic
     "fan-out ⇒ realise" rule, with a refinement: a use that arrives through a
     *broadcastable* op with ≥2× the numel does not count as a distinct use
     (l.81) — broadcasting a producer into a bigger consumer is free.
   - `STAGE`s on 0-dim (scalar) values are dropped at the end (l.88).
2. `pm_insert_stages` (l.90-92) rewrites staged nodes into consumers.
3. `pm_add_ranges` + `pm_convert_index_to_where` (l.21-26, 57-62): every store
   and reduce gets fresh `RANGE`s; `PAD`/`STACK` indexing becomes gated
   `WHERE`s (out-of-bounds lanes read as Invalid/0) — padding costs a predicate,
   not a kernel.
4. `pm_push_ranges` (l.28-36): ranges are pushed *through* elementwise ops and
   movement ops to the leaves (loads), and reduce-ranges are hoisted out of
   the index. This is what makes a whole elementwise chain collapse into one
   index expression per load.
5. `pm_count_buffers` (l.109-119) enforces a per-kernel buffer limit
   (`MAX_KERNEL_BUFFERS`, default 0 = unlimited except WebGPU's 8, l.100):
   a `STAGE` feeding >3 buffers (or a reduce) is made non-removable (a hard
   boundary), and an elementwise op exceeding the limit splits its inputs via
   `split_graph` (l.94-98) — each split input becomes its own kernel.
6. `pm_stage_to_store` (l.126-147) turns global `STAGE`s into `ALLOC`+`STORE`
   (a real kernel boundary), inlines removable stages by substitution, and
   fixes store hazards (a store into a buffer also read by the same kernel
   forces the source to be staged first, l.132-138).
7. `pm_split_kernels` (l.165-175): each store/end becomes a `SINK` +
   `KernelInfo`, its buffer args become `CALL` args. One kernel per store.

`create_schedule` then topologically orders the `CALL`s by RAW/WAR deps through
`AFTER` states (codegen/__init__.py:550-604) into the `LINEAR` list. A memory
planner (`codegen/memory.py:memory_plan_rewrite`) assigns `ALLOC` offsets so non-overlapping intermediates share arena storage.

Explicit user-forced boundaries: `.contiguous()` inserts a non-removable
`STAGE` (`mixin/elementwise.py:64-70`); `.realize()` runs the plan up to that
point; assign/`AFTER` chains and cross-device `COPY`s are hard boundaries; custom kernels (`nn/__init__.py:357`, `Tensor.custom_kernel`) are boundaries by construction. Two more codegen-time splits: `split_reduceop` (`codegen/prepare.py:105-127`) — when a reduce's input is large (`REDUCEOP_SPLIT_THRESHOLD`) and outputs are few, the reduction is split into two kernels (partial reduce per split factor ≤256, then a final reduce), trading an extra kernel for occupancy; and copy kernels between devices are lowered to bulk `STORE` calls (`simplify_copy_kernel`, codegen/__init__.py:668-688).

### 4.2 Kernel count for conv+relu+pool

Take `x.conv2d(w,b).relu().max_pool2d(2)` on one device, single use at each stage, no `.contiguous()`:

- Conv body: broadcast `MUL` + `REDUCE(ADD)` + bias `ADD` + relu
  (`CMPLT`+`WHERE`) are all one DAG whose only boundary is the final store ⇒
  **1 kernel** (the relu fuses as epilogue *after* the reduction).
- Max-pool: `PAD` view + `_pool` view + `REDUCE(MAX)` reading the conv output
  ⇒ **1 kernel**.
- **Total: 2 kernels.** Variants that change the count:
  - relu *after* pool ⇒ still 2 (pool kernel gains the epilogue).
  - conv output also consumed elsewhere (skip connection) ⇒ conv output is
    staged (fan-out rule) — still 2 kernels, but the conv output is now a real
    buffer the pool reads (it already was). Fan-out only adds a kernel if the
    staged value is *not* already a store output.
  - `.contiguous()` between conv and pool, or a `reshape` that codegen cannot
    push through ⇒ +1 copy-ish kernel.
  - very large reduction (e.g. 512-channel conv on a small spatial map) ⇒
    `split_reduceop` may make conv+pool = 3 kernels (two-phase reduce).
  - batchnorm *training* stats add 2 reduce kernels before the affine —
    the affine itself (sub/mul/add) fuses into the conv epilogue for free,
    which is exactly the fusion LeCNN creates manually with its conv epilogue.

The general rule LeCNN can copy: **elementwise ALU between two reduces fuses into either side; a reduce is a boundary on its reduction axis but not on its output axes; fan-out and explicit realise/contiguous are the only other boundaries.**

## 5. Codegen heuristics worth stealing

Per-kernel optimisation happens in `full_rewrite_to_sink` (codegen/__init__.py:275-398): movement-op elimination (`pm_mops`), range splitting/flattening, symbolic simplification, then `apply_opts` — either BEAM search (`codegen/opt/search.py`, timed candidate evaluation) or
`hand_coded_optimizations` (`codegen/opt/heuristic.py:8-184`). The opt
vocabulary is tiny (`codegen/opt/__init__.py:6-7`): `TC` (tensor cores),
`SPLIT(axis, size, axis_type)` with `axis_type ∈ {GLOBAL, LOCAL, WARP, UPCAST,
LOOP}`, `PADTO`, `SWAP`. Everything is "split this logical axis this way".

`hand_coded_optimizations` rules (heuristic.py), in priority order:

1. **Tensor cores first** (l.28-44): if the kernel is a single-reduce
   `LOAD·LOAD` pattern, try `WMMA` tiling; then upcast N (by 5/4/3/2), split
   local N, upcast M — but only if enough globals remain (`TC_MIN_GLOBALS`).
2. **Matvec special case** (l.62-78): for `ADD`-reduce of a product of two
   indexed loads with a shared memory, split reduce axis into `LOCAL`
   (8 threads/row), global axis into `LOCAL` blocks (4) and `UPCAST` rows (4).
3. **Group-for-reduce** (l.81-89): if the product of upcastable (non-reduce,
   non-global) dims ≤ 2048 (240 on QCOM), split the first reduce axes into
   `LOCAL(16)` with grouping — partial reduces land in local memory and are
   combined by the workgroup (§5.1). This *ends* optimisation for the kernel.
4. **Masked-axis upcast** (l.93-109): small (≤7) axes that appear in a
   `WHERE`/validity gate (e.g. from `STACK`/pad) are upcast wholesale
   (product cap 49), since predicated lanes are cheap per-thread.
5. **Greedy upcast loop** (l.111-137): while total shape ≥1024 and upcast size
   <32 (scalar/vector budget), pick the axis whose upcast factor (3 or 4)
   minimises index-arithmetic cost — scored by counting strides over all
   buffers' index expressions (l.121-131). This is a *cost model over index
   expressions*, not a fixed rule.
6. **Reduce unroll** (l.139-150): if the last reduce axis ≤32, upcast it fully
   (loop fully unrolled); ≤3 on two axes ⇒ unroll both; divisible by 4 ⇒
   upcast 4.
7. **Fallback upcast** (l.152-154): if nothing is upcast and the last axis is
   divisible by 4, upcast 4 — ensures vectorised loads where legal.
8. **Local (workgroup) sizing** (l.156-182): non-QCOM path — rank candidate
   axes by "is this axis absent from some buffer's index" (expand/broadcast
   axes first: those threads only redo ALU, no extra memory traffic), then
   greedily assign sizes from {32 (axis0), 16, 8, 4, 3, 2} with total local
   size ≤128, at most 3 local axes. QCOM path targets 32-128 threads/group.

### 5.1 How ranges become hardware dims

`AxisType` ordering (ops.py:18-24) is the contract: `GLOBAL` and `LOCAL` are
hardware grid dims, `WARP` is subgroup-parallel, `UPCAST` is per-thread unrolled lanes, `LOOP` is a sequential loop, `WEAK` is undecided.
`group_gpudims` (`codegen/gpudims.py:44-85`) maps WEAK/GLOBAL/LOCAL ranges onto
≤3 hardware axes per class under the renderer's `global_max`/`local_max` (`renderer/__init__.py:115-116`; e.g. CUDA `local_max=(1024,1024,64)`, cstyle.py:425-426), grouping adjacent axes by multiplication when they fit (`_group_dims`, gpudims.py:9-16) or splitting one axis across two hardware axes (`_split_dims`, l.18-26). Stores that don't cover a local axis get an
`Invalid` mask so only lane 0 writes (gpudims.py:76-82).

### 5.2 Reduce lowering and local memory

`lower_reduce` (codegen/__init__.py:195-206) turns a `REDUCE` into an
accumulator in registers (`ALLOC REG`, seeded with `identity_element`), looping/storing per range. `fix_group_for_reduce` (l.160-172) is the workgroup-reduce pattern: the LOCAL/WARP part of the reduction is staged into a `LOCAL`-addrspace buffer indexed by the local ranges, barrier'd, then the remaining (WEAK) part reduces those partials — the classic two-level reduce, generated rather than hand-written. `pm_add_local_buffers` (l.231-240) turns any `STAGE` with `AddrSpace.LOCAL` into a real shared-memory buffer; implicit
`BARRIER`s are inserted by RAW/WAR analysis on local stores/loads
(l.249-273). `memory_coalescing` (late/coalesce) rewrites index expressions so consecutive lanes hit consecutive addresses and combines lanes into vector loads where the renderer supports float4 (`supports_float4`, renderer/__init__.py:111).

Backends (just existence, per brief): `tinygrad/renderer/` has C-style (OpenCL, CUDA, HIP, Metal, WGSL-for-WebGPU, Clang/TCC), PTX, LLVM IR, x86 ISA, and NIR (Mesa/Vulkan — `NIRRenderer`, nir.py:116) renderers, all deriving from one `Renderer` base (renderer/__init__.py:106-132) that supplies limits (`global_max`, `local_max`, `shared_max=32768`, tensor-core tiles) and
`code_for_op`. There is no Vulkan/SPIR-V renderer in this checkout; NIR is the
Vulkan-adjacent path.

## 6. Mapping table: tinygrad primitive → LeCNN status

LeCNN today (verified in-repo): graph of 8 node ops (`include/lecnn/graph.h:8-17`: CONV2D, RELU, PIXELSHUFFLE, ADD, LEAKY_RELU, MUL, CLAMP, CONCAT); tensors are contiguous NCHW with a `strides` field that is always recomputed contiguous (`include/lecnn/tensor.h:49`, comment "element strides, contiguous NCHW"); executor re-infers shapes and re-derives dispatch per node per run (`src/core/executor.c:145-155, 175-490`), with fused conv epilogues (bias+relu in-shader, e.g. executor.c:417-420) and workarounds where fusion is missing (copy-then-relu at l.423-434, dtype scratch conversions at l.208-221, per-batch `vk_copy_region` concat at l.464-469). Add/Mul require *identical* shapes — no broadcast (executor.c:74-76, `memcmp` of shapes).

| tinygrad primitive (§1) | LeCNN equivalent / gap |
|---|---|
| `RESHAPE` | Missing as a view. No reshape node; shape changes only via op-specific inference (`infer`, executor.c:56-88). **Needs work: view metadata.** |
| `PERMUTE` | Missing. PixelShuffle is a copy kernel (`shaders/pixelshuffle/pixelshuffle.comp`, executor.c:437-440) where tinygrad does reshape+permute+reshape views. **Needs work.** |
| `EXPAND` (broadcast) | Missing. ADD/MUL require equal shapes (executor.c:76). Bias is special-cased inside conv shaders instead of being a broadcast add. **Needs work: broadcastable elementwise.** |
| `PAD` | Partial: conv zero-pad is index logic inside conv shaders (pad_h/pad_w scalars). No general pad view/op; no pad-with-value. **Partial.** |
| `SHRINK` (slice/crop/window) | Missing as a view. Pooling windows, crops, and strided slices have no representation. **Needs work (with pooling, §2.3).** |
| `_pool` view chain | Missing — no pooling op at all in the graph enum. **Needs work: POOL node = PAD+SHRINK-view+REDUCE.** |
| `ADD`, `MUL` | Present (`LECNN_OP_ADD/MUL`, equal-shape only, own dispatch each). |
| `MAX` (binary) | Missing as an op; would fall out of a max-pool REDUCE or a `WHERE` chain. **Small add.** |
| `CMPLT/CMPEQ/CMPNE` | Missing publicly; exists inside relu shaders as `x>0` tests. **Only needed if user ALU chains are exposed.** |
| `WHERE` | Missing as an op; relu/clamp shaders inline the select. LeakyReLU = `WHERE` with scaled arm (`alpha` param, graph.h:31). **Fold into epilogue descriptor (rec. 3).** |
| `SUB`, `DIV/FDIV`, `MOD`, shifts, `XOR/OR/AND`, `POW`, `THREEFRY` | Missing; not needed for inference CNNs except SUB/DIV for norms/losses (training). **Defer.** |
| `EXP2`, `LOG2`, `SQRT`, `RECIP`, `SIN`, `NEG`, `TRUNC` | Missing. `NEG` trivial; `RECIP`+`SQRT` needed for RMSNorm-style ops; transcendentals only for losses/softmax. **Add RECIP/SQRT/EXP2 only with a norm/softmax node.** |
| `REDUCE(ADD/MUL/MAX)` | Missing as a primitive. Conv accumulation is internal to conv shaders; there is no generic reduce kernel, hence no pooling/global-avg/norm-stats. **Needs work: REDUCE kernel family (rec. 4).** |
| `MULACC` | Present implicitly: every conv/GEMM shader is mul-acc over K. No scalar form. OK as-is. |
| `WMMA` | Present for FP16 coop-matrix GEMM path (executor.c:222-240, `gemm_coop_*` shaders), gated on shape divisibility. Equivalent in spirit. |
| `CAST` | Present as separate convert shaders (`convert_f16_to_f32.comp` etc.) + scratch-buffer dance in executor (l.208-221, 474-478). Works, but costs full passes; tinygrad fuses casts into consumers. **Improve: fuse into conv prologue/epilogue.** |
| `BITCAST` | Missing; relevant for packed INT4/FP4 handling (currently manual nibble packing, executor.c:309-325). **Optional.** |
| `CONST` (incl. Invalid gating) | Partial: scalar params on nodes (`alpha/beta`, graph.h:31-32); no gated-lane concept — padding handled per-shader. OK for fixed shaders. |
| `LOAD`/`STORE`/`INDEX` | N/A at LeCNN's level: shaders hand-code indexing. The *idea* (movement→index arithmetic, `pm_mops`) is rec. 1. |
| `STAGE` / materialisation points | Partial/explicit: `last_use` freeing (executor.c:132-140, 479-489) is a manual liveness pass; buffer pool acquire/release per node. No notion of "removable stage" (fuse unless fan-out). **Needs work: fusion analysis (rec. 3).** |
| `CONTIGUOUS` (explicit realise) | Implicit: every node output is a fresh contiguous buffer. No cheap "already contiguous ⇒ no-op" check exposed to users. Tied to rec. 1. |
| `BUFFER/ALLOC/EXTERN`, memory planner | Buffer pool exists (`vk_buffer_acquire/release`), weights cached by version (executor.c:92-103) — TinyJit-like holding *except* intermediates are acquired/freed per node every run, never planned as arena offsets. **Needs work: planned arena per captured plan (rec. 2).** |
| `COPY` | Present: `vk_copy_device`, `vk_copy_region` (executor.c:426, 465-469), plus PixelShuffle/Concat as manual copies. tinygrad lowers contiguous copies to bulk transfers and *eliminates* view-only copies. **Improve via views (rec. 1).** |
| `RANGE`/`SPECIAL` (GLOBAL/LOCAL/UPCAST/LOOP) | Implicit in hand-written shaders: each `.comp` hardcodes its workgroup size and grid math. No shared vocabulary or per-shape adaptation. **Needs work: heuristic table (rec. 5).** |
| `BARRIER`, `IF`, `END/BACKEDGE` | Inside shaders only (subgroup ops/barriers in coop-matrix kernels). Fine. |
| `STACK` | Missing; LeCNN nodes have ≤2 inputs (+weight/bias slots, graph.h:21-24). Concat-of-2 hardcodes a binary tree. **Low priority unless multi-input elementwise is wanted.** |
| Symbolic shapes (`Variable`, vmin/vmax) | Missing: shapes are concrete `int64_t` per execute; any shape change re-runs inference+dispatch. tinygrad's capture tolerates Variable-varying dims. **Optional: key the plan cache by shape tuple instead (rec. 2).** |
| `CALL`/`PROGRAM`/`LINEAR` execution plan | Missing: executor walks nodes and dispatches imperatively; a Vulkan command buffer *is* recorded per execute (`vk_batch_begin/end`, executor.c:163, 493) but rebuilt, with per-node buffer acquire/release and weight uploads, every call. **The main borrow: capture+replay (rec. 2).** |

## 7. Top 5 recommendations for LeCNN (prioritised)

### R1. View-based reshape/transpose/shrink/pad metadata (biggest win, medium effort)

Add `offset + shape + strides + layout` view descriptors on tensor slots (`lecnn_tensor` already carries `strides[]`, tensor.h:49 — stop forcing it contiguous). Implement `RESHAPE`, `PERMUTE`, `SHRINK` (slicing/crop/pool windows), `PAD`, and `EXPAND`/broadcast as *metadata-only* graph edges; materialise (a real copy/convert kernel) only when a consumer's shader cannot consume the view or when the view is non-contiguous and the consumer requires contiguity. Mirror tinygrad's three rules: adjacent views compose (movement.py:5-31), views fold into consumer index arithmetic (prepare.py:72-100 `pm_mops`), and a view of a contiguous buffer that is itself contiguous is free (`contiguous_view`, ops.py:888-909;
`contiguous_mops_to_view`, codegen/__init__.py:690-715 — including the
"don't view storage the same function writes" hazard rule, l.694). Payoff: PixelShuffle becomes reshape+permute+reshape (no kernel when the consumer is a conv that can read the permuted indexing), transposes for 1×1-conv-as-GEMM become free, NHWC becomes a view not a repack, and Concat can often be *avoided* by shrinking consumer reads. This is the prerequisite for R3/R4.

### R2. Capture-once / replay-many execution plans (TinyJit discipline)

Split `graph_execute_impl` into capture + replay. Capture (keyed by graph identity + input/weight shapes + dtypes + device capability flags, mirroring jit.py `expected_input_info`, l.92/164): run shape inference once, choose per-node shader variants once (today: the executor.c:222-408 decision tree re-runs every call), assign *all* intermediate slots offsets in one planned arena (reuse liveness from `last_use`, executor.c:132-140, but plan offsets instead of acquire/free per node), record one Vulkan command buffer (or a descriptor list: pipeline + buffer bindings + push constants) per node. Replay: bind the caller's input buffer and any changed weights (version check already exists, executor.c:92-103), submit the recorded buffer. Shape/view mismatch vs the key ⇒ recapture (equivalent of TinyJit's reset, jit.py:107-110). Also adopt the "prune" idea (jit.py:14-27): nodes not reachable from the graph output run once at capture, not per replay. Expected savings: all per-node host decision/upload/alloc overhead on repeated inference (the common case for a static-graph inference framework), plus predictable memory footprint.

### R3. ALU epilogue/prologue fusion descriptor (generalise the conv epilogue)

tinygrad gets bias+relu+scale+batchnorm-affine fusion *for free* because they are ALU DAG nodes around a REDUCE (§2.4, §4.2). LeCNN fuses only
`bias + optional relu` inside conv shaders (graph.h:30) and pays a separate
copy+dispatch for standalone RELU/LEAKY/CLAMP (executor.c:423-434 — note the extra device copy when `in != out`, l.426). Replace the `relu` flag with a small fixed epilogue descriptor on every producing node:
`{add(bias or scale), mul(scale), max0 / leaky(alpha) / clamp(lo,hi),
cast-out}` evaluated in-shader before the store; and a matching prologue (absorb a preceding elementwise node into its consumer when single-use — tinygrad's fan-out rule, rangeify.py:72-88). Standalone elementwise nodes then survive only when fan-out, shape change, or a hard boundary forces them. This deletes most RELU/CLAMP dispatches and the copy-then-activate path, and makes "conv + batchnorm(inference) + relu" one kernel — which is also *exactly what tinygrad emits* (§4.2).

### R4. A REDUCE kernel family: pooling, global average, norm stats

tinygrad has no pool/norm opcode either — it has `REDUCE` (§1.3, §2.3) plus the `_pool` view (movement.py:605-623). For LeCNN: add `LECNN_OP_POOL2D` (max/avg, kernel/stride/dilation/pad) implemented as: PAD-view (or in-shader bounds check with dtype-min/0 fill, cf. mixin/op.py:1391) + window index math + per-output reduction; and `LECNN_OP_REDUCE` (axis mask, ADD/MAX) for global-average-pooling and inference-time statistics. Two codegen patterns to copy: (a) group-for-reduce — when the reduction axis is big and outputs are few, split the reduce across the workgroup into local memory then combine (codegen/__init__.py:160-172), and split-reduce into two kernels past a size threshold (prepare.py:105-127); (b) unroll small reductions fully in-shader (heuristic.py:139-150) — a 2×2 or 3×3 pool should never see a loop. Global-avg-pool before a Linear is then one REDUCE(ADD)+div, replacing any hand-rolled sequence.

### R5. A per-kernel heuristic table (workgroup / upcast / vectorize), BEAM later

LeCNN's shader zoo (dozens of `gemm_*`/`conv_*` variants chosen by shape guards in executor.c) is the manual equivalent of tinygrad's opt search. Lightweight borrow, in order: (1) encode the existing shape guards as a *table* keyed by (op, dtype pair, K/C/HW divisibility, groups) → shader + workgroup size + upcast factor, so selection is data, not a 400-line if-cascade; (2) adopt tinygrad's two cheap rules where shaders allow — upcast the innermost axis by 4 when divisible (vectorised loads; heuristic.py:152-154) and unroll ≤32-wide reductions (l.139-150); (3) size workgroups by the "expand-axis-first, total ≤128" ranking (l.173-182) for the generic elementwise/reduce kernels from R3/R4; (4) only if profiling demands it, add an offline BEAM-style search (opt/search.py) that times candidate (SPLIT) assignments per shape key at capture time (R2) and stores the winner in the plan. Avoid copying tinygrad's full symbolic index-expression cost model (heuristic.py:121-131) initially — LeCNN's shaders are fixed templates, so a table + two rules captures most of the value.

### Explicitly not recommended

- **Symbolic-shape `Variable`s** (jit.py:46, 90-92): LeCNN's shapes are known
  at graph-build time per model; a shape-keyed plan cache (R2) is simpler and
  sufficient. Symbolic dims pay off for dynamic-batch serving, which is a
  different product decision.
- **A general ALU DAG / expression language**: LeCNN's fixed node enum +
  R3's epilogue descriptor covers inference CNNs without a rewrite engine.
  tinygrad needs the DAG because it is a *training* framework with autograd.
- **Tensor-core auto-matching** (`WMMA` lowering, heuristic.py:28-44): LeCNN
  already has handwritten coop-matrix paths; keep them, just table-drive
  their selection (R5).
- **Multi-device sharding** (`UNSHARD`/`ALLREDUCE`/`MSTACK`): out of scope for
  a single-device Vulkan inference engine.

---

*Method note:* citations are from the checkout above and LeCNN as read at study time. §4.2 counts are derived from the staging rules, not measured; verify with `DEBUG=2` if exact counts matter.
