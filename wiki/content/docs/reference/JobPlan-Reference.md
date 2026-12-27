---
title: JobPlan Reference
weight: 1
---

The plan attached to every dispatch. Defined in [`src/sched/plan.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/plan.rs); re-exported as `flynnel::JobPlan`.

```rust,ignore {listing="true"}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct JobPlan {
    pub k_outer: u8,
    pub batch_size: u32,
    pub hw_class: HwClass,
    pub variant: Variant,
    pub numa_hint: Option<u32>,
    pub use_smt: bool,
    pub estimated_per_item_ns: Option<u32>,
    pub estimated_per_item_ns_explicit: bool,
    pub task_overhead_ns: Option<u32>,
    pub task_span_ns: Option<u32>,
    pub effective_task_count: Option<u32>,
    pub k_inner_log2: Option<u8>,
    pub backend_hint: Option<Backend>,
    pub oversubscription_log2: Option<u8>,
    pub oversubscription_log2_explicit: bool,
    pub spin_before_yield_ns: Option<u64>,
    pub worker_cap: Option<u32>,
    pub caller_runs: bool,
    pub background: bool,
    pub bisect_variant: Option<BisectVariant>,
    pub use_mailbox_routing: bool,
    pub leaf_shape: crate::sched::adaptive_profile::LeafShape,
    pub deque_tier_hint: Option<crate::sched::deque_tier::DequeTier>,
    pub cooperative_routing: crate::sched::adaptive_cooperative::CooperativeRouting,
    pub site: Option<crate::sched::call_site::SiteRef>,
    pub profile_explicit: bool,
}
```

Every field is `pub`; the constructors and builder methods below are the usual way to set them.

## Fields

### `k_outer: u8`

`K_outer = log2(n_limbs)` for the job's operands, and the first input [`pick_tier`](Foundation-Types-Reference.md#schedtier) reads. Its band:

| `k_outer` band | Base tier |
|---------------|-----------|
| `0..=4` | `Inline` |
| `5..=7` | `Local` |
| `8..=10` | `Hierarchical` |
| `11..` | `Federated` |

### `batch_size: u32`

Number of independent operations being scheduled together. `pick_tier` moves an `Inline`-band plan to `Local` at 256 items or more, and folds a `Local`-band plan, or a `Hierarchical` one on a single-node host, back to `Inline` under 32 items, unless a leaf shape, a stated per-item cost, a matrix-extension `hw_class` or `use_smt` promotes it. `JobPlan::new` sets `use_smt` itself for 32 items or fewer when it has no hint, so a plan from `new` takes neither fold. A plan that turns off [`caller_runs`](#caller_runs-bool) is never `Inline`.

### `hw_class: HwClass`

Target hardware class. See [HwClass](Foundation-Types-Reference.md#hwclass). Defaults to `Scalar`.

A declared matrix-extension class (`AmxBf16`, `AmxInt8`, `AmxFp16`, `Sme`, or a tensor-core class) promotes the scheduler tier, so a tile batch too small to clear the inline fold dispatches instead of folding. The smallest tile such a class can mean is a multiply-accumulate over a 16x16 block, orders above the dispatch cost the fold weighs against. The vector classes say nothing the batch size does not and steer nothing.

The class states the regime, not that the host has the unit. It is a claim about the shape of the work: tile-based dispatch, entered as a mode region, with entry costs amortized per region rather than per op. `ScalarFallback` exists so `run_in_region` code compiles and runs where the matrix extension is absent, so declaring the class on vector silicon emulating tile ops is accurate. The arithmetic underneath is the backend's.

### `variant: Variant`

Precision contract. See [Variant](Foundation-Types-Reference.md#variant). Defaults to `Faithful`.

### `numa_hint: Option<u32>`

`None` means the current thread's NUMA node; `Some(n)` requests placement on a specific node, for example to keep the job on the node of a buffer it reads.

### `use_smt: bool`

SMT-sibling activation hint. `false` means this work runs on the primary (physical) workers only and the SMT-sibling workers stay parked; `true` activates the siblings for the duration of this submit, so the pool runs at full logical-thread width. What a dispatch does with it is [`effective_use_smt`](#effective_use_smt).

The source's own guidance:

| Workload | `use_smt` |
|----------|-----------|
| BigFloat schoolbook / Karatsuba (IMUL-pipe saturating) | `false` |
| NTT butterflies (FMA-saturating) | `false` |
| `Tower<T>` combine (Two-Sum FMA) | `false` |
| FP sqrt / div / transcendental chains (latency-bound) | `true` (SMT-2 fills dispatch bubbles) |
| Mixed-shape kernels | `false` unless benchmarked |

[`set_profile`](#set_profile) sets it from the [`DispatchProfile`](Foundation-Types-Reference.md#dispatchprofile): true for `LatencyBound` and `MemoryBound`.

### `estimated_per_item_ns: Option<u32>`

Caller-supplied estimate of per-item cost in nanoseconds. Lets dispatchers (`collect_indexed_heartbeat`, for example) settle serial against parallel at entry, without rdtsc-polling.

When set, [`estimated_total_ns`](#estimated_total_ns) returns `estimated_per_item_ns * batch_size`, and a total below this process's measured collapse threshold (`par_iter::inline_collapse_threshold_ns()`) runs serial on the calling thread with no scheduling at all. The threshold is measured, not a constant; [the host dispatch profile](Sched-Module-Reference.md#host-dispatch-profile) describes how. When such a call takes longer than the threshold, the calling thread [measures the first items](Sched-Module-Reference.md#the-first-items-of-a-call) of the later ones.

The source's per-op figures, on Zen 3 with `FpN<8>`:

| Op | Cost per item (ns) |
|----|---------|
| `add_slice` / `sub_slice` | About 10, SIMD-vectorized. |
| `mul_slice` | About 10 to 20. |
| `spmv` per row | About 50 ns multiplied by `nnz_per_row`. |
| `gemm` per output element | About 32 ns multiplied by `k`, the inner dimension. |
| Karatsuba recursive sub-product | `O(N^1.585)`, not flat. |

### `estimated_per_item_ns_explicit: bool`

`true` when [`estimated_per_item_ns`](#estimated_per_item_ns-optionu32) is the caller's own, set through [`with_estimated_per_item_ns`](#builder-methods) or `with_cost_ns_per_elem`, or measured on [the first items of a call](Sched-Module-Reference.md#the-first-items-of-a-call). `false` when the value is a classifier default from [`new`](#new) or [`set_profile`](#set_profile), which write the profile's default of 12, 50 or 600 ns.

Three readers trust only an explicit value: `pick_tier`'s heavy-item override, `with_leaf_shape`'s re-classification, and the leaf width the chunked walks derive from [`optimal_chunk_count_for`](#optimal_chunk_count_for).

Without an explicit value, the calling thread measures the time on the first items of most calls. One reading can be far too long, because the first run of a closure loads its code from memory, and the system can interrupt the thread. The calling thread therefore gives the remaining items to the pool only after a reading with these properties:

- It is at least ten times as long as one reading of the time stamp counter, and at least a 32nd of the work that the pool has to take off the calling thread.
- It is at most four times as long as the time known before it, or at least as long as the [collapse threshold](Sched-Module-Reference.md#host-dispatch-profile). The time known before it is that of the part before it, or the usual time of the source line.

Until then, the calling thread runs more items, in parts of growing size. A part has at most a quarter of the items of the call. Only the last part can have more, when it is too short to be measured.

### `spin_before_yield_ns: Option<u64>`

How long a thread waiting on a half of this dispatch polls the latch before it yields its core, in nanoseconds. Both the in-pool join waiter and an external caller waiting on its slot job read it through [`effective_spin_before_yield_ns`](#effective_spin_before_yield_ns), which resolves in three steps:

1. The caller's own value, when [`with_spin_before_yield_ns`](#builder-methods) set one. Nothing else is consulted.
2. Zero when the plan's per-item cost is at least this host's measured collapse threshold. A waiter spins because the half it waits on is about to finish; when a single item outlasts the whole spin that premise is false, and the spin only denies a core to the thief being waited on.
3. This host's measured collapse threshold otherwise, the span within which a short dispatched call completes. `par_iter::measured_collapse_threshold_ns()` is `None`, and the budget is zero, until the host profile has been measured.

Step 2 depends on the per-item cost, not on [`use_smt`](#use_smt-bool). That flag says SMT siblings help hide stalls on this workload, which is a claim about execution ports; a caller who sets it for a memory-stall reason gets whatever spin its item cost earns.

The external caller's spin is floored at a fixed count regardless of the budget, so a plan that budgets zero still absorbs a fast-completion race rather than parking on a job that is already done.

### `task_overhead_ns: Option<u32>`

Per-task overhead in nanoseconds (the Tiny-Tasks model of Acar 2013): the cost paid once for every chunk. The scheduler's own share is the deque push, the atomic and the latch initialization, around 200 to 500 ns for the join path with the adaptive splitter. [`optimal_chunk_count`](#optimal_chunk_count) divides the work against it.

A caller whose own per-chunk work is larger adds it here: a merge across a chunk boundary or a per-chunk setup pass belongs in this number. A cost paid once for the whole call does not, however large: a constant term cannot move the model's minimum, so including it inflates the overhead and `C = sqrt(W * P / O)` comes back too small by the square root of the error. A whole-input prescan against a per-chunk cost in the hundreds of nanoseconds drives the count to one chunk at every size.

`None` and `Some(0)` differ. `None` says the cost is unknown and lets helpers fall back to the SLAW budget; `Some(0)` says splitting is free, and the model then returns the item count, one chunk per item.

### `task_span_ns: Option<u32>`

Per-chunk serial span (Tiny-Tasks model): the part of a chunk that does not shrink when the chunk does, such as a serial prelude before a fan-out or the trunk of a recursive body. For uniform-leaf workloads (matmul, slice ops) it is 0.

It is the other half of a chunk's fixed cost: [`optimal_chunk_count`](#optimal_chunk_count) divides by `task_overhead_ns + task_span_ns` rather than by the overhead alone, so a larger span yields fewer, coarser chunks. Unset reads as zero, and the model then divides by the overhead alone.

### `effective_task_count: Option<u32>`

Caller-supplied effective task count when the natural item count overstates the parallelism budget. Example: a 1 M-item slice op where SIMD packs 16 items per leaf has an effective task count of `1 000 000 / 16 = 62 500`. [`optimal_chunk_count`](#optimal_chunk_count) uses it instead of `batch_size` when present.

### `k_inner_log2: Option<u8>`

The BLIS K_inner axis: how many output cells the batched matmul's inner loop computes per k-iteration, as a log2. `Some(log2)` asks for `2^log2` cells; `None` and `Some(0)` for one.

[`k_inner_lanes`](#k_inner_lanes) resolves it to the cell count, and the batched-matmul tandem split (`gpu_peer::linalg::gemm_tandem_batched`) passes that to the CPU half's lane-blocked inner loop (`gpu_peer::linalg::cpu::gemm_batched_lanes`). It steers that loop and nothing else: the device half is untouched, and no other op reads it.

Every output cell still accumulates over `k` in the same order against the same operands whatever the width, so the result is bit-identical to the one-cell loop. What the width changes is how many accumulators are live at once, so a group of them can be in registers. The width that pays is a property of the host's register file and the matrix shape, so the source recommends none: `benches/gemm_k_inner.rs` measures it on a given host. A width wider than the matrix's column count costs nothing and gains nothing, since every column falls to the one-at-a-time tail.

### `backend_hint: Option<Backend>`

Which dispatch target to route this job to. `None` means the CPU backend; `Some(b)` requests the registered backend with id `b` (see [`Backend`](Backend-System.md#backend)). [`pick_backend`](#pick_backend) honors the hint when a backend with that id is registered and falls back to the always-available CPU backend otherwise.

[`join_hybrid`](Sched-Module-Reference.md#join_hybrid) runs its second half through the `dispatch_one` of the backend `pick_backend` returns, and `hybrid_auto` and the split pair resolve their backend the same way. `hybrid_pipeline` reads nothing from its plan.

### `oversubscription_log2: Option<u8>`

Per-call leaf-count multiplier expressed as a log2, capping the bisect leaves at `workers * 2^log2` for this dispatch only. It applies on every route, by two different mechanisms.

On the routes that take a split budget it caps the leaves at `workers * 2^log2`. These routes are the collect helpers, the token-bucket and reduce paths, the indexed and triple walks of a plan with a [`bisect_variant`](#bisect_variant-optionbisectvariant), and `for_each_chunk` after it has measured a call with fewer than 256 items for each worker.

On the seed-depth route, which the other calls of these functions take, it shifts the depth: `adaptive_seed_depth` derives a depth from the estimate, applies the worker floor and the hysteresis stabilizer, then adds this log2, capped at one leaf per item. A factor of 2 on a depth of 6 seeds 256 leaves rather than 64. Only a factor the caller set through [`with_oversubscription_log2`](#builder-methods) shifts the seed depth; a profile-derived or measured factor does not, and neither does the process-global split multiplier.

### A profile-derived plan follows the observer, not its own factor

`set_profile` fills `oversubscription_log2` from the profile and leaves `oversubscription_log2_explicit` false. On the budget-shaped routes, [`effective_leaves_per_worker`](#effective_leaves_per_worker) reads that flag first: false, it returns the process-global split observer's multiplier rather than the profile's own factor.

The observer retunes that multiplier from the pool's measured steal rate every 200 ms, within `[1, 8]`. So a plan built from a profile has a leaf count that moves with what else the process is dispatching, and two unrelated call sites in one process influence each other's fan-out through it.

This matters most for `PortBound` plans. On a host whose vendor resolves to `ComputeBatchAdaptive`, the CPUID default on AMD, a `PortBound` plan is given a `bisect_variant` at construction and therefore takes a budget-shaped route; every other profile stays on the seed-depth route, where the multiplier is not read at all. `PortBound` is also what an unclassified site collapses to.

To take the profile's factor rather than the observer's, set it with `with_oversubscription_log2`, which marks it as the caller's. [`with_workload_shape`](#builder-methods) marks the factor it sets as the caller's too. [`effective_oversubscription_log2`](#effective_oversubscription_log2) reports the field alone, defaulting to 1 (2x), and is the accessor for what a plan contains rather than what a dispatch does with it.

| Value | Leaves per worker | Used by |
|---|---|---|
| `Some(0)` | 1 | Tight uniform-cost loops that should not over-split. |
| `Some(1)` | 2 | The `set_profile` default for `PortBound`, `MemoryBound`, `Streaming` and `Unspecified`. |
| `Some(2)` | 4 | The `set_profile(LatencyBound)` default: headroom for steal-driven rebalancing on long-chain stalls. |
| `Some(3)` | 8 | The most `with_oversubscription_log2` allows. |

`with_oversubscription_log2` clamps to `[0, 3]`, so a misuse cannot push the leaf count past 8 per worker.

### `worker_cap: Option<u32>`

Hard cap on the worker count for this dispatch. `None` means every available worker; `Some(1)` runs the body on the calling thread; `Some(N)` spreads over at most N workers. Lets a call site use a smaller subset of the pool than the arena has, for example a probe path that wants 4 workers regardless of a 44-thread allocation. `effective_workers(arena_workers)` applies the cap, and every data-parallel entry resolves its split budget through it. `Some(1)` is recognized from the plan alone by `par_iter::runs_on_caller`, so a capped call touches neither the worker pool nor the host dispatch profile.

### `caller_runs: bool`

Whether items may run on a calling thread outside the pool. `true` unless [`with_caller_runs(false)`](#builder-methods) turns it off.

When it is on, such a thread runs items in these cases:

- The call is short, and the thread runs all of it.
- The thread runs [the first items of a call](Sched-Module-Reference.md#the-first-items-of-a-call) to measure them.
- No worker has taken the thread's job by the end of its spin budget. The thread then runs the job itself, on a worker-sized stack reserved for it, taking work only from its own slot's deques.

When it is off, a worker runs the whole call, and the calling thread waits. Only a plan capped at one worker still runs on the calling thread. Turn it off for a closure that needs more stack than the calling thread has. A worker has a stack of 8 MiB.

The native chunk runner turns it off, since `flynnel_run_chunks_v1` promises that no body runs on the calling thread.

### `background: bool`

Whether the plan's dispatches are background work, which gives way to foreground work. `false` unless [`in_background()`](#builder-methods) sets it.

A foreground dispatch is one made from a thread outside the pool, with a plan not in the background, that takes the pool's workers: it has claimed an external slot, or went through the injector because all 32 slots were claimed. [`flynnel::sched::foreground_waiting()`](Sched-Module-Reference.md#foreground_waiting) reports whether one is running. A dispatch that runs on its calling thread alone, and one made from inside a pool job, are not counted. The host calibration's draw dispatches from outside the pool and counts while it runs, so a background dispatch made as a process starts can stop at its first boundary, having run nothing.

Through `par_iter::for_each_chunk_indexed_min_leaf` and the entries built on it (`for_each_chunk_indexed`, `for_each_indexed`, `for_each_chunk_ref`), a background dispatch reads `foreground_waiting()` at these points:

- Before each leaf, each part that the calling thread measures, and each split.
- Between the pieces each leaf runs in. A background leaf calls its body once per `min_leaf` items, the last piece taking the remainder, so no call has fewer than `min_leaf` items.

The first read that returns true stops it: no further piece starts, the pieces already running finish, and the call returns once they have, with `par_iter::last_background_stopped()` returning true on the calling thread. The stopped call's skipped leaves, a leaf the stop cut between pieces, and its wall time are not recorded at its call site.

A leaf body with long work can read `foreground_waiting()` itself and return early, so a foreground dispatch waits on no more of that leaf than the stretch between two reads. The items it skips are the body's own to account for.

Everything else about the plan is unchanged, so a background dispatch takes the routing, widths and placement a foreground one at the same call site would. Every other entry runs every leaf of a background plan. A background dispatch's slot is not a foreground dispatch, so background dispatches do not stop each other.

A whole call can be background work. `par_iter::in_background_scope(|| work) -> Result<R, BackgroundStopped>` makes every dispatch the calling thread makes while `work` runs background work, as if each plan had `in_background()`, without marking any plan.

A dispatch that stops does not return into `work`. Once the leaves it started have finished, it unwinds to the scope with a payload of Flynnel's, and the scope returns `Err(BackgroundStopped)`. A panic of any other kind passes through unchanged, and a Flynnel dispatch that either kind unwinds through records nothing at its call site.

Every frame between the scope and the dispatch must be safe to unwind through: state the caller updates in steps between two dispatches is left as its last completed step left it.

A dispatch made from a leaf running on a pool worker, or on the calling thread as part of a pool job, belongs to that job and runs as it would outside a scope. The dispatches Flynnel makes that must run every item run as foreground work inside a scope: the CPU backend's `dispatch_parallel_for`, and the CPU runs of the tandem linear-algebra forms, which run beside device work in flight.

Scopes nest, and a stop ends the innermost. The scope is built only where panics unwind (`panic = "unwind"`).

`par_iter::in_background_scope_until(stop, work)` also reads `stop: impl Fn() -> bool + Sync` at every boundary, beside `foreground_waiting()`, for foreground work the pool cannot see, such as the caller's own work on its own thread that makes no dispatch. `stop` runs on whichever thread arrives at the boundary, pool workers included, once per boundary. A scope opened inside one with a stop condition reads that condition as well as its own.

### `bisect_variant: Option<BisectVariant>`

Selects one of two bisect-policy variants (`ProducerMaxLenWorkers` or `RayonStyleReplenish`), documented in [`BisectVariant`](Foundation-Types-Reference.md#bisectvariant). `None` runs the default continuation-steal-lazy bisect path. `new` and `set_profile` resolve the field at construction from the process-global variant-routing tag (CPUID-resolved per vendor), the `DispatchProfile` and `batch_size`: on AMD a `PortBound` plan gets `ProducerMaxLenWorkers` at 50 000 items or more and `RayonStyleReplenish` below, and every other combination `None` ([`adaptive_variant_routing`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_variant_routing.rs)). [`with_bisect_variant(v)`](#builder-methods) overrides it for one plan.

### `use_mailbox_routing: bool`

Owner-directed hand-off hint for `join`. `false` (default) means a recursive split pushes the right half to the worker's own deque, where any peer may steal it; `true` means it goes directly to the SMT sibling's mailbox, so the sibling sees the work without a steal probe.

The realistic_bench measurement on a Zen+ Ryzen 7 2700 showed no production profile wins from blanket mailbox routing (Compute/100k regressed 7x and Heavy/100k 6x, because pinning to the SMT pair starves cross-CCX peers). [`set_profile`](#set_profile) leaves it `false` for every profile. Turn it on for the SIMC fan-out shape (single producer, locality-warm consumer, parallelism-limited workload) with [`with_mailbox_routing(true)`](#builder-methods), or with [`with_workload_shape(WorkloadShape::Cooperative { n_cores })`](#builder-methods) at 8 or more cores. `cooperative_join_n`'s fan-outs do not read it.

### `leaf_shape: crate::sched::adaptive_profile::LeafShape`

Caller-supplied structural shape hint. `LeafShape::Unknown` (default) means no explicit shape, so the static classifier infers one from the per-item cost, `k_outer` and `batch_size`. Any other value (`PortCompute`, `LatencyCompute`, `Streaming`, `Gather`) is the strongest static signal for [`infer_class_static_with_shape`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs): the shape maps directly to a [`WorkloadClass`](Foundation-Types-Reference.md#workloadclass), bypassing those heuristics.

Set through [`with_leaf_shape(shape)`](#builder-methods), which re-classifies and re-applies the profile-derived knobs (`use_smt`, `oversubscription_log2`, `use_mailbox_routing`, `deque_tier_hint`) from the new class while preserving an explicit `estimated_per_item_ns`. A shape other than `Unknown` with 8 items or more also lifts an `Inline`-band plan to `Local` in `pick_tier`.

### `deque_tier_hint: Option<crate::sched::deque_tier::DequeTier>`

The per-tier deque a recursive split's right half is pushed to. `None` (default) means the widest tier (`Public`, any peer may steal); `Some(tier)` pins it to a narrower coherence neighborhood (`SmtLocal` for the SMT sibling, `IntraCcx` for the same CCX, `CrossCcx` for another CCX on the same socket, `Public` for any peer). As with `use_mailbox_routing`, the realistic_bench finding showed that narrowing the tier concentrates load on the SMT pair and regresses the four classified profiles. [`set_profile`](#set_profile) leaves it `None`; [`with_deque_tier_hint(tier)`](#builder-methods) turns it on when the workload's locality matches the tier.

The deque backing (KHL per-slot or Fcl counter-only) is not a plan field: it belongs to each worker, and `AdaptiveDispatcher::migrate_k_gating` moves every worker's. See [`KGating`](Foundation-Types-Reference.md#kgating).

### `cooperative_routing: crate::sched::adaptive_cooperative::CooperativeRouting`

Per-call routing for `cooperative_join_n`. `new`, `set_profile` and `for_op_generic` copy the process-global active routing into it with one acquire load; `bare` sets `Auto`. The global starts at `Auto`, under which `cooperative_join_n` runs a tree of `join`s below the worker count of the calling thread's node and the flat path at or above it. `ForceTree`, `ForceDeque` and `ForceMailbox` pin one shape. `migrate_cooperative_routing` changes the global with one release store, read by every plan built after it.

### `site: Option<crate::sched::call_site::SiteRef>`

Per-call-site adaptive state (`CallSiteState`) this dispatch records leaf timings into and reads its routing from. Each generic dispatch entry (`for_each_chunk`, `collect_indexed`, and the rest of that family) is `#[track_caller]` and attaches the state resolved from the caller's source location (`call_site::caller_site()`) through `with_site_if_none`.

Distinct call sites therefore accumulate independent classifier, variance, policy-arm and hybrid-placement history, and interleaved heterogeneous workloads do not contaminate one another through the process-global tag, which stays the cold-start prior and the fallback for site-less plans.

Attach a caller-owned `static CallSiteState` with `with_site` to share one identity across several entries, or to read the measured state back (see `examples/site_classifier_demo.rs`).

### `profile_explicit: bool`

`true` when the profile-derived knobs came from an explicit caller decision (`set_profile`, `for_op_generic`), `false` on the adaptive default paths (`new`, `bare`). `apply_site_class`, called by the generic dispatch entries, re-derives the routing knobs from the site's measured class only when the caller pinned nothing: `caller_pinned()` is `profile_explicit || estimated_per_item_ns_explicit || leaf_shape != Unknown`.

## Constructors

### `new`

```rust,ignore {listing="true"}
pub fn new(k_outer: u8, batch_size: u32) -> Self {
```

The adaptive default. The static classifier (`infer_class_static`) assigns a `WorkloadClass` from `(k_outer, batch_size)` alone and fills `use_smt`, `estimated_per_item_ns`, `oversubscription_log2`, `use_mailbox_routing` and `deque_tier_hint` from that class's profile, so call 1 routes without any measurement. With no hint, `k_outer` 7 or more is `LatencyBound`; below that, `k_outer` 3 or under with 16 384 items or more is `Streaming`, any batch of 32 items or fewer is `LatencyBound`, and everything else is `PortBound`. Construction also reads the process-global cooperative-routing and bisect-variant tags, one acquire load each.

`new` does not read the process-wide active class: [`migrate_workload_class`](Sched-Module-Reference.md#adaptive_profile) and the observer's `tick_auto_classify` drive the `AdaptiveDispatcher` surface instead. Refinement after call 1 is per call site: the generic dispatch entries attach a `CallSiteState`, and `apply_site_class` re-derives an unpinned plan's knobs from that site's measured class.

For defaults that read no process-wide tag at all, use [`bare`](#bare). To pin a profile for one call, use [`set_profile`](#set_profile).

### `bare`

```rust,ignore {listing="true"}
pub fn bare(k_outer: u8, batch_size: u32) -> Self {
```

Profile-independent defaults that read no process-wide tag: `use_smt = false`, `estimated_per_item_ns = None`, `oversubscription_log2 = None`, `use_mailbox_routing = false`, `deque_tier_hint = None`, `bisect_variant = None`, `cooperative_routing = Auto`, `Scalar` hw_class, `Faithful` variant, no NUMA hint, not in the background.

Use it from:

- Unit tests that assert specific plan field values regardless of the test binary's global state.
- Call sites that want no SMT, no cost estimate and no oversubscription floor.
- Benches that need a baseline plan unaffected by routing-tag changes in other tests of the same binary.

Most production call sites want [`new`](#new) (adaptive default) or [`set_profile`](#set_profile) (per-call profile), not `bare`.

### `set_profile`

```rust,ignore {listing="true"}
pub fn set_profile(k_outer: u8, batch_size: u32, profile: DispatchProfile) -> Self {
```

Sets `use_smt`, `estimated_per_item_ns` and `oversubscription_log2` together from a [`DispatchProfile`](Foundation-Types-Reference.md#dispatchprofile), resolves `bisect_variant` and `cooperative_routing` as `new` does, and marks the plan `profile_explicit`:

| Profile | `use_smt` | Default `ns_per_elem` | `oversubscription_log2` (leaves per worker) |
|---------|-----------|----------------------|----------------------------------------------|
| `LatencyBound` | `true` | 600 | 2 (4x) |
| `PortBound` | `false` | 12 | 1 (2x) |
| `MemoryBound` | `true` | 50 | 1 (2x) |
| `Streaming` | `false` | 50 | 1 (2x) |
| `Unspecified` | `false` | `None` | 1 (2x) |

It is the constructor for a call site that knows its dispatch profile. The builder methods override individual knobs after it.

### `for_op_generic`

```rust,ignore {listing="true"}
pub fn for_op_generic<O>(k_outer: u8, batch_size: u32, op: O) -> Self
where
    O: crate::op_class::OpClass,
{
```

Generic over any [`OpClass`](Foundation-Types-Reference.md#opclass-trait) implementation, for domain-specific dispatchers with their own op enums (a math crate's kernel enum, a graphics crate's shader-class enum, a string crate's operation enum). Only `use_smt` comes from the trait, and the plan is marked `profile_explicit`; for the full profile defaults, map the domain enum to a `DispatchProfile` and call `set_profile` instead.

## Builder methods

All builders take `self` by value and return `Self`, so they chain: `JobPlan::new(8, 1024).with_smt().with_backend(...)`.

| Method | Effect |
|--------|--------|
| `with_hw_class(HwClass)` | Sets `hw_class`. |
| `with_variant(Variant)` | Sets `variant`. |
| `with_numa_hint(node: u32)` | Sets `numa_hint = Some(node)`. |
| `with_smt()` | Sets `use_smt = true`. |
| `with_estimated_per_item_ns(ns: u32)` | Sets `estimated_per_item_ns = Some(ns)` and marks it explicit. On a plan from `new` or `bare` it also re-runs the static classifier with the figure, so `use_smt`, `oversubscription_log2`, `use_mailbox_routing` and `deque_tier_hint` follow from it rather than from the size-only guess; a plan from `set_profile` or `for_op_generic` takes only the estimate. |
| `with_cost_ns_per_elem(ns: u32)` | The same call as `with_estimated_per_item_ns`, which it delegates to. |
| `with_spin_before_yield_ns(ns: u64)` | Sets `spin_before_yield_ns = Some(ns)`; `0` yields at once. Replaces what the classifier and the host profile would set. |
| `with_oversubscription_log2(log2: u8)` | Sets `oversubscription_log2 = Some(log2)`, clamped to `[0, 3]`, and marks it the caller's. |
| `with_workers(n: u32)` | Sets `worker_cap = Some(n)`, at least 1. A cap of 1 runs the dispatch serially on the calling thread. |
| `with_caller_runs(enable: bool)` | Sets [`caller_runs`](#caller_runs-bool). When it is off, a worker runs the whole call, and a calling thread outside the pool waits for it. |
| `in_background()` | Sets `background = true`: the indexed `for_each` entries stop the dispatch at the first boundary that finds a foreground dispatch running on the pool; see [`background`](#background-bool). |
| `with_task_overhead_ns(ns: u32)` | Sets `task_overhead_ns = Some(ns)`. Read only by the Tiny-Tasks model, which also needs a per-item cost. |
| `with_task_span_ns(ns: u32)` | Sets `task_span_ns = Some(ns)`. |
| `with_effective_task_count(count: u32)` | Sets `effective_task_count = Some(count)`. |
| `with_k_inner_log2(log2: u8)` | Sets `k_inner_log2 = Some(log2)`. |
| `with_backend(Backend)` | Sets `backend_hint = Some(backend)`. |
| `with_mailbox_routing(bool)` | Sets `use_mailbox_routing`. Blanket mailbox routing regressed the Compute and Heavy profiles; turn it on only where the call site's locality justifies SMT-pair concentration. |
| `with_deque_tier_hint(DequeTier)` | Sets `deque_tier_hint = Some(tier)`, pinning the recursive split's right half to a narrower coherence neighborhood than `Public`, with the same trade-off as `with_mailbox_routing`. |
| `with_cooperative_routing(CooperativeRouting)` | Sets `cooperative_routing` for this plan: `Auto`, `ForceTree`, `ForceDeque` or `ForceMailbox`. |
| `with_leaf_shape(LeafShape)` | Sets `leaf_shape` and re-classifies; see [`leaf_shape`](#leaf_shape-crateschedadaptive_profileleafshape). |
| `with_workload_shape(WorkloadShape)` | Overwrites `use_mailbox_routing` and `oversubscription_log2` from a declarative shape ([`WorkloadShape`](Foundation-Types-Reference.md#workloadshape)) and marks the factor as the caller's. Call it before other builders that set those fields. |
| `with_site(SiteRef)` | Attaches a caller-owned per-call-site state, replacing any prior attachment. Declare `static SITE: CallSiteState = CallSiteState::new();` and pass `SiteRef::new(&SITE)`. |
| `with_site_if_none(SiteRef)` | Attaches only when no site is present; the generic dispatch entries use it so an outer attachment always wins. |
| `with_bisect_variant(BisectVariant)` | Sets `bisect_variant = Some(v)`, selecting an in-tree bisect policy for A/B research. |

## Methods

### `estimated_total_ns`

```rust,ignore {listing="true"}
pub fn estimated_total_ns(&self) -> Option<u64> {
```

`estimated_per_item_ns * batch_size`, saturating, or `None` when no estimate is set.

### `effective_ns_per_elem`

```rust,ignore {listing="true"}
pub fn effective_ns_per_elem(&self) -> Option<u32> {
```

`estimated_per_item_ns` as the plan has it, explicit or filled by the classifier, and `None` when unset. It consults nothing else.

### `effective_oversubscription_log2`

```rust,ignore {listing="true"}
pub fn effective_oversubscription_log2(&self) -> u8 {
```

`oversubscription_log2`, or 1 (2x) when unset. It reports the field and consults nothing else.

### `effective_leaves_per_worker`

```rust,ignore {listing="true"}
pub fn effective_leaves_per_worker(&self) -> usize {
```

Leaves per worker for this dispatch's split budget: `2^effective_oversubscription_log2()` when the caller set the factor (`oversubscription_log2_explicit`), and the process-global split observer's multiplier, at least 1, otherwise.

### `effective_workers`

```rust,ignore {listing="true"}
pub fn effective_workers(&self, arena_workers: usize) -> usize {
```

The worker count this dispatch may spread over: `arena_workers`, capped by `worker_cap` when one is set, and at least 1.

### `effective_spin_before_yield_ns`

```rust,ignore {listing="true"}
pub fn effective_spin_before_yield_ns(&self) -> u64 {
```

The spin budget a waiter on this dispatch uses; [`spin_before_yield_ns`](#spin_before_yield_ns-optionu64) gives the three steps.

### `effective_use_smt`

```rust,ignore {listing="true"}
pub fn effective_use_smt(&self) -> bool {
```

Whether SMT siblings activate for this dispatch. `false` whenever `use_smt` is false. With `use_smt` true, it is false when the measured per-leaf variance shows uniform-cost work, a squared coefficient of variation below the class thresholds' `cv2_low_per_mille` (50 per mille by default), because SMT siblings help fill stall bubbles in heterogeneous work and contest the same execution unit when every leaf has the same shape; true otherwise, including when no variance has been measured yet.

Which variance it reads: for a plan with a site, the site's lifetime figure (`CallSiteState::cv2_per_mille`) by default, or, with the `FLYNNEL_LEVER_SMT_WINDOW` lever on, the window the site's classifier last read (`window_cv2_per_mille`), falling back to the lifetime figure until a window has been classified. The lifetime figure is an equal-weight average over every leaf the site has run, so spread that entered it during a busy stretch is diluted only by enough later leaves, while the window ages out. A site-less plan reads the process-wide leaf counters.

### `k_inner_lanes`

```rust,ignore {listing="true"}
pub fn k_inner_lanes(&self) -> usize {
```

`2^k_inner_log2`, with the shift capped at the pointer width, and 1 when unset.

### `pick_backend`

```rust,ignore {listing="true"}
pub fn pick_backend(&self) -> BackendRef {
```

The backend this plan dispatches to: the registered backend whose id is `backend_hint`, when there is one, and otherwise the always-available CPU backend ([`cpu_backend()`](Backend-System.md#cpu_backend)). Every routing helper resolves through it, so consumers do not handle the hint and the fallback themselves.

### `optimal_chunk_count`

```rust,ignore {listing="true"}
pub fn optimal_chunk_count(&self, workers: usize) -> Option<u32> {
```

The Tiny-Tasks model (Acar 2013):

```text
C_opt = clamp(sqrt(W * P / (O + S)), 1, N)
```

`W` is the total estimated work in ns (`estimated_per_item_ns * N`), `P` is `workers`, `O` is `task_overhead_ns`, `S` is [`task_span_ns`](#task_span_ns-optionu32) (zero when unset), and `N` is `effective_task_count`, falling back to `batch_size`. The square root is an integer one, rounded down.

`None` when `estimated_per_item_ns` or `task_overhead_ns` is unset; callers then fall back to the SLAW splitter's budget. It reads `estimated_per_item_ns` as a field, and a profile fills that field with a default, so a plan stating only `task_overhead_ns` gets a count computed from a cost its caller never wrote. When `N`, `O + S` or the per-item cost is zero it returns `N`.

Derivation: the total time is `serial_work / C + (O + S) * C`. A chunk pays the scheduler's overhead and its own serial span once each whatever work it contains, so the two enter as one per-chunk fixed cost. Setting `d/dC = -W/C^2 + (O + S)` to zero gives `C = sqrt(W / (O + S))`, and spreading the work over `P` workers raises the optimum by `sqrt(P)`, since each worker pays its fixed cost once while the work divides P ways.

### `optimal_chunk_count_for`

```rust,ignore {listing="true"}
pub fn optimal_chunk_count_for(&self, workers: usize, n: usize) -> Option<u32> {
```

The same model over `n` items instead of over the plan's own count. A plan's `batch_size` is not always the length of the slice a helper is about to walk: the calling thread has run the first items, or one plan is reused across calls. `optimal_chunk_count` delegates to this with its own count. At least one chunk and at most `n`, saturating at `u32::MAX` rather than wrapping.

The in-place chunked walks use it. [`for_each_chunk_indexed_min_leaf` and `for_each_chunk_triple_min_leaf`](Sched-Module-Reference.md#for_each_chunk_indexed-and-for_each_chunk_indexed_min_leaf) derive their leaf width from it when the plan has both `estimated_per_item_ns` and `task_overhead_ns`, treating the caller's `min_leaf` as a floor under the derived width. Those walks also require the per-item cost to be stated by the caller or measured on the first items; a profile default is not used there.

### `resolved_workers`

```rust,ignore {listing="true"}
pub fn resolved_workers(&self) -> usize {
```

How many workers run this plan's work: the process arena's primaries, plus its SMT siblings when [`effective_use_smt`](#effective_use_smt) wakes them, capped by [`worker_cap`](#worker_cap-optionu32).

Under the default worker sizing this equals the arena's whole width. The per-node count defaults to the node's logical threads, and `NumaArena::new` spawns an SMT extension only when the primaries do not already cover them, so primaries equal logical threads and there are no siblings to park. A 24-thread host reads 24 whatever the plan says about SMT.

It diverges from `NumaArena::total_workers` only where the primaries are fewer than the logical threads: `FLYNNEL_SCHED_PHYSICAL_ONLY=on`, `FLYNNEL_SCHED_SMT=off`, or an explicit `FLYNNEL_SCHED_WORKERS` below the logical count. There the siblings exist and park unless a dispatch with `use_smt` is in flight, so `total_workers` counts threads that exist rather than threads that run, and the Tiny-Tasks model sized against it overstates parallelism twofold and produces chunks about 1.4 times too narrow.

It is also capped by the CPUs the process may use at that moment, from `sched::host_width::allowed_parallelism`, unless the `allowed_width` lever is off. The pool is spawned once and its threads outlive a change to the process affinity mask or the cgroup CPU quota, so on a host that has narrowed since startup the arena counts workers that can no longer run on a core. The query honors both the affinity mask and the cgroup quota and is re-read at most every 250 ms, because it costs a syscall and, on Linux, a cgroup read.

It starts the arena if it is not already running, so it is not a free inspection on a process that has not yet used the pool.

## Calling without a plan (`flynnel::flat`)

```rust,ignore {listing="true"}
pub fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,

pub fn par_for_each_mut<T, F>(items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,

pub fn par_for_each_chunk_mut<T, F>(items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
```

`flynnel::flat` has three functions for a caller who builds no plan. Each builds a `JobPlan::new` plan for the call and runs the planned entry, so the classifier and the per-call-site measurement apply as they do to a plan of the caller's own:

| Function | Plan it builds | What it runs |
|---|---|---|
| `flat::join(a, b)` | `JobPlan::new(0, 2)` | `sched::join`, returning both results in caller order. |
| `flat::par_for_each_mut(&mut v, op)` | `JobPlan::new(0, v.len())` | `for_each_chunk`, calling `op` on each element of every leaf in order. |
| `flat::par_for_each_chunk_mut(&mut v, op)` | `JobPlan::new(0, v.len())` | `for_each_chunk`, calling `op` once per leaf with its `&mut [T]`. |

A call that needs any other setting builds its own `JobPlan` and calls the planned entry.

## Example

A plan for a latency-bound op at a measured 2.5 us an item, with a stated per-chunk overhead for the Tiny-Tasks model. Python and PowerShell build the same plan; their resolution sizes the model against this host's resolved workers, so they print the fields that are the same on every host.

{{< tabs >}}

{{< tab name="Rust" >}}

```rust {filename="plan.rs"}
use flynnel::{Backend, DispatchProfile, JobPlan, Variant};

fn main() {
    let plan = JobPlan::set_profile(8, 1024, DispatchProfile::LatencyBound)
        .with_variant(Variant::Correct)
        .with_cost_ns_per_elem(2500)
        .with_task_overhead_ns(300)
        .with_backend(Backend::Cuda { device_id: 0 });
    println!("estimated_total_ns: {:?}", plan.estimated_total_ns());
    println!("effective_oversubscription_log2: {}", plan.effective_oversubscription_log2());
    println!("optimal_chunk_count(16): {:?}", plan.optimal_chunk_count(16));
    println!("backend: {:?}", plan.pick_backend().id());
}
```

```text {filename="Output"}
estimated_total_ns: Some(2560000)
effective_oversubscription_log2: 2
optimal_chunk_count(16): Some(369)
backend: Cpu
```

{{< /tab >}}

{{< tab name="Python" >}}

```python {filename="plan.py"}
import flynnel

plan = flynnel.JobPlan(
    8,
    1024,
    profile=flynnel.DispatchProfile.LatencyBound,
    variant=flynnel.Variant.Correct,
    cost_ns_per_elem=2500,
    task_overhead_ns=300,
)
resolved = plan.resolve()
print("estimated_total_ns:", resolved.estimated_total_ns)
print("effective_oversubscription_log2:", resolved.effective_oversubscription_log2)
print("backend:", resolved.backend)
```

```text {filename="Output"}
estimated_total_ns: 2560000
effective_oversubscription_log2: 2
backend: Cpu
```

{{< /tab >}}

{{< tab name="PowerShell" >}}

```powershell {filename="plan.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan 8 1024 -Profile LatencyBound |
    Update-FlynnelPlan -Variant Correct -CostNsPerElem 2500 -TaskOverheadNs 300
$resolved = Resolve-FlynnelPlan $plan
"estimated_total_ns: $($resolved.EstimatedTotalNs)"
"effective_oversubscription_log2: $($resolved.EffectiveOversubscriptionLog2)"
"backend: $($resolved.Backend)"
```

```text {filename="Output"}
estimated_total_ns: 2560000
effective_oversubscription_log2: 2
backend: Cpu
```

{{< /tab >}}

{{< /tabs >}}

The Rust plan names a CUDA backend, which no program here registers, so `pick_backend` falls back to the CPU backend. Python and PowerShell plans take no backend hint.
