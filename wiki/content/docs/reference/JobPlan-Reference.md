---
title: JobPlan Reference
weight: 1
---

The plan struct attached to every dispatch. Defined in [`src/sched/plan.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/plan.rs); re-exported as `flynnel::JobPlan`.

```rust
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

`Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, `Hash`. Every field is `pub` for direct construction; the builder methods below are the ergonomic surface.

## Fields

### `k_outer: u8`

`K_outer = log2(n_limbs)` for the job's operands. The primary axis the tier picker reads. Larger means more data per operand, which justifies higher-overhead scheduling tiers.

The [tier classifier](Foundation-Types-Reference.md#schedtier):

| `k_outer` band | Base tier |
|---------------|-----------|
| `0..=4` | `Inline` |
| `5..=7` | `Local` |
| `8..=10` | `Hierarchical` |
| `11..` | `Federated` |

### `batch_size: u32`

Number of independent operations being scheduled together. The tier picker promotes `Inline`-band jobs to `Local` once `batch_size >= 256` (because aggregate parallel work dominates per-call dispatch cost), and demotes `Local`-band jobs back to `Inline` if `batch_size < 32`.

### `hw_class: HwClass`

Target hardware class. See [HwClass](Foundation-Types-Reference.md#hwclass). Defaults to `Scalar`.

A declared matrix-extension class (`AmxBf16`, `AmxInt8`, `Sme`, or a tensor-core class) promotes the scheduler tier, so a tile batch too small to clear the inline fold dispatches instead of folding. The smallest tile such a class can mean is a multiply-accumulate over a 16x16 block, orders above the dispatch cost the fold weighs against. The vector classes say nothing the batch size does not and steer nothing.

The class asserts the **regime**, not that the host has the unit. It is a claim about the shape of the work: tile-based dispatch, entered as a mode region, with entry costs amortized per region rather than per op. `ScalarFallback` exists so `run_in_region` code compiles and runs where the matrix extension is absent, so declaring the class on vector silicon emulating tile ops is accurate rather than a lie that happens to help. The arithmetic underneath is the backend's.

### `variant: Variant`

Precision contract. See [Variant](Foundation-Types-Reference.md#variant). Defaults to `Faithful`.

### `numa_hint: Option<u32>`

`None` means "current thread's NUMA node"; `Some(n)` requests placement on a specific node (e.g., keep the job on the same node as a referenced buffer).

### `use_smt: bool`

SMT-sibling activation hint. `false` (default) means this work runs on primary (physical) workers only; SMT-sibling workers stay parked. `true` activates the SMT siblings for the duration of this submit so the pool runs at full logical-thread width.

Workload classification (the source's own guidance):

| Workload | `use_smt` |
|----------|-----------|
| BigFloat schoolbook / Karatsuba (IMUL-pipe saturating) | `false` |
| NTT butterflies (FMA-saturating) | `false` |
| `Tower<T>` combine (Two-Sum FMA) | `false` |
| FP sqrt / div / transcendental chains (latency-bound) | `true` (SMT-2 fills dispatch bubbles) |
| Mixed-shape kernels | `false` unless benchmarked |

[`set_profile`](#set_profile) sets this automatically from [`DispatchProfile`](Foundation-Types-Reference.md#dispatchprofile) (true for `LatencyBound` and `MemoryBound`).

### `estimated_per_item_ns: Option<u32>`

Caller-supplied estimate of per-item cost in nanoseconds. Lets dispatchers (e.g. `collect_indexed_heartbeat`) make a static serial-vs-parallel decision at entry without rdtsc-polling.

When set, [`estimated_total_ns`](#estimated_total_ns) returns `estimated_per_item_ns * batch_size`. Dispatchers gate behavior on the predicted total:

- Total below the small-N gate (~50 us, the shared `INLINE_COLLAPSE_THRESHOLD_NS`): go fully serial, zero scheduling overhead.
- Total at or above the gate: SLAW-bisect with full parallelism.

Per-op typical values from the source (Zen 3 / FpN<8> baseline):

| Op | ns/item |
|----|---------|
| `add_slice` / `sub_slice` | ~10 (SIMD-vectorized) |
| `mul_slice` | ~10 to 20 |
| `spmv` per row | ~50 ns multiplied by `nnz_per_row` |
| `gemm` per output element | ~32 ns multiplied by `k` (inner dim) |
| Karatsuba recursive sub-product | `O(N^1.585)`, not flat |

### `estimated_per_item_ns_explicit: bool`

`true` when [`estimated_per_item_ns`](#estimated_per_item_ns-optionu32) was set explicitly by the caller via [`with_estimated_per_item_ns`](#builder-methods) or the probe-derived path in `for_each_chunk`. `false` when the value is a classifier default from [`new`](#new) / [`set_profile`](#set_profile) (which writes the per-profile default 12 / 50 / 600 ns).

The probe-and-decide path in `for_each_chunk` consults this flag: classifier defaults are routing hints (good enough for most workloads) but not authoritative per-item-cost truth. When the caller did not give an explicit hint AND N is small enough that the wrong default would cost real wall-clock, the probe path measures actual per-element cost and overrides.

The probe times item 0 first and trusts a single reading at or above 20x the timer bracket (about 2 us) as a heavy item. A first call at a site pays one-time costs that read the same way: a one-add item measured 30 us on a quiet 16-worker host and 79 us under a saturated one, against a dispatch floor of 80 us there (workers x 5 us). So a single trusted reading below four floors, with a tail at least a worker's width, is confirmed by up to three more items timed one at a time, taking the minimum (preemption only inflates a reading) and stopping at the first reading that puts the tail under the floor. A light batch costs one confirmation; a heavy one at most three items, each under the allowance.

Without an explicit estimate two costs apply per call that an explicit one removes: the total is unknown, so the call takes the JEC wake path rather than the sub-200 us polling path, and the inline-collapse below 50 us of total work never fires. The collapse threshold is one of three values in this host's measured dispatch profile, `par_iter::host_dispatch_profile` (`HostDispatchProfile { dispatch_cost_ns, collapse_threshold_ns, jec_wake_threshold_ns }`), measured once per process (13 to 20 ms on the Ryzen 7 2700) on a thread the pool's start begins, or by `par_iter::calibrate_host_dispatch`. A first query from one of the pool's own workers is measured on a thread outside the pool while that worker runs pool jobs: a worker's own join pops back the half it pushed before a parked peer takes it, so drawn there the dispatch cost would be an inline pass (100 ns on a 24-thread Windows host and 170 to 181 ns on a 16-vCPU Linux guest, against 1300 to 4800 and 1300 to 2200 drawn from outside). A dispatch never waits for a draw in flight: until the draw publishes it routes on `par_iter::routing_dispatch_profile`, which answers the figures of the calibration table's stored record when the table holds one and zeros when it does not, which route conservatively. `host_dispatch_profile` waits for the measured figures, except on a pool worker, which gets the routing answer. The calibration runs a compute-bound body (eight dependent multiply-rotate steps per item) after sixteen discarded warm-up dispatches at four leaves. The dispatch cost is the median of 1024 joins of two one-item halves, observed rather than differenced. The collapse threshold is the median of nine sweeps over doubling counts from four leaves, each timing serial against dispatched at the fastest of nine runs per point and taking the serial time at which the dispatched body finishes no later, interpolated between the last two counts and floored at the dispatch cost. The wake threshold is the median of nine such sweeps, dispatched under the polling scope against the wake scope. A sweep whose second side never catches up reports the serial time at the largest count swept, so a loaded host collapses more inline and wakes later, never the reverse. Readers of the profile: the collapse in every walker (`collapse_threshold_ns`), the tier pick's heavy-item override (the same value), the leaf sizing from an explicit or probed per-item cost (`dispatch_cost_ns` of work per leaf, capped at the leaf floor), the probe's decision to dispatch its tail (`collapse_threshold_ns`), and the switch between polling and the sleep-counter wake path (`jec_wake_threshold_ns`). Measured on the Ryzen 7 2700: dispatch cost 1900 to 2700 ns across ten processes, collapse threshold 16.0 to 30.2 us and wake threshold 14.0 to 19.3 us across six; on the Ryzen 9 7900X (one other process on one thread): collapse threshold 14.4 us. The body is compute-bound on purpose: a streaming one-add body measured the memory system instead, and on the Ryzen 9 7900X the pool never beat a serial stream below the cap, which would have collapsed 100000 items of 6 ns compute (717 us serial) that the pool runs in 87 us. Measured: the floor, 50 us, on the Ryzen 7 2700 in three processes (9 to 13 ms each) and on the Ryzen 9 7900X, consistent on the 2700 with 1000 items of 10 ns compute costing 16 us dispatched against 11 us serial and 10000 costing 44 to 70 us against 114. Memory-streaming work sits differently on that host: 100000 slice adds (33 us serial) cost 65 to 75 us dispatched, so above the threshold such a body pays the pool. The estimate is a whole number of nanoseconds per item, so an item under a nanosecond is stated as one and its total overstated accordingly. The collapse applies in `for_each_chunk`, `for_each_chunk_triple` and `for_each_chunk_triple_min_leaf`, and `for_each_chunk_indexed` and `for_each_chunk_indexed_min_leaf` (so also `for_each_indexed` and `for_each_chunk_ref`, which are built on it): the body runs once on the calling thread. Measured through the triple entry with a 1 ns per-item estimate (medians of 300 calls), registry 0.2.2 against this code. Ryzen 7 2700: 1000 items 0.5 us against 0.4 serial and 13.7 us in 0.2.2; 10000 items 4.4 us against 3.1 serial and 37.7 in 0.2.2; 100000 items, above the threshold, 75.5 us dispatched against 32.6 serial and 71.7 in 0.2.2. Ryzen 9 7900X (idle): 1000 items 0.3 us against 0.1 serial and 5.1 in 0.2.2; 10000 items 1.5 us against 1.5 serial and 14.2 in 0.2.2; 100000 items 32.9 us dispatched against 17.3 serial and 33.4 in 0.2.2. Measured on a Ryzen 7 2700 (16 threads, medians of 300 calls): a few-flop item at n = 10000 takes 28.7 us with `JobPlan::new`, 30.1 us with `set_profile`, 20.9 us with `with_estimated_per_item_ns`, 26.2 us under rayon, 17.8 us serial; a 10 ns item at n = 1000 takes 16.9 / 12.5 / 11.7 / 22.0 / 11.5 us; a 600 ns item at n = 1000 takes 125 / 98.7 / 98.3 / 133 / 599 us, and 82.4 us with both the profile and the estimate.

### `spin_before_yield_ns: Option<u64>`

How long a thread waiting on a half of this dispatch polls the latch before it yields its core, in nanoseconds. Both the in-pool join waiter and an external caller waiting on its slot job read it through `effective_spin_before_yield_ns()`, which resolves in three steps:

1. The caller's own value, when [`with_spin_before_yield_ns`](#builder-methods) set one. Nothing else is consulted.
2. Zero when the plan's per-item cost is at least this host's measured collapse threshold. A waiter spins because the half it waits on is about to finish; when a single item outlasts the whole spin that premise is false, and the spin only denies a core to the thief being waited on.
3. This host's measured collapse threshold otherwise, the span within which a short dispatched call completes. `par_iter::measured_collapse_threshold_ns()` reports `None`, and the budget is zero, until the host profile has been measured.

The per-item cost decides step 2, not [`use_smt`](#use_smt-bool). That flag says SMT siblings help hide stalls on this workload, which is a claim about execution ports; a caller who sets it for a memory-stall reason keeps whatever spin its item cost earns.

The external caller's spin is floored at a fixed count regardless of the budget, so a plan that budgets zero still absorbs a fast-completion race rather than parking on a job that is already done.

### `task_overhead_ns: Option<u32>`

Per-task scheduler overhead in nanoseconds (Tiny-Tasks model from Acar 2013): the fixed cost incurred each time a chunk is dispatched (deque push, atomic, latch init). Used together with `estimated_per_item_ns` to compute the optimal chunk count via [`optimal_chunk_count`](#optimal_chunk_count).

Typical: ~200 to 500 ns for the Flynnel join path with the adaptive splitter.

### `task_span_ns: Option<u32>`

Per-task critical-path span (Tiny-Tasks model). The portion of a task that cannot be further parallelized (e.g., serial sub-step before SIMD fan-out). For uniform-leaf workloads (matmul, slice ops) this is 0; for heterogeneous or recursive bodies (binsplit, FFT butterfly), it represents the inner-serial cost that bounds speedup.

It is the other half of a chunk's fixed cost: [`optimal_chunk_count`](#optimal_chunk_count) divides by `task_overhead_ns + task_span_ns` rather than by the overhead alone, so a larger span yields fewer, coarser chunks. Unset and zero are the same answer, and a plan that sets neither splits exactly as it did before the span was read.

### `effective_task_count: Option<u32>`

Caller-supplied effective task count when the natural item count over-states the parallelism budget. Example: a 1 M-item slice op where SIMD packs 16 items per leaf has an effective task count of `1 000 000 / 16 = 62 500`. [`optimal_chunk_count`](#optimal_chunk_count) consults this instead of `batch_size` when present.

### `k_inner_log2: Option<u8>`

BLIS K_inner axis: how many output cells the batched matmul's inner loop carries per k-iteration, as a log2. `Some(log2)` asks for `2^log2` cells, `None` for one.

It resolves through `JobPlan::k_inner_lanes()` to the cell count `gpu_peer::linalg::cpu::gemm_batched_lanes` carries, which `gemm_tandem_batched` consults for the CPU half of a tandem dispatch. Carrying more cells per k-iteration is a register-blocking choice: each cell's accumulation order is unchanged, so the result is bit-identical to the one-cell loop at every width and lane count. A value of 0 or 1 runs the one-cell loop.

Recommended values:

- `Some(3)` (M=8) matches AVX-512 / Zen 4 wide registers for FpN<8> (Fp256). Default for matmul ops on capable hosts.
- `Some(2)` (M=4) AVX2 / Zen 3 fallback.
- `None` scalar inner loop. Use when the matmul shape is too small for SIMD batching to amortize.

Gating: callers set this only when `b.cols >= 2^log2` AND the `FpN<N>` width supports SIMD slice ops (N in `{4, 8, 16, 32}`). Otherwise the kernel falls back to scalar.

### `backend_hint: Option<Backend>`

Which dispatch target to route this job to. `None` means use the CPU backend. `Some(b)` requests routing to the matching registered backend ([CUDA / ROCm / Metal / TPU / ANE / Custom](Backend-System.md)). [`pick_backend`](#pick_backend) honors the hint when a backend with that id is registered; otherwise it falls back to the always-available CPU backend.

Pairs with the SIMT and MIMT axes of the [extended Flynn taxonomy](Extended-Flynn-Taxonomy.md):

- `Some(Backend::Cuda { .. })` routes the job to a SIMT device.
- [`join_hybrid`](Sched-Module-Reference.md#join_hybrid) reads this hint to decide which half runs where in the MIMT case.

### `oversubscription_log2: Option<u8>`

Per-call leaf-count multiplier expressed as a log2, capping the bisect leaves at `workers * 2^log2` for this dispatch only.

It reaches every route, but by two different mechanisms.

On the routes that take a split budget, the triple, indexed and collect helpers, the token-bucket and reduce paths, and `for_each_chunk`'s probe and pinned-variant routes, it caps the leaves at `workers * 2^log2`.

On the seed-depth route, which is what `for_each_chunk` and `for_each_chunk_indexed` take when the plan carries an authoritative per-item estimate, it shifts the depth: `adaptive_seed_depth` derives a depth from the estimate, applies the worker floor and the hysteresis stabilizer, then adds this log2, capped at one leaf per item. A factor of 2 on a depth of 6 seeds 256 leaves rather than 64.

The distinction between the two sources matters more here than elsewhere. Only a factor the caller set through [`with_oversubscription_log2`](#builder-methods) shifts the seed depth. A profile-derived or learned factor does not, and neither does the process-global split multiplier, so on that route the only oversubscription applied is one the caller asked for.

### A profile-derived plan follows the observer, not its own factor

`set_profile` fills `oversubscription_log2` from the profile and leaves `oversubscription_log2_explicit` **false**. On the budget-shaped routes, `effective_leaves_per_worker()` reads that flag first, so the value it returns is the process-global split observer's multiplier rather than the profile's own.

The observer retunes that multiplier from the pool's measured steal rate every 200 ms, within `[1, 8]`. So a plan built from a profile has a leaf count that moves with what else the process is dispatching, and two unrelated call sites in one process influence each other's fan-out through it.

This reaches `PortBound` plans in particular. On a host whose vendor resolves to `ComputeBatchAdaptive`, the CPUID default on AMD, a `PortBound` plan is given a `bisect_variant` at construction and therefore takes a budget-shaped route; every other profile stays on the seed-depth route, where the multiplier is not read at all. `PortBound` is also what an unclassified site collapses to.

To take the profile's factor rather than the observer's, set it explicitly with `with_oversubscription_log2`, which marks it as the caller's and stops the observer being consulted for that dispatch.

What resolves it at a dispatch entry is `effective_leaves_per_worker()`, and which of two sources it reads depends on who set the field. A factor the caller set through [`with_oversubscription_log2`](#builder-methods) wins outright and the process-global observer is not consulted: that is the whole point of the override. A factor that arrived from a profile or a learned class leaves `oversubscription_log2_explicit` false, and the entry reads the observer-tuned `split_multiplier` instead, so the adaptive default stays in charge whenever the caller expressed no opinion.

`effective_oversubscription_log2()` reports the field alone, defaulting to 1 (2x), and is the right accessor for reading back what a plan carries rather than what a dispatch will do with it.

| Value | Leaves per worker | Used by |
|---|---|---|
| `Some(0)` | 1 (one leaf per worker) | tight uniform-cost loops that should not over-split |
| `Some(1)` | 2 | `set_profile(PortBound)` and `set_profile(MemoryBound)` defaults |
| `Some(2)` | 4 | `set_profile(LatencyBound)` default - headroom for steal-driven rebalance on long-chain stalls |
| `Some(3)` | 8 | rarely used; matches the source `clamp(.., 3)` ceiling |

The clamp ceiling is `3` (8x oversubscription) so accidental misuse cannot blow the leaf count past the dispatcher's safe envelope.

### `worker_cap: Option<u32>`

Hard cap on the worker count for this dispatch. `None` means use every available worker; `Some(1)` runs the body on the calling thread; `Some(N)` spreads over at most N workers. Lets a per-call site request a smaller subset of the pool than the arena holds (for example, a probe path that wants 4 workers regardless of the host's 44-thread allocation).

### `caller_runs: bool`

Whether a caller outside the pool may run its own job. A dispatch from a thread that is not a worker puts its job in the caller's slot and spins for the plan's budget; when that budget is spent with the job still in the slot, the caller runs the job itself, on a stack of a worker's size kept for its thread, taking work only from its own slot's deques. `true` unless [`with_caller_runs(false)`](#builder-methods) turns it off, which keeps every body of the dispatch off the calling thread: such a caller parks until a worker takes the job. The native chunk runner turns it off, since `flynnel_run_chunks_v1` promises that no body runs on the calling thread.

`effective_workers(arena_workers)` applies the cap, and every data-parallel entry resolves its split budget through it. `Some(1)` is recognized from the plan alone by `par_iter::runs_on_caller`, so a capped call reaches neither the worker pool nor the host dispatch profile.

### `background: bool`

Whether the plan's dispatches are background work, which gives way to foreground work. `false` unless [`in_background()`](#builder-methods) sets it.

A foreground dispatch is one made from a thread outside the pool with a plan not in the background that takes the pool's workers: it holds an external slot, or went through the injector because all 32 slots were held. [`flynnel::sched::foreground_waiting()`](Sched-Module-Reference.md#foreground_waiting) answers whether one is running. A dispatch that runs on its calling thread alone, and one made from inside a pool job, are not counted. The host calibration's draw dispatches from outside the pool and counts while it runs, so a background dispatch made as a process starts can stop at its first boundary, having run nothing.

Through `par_iter::for_each_chunk_indexed_min_leaf` and the entries built on it (`for_each_chunk_indexed`, `for_each_indexed`, `for_each_chunk_ref`), a background dispatch reads `foreground_waiting()` before each leaf, each entry-probe unit and each split, and between the pieces each leaf runs in: a background leaf calls its body once per `min_leaf` items, the last piece taking the remainder, so no call has fewer than `min_leaf` items. The first read that answers true stops it: no further piece starts, the pieces already running finish, and the call returns once they have, with `par_iter::last_background_stopped()` answering true on the calling thread. The stopped call's skipped leaves, a leaf the stop cut between pieces, and its wall time are not recorded at its call site. A leaf body with long work can read `foreground_waiting()` itself and return early, so a foreground dispatch waits on no more of that leaf than the stretch between two reads; the items it skips are the body's own to account for.

Everything else about the plan is unchanged, so a background dispatch takes the routing, widths and placement a foreground one at the same call site would. Every other entry runs every leaf of a background plan. A background dispatch's slot is not a foreground dispatch, so background dispatches do not stop each other.

**A whole call as background work.** `par_iter::in_background_scope(|| work) -> Result<R, BackgroundStopped>` makes every dispatch the calling thread makes while `work` runs background work, as if each plan had `in_background()`, without marking any plan. A dispatch that stops does not return into `work`: once the leaves it started have finished, it unwinds to the scope with a payload of Flynnel's, and the scope answers `Err(BackgroundStopped)`. A panic of any other kind passes through unchanged, and a Flynnel dispatch that either kind unwinds through records nothing at its call site. Every frame between the scope and the dispatch must be safe to unwind through: state the caller updates in steps between two dispatches is left as its last completed step left it. A dispatch made from a leaf running on a pool worker, or on the calling thread as part of a pool job, belongs to that job and runs as it would outside a scope. The dispatches Flynnel makes that must run every item run as foreground work inside a scope: the CPU backend's `dispatch_parallel_for`, and the CPU runs of the tandem linear-algebra forms, which run beside device work in flight. Scopes nest, and a stop ends the innermost. The scope is built only where panics unwind (`panic = "unwind"`).

`par_iter::in_background_scope_until(stop, work)` also reads `stop: impl Fn() -> bool + Sync` at every boundary, beside `foreground_waiting()`, for foreground work the pool cannot see, such as the caller's own work on its own thread that makes no dispatch. `stop` runs on whichever thread reaches the boundary, pool workers included, once per boundary. A scope opened inside one with a stop condition reads that condition as well as its own.

### `bisect_variant: Option<BisectVariant>`

Selects one of two production-validated bisect-policy variants (`ProducerMaxLenWorkers` or `RayonStyleReplenish`), documented in [`BisectVariant`](Foundation-Types-Reference.md#bisectvariant). `None` runs the default continuation-steal-lazy bisect path. The field is auto-resolved by [`adaptive_variant_routing::pick_variant_for_profile`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_variant_routing.rs) at [`set_profile`](#set_profile) construction time based on CPUID vendor + `DispatchProfile` + `batch_size`; per-call overrides via [`with_bisect_variant(v)`](#builder-methods) win over the auto-routing.

### `use_mailbox_routing: bool`

Owner-directed hand-off hint. `false` (default) means recursive splits push the right-half to the global injector or the worker's own deque; `true` means push directly to the SMT-sibling's mailbox so the sibling sees the work without going through the steal probe.

The realistic_bench measurement on Zen+ R7 2700 showed no production profile wins from blanket mailbox routing (Compute/100k regressed 7x, Heavy/100k regressed 6x because pinning to the SMT pair starves cross-CCX peers). [`set_profile`](#set_profile) leaves this `false` for every variant. Power users opt in for the SIMC fan-out shape: single producer, locality-warm consumer, parallelism-limited workload. Set via [`with_mailbox_routing(true)`](#builder-methods) or via the declarative [`with_workload_shape(WorkloadShape::Cooperative { .. })`](#builder-methods) hint at large `n_cores`.

### `leaf_shape: crate::sched::adaptive_profile::LeafShape`

Caller-supplied structural shape hint. `LeafShape::Unknown` (default) means "no explicit shape; infer from `(ns, K, N)` heuristics in the static classifier." Any other value (`PortCompute`, `LatencyCompute`, `Streaming`, `Gather`) is the strongest static signal for [`infer_class_static_with_shape`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs); the shape maps directly to a [`WorkloadClass`](Foundation-Types-Reference.md#workloadclass) and the ns + K + N heuristics are bypassed.

Set via [`with_leaf_shape(shape)`](#builder-methods); the builder re-classifies and re-applies the profile-derived knobs (`use_smt`, `oversubscription_log2`, `use_mailbox_routing`, `deque_tier_hint`) from the new class while preserving any explicit `estimated_per_item_ns` hint.

### `deque_tier_hint: Option<crate::sched::deque_tier::DequeTier>`

Per-tier deque the recursive-split right-half is pushed to. `None` (default) means the splitter picks the widest tier (`Public`, any peer may steal); `Some(tier)` pins to a narrower coherence neighborhood (`SmtLocal` = SMT sibling, `IntraCcx` = same CCX, `CrossCcx` = cross-CCX same socket, `Public` = any peer). Same as `use_mailbox_routing`, the realistic_bench finding showed that narrowing the tier produces SMT-pair load concentration regressions on the four classified profiles. [`set_profile`](#set_profile) leaves this `None`; opt in via [`with_deque_tier_hint(tier)`](#builder-methods) when the workload's locality structure matches the chosen tier.

### `k_gating: crate::sched::k_gating::KGating`

**Removed in 0.6.0**, along with `JobPlan::with_k_gating` and `WorkloadShapeHints::k_gating`. The field was written by the constructors, the builder and the shape mapping, and read by no dispatch path.

K-gating is process-global, per worker rather than per call. Every worker carries a KHL per-slot backing and an Fcl counter-only backing at once, with an atomic tag naming the live one, and a job pushed to the other is reachable only while that worker's orphan-drain flag is set - a flag any pop or steal clears on finding that backing empty. Honoring a per-dispatch hint means probing both backings on every steal, which is the cost the flag exists to reclaim. So the field could not be wired, and a hint with no reader cannot report that it is doing nothing.

To pin a backing, use `AdaptiveDispatcher::migrate_k_gating` or `LocalArena::migrate_all_workers_k_gating`, which ask every worker to flip its tag; each does so at its next idle. The [`KGating`](Foundation-Types-Reference.md#kgating) type itself is unchanged.

### `cooperative_routing: crate::sched::adaptive_cooperative::CooperativeRouting`

Per-call routing decision for `cooperative_join_n`. Defaults to the process-global active routing (resolved via a single `AtomicU8::Acquire-load` at plan construction), which is initially `CooperativeRouting::Auto`. `Auto` lets `cooperative_join_n` pick between the tree fan-out and flat fan-out shapes based on the closure count and worker topology.

Runtime-swappable via `migrate_cooperative_routing(CooperativeRouting::*)`; the flip is a single `AtomicU8::Release-store` visible to every subsequent `JobPlan::new`.

### `site: Option<crate::sched::call_site::SiteRef>`

Per-call-site adaptive state (`CallSiteState`) this dispatch records leaf timings into and reads learned decisions from. Each generic dispatch entry (`for_each_chunk`, `collect_indexed`, and the rest of that family) is `#[track_caller]` and attaches the state resolved from the CALLER's source location (`call_site::caller_site()`) via `with_site_if_none`, so distinct call sites accumulate INDEPENDENT classifier, variance, policy-arm, and hybrid-placement history; interleaved heterogeneous workloads no longer contaminate one another through the process-global tag (which remains the cold-start prior and the fallback for site-less plans). Attach a caller-owned `static CallSiteState` via `with_site` to pin one identity across multiple entries, or to read the learned state back (see `examples/site_classifier_demo.rs`).

### `profile_explicit: bool`

`true` when the profile-derived knobs came from an explicit caller decision (`set_profile` / `for_op_generic`), `false` on the adaptive default paths (`new` / `bare`). `apply_site_class` (called by the generic dispatch entries) re-derives the routing knobs from the site's LEARNED class only when the caller pinned nothing: `caller_pinned()` is `profile_explicit || estimated_per_item_ns_explicit || leaf_shape != Unknown`.

## Constructors

### `new`

```rust
pub fn new(k_outer: u8, batch_size: u32) -> Self
```

**Adaptive default.** The static initial classifier (`infer_class_static`) picks a `WorkloadClass` from `(k_outer, batch_size)` and pre-populates `use_smt`, `estimated_per_item_ns`, `oversubscription_log2`, `use_mailbox_routing`, and `deque_tier_hint` from that class's profile, so call 1 routes correctly without any measurement. Construction also resolves the process-global cooperative-routing and bisect-variant tags (one `AtomicU8::Acquire-load` each, ~1 ns).

Refinement after call 1 is per call site: the generic dispatch entries attach a `CallSiteState` and `apply_site_class` re-derives an unpinned plan's knobs from that site's learned class. The process-global active class ([`migrate_workload_class(WorkloadClass::*)`](Sched-Module-Reference.md#adaptive_profile), or the observer's `tick_auto_classify`) drives the `AdaptiveDispatcher` surface; its startup default is `PortBound` (SMT siblings parked, 12 ns/elem estimate, 2x oversubscription).

To bypass the global and get bare defaults independent of the active class (for example a unit test that asserts specific plan fields), use [`bare`](#bare). To pin a different profile for one call without mutating the global, use [`set_profile`](#set_profile).

### `bare`

```rust
pub fn bare(k_outer: u8, batch_size: u32) -> Self
```

**Profile-independent default.** Does NOT consult the global active class. Constructs a plan with `use_smt = false`, `estimated_per_item_ns = None`, `oversubscription_log2 = None`, `use_mailbox_routing = false`, `deque_tier_hint = None`, `Scalar` hw_class, `Faithful` variant, no NUMA hint, not in the background.

Use this from:

- Unit tests that assert specific plan field values regardless of the test-binary's global state.
- Call sites that explicitly want the pre-adaptive defaults (no SMT, no cost estimate, no oversubscription floor).
- Bench files that need a stable baseline plan unaffected by `migrate_workload_class` flips in other tests of the same binary.

Most production call sites want [`new`](#new) (adaptive default) or [`set_profile`](#set_profile) (per-call profile pin), not `bare`.

### `set_profile`

```rust
pub fn set_profile(k_outer: u8, batch_size: u32, profile: DispatchProfile) -> Self
```

Sets `use_smt`, `estimated_per_item_ns`, and `oversubscription_log2` together from a [`DispatchProfile`](Foundation-Types-Reference.md#dispatchprofile) variant:

| Profile | `use_smt` | default `ns_per_elem` | `oversubscription_log2` (leaves per worker) |
|---------|-----------|----------------------|----------------------------------------------|
| `LatencyBound` | `true` | 600 | 2 (4x) |
| `PortBound` | `false` | 12 | 1 (2x) |
| `MemoryBound` | `true` | 50 | 1 (2x) |
| `Streaming` | `false` | 50 | 1 (2x) |
| `Unspecified` | `false` | `None` | 1 (2x) |

**This is the recommended constructor for every call site that has a known dispatch profile.** Override individual knobs after construction via the builder methods.

### `for_op_generic`

```rust
pub fn for_op_generic<O: OpClass>(k_outer: u8, batch_size: u32, op: O) -> Self
```

Generic over any [`OpClass`](Foundation-Types-Reference.md#opclass-trait) impl. Use this from domain-specific dispatchers with their own op enums (a math crate's kernel enum, a graphics crate's shader-class enum, a string crate's operation enum). Only `use_smt` is set from the trait; for the full profile defaults, have the domain enum map to a `DispatchProfile` and call `set_profile` instead.

## Builder methods

All builders take `self` by value and return `Self`, supporting chains like `JobPlan::new(8, 1024).with_smt().with_backend(...)`.

| Method | Effect |
|--------|--------|
| `with_hw_class(HwClass)` | Sets `hw_class`. |
| `with_variant(Variant)` | Sets `variant`. |
| `with_numa_hint(node: u32)` | Sets `numa_hint = Some(node)`. |
| `with_smt()` | Sets `use_smt = true`. |
| `with_cost_ns_per_elem(ns: u32)` | Sets `estimated_per_item_ns = Some(ns)`. Drives leaf-count derivation in `for_each_chunk` and the inline-collapse fast path, and re-runs the static classifier with the figure so `use_smt`, `oversubscription_log2`, `use_mailbox_routing` and `deque_tier_hint` follow from it rather than from the size-only guess `new` made. A profile set through `set_profile` or `for_op_generic` is left alone: that is the caller speaking too, so only the estimate lands. Canonical name in the scheduler-tuning vocabulary; `with_estimated_per_item_ns` is the legacy alias. |
| `with_estimated_per_item_ns(ns: u32)` | The same call as `with_cost_ns_per_elem`, which delegates to it. |
| `with_spin_before_yield_ns(ns: u64)` | Sets `spin_before_yield_ns = Some(ns)`. How long a thread waiting on a half of this dispatch polls the latch before yielding its core; `0` yields at once. Takes the decision away from the classifier and the host profile. |
| `with_oversubscription_log2(log2: u8)` | Sets `oversubscription_log2 = Some(log2)`. Overrides the per-call leaf-count multiplier (`log2 = 0` means 1 leaf per worker, `log2 = 3` means 8). Clamps to `[0, 3]`. |
| `with_workers(n: u32)` | Sets `worker_cap = Some(n)`. Caps the worker count for this dispatch; `1` forces serial execution on the calling thread. |
| `with_caller_runs(enable: bool)` | Sets `caller_runs = enable`. Off, a caller outside the pool whose job no worker has taken by the end of its spin parks until one does, rather than run the job itself. |
| `in_background()` | Sets `background = true`: the indexed `for_each` entries stop the dispatch at the first leaf boundary that finds a foreground dispatch running on the pool; see [`background`](#background-bool). |
| `with_task_overhead_ns(ns: u32)` | Sets `task_overhead_ns = Some(ns)`. |
| `with_task_span_ns(ns: u32)` | Sets `task_span_ns = Some(ns)`. |
| `with_effective_task_count(count: u32)` | Sets `effective_task_count = Some(count)`. |
| `with_k_inner_log2(log2: u8)` | Sets `k_inner_log2 = Some(log2)`. |
| `with_backend(Backend)` | Sets `backend_hint = Some(backend)`. |
| `with_k_gating(KGating)` | **Removed in 0.6.0.** It set a field no dispatch read, and a dispatch is not the granularity K-gating has. Use `AdaptiveDispatcher::migrate_k_gating`; see [`k_gating`](#k_gating-crateschedk_gatingkgating). |
| `with_mailbox_routing(bool)` | Sets `use_mailbox_routing`. The realistic_bench finding is that blanket mailbox routing regresses Compute / Heavy; opt in only when the call site's locality structure justifies SMT-pair concentration. |
| `with_deque_tier_hint(DequeTier)` | Sets `deque_tier_hint = Some(tier)`. Pins the recursive-split right-half to a narrower coherence neighborhood than `Public`. Same trade-off as `with_mailbox_routing`. |
| `with_workload_shape(WorkloadShape)` | Overwrites `use_mailbox_routing` and `oversubscription_log2` from a declarative shape ([`WorkloadShape`](Foundation-Types-Reference.md#workloadshape)). Call this before other `with_*` builders that touch those fields, since it overwrites them. |
| `with_site(SiteRef)` | Attaches a caller-owned per-call-site state, replacing any prior attachment. Declare `static SITE: CallSiteState = CallSiteState::new();` and pass `SiteRef::new(&SITE)`. |
| `with_site_if_none(SiteRef)` | Attaches only when no site is present; the generic dispatch entries use this so an outer attachment always wins. |
| `with_bisect_variant(BisectVariant)` | Sets `bisect_variant = Some(v)`. Selects an in-tree scheduler-policy variant for bench-driven A/B research. Production code leaves this `None`. |

## Methods

### `estimated_total_ns`

```rust
pub fn estimated_total_ns(&self) -> Option<u64>
```

Returns `estimated_per_item_ns * batch_size` saturating, or `None` if no estimate is set.

### `effective_ns_per_elem`

```rust
pub fn effective_ns_per_elem(&self) -> Option<u32>
```

Returns the per-element cost estimate this dispatch should use, accounting for the active class. When the plan's `estimated_per_item_ns` is `Some(ns)`, that value wins; otherwise falls back to the active-profile default (12 ns for PortBound, 600 ns for LatencyBound, 50 ns for MemoryBound, `None` for Unspecified). The bisect splitter consults this when choosing a leaf count.

### `effective_oversubscription_log2`

```rust
pub fn effective_oversubscription_log2(&self) -> u8
```

Returns the per-call leaf-count multiplier this dispatch should use. Same precedence as above: explicit `Some(log2)` wins; otherwise falls back to the active-profile default (2 for LatencyBound, 1 for PortBound / MemoryBound / Unspecified). Always returns a value, never `None` - the splitter always needs SOME multiplier.

### `effective_use_smt`

```rust
pub fn effective_use_smt(&self) -> bool
```

Returns whether SMT siblings should activate for this dispatch, accounting for both the plan's `use_smt` field AND the variance-driven SMT-suppression observer. When the per-leaf cv-squared sampler indicates uniform-cost work (low variance), this returns `false` even if `plan.use_smt` is `true`, because SMT-2 siblings help when they can fill stall bubbles in heterogeneous workloads but hurt when every leaf is the same shape (the siblings would contest the same execution unit). See the [load-bearing invariants](../explanation/Architecture-Overview.md) for the full mechanism.

**Which variance it reads.** The figure is the delta window the site's classifier last ticked over, through `CallSiteState::window_cv2_per_mille`, which is the same quantity the `cv2_low_per_mille` threshold bounds when a class is decided. The site's lifetime `cv2_per_mille` answers only until a window has been classified. That distinction is load-bearing: the lifetime figure is an equal-weight average over every leaf the site has ever run, so spread entering it during a busy stretch can be diluted only by running enough later leaves to outweigh it, and an SMT decision resting on it does not come back when the host goes quiet. A site-less plan still consults the process-wide counters.

### `pick_backend`

```rust
pub fn pick_backend(&self) -> BackendRef
```

Resolves the backend this plan should dispatch to:

1. If `backend_hint` is `Some(b)` AND a backend with id `b` is registered: returns that backend.
2. Otherwise: returns the always-available CPU backend ([`cpu_backend()`](Backend-System.md#cpu_backend)).

This is the single resolution point every routing helper goes through; consumers don't handle hint / fallback logic themselves.

### `optimal_chunk_count`

```rust
pub fn optimal_chunk_count(&self, workers: usize) -> Option<u32>
```

Tiny-Tasks model (Acar 2013):

```text
C_opt = clamp(sqrt(W * P / (O + S)), 1, N)
```

Where `W` is total estimated work in ns (`estimated_per_item_ns * batch_size`), `P` is `workers`, `O` is `task_overhead_ns`, `S` is [`task_span_ns`](#task_span_ns-optionu32) (zero when unset), and `N` is `effective_task_count` (falling back to `batch_size`).

Returns `None` if `estimated_per_item_ns` or `task_overhead_ns` is unset, in which case callers fall back to the SLAW splitter's budget heuristic. It reads `estimated_per_item_ns` as a field, and a profile fills that field with a default, so a plan stating only `task_overhead_ns` gets an answer computed from a cost its caller never wrote.

Derivation: total-time = `serial_work / C + (O + S) * C`. A chunk pays the scheduler's overhead and its own serial span once each whatever work it carries, so the two enter as one per-chunk fixed cost. `d/dC = -W/C^2 + (O + S) = 0`, giving `C = sqrt(W / (O + S))`. Including parallelism (`P` workers running concurrently) bumps the optimal `C` by `sqrt(P)` because each worker's fixed cost is paid once but the work is divided P-ways.

### `optimal_chunk_count_for`

```rust
pub fn optimal_chunk_count_for(&self, workers: usize, n: usize) -> Option<u32>
```

The same model over `n` items instead of over the count the plan carries. A plan's `batch_size` is not always the length of the slice a helper is about to walk: an entry probe has consumed a prefix, or one plan is reused across calls. `optimal_chunk_count` delegates to this with its own count.

At least one chunk and at most `n`. Saturates at `u32::MAX` rather than wrapping, because an item count past that range asks for more chunks than the return type can name.

This is what the in-place chunked walks consult. [`for_each_chunk_indexed_min_leaf` and `for_each_chunk_triple_min_leaf`](Sched-Module-Reference.md#for_each_chunk_indexed-and-for_each_chunk_indexed_min_leaf) derive their leaf width from it when the plan carries both `estimated_per_item_ns` and `task_overhead_ns`, treating the caller's `min_leaf` as a floor under the derived width. Those walks additionally require the per-item cost to have been stated by the caller or measured by the entry probe; a profile default does not reach them.

### `resolved_workers`

```rust
pub fn resolved_workers(&self) -> usize
```

How many workers will actually run this plan's work: the process arena's primaries, plus its SMT siblings when the plan wakes them, capped by [`worker_cap`](#worker_cap-optionu32).

Under the default worker sizing this equals the arena's whole width. The per-node count defaults to the node's logical threads, and `NumaArena::new` spawns an SMT extension only when the primaries do not already cover them, so primaries equal logical threads and there are no siblings to park. A 24-thread host reads 24 whatever the plan says about SMT.

It diverges from `NumaArena::total_workers` only where the primaries are fewer than the logical threads: `FLYNNEL_SCHED_PHYSICAL_ONLY=on`, `FLYNNEL_SCHED_SMT=off`, or an explicit `FLYNNEL_SCHED_WORKERS` below the logical count. There the siblings exist and park unless a dispatch with `use_smt` is in flight, so `total_workers` counts threads that exist rather than threads that run, and the Tiny-Tasks model sized against it overstates parallelism twofold and asks for chunks about 1.4 times too narrow.

It is also capped by the CPUs the process is allowed to use at that moment, from `sched::host_width::allowed_parallelism`. The pool is spawned once and its threads outlive a change to the process affinity mask or the cgroup CPU quota, so on a host that has narrowed since startup the arena counts workers that can no longer reach a core, and chunking against that count divides work among threads that will not run it. The query honors both the affinity mask and the cgroup quota and is re-read at most every 250 ms, because it costs a syscall and, on Linux, a cgroup read.

Starts the arena if it is not already running, so it is not a free inspection on a process that has not yet used the pool.

## Example

```rust
use flynnel::{JobPlan, DispatchProfile, Backend, Variant};

let plan = JobPlan::set_profile(8, 1024, DispatchProfile::LatencyBound)
    // use_smt = true, ns_per_elem = 600, oversubscription_log2 = 2
    .with_variant(Variant::Correct)                      // bit-exact requirement
    .with_cost_ns_per_elem(2500)                          // override with measured cost
    .with_task_overhead_ns(300)                          // ~300 ns join cost
    .with_backend(Backend::Cuda { device_id: 0 });       // prefer GPU when registered

assert_eq!(plan.estimated_total_ns(), Some(2_500 * 1024));
let opt = plan.optimal_chunk_count(16).unwrap();   // 16 workers
```
