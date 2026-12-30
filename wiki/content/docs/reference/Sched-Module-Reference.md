---
title: Sched Module Reference
weight: 3
---

Every primitive in the `flynnel::sched` module, organized by Flynn axis. The workhorses (`join`, `for_each_chunk`, `for_each_indexed`, `for_each_chunk_ref`, `cooperative_join_n`, `join_hybrid`, `hybrid_pipeline`, `race_variants`, `CancelToken`, `k_join`) are also exposed at the crate root (`flynnel::*`).

## Index by Flynn axis

| Axis | Primitive | Module |
|------|-----------|--------|
| MIMD | `join`, `join_context`, `join_default` | [arena](#arena) |
| MIMD | `for_each_chunk` family, `for_each_indexed`, `for_each_chunk_ref` | [par_iter](#par_iter) |
| MIMD | `run_job`, `run_job_from` (the built-in operations of `flynnel::kernels`) | [run_job](#run_job) |
| MIMD const-K | `k_join`, `k_join_with_plan` | [k_join](#k_join) |
| SIMC | `cooperative_join_n` (identical closures) | [cooperative](#cooperative) |
| MIMC | `cooperative_join_n` (heterogeneous closures, one role per closure) | [cooperative](#cooperative) |
| MIMT single-pair | `join_hybrid` | [hybrid](#hybrid) |
| MIMT pipelined | `hybrid_pipeline` | [hybrid](#hybrid) |
| MIMT measured placement | `hybrid_auto`, `hybrid_auto_split`, `hybrid_auto_split_ranges`, `SplitReport`, `Placement` | [hybrid](#hybrid) |
| MISD | `race_variants` (first tolerable result wins, losers cancel) | [race](#race) |
| MIMD explore + select | `explore_select` (all explorers finish, best-by-comparator wins) | [race](#race) |
| Racing family | `race_any` (hedged), `race_quorum` (k-of-n), `race_refute` (duel), `race_agree` (consensus), `race_deadline` (anytime), `race_tournament` (successive halving), `race_statistical` (Hoeffding) | [race](#the-racing-family) |
| One-task-per-element | `par_map_in_place`, `par_zip_apply` | [par_iter](#par_iter) |
| Map + serial fold | `par_map_serial_reduce` (parallel map overlapped with in-order serial combine) | [pipeline](#pipeline) |
| Pipelines | `run`, `run_dyn`, `PipelineStage`, `FnStage` | [pipeline](#pipeline) |
| HW regions | `run_in_region`, `MatrixModeBackend`, `ScalarFallback` | [mode_region](#mode_region) |
| Async helpers | `IoPool`, `submit_io_or_inline`, `global_io_pool` | [io_pool](#io_pool) |
| Calibration | `spawn_calibration`, `timed_avg_ns` | [bg_calibration](#bg_calibration) |
| Prefetch | `prefetch_into_l2`, `prefetch_into_l3`, inline variants | [prefetch](#prefetch) |
| NUMA alloc | `NumaAlloc`, `NUMA_NODE_LOCAL` | [numa_alloc](#numa_alloc) |
| Memory prep | `bg_zero::prepare`, `bg_zero::Handle` | [bg_zero](#bg_zero) |
| Verification | `VerifyChain`, `VerifyHasher`, `default_hasher` (feature `verify-chain`) | [verify_chain](#verify_chain-feature-verify-chain) |
| Observability | `split_multiplier`, `set_split_multiplier`, `spawn_observer`, `LeafStats` | [split_observer](#split_observer) |
| Tier policy | `JobPlan`, `SchedTier`, `HwClass`, `kband_for`, `pick_tier` | [plan](JobPlan-Reference.md) |
| Idempotent jobs | `IdempotentJob`, `run_idempotent` | [idempotent](#idempotent) |
| Unified user-facing | `AdaptiveDispatcher`, `execute_streaming` / `execute_cooperative` / `execute_for_each` / `execute_indexed` | [dispatch](#dispatch) |
| Declarative shape hint | `WorkloadShape` enum + `hints()` mapping | [workload_shape](#workload_shape) |
| Runtime profile migration | `WorkloadClass`, `migrate_workload_class`, `active_dispatch_profile` | [adaptive_profile](#adaptive_profile) |
| Per-call-site adaptive state | `CallSiteState`, `SiteRef`, `PolicyArm`, `Placement` | [call_site](#call_site) |
| Threshold calibration | `ClassThresholds`, `class_thresholds`, `calibrate_class_thresholds`, `spawn_class_threshold_calibration` | [adaptive_profile](#adaptive_profile) |
| Runtime backing migration | `AdaptiveWorker`, `AdaptiveStealer`, `KGating` tag swap | [adaptive_worker](#adaptive_worker), [k_gating](#k_gating) |
| Runtime backend migration | `active_backend_id`, `migrate_backend`, `resolve_active_backend` | [adaptive_backend](#adaptive_backend) |
| In-house Chase-Lev | `Worker`, `Stealer`, `Steal`, `new_chase_lev` | [chase_lev_local](#chase_lev_local) |
| In-house MPMC ring | `FlynnelRing`, `PushResult`, `PopResult` | [flynnel_ring](#flynnel_ring) |
| In-house SPSC ring | `new_spsc`, `Producer`, `Consumer` (Lamport zero-CAS) | [flynnel_ring_spsc](#flynnel_ring_spsc) |
| In-house MPSC ring | `new_mpsc`, `MpscProducer`, `Consumer` | [flynnel_ring_mpsc](#flynnel_ring_mpsc) |
| Composed N-by-M grid | `ComposedMpsc`, `ComposedMpmc` (per-producer FIFO; 1.98x-2.15x over Vyukov) | [flynnel_ring_composed](#flynnel_ring_composed) |
| Global injector | `Injector`, `InjectorSteal` | [injector](#injector) |
| Blocking notify channel | `NotifyHub`, `NotifySender`, `NotifyReceiver`, `NotifyShutdownOnDrop` | [notify_ring](#notify_ring) |
| Per-NUMA worker pool | `LocalArena`, `NumaArena` | [arena_local](#arena_local), [arena_numa](#arena_numa) |
| Topology latency | `TopologyLatencyTable`, `topology_latency_table` | [numa_latency](#numa_latency) |

## `arena`

The MIMD entry points. Defined in [`src/sched/arena.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena.rs).

### `join`

```rust,ignore {listing="true"}
pub fn join<A, B, RA, RB>(plan: &JobPlan, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
```

Two-way fork-join. When `pick_tier` places the plan at `Local` or above, `b` goes onto the calling worker's deque, where a peer may steal it, while `a` runs; a `b` nobody stole is popped back and run by the same worker. At `Inline`, or with a plan capped at one worker, `a` then `b` run serially on the caller. The returned tuple is in caller-supplied order regardless of which thread ran which half.

### `join_context`

```rust,ignore {listing="true"}
pub fn join_context<A, B, RA, RB>(plan: &JobPlan, a: A, b: B) -> (RA, RB)
where
    A: FnOnce(bool) -> RA + Send,
    B: FnOnce(bool) -> RB + Send,
    ...
```

Variant of `join` that exposes the migrated / stolen flag to each closure. `a` is called with `injected: bool` (true exactly when this entire `join_context` was cold-injected from outside the worker pool); `b` is called with `stolen: bool` (true exactly when `b` was dequeued and executed by a peer worker). The flag is the key signal for adaptive splitters.

### `join_default`

```rust,ignore {listing="true"}
pub fn join_default<A, B, RA, RB>(
    k_outer: u8,
    batch_size: u32,
    a: A,
    b: B,
) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
```

Convenience: builds `JobPlan::new(k_outer, batch_size)` and calls `join`. Use this when you do not need to customize `hw_class` / `variant` / `numa_hint`.

### `global_local_arena`

```rust,ignore {listing="true"}
pub fn global_local_arena() -> &'static Arc<NumaArena> {
```

The lazily started, process-global NUMA-aware arena. On a single-NUMA host it is one sub-arena; on a multi-NUMA host (Genoa, dual-socket Xeon, Threadripper) it has one sub-arena per NUMA node, sized from `cpu_info` with the environment overrides. Workers are pinned to CPUs only with `FLYNNEL_SCHED_PIN=on`; by default they are not pinned. Starting it also starts this process's dispatch calibration on a thread of its own, so the draw is never part of a caller's dispatch. `global_local_arena_started()` reports whether it has started without starting it.

No caller waits on the start. First callers that meet each build a pool, the first published is the one used and the others are dropped having started no thread, and the published pool's release spawns one worker per node, which starts the rest off the caller's thread. A dispatch that arrives before they are up queues in the pool and runs as they come, or, from a caller holding a slot, on that caller once its spin is spent.

`NumaArena::debug_snapshot() -> String` renders every node's pool state for hang reports: the sleep-coordinator counters, and per worker the unclaimed body count of each deque tier, the JEC block state, and the stat counters (pops, steals, stolen-from, push refusals), plus every external slot that is claimed or contains work. A watchdog that prints it twice a second apart tells a spinning worker (counters moving) from a blocked one.

### `foreground_waiting`

```rust,ignore {listing="true"}
pub fn foreground_waiting() -> bool {
```

Whether a foreground dispatch is running on the pool. A foreground dispatch is one that:

- Is made from a thread outside the pool.
- Has a plan not in the background ([`JobPlan::in_background`](JobPlan-Reference.md#background-bool)), with no background scope open on its thread.
- Has claimed an external slot, or went through the injector because every slot was claimed.

A dispatch that runs on its calling thread alone takes no worker and is not counted, and neither is one made from inside a pool job, which is part of that job's own dispatch. The pool's start-up calibration dispatches from a thread of its own and counts while it runs.

A foreground dispatch's slot claim is the mark, so marking costs its own path no extra read. The slot word stores each held slot's bit in its low half and, for a background dispatch's slot, the same bit in its high half, and this reads one word per node.

The background dispatch entries read it between leaves and start no further leaf once it returns true. A leaf body with long work can read it too and return early. It does not start the pool, and returns false until the pool has started. It is exported as `flynnel::sched::foreground_waiting`.

## `par_iter`

The bisecting parallel-iterator family. Defined in [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs).

### The first items of a call

When the plan states no time for an item, the calling thread runs the first items of most calls and measures them. The pool gets the rest only when the other workers would take enough work off the calling thread, which is the `collapse_threshold_ns` of the [host dispatch profile](#host-dispatch-profile). [How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md#without-a-time-in-the-plan) describes the steps.

Calls with a stated time can start this way too. The stated time then makes the call shorter than the threshold, but an earlier short call from the same source line has taken longer than the threshold. Such a call always starts on the calling thread.

In every function, the times of earlier calls from the same source line can send all the items to the pool at once. This happens in two cases:

- The smallest chunk usually takes at least the threshold, and the other workers would take at least four times the threshold off the calling thread.
- The call has at least 256 items, and the other workers would take at least twice the threshold off the calling thread. In the second call and in one of 64 later calls, the calling thread measures the first items again.

This table lists the other calls that start on the pool:

| Functions | Calls that start on the pool |
|---|---|
| `for_each_chunk`, `for_each_chunk_min_leaf`, `for_each_chunk_indexed`, `for_each_chunk_triple`, `flat::par_for_each_mut`, `flat::par_for_each_chunk_mut` | The first call of a source line whose plan has `use_smt` on. |
| `for_each_chunk_indexed_min_leaf`, `for_each_indexed`, `for_each_chunk_ref`, `collect_indexed` and its variants, `run_job` | Every call whose plan has `use_smt` on. |
| `for_each_fixed_chunk`, `par_map_in_place`, `par_zip_apply`, `for_each_chunk_triple_min_leaf` | Calls whose plan has `use_smt` on, when there is a worker for each chunk. First calls with at least 256 items and fewer than eight chunks for each worker. Later calls whose chunks usually take at least as long as a dispatch. |

`JobPlan::new` turns `use_smt` on for 32 items or fewer.

Flynnel measures the time of the pool's part of each call and compares it with the time that the calling thread needs for the same items. The time that the pool lost is added for each source line, and the time that it saved is subtracted. One call counts at most four times its own time on the calling thread. When the sum is twelve times the time of a call, the next call is a test on the calling thread.

When the calling thread was faster in the test, it runs the calls of this source line for as long as the time that was lost. Each further test with the same result doubles this. The longest time is 32 times the lost time or 250 ms, whichever is longer. During this time, the pool still gets the rest of a call when it takes more work off the calling thread than it has lost.

Calls with a stated time are not compared, unless the calling thread measures their first items. Neither are the calls that start on the pool because `use_smt` is on, in the functions of the first two table rows except `for_each_chunk_triple`.

No item may wait for another item of the same call, because one thread can run both. [How A Call Runs](How-A-Call-Runs.md#an-item-must-not-wait-for-another-item) has an example.

### `for_each_chunk`

```rust,ignore {listing="true"}
pub fn for_each_chunk<T, F>(plan: &JobPlan, items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
```

Cuts `items` into halves until a piece has the smallest size, and runs `op` on the pieces in parallel. The smallest size is the number of items that take the time of one dispatch, and at most `MIN_LEAF_ITEMS` (256). `for_each_chunk_min_leaf` takes a maximum of your own in place of 256.

Work stealing sets how often a worker cuts, after SLAW (Scalable Locality-aware Adaptive Work-stealing; Guo, Zhao, Cavé and Sarkar, IPDPS 2010). A worker cuts further when another worker has taken one of its halves. [How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md#how-many-chunks-a-call-has) gives the rules.

### `for_each_fixed_chunk`

```rust,ignore {listing="true"}
pub fn for_each_fixed_chunk<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    chunk_size: usize,
    op: F,
)
```

Runs `op` on chunks of exactly `chunk_size` items. Only the last chunk is smaller, when `chunk_size` does not divide the number of items. Use it when you know the shape of a chunk, such as one row of a table, or the 64 items that fill 16 ZMM registers of 4 lanes each.

Each chunk is one job. Chunks that take less time than a dispatch share a job, once Flynnel knows the time of an item.

### `for_each_chunk_triple` and `for_each_chunk_triple_min_leaf`

```rust,ignore {listing="true"}
pub fn for_each_chunk_triple<T1, T2, T3, F>(
    plan: &JobPlan,
    out: &mut [T1],
    a: &[T2],
    b: &[T3],
    op: F,
)
```

Apply `op` to every chunk-triple of `(out, a, b)` in parallel. All three slices must have the same length. Used for `out = f(a, b)` slice kernels (mul_slice / add_slice / sub_slice). The `_min_leaf` variant takes a caller-supplied leaf floor (use `min_leaf = 1` for heavy per-element work like row-update or per-row spmv). With an explicit per-item estimate on the plan whose total is under the host's measured collapse threshold (`par_iter::inline_collapse_threshold_ns`, floored at the pool's measured dispatch cost), both run `op` once over the whole slices on the calling thread, as `for_each_chunk` does.

`min_leaf` is a floor on leaf size and `out.len() / min_leaf` caps the leaf count, and the Tiny-Tasks sizing described under [`for_each_chunk_indexed_min_leaf`](#for_each_chunk_indexed-and-for_each_chunk_indexed_min_leaf) applies here too.

### `for_each_chunk_indexed` and `for_each_chunk_indexed_min_leaf`

```rust,ignore {listing="true"}
pub fn for_each_chunk_indexed<T, F>(plan: &JobPlan, items: &mut [T], op: F)
```

Indexed-collect pattern: closure receives `(start_idx, &mut [T])` so the body can know the absolute slot index. The `_min_leaf` variant takes a caller-supplied floor (use `min_leaf = 1` for heavy per-element work like matmul O(k), spmv O(nnz_per_row), LU row update, Jacobi rotation, etc.). With an explicit per-item estimate on the plan whose total is under the host's measured collapse threshold (`par_iter::inline_collapse_threshold_ns`, floored at the pool's measured dispatch cost), both run the body once on the calling thread, as `for_each_chunk` does.

#### What `min_leaf` bounds

It is a floor on the size of a leaf, not a granularity leaves are multiples of. The recursion stops at `min_leaf` items, so `items.len() / min_leaf` is a hard cap on how many leaves can ever exist, whatever the worker count. Tying it to a cache blocking width therefore caps the parallelism at `items.len() / width`, and a sweep of that width is also a sweep of the leaf count.

`for_each_chunk_min_leaf` bounds from the opposite side: there the value caps what `adaptive_min_leaf` may return, so the recursion stops at or below `min_leaf` and the same quotient is a lower bound on the leaf count. `for_each_chunk_ref` takes a chunk width rather than a bisect bound.

#### Tiny-Tasks sizing

When the plan has both `estimated_per_item_ns` and `task_overhead_ns`, the leaf width comes from [`JobPlan::optimal_chunk_count_for`](JobPlan-Reference.md#optimal_chunk_count_for), and `min_leaf` is the floor under it rather than the leaf width itself.

A time that the calling thread has measured on [the first items](#the-first-items-of-a-call) counts as present, so a plan that sets only `task_overhead_ns` uses the model with that time. A plan with neither, or with only the per-item cost, does not use the model.

The model divides by [`resolved_workers`](JobPlan-Reference.md#resolved_workers), the workers that actually run, not the pool width that counts parked SMT siblings.

#### Background plans

With a plan [`in_background`](JobPlan-Reference.md#background-bool), `for_each_chunk_indexed_min_leaf` and the entries built on it (`for_each_chunk_indexed`, `for_each_indexed`, `for_each_chunk_ref`) read [`foreground_waiting`](#foreground_waiting) before each leaf, before each part that the calling thread measures, and before each split. The first read that returns true stops the dispatch:

- No further leaf starts.
- The leaves already running finish, and the call returns once they have.
- `par_iter::last_background_stopped() -> bool` then returns true on the calling thread. It is false until the thread makes a background dispatch, and a dispatch not in the background leaves it as it was.
- The stopped call's skipped leaves and wall time are not recorded at its call site.

`examples/background_lane.rs` times a foreground dispatch arriving while a background one occupies every worker, against the same dispatch alone and with plain and flag-checked dispatches in the background's place.

### `for_each_indexed` and `for_each_chunk_ref`

```rust,ignore {listing="true"}
pub fn for_each_indexed<F>(plan: &JobPlan, n: usize, min_leaf: usize, f: F)
where
    F: Fn(usize) + Sync,

pub fn for_each_chunk_ref<T, F>(plan: &JobPlan, items: &[T], min_leaf: usize, f: F)
where
    T: Sync,
    F: Fn(usize, &[T]) + Sync,
```

`for_each_indexed` calls `f(i)` for every `i` in `0..n` in parallel, each index exactly once, with no slice to mutate. It fits the read-only and side-effect shapes: fill a row of a buffer the closure addresses itself, fault a page per index, declare a cell per id through a shared resolver. It runs the indexed bisect over a zero-sized slice of length `n`, so the measured first items, the per-call-site statistics and the lazy-steal bisect apply unchanged and nothing is allocated for the slice.

`for_each_chunk_ref` is the read-only counterpart of `for_each_chunk_indexed_min_leaf`, for a body that needs a fixed batch width and never writes its input. `chunk` is `items[start..start + min_leaf]` except on the trailing chunk, and the chunks tile the slice exactly once.

Both are re-exported at the crate root.

### `collect_indexed` and variants

```rust,ignore {listing="true"}
pub fn collect_indexed<R, F>(plan: &JobPlan, n: usize, min_leaf: usize, f: F) -> Vec<R>
```

Parallel `(0..n).map(f).collect()` with `MaybeUninit` backing. Variants:

- `collect_indexed_heartbeat`: rdtsc-polling heartbeat splitter.
- `collect_indexed_token_bucket`: token-bucket promotion (work amplifies as steals fire).
- `collect_indexed_tiny_tasks`: Tiny-Tasks (Acar 2013) cost-model splitter, uses `plan.optimal_chunk_count`.

### `reduce_chunks`

```rust,ignore {listing="true"}
pub fn reduce_chunks<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: I,
    fold: F,
    reduce: R,
) -> A
```

Map-fold-reduce: each leaf chunk folds into an accumulator `A`; chunk-level accumulators reduce pairwise into a single result. The familiar Rayon-shape parallel reduction.

`init` makes a new accumulator for each chunk. `reduce` gets the accumulators in the order of the items, and it must be associative.

An item that takes the time of a dispatch or longer can be a chunk of its own. Shorter items share a chunk, because each chunk also needs an accumulator and a call of `reduce`. The smallest chunk then takes four times the `collapse_threshold_ns` of the [host dispatch profile](#host-dispatch-profile), or it has 256 items. It is never too large for each worker to get one.

`par_iter::last_reduce_chunks_path()` returns how the last call on the calling thread ran: `Bisect` or `Flat` when the pool took part, and `Caller` when one thread folded the whole input.

### Host dispatch profile

```rust,ignore {listing="true"}
pub struct HostDispatchProfile {
    pub dispatch_cost_ns: u64,
    pub collapse_threshold_ns: u64,
    pub jec_wake_threshold_ns: u64,
}

pub fn host_dispatch_profile() -> HostDispatchProfile {
pub fn routing_dispatch_profile() -> HostDispatchProfile {
pub fn calibrate_host_dispatch() -> HostDispatchProfile {
pub fn inline_collapse_threshold_ns() -> u64 {
pub fn pool_dispatch_cost_ns() -> u64 {
pub fn jec_wake_threshold_ns() -> u64 {
pub fn measured_collapse_threshold_ns() -> Option<u64> {
```

The profile is three figures in nanoseconds, drawn on this host's pool, and every data-parallel dispatch routes on it.

| Field | What it is |
|---|---|
| `dispatch_cost_ns` | The wall time of one join whose two halves are one item each: the median of 1024 such joins. |
| `collapse_threshold_ns` | The total work below which a body finishes sooner on the calling thread than dispatched, never below `dispatch_cost_ns`. |
| `jec_wake_threshold_ns` | The total work from which a dispatch that wakes workers through the sleep counter finishes no later than one that only polls. |

`inline_collapse_threshold_ns`, `pool_dispatch_cost_ns` and `jec_wake_threshold_ns` each return one field of `host_dispatch_profile()`. `measured_collapse_threshold_ns` returns the installed collapse threshold, or `None` before a profile is installed, and never starts a calibration.

#### Where the figures come from

The first of these that applies is installed:

1. `FLYNNEL_HOST_PROFILE_NS` pins all three figures, and nothing is measured ([Environment-Variables](Environment-Variables.md#flynnel_host_profile_nsdispatchcollapsewake)).
2. With the default `persisted-calibration` feature, the calibration table's stored record, when the serve policy admits it and it is within the age bound ([Calibration](Environment-Variables.md#calibration)).
3. A draw on this host. With the feature, the draw is offered to the table for later processes to read; without it, every process draws its own.

The pool starts the calibration on a thread of its own as it starts. A dispatch never waits for a draw: until the profile is installed it routes on `routing_dispatch_profile`, which returns the stored record's figures while a draw replaces them, and zeros when there is no record. With zeros nothing collapses inline, a leaf sized from a per-item cost has one item, and `for_each_chunk` takes the wake path.

`host_dispatch_profile` waits for the installed figures, and runs the calibration on the calling thread when no other thread has claimed it. On a pool worker it returns `routing_dispatch_profile` instead, because a draw dispatches into the pool. `calibrate_host_dispatch` runs the three steps above now and installs the result for the whole process, whatever its caller does with the returned value.

A draw requested on a pool worker runs on a thread outside the pool while the worker runs pool jobs. On a worker, a join pops back the half it pushed before a parked peer can take it, so a draw there would time an inline pass:

| Host | Dispatch cost drawn on a worker | Drawn outside the pool |
|---|---|---|
| A 24-thread Windows host | 100 ns | 1300 to 4800 ns |
| Ubuntu 24.04 in a 16-processor virtual machine on a Ryzen 7 5700G | 170 to 181 ns | 1300 to 2200 ns |

#### How a draw measures

- The body is eight dependent multiply-rotate steps per item, compute-bound at about 8 ns an item, so the dispatched body scales with cores as estimated work does.
- Sixteen dispatches of four 256-item leaves run first and are discarded, to wake the pool and fault the buffer in.
- The dispatch cost is the median of 1024 joins of two one-item halves, timed directly rather than as a difference of two timings.
- The collapse threshold is the median of nine sweeps, floored at the dispatch cost. A sweep doubles the item count from 1024 to 131072 and times the serial and the dispatched body at each count, each as the fastest of nine runs. Its crossover is the serial time at which the dispatched body first finishes no later, interpolated between the last two counts.
- The wake threshold is the median of nine sweeps that time the dispatched body under the polling scope against the wake scope.
- A sweep whose second side never catches up reports its first side's time at the largest count, so a draw on a loaded host collapses more work inline and wakes later, never the reverse.

A streaming body would measure the memory system instead. On a 24-thread host the pool never beat a serial stream at any count the sweep times, so a threshold drawn from one would collapse inline compute that the pool runs eight times faster.

#### Readers

| Reader | Figure | Use |
|---|---|---|
| The inline collapse | `collapse_threshold_ns` | A plan whose explicit per-item estimate puts the total under it runs the body once on the calling thread. |
| The collapse's overrun check | `collapse_threshold_ns` | After a collapsed body has run longer than the threshold, later calls from its call site do not collapse for the rest of the process. The calling thread [measures their first items](#the-first-items-of-a-call), as it does without a stated time. |
| The tier resolution's heavy-item override | `collapse_threshold_ns` | A stated or measured time whose total is at least the threshold sends to the pool a small batch the tier would otherwise run inline. |
| [The first items of a call](#the-first-items-of-a-call) | `collapse_threshold_ns` | The pool gets the rest of a call when the other workers would take at least this much work off the calling thread. A call with fewer than 256 items needs four times as much in `for_each_chunk_indexed`, `for_each_chunk_triple`, `for_each_chunk_triple_min_leaf`, `for_each_fixed_chunk`, `par_map_in_place`, `par_zip_apply` and `reduce_chunks`. |
| Leaf sizing | `dispatch_cost_ns` | The leaf floor is the number of items in one dispatch cost of work, at a stated, measured or call-site-measured per-item cost, and never above the caller's floor. |
| The polling and wake switch in `for_each_chunk` | `jec_wake_threshold_ns` | A plan whose estimated total is at least the threshold takes the sleep-counter wake path, and one under it only polls. |
| [`effective_spin_before_yield_ns`](JobPlan-Reference.md#effective_spin_before_yield_ns) | `collapse_threshold_ns` | A waiter polls this long before it yields, or yields at once when the plan's per-item cost is at least the threshold. A plan's own `spin_before_yield_ns` replaces it, and it is zero until a profile is installed. |
| The notify ring | `collapse_threshold_ns` | A sender at a full ring, or a receiver in an oversubscribed process, polls this long before it parks. |
| The monitor waits of `FLYNNEL_LEVER_SPIN_MONITOR` and `FLYNNEL_LEVER_LATCH_MONITOR`, both off by default ([Levers](Environment-Variables.md#levers)) | `dispatch_cost_ns` | One monitor-wait round lasts one dispatch cost. |

#### What a per-item estimate changes

`JobPlan::new` gives a plan the classifier's default per-item cost (12, 50 or 600 ns), and the wake switch reads that default. The inline collapse reads only an estimate the caller states with `with_estimated_per_item_ns` or `with_cost_ns_per_elem`, which is the same call. The heavy-item override reads that estimate or the time measured on [the first items](#the-first-items-of-a-call). A plan with no per-item cost, such as one from `JobPlan::bare`, counts its total as unbounded and takes the wake path.

The estimate is a whole number of nanoseconds per item, so an item under a nanosecond is stated as one and its total is overstated.

The collapse applies in every function of `par_iter` except `collect_indexed` and its variants, and in `run_job`. Every data-parallel entry runs on the calling thread when the plan is capped to one worker with `with_workers(1)`. A plan with [`with_caller_runs(false)`](JobPlan-Reference.md#caller_runs-bool) moves the whole call to a worker, and the collapse then runs the body on that worker.

#### Measured figures

| Host | Figure | Processes | Range |
|---|---|---|---|
| Ryzen 9 7900X | Dispatch cost | 4 | 900 to 1100 ns |
| Ryzen 7 2700 | Dispatch cost | 12 | 2100 to 5500 ns |
| Ryzen 9 7900X running other work | Collapse threshold | 9 | 68.2 to 71.0 us |

Each figure is one process's draw. A draw describes the load its process ran under, so the first draw in a loaded process sets that load's figures for the rest of the process.

## `run_job`

The functions that run a built-in operation of `flynnel::kernels` on the workers. Defined in [`src/sched/kernel_jobs.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/kernel_jobs.rs).

```rust,ignore {listing="true"}
pub fn run_job<J: Job>(plan: &JobPlan, items: usize, job: J) -> Result<J::Answer, Refusal> {

pub fn run_job_from<J: Job>(
    from: &'static Location<'static>,
    plan: &JobPlan,
    items: usize,
    job: J,
) -> Result<J::Answer, Refusal> {
```

`run_job` runs the blocks of `job` and returns the job's result. `items` is the length of the job's input: the elements of an array, the bytes of a text, or the number of files. The plan sets how the blocks are shared among the workers. It cannot change the result, because a job cuts its blocks from its input alone. A time stated with [`with_estimated_per_item_ns`](JobPlan-Reference.md) is the time for one of `items`.

`run_job_from` is for a function that runs jobs for its own callers from inside a closure. The function reads `Location::caller()` before the closure and passes it as `from`, and the dispatch is measured at that source line.

Both return the job's `Refusal` when the job refuses. When the plan is [in the background](JobPlan-Reference.md#background-bool) and its dispatch stops before every block has run, the refusal's `id` is `RefusalId::BackgroundStopped`.

Both are re-exported at the crate root.

## `k_join`

Const-generic K-recursion driver. Defined in [`src/sched/k_join.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/k_join.rs).

### `k_join`

```rust,ignore {listing="true"}
pub fn k_join<const K: u32, A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
...
```

At `K <= 4` the function monomorphizes to inline serial `(a(), b())`: no scheduler call, no `JobPlan` built, no overhead. At `K >= 5` it builds a default `JobPlan::new(K as u8, 1)` and delegates to [`arena::join`](#join).

### `k_join_with_plan`

```rust,ignore {listing="true"}
pub fn k_join_with_plan<const K: u32, A, B, RA, RB>(
    plan: &JobPlan,
    a: A,
    b: B,
) -> (RA, RB)
```

Same const-K dispatch but takes an explicit `JobPlan`. Useful when the caller needs to pin `hw_class` / `variant` / `numa_hint`.

Use these when the K parameter is compile-time-known (Karatsuba / NTT / Burnikel-Ziegler recursion): the `K <= 4` branch folds to zero overhead via const propagation.

## `cooperative`

The SIMC and MIMC entry point. Defined in [`src/sched/cooperative.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/cooperative.rs).

### `cooperative_join_n`

```rust,ignore {listing="true"}
pub fn cooperative_join_n<R>(
    plan: &JobPlan,
    closures: Vec<Box<dyn FnOnce() -> R + Send>>,
) -> Vec<R>
```

N-way fork-join. Returns results in caller-supplied order, invariant of which thread executed which closure.

Implementation: at `N = 1` runs inline and at `N = 2` invokes [`arena::join`](#join), both inside the tree variant. At `N >= 3` the shape comes from `plan.cooperative_routing`: `ForceTree`, `ForceMailbox` and `ForceDeque` select one outright, and `Auto`, the default, compares N against the calling thread's node worker count.

Under `Auto`, a fan-out narrower than the pool takes the tree shape: a balanced binary bisect, splitting the list in half (left-biased on odd N) and recursing via `arena::join`. One at or above the pool count takes the flat shape, which then applies its own gate:

- Below 32 times the worker count, the deque fan-out, putting every closure onto the parent worker's own deque for random peer-steal to distribute.
- At or above it, the mailbox fan-out, pushing each closure to one specific worker's mailbox.

The 32x gate is measured rather than set by hand. Mailbox mode leaves the parent and every untargeted worker idle for the wait, because peer-steal reads deques and cannot find a closure in a mailbox. On a 24-worker Zen 4 the deque shape is 2 to 22 percent faster at every width from the pool count to 640, and the mailbox shape wins from 768 upward, by 19 percent at 1024. The CHANGELOG has the table.

Results are in caller-supplied order under every shape. The result order is deterministic given N; the execution shape is not, because it depends on the worker count of the node the call lands on, so the same N can take different shapes on different hosts.

#### SIMC vs MIMC usage

This single primitive covers two distinct Flynn axes depending on what the caller passes in:

- SIMC (Single Instruction, Multiple Cores): all N closures run the same function body over different inputs. The canonical reduction pattern: every closure produces the same kind of partial result, and the partials combine in the order given.
- MIMC (Multiple Instruction, Multiple Cores): the N closures have different function bodies, one per role, such as closures summing disjoint parts beside one running a calibration probe over the whole input. The closures run at once with no order among them, so a role that needs another's result (a pivot before its application, a proposal before its evaluation) belongs in a second call after the first returns.

The primitive does not distinguish the two; it accepts any `Vec<Box<dyn FnOnce() -> R + Send>>` and runs them as one cooperative call. What the caller puts inside the boxes sets the Flynn axis.

#### Example: SIMC (identical closures, partial-sum reduce)

```rust {filename="simc.rs"}
use std::sync::Arc;

use flynnel::{JobPlan, cooperative_join_n};

fn main() {
    let data: Arc<Vec<u64>> = Arc::new((0..1_000_000).collect());
    let n_lanes = 16;
    let chunk = data.len() / n_lanes;
    let closures: Vec<Box<dyn FnOnce() -> u64 + Send>> = (0..n_lanes)
        .map(|i| -> Box<dyn FnOnce() -> u64 + Send> {
            let d = Arc::clone(&data);
            let lo = i * chunk;
            let hi = if i == n_lanes - 1 { d.len() } else { lo + chunk };
            Box::new(move || d[lo..hi].iter().sum())
        })
        .collect();
    let partials = cooperative_join_n(&JobPlan::new(8, 1024), closures);
    println!("{} partials, first {}, total {}", partials.len(), partials[0], partials.iter().sum::<u64>());
}
```

```text {filename="Output"}
16 partials, first 1953093750, total 499999500000
```

All 16 closures run the same function body (`d[lo..hi].iter().sum`) over different ranges. SIMC.

#### Example: MIMC (heterogeneous closures, role specialization)

```rust {filename="mimc.rs"}
use std::sync::Arc;

use flynnel::{JobPlan, cooperative_join_n};

// Each role returns a different kind of value, so the results share one enum.
enum Role {
    Sum(f64),
    Max(f64),
    Count(usize),
    Probe(bool),
}

fn main() {
    let data = Arc::new(vec![1.0_f64, 2.0, 3.0, 4.0, 5.0]);
    let (a, b, c, d) = (Arc::clone(&data), Arc::clone(&data), Arc::clone(&data), Arc::clone(&data));
    let closures: Vec<Box<dyn FnOnce() -> Role + Send>> = vec![
        Box::new(move || Role::Sum(a.iter().sum())),
        Box::new(move || Role::Max(b.iter().copied().fold(f64::MIN, f64::max))),
        Box::new(move || Role::Count(c.iter().filter(|&&x| x > 2.0).count())),
        // The calibration probe: whether every input is finite.
        Box::new(move || Role::Probe(d.iter().all(|x| x.is_finite()))),
    ];
    for role in cooperative_join_n(&JobPlan::new(8, 1024), closures) {
        match role {
            Role::Sum(s) => println!("sum {s}"),
            Role::Max(m) => println!("max {m}"),
            Role::Count(c) => println!("count {c}"),
            Role::Probe(p) => println!("probe {p}"),
        }
    }
}
```

```text {filename="Output"}
sum 15
max 5
count 3
probe true
```

Four closures, four distinct roles, one cooperative sync boundary. MIMC.

See [`benches/flynn_axes.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/benches/flynn_axes.rs) for the criterion benches that exercise the 4-way heterogeneous reduce and the pivoted-LU step MIMC shapes, and [`examples/dispatcher_per_axis.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/dispatcher_per_axis.rs) for a runnable MIMC walk-through through the AdaptiveDispatcher.

## `hybrid`

The MIMT entry point. Defined in [`src/sched/hybrid.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/hybrid.rs).

### `join_hybrid`

```rust,ignore {listing="true"}
pub fn join_hybrid<RA, RB, A, B>(plan: &JobPlan, cpu_work: A, gpu_work: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB + Send + 'static,
    RA: 'static,
    RB: Send + 'static,
```

Runs `cpu_work` on the calling thread and `gpu_work` on whichever backend [`JobPlan::pick_backend`](JobPlan-Reference.md#pick_backend) selects. Results return as `(cpu_result, gpu_result)` in caller-supplied order.

Use this for one pair of independent CPU + GPU closures that should run concurrently. For iterated coupled workloads where the GPU half consumes outputs the CPU half produced and feeds the next CPU stage, see [`hybrid_pipeline`](#hybrid_pipeline) instead.

When either closure panics, the call panics too. A panic of the second closure is raised on the calling thread after the first closure has ended.

#### Example

```rust {filename="join_hybrid.rs"}
use flynnel::{Backend, JobPlan, join_hybrid};

fn main() {
    // The second closure runs on the CUDA backend when one is registered for
    // device 0, and on the CPU backend otherwise.
    let plan = JobPlan::new(8, 1024).with_backend(Backend::Cuda { device_id: 0 });
    let (cpu_sum, gpu_sum) = join_hybrid(
        &plan,
        || (0..512u64).sum::<u64>(),
        || (512..1024u64).sum::<u64>(),
    );
    println!("{cpu_sum} + {gpu_sum} = {}", cpu_sum + gpu_sum);
}
```

```text {filename="Output"}
130816 + 392960 = 523776
```

### `hybrid_pipeline`

```rust,ignore {listing="true"}
pub fn hybrid_pipeline<I, F1, F2, F3, A, B, R>(
    _plan: &JobPlan,
    inputs: I,
    pre_cpu: F1,
    gpu: F2,
    post_cpu: F3,
) -> Vec<R>
where
    I: IntoIterator + Send + 'static,
    I::Item: Send + 'static,
    F1: FnMut(I::Item) -> A + Send + 'static,
    F2: FnMut(A) -> B + Send + 'static,
    F3: FnMut(B) -> R + Send + 'static,
    A: Send + 'static,
    B: Send + 'static,
    R: Send + 'static,
```

Runs three steps for each input: `pre_cpu` on the processor, `gpu` on the graphics card, and `post_cpu` on the processor. Each step runs on a thread of its own outside the pool. A later step of one input therefore runs while an earlier step of the next input runs. After the call, the threads wait 10 seconds for the next call.

The results come back in the order of the inputs. A channel with room for 2 items connects each step to the next one. A step waits while the channel after it is full.

The function does not read the plan. The `gpu` closure calls the backend itself, so move an `Arc` of the backend into the closure.

When a step panics, the steps before it stop at their next result, and the steps after it finish the items they have received. The call then panics with the same message.

#### When to use

- Use it for a calculation that repeats the same three steps for many inputs, such as MCMC, batched CG or MCTS with a network.
- Use [`join_hybrid`](#join_hybrid) when there is one closure for each side and neither needs the result of the other.

#### Example (Metropolis MCMC shape)

```rust {filename="pipeline.rs"}
use flynnel::{JobPlan, hybrid_pipeline};

fn main() {
    let plan = JobPlan::new(8, 1024);

    // CPU stage 1: a proposal of 1024 values from each seed.
    let pre_cpu = |seed: u64| -> Vec<f32> {
        (0..1024u64)
            .map(|i| ((seed * 1103515245 + 12345 + i) & 0xFFFF) as f32 / 65536.0)
            .collect()
    };

    // The GPU stage. A real one dispatches a kernel through a backend the
    // closure captures; this one computes the log-likelihood on the CPU.
    let gpu = |proposal: Vec<f32>| -> (Vec<f32>, f32) {
        let loglik: f32 = proposal.iter().map(|x| -x * x).sum();
        (proposal, loglik)
    };

    // CPU stage 3: the log-likelihood, floored at -100.
    let post_cpu = |state: (Vec<f32>, f32)| -> f32 { state.1.max(-100.0) };

    let accepted: Vec<f32> = hybrid_pipeline(&plan, 0..16u64, pre_cpu, gpu, post_cpu);
    println!("{} results", accepted.len());
}
```

```text {filename="Output"}
16 results
```

See [`benches/mimt_coupled.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/benches/mimt_coupled.rs) for three full coupled-algorithm bench files (MCMC, batched CG, AlphaZero-shape MCTS). On a Ryzen 7 2700 with an RTX 3070 they measured 1.96x for Metropolis MCMC, 2.35x for batched CG and 1.84x for MCTS. The [Benchmarks page](Benchmarks.md#flynn-axes-bench-flynn_axes--simc_--mimt_coupled) says how to run them.

### `hybrid_auto`

```rust,ignore {listing="true"}
pub fn hybrid_auto<R, C, G>(plan: &JobPlan, cpu_impl: C, gpu_impl: G) -> (R, Placement)
where
    R: Send + 'static,
    C: FnOnce() -> R,
    G: FnOnce() -> R + Send + 'static,
```

Measured CPU-vs-backend placement for two implementations of the same computation. The placement keys on the caller-location-resolved `CallSiteState` (or the caller's `plan.site` attachment) bucketed by log2 of `batch_size`:

- Cold bucket: races both sides via [`join_hybrid`](#join_hybrid), timing each end-to-end (queueing + launch + execution). Racing is the calibration; the CPU result is returned, so the race costs one redundant computation rather than a stalled pipeline.
- Warm bucket: routes to whichever side has the lower EWMA and times just that side, so the model stays current.
- Reprobe: a warm bucket races again to measure a workload that has shifted or a device that is free now. The calls between two races are 32 times the slower side's time divided by the faster side's time, rounded up. Two sides that take the same time race on every 32nd call, and a side that takes three times as long races on every 96th.

Returns `(result, Placement)` where [`Placement`](#call_site) reports `Cpu`, `Backend`, or `Race`. End-to-end wall time on the calling side is the only signal; there is no data-residency model, so transfer cost is captured implicitly in the measured backend time. E2E walkthrough: [`examples/hybrid_auto_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/hybrid_auto_demo.rs).

### `hybrid_auto_split`

```rust,ignore {listing="true"}
pub fn hybrid_auto_split<T, CF, GF>(
    plan: &JobPlan,
    items: &mut [T],
    cpu_fn: CF,
    gpu_fn: GF,
) -> SplitReport
where
    T: Send + 'static,
    CF: FnOnce(&mut [T]),
    GF: FnOnce(&mut [T]) + Send + 'static,

pub struct SplitReport {
    pub cpu_items: usize,
    pub backend_items: usize,
    pub cpu_ns: u64,
    pub backend_ns: u64,
    pub cpu_share_per_mille: u32,
}
```

Gives the first part of `items` to `cpu_fn` and the rest to `gpu_fn`, runs both at the same time, and returns when both have finished. Flynnel measures the time that each side needs for one item. The next call with a similar number of items uses these times to choose the share of each side. Each side always gets at least 5 percent of the items. Without a measurement, each side gets half.

`SplitReport` contains the number of items and the time of each side, and `cpu_share_per_mille`, the share of the CPU in thousandths.

### `hybrid_auto_split_ranges`

```rust,ignore {listing="true"}
pub fn hybrid_auto_split_ranges<CF, GF>(
    plan: &JobPlan,
    n: usize,
    cpu_fn: CF,
    gpu_fn: GF,
) -> SplitReport
where
    CF: FnOnce(std::ops::Range<usize>),
    GF: FnOnce(std::ops::Range<usize>) + Send + 'static,
```

Does the same as `hybrid_auto_split`, but passes positions and not items: `cpu_fn` receives `0..mid`, and `gpu_fn` receives `mid..n`. Use it when the data of the card is already in the memory of the card. Your program puts the two results together.

The times are stored for each call site and for each size of `n`, where sizes between two powers of two count as one. For a size without a measurement, the call uses the times of all sizes at this call site.

`gpu_peer::linalg::{gemm,syev,gesvd}_tandem_batched` are built on it.

## `race`

The MISD entry point. Defined in [`src/sched/race.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/race.rs).

### `race_variants`

```rust,ignore {listing="true"}
pub fn race_variants<R, Ff, Fa, Fc>(
    plan: &JobPlan,
    fast: Ff,
    faithful: Fa,
    correct: Fc,
) -> (R, Variant)
where
    R: Send + Sync + 'static,
    Ff: FnOnce(&CancelToken) -> Option<R> + Send,
    Fa: FnOnce(&CancelToken) -> Option<R> + Send,
    Fc: FnOnce(&CancelToken) -> R + Send,
```

Race three variant implementations in parallel:

- `fast`: returns `None` if the fast tier cannot meet its tolerance for this input.
- `faithful`: returns `None` if the faithful tier cannot meet its tolerance.
- `correct`: always succeeds; the final safety net.

Each closure receives a [`CancelToken`](#canceltoken) it can poll at checkpoints (between Newton iterations, between NTT butterfly layers, between Karatsuba recursion levels) to abandon early when a peer has won.

Returns `(R, Variant)` where the `Variant` tag identifies which tier produced the result. The Correct closure always runs to completion (it ignores cancel); cancel only affects Fast / Faithful losers.

### `explore_select`

```rust,ignore {listing="true"}
pub fn explore_select<R, F, B>(
    plan: &JobPlan,
    n: usize,
    explore: F,
    better: B,
) -> Option<(usize, R)>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
    B: Fn(&R, &R) -> bool,
```

The complement of [`race_variants`]. Where `race_variants` is first-past-the-post (the fastest tolerable result cancels the losers, which is MISD speculation), `explore_select` runs every explorer to completion (nothing cancels) and returns the winner by result quality. This is the contract for episode racing and population search: N independent explorers each run a full trajectory, and the best-scoring one (fewest actions, highest reward) is selected, whichever finished first. First-past-the-post would discard a better-but-slower explorer; `explore_select` does not.

- `explore(i)` produces explorer `i`'s result for `i` in `0..n`; the index seeds per-explorer state (clone id, RNG stream).
- `better(a, b)` returns `true` when `a` is strictly better than `b`, fully defining "best" (argmin, argmax, lexicographic, tie-break) without float-`Ord` friction. Ties go to the earlier index, so the winner is deterministic given deterministic explorers.

Returns the winning `(index, result)`, or `None` when `n == 0`. Each explorer is one leaf (`min_leaf = 1`) so N heavy trajectories fan out fully even at small N. E2E walkthrough: [`examples/explore_select_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/explore_select_demo.rs).

### The racing family

`race_variants` and `explore_select` are two ways to do one thing: launch several trials, then act on how they turn out. Racing has more ways than those two. Each primitive below fixes a different combination of three choices (when the ensemble stops, what it returns, and what the losers do), and each matches a distinct kind of work. The [`racing_zoo_demo`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/racing_zoo_demo.rs) runs all of them against known-correct results.

### `race_any`

```rust,ignore {listing="true"}
pub fn race_any<P, F>(plan: &JobPlan, n: usize, attempt: F) -> Option<(usize, P)>
where
    P: Send + Sync + 'static,
    F: Fn(usize, &CancelToken) -> P + Sync,
```

The tail-latency move: fire `n` interchangeable attempts and take the first that finishes. When latency varies (one of several replicas, mirrors or routes), firing a few and taking whichever returns first trims the slow tail. There is no tolerability predicate and no safety net, which is what sets it apart from `race_variants`; speed is the only thing separating the attempts. Losers poll their [`CancelToken`](#canceltoken) and quit. Returns the winning `(index, result)`.

### `race_quorum`

```rust,ignore {listing="true"}
pub fn race_quorum<P, F>(plan: &JobPlan, n: usize, k: usize, attempt: F) -> Vec<(usize, P)>
where
    P: Send + 'static,
    F: Fn(usize, &CancelToken) -> P + Sync,
```

The quorum read: start `n` replicas, act on the first `k` to finish, drop the stragglers (they see cancel and stop). `k` clamps to `n`. The `k` winners come back in completion order, not index order, so the caller sees which replicas were fast.

### `race_refute`

```rust,ignore {listing="true"}
pub enum Settled<P, R> {
    Proved(P),
    Refuted(R),
    Unsettled,
}

pub fn race_refute<P, R, FP, FR>(plan: &JobPlan, prove: FP, refute: FR) -> Settled<P, R>
where
    P: Send + Sync + 'static,
    R: Send + Sync + 'static,
    FP: FnOnce(&CancelToken) -> Option<P> + Send,
    FR: FnOnce(&CancelToken) -> Option<R> + Send,
```

A duel: two sides chase opposite verdicts and the first to settle wins, canceling the other. A SAT portfolio is the clean case: one engine hunts a model, the other a proof of unsatisfiability, and whichever lands first ends it. The same shape drives a capability probe: certify a property absent versus witness it present. The two sides return different types (a model is not a refutation), so the verdict type has a variant for each; if both give up, it is `Unsettled`.

### `race_agree`

```rust,ignore {listing="true"}
pub enum Agreement<R> {
    Consensus {
        value: R,
        agree: usize,
        total: usize,
    },
    Split {
        plurality: usize,
        total: usize,
    },
}

pub fn race_agree<R, F>(plan: &JobPlan, n: usize, threshold: usize, explore: F) -> Agreement<R>
where
    R: PartialEq + Send,
    F: Fn(usize) -> R + Sync,
```

Trust by agreement. Compute a result several ways and believe it only when at least `threshold` of them concur. Where `race_variants` trusts the first tolerable result, `race_agree` trusts nothing until the votes line up, and it reports when they do not, so a silent divergence between two supposedly-equivalent routines surfaces here instead of downstream. Every explorer runs to completion; you cannot count votes you did not collect. Equality drives the tally, so `R: PartialEq` suffices.

### `race_deadline`

```rust,ignore {listing="true"}
impl<R> Anytime<R> {
    pub fn is_expired(&self) -> bool {
    pub fn submit(&self, score: f64, value: R) {

pub fn race_deadline<R, F>(plan: &JobPlan, budget: Duration, n: usize, explore: F) -> Option<(f64, R)>
where
    R: Send,
    F: Fn(usize, &Anytime<R>) + Sync + Send,
```

Time is the terminator, which is what sets this apart from every other race here. The explorers do not finish; they improve. Think tree search under a move budget or an iterative solver with a latency SLA: you spend the whole budget and take the best result found within it. Each explorer loops (improve, [`Anytime::submit`], check [`Anytime::is_expired`]) until the clock flips, then returns. Returns the highest-scored published `(score, value)`. One worker parks on the timer for the budget, so the budget being the point is what makes that trade deliberate.

### `race_tournament`

```rust,ignore {listing="true"}
pub fn race_tournament<R, F, B>(
    plan: &JobPlan,
    n: usize,
    eta: usize,
    base_budget: u32,
    run: F,
    better: B,
) -> Option<(usize, R)>
where
    R: Send,
    F: Fn(usize, u32) -> R + Sync,
    B: Fn(&R, &R) -> bool,
```

Successive halving. What if running every candidate to completion is too expensive, but the first to finish throws away quality? Spend a little on everyone, prune the losers by interim score, and pour the freed budget into the survivors. Each round keeps `ceil(survivors / eta)` candidates and multiplies the budget by `eta`, so work per round stays roughly flat while budget-per-survivor climbs. `run(id, budget)` runs a candidate fresh at the given budget (Hyperband-style); `better(a, b)` is `true` when `a` beats `b`. Returns the final survivor's `(id, result)`.

### `race_statistical`

```rust,ignore {listing="true"}
pub struct StatOpts {
    pub value_range: f64,
    pub delta: f64,
    pub batch: usize,
    pub max_samples: usize,
    pub maximize: bool,
}

pub struct StatOutcome {
    pub winner: usize,
    pub mean: f64,
    pub samples_each: usize,
    pub survivors: usize,
}

pub fn race_statistical<F>(plan: &JobPlan, n: usize, opts: StatOpts, sample: F) -> Option<StatOutcome>
where
    F: Fn(usize) -> f64 + Sync,
```

The trials are noisy, so wall-clock and single-result selection both mislead: one lucky sample means nothing. Each candidate accumulates samples in rounds, and after each round a Hoeffding bound tests whether a candidate's optimistic estimate is already worse than the leader's pessimistic one. If so, that candidate is dropped. Use it to compare noisy estimators, such as a Monte Carlo variant, a stochastic policy or an A/B arm, without paying the full sample budget for every one. The radius is `value_range * sqrt(ln(2/delta) / (2 * n_samples))`; the race stops at one survivor or at `max_samples`.

### `CancelToken`

```rust,ignore {listing="true"}
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
    pub fn is_canceled(&self) -> bool {
    pub fn cancel(&self) {
```

`new` makes a token that is not canceled, as `Default` does. `is_canceled` is one atomic load. `cancel` can be called more than once, and every clone of the token sees it. The races in this module pass each arm a token; `new` is for a race the caller composes itself on [`join`](#join) or the indexed walkers: clone the token into every arm, and the arm that settles calls `cancel`. A token that is never canceled is the honest argument for a path that takes one but has no peers. Re-exported at the crate root.

### `par_map_in_place`

```rust,ignore {listing="true"}
pub fn par_map_in_place<T, F>(plan: &JobPlan, items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
```

Runs `op` on each element in parallel. Each element is one job. Elements that take less time than a dispatch share a job, once Flynnel knows the time of an element.

Use it for elements that take long, such as per-block high-precision arithmetic, per-row matrix factorization, a per-particle PDE step, or a per-image GPU dispatch. For small work on many elements use [`for_each_chunk`](#for_each_chunk). Its closure gets a slice, which the compiler can turn into SIMD instructions.

### `par_zip_apply`

```rust,ignore {listing="true"}
pub fn par_zip_apply<T, U, F>(plan: &JobPlan, lhs: &mut [T], rhs: &[U], op: F)
where
    T: Send,
    U: Sync,
    F: Fn(&mut T, &U) + Sync,
```

Parallel zip-apply: for each index `i`, call `op(&mut lhs[i], &rhs[i])`. Mutates `lhs` in place; `rhs` is read-only. Panics if `lhs.len() != rhs.len()`. Each index is one job, and short ones share a job, as the elements do in [`par_map_in_place`](#par_map_in_place).

Useful when paired indices need disjoint mutable access that the standard slice borrow checker cannot prove (independent per-element ops with no cross-element dependency).

## `pipeline`

Generic N-stage pipeline. Defined in [`src/sched/pipeline.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/pipeline.rs).

### `PipelineStage` trait

```rust,ignore {listing="true"}
pub trait PipelineStage<In, Out>: Send + Sync {
    fn process(&self, item: In) -> Out;
}
```

Single transformation `In -> Out`. The trait takes `&self` so stages can store precomputed state without per-item allocation.

### `FnStage`

```rust,ignore {listing="true"}
pub struct FnStage<F> {
    f: F,
}

impl<F> FnStage<F> {
    pub fn new(f: F) -> Self {

impl<F, In, Out> PipelineStage<In, Out> for FnStage<F>
```

Lifts an `Fn(In) -> Out + Send + Sync` closure into a `PipelineStage`. Use `FnStage::new(|x| x + 1)` for ad-hoc stages without defining a struct.

### `run`

```rust,ignore {listing="true"}
pub fn run<S, T>(stages: &[S], inputs: Vec<T>) -> Vec<T>
where
    S: PipelineStage<T, T>,
    T: Send + 'static,
```

Run a sequence of stages over a batch of inputs. The stages are joined by bounded single-producer, single-consumer `NotifyHub` channels, and each stage runs on a scoped thread of its own. Returns a `Vec<T>` in caller-supplied input order.

Panics if `stages.is_empty()`. A zero-stage pipeline has no meaningful semantics.

### `run_dyn`

```rust,ignore {listing="true"}
pub fn run_dyn<S>(stages: &[S], inputs: Vec<Box<dyn std::any::Any + Send>>) -> Vec<Box<dyn std::any::Any + Send>>
where
    S: PipelineStage<Box<dyn std::any::Any + Send>, Box<dyn std::any::Any + Send>>,
```

Heterogeneous-type variant: every item moves through stages as `Box<dyn Any + Send>`, so each stage may produce a different type. Useful when stages 0..N change the underlying type but the dispatcher does not statically know the chain.

### `par_map_serial_reduce`

```rust,ignore {listing="true"}
pub fn par_map_serial_reduce<T, U, R, FOp, FCombine>(
    plan: &crate::sched::JobPlan,
    lhs: &mut [T],
    rhs: &[U],
    initial: R,
    op: FOp,
    combine: FCombine,
) -> R
where
    T: Send + Sync,
    U: Sync,
    R: Send,
    FOp: Fn(&mut T, &U) + Sync,
    FCombine: Fn(R, &T) -> R + Send,
```

Two-stage pipeline: a parallel per-element op overlapped with a serial in-order reduction. For each index `i`, the parallel stage runs `op(&mut lhs[i], &rhs[i])`, and the serial combine stage threads an accumulator through `combine(acc, &lhs[i])` in index order, combining element `i` while later elements are still being computed.

Use when the per-element op is independent and the combine is a sequential left-fold that cannot itself run in parallel (a Two-Sum chain, an exact integer add chain, a sequential hash absorb, sequential running statistics). For associative combines use [`reduce_chunks`](#reduce_chunks) instead, which combines partial results in parallel.

Panics if `lhs.len() != rhs.len()`.

## `mode_region`

Matrix-extension mode-region wrappers (Intel AMX, ARM SME, NVIDIA Tensor Cores). Defined in [`src/sched/mode_region.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/mode_region.rs).

### `MatrixModeBackend` trait

```rust,ignore {listing="true"}
pub trait MatrixModeBackend {
    type Config;
    type Context;
    unsafe fn enter(config: &Self::Config) -> Self::Context;
    unsafe fn exit(ctx: Self::Context);
}
```

Per-platform matrix-extension hooks. Implementors provide concrete `enter` / `exit` for their hardware. Both methods are `unsafe` because they invoke instruction-level state changes (LDTILECFG, SMSTART, etc.).

### `run_in_region`

```rust,ignore {listing="true"}
pub fn run_in_region<B, F, R>(config: &B::Config, op: F) -> R
where
    B: MatrixModeBackend,
    F: FnOnce(&mut B::Context) -> R,
```

Safe wrapper that enters the region, runs the closure, and exits via RAII (`Drop` runs even on panic). Callers stay in safe code; the unsafe enter/exit is encapsulated.

### `ScalarFallback` / `ScalarContext` / `ScalarConfig`

The always-available no-op backend so callers can write `run_in_region` code that compiles on every platform, degrading gracefully to plain scalar ops inside the region body.

## `io_pool`

SMT-sibling thread pool for non-compute roles. Defined in [`src/sched/io_pool.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/io_pool.rs).

### `IoPool`

```rust,ignore {listing="true"}
impl IoPool {
    pub fn submit<F: FnOnce() + Send + 'static>(&self, task: F) {
    pub fn worker_count(&self) -> usize {
```

Off by default. Set `FLYNNEL_SCHED_SMT_AS_IO=on|1|true` to enable. When enabled, parks one worker per physical core on the SMT sibling and uses it for non-compute roles (background calibration, BLAKE3 verification of stripe outputs, prefetch sweeps, GPU event polling, cross-node send/recv).

### `global_io_pool`

```rust,ignore {listing="true"}
pub fn global_io_pool() -> Option<&'static Arc<IoPool>> {
```

Returns `Some(pool)` when `FLYNNEL_SCHED_SMT_AS_IO` is set; `None` otherwise. Callers should run their async work inline on the caller thread when this returns `None`.

### `submit_io_or_inline`

```rust,ignore {listing="true"}
pub fn submit_io_or_inline<F: FnOnce() + Send + 'static>(task: F) {
```

Submit to the IO pool if enabled; run inline on the caller thread otherwise. Sound for tasks independent of the caller's subsequent work.

## Idle-spin window control

An idle worker spins `yield_now` for a window before it parks. The
default window, 500 rounds, is tuned for throughput: when the next
dispatch lands inside the window the producer skips the unpark syscall
and the worker finds the work on its own. But for a bursty-idle
workload (a short burst, then a long idle) that spin is wasted CPU,
the `sched_yield` a flamegraph flags.

So the window is controllable, off the crate root:

- `set_spin_window(rounds)` forces a short window and stops the
  controller: the explicit lever for a workload known to be
  bursty-idle and latency-insensitive between bursts, so idle workers
  park promptly instead of spinning. This is the CPU analog of pausing
  the GPU poller.
- `set_spin_adaptive(true)` (or `FLYNNEL_ADAPTIVE_SPIN=1`) turns on a
  controller that shrinks the window toward a floor when it sees
  workers parking (the spin was wasted) and grows it back toward the
  default when it sees them rescued mid-spin (the spin paid off). A
  throughput workload keeps the long window because its spins are
  rescued; a bursty one loses it.
- `spin_window()` reads the current window; `total_idle_yields()` and
  `reset_spin_stats()` expose and reset the idle-yield count for
  measuring a phase.

Both are off by default: the default stays exactly the tuned 500 with
no controller, so existing throughput code does not regress; a bursty
workload opts in. Measured (RTX-host 16-thread, 120-burst bursty
workload): the forced short window cut idle yields 3.2x, the adaptive
controller 2.1x while converging the window to its floor. E2E:
[`examples/adaptive_spin_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/adaptive_spin_demo.rs).

## `bg_calibration`

Background per-host calibration on the IO pool. Defined in [`src/sched/bg_calibration.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/bg_calibration.rs).

### `timed_avg_ns`

```rust,ignore {listing="true"}
pub fn timed_avg_ns<F: FnMut()>(mut op: F, iters: u32) -> f64 {
```

Run `op` 8 warmup + `iters` measured times; return average per-call wall time in nanoseconds.

### `spawn_calibration`

```rust,ignore {listing="true"}
pub fn spawn_calibration(closures: Vec<Box<dyn FnOnce() + Send + 'static>>) {
```

Submit a list of calibration microbenches to the IO pool. No-op when the IO pool is disabled.

## `prefetch`

Software prefetch hints. Defined in [`src/sched/prefetch.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/prefetch.rs).

```rust,ignore {listing="true"}
pub fn prefetch_into_l3<T>(slice: &[T]) {
pub fn prefetch_into_l2<T>(slice: &[T]) {
pub fn prefetch_into_l3_inline<T>(slice: &[T]) {
pub fn prefetch_into_l2_inline<T>(slice: &[T]) {
```

The non-inline variants submit to the IO pool (async prefetch on the SMT sibling); inline variants emit prefetch instructions on the calling thread. Used by the worker pool to warm captured-state cache lines on successful steals.

## `numa_alloc`

Cross-platform NUMA-aware page allocator. Defined in [`src/sched/numa_alloc.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/numa_alloc.rs).

### `NumaAlloc`

Stateless allocator helper. Reads `numa_topology()` and emits per-node allocation requests via `numa_alloc_onnode` (Linux) or `VirtualAllocExNuma` (Windows). macOS and other platforms fall back to plain heap allocation.

### `NUMA_NODE_LOCAL`

Sentinel constant (`u32::MAX`) meaning "use the current thread's NUMA node."

## `bg_zero`

Background memory zeroing for next-op allocation. Defined in [`src/sched/bg_zero.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/bg_zero.rs).

### `prepare`

```rust,ignore {listing="true"}
pub fn prepare(n_bytes: usize) -> Handle {
```

Submit a request to allocate + first-touch a `Vec<u8>` of size `n_bytes` on the current thread's NUMA node. Returns a `Handle` the caller can later `.take()` to receive the prepared buffer. When the IO pool is enabled the work runs in the background; otherwise it runs inline on caller demand.

## `verify_chain` (feature `verify-chain`)

BLAKE3-rooted hash chain for per-stripe verification. Defined in [`src/sched/verify_chain.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/verify_chain.rs).

### `VerifyHasher` trait

```rust,ignore {listing="true"}
pub trait VerifyHasher: Send + 'static {
    fn update(&mut self, chunk: &[u8]);
    fn finalize(self: Box<Self>) -> [u8; 32];
}
```

### `default_hasher`

Returns `Box::new(Blake3Hasher::new())` when `verify-chain` is enabled; otherwise returns `Box::new(FxFallbackHasher::new())` (a fast non-cryptographic FxHash-style fallback).

### `VerifyChain`

```rust,ignore {listing="true"}
impl VerifyChain {
    pub fn new() -> Self {
    pub fn submit_chunk(&self, chunk: Vec<u8>) {
    pub fn finalize(self) -> [u8; 32] {
```

Running hash chain over a sequence of stripe outputs. `submit_chunk` is non-blocking when the IO pool is enabled (the hash update happens on the SMT sibling). `finalize` blocks until every submitted chunk has been hashed and returns the 32-byte root.

## `split_observer`

Runtime tuning of the SLAW split-budget multiplier. Defined in [`src/sched/split_observer.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/split_observer.rs).

### `split_multiplier` / `set_split_multiplier`

```rust,ignore {listing="true"}
pub fn split_multiplier() -> u32 {
pub fn set_split_multiplier(value: u32) {
```

The multiplier the data-parallel entries use for the initial split budget (`workers * multiplier`). Defaults to 2. Higher means more aggressive subdivision (better steal granularity at the cost of dispatch overhead).

It applies only where the caller expressed no opinion. A plan with a factor the caller set through [`JobPlan::with_oversubscription_log2`](JobPlan-Reference.md#builder-methods) resolves its budget from that factor and never reads this value, so a per-call override is not competing with the observer behind the caller's back.

### `record_leaf_time_ns` / `snapshot_leaf_stats` / `reset_leaf_stats`

Per-leaf timing observability. Workers call `record_leaf_time_ns` after each leaf chunk completes; the observer reads `snapshot_leaf_stats` periodically.

### `spawn_observer`

```rust,ignore {listing="true"}
pub fn spawn_observer() {
```

Spawn the background observer on the IO pool (no-op when IO pool disabled). The observer samples steal-rate and leaf-time CV every interval and updates `split_multiplier` accordingly.

### `LeafStats`

```rust,ignore {listing="true"}
pub struct LeafStats {
    pub count: u64,
    pub sum_ns: u64,
    pub sumsq_scaled: u64,
    pub items: u64,
    pub sumsq_per_item: u64,
}
```

Aggregate leaf statistics produced by `snapshot_leaf_stats`. Beside the leaf-time counters it contains the items those leaves covered and the summed per-item squared time, which `observed_per_item_ns` and `per_item_cv_squared_per_mille` read. The per-item pair is what the classifier uses: a leaf's time scales with the items in it, so leaf times alone move when the scheduler splits the same work more finely.

## `idempotent`

Marker trait for jobs safe to execute more than once. Defined in [`src/sched/idempotent.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/idempotent.rs).

```rust,ignore {listing="true"}
pub trait IdempotentJob: Send + Sync {
    type Output: Send;
    fn run(&self, start: usize, end: usize) -> Self::Output;
}

pub fn run_idempotent<J: IdempotentJob>(job: &J, start: usize, end: usize) -> J::Output {
```

A job is idempotent when running it twice over the same range gives the same output and no other effect. Most op bodies are not, because they mutate output buffers or increment counters; pure-read folds and write-once `MaybeUninit` indexed-collect bodies are. `run_idempotent` runs the body once and returns its output, and no dispatch path calls it.

## `chase_lev_local`

In-house Chase-Lev work-stealing deque. Defined in [`src/sched/chase_lev_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/chase_lev_local.rs). A wait-free single-owner LIFO with thief-side FIFO steal, per Vafeiadis et al. (arXiv:2309.03642), generic over the slot type `T`.

### `new_chase_lev`

```rust,ignore {listing="true"}
pub fn new_chase_lev<T>(capacity: usize) -> (Worker<T>, Stealer<T>) {
```

Construct a deque with `capacity` slots (rounded up to next power of two, minimum 2). Returns the owner half + one thief handle; call `Worker::stealer()` to clone additional thief handles.

### `Worker<T>`

Owner half, for one thread at a time. It can move to another thread, and the compiler rejects a program that shares it between two threads.

- `Worker::push(item) -> Result<(), T>`: LIFO push. Returns `Err(item)` on capacity overflow (the in-house deque is bounded).
- `Worker::pop() -> Steal<T>`: LIFO pop with the SeqCst-fence + CAS-on-top single-item race resolution.
- `Worker::stealer() -> Stealer<T>`: clone a thief handle.
- `Worker::is_empty() -> bool`: approximate snapshot.
- `Worker::len() -> usize`: approximate `bottom - top` snapshot.
- `Worker::capacity() -> usize`: rounded-up capacity (always power of two).
- `unsafe fn Worker::slot_ptr(idx) -> *const T`: raw slot pointer for prefetch wiring.

### `Stealer<T>`

Thief handle. Clonable; any number of thieves can hold one. Concurrent `steal()` calls race via the per-CAS linearization on `top`.

### `Steal<T>` enum

Three-arm outcome of `Worker::pop` and `Stealer::steal`: `Success(T)` / `Empty` / `Retry`.

## `flynnel_ring`

Bounded MPMC Vyukov per-slot-sequence ring. Defined in [`src/sched/flynnel_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring.rs).

```rust,ignore {listing="true"}
pub enum PushResult<T> {
    Ok,
    Full(T),
}

pub enum PopResult<T> {
    Ok(T),
    Empty,
}
```

- `FlynnelRing::new(capacity) -> Self`: rounded up to next pow2, minimum 2.
- `FlynnelRing::push(item) -> PushResult<T>`: try-push; CAS-loop on slot sequence.
- `FlynnelRing::pop() -> PopResult<T>`: try-pop; CAS-loop on slot sequence.
- `FlynnelRing::push_blocking(item)`: infallible push; spins via `spin_loop` on full.
- `FlynnelRing::pop_blocking() -> T`: blocking pop; spins on empty.
- `FlynnelRing::len() -> usize`, `is_empty() -> bool`, `capacity() -> usize`: snapshot helpers.

Used as the per-worker mailbox in [`arena_local`](#arena_local) and as the backing for [`injector::Injector`](#injector) and [`notify_ring::NotifyHub`](#notify_ring).

## `flynnel_ring_spsc`

Single-producer single-consumer Lamport ring with zero CAS. Defined in [`src/sched/flynnel_ring_spsc.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring_spsc.rs).

```rust,ignore {listing="true"}
pub fn new_spsc<T: Send>(capacity: usize) -> (Producer<T>, Consumer<T>) {

pub enum SpscPushResult<T> {
    Ok,
    Full(T),
}

pub enum SpscPopResult<T> {
    Ok(T),
    Empty,
}
```

The producer Release-stores `tail` and the consumer Release-stores `head`, and the two counters are on separate cache lines. The Acquire/Release pair orders the producer's slot write before the consumer's slot read. It needs none of the per-slot CAS that the MPMC ring pays on every push and pop. Each of the two handles is for one thread at a time. It can move to another thread, and the compiler rejects a program that shares it between two threads.

## `flynnel_ring_mpsc`

Multi-producer single-consumer ring. CAS on the producer side, no CAS on the consumer side. Defined in [`src/sched/flynnel_ring_mpsc.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring_mpsc.rs).

```rust,ignore {listing="true"}
pub fn new_mpsc<T: Send>(capacity: usize) -> (MpscProducer<T>, MpscConsumer<T>) {

pub enum MpscPushResult<T> {
    Ok,
    Full(T),
}

pub enum MpscPopResult<T> {
    Ok(T),
    Empty,
}
```

`MpscProducer<T>` is `Clone` and `Send`; any number of producer threads can hold one. `MpscConsumer<T>` is for one thread at a time. It can move to another thread, and the compiler rejects a program that shares it between two threads. The single consumer reads via `Release-store` on `head` with no contention.

## `flynnel_ring_composed`

N-by-M Lamport SPSC grid: MPMC built from `N * M` per-pair SPSC rings instead of one Vyukov MPMC. Per-producer FIFO preserved; global FIFO traded for per-op throughput. Defined in [`src/sched/flynnel_ring_composed.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring_composed.rs).

```rust,ignore {listing="true"}
pub fn new_composed_mpsc<T: Send>(
    n_producers: usize,
    capacity_per_producer: usize,
) -> ComposedMpsc<T> {

pub fn new_composed_mpmc<T: Send>(
    n_producers: usize,
    n_consumers: usize,
    capacity_per_pair: usize,
) -> ComposedMpmc<T> {

pub struct ComposedMpsc<T: Send> {
    pub producers: Vec<SpscProducer<T>>,
    pub consumer: ComposedMpscConsumer<T>,
}

pub struct ComposedMpmc<T: Send> {
    pub producers: Vec<GridProducer<T>>,
    pub consumers: Vec<GridConsumer<T>>,
}
```

The MPSC variant fits the per-worker mailbox shape (N producers -> 1 consumer); the MPMC grid fits the cross-process dispatch surface (N producers -> M consumers, each producer sends to a target consumer round-robin). Each handle is for one thread at a time, as those of the SPSC ring are.

Measured on a 44-thread AMD EPYC Genoa machine in the Heavy/100k MPMC cell, the composed grid moved 21.08 M items/s against the Vyukov ring's 9.81 M/s, 2.15 times as many, and 19.44 M/s against 9.81 M/s, 1.98 times as many, with both given the same total buffer.

## `injector`

Global MPMC fork queue. External submitters push jobs here; arena workers steal from it when their local deque is empty. Defined in [`src/sched/injector.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/injector.rs).

```rust,ignore {listing="true"}
pub const DEFAULT_INJECTOR_CAPACITY: usize = 4096;

pub enum InjectorSteal<T> {
    Success(T),
    Empty,
    Retry,
}
```

`Injector<T>` is built on a `FlynnelRing<T>`.

- `Injector::new() -> Self`: default 4096 slots.
- `Injector::with_capacity(cap) -> Self`: explicit capacity (rounded up to pow2).
- `Injector::push(item)`: infallible; spins via `spin_loop` on capacity overflow.
- `Injector::try_push(item) -> Result<(), T>`: non-blocking push; `Err(item)` on full.
- `Injector::steal() -> InjectorSteal<T>`: same three-arm Success / Empty / Retry shape as the local deque steal.
- `Injector::len() -> usize`, `is_empty() -> bool`, `capacity() -> usize`: snapshot helpers.

The global injector has the same three-arm `Success` / `Empty` / `Retry` steal contract as the local Chase-Lev deque. The `sched_overhead_isolation` bench measures this path on the `flynnel_1leaf_per_worker_w100/100000` cell.

## `notify_ring`

Blocking notify-wrapper over `FlynnelRing` + per-consumer `Parker`. Gives the standard channel surface (`send` / `recv` / `close`) without depending on `crossbeam::channel` or `std::sync::mpsc`. Defined in [`src/sched/notify_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/notify_ring.rs).

```rust,ignore {listing="true"}
pub enum NotifySendResult<T> {
    Ok,
    Closed(T),
}

pub enum NotifyTrySendResult<T> {
    Ok,
    Full(T),
    Closed(T),
}
```

- `NotifyHub::new(capacity, n_consumers) -> Self`: allocates the ring + a fixed-size boxed slice of `n_consumers` set-once `Arc<Parker>` cells. The fixed-size pre-allocation means the wake path is Mutex-free.
- `NotifyHub::sender() -> NotifySender`: clone a producer handle.
- `NotifyHub::register_consumer() -> NotifyReceiver`: call from the consumer thread; allocates a `Parker` capturing `thread::current()`, claims the next parker slot, returns the receiver. A receiver that registers after `n_consumers` others gets no slot, so no sender wakes it, and it looks at the ring every 10 ms.
- `NotifyHub::shutdown_on_drop() -> NotifyShutdownOnDrop`: RAII guard that calls `shutdown` on drop. Hold one inside each stage thread so a panic's unwind shuts the hub down.
- `NotifySender::send(item) -> NotifySendResult`: Puts an item into the ring and wakes one consumer. When the ring is full, the sender polls it for the time in the [table of readers](#readers). Then it sleeps until a receiver takes an item.
- `NotifyReceiver::recv() -> Option<T>`: Takes an item from the ring. When the ring is empty, the receiver looks at it up to eight times and yields its processor after each look. Then it sleeps until a sender wakes it. When the process has more threads that want to run than there are processors, the receiver polls the ring for the time in the same table and does not yield. The result is `None` when the hub is shut down and the ring is empty.

Used by the IO pool ([`io_pool`](#io_pool)), the hybrid pipeline ([`hybrid::hybrid_pipeline`](#hybrid_pipeline)), and the reference backends' per-worker dispatch ring (CUDA, WASM).

## `call_site`

Per-call-site adaptive state. Defined in [`src/sched/call_site.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/call_site.rs).

```rust,ignore {listing="true"}
pub struct SiteRef(&'static CallSiteState);

pub enum PolicyArm {
    Default,
    Alternative,
}

pub enum Placement {
    Cpu,
    Backend,
    Race,
}

pub fn caller_site() -> SiteRef {
pub fn site_for_location(loc: &'static std::panic::Location<'static>) -> SiteRef {
```

`CallSiteState` holds only atomics and has a `const fn new`, so a site can be a `static`. `SiteRef` compares and hashes by the site's address, and `caller_site` is `#[track_caller]`.

`CallSiteState` is the identity that makes the adaptive machinery per-workload instead of process-global. Every generic dispatch entry (`for_each_chunk` and family) is `#[track_caller]`. At entry it resolves `std::panic::Location::caller()`, the (file, line, column) of the user's call, and maps it to a `&'static CallSiteState` via `caller_site()` / `site_for_location()`.

The registry is a fixed table of 2048 atomic slots (`SITE_SLOTS`) holding leaked nodes, with no lock, fronted by a per-thread one-slot cache keyed on the `Location` address, so a hot dispatch loop pays two thread-local loads per call after the first.

A `static` inside a generic function cannot provide this identity: Rust instantiates one shared static across all monomorphizations, which would merge every caller into a single measurement pool. The `track_caller` attribute chains through the delegating wrappers, so `for_each_chunk_indexed` and `reduce_chunks` resolve to the outermost user call site.

What each site records, all atomically and lock-free:

- Classifier: a measured `WorkloadClass` tag with hysteresis (two consecutive agreeing quanta to switch) plus a fast-adapt path (bucket distance >= 2 with >= 64 samples switches immediately). Read via `learned_class()`; `JobPlan::apply_site_class` re-derives routing knobs from it when the caller pinned nothing.
- Leaf statistics: cumulative and delta-window count / sum / sum-of-squares of leaf nanoseconds, exposing `cv2_per_mille()` (squared coefficient of variation) and `leaf_count()`. Leaf batches also flow into the process-global stats, which stay the cold-start prior for site-less plans.
- Policy arms: EWMA per arm (`Slaw` vs `Heartbeat`) with a trial cadence, so irregular workloads converge on the scheduling policy that measures faster at that site.
- Hybrid placement: per-log2-size-bucket CPU vs backend EWMAs feeding [`hybrid_auto`](#hybrid_auto), plus measured per-item split throughputs, site-wide and per log2-size bucket, feeding [`hybrid_auto_split`](#hybrid_auto_split) and [`hybrid_auto_split_ranges`](#hybrid_auto_split_ranges).
- Averaging rule: each of the arm, placement and split averages weights its first eight samples equally, then updates exponentially at 1/8.

A site's first sample is a cold one, and seeded straight into an exponential average it would have half the weight until the sixth sample. A placement or split side's first estimate is the cheaper of its first two samples. A split side then sets aside a sample more than twice its estimate until the next sample is that dear too, so one stalled call does not move the share, and a side that has become dearer moves it one call late.

`SiteRef::new(&STATIC_SITE)` wraps a caller-owned static for explicit attachment via [`JobPlan::with_site`](JobPlan-Reference.md#builder-methods); an outer attachment always wins over the entry's own location-resolved site. E2E walkthrough: [`examples/site_classifier_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/site_classifier_demo.rs).

## `adaptive_profile`

Process-global `WorkloadClass` / `DispatchProfile` migration via a single `AtomicU8` tag, plus the calibrated classification thresholds. Defined in [`src/sched/adaptive_profile.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs).

```rust,ignore {listing="true"}
pub enum WorkloadClass {
    FineGrain,
    PortBound,
    LatencyBound,
    MemoryBound,
    Streaming,
}

pub fn active_dispatch_profile() -> DispatchProfile {
pub fn migrate_dispatch_profile(profile: DispatchProfile) {
pub fn active_workload_class() -> WorkloadClass {
pub fn migrate_workload_class(class: WorkloadClass) {
```

`active_dispatch_profile` is an Acquire load and both `migrate_` functions are Release stores; `active_workload_class` reads the same tag as the active profile.

The global `ACTIVE_PROFILE_TAG: AtomicU8` is read by the `AdaptiveDispatcher`'s plan construction (~1 ns), zero per-op cost on the dispatch hot path. [`JobPlan::new`](JobPlan-Reference.md#new) routes from its own static classifier instead, so the global reflects dispatcher-surface policy rather than every plan. Applications observe their workload and call `migrate_workload_class(...)` when the active class no longer matches; the observer's `tick_auto_classify()` does the same automatically from measured leaf times.

See [`WorkloadClass`](Foundation-Types-Reference.md#workloadclass) for the user-facing enum + the mapping to `DispatchProfile`; migration behavior is covered by the unit tests in [`src/sched/adaptive_profile.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs).

### `ClassThresholds` and in-binary calibration

```rust,ignore {listing="true"}
pub struct ClassThresholds {
    pub fine_grain_ns: AtomicU64,
    pub port_heavy_ns: AtomicU64,
    pub memory_latency_ns: AtomicU64,
    pub cv2_low_per_mille: AtomicU64,
    pub cv2_high_per_mille: AtomicU64,
    pub trivial_reduce_cycles: AtomicU64,
}

pub fn class_thresholds() -> &'static ClassThresholds {
pub fn calibrate_class_thresholds() -> ThresholdCalibration {
pub fn calibrate_class_thresholds_into(target: &ClassThresholds) -> ThresholdCalibration {
pub fn spawn_class_threshold_calibration() {
pub fn classify_observed(mean_ns: u64, cv2_per_mille: u64) -> WorkloadClass {
```

The defaults are 50 ns, 500 ns and 2000 ns for the three cost bands, 50 and 500 per mille for the two spread bounds, and 30,000 cycles for `trivial_reduce_cycles`.

The classification boundaries used by `classify_observed` and the static hint branch are host-calibrated atomics, not hard-coded constants. `calibrate_class_thresholds()` measures the running binary on the running host: an empty-join round trip sets `fine_grain_ns` (median / 256, clamped 25..=200), a 256-element merge sets `trivial_reduce_cycles` (measured x8, clamped 5000..=200000), and a paired sqrt probe with and without SMT siblings nudges `memory_latency_ns` (+-250, clamped 1000..=4000). `spawn_class_threshold_calibration()` runs the same pass once on a background thread; the returned `ThresholdCalibration` report contains the raw measurements alongside the installed values.

## `adaptive_worker`

Per-worker K_inner=3 deque-backing tag swap. Defined in [`src/sched/adaptive_worker.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_worker.rs).

```rust,ignore {listing="true"}
pub fn new_adaptive(
    slot_capacity: usize,
    initial_gating: KGating,
) -> (AdaptiveWorker, AdaptiveStealer) {

pub fn steal_via_stash(
    stealer: &AdaptiveStealer,
    stash: &mut AdaptiveStash,
) -> AdaptiveSteal2<JobRef> {
```

An `AdaptiveWorker` holds an `AtomicU32` tag and two backings, a KHL (per-slot Vyukov) and an Fcl (counter-only Chase-Lev); `AdaptiveStealer` is its thief side and `AdaptiveStash` a thief's pop stash. Per push and pop the worker reads its tag with one `Relaxed` load and branches to the active backing. A migration is a request: `LocalArena::migrate_all_workers_k_gating(KGating::*)` stores it, and each worker moves its own deques the next time it goes idle, and an external slot when a caller next claims it.

See [`KGating`](Foundation-Types-Reference.md#kgating) for the user-facing enum.

## `adaptive_backend`

Process-global active-backend tag swap. Defined in [`src/sched/adaptive_backend.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_backend.rs).

```rust,ignore {listing="true"}
pub fn active_backend_id() -> Backend {
pub fn migrate_backend(backend: Backend) {
pub fn resolve_active_backend() -> (BackendRef, bool) {
```

`ACTIVE_BACKEND_TAG: AtomicU32` stores the encoded `Backend` enum tag. `migrate_backend(Backend::Cuda { device_id: 0 })` re-points dispatch through a different registered backend in one `AtomicU32::Release-store`. `resolve_active_backend()` looks up the registered backend for the active tag and falls back to `cpu_backend()` when the requested backend is not registered, returning `(BackendRef, fell_back: bool)` so the caller knows which path landed.

Wired by [`AdaptiveDispatcher`](#dispatch) for `migrate_backend` / `active_backend_id` / `resolve_active_backend` exposure on the user-facing surface.

## `dispatch`

Unified user-facing dispatcher: [`AdaptiveDispatcher`](#dispatch). Defined in [`src/sched/dispatch.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/dispatch.rs). Picks the Flynn-axis entry point (SISD / MIMD / SIMC / MIMC / MISD) from a single [`WorkloadShape`](Foundation-Types-Reference.md#workloadshape) hint.

```rust,ignore {listing="true"}
impl AdaptiveDispatcher {
    pub fn new() -> Self {
    pub fn with_shape(mut self, shape: WorkloadShape) -> Self {
    pub fn with_workload_class(mut self, class: WorkloadClass) -> Self {
    pub fn with_smt(mut self) -> Self {
    pub fn with_variant(mut self, variant: Variant) -> Self {
    pub fn execute_streaming<R, F>(self, op: F) -> R
    pub fn execute_cooperative<R>(
    pub fn execute_cooperative_mailbox<R>(
    pub fn execute_for_each<T, F>(self, items: &mut [T], op: F)
    pub fn execute_indexed<F>(self, count: u32, work: F) -> bool
    pub fn migrate_k_gating(&self, gating: KGating) {
    pub fn migrate_workload_class(&self, class: WorkloadClass) {
    pub fn migrate_dispatch_profile(&self, profile: DispatchProfile) {
    pub fn migrate_backend(&self, backend: Backend) {
    pub fn active_dispatch_profile(&self) -> DispatchProfile {
    pub fn active_backend_id(&self) -> Backend {
```

The builders set per-call hints; the `execute_` entry points are one per Flynn axis, and the two cooperative ones take their closures as a `Vec<Box<dyn FnOnce() -> R + Send>>`; the `migrate_` methods swap atomic tags; `active_dispatch_profile`, `active_backend_id` and `resolve_active_backend` read state.

End-to-end demo covering all four Flynn-axis dispatches + all four migration surfaces (K_gating, WorkloadClass, DispatchProfile, Backend) is at [`examples/adaptive_dispatcher_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/adaptive_dispatcher_demo.rs):

```sh
cargo run --release --example adaptive_dispatcher_demo
cargo run --release --features cuda-reference,wasm-reference --example adaptive_dispatcher_demo
```

## `workload_shape`

Declarative shape API. Defined in [`src/sched/workload_shape.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/workload_shape.rs). The enum is written at the call site; the dispatcher maps shape -> `(k_gating, mailbox, oversubscription)` knob triples once at plan construction, and the per-call dispatch path stays direct atomic ops.

```rust,ignore {listing="true"}
pub enum WorkloadShape {
    Streaming,
    ProducerFast {
        burst: u32,
    },
    WorkSteal {
        n_consumers: u32,
        batch_size: u32,
    },
    Cooperative {
        n_cores: u32,
    },
    VariantRace {
        n_variants: u32,
    },
}

pub struct WorkloadShapeHints {
    pub use_mailbox_routing: bool,
    pub oversubscription_log2: Option<u8>,
    pub use_burst: bool,
}

impl WorkloadShape {
    pub const fn hints(self) -> WorkloadShapeHints {
```

Consumed by [`JobPlan::with_workload_shape(shape)`](JobPlan-Reference.md#builder-methods) and by [`AdaptiveDispatcher::with_shape(shape)`](#dispatch). See [`WorkloadShape`](Foundation-Types-Reference.md#workloadshape) for the per-variant axis mapping.

## `k_gating`

Per-worker K_inner=3 deque-backing selector + per-host calibration. Defined in [`src/sched/k_gating.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/k_gating.rs).

```rust,ignore {listing="true"}
pub enum KGating {
    CounterOnly,
    PerSlot,
    Auto,
}

pub fn calibrate_k_gating() -> KGating {
```

`calibrate_k_gating()` runs a short probe (push/pop bursts against both backings) and returns the faster backing for this host. The first `KGating::Auto` a process resolves reads the winner stored in the host's calibration table, or runs the probe where none is stored, and caches it, so later ones land on the winner without calibrating again. A dispatch profile the process stores includes the winner.

See [`KGating`](Foundation-Types-Reference.md#kgating) for the user-facing enum and per-variant trade-offs.

## `arena_local`

Single-NUMA-node work-stealing thread pool. Defined in [`src/sched/arena_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_local.rs).

```rust,ignore {listing="true"}
impl LocalArena {
    pub fn new(n_workers: usize) -> Arc<Self> {
    pub fn with_cpu_set(
        n_workers: usize,
        cpu_set: Option<Vec<core_affinity::CoreId>>,
    ) -> Arc<Self> {
    pub fn with_smt_extension(
        primary_count: usize,
        smt_extension: usize,
        cpu_set: Option<Vec<core_affinity::CoreId>>,
    ) -> Arc<Self> {
    pub fn acquire_smt(self: &Arc<Self>) -> SmtGuard {
    pub fn try_run_one(&self, rng_state: &mut u64) -> bool {
    pub fn wait_injector_drained(&self) {
    pub fn migrate_all_workers_k_gating(&self, gating: KGating) {
    pub fn global_burst_ratio(&self) -> f32 {
    pub fn worker_count(&self) -> usize {
    pub fn primary_count(&self) -> usize {
    pub fn smt_extension_count(&self) -> usize {
    pub fn worker_stats(&self) -> &[Arc<WorkerStats>] {
    pub fn mailbox_census(&self) -> Vec<usize> {
    pub fn parked_census(&self) -> Vec<usize> {
    pub fn debug_snapshot(&self) -> String {
```

`new` starts `n_workers` workers and pins them to CPUs only when `FLYNNEL_SCHED_PIN` is `on`, `1` or `true`; by default it passes no CPU set and the OS places the workers. `with_cpu_set` and `with_smt_extension` pin the workers round-robin over the set they are given, and `None` or an empty set skips pinning. `with_smt_extension` adds `smt_extension` SMT-sibling workers after the `primary_count` primaries; `worker_count`, `primary_count` and `smt_extension_count` report the sizes.

The siblings park while the arena's SMT request counter is 0. `acquire_smt` raises the counter, wakes the siblings, and returns an `SmtGuard` that lowers it on drop, so nested guards compose and the siblings park again after the last one drops.

Each worker has one [`AdaptiveWorker`](#adaptive_worker) deque per tier, four tiers: `SmtLocal`, `IntraCcx`, `CrossCcx` and `Public`. External submissions go to the arena's [`Injector<JobRef>`](#injector). Each worker also has a mailbox, a [`FlynnelRing<JobRef>`](#flynnel_ring) of 16 slots that only that worker drains; a push to a full mailbox falls back to a regular tier push. `worker_stats` borrows the per-worker counters the split observer reads for steal pressure.

`try_run_one` runs at most one job, trying the injector first, and returns `true` if it ran one. A thread waiting on a latch calls it in its wait loop to help instead of yielding, passing its own xorshift state in `rng_state` so different waiters draw different victims. `wait_injector_drained` yields until the injector is empty; a job taken from it may still be running, so a caller that needs completion uses its own signal, such as a latch.

`global_burst_ratio` is the share of pushes across all workers that went through `push_burst` rather than `push`, from 0.0 to 1.0, and 0.5 before any push. An application's workload-shift detector reads it as the signal for calling `migrate_all_workers_k_gating`, which stores a request each worker applies the next time it goes idle (see [`adaptive_worker`](#adaptive_worker)).

`mailbox_census` returns the indices of mailboxes that are not empty, and `parked_census` the indices of parked workers, for a dispatch that has stopped making progress. A worker index in both lists is parked on work that only it can take. `debug_snapshot` formats the sleep counters, each worker's per-tier deque occupancy, block state and counters, and every external slot that is claimed or has work, for a hang report.

## `arena_numa`

Multi-NUMA composition. Defined in [`src/sched/arena_numa.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_numa.rs).

```rust,ignore {listing="true"}
impl NumaArena {
    pub fn new(workers_per_node: Option<usize>) -> Arc<Self> {
    pub fn node_count(&self) -> usize {
    pub fn is_single_numa(&self) -> bool {
    pub fn single_node_arc(&self) -> Option<Arc<super::arena_local::LocalArena>> {
    pub fn node_arc(&self, node_hint: Option<u32>) -> Arc<super::arena_local::LocalArena> {
    pub fn try_run_one(&self, rng_state: &mut u64) -> bool {
    pub fn acquire_smt(&self) -> Vec<super::arena_local::SmtGuard> {
    pub fn try_acquire_smt_single(&self) -> Option<super::arena_local::SmtGuard> {
    pub fn migrate_all_workers_k_gating(&self, gating: super::k_gating::KGating) {
    pub fn global_burst_ratio(&self) -> f32 {
    pub fn total_workers(&self) -> usize {
    pub fn primary_workers(&self) -> usize {
    pub fn smt_extension_workers(&self) -> usize {
    pub fn local_worker_count(&self) -> usize {
    pub fn iter_worker_stats(&self) -> impl Iterator<Item = &Arc<super::arena_local::WorkerStats>> {
    pub fn mailbox_census(&self) -> Vec<usize> {
    pub fn mailbox_census_by_node(&self) -> Vec<Vec<usize>> {
    pub fn parked_census_by_node(&self) -> Vec<Vec<usize>> {
    pub fn debug_snapshot(&self) -> String {
```

`new` builds one `LocalArena` per NUMA node. Each node gets `workers_per_node` primaries, or its physical cores when that is `None`, plus one parked SMT sibling per primary for each further SMT thread where the primaries leave some of the node's logical CPUs uncovered. A node's workers are pinned to that node's CPUs only when `FLYNNEL_SCHED_PIN` turns pinning on. On a host with one NUMA node there is one sub-arena, which `single_node_arc` returns, and `try_acquire_smt_single` takes its SMT guard without allocating; on more nodes both return `None`.

Work submitted from outside the pool goes to the sub-arena its plan's `numa_hint` names, or to the calling thread's node when the plan has no hint, names `NUMA_NODE_LOCAL`, or names a node past the last; `node_arc` returns the same sub-arena. Workers steal only from their own node's deques and injector. The one cross-node path is `try_run_one`, which tries the calling thread's node first and then the other nodes' injectors, starting at a rotating offset so different waiters probe different nodes first.

`acquire_smt` takes one SMT guard per node. `total_workers` counts every worker across the nodes, primaries and SMT siblings together, whether or not the siblings are awake; `primary_workers` counts the always-active ones and `smt_extension_workers` the siblings. `local_worker_count` counts the calling thread's node only, which is the population a fan-out dispatched from that thread can use.

`mailbox_census` covers the calling thread's node, and `mailbox_census_by_node` and `parked_census_by_node` cover every node, for a watchdog thread that may run on a different node from the stalled fan-out. `migrate_all_workers_k_gating`, `global_burst_ratio` and `iter_worker_stats` apply across every node, and `debug_snapshot` joins each node's `LocalArena::debug_snapshot` under a `node i:` line.

## `numa_latency`

Cross-core sync latency table. Defined in [`src/sched/numa_latency.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/numa_latency.rs).

```rust,ignore {listing="true"}
pub struct TopologyLatencyTable {
    n: usize,
    entries_ns: Vec<u32>,
    pub iters: u32,
    pub calibration_wall_ns: u64,
}

impl TopologyLatencyTable {
    pub fn n(&self) -> usize {
    pub fn latency_ns(&self, src: usize, dst: usize) -> u32 {
    pub fn mean_offdiag_ns(&self) -> f64 {
    pub fn min_offdiag_ns(&self) -> u32 {
    pub fn max_offdiag_ns(&self) -> u32 {
    pub fn format_as_matrix(&self) -> String {

pub fn calibrate_table(iters: u32) -> Option<TopologyLatencyTable> {
pub fn topology_latency_table() -> Option<&'static TopologyLatencyTable> {
```

`topology_latency_table` measures the table on its first call and caches it for the process; it returns `None` where `core_affinity::get_core_ids()` reports no cores. For each pair of cores, two threads pinned to the pair run a cache-line ping-pong on a shared `AtomicU64`, and the table stores half the average round trip as the one-way latency in nanoseconds. A host with more than 32 cores is measured on a stride sample of 32. `calibrate_table` runs a new sweep without caching it; `iters` is clamped to 32 through 4096 per pair, and the cached table uses 200.

`latency_ns(src, dst)` reads one entry, and returns 0 on the diagonal or for an index out of range. `mean_offdiag_ns`, `min_offdiag_ns` and `max_offdiag_ns` summarize the off-diagonal entries, `format_as_matrix` prints the table, and `calibration_wall_ns` records the sweep's wall time. No dispatch path reads the table.
