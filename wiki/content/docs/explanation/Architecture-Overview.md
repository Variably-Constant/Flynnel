---
title: Architecture Overview
weight: 1
---

Flynnel is a layered work-stealing scheduler. This page walks the layers top-down so you can see how a call to `flynnel::join` flows through the crate.

## The layers

```text
                          .---------------------------------.
  Public top-level API    |  flynnel::join,                 |
                          |  flynnel::for_each_chunk,       |
                          |  flynnel::cooperative_join_n,   |
                          |  flynnel::join_hybrid, ...      |
                          '---------------+-----------------'
                                          |
                          .---------------v-----------------.
  JobPlan + pick_tier     |  flynnel::JobPlan               |
  (adaptive by default;   |   - K_gating = Auto (KHL vs Fcl)|
   overrides per-call)    |   - static classifier sets the  |
                          |     call-1 WorkloadClass        |
                          |   - set_profile / with_workload_|
                          |     shape pin a single call     |
                          |  sched::pick_tier               |
                          '---------------+-----------------'
                                          |
                .-------------------------+-------------------.
                |                         |                   |
                v                         v                   v
        .---------------.       .------------------.   .--------------.
  Tier  |  Inline       |       |  Local           |   |  Hierarchic. |
        |  (serial)     |       |  (1 NUMA node)   |   |  / Federated |
        '---------------'       '---------+--------'   '------+-------'
                                          |                   |
                                          v                   v
                                .--------------------------.
                                |  NumaArena               |
                                |   .--- LocalArena (n0) --.
                                |   '--- LocalArena (n1) --|
                                '---------+----------------'
                                          |
                                          v
                                .---------------------------.
                                |  WorkerCtx + Parker       |
                                |   - AdaptiveWorker (KHL / |
                                |     Fcl K_inner=3, swap   |
                                |     via AtomicU32 tag)    |
                                |   - FlynnelRing mailbox   |
                                |   - Injector (Vyukov MPMC)|
                                |   - 4-state CoreLatch     |
                                '---------------------------'
                                          |
                                          v
                                .---------------------------.
                                | In-house primitives only: |
                                |   chase_lev_local         |
                                |   + flynnel_ring          |
                                |   + injector              |
                                |   + notify_ring (Parker)  |
                                |   + std::thread workers   |
                                '---------------------------'

  Orthogonal: Backend system
        flynnel::Backend / DispatchBackend / registry
          - CpuBackend (default, wraps the arena above)
          - CudaBackend (cuda-reference feature)
          - TpuJaxBackend (tpu-jax-reference feature)
          - WasmBackend (wasm-reference feature)
          - SharedMemoryChaseLevBackend (shared-memory-worker-reference feature)
          - consumer-supplied backends via register_backend
```

## Walkthrough: `flynnel::join(&plan, a, b)`

1. The top-level alias resolves to `sched::arena::join` (one `pub use` indirection).
2. `join` is a thin wrapper over `join_context` that drops the `injected` / `stolen` callback parameters.
3. A plan capped at one worker runs both halves on the calling thread. Otherwise `join_context` calls [`pick_tier(plan, numa_topology())`](Foundation-Types-Reference.md#schedtier) to get a [`SchedTier`](Foundation-Types-Reference.md#schedtier) from the plan and the cached NUMA topology.
4. For `SchedTier::Inline` the call resolves to `inline_join_context(a, b)`: closure `a` runs first on the calling thread, then closure `b`. Returns immediately.
5. For `SchedTier::Local`, `Hierarchical` or `Federated`, which all take the same path, the call dispatches into `local_join_context`. Two paths:
   - In-worker fast path (the calling thread is a Flynnel worker, observable via `current_worker_ctx()`): push the right-half `StackJob` onto the worker's own deque, or with `use_mailbox_routing` into an idle SMT sibling's mailbox, then run `a` inline and look for work. It runs inline any work it finds, its own right half with `stolen = false`. Finding none, it spins for the plan's budget, then yields or parks each round until the latch shows a thief ran the right half. A full deque refuses the push, and both halves run inline.
   - External path (the calling thread is not a worker): the whole join becomes one job on an external slot the caller claims on its plan's node. The caller wakes the primaries and spins for the plan's budget, and a primary that takes the job runs the join. If none has taken it by then and the plan's `caller_runs` allows it, the caller runs the job under the slot's context; otherwise it parks until the latch is set. With every slot claimed, the job goes to the node's FlynnelRing-backed `Injector` and the caller waits on its latch.
6. The right-half `StackJob` is on the caller's stack; the worker that executes it writes the result into the embedded slot and then sets the `CoreLatch` with a `swap(SET, AcqRel)`. The caller waits on the latch before returning, so the stack-resident job is never freed while a worker is still reading it.
7. The return tuple `(RA, RB)` is in caller-supplied order regardless of which thread executed which half. This is the determinism contract bit-exact reductions rely on.

## Walkthrough: `flynnel::for_each_chunk(&plan, &mut slice, op)`

1. Top-level alias resolves to `sched::par_iter::for_each_chunk`.
2. The function computes `max_budget = workers * leaves_per_worker`. `workers` is the pool width from `global_local_arena().total_workers()`, capped by the plan's `worker_cap`; `leaves_per_worker` is the caller's own oversubscription factor when the caller set one, and the observer-tuned `split_multiplier()` otherwise (default 2, so steals have headroom). A plan capped to one worker never gets here: it runs its body on the calling thread.
3. `bisect(plan, items, &op, max_budget, max_budget, migrated=false)` recurses: at each level it splits the slice at the midpoint and calls `join_context`.
4. The recursion bottoms out when:
   - `items.len() <= MIN_LEAF_ITEMS` (256), or
   - `splits == 0` and `migrated == false` (no steal pressure, budget exhausted).
5. SLAW adaptive replenish: each `join_context` reports back via the `stolen` flag whether the right-half was peer-stolen. If yes, `migrated = true` propagates to the recursive call, and that subtree replenishes its budget to `max_budget`. This is the SLAW ("Scalable Locality-aware Adaptive Work-stealing") pattern from Guo-Zhao-Cavé-Sarkar (IPDPS 2010): more splits where there is observed contention, fewer where workers are saturated.

## Backend dispatch (orthogonal to the arena)

The [`flynnel::backend`](Backend-System.md) module is an orthogonal layer for routing work off-CPU. The arena above is what `CpuBackend` wraps; CUDA / ROCm / Metal / TPU / ANE / WASM / SharedMemoryWorker / wgpu / Custom backends are pluggable via the registry. The shared-memory worker backend is the off-process equivalent of `CpuBackend`: same trait, same routing surface, peer-process execution over a lock-free MMF ring. See [Shared-Memory Worker Backend](Shared-Memory-Worker-Backend.md).

`JobPlan::pick_backend()` is the single resolution point:

1. If `plan.backend_hint` is `Some(b)` and a backend with id `b` is registered, return that backend.
2. Otherwise return `cpu_backend()` (the always-available default).

`flynnel::join_hybrid(plan, cpu_work, gpu_work)` runs the CPU half on the calling thread and the GPU half on whatever `pick_backend()` returns. This is the MIMT entry point.

## Topology probes

Four small modules probe the host. The first three read hardware at startup and cache the result in a set-once cell; the fourth re-reads on a cadence, because what it measures can change while the process runs:

| Module | What it probes | Surface |
|--------|---------------|---------|
| [`numa_topology`](NUMA-And-Topology.md#numatopology) | `/sys/devices/system/node/*` (Linux) or `GetLogicalProcessorInformationEx` (Windows) for per-CPU node membership and SLIT distances | `NumaTopology`, `numa_topology()` |
| [`cpu_info`](NUMA-And-Topology.md#cpuinfo) | `std::thread::available_parallelism` + CPUID HTT bit for SMT factor | `CpuInfo`, `cpu_info()` |
| [`numa_latency`](NUMA-And-Topology.md#topologylatencytable) | Ping-pong cache-line round-trip between pinned cores (calibrated) | `TopologyLatencyTable`, `topology_latency_table()` |
| `sched::host_width` | the CPUs the process may use right now: `std::thread::available_parallelism` on Linux and FreeBSD, honoring the affinity mask and the cgroup quota, and `GetProcessAffinityMask` on Windows, where that function may overcount under a process-wide mask | `allowed_parallelism()` |

`host_width` is the one that is not a startup fact. A container's CPU quota can be lowered while it runs and an operator can re-pin a running process, so a width read once describes the machine at that moment rather than the one the next dispatch will get, and the pool's threads outlive the change. It is re-read at most every 250 ms because reading it costs a syscall and, on Linux, a cgroup read; `JobPlan::resolved_workers` caps by it.

This is deliberately a different quantity from *how busy* the machine is. A neighbor's load is continuous and contested, with no cutoff separating busy from quiet, and shaping a dispatch on it would make identical code behave differently run to run. An affinity mask is a fact: the process may use these CPUs and not those, it changed or it did not, and there is no threshold to set. `sched::occupancy` measures the busy half and, by design, nothing routes on it.

## Why these layers exist

- Tier resolution separates "what work is this?" from "how should it run?". The same primitive code calls work at K=4 and K=12 without conditionalizing on size; `pick_tier` handles the per-call dispatch.
- The adaptive plan separates "what shape is this workload right now?" from "what knobs does the scheduler turn?". `JobPlan::new` is adaptive: a static classifier on `(K, batch)` assigns the `WorkloadClass` (FineGrain / PortBound / LatencyBound / MemoryBound / Streaming) for call-1 routing, K_gating (KHL vs Fcl K_inner=3 backing) is `Auto` and resolved per-host, and per-call-site measured classes refine unpinned plans on later calls. The process-global class drives the `AdaptiveDispatcher` surface; `migrate_workload_class()` flips it in one atomic store. `JobPlan::set_profile(K, batch, profile)` and `with_workload_shape(WorkloadShape::*)` are explicit per-call overrides for sites where the caller knows the profile better than calibration would.
- The worker arena separates parallelism mechanics (deque, latch, sleep) from the scheduling policy. The arena exposes only `submit`, `try_run_one`, `acquire_smt`; the call sites above set the policy.
- The backend system separates "where does this run?" from "how does it run?". A CUDA backend reuses the same `JobPlan` plumbing; a Custom consumer backend slots in alongside.

## Where to look next

| Question | Page |
|----------|------|
| What primitives can I call? | [Sched Module Reference](Sched-Module-Reference.md) |
| What does the `JobPlan` actually contain? | [JobPlan Reference](JobPlan-Reference.md) |
| How do I write my own backend? | [How To Write A Backend](How-To-Write-A-Backend.md) |
| What's the Chase-Lev deque / latch / sleep state machine? | [Internals: Work-Stealing](Internals-Work-Stealing.md) |
| Why this design? Comparisons to other schedulers? | [Comparison To Other Schedulers](Comparison-To-Other-Schedulers.md) |
