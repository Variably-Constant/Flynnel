---
title: "Internals: Work-Stealing"
weight: 4
---

The low-level mechanics inside Flynnel's CPU arena. This page is for contributors and curious users; nothing here is required for normal use.

## The primitives

A work-stealing pool is built from interlocking primitives. Flynnel's are all in-house (`pub(crate)` for the worker-only ones; `pub` for the user-facing ring/notify primitives):

| Primitive | File | Role |
|-----------|------|------|
| `chase_lev_local::Worker<T>` | [`src/sched/chase_lev_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/chase_lev_local.rs) | Per-worker, owner-side LIFO push/pop; thieves steal from the FIFO end. In-house Chase-Lev implementation per Vafeiadis et al.; exposes `slot_ptr` for prefetch wiring the upstream crossbeam version doesn't. The production worker pool layers KHL (per-slot Vyukov, K_inner=3) and Fcl (counter-only, K_inner=3) backings on top, swapped at runtime via `AdaptiveWorker`'s AtomicU32 tag. |
| `injector::Injector<JobRef>` | [`src/sched/injector.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/injector.rs) | Per-arena MPMC queue for external (non-worker-thread) submissions. Wraps `FlynnelRing` (Vyukov per-slot sequence) with the same Success/Empty/Retry steal surface as the upstream crossbeam Injector but reduced wrapper overhead. |
| `flynnel_ring::FlynnelRing<JobRef>` | [`src/sched/flynnel_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/flynnel_ring.rs) | Per-worker mailbox: bounded MPMC ring used by `push_to_mailbox` for cross-worker hand-offs in recursive splits. |
| `CoreLatch` | [`src/sched/latch.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/latch.rs) | Per-job one-shot signal with a 4-state machine. |
| `Sleep` (JEC) | [`src/sched/jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs) | Per-arena Jobs Event Counter wake protocol; tracks `awake_but_idle` vs `sleeping` worker counts so producers can skip unpark syscalls when enough workers are already spinning. Port of `rayon-core-1.13.0::sleep::{counters,mod}`. |
| `Parker` | [`src/sched/sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs) | Per-worker yield-spin-then-park primitive. Wraps `std::thread::park` + `wake_counter: AtomicU64` for a permit-based race-free wake. Used for the SMT-sibling gate (siblings park whenever `smt_requests == 0`) and for the `NotifyHub` per-consumer wake; the main-loop sleep path uses the JEC `Sleep` above. |
| `notify_ring::NotifyHub<T>` | [`src/sched/notify_ring.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/notify_ring.rs) | Blocking send/recv wrapper over `FlynnelRing` + per-consumer `Parker`. Used by the IO pool, GPU/WASM backend workers, and the `hybrid_pipeline` stage hand-off. No Mutex on the hot wake path (the boxed slice of set-once `Arc<Parker>` cells is pre-allocated at hub construction). |

Above them, [`LocalArena`](#localarena) in `src/sched/arena_local.rs` is the per-NUMA-node worker pool; [`NumaArena`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_numa.rs) composes one `LocalArena` per node.

## `JobRef` two-word vtable

Defined in [`src/sched/job.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/job.rs).

| Field | Contains |
|-------|----------|
| `pointer` | The job's captured state, as `*const ()`. |
| `execute_fn` | The function that runs it, `unsafe fn(*const ())`. |
| `k_outer`, `numa_hint`, `variant`, `reserved` | Four `u8` tags, public, in the alignment slack after the two words. |

A two-word handle plus four tag bytes. Direct adaptation of rayon-core's `JobRef`. The vtable indirection means thieves can classify a job (read tags) without dereferencing the captured-state pointer (avoiding the cache miss until they take it).

`Send + Sync` because every `Job` impl guarantees the needed bounds at construction time. Concrete `Job` impls in the same file:

- `StackJob`: the stack-resident job for `join` (the caller's stack frame contains the captured state, and the latch ensures the worker never reads it after it is freed). It is the only `Job` implementation Flynnel ships: every entry point uses it to put work on the pool.

## `CoreLatch` state machine

```text
  UNSET ----get_sleepy()---> SLEEPY ----fall_asleep()---> SLEEPING
    |                          |                              |
    |                          |                              |
    v                          v                              v
   SET (Latch::set called; publisher observed prior state)
```

Stored as an `AtomicU8` with constants `UNSET=0`, `SLEEPY=1`, `SLEEPING=2`, `SET=3`. Transitions are CAS with `SeqCst` on success, `Relaxed` on failure.

The two-phase sleep handshake is what avoids the lost-wakeup window:

1. Owner calls `get_sleepy()` to declare intent to park. CAS `UNSET -> SLEEPY`.
2. Owner calls `fall_asleep()` immediately before parking. CAS `SLEEPY -> SLEEPING`.
3. Publisher calls `set()` to flip to `SET`. The atomic returns the prior state; if it was `SLEEPING`, the publisher must wake the parked thread.

If a publisher fires between steps 1 and 2, the owner sees its `fall_asleep` CAS fail and skips parking. If a publisher fires between steps 2 and 3, the publisher sees prior=`SLEEPING` and issues an unpark. No window is unprotected.

### The self-invalidation contract

`Latch::set` takes `*const Self` rather than `&self` because the publishing CAS may wake a thread that immediately deallocates the latch (when a `StackJob` finishes and its parent frame returns). Implementations must read every field they need before the publishing store.

Flynnel ships three wake-capable wrappers that honor this discipline: `SpinLatch` (clones its `Arc<Parker>` before the publishing store; used by the external-dispatch slot pool), `CountLatch` (N-participant; the final decrementer clones the parker then publishes; used by the cooperative flat fan-out), and `LockLatch` (mutex-free cross-thread waiter for callers outside the pool).

## Sleep protocol: JEC + spin floor

The main worker loop uses the JEC (Jobs Event Counter) sleep protocol from [`src/sched/jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs), a verbatim port of `rayon-core-1.13.0::sleep::{counters,mod}`. The protocol's central trick is to track two separate worker counts: `awake_but_idle` (spinning in `no_work_found`) and `sleeping` (parked on a `Mutex<Condvar>`). When a producer posts new work, it consults both counters and skips the unpark syscall if there are already enough idle-but-awake workers to absorb the dispatched jobs. The hot path is producer-side `new_internal_jobs(num_jobs, queue_was_empty)`, which:

1. Increments the global JEC if any worker is in the `Sleepy` phase (signals sleepy workers to re-search before sleeping).
2. If the queue was non-empty, wakes `min(num_jobs, num_sleepers)` parked workers.
3. If the queue was empty, wakes `max(num_jobs - awake_but_idle, 0)` capped at `num_sleepers`.

The four-phase consumer state machine (`Active -> Idle -> Sleepy -> Sleeping`) escalates only after `ROUNDS_UNTIL_SLEEPY` (32) yields of finding no work, then a further spin-window's worth of yields (default 500, tunable via `FLYNNEL_SPIN_WINDOW_ROUNDS` / `set_spin_window`) with the worker counted as `Sleepy` before it finally locks its mutex and waits on the condvar. The JEC rescue lets producers pull `Sleepy` workers back into the search loop without paying the park / unpark roundtrip.

The `Parker` primitive in [`src/sched/sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs) is wired to the SMT-sibling gate (siblings park whenever `smt_requests == 0` and unpark when it goes positive). That path is structurally separate from the main-loop wake path and uses stdlib `park`/`unpark` because its permit-based race resolution is enough for an on/off SMT toggle.

### Yield-spin floor

Each worker tier has a documented spin floor:

| Tier | `spin_rounds` | Rationale |
|------|--------------|-----------|
| `Inline` | 0 | No scheduler involvement. |
| `Local` | 8 | Sub-microsecond work avoids the park / unpark syscall (~5 us cost). |
| `Hierarchical` | 32 | Multi-microsecond work amortizes the park / unpark pair. |
| `Federated` | 0 | Millisecond-scale jobs; throughput beats latency. |

`Parker::park_until(is_ready)` in [`src/sched/sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs) runs the floor. Each of its `spin_rounds` rounds checks for shutdown, which returns false, then `is_ready()`, which returns true, then calls `thread::yield_now()`. After the floor it checks both once more and waits by the strategy the wait controller measured cheapest on the host (a WAITPKG or MONITORX monitor wait where the processor runs one, a kernel park otherwise), and it returns true when it is unparked, whatever `is_ready()` would say, so the caller searches again for work the predicate cannot see. The CoreLatch two-phase handshake makes the park safe.

## `LocalArena`

Defined in [`src/sched/arena_local.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_local.rs).

### Construction

| Constructor | Spawns |
|-------------|--------|
| `new(n_workers: usize)` | `n_workers` primaries, at least 1, pinned to `core_affinity::get_core_ids()` only when `FLYNNEL_SCHED_PIN` turns pinning on. |
| `with_cpu_set(n_workers: usize, cpu_set: Option<Vec<core_affinity::CoreId>>)` | The same as `with_smt_extension(n_workers, 0, cpu_set)`. |
| `with_smt_extension(primary_count: usize, smt_extension: usize, cpu_set: Option<Vec<core_affinity::CoreId>>)` | `primary_count` primaries and `smt_extension` SMT siblings; `cpu_set` covers both, primaries first. |

Each returns an `Arc<LocalArena>`.

The global pool builds each node the way `with_smt_extension` builds an arena, with `primary_count + smt_extension` worker threads:

- Workers `[0..primary_count)` are primaries: they run unconditionally and form the always-on pool.
- Workers `[primary_count..primary_count + smt_extension)` are SMT siblings: they park whenever the arena's `smt_requests` counter is 0, and wake when it becomes positive (via `acquire_smt`).

By default the global pool gives each node as many primaries as node 0 has logical CPUs and no SMT extension. Under `FLYNNEL_SCHED_PHYSICAL_ONLY=on` or `FLYNNEL_SCHED_SMT=off`, a node's primaries are its physical cores, and it gets one SMT sibling per primary for each further SMT thread.

### Worker loop

Each worker runs:

1. SMT-sibling gate. If `is_primary == false` and `smt_requests == 0`, park.
2. Steal-stash drain. K_inner=3 batch leftovers from a prior successful steal (locality-warm, coherence already paid).
3. Mailbox pop. Owner-directed hand-offs from peers. (The wait-loop counterpart, `WorkerCtx::find_work`, additionally gates this pop on the process-global `MAILBOX_EVER_USED` flag.)
4. Local deque tier walk. LIFO from this worker's own per-tier deques, SmtLocal through Public.
5. Injector steal. From the arena's global MPMC injector.
6. Held external slots. The deques of the external slots callers have claimed (one bit per claimed slot in `Sleep::claimed_slots`), across the tiers the steal discipline allows. A slot contains at most one caller's wrapped join, and this probe finds it within a round.
7. Peer-steal probe. Adaptive probe of worker deques across the tiers the steal discipline allows; the external slots are not in the random population. Strategy: prefer the last-successful victim (warm L2 + recursive-split bursts), else a victim drawn at random by xorshift. Probe count is clamped (`PROBE_LARGE = 4` for pools larger than 8 workers; full walk for smaller pools).
8. JEC sleep. The worker calls `sleep.no_work_found(idle_state, has_reachable_work)` after the steal probes come up empty. Internally the call runs `ROUNDS_UNTIL_SLEEPY` (32) idle rounds, each a yield or a bounded monitor wait, while counted as `awake_but_idle`, then announces itself as `Sleepy` by incrementing JEC and runs a further spin window of rounds (default 500), the window producers have to bump JEC back and rescue it. Then it publishes `SLEEPING` in its own atomic state word and parks, and `wake_specific_thread` claims that word, stores `AWAKE` and unparks it. Producer-side `new_internal_jobs` re-engages the worker through the same channel.

### Key load-bearing constants

| Constant | Value | Rationale |
|----------|-------|-----------|
| `LOCAL_SPIN_ROUNDS` | 64 | Yield rounds a parker spins before it parks, for the workers and for an external caller waiting on its slot: more rounds catch a wake sooner and take more CPU from working threads. |
| `PROBE_FULL_CUTOFF` | 8 | At pool sizes <= 8 (Zen+ physical-core count), walk all peers per loop iteration. |
| `PROBE_LARGE` | 4 | At pool sizes > 8, clamp probes to 4 per loop iteration so deque-head cache traffic stays bounded. |
| `MIN_LEAF_ITEMS` | 256 (in par_iter) | SLAW bisect floor; below this a chunk runs serially. |
| `ADAPTIVE_SLOT_CAPACITY` | 256 slots per tier per worker | Ring size of each worker deque; a slot stores up to 3 jobs. |

### Owner pops newest, thieves take oldest

The owner's `pop` takes the newest published body (Chase-Lev
discipline on the ring: lower `bottom`, fence, read `head`, race the
last body through the head CAS); thieves claim the oldest through the
head CAS. Measured on the Zen+ host with `sched_overhead_isolation`,
owner-oldest-first against owner-newest-first, back to back on one
binary: the noop cell at 10k items 430-660 us vs 41-53 us, at 100k
items 2.1-2.4 ms vs 89-101 us, `w5/10000` 548 vs 74 us,
`join_overhead_d10` 121 vs 44 us; with rayon at 100-160 us on the
noop cell across both runs.

### Full-deque refusal

A worker deque is a fixed-size ring. The blocking push (`publish` in the KHL backing, `flush_slot` in the FCL backing) waits for a thief to release the oldest slot when the ring is full.

`join_in_worker` never uses it: it pushes the right half through `WorkerCtx::try_push_tier`, which refuses instead of waiting, and on refusal runs both halves inline on the owner.

The blocking form deadlocks under a circular wait: every worker's ring full, every worker blocked in its own publish, and no thief left to drain anyone. A 65,536-item `collect_indexed` with `min_leaf = 1` produced exactly that on a 16-worker pool (all sixteen rings read 256 in `NumaArena::debug_snapshot`).

Refusals are counted in `WorkerStats::push_refusals`. A non-zero count on a workload is the signal that its fan-out is outrunning the pool's ability to steal, not an error.

`NumaArena::debug_snapshot()` (called through `sched::arena::global_local_arena()`) prints the sleep-coordinator counters and, per worker, the unclaimed body count of each deque tier, the JEC block state, and the stat counters; the collect-scale tests print it from their watchdog on a timeout.

### Stats observability

`WorkerStats` is at the arena level; one `Arc<WorkerStats>` per worker. Fields:

- `local_pops: AtomicU64`: local-deque LIFO pops.
- `peer_steal_hits: AtomicU64`: successful peer steals.
- `peer_steal_misses: AtomicU64`: peer-probe rounds that returned no work.
- `push_refusals: AtomicU64`: pushes refused by a full deque and run inline instead.

`#[repr(align(128))]` pads each `WorkerStats` to a 128-byte boundary so adjacent workers' counters never share a 128-byte block (Intel L1 hardware prefetcher fetches in pairs of 64-byte lines; 128 is the effective false-sharing unit on modern CPUs).

The background observer (`split_observer::spawn_observer`) samples these every interval and tunes `split_multiplier` accordingly.

## `NumaArena`

Defined in [`src/sched/arena_numa.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_numa.rs).

Composes one `LocalArena` per NUMA node. On a host with one NUMA node it has a single sub-arena. Work submitted from outside the pool goes to the sub-arena of the plan's `numa_hint`, or of the calling thread's node. Workers steal only within their own node; `NumaArena::try_run_one` is the one path that takes work from another node's injector.

Each node's primaries are `NumaArena::new`'s `workers_per_node`, or the node's physical cores (its logical CPUs over the SMT width from [`cpu_info()`](NUMA-And-Topology.md#cpuinfo)) when that is `None`; the global pool passes node 0's logical CPU count by default (see [NUMA and Topology](NUMA-And-Topology.md#how-they-compose) for the variables that change it). A sub-arena pins its workers to the node's CPUs, from `numa_topology().cpus_in_node(node)`, only when `FLYNNEL_SCHED_PIN` turns pinning on.

## Why this design

The structure is borrowed largely from rayon-core 1.13; the design has been battle-hardened across a decade of edge cases. Flynnel reshapes it around two distinct extensions:

1. K-axis tier picker at the entry point. `pick_tier` reads `JobPlan` and the cached NUMA topology to check whether the call needs the arena at all. This avoids paying scheduling overhead on micro-jobs where serial execution beats every parallel strategy.
2. Per-NUMA arena composition. `NumaArena` has one sub-arena on a single-node host, and on a multi-node host sends work submitted from outside the pool to the plan's node or the calling thread's. Every sub-arena is the same `LocalArena`.

Everything else (the worker loop, the latch, the deque, the JEC sleep protocol) is the rayon-core lineage with minor adjustments (env-var-driven pinning default off, SMT-sibling extension model that runs on the simpler `Parker` path on top of the JEC main loop, adaptive peer-probe with last-victim). [`src/sched/jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs) is derived from `rayon-core-1.13.0::sleep::{counters,mod}`; where rayon-core blocks a sleeping worker on a mutex and condvar, it publishes the worker's sleep in an atomic state word and parks the thread.

## Reading order for contributors

1. `src/sched/job.rs`: `JobRef` + `StackJob` shape. The smallest piece.
2. `src/sched/latch.rs`: `CoreLatch` 4-state machine + the SpinLatch / CountLatch / LockLatch wrappers.
3. `src/sched/jec_sleep.rs`: the JEC `Sleep` and the four-phase consumer state machine. This is the main-loop sleep path.
4. `src/sched/sleep.rs`: `Parker` yield-spin + park. The SMT-sibling gate and the NotifyHub consumer wake.
5. `src/sched/chase_lev_local.rs`: in-house Chase-Lev `Worker`/`Stealer`/`Steal` with `slot_ptr` exposure.
6. `src/sched/flynnel_ring.rs` + `src/sched/injector.rs`: in-house Vyukov MPMC ring + Injector facade.
7. `src/sched/notify_ring.rs`: blocking notify-channel built on FlynnelRing + Parker.
8. `src/sched/adaptive_worker.rs`: AtomicU32-tag dispatch between KHL (per-slot Vyukov) and Fcl (counter-only) K_inner=3 backings.
9. `src/sched/deque.rs`: `steal_retry` helper wrapping `chase_lev_local`.
10. `src/sched/arena_local.rs`: the worker loop and `LocalArena`.
11. `src/sched/arena_numa.rs`: multi-NUMA composition.
12. `src/sched/arena.rs`: `join` / `join_context` entry points.
13. `src/sched/par_iter.rs`: bisect + SLAW + heartbeat / token-bucket / tiny-tasks splitters.
