---
title: Extended Flynn Taxonomy
weight: 2
---

The architectural framing Flynnel uses. This page explains why the crate is named after Michael J. Flynn and how the eight-axis mapping below places each of the crate's dispatch primitives on one axis.

## Michael J. Flynn and the 1966 taxonomy

[Michael J. Flynn](https://en.wikipedia.org/wiki/Michael_J._Flynn) is a Stanford computer architect (born 1934) who, in his 1966 paper *Very high-speed computing systems*, proposed a four-class taxonomy of computer architectures based on two independent axes:

- I-axis: how many *instruction streams* the machine fetches at once, one or several.
- D-axis: how many *data streams* those instructions act on at once, one or several.

The Cartesian product gives four classes:

| Acronym | Expansion | Canonical example |
|---------|-----------|-------------------|
| SISD | Single Instruction, Single Data | A classical scalar CPU executing one operation. |
| SIMD | Single Instruction, Multiple Data | A vector ALU (SSE, AVX, NEON). |
| MISD | Multiple Instruction, Single Data | Rarely built; speculative variant racing has this shape. |
| MIMD | Multiple Instruction, Multiple Data | A multicore CPU running independent threads. |

Six decades later, computing has shapes Flynn's taxonomy did not anticipate: GPUs that drive thousands of threads from one instruction stream (SIMT), cores cooperating as one logical vector across a coherence boundary, and hybrid dispatch where different instruction streams target a CPU and an accelerator at once.

Flynnel extends the taxonomy by four axes to cover them. The name is a pun on Flynn and flannel, the fabric woven from two crossed sets of threads, as the taxonomy crosses instruction streams with data streams. The work-stealing lineage Flynnel inherits runs from [Cilk](https://en.wikipedia.org/wiki/Cilk) through [rayon](https://github.com/rayon-rs/rayon).

## The eight axes Flynnel covers

| Acronym | Expansion | Flynnel entry point |
|---------|-----------|---------------------|
| SISD | Single Instruction, Single Data | `SchedTier::Inline`: the caller runs the work serially. |
| SIMD | Single Instruction, Multiple Data | The kernel body's own vector instructions; [`HwClass`](Foundation-Types-Reference.md#hwclass) names the class it targets. |
| MISD | Multiple Instruction, Single Data | [`race_variants`](Sched-Module-Reference.md#race_variants). |
| MIMD | Multiple Instruction, Multiple Data | [`join`](Sched-Module-Reference.md#join), [`for_each_chunk`](Sched-Module-Reference.md#for_each_chunk) and the work-stealing pool. |
| SIMT | Single Instruction, Multiple Threads | [`DispatchBackend::dispatch_kernel`](Backend-System.md#dispatch_kernel) with a kernel registered on a device. |
| MIMT | Multiple Instruction, Multiple Threads | [`join_hybrid`](Sched-Module-Reference.md#join_hybrid), [`hybrid_pipeline`](Sched-Module-Reference.md#hybrid_pipeline) and the `hybrid_auto` family. |
| SIMC | Single Instruction, Multiple Cores | [`cooperative_join_n`](Sched-Module-Reference.md#cooperative_join_n) over closures with one body. |
| MIMC | Multiple Instruction, Multiple Cores | `cooperative_join_n` over closures with different bodies. |

The first four rows are Flynn's 1966 classes; the last four (SIMT, MIMT, SIMC and MIMC) are the extensions.

### SISD: inline execution

[`join`](Sched-Module-Reference.md#join) runs both closures serially on the calling thread, with no dispatch at all, when `pick_tier` places its plan at [`SchedTier::Inline`](Foundation-Types-Reference.md#schedtier). `pick_tier` starts from the band `kband_for(k_outer)` gives: 0 to 4 is `Inline`, 5 to 7 `Local`, 8 to 10 `Hierarchical` and 11 or more `Federated`. An `Inline`-band plan moves to `Local` at 256 items or more, and a `Local` plan, or a `Hierarchical` one on a single-node host, folds back to `Inline` under 32 items. A leaf shape, a stated per-item cost, a matrix-extension `HwClass` or `use_smt` promotes a plan past both.

`JobPlan::new` sets `use_smt` itself when it has no hint, for `k_outer` 7 or more and for 32 items or fewer. So `join` on a plan from `JobPlan::new` runs inline only at `k_outer` 4 or under with 33 to 255 items. A plan capped at one worker, `JobPlan::with_workers(1)`, runs `join`'s two halves and every closure of `cooperative_join_n` on the calling thread whatever its tier.

```rust {filename="inline.rs"}
use flynnel::sched::pick_tier;
use flynnel::{JobPlan, join, numa_topology};

fn main() {
    for (k_outer, batch_size) in [(4, 100), (4, 16), (4, 1000), (6, 100)] {
        let plan = JobPlan::new(k_outer, batch_size);
        let tier = pick_tier(&plan, numa_topology());
        println!("JobPlan::new({k_outer}, {batch_size}): use_smt {}, {tier:?}", plan.use_smt);
    }
    let caller = std::thread::current().id();
    let capped = JobPlan::new(6, 100).with_workers(1);
    let (left, right) = join(
        &capped,
        || std::thread::current().id(),
        || std::thread::current().id(),
    );
    println!(
        "capped at one worker, both halves on the caller: {}",
        left == caller && right == caller
    );
}
```

```text {filename="Output"}
JobPlan::new(4, 100): use_smt false, Inline
JobPlan::new(4, 16): use_smt true, Local
JobPlan::new(4, 1000): use_smt false, Local
JobPlan::new(6, 100): use_smt false, Local
capped at one worker, both halves on the caller: true
```

### SIMD: vector lanes inside one kernel

Flynnel emits no SIMD instructions itself: the closure body passed to `for_each_chunk`, or a kernel, is what runs on the vector lanes. [`HwClass`](Foundation-Types-Reference.md#hwclass) has 19 classes, from `Scalar` through the SSE, AVX and AVX-512 families, `Neon` and `Sve2` to the matrix extensions (`Sme`, the three `Amx` classes and the two tensor-core classes), so a caller can state the class its kernel targets. No vector class changes how a plan is scheduled. A matrix-extension class does: it promotes a tile batch that would otherwise run inline.

### MISD: variant racing

[`race_variants(plan, fast, faithful, correct)`](Sched-Module-Reference.md#race_variants) is the MISD primitive: three closures compute the same result at three accuracy tiers, all at once. `fast` and `faithful` return `Option<R>`, `None` when the tier missed its tolerance for this input, and `correct` returns `R`.

The first result stored wins and sets the shared `CancelToken`. The call returns the winner and its `Variant` once all three closures have returned, so a losing tier saves time only by polling the token and returning early.

This is the Ziv speculative-widening pattern: a cheap tier that meets its contract supplies the result, and the correct tier is the safety net. `race_variants` forks on a copy of the plan with SMT on, its profile pinned and its worker cap dropped, so the three tiers always run at once.

In the program below each cheap tier estimates an integer square root in floating point and returns it only if it checks exactly. Neither estimate is exact for this input, so the correct tier's result is the one stored. When more than one tier meets its contract, the first to store wins, and which tier that is varies from run to run.

```rust {filename="race.rs"}
use flynnel::{JobPlan, race_variants};

/// Whether `r` is the integer square root of `n`.
fn is_isqrt(n: u128, r: u128) -> bool {
    r.checked_mul(r).is_some_and(|square| square <= n)
        && (r + 1).checked_mul(r + 1).is_none_or(|square| square > n)
}

fn main() {
    let root = (1u128 << 60) + (1 << 30) + 77;
    let n = root * root + 5;
    println!(
        "f32 estimate {}, f64 estimate {}",
        (n as f32).sqrt() as u128,
        (n as f64).sqrt() as u128
    );
    let plan = JobPlan::new(6, 1);
    let (r, winner) = race_variants(
        &plan,
        |_cancel| {
            let estimate = (n as f32).sqrt() as u128;
            is_isqrt(n, estimate).then_some(estimate)
        },
        |_cancel| {
            let estimate = (n as f64).sqrt() as u128;
            is_isqrt(n, estimate).then_some(estimate)
        },
        |_cancel| n.isqrt(),
    );
    println!("isqrt = {r}, from the {winner:?} tier");
}
```

```text {filename="Output"}
f32 estimate 1152921504606846976, f64 estimate 1152921505680588800
isqrt = 1152921505680588877, from the Correct tier
```

The same module has the other racing contracts: `race_any`, `race_quorum`, `race_refute`, `race_agree`, `race_deadline`, `race_tournament`, `race_statistical` and `explore_select`, each described in [the racing family](Sched-Module-Reference.md#the-racing-family).

### MIMD: work-stealing fork-join

The everyday axis. [`join(plan, a, b)`](Sched-Module-Reference.md#join) and the [`for_each_chunk`](Sched-Module-Reference.md#for_each_chunk) family run independent work on independent cores. Each worker owns a deque from the Chase-Lev family, with the KHL or Fcl backing that [`KGating`](Foundation-Types-Reference.md#kgating) selects; each job signals the thread waiting on it through a four-state `CoreLatch`; and an idle worker sleeps through the JEC protocol ported from rayon-core. [Internals: Work Stealing](Internals-Work-Stealing.md) covers each part.

### SIMT: kernels on a device

A SIMT kernel runs one instruction stream across a device's threads in lockstep, in warps of 32 threads on NVIDIA hardware. Flynnel's SIMT entry point is [`DispatchBackend::dispatch_kernel`](Backend-System.md#dispatch_kernel): a kernel registered with `register_kernel` runs on the backend's device or runtime, PTX on a CUDA device, WGSL or SPIR-V through wgpu, a Python body through the TPU bridge and a Wasm export in the Wasm runtime. [Reference Backends: CUDA and TPU](Reference-Backends-CUDA-And-TPU.md) runs one on each.

[`dispatch_parallel_for(count, work)`](Backend-System.md#dispatch_parallel_for) has the SIMT shape over a Rust closure, which no backend can compile for a device. The CPU and Wasm backends run the closure on the pool, and the CUDA, TPU and wgpu backends on host threads. The shared-memory worker backends run nothing, since a closure cannot cross a process boundary.

Two kernels in `benches/flynn_axes.rs` show the difference between per-thread and warp-cooperative code:

- Per-thread: `kernels/newton_sqrt.ptx` runs one thread per element and exchanges nothing between lanes. The hardware groups the threads into warps of 32, but no lane reads another's registers, which suits any workload whose elements are independent.
- Warp-cooperative: `kernels/newton_sqrt_warp.ptx`, compiled offline with `nvcc` from `kernels/newton_sqrt_warp.cu`, reduces each Newton iteration's residual to its maximum across the 32 lanes with `__shfl_xor_sync(0xffffffff, residual, mask)`, a butterfly shuffle that exchanges registers without shared memory. The whole warp exits once that maximum falls below epsilon, skipping the iterations its 32 elements no longer need.

The `simt_newton_sqrt_1M_50iter` group times the per-thread kernel with a copy on every call and with a persistent device buffer, the warp-cooperative kernel, and a rayon CPU baseline. It needs a CUDA device; [Benchmarks](Benchmarks.md) gives the command.

### MIMT: hybrid CPU and accelerator dispatch

Flynnel's MIMT primitives run a CPU half and a backend half of one call at once:

- [`join_hybrid(plan, cpu_work, backend_work)`](Sched-Module-Reference.md#join_hybrid) runs `cpu_work` on the calling thread and `backend_work` through the `dispatch_one` of the backend `JobPlan::pick_backend` returns, and returns both results. It reads only the plan's backend hint. With none set, or with one that is not registered, the backend is the CPU backend, which runs the closure on a new thread; a device backend runs it on a host thread too, so the closure is what launches device work.
- [`hybrid_pipeline(plan, inputs, pre_cpu, gpu, post_cpu)`](Sched-Module-Reference.md#hybrid_pipeline) streams each input through `pre_cpu`, `gpu` and `post_cpu` on three threads of their own, joined by channels two items deep, so a later input's first stage overlaps an earlier input's second. Once the pipeline fills, it finishes one input per `max(t_pre_cpu, t_gpu, t_post_cpu)`. It reads nothing from the plan: the `gpu` closure runs whatever backend it captured.
- [`hybrid_auto`](Sched-Module-Reference.md#hybrid_auto), [`hybrid_auto_split`](Sched-Module-Reference.md#hybrid_auto_split) and [`hybrid_auto_split_ranges`](Sched-Module-Reference.md#hybrid_auto_split_ranges) take two implementations of the same work. `hybrid_auto` runs the side the call site has measured faster at the batch's size, racing both while either side has fewer than two measurements and again at intervals so the model follows drift; the split pair divides one batch between the sides by their measured per-item costs.

```rust {filename="hybrid.rs"}
use flynnel::{JobPlan, hybrid_pipeline, join_hybrid};

fn main() {
    let plan = JobPlan::new(8, 1024);
    let (cpu, backend) = join_hybrid(
        &plan,
        || (0..512u64).sum::<u64>(),
        || (512..1024u64).sum::<u64>(),
    );
    println!("join_hybrid: {cpu} + {backend} = {}", cpu + backend);

    let means: Vec<u64> = hybrid_pipeline(
        &plan,
        0..4u64,
        |seed| (0..1000).map(|i| seed * 1000 + i).collect::<Vec<u64>>(),
        |batch: Vec<u64>| batch.iter().sum::<u64>(),
        |sum| sum / 1000,
    );
    println!("hybrid_pipeline: {means:?}");
}
```

```text {filename="Output"}
join_hybrid: 130816 + 392960 = 523776
hybrid_pipeline: [499, 1499, 2499, 3499]
```

Here the `gpu` stage sums on the CPU; in a real pipeline it would launch a kernel on the backend it captured. Coupled algorithms with the pipeline's shape include:

- Metropolis-Hastings MCMC: CPU adaptive proposal, then GPU log-likelihood evaluation, then CPU accept or reject and step adaptation.
- Batched conjugate gradient (CG with many right-hand sides): CPU per-RHS initialization and check, then a GPU sparse matrix-vector product, then a CPU dot product and scalar update.
- MCTS with batched neural-network evaluation (the AlphaZero and MuZero shape): CPU tree expansion by UCB and visit count, then a GPU policy and value network on the leaf batch, then CPU backpropagation of the value up the tree.

`benches/mimt_coupled.rs` runs all three (`mimt_mcmc`, `mimt_cg_batched` and `mimt_mcts`), each through `hybrid_pipeline` beside a sequential run of the same stages, on a CUDA device.

### SIMC: cooperative cross-core vector

[`cooperative_join_n(plan, closures)`](Sched-Module-Reference.md#cooperative_join_n) runs N closures under one sync boundary and returns their results in the order given, whichever worker ran each, so partial results combine deterministically. Unlike `join`, which runs two independent halves, it dispatches all N together and returns once every one has finished. The shape matches reductions across a cache-coherent complex.

N counts closures, not cores. It may exceed the pool width, and the execution shape depends on both:

- Below the worker count of the calling thread's node, the call bisects as a tree of `join`s.
- At or above it, the flat fan-out pushes every closure onto the calling worker's own deque, and random peer-steal distributes them.
- At or above 32 times the worker count, it switches to owner-directed mailbox placement, the one shape that targets a worker per closure.

Below that gate the deque shape measured 2 to 22 percent faster on a 24-worker Zen 4, because mailbox mode leaves the parent and every untargeted worker idle for the wait. `JobPlan::with_cooperative_routing` forces one shape for a plan.

The result order is deterministic in every shape; the placement is not, so a closure must not depend on landing on a particular worker or on any two closures running at the same time.

```rust {filename="cooperative.rs"}
use flynnel::{JobPlan, cooperative_join_n};

fn main() {
    let closures: Vec<Box<dyn FnOnce() -> u64 + Send>> = (0..8u64)
        .map(|i| -> Box<dyn FnOnce() -> u64 + Send> {
            Box::new(move || (i * 1000..(i + 1) * 1000).sum())
        })
        .collect();
    let partials = cooperative_join_n(&JobPlan::new(8, 1), closures);
    println!("{partials:?}");
    println!("total {}", partials.iter().sum::<u64>());
}
```

```text {filename="Output"}
[499500, 1499500, 2499500, 3499500, 4499500, 5499500, 6499500, 7499500]
total 31996000
```

### MIMC: different roles inside one cooperative call

When the closures passed to `cooperative_join_n` have different bodies, the call is MIMC: one sync boundary over several instruction streams. Below, three closures sum disjoint thirds of the input and a fourth scans all of it for multiples of 7. The results come back in the order given, so `results[3]` is the scan's, whichever worker ran it. All four are dispatched together and the call waits for all four; whether any two of them overlap in time depends on the shape the width selects and on which peers are free to steal.

```rust {filename="roles.rs"}
use std::sync::Arc;

use flynnel::{JobPlan, cooperative_join_n};

fn main() {
    let data: Arc<Vec<u64>> = Arc::new((1..=300_000).collect());
    let third = data.len() / 3;
    let mut closures: Vec<Box<dyn FnOnce() -> u64 + Send>> = Vec::new();
    for part in 0..3 {
        let data = Arc::clone(&data);
        closures.push(Box::new(move || data[part * third..(part + 1) * third].iter().sum()));
    }
    let scan = Arc::clone(&data);
    closures.push(Box::new(move || scan.iter().filter(|&&x| x % 7 == 0).count() as u64));

    let results = cooperative_join_n(&JobPlan::new(8, 1), closures);
    println!(
        "partial sums {:?}, total {}",
        &results[..3],
        results[..3].iter().sum::<u64>()
    );
    println!("multiples of 7: {}", results[3]);
}
```

```text {filename="Output"}
partial sums [5000050000, 15000050000, 25000050000], total 45000150000
multiples of 7: 42857
```

[`benches/flynn_axes.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/benches/flynn_axes.rs) times this shape against `rayon::scope` in `mimc_4way_heterogeneous`: three closures of chained square roots over disjoint thirds, and one comparing two trigonometric transforms over the whole input. Its `mimc_pivoted_lu_step` group selects an LU pivot serially and then runs seven closures applying it to disjoint row ranges, all with one body, which is the SIMC shape.

## Why this matters in practice

The eight-axis framing tells you which primitive to call:

- "I have a low-precision fast path and a high-precision safe path; take the first result whose contract is met": [`race_variants`](Sched-Module-Reference.md#race_variants) (MISD).
- "I have two halves that don't share data": [`join`](Sched-Module-Reference.md#join) (MIMD).
- "I have a large data-parallel loop body to run as a GPU kernel": [`DispatchBackend::dispatch_kernel`](Backend-System.md#dispatch_kernel) (SIMT).
- "I have a CPU pre-processing step and a GPU compute step to run concurrently, once": [`join_hybrid`](Sched-Module-Reference.md#join_hybrid) (MIMT, single pair).
- "I have an iterative algorithm whose CPU and GPU stages alternate, and I want consecutive iterations to overlap": [`hybrid_pipeline`](Sched-Module-Reference.md#hybrid_pipeline) (MIMT, streamed).
- "I have N parts that must finish together behind one sync boundary": [`cooperative_join_n`](Sched-Module-Reference.md#cooperative_join_n) (SIMC).

[`AdaptiveDispatcher`](#using-each-axis-through-adaptivedispatcher) runs the SISD, MIMD, SIMC, MIMC and SIMT shapes from one builder, for callers who would rather state the workload than call a primitive by name.

It also gives you a vocabulary for talking about your workload's dispatch shape with collaborators, and a stable mapping to anchor papers and benchmarks against.

## The plan: the data side

The Flynn axes describe the control shape of a dispatch: how many instruction streams there are and how they meet. The [`JobPlan`](JobPlan-Reference.md) describes the work: `k_outer` (log2 of an operand's limb count), `batch_size` (the independent operations scheduled together) and `hw_class` (the hardware class the kernel targets), beside dispatch knobs such as `use_smt` and `backend_hint`. A dispatch is one Flynn shape, set by the primitive called, over one plan, which sets how the scheduler runs it.

## Using each axis through `AdaptiveDispatcher`

[`AdaptiveDispatcher`](Sched-Module-Reference.md#dispatch) is a builder over `JobPlan` for callers who state the workload instead of setting each knob. Each `execute_*` method runs one primitive, and the method, not the shape, selects it. The settings (`with_shape`, `with_variant`, `with_k_outer`, `with_smt` and `with_workload_class`) go into the plan that `execute_for_each`, `execute_cooperative` and `execute_cooperative_mailbox` build for their call; `execute_streaming` and `execute_indexed` read none of them.

| Axis | Method | Runs |
|---|---|---|
| SISD | `execute_streaming(op)` | `op()` on the calling thread. |
| MIMD | `execute_for_each(items, op)` | `for_each_chunk` on the dispatcher's plan. |
| SIMC and MIMC | `execute_cooperative(closures)` | `cooperative_join_n_flat`, the deque fan-out. |
| SIMC and MIMC | `execute_cooperative_mailbox(closures)` | `cooperative_join_n_flat_mailbox`: owner-directed mailboxes at 32 times the worker count or more, and the deque fan-out below it. |
| SIMT | `execute_indexed(count, work)` | `dispatch_parallel_for` on the process-wide active backend, or on the CPU backend when that one is not registered, and returns `true` when it fell back. |

MISD and MIMT have no `execute_*` method: call `race_variants`, `join_hybrid` or `hybrid_pipeline` with a `JobPlan`.

The plan's profile is the dispatcher's own class when `with_workload_class` set one, and the process-wide active profile otherwise. A shape becomes plan knobs through `JobPlan::with_workload_shape`, and the [`WorkloadShape`](Foundation-Types-Reference.md#workloadshape) table lists what each one sets: mailbox routing, which `join` reads, and the oversubscription factor, which the chunked entries read. Neither cooperative fan-out reads either, so a shape on a cooperative call changes nothing.

```rust {filename="dispatcher.rs"}
use std::sync::atomic::{AtomicU64, Ordering};

use flynnel::sched::dispatch::AdaptiveDispatcher;
use flynnel::sched::workload_shape::WorkloadShape;

fn sums() -> Vec<Box<dyn FnOnce() -> u64 + Send>> {
    (0..8u64)
        .map(|i| -> Box<dyn FnOnce() -> u64 + Send> {
            Box::new(move || (i * 1000..(i + 1) * 1000).sum())
        })
        .collect()
}

fn main() {
    let caller = std::thread::current().id();
    let ran_on = AdaptiveDispatcher::new().execute_streaming(|| std::thread::current().id());
    println!("execute_streaming ran on the caller: {}", ran_on == caller);

    let mut data: Vec<u64> = (0..1_000_000).collect();
    AdaptiveDispatcher::new()
        .with_shape(WorkloadShape::WorkSteal { n_consumers: 8, batch_size: 1_000_000 })
        .execute_for_each(&mut data, |chunk: &mut [u64]| {
            for x in chunk {
                *x *= 3;
            }
        });
    println!("execute_for_each: sum {}", data.iter().sum::<u64>());

    let deque = AdaptiveDispatcher::new().execute_cooperative(sums());
    let mailbox = AdaptiveDispatcher::new().execute_cooperative_mailbox(sums());
    println!("execute_cooperative: {deque:?}");
    println!("execute_cooperative_mailbox gives the same: {}", deque == mailbox);

    let sum = AtomicU64::new(0);
    let fell_back = AdaptiveDispatcher::new().execute_indexed(1024, |i| {
        sum.fetch_add(u64::from(i), Ordering::Relaxed);
    });
    println!("execute_indexed: sum {}, fell back to the CPU: {fell_back}", sum.into_inner());
}
```

```text {filename="Output"}
execute_streaming ran on the caller: true
execute_for_each: sum 1499998500000
execute_cooperative: [499500, 1499500, 2499500, 3499500, 4499500, 5499500, 6499500, 7499500]
execute_cooperative_mailbox gives the same: true
execute_indexed: sum 523776, fell back to the CPU: false
```

Eight closures are below the mailbox gate on any pool, so both cooperative calls run the deque fan-out here.

### Migration methods

`AdaptiveDispatcher` also exposes the process-wide settings that every later dispatch through it reads:

| Method | Effect |
|---|---|
| `.migrate_workload_class(WorkloadClass)` | Stores the class's `DispatchProfile` as the process-wide active profile. |
| `.migrate_dispatch_profile(DispatchProfile)` | Stores the profile itself. |
| `.migrate_k_gating(KGating)` | Asks every worker to move its deques to the KHL backing (`PerSlot`), the Fcl backing (`CounterOnly`) or the host calibration's winner (`Auto`); each worker moves at its next idle, and an external slot when a caller next claims it. |
| `.migrate_backend(Backend)` | Stores the backend `execute_indexed` dispatches to. |
| `.active_dispatch_profile()`, `.active_backend_id()`, `.resolve_active_backend()` | Read the active profile, the active backend, and the backend a dispatch would run on with whether that is the CPU fallback. |

A dispatcher's plans take the active profile when the dispatcher has no class of its own, and the leaf observer migrates it when the leaves the chunked entries time disagree with it. `JobPlan::new` does not read it: it classifies from its own arguments. A profile or backend migration is one atomic store and a K_gating migration one store per sub-arena, and none adds work to a push, pop or steal.

```rust {filename="migrate.rs"}
use flynnel::sched::dispatch::AdaptiveDispatcher;
use flynnel::{Backend, JobPlan, WorkloadClass};

fn report(dispatcher: &AdaptiveDispatcher) {
    println!(
        "active profile {:?}, active backend {:?}",
        dispatcher.active_dispatch_profile(),
        dispatcher.active_backend_id()
    );
    let (backend, fell_back) = dispatcher.resolve_active_backend();
    println!("  runs on {:?}, fell back to the CPU: {fell_back}", backend.id());
    println!("  JobPlan::new(4, 100).use_smt: {}", JobPlan::new(4, 100).use_smt);
}

fn main() {
    let dispatcher = AdaptiveDispatcher::new();
    report(&dispatcher);
    dispatcher.migrate_workload_class(WorkloadClass::LatencyBound);
    dispatcher.migrate_backend(Backend::Cuda { device_id: 0 });
    report(&dispatcher);
}
```

```text {filename="Output"}
active profile PortBound, active backend Cpu
  runs on Cpu, fell back to the CPU: false
  JobPlan::new(4, 100).use_smt: false
active profile LatencyBound, active backend Cuda { device_id: 0 }
  runs on Cpu, fell back to the CPU: true
  JobPlan::new(4, 100).use_smt: false
```

No CUDA backend is registered in this program, so the migrated backend resolves to the CPU. [`examples/adaptive_dispatcher_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/adaptive_dispatcher_demo.rs) walks through the K_gating, workload-class and backend migrations, and [`examples/dispatcher_per_axis.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/dispatcher_per_axis.rs) through every `execute_*` method; run it with `cargo run --example dispatcher_per_axis --release`.

## In the other languages

Python, PowerShell and C bind part of this surface:

| Axis | Python | PowerShell | C |
|---|---|---|---|
| SISD and MIMD | The `flynnel.kernels` functions run the crate's own kernels on the pool, and a Python callable a call takes as a body runs on the calling thread. | `Invoke-FlynnelMap` and the other declared kernels, and `Measure-FlynnelPrimitive`, which runs one declared operation through `reduce_chunks`, `for_each_chunk`, `for_each_chunk_indexed` or `collect_indexed`. | Not bound. |
| MISD | Not bound. | `Measure-FlynnelRaceAny` and `Measure-FlynnelExploreSelect` time `race_any` and `explore_select` over declared work; `race_variants` is not bound. | Not bound. |
| SIMT | Not bound. | `Invoke-FlynnelWgpuKernel` launches a WGSL or SPIR-V kernel on a wgpu device, and `Set-FlynnelAccelKernel` binds a kernel compiled on a registered backend to an accelerator op. | Not bound. |
| MIMT | Not bound. | `Measure-FlynnelHybridJoin`, `Measure-FlynnelHybridPlacement`, `Measure-FlynnelHybridSplit` and `Measure-FlynnelHybridPipeline` time `join_hybrid`, `hybrid_auto`, `hybrid_auto_split_ranges` and `hybrid_pipeline` over declared work. | Not bound. |
| SIMC and MIMC | Not bound. | Not bound. | Not bound. |

The [PowerShell Module Reference](PowerShell-Module-Reference.md) describes each command.

## Reading the source

Each axis maps to one or more modules:

| Axis | Module |
|------|--------|
| SISD | [`sched::arena`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena.rs), where `join` runs an `Inline` plan's halves through the private `inline_join_context`. |
| SIMD | [`HwClass`](Foundation-Types-Reference.md#hwclass) and the kernel bodies callers supply. |
| MISD | [`sched::race`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/race.rs). |
| MIMD | [`sched::arena`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena.rs), [`sched::arena_local`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena_local.rs) and [`sched::par_iter`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs). |
| SIMT | [`backend::DispatchBackend`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/mod.rs) and each backend's `dispatch_kernel`. |
| MIMT | [`sched::hybrid`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/hybrid.rs). |
| SIMC | [`sched::cooperative`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/cooperative.rs). |
| MIMC | `sched::cooperative`, with closures of different bodies. |
