---
title: All Primitives Tutorial
weight: 2
---

This page runs each of Flynnel's scheduling primitives once. Each takes
your own Rust closures, so each step has a Rust program. The Rust
programs are binaries of one package that depends on `flynnel`, each in
its `src/bin` folder, run by name with `cargo run --release --bin <name>`.
[Getting Started](Getting-Started.md) covers installing and the steps
that Python and PowerShell share.

## Two-way fork and join

`join` runs two closures at once when the plan resolves to a parallel
tier, and returns their results in the order the closures were given,
whichever worker ran which. Reductions that must give the same bits on
every run rely on that order.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/join.rs"}
use flynnel::{JobPlan, join};

fn main() {
    let plan = JobPlan::new(8, 1024);
    let (low, high) = join(&plan, || (0..512u64).sum::<u64>(), || (512..1024u64).sum::<u64>());
    assert_eq!(low + high, (0..1024u64).sum::<u64>());
    println!("sum: {}", low + high);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum: 523776
```

## Fork and join with the steal flag

`join_context` is `join` with one more argument for each closure. The
first closure's flag is true when the whole call was sent into the pool
from outside it, and the second closure's flag is true when another
worker took the second closure and ran it. An adaptive splitter uses the
flag to split more finely while work is being stolen. The flags change
from run to run, so this program prints only the sum.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/join_context.rs"}
use flynnel::JobPlan;
use flynnel::sched::arena::join_context;

fn main() {
    let plan = JobPlan::new(8, 1024);
    let (low, high) = join_context(
        &plan,
        |_injected: bool| (0..512u64).sum::<u64>(),
        |_stolen: bool| (512..1024u64).sum::<u64>(),
    );
    println!("sum: {}", low + high);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum: 523776
```

## Fork and join without building a plan

`join_default` builds `JobPlan::new(k_outer, batch_size)` itself, for a
call that sets nothing else on the plan.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/join_default.rs"}
use flynnel::join_default;

fn main() {
    let (low, high) = join_default(8, 1024, || (0..512u64).sum::<u64>(), || (512..1024u64).sum::<u64>());
    println!("sum: {}", low + high);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum: 523776
```

## Work over a slice

`for_each_chunk` splits a slice into chunks and calls the closure on each
chunk from a worker, every chunk a separate part of the slice, so the
closure may run on several workers at once.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/chunks.rs"}
use flynnel::{JobPlan, for_each_chunk};

fn main() {
    let mut numbers: Vec<u64> = (0..100_000).collect();
    let plan = JobPlan::new(8, 100_000);
    for_each_chunk(&plan, &mut numbers, |chunk: &mut [u64]| {
        for n in chunk {
            *n *= 3;
        }
    });
    println!("the last number tripled: {}", numbers[99_999]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the last number tripled: 299997
```

## Tell the plan what an item costs

A plan given a measured cost per item, with `with_estimated_per_item_ns`,
sizes its chunks from that cost rather than measuring a first chunk to
find it. A leaf shape, with `with_leaf_shape`, names the kind of work in
each chunk, and the scheduler routes the first call by it rather than by
a guess from the data size and batch. Its values are `PortCompute`,
`LatencyCompute`, `Streaming`, `Gather` and `Unknown`.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/costed.rs"}
use flynnel::{JobPlan, LeafShape, for_each_chunk};

fn main() {
    let mut values: Vec<f64> = (0..10_000).map(f64::from).collect();
    let plan = JobPlan::new(6, 10_000)
        .with_estimated_per_item_ns(50)
        .with_leaf_shape(LeafShape::PortCompute);
    for_each_chunk(&plan, &mut values, |chunk: &mut [f64]| {
        for v in chunk {
            let mut acc = *v + 1.0;
            for _ in 0..4 {
                acc = (acc + 1.0).sqrt();
            }
            *v = acc;
        }
    });
    let every_one_changed = values.iter().all(|&v| v > 1.0);
    println!("every value above 1: {every_one_changed}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
every value above 1: true
```

## Fan out to many closures

`cooperative_join_n` runs a list of closures across the pool and waits
for all of them once, returning their results in the list's order.
Fewer than three closures, or fewer closures than the calling node has
workers, run as a balanced tree of joins. A longer list is pushed onto
the calling worker's own deque for other workers to steal, and a list of
at least 32 closures per worker is pushed to the workers' mailboxes, one
closure to one worker. Which worker runs a closure is not fixed by any of
these, so a closure must not depend on it.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/fan_out.rs"}
use flynnel::{JobPlan, cooperative_join_n};

fn main() {
    let plan = JobPlan::new(6, 16);
    let closures: Vec<Box<dyn FnOnce() -> u64 + Send>> = (0..8u64)
        .map(|i| Box::new(move || (i * 100..i * 100 + 100).sum::<u64>()) as Box<dyn FnOnce() -> u64 + Send>)
        .collect();
    let results = cooperative_join_n(&plan, closures);
    let in_order = results.iter().enumerate().all(|(i, &r)| {
        let i = i as u64;
        r == (i * 100..i * 100 + 100).sum::<u64>()
    });
    println!("results in the list's order: {in_order}");
    println!("total: {}", results.iter().sum::<u64>());
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
results in the list's order: true
total: 319600
```

## Race three versions of one computation

`race_variants` starts a fast version, a faithful version and a correct
version of the same work together, and returns whichever result comes
back first: a fast or faithful version's that is `Some`, or the correct
version's. The correct version always runs to its end, so the race
always returns a result. Each version gets a cancel token it may check to stop early once
another has won. Which version wins changes from run to run, so this
program prints only the result, which all three agree on.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/race.rs"}
use flynnel::{JobPlan, race_variants};

fn main() {
    let plan = JobPlan::new(6, 1);
    let (result, _winner) = race_variants(
        &plan,
        |_cancel| Some(100 * 101 / 2),
        |_cancel| Some((1..=100u64).sum::<u64>()),
        |_cancel| {
            let mut total = 0u64;
            for n in 1..=100u64 {
                total += n;
            }
            total
        },
    );
    println!("result: {result}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
result: 5050
```

## Fork and join with the data size fixed at compile time

`k_join::<K, _, _, _, _>` takes the log2 of the data size as a constant.
At `K` 4 or below both closures run on the calling thread with no plan
built and nothing dispatched; above it the call goes to the pool.
`k_join_with_plan` takes a plan as well, for a call that pins a profile
or a bisect variant.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/k_join.rs"}
use flynnel::{BisectVariant, DispatchProfile, JobPlan, k_join, k_join_with_plan};

fn main() {
    let (a, b) = k_join::<4, _, _, _, _>(|| (0..100u64).sum::<u64>(), || (100..200u64).sum::<u64>());
    println!("K 4: {}", a + b);

    let (a, b) = k_join::<8, _, _, _, _>(|| (0..1000u64).sum::<u64>(), || (1000..2000u64).sum::<u64>());
    println!("K 8: {}", a + b);

    let plan = JobPlan::set_profile(8, 2048, DispatchProfile::PortBound)
        .with_bisect_variant(BisectVariant::RayonStyleReplenish);
    let (a, b) = k_join_with_plan::<8, _, _, _, _>(&plan, || (0..1024u64).sum::<u64>(), || (1024..2048u64).sum::<u64>());
    println!("K 8 with a plan: {}", a + b);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
K 4: 19900
K 8: 1999000
K 8 with a plan: 2096128
```

## Work on the CPU and a device together

`join_hybrid` runs its first closure on the CPU and sends its second to
the backend the plan names with `with_backend`, such as a CUDA device;
with no backend named, or one that is not registered, the second closure
runs on the CPU backend. The second closure is your own device code: a
kernel launch through the backend's API, here a plain sum so the program
runs on any host. `hybrid_pipeline` runs a list of iterations through
three stages, a CPU stage, a device stage and a CPU stage, and overlaps
consecutive iterations, so once the pipeline is full each iteration takes
about as long as its slowest stage.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/hybrid.rs"}
use flynnel::{JobPlan, hybrid_pipeline, join_hybrid};

fn main() {
    let plan = JobPlan::new(8, 1024);
    let (cpu, device) = join_hybrid(&plan, || (0..512u64).sum::<u64>(), || (512..1024u64).sum::<u64>());
    println!("join_hybrid sum: {}", cpu + device);

    let results: Vec<u64> = hybrid_pipeline(
        &plan,
        0..10u64,
        |seed: u64| -> Vec<u64> { (0..16).map(|i| seed * 16 + i).collect() },
        |batch: Vec<u64>| -> u64 { batch.iter().sum() },
        |total: u64| -> u64 { total * 2 },
    );
    println!("pipeline iterations: {}", results.len());
    println!("pipeline total: {}", results.iter().sum::<u64>());
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
join_hybrid sum: 523776
pipeline iterations: 10
pipeline total: 25440
```

The repository's examples drive real devices:
[`examples/tpu_jax_demo.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/examples/tpu_jax_demo.rs)
runs work on a TPU through JAX, and
[`benches/mimt_coupled.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/benches/mimt_coupled.rs)
runs Metropolis sampling, batched conjugate gradient and tree search on a
CUDA device.

## Change the scheduler's class for the whole process

The process has one workload class that the adaptive dispatcher reads
when it builds a plan. `migrate_workload_class` changes it in one atomic
store. A plan from `JobPlan::new` is routed by its own classifier on the
data size and batch, refined per call site, so the change steers the
dispatcher without changing those plans.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/class.rs"}
use flynnel::WorkloadClass;
use flynnel::sched::adaptive_profile::{active_workload_class, migrate_workload_class};

fn main() {
    migrate_workload_class(WorkloadClass::LatencyBound);
    println!("class: {:?}", active_workload_class());
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
class: LatencyBound
```

## The plan's builders

Every primitive on this page takes a `&JobPlan`:

| Method | What it sets |
|---|---|
| `JobPlan::new(k_outer, batch_size)` | The adaptive default, from the process's active dispatch profile. |
| `JobPlan::set_profile(k_outer, batch_size, profile)` | One profile: `LatencyBound`, `PortBound`, `MemoryBound`, `Streaming` or `Unspecified`. |
| `JobPlan::bare(k_outer, batch_size)` | None of the host's adaptive state: no SMT request, no cost estimate, no oversubscription. |
| `JobPlan::for_op_generic(k_outer, batch_size, op)` | A plan classified from a type that implements `OpClass`. |
| `.with_estimated_per_item_ns(ns)` | The cost of one item, which sizes the chunks without measuring a first one. |
| `.with_leaf_shape(shape)` | The kind of work in each chunk, which routes the first call. |
| `.with_bisect_variant(variant)` | How a dispatch splits its range. Without it the variant comes from the adaptive routing. |
| `.with_backend(backend)` | The backend to dispatch on, falling back to the CPU backend when it is not registered. |
| `.with_numa_hint(node)` | The NUMA node to prefer; `NUMA_NODE_LOCAL` names the caller's node. |
| `.with_hw_class(class)` | The kernel target class. Without it the plan targets `Scalar`. |
| `.with_variant(variant)` | The accuracy asked for: `Correct`, `Faithful` or `Fast`. |

[JobPlan Reference](../reference/JobPlan-Reference.md) lists every setting.

## Where to go next

- [JobPlan Reference](../reference/JobPlan-Reference.md): every setting a plan has.
- [Sched Module Reference](../reference/Sched-Module-Reference.md): every `sched` primitive, `for_each_chunk_indexed`, `for_each_chunk_triple`, `par_map_serial_reduce` and `run_in_region` among them.
- [Backend System](../reference/Backend-System.md): registering CPU, GPU, TPU and custom backends.
- [Architecture Overview](../explanation/Architecture-Overview.md): how the layers fit together.
