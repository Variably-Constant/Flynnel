---
title: How To Write A Plan
weight: 2
---

A plan describes one parallel call. [Understand Plans](Understand-Plans.md)
explains what a plan is. This guide shows how to choose its settings.

If you are not sure, leave the plan out. In Python and PowerShell,
Flynnel makes one from the length of the input. In Rust, use the `flat`
functions, or `JobPlan::new(0, n)` where `n` is the number of items.

## Set the size and the number of items

The first number of a plan is the size of one item. It is a power of two,
counted in units of 4 bytes:

| Item | First number |
|---|---|
| A number, or a small struct | 0 |
| 64 bytes | 4 |
| 512 bytes | 7 |
| 4 KiB | 10 |

The exact number is not important. From 7, Flynnel expects that each item
is a long calculation. In the first call from a line of code, the pool
then gets all the items at once, and Flynnel does not measure the first
items before.

The second number is how many items there are.

## Set the time for one item

If you know how long one item takes, put the time in the plan. Flynnel
then does not have to run the first items on the calling thread to
measure them. This helps most when each item takes a long time.

This program measures 1,000 items on one thread and puts the average time
in the plan for the whole slice.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/measured_time.rs"}
use std::time::Instant;

use flynnel::{JobPlan, for_each_chunk};

/// The calculation for one item.
fn work(n: &mut f64) {
    for _ in 0..100 {
        *n = (*n + 1.0).sqrt();
    }
}

fn main() {
    let mut numbers: Vec<f64> = (0..50_000).map(f64::from).collect();

    let start = Instant::now();
    numbers[..1000].iter_mut().for_each(work);
    let ns_per_item = (start.elapsed().as_nanos() / 1000).max(1) as u32;

    let plan = JobPlan::new(0, 50_000).with_estimated_per_item_ns(ns_per_item);
    for_each_chunk(&plan, &mut numbers, |chunk: &mut [f64]| chunk.iter_mut().for_each(work));
    println!("first {:.3}, last {:.3}", numbers[0], numbers[49_999]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
first 1.618, last 1.618
```

In Python, the setting is `per_item_ns`. In PowerShell, it is
`-PerItemNs`. You rarely need it there, because Flynnel measures the
built-in operations itself. Do not set it for arrays or text. It is
useful for files, where an item is one file.

## Set the number of workers

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/four_workers.rs"}
use flynnel::JobPlan;

fn main() {
    let plan = JobPlan::new(0, 1_000_000).with_workers(4);
    println!("no more than 4 workers: {}", plan.resolved_workers() <= 4);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="four_workers.py"}
import flynnel

plan = flynnel.JobPlan(0, 1_000_000, workers=4)
print("no more than 4 workers:", str(plan.resolve().resolved_workers <= 4).lower())
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="four_workers.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 0 -BatchSize 1000000 -Workers 4
$resolved = Resolve-FlynnelPlan $plan
"no more than 4 workers: $("$($resolved.ResolvedWorkers -le 4)".ToLower())"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
no more than 4 workers: true
```

With 1, the call runs on the calling thread only.
[How To Limit Workers](How-To-Limit-Workers.md) also shows how to set the
limit for a whole program.

## Set the kind of work

A profile tells Flynnel what kind of work the items need. Use one when
you have not measured the time for one item, but you know what the
closure does.

| Profile | Use it for | Time for one item |
|---|---|---|
| `LatencyBound` | Long calculations in which each step needs the result of the step before, such as repeated square roots. | 600 ns |
| `PortBound` | Short calculations with many additions and multiplications. | 12 ns |
| `MemoryBound` | Reading memory in an order that is hard to predict, such as a hash table or a graph. | 50 ns |
| `Streaming` | Reading or writing memory from start to end, such as counting bytes or converting an image. | 50 ns |

The profile sets the time for one item. This program makes a plan with a
profile and prints this time.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/profile.rs"}
use flynnel::{DispatchProfile, JobPlan};

fn main() {
    let plan = JobPlan::set_profile(0, 10_000, DispatchProfile::LatencyBound);
    let ns = plan.effective_ns_per_elem().expect("a time from the profile");
    println!("{ns} ns for one item");
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="profile_plan.py"}
import flynnel

plan = flynnel.JobPlan(0, 10_000, profile=flynnel.DispatchProfile.LatencyBound)
print(plan.resolve().effective_ns_per_elem, "ns for one item")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="profile.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 0 -BatchSize 10000 -Profile LatencyBound
"$((Resolve-FlynnelPlan $plan).EffectiveNsPerElem) ns for one item"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
600 ns for one item
```

`LatencyBound` and `MemoryBound` have one more effect when Flynnel runs
one worker for each physical core. They then wake a second worker on each
core for the time of the call.
[How To Limit Workers](How-To-Limit-Workers.md#use-one-worker-for-each-physical-core)
explains this.

## Set the number of chunks

More chunks for each worker help when some chunks take longer than
others, because a worker that has finished can take a chunk from another
worker. Fewer chunks mean less time spent on taking chunks. You give the
number as a power of two: 0 is 1 chunk for each worker, 1 is 2 chunks,
2 is 4 chunks and 3 is 8 chunks.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/more_chunks.rs"}
use flynnel::JobPlan;

fn main() {
    let plan = JobPlan::new(0, 1_000_000).with_oversubscription_log2(3);
    println!("{} chunks for each worker", plan.effective_leaves_per_worker());
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="more_chunks.py"}
import flynnel

plan = flynnel.JobPlan(0, 1_000_000, oversubscription_log2=3)
print(plan.resolve().effective_leaves_per_worker, "chunks for each worker")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="more_chunks.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 0 -BatchSize 1000000 | Update-FlynnelPlan -OversubscriptionLog2 3
"$((Resolve-FlynnelPlan $plan).EffectiveLeavesPerWorker) chunks for each worker"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
8 chunks for each worker
```

When a worker has nothing to do, Flynnel splits the chunks further. You
therefore rarely need this setting.
[How To Handle Uneven Work](How-To-Handle-Uneven-Work.md) shows what
helps more.

## Use one plan as the start of others

A plan is a small value that never changes. The functions that change a
setting return a new plan. You can keep one plan and make others from it:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/base_plan.rs"}
use flynnel::JobPlan;

fn main() {
    let base = JobPlan::new(0, 1_000_000);
    let quiet = base.with_workers(2);
    println!("base: {:?}, quiet: {:?}", base.worker_cap, quiet.worker_cap);
}
```

```text {filename="Output"}
base: None, quiet: Some(2)
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="base_plan.py"}
import flynnel

base = flynnel.JobPlan(0, 1_000_000)
quiet = base.replace(workers=2)
print(f"base: {base.workers}, quiet: {quiet.workers}")
```

```text {filename="Output"}
base: None, quiet: 2
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="base_plan.ps1"}
Import-Module Flynnel

$base = New-FlynnelPlan -KOuter 0 -BatchSize 1000000
$quiet = $base | Update-FlynnelPlan -Workers 2
"base has a limit: $($null -ne $base.Workers), quiet: $($quiet.Workers)"
```

```text {filename="Output"}
base has a limit: False, quiet: 2
```
{{< /tab >}}

{{< /tabs >}}

## Other settings

The other settings are for special cases, such as computers with several
memory nodes. The [JobPlan Reference](JobPlan-Reference.md) describes all
of them.
