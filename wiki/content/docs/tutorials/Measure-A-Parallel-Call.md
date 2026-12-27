---
title: Measure A Parallel Call
weight: 7
---

This tutorial shows how to find out whether a call uses your computer
well. You compare one worker with all the workers, read the times that
Flynnel records, and look at the steps of a single call.

The numbers change every time you run these programs, so the results on
this page are examples.

## Compare one worker with all the workers

The speedup is the time with one worker divided by the time with all the
workers. A speedup of 8 means that all the workers together are 8 times
as fast as one worker.

Other programs on the computer can interrupt a call and make it slower.
This program therefore runs each version 21 times, one after the other,
and uses the middle time of each.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/speedup.rs"}
use std::time::Instant;

use flynnel::{JobPlan, for_each_chunk};

/// Runs the work once and returns the time in milliseconds.
fn run(plan: &JobPlan, numbers: &mut [f64]) -> f64 {
    let start = Instant::now();
    for_each_chunk(plan, numbers, |chunk: &mut [f64]| {
        for n in chunk {
            *n = (*n + 1.0).log2();
        }
    });
    start.elapsed().as_secs_f64() * 1000.0
}

/// The middle value of a list of times.
fn middle(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    let all_workers = JobPlan::new(0, 1_000_000);
    let one_worker = all_workers.with_workers(1);
    let (mut one, mut all) = (Vec::new(), Vec::new());
    for _round in 0..21 {
        one.push(run(&one_worker, &mut numbers));
        all.push(run(&all_workers, &mut numbers));
    }
    let (one, all) = (middle(one), middle(all));
    println!("one worker: {one:.2} ms");
    println!("all workers: {all:.2} ms");
    println!("speedup: {:.1}", one / all);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="speedup.py"}
import statistics
import time
from array import array

import flynnel
from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
all_workers = flynnel.JobPlan(0, len(numbers))
one_worker = all_workers.replace(workers=1)


def run(plan):
    """Runs the work once and returns the time in milliseconds."""
    start = time.perf_counter()
    kernels.map(numbers, kernels.MapOp.Log2, plan=plan)
    return (time.perf_counter() - start) * 1000


one_times, all_times = [], []
for _round in range(21):
    one_times.append(run(one_worker))
    all_times.append(run(all_workers))
one_time = statistics.median(one_times)
all_time = statistics.median(all_times)
print(f"one worker: {one_time:.2f} ms")
print(f"all workers: {all_time:.2f} ms")
print(f"speedup: {one_time / all_time:.1f}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="speedup.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$allWorkers = New-FlynnelPlan -KOuter 0 -BatchSize $numbers.Length
$oneWorker = $allWorkers | Update-FlynnelPlan -Workers 1

# Runs the work once and returns the time in milliseconds.
function Get-Time($plan) {
    (Measure-Command { Invoke-FlynnelMap $numbers -Operation Log2 -Plan $plan }).TotalMilliseconds
}

$oneTimes = @()
$allTimes = @()
foreach ($round in 1..21) {
    $oneTimes += Get-Time $oneWorker
    $allTimes += Get-Time $allWorkers
}
$oneTime = ($oneTimes | Sort-Object)[10]
$allTime = ($allTimes | Sort-Object)[10]
'one worker: {0:F2} ms' -f $oneTime
'all workers: {0:F2} ms' -f $allTime
'speedup: {0:F1}' -f ($oneTime / $allTime)
```
{{< /tab >}}

{{< /tabs >}}

A low speedup usually has one of these causes:

- The job is too short. Waking the workers then takes a large part of the
  time.
- Each item needs very little calculation. The workers then wait for the
  memory they all share.
- In Python and PowerShell, one thread first makes the new array, as a
  copy of your numbers. The time in this program includes this copy.
  [How To Pass Arrays Quickly](How-To-Pass-Arrays-Quickly.md) shows how
  to avoid it.
- Some chunks take much longer than others. The next section shows how to
  see this.

## Read the times of the chunks

Flynnel measures how long chunks take. It measures every chunk of a
built-in operation, and some of the chunks of the other functions. This
program clears the recorded times, makes 100 calls, and reads the times.
Flynnel calls a chunk a leaf in the names of these functions.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/chunk_times.rs"}
use flynnel::flat;
use flynnel::sched::split_observer::{
    leaf_cv_squared_per_mille, reset_leaf_stats, snapshot_leaf_stats,
};

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    reset_leaf_stats();
    for _call in 0..100 {
        flat::par_for_each_mut(&mut numbers, |n| *n = (*n + 1.0).log2());
    }
    let times = snapshot_leaf_stats();
    println!("chunks measured: {}", times.count);
    println!("average time of a chunk: {} us", times.sum_ns / times.count / 1000);
    let spread = leaf_cv_squared_per_mille(times).expect("a spread, after 100 calls");
    println!("spread: {spread}");
}
```

```text
chunks measured: 2512
average time of a chunk: 46 us
spread: 640
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="chunk_times.py"}
from array import array

from flynnel import kernels
from flynnel.sched import split_observer

numbers = array("d", range(1, 1_000_001))
split_observer.reset_leaf_stats()
for _call in range(100):
    kernels.map(numbers, kernels.MapOp.Log2)
times = split_observer.snapshot_leaf_stats()
print("chunks measured:", times.count)
print(f"average time of a chunk: {times.sum_ns // times.count // 1000} us")
print("spread:", split_observer.leaf_cv_squared_per_mille(times))
```

```text
chunks measured: 10748
average time of a chunk: 78 us
spread: 372
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="chunk_times.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
Reset-FlynnelLeafStat
foreach ($call in 1..100) {
    $null = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
}
$times = Get-FlynnelLeafStat
"chunks measured: $($times.Count)"
'average time of a chunk: {0:F0} us' -f ($times.MeanLeafNs / 1000)
"spread: $($times.LeafCv2PerMille)"
```

```text
chunks measured: 10714
average time of a chunk: 83 us
spread: 408
```
{{< /tab >}}

{{< /tabs >}}

The spread shows how much the times differ. It is 0 when all the chunks
take the same time. It is 1000 when the standard deviation of the times
is as large as the average time.

| What you see | What it means |
|---|---|
| The average time is about a microsecond or less | The chunks are too small. The workers spend much of their time taking new chunks. Put the time for one item in the plan, or use larger chunks. |
| The average time is close to the time of the whole call | There are too few chunks for all the workers. Use smaller chunks. |
| The spread is less than 50 | All the chunks take about the same time. |
| The spread is 500 or more | Some chunks take much longer than others. [How To Handle Uneven Work](How-To-Handle-Uneven-Work.md) shows what to do. |

Other programs also make the spread larger, because they interrupt some
of the chunks. Measure when the computer is quiet if you can.

## See the steps of one call

Flynnel can record the steps of a call. The recording is off by default,
because it makes each call a little slower. This program turns it on for
one call and prints the steps of the thread that made the call.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/steps.rs"}
use flynnel::flat;
use flynnel::sched::trace;

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    // The first call also starts the workers, so make it before recording.
    flat::par_for_each_mut(&mut numbers, |n| *n = (*n + 1.0).log2());

    trace::set_enabled(true);
    flat::par_for_each_mut(&mut numbers, |n| *n = (*n + 1.0).log2());
    trace::set_enabled(false);
    for step in trace::snapshot_current_thread() {
        println!("{:?} {}", step.event, step.payload);
    }
}
```

```text
DispatchEnter 1000000
PoolWake 2
PoolWake 8
SlotPush 0
ParkEnter 0
SlotWaitEnd 0
DispatchExit 1000000
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="steps.py"}
from array import array

from flynnel import kernels
from flynnel.sched import trace

numbers = array("d", range(1, 1_000_001))
# The first call also starts the workers, so make it before recording.
kernels.map(numbers, kernels.MapOp.Log2)

trace.set_enabled(True)
kernels.map(numbers, kernels.MapOp.Log2)
trace.set_enabled(False)
for step in trace.snapshot_current_thread():
    print(str(step.event).removeprefix("TraceEvent."), step.payload)
```

```text
PoolWake 0
PoolWake 1
PoolWake 4
SlotPush 0
ParkEnter 0
SlotWaitEnd 0
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="steps.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
# The first call also starts the workers, so make it before recording.
$null = Invoke-FlynnelMap -InputObject $numbers -Operation Log2

$null = Set-FlynnelTraceState -On
$null = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
$null = Set-FlynnelTraceState -On:$false
Get-FlynnelTraceEvent | ForEach-Object { "$($_.Event) $($_.Payload)" }
```

```text
PoolWake 0
PoolWake 1
PoolWake 3
SlotPush 0
ParkEnter 0
SlotWaitEnd 0
```
{{< /tab >}}

{{< /tabs >}}

| Step | What happened |
|---|---|
| `DispatchEnter` | The call started. The number is how many items it has. |
| `LeafStart`, `LeafEnd` | The calling thread ran a chunk itself. |
| `PoolWake` | The calling thread woke a worker that was asleep. The number is the worker. |
| `SlotPush` | The calling thread gave the work to the pool. |
| `ParkEnter` | The calling thread went to sleep, because the work was not done yet. |
| `SlotWaitEnd` | The work was done, and the calling thread continued. |
| `DispatchExit` | The call returned. |

If there is no `SlotPush`, the call ran on the calling thread and did not
use the pool. [How A Call Runs](How-A-Call-Runs.md) explains the steps in
more detail.

In PowerShell, `-Verbose` is a quicker way to see whether a call uses the
pool. The command then prints its plan, for example
`24 worker(s), 2 leaf/worker, tier Local`.

## See which worker ran each item

In Rust, your closure can find out which worker it runs on, because each
worker is a thread with a name. This program runs 48 items that take one
millisecond each, and counts the items of each worker.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/who_ran_what.rs"}
use std::collections::BTreeMap;
use std::thread;
use std::time::{Duration, Instant};

use flynnel::JobPlan;
use flynnel::sched::par_iter::collect_indexed;

fn main() {
    let plan = JobPlan::new(0, 48);
    let names: Vec<String> = collect_indexed(&plan, 48, 1, |_item| {
        // Works for one millisecond.
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(1) {}
        thread::current().name().expect("the workers have names").to_string()
    });
    let mut items_of = BTreeMap::new();
    for name in names {
        *items_of.entry(name).or_insert(0) += 1;
    }
    for (name, items) in items_of {
        println!("{name}: {items} items");
    }
}
```

```text
flynnel-sched-0: 2 items
flynnel-sched-1: 2 items
flynnel-sched-10: 3 items
flynnel-sched-11: 2 items
```
{{< /tab >}}

{{< /tabs >}}

The list continues with the other workers. If a few workers run most of
the items, the chunks are too large or the items are uneven. The name
`main` is the thread of your program. It can run a few items itself, to
measure how long they take.

## Where to go next

You have finished the tutorials. These guides help with your own
programs:

- [How To Choose A Function](How-To-Choose-A-Function.md): a list of the
  parallel functions and what each one is for.
- [How To Write A Plan](How-To-Write-A-Plan.md): every setting that is
  useful in practice.
- [How To Find Out Why A Call Is Slow](How-To-Find-Out-Why-A-Call-Is-Slow.md):
  the usual causes, and how to check each one.
