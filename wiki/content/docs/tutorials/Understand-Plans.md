---
title: Understand Plans
weight: 5
---

A plan describes one parallel call: how many items there are, how large
they are, and what kind of work it is. Flynnel uses the plan to set three
things:

- Whether the work runs on the pool or on the calling thread, which is
  the thread that made the call.
- How many workers take part.
- How many items are in each chunk.

You do not have to write a plan to use Flynnel. In Python and PowerShell,
Flynnel makes a plan from the length of the input. The `flat` functions
in Rust do the same. This tutorial shows what a plan contains and when it
helps to write one yourself.

## Read a plan

You make a plan from two numbers. The first number is the size of one
item. Use 0 for plain numbers. The second number is how many items there
are.

This program makes a plan for a million numbers. It prints where the work
will run, and how long Flynnel expects it to take.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/read_plan.rs"}
use flynnel::sched::pick_tier;
use flynnel::{JobPlan, numa_topology};

fn main() {
    let plan = JobPlan::new(0, 1_000_000);
    println!("tier: {:?}", pick_tier(&plan, numa_topology()));
    let one = plan.effective_ns_per_elem().expect("an estimate for a new plan");
    let all = plan.estimated_total_ns().expect("an estimate for a new plan");
    println!("one item: {one} ns, all items: {} ms", all / 1_000_000);
}
```

```text {filename="Output"}
tier: Local
one item: 50 ns, all items: 50 ms
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="read_plan.py"}
import flynnel

plan = flynnel.JobPlan(0, 1_000_000)
resolved = plan.resolve()
print("tier:", resolved.tier)
one = resolved.effective_ns_per_elem
all_items = resolved.estimated_total_ns
print(f"one item: {one} ns, all items: {all_items // 1_000_000} ms")
```

```text {filename="Output"}
tier: SchedTier.Local
one item: 50 ns, all items: 50 ms
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="read_plan.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 0 -BatchSize 1000000
$resolved = Resolve-FlynnelPlan $plan
"tier: $($resolved.Tier)"
$one = $resolved.EffectiveNsPerElem
$all = $resolved.EstimatedTotalNs
"one item: $one ns, all items: $($all / 1000000) ms"
```

```text {filename="Output"}
tier: Local
one item: 50 ns, all items: 50 ms
```
{{< /tab >}}

{{< /tabs >}}

The tier is where the work runs. `Local` means the pool. `Inline` means
the calling thread. Two more tiers, `Hierarchical` and `Federated`, are
for very large items.

Flynnel estimates the time for one item from the two numbers in the plan.
The same two numbers give the same plan on every computer. The number of
workers can differ, because it depends on how many processors the
computer has and how many of them your program may use.

## What Flynnel does with a short job

The estimate in a plan can be wrong, because the plan does not contain
the time that one item really takes. In most calls, Flynnel therefore
measures the first items. The calling thread runs the first item, or the
first few when they are very short. What follows depends on the measured
time:

- If the rest of the work is short, the calling thread runs it too.
  Waking the workers would take longer.
- If the rest of the work is long, the pool runs it.

Because of this, you do not have to check the size of a job before you
call Flynnel.

## Put the time for one item in the plan

Suppose you have 100 items and each one takes 5 milliseconds. This
program makes two plans for them, one without the time and one with it.
It prints how long Flynnel expects all the items to take.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/slow_items.rs"}
use flynnel::JobPlan;

fn main() {
    let without_time = JobPlan::new(0, 100);
    let with_time = without_time.with_estimated_per_item_ns(5_000_000);
    for (name, plan) in [("without the time", without_time), ("with the time", with_time)] {
        let all = plan.estimated_total_ns().expect("an estimate for a new plan");
        println!("{name}: {all} ns");
    }
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="slow_items.py"}
import flynnel

without_time = flynnel.JobPlan(0, 100)
with_time = without_time.replace(per_item_ns=5_000_000)
print("without the time:", without_time.resolve().estimated_total_ns, "ns")
print("with the time:", with_time.resolve().estimated_total_ns, "ns")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="slow_items.ps1"}
Import-Module Flynnel

$withoutTime = New-FlynnelPlan -KOuter 0 -BatchSize 100
$withTime = $withoutTime | Update-FlynnelPlan -PerItemNs 5000000
"without the time: $((Resolve-FlynnelPlan $withoutTime).EstimatedTotalNs) ns"
"with the time: $((Resolve-FlynnelPlan $withTime).EstimatedTotalNs) ns"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
without the time: 1200 ns
with the time: 500000000 ns
```

You give the time in nanoseconds. One millisecond is 1,000,000
nanoseconds.

Without the time, the calling thread runs the first item alone, and the
workers wait for 5 milliseconds. With the time in the plan, the pool gets
all 100 items at once.

You can also give a very short time. If the whole job then takes less
time than waking the workers, Flynnel runs it on the calling thread.

You cannot change a plan after you have made it.
`with_estimated_per_item_ns`, `replace` and `Update-FlynnelPlan` each
return a new plan with the change in it.

## Use a plan in a call

This program does the same work with three plans. The first plan uses all
the workers, the second uses four workers at most, and the third uses
only the calling thread. The program then checks that the three results
are the same.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/use_plan.rs"}
use flynnel::{JobPlan, for_each_chunk};

fn squares(plan: &JobPlan) -> Vec<f64> {
    let mut numbers: Vec<f64> = (0..100_000).map(f64::from).collect();
    for_each_chunk(plan, &mut numbers, |chunk: &mut [f64]| {
        for n in chunk {
            *n *= *n;
        }
    });
    numbers
}

fn main() {
    let plan = JobPlan::new(0, 100_000);
    let all_workers = squares(&plan);
    let four_workers = squares(&plan.with_workers(4));
    let one_thread = squares(&plan.with_workers(1));
    let same = all_workers == four_workers && all_workers == one_thread;
    println!("same result: {}", if same { "yes" } else { "no" });
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="use_plan.py"}
from array import array

import flynnel
from flynnel import kernels


def squares(plan):
    numbers = array("d", range(100_000))
    return kernels.map(numbers, kernels.MapOp.Square, plan=plan)


plan = flynnel.JobPlan(0, 100_000)
all_workers = squares(plan)
four_workers = squares(plan.replace(workers=4))
one_thread = squares(plan.replace(workers=1))
same = all_workers == four_workers == one_thread
print("same result:", "yes" if same else "no")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="use_plan.ps1"}
Import-Module Flynnel

[double[]] $numbers = 0..99999
$plan = New-FlynnelPlan -KOuter 0 -BatchSize 100000
$allWorkers = Invoke-FlynnelMap $numbers -Operation Square -Plan $plan
$fourWorkers = Invoke-FlynnelMap $numbers -Operation Square -Plan ($plan | Update-FlynnelPlan -Workers 4)
$oneThread = Invoke-FlynnelMap $numbers -Operation Square -Plan ($plan | Update-FlynnelPlan -Workers 1)
$same = [Linq.Enumerable]::SequenceEqual($allWorkers, $fourWorkers) -and
    [Linq.Enumerable]::SequenceEqual($allWorkers, $oneThread)
"same result: $(if ($same) { 'yes' } else { 'no' })"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
same result: yes
```

A plan changes how the work is split between the workers. It does not
change the work. A plan with one worker is useful when you want to
compare times. It is also useful when you look for a mistake in a
closure, because the closure then runs on one thread only.

## What a call does with the plan

This table is for `for_each_chunk` and the `flat` functions in Rust, when
the items are plain numbers. Start at the top. The first row that is true
for your plan is the one Flynnel uses.

| What the plan contains | What the call does |
|---|---|
| One worker | Runs all the items on the calling thread. |
| A time for one item, and the whole job takes less time than waking the workers | Runs all the items on the calling thread. |
| A time for one item, and the whole job takes longer than that | Runs the items on the pool. The time sets how many items are in each chunk. |
| No time, and 32 items or fewer | Runs the items on the pool, with one item in each chunk. |
| No time, and more items than that | Runs the first items on the calling thread and measures them. If the rest of the work is long enough, it runs on the pool. |

Flynnel measures how long it takes to wake the workers on your computer.
[How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md) describes this, and
also gives the rules for the built-in operations.

Flynnel also measures the chunks of every call and saves the times. In
Rust, it saves them for the line of code that made the call. When the
same line makes another call, Flynnel uses the saved times to set the
size of the chunks. If they show that the items take long, the pool gets
all of them at once. In Python and PowerShell, Flynnel saves the times
for each built-in operation.

## When to write a plan

- When you start, do not write a plan. Flynnel measures the work for you.
- If you know how long one item takes, put the time in the plan. This
  helps most when each item is a large job, such as a file or an image.
- If other programs need the processors too, set the number of workers.
- If you know what kind of work it is, set the profile.
  [How To Write A Plan](How-To-Write-A-Plan.md) explains the profiles
  `LatencyBound`, `PortBound`, `MemoryBound` and `Streaming`.

## Where to go next

- [Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md): the
  next tutorial.
- [Measure A Parallel Call](Measure-A-Parallel-Call.md): find out how
  long the chunks of a call take.
- [JobPlan Reference](JobPlan-Reference.md): every setting of a plan.
