---
title: How To Limit Workers
weight: 3
---

Flynnel uses one worker for each logical processor of the computer. This
guide shows how to use fewer, so that other programs keep some
processors.

## Limit one call

Set the number of workers in the plan of the call. The other calls of
your program are not changed.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/limit_call.rs"}
use flynnel::{JobPlan, for_each_chunk};

fn main() {
    let mut numbers: Vec<f64> = (1..=100_000).map(f64::from).collect();
    let plan = JobPlan::new(0, 100_000).with_workers(4);
    for_each_chunk(&plan, &mut numbers, |chunk: &mut [f64]| {
        for n in chunk {
            *n = n.log2();
        }
    });
    println!("the logarithm of 1024 is {}", numbers[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="limit_call.py"}
from array import array

import flynnel
from flynnel import kernels

numbers = array("d", range(1, 100_001))
plan = flynnel.JobPlan(0, len(numbers), workers=4)
logarithms = kernels.map(numbers, kernels.MapOp.Log2, plan=plan)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="limit_call.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..100000
$plan = New-FlynnelPlan -KOuter 0 -BatchSize $numbers.Length -Workers 4
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2 -Plan $plan
"the logarithm of 1024 is $($logarithms[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the logarithm of 1024 is 10
```

With a limit of 1, all the work runs on the calling thread and the
workers are not used.

## Limit a whole program

Set the environment variable `FLYNNEL_SCHED_WORKERS` before you start the
program. Flynnel reads it once, when the first call starts the workers.

{{< tabs >}}

{{< tab name="Linux" >}}
```sh
FLYNNEL_SCHED_WORKERS=4 ./my_program
```
{{< /tab >}}

{{< tab name="Windows" >}}
```powershell
PS> $env:FLYNNEL_SCHED_WORKERS = '4'
PS> $env:FLYNNEL_SCHED_WORKERS
4
```
{{< /tab >}}

{{< /tabs >}}

On Windows, every program you then start from the same window has the
limit. Remove it with `Remove-Item Env:FLYNNEL_SCHED_WORKERS`.

On a computer with several memory nodes, the limit is for each node. With
2 nodes and a limit of 4, there are 8 workers.

On a processor that runs two threads on each core, some calls can use
twice as many workers as the limit. These are calls with 32 items or
fewer, and calls whose plan has the profile `LatencyBound` or
`MemoryBound`. If the program must never use more, also set the number of
workers in the plans of these calls.

## Use one worker for each physical core

Many processors run two threads on each physical core. For some kinds of
work, the second thread does not help, because both threads need the same
part of the core. Long rows of multiplications are an example. To use one
worker for each physical core, set `FLYNNEL_SCHED_PHYSICAL_ONLY` to `on`
before you start the program.

The calls that can use twice as many workers, as described above, then
use both threads of each core.

Measure your program with and without this setting before you keep it.
[Measure A Parallel Call](Measure-A-Parallel-Call.md) shows how.

## Limit the processors of the program

The operating system can also limit which processors a program may use,
for example with `taskset` on Linux, `start /affinity` on Windows, or the
CPU limit of a container. Flynnel follows these limits. It reads them
again every quarter of a second, so a limit that changes while the
program runs also changes the next calls.

## Check the limit

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/check_limit.rs"}
use flynnel::JobPlan;

fn main() {
    let plan = JobPlan::new(0, 1_000_000);
    println!("this call can use {} workers", plan.resolved_workers());
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="check_limit.py"}
import flynnel

plan = flynnel.JobPlan(0, 1_000_000)
print("this call can use", plan.resolve().resolved_workers, "workers")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="check_limit.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 0 -BatchSize 1000000
"this call can use $((Resolve-FlynnelPlan $plan).ResolvedWorkers) workers"
```
{{< /tab >}}

{{< /tabs >}}

On a computer with 24 logical processors and no limit, the number is 24.
