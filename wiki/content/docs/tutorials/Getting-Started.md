---
title: Getting Started
weight: 1
aliases:
  - /docs/how-to/How-To-Use-The-PowerShell-Module/
---

Flynnel runs one job on many CPU cores at the same time. You call a
function and give it the work, such as an array to change or a list of
files to read. Flynnel splits the work into parts, called chunks. A group
of threads, called workers, runs the chunks at the same time. The call
returns when every chunk is done.

On this page you install Flynnel, make a first call and see what the call
did. Each step is shown in Rust, Python and PowerShell.

## Install

The Rust crate needs Rust 1.98 or later. The Python package needs Python
3.11 or later. The PowerShell module needs PowerShell 7.4 or later, or
Windows PowerShell 5.1. You do not need to install anything else.

{{< tabs >}}

{{< tab name="Rust" >}}
```toml
[dependencies]
flynnel = "0.7"
```
{{< /tab >}}

{{< tab name="Python" >}}
```sh
pip install flynnel
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell
PS> Install-Module Flynnel
```
{{< /tab >}}

{{< /tabs >}}

## Make a first call

This program calculates the base-2 logarithm of every number from 1 to
1,000,000. Save it in a file with the name shown above the code. In Rust,
put the file in the `src/bin` folder of a package that has `flynnel` in
its dependencies.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/logarithms.rs"}
use flynnel::flat;

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    // Replaces every number with its logarithm. The workers do this at the
    // same time, and the call returns when every number is done.
    flat::par_for_each_mut(&mut numbers, |n| *n = n.log2());
    println!("the logarithm of 1024 is {}", numbers[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="logarithms.py"}
from array import array

from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
# Returns a new array with the logarithm of every number.
logarithms = kernels.map(numbers, kernels.MapOp.Log2)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="logarithms.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
# Returns a new array with the logarithm of every number.
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
"the logarithm of 1024 is $($logarithms[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the logarithm of 1024 is 10
```

Run the program from the folder you saved it in. In Rust, run it from the
folder of the package.

{{< tabs >}}

{{< tab name="Rust" >}}
```sh
cargo run --release --bin logarithms
```
{{< /tab >}}

{{< tab name="Python" >}}
```sh
python logarithms.py
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell
PS> pwsh -File logarithms.ps1
the logarithm of 1024 is 10
```
{{< /tab >}}

{{< /tabs >}}

In Rust, you write the work as a closure, and the workers run the
closure. The workers can only run compiled code, so in Python and
PowerShell you choose one of Flynnel's built-in operations instead. This
program uses the operation `Log2`. [Process An Array](Process-An-Array.md)
lists the other operations.

## What the call did

1. The first call in a program starts the workers. Flynnel starts one
   worker for each logical processor of the computer. All the workers
   together are called the pool.
2. Flynnel split the million numbers into chunks. Each number is in only
   one chunk, so two workers never change the same number.
3. Each worker calculated the logarithms in one chunk and then started
   another chunk. When a worker has no chunks left, it takes one from
   another worker. This is called work stealing.
4. The call returned when every chunk was done. The results are in the
   same order as the numbers.
5. The workers stay in the program for the next call. A worker with no
   work goes to sleep after a short time, and the next call wakes it.

You do not have to start threads, wait for threads or use locks.

## See how many workers you have

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/workers.rs"}
use flynnel::sched::arena::global_local_arena;

fn main() {
    // Starts the workers if they are not running yet.
    println!("workers: {}", global_local_arena().primary_workers());
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="workers.py"}
import flynnel

# A plan describes a call. resolve() shows how Flynnel will run it, and
# starts the workers if they are not running yet.
resolved = flynnel.JobPlan(0, 1_000_000).resolve()
print("workers:", resolved.resolved_workers)
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="workers.ps1"}
Import-Module Flynnel

# Starts the workers if they are not running yet.
"workers: $((Start-FlynnelPool).PrimaryWorkers)"
```
{{< /tab >}}

{{< /tabs >}}

A computer with 24 logical processors prints `workers: 24`.
[How To Limit Workers](How-To-Limit-Workers.md) shows how to use fewer
workers.

## Compare Flynnel with an ordinary loop

Flynnel needs a few microseconds to wake the workers and split the work.
If the whole job takes less time than that, an ordinary loop is faster.

The kind of work also matters. Flynnel helps most when each item needs a
long calculation, because the workers calculate at the same time. It
helps much less when the calculation is very short, such as adding 1.
Most of the time is then spent reading and writing memory, and all the
workers share the same memory.

This program does the same work with an ordinary loop and with Flynnel,
and prints both times. Run it to see the difference on your computer.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/compare.rs"}
use std::time::Instant;

use flynnel::flat;

fn main() {
    let numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    // The first call also starts the workers, so make it before measuring.
    flat::par_for_each_mut(&mut numbers.clone(), |n| *n = n.log2());

    let mut from_loop = numbers.clone();
    let start = Instant::now();
    for n in &mut from_loop {
        *n = n.log2();
    }
    println!("ordinary loop: {:.2?}", start.elapsed());

    let mut from_flynnel = numbers;
    let start = Instant::now();
    flat::par_for_each_mut(&mut from_flynnel, |n| *n = n.log2());
    println!("Flynnel: {:.2?}", start.elapsed());
    assert_eq!(from_loop, from_flynnel);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="compare.py"}
import math
import time
from array import array

from flynnel import kernels
from flynnel.kernels import MapOp

numbers = array("d", range(1, 1_000_001))
# The first call also starts the workers, so make it before measuring.
kernels.map(numbers, MapOp.Log2)

start = time.perf_counter()
from_loop = [math.log2(n) for n in numbers]
print(f"ordinary loop: {(time.perf_counter() - start) * 1000:.2f} ms")

start = time.perf_counter()
from_flynnel = kernels.map(numbers, MapOp.Log2)
print(f"Flynnel: {(time.perf_counter() - start) * 1000:.2f} ms")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="compare.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
# The first call also starts the workers, so make it before measuring.
$null = Invoke-FlynnelMap -InputObject $numbers -Operation Log2

$time = Measure-Command { foreach ($n in $numbers) { [Math]::Log($n, 2) } }
'ordinary loop: {0:F2} ms' -f $time.TotalMilliseconds

$time = Measure-Command { Invoke-FlynnelMap -InputObject $numbers -Operation Log2 }
'Flynnel: {0:F2} ms' -f $time.TotalMilliseconds
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an AMD Ryzen 9 7900X and Windows 11, these were the
usual times:

| Language | Ordinary loop | Flynnel |
|---|---|---|
| Rust | 4.2 ms | 0.48 ms |
| Python | 68 ms | 1.6 ms |
| PowerShell | 450 ms | 1.8 ms |

Change `1_000_000` to a smaller number to see where the loop becomes
faster on your computer. Always measure Rust programs with `--release`.

## Messages that start with "flynnel:"

Your program may print a line that starts with `flynnel:` to standard
error. It is information, not an error. While your program runs, Flynnel
measures how long it takes to start a parallel call on your computer. It
saves the result in a file for the next program that uses Flynnel. You
may see a few of these lines the first few times you use it. In
PowerShell you see them only with `-Verbose`.
[How To Calibrate A Computer](How-To-Calibrate-A-Computer.md) explains
them.

## Where to go next

Read the tutorials in this order:

1. [Process An Array](Process-An-Array.md): convert, compare, count and
   sort a million numbers.
2. [Search And Check Files](Search-And-Check-Files.md): count lines, find
   text and check for changes in many files at once.
3. [Work With Text](Work-With-Text.md): search, split and change one
   large string.
4. [Understand Plans](Understand-Plans.md): see how Flynnel sets the
   number of workers and the size of the chunks, and change them.
5. [Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md): run
   Rust closures on the workers, or build a calculation from several
   built-in operations.
6. [Measure A Parallel Call](Measure-A-Parallel-Call.md): find out how
   much faster a call is with all the workers, and why.

[How A Call Runs](How-A-Call-Runs.md) explains the steps of a call in more
detail.
