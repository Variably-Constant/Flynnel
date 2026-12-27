---
title: How To Find Out Why A Call Is Slow
weight: 6
---

Use this guide when a call is slower than you expect. Start with the
table. It gives the usual causes and the section that explains each one.

| What you see | Usual cause |
|---|---|
| A Rust program is slow in every part. | It is a [debug build](#rust-build-in-release-mode). |
| Only the first call is slow. | The first call [starts the workers](#start-the-workers-early). |
| An ordinary loop is faster than the call. | The [job is too small](#make-each-call-larger), or each item needs [very little calculation](#do-several-steps-in-one-call). |
| The closure uses a `Mutex` or an atomic number. | The workers [wait for each other](#give-each-worker-its-own-result). |
| A short call is slow in a Rust program that also makes long calls. | The calls [share one line of code](#give-each-kind-of-work-its-own-line). |
| Python or PowerShell needs longer than Rust for the same work. | One thread [copies or converts the array](How-To-Pass-Arrays-Quickly.md) first. |
| Some chunks take much longer than others. | The [work is uneven](How-To-Handle-Uneven-Work.md). |
| The times change a lot from call to call. | [Other programs](#check-for-other-programs) use the processors. |

[Measure A Parallel Call](Measure-A-Parallel-Call.md) shows how to compare
one worker with all the workers.

## Rust: build in release mode

`cargo run` makes a debug build, which is much slower. Always measure a
release build:

```sh
cargo run --release --bin my_program
```

This table compares both builds. The times on this page were measured on
an AMD Ryzen 9 7900X with 24 logical processors and Windows 11.

| Calculation | Debug build | Release build |
|---|---|---|
| Add 1 to 1,000,000 numbers, ordinary loop | 2.7 ms | 0.20 ms |
| Add 1 to 1,000,000 numbers, Flynnel | 0.44 ms | 0.15 ms |
| 100 square roots for each of 100,000 numbers, ordinary loop | 76 ms | 34 ms |
| 100 square roots for each of 100,000 numbers, Flynnel | 6.9 ms | 2.3 ms |

## Start the workers early

The first call of a program starts the workers. The later calls use the
same workers, so they do not need this time.

In this table, each call calculated the logarithms of 100,000 numbers:

| What was measured | Rust | Python |
|---|---|---|
| The first call of the program | 1.1 ms | 1.3 ms |
| The fourth call | 0.09 ms | 0.29 ms |
| An early start of the workers, as shown below | 0.61 ms | 0.80 ms |
| The first call after the early start | 0.19 ms | 0.41 ms |

Do not include the first call in a measurement. If the first call of your
program must be fast, start the workers earlier, for example while the
program loads its settings.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/start_early.rs"}
use flynnel::flat;
use flynnel::sched::arena::global_local_arena;

fn main() {
    // Starts the workers.
    global_local_arena();

    let mut numbers: Vec<f64> = (1..=100_000).map(f64::from).collect();
    flat::par_for_each_mut(&mut numbers, |n| *n = n.log2());
    println!("the logarithm of 1024 is {}", numbers[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="start_early.py"}
from array import array

from flynnel import kernels

# Any call starts the workers, even a call with one number.
kernels.map([0.0], kernels.MapOp.Abs)

numbers = array("d", range(1, 100_001))
logarithms = kernels.map(numbers, kernels.MapOp.Log2)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="start_early.ps1"}
Import-Module Flynnel

# Starts the workers.
$null = Start-FlynnelPool

[double[]] $numbers = 1..100000
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
"the logarithm of 1024 is $($logarithms[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the logarithm of 1024 is 10
```

## Make each call larger

Every call takes some time to give the work to the workers and to wait
for them. If the job is very small, this would take longer than the job
itself, so the calling thread runs the job alone. One large call is
faster than many small ones, because it uses all the workers.

A common mistake is a parallel call inside a loop. Suppose you have a
table with 1,000 rows and 1,000 columns. Do not make one call for each
row. Make one call for the whole table, in which each chunk is a row:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/whole_table.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::for_each_fixed_chunk;

fn main() {
    let (rows, columns) = (1_000, 1_000);
    let mut table: Vec<f64> = (0..rows * columns).map(|i| i as f64).collect();
    let plan = JobPlan::new(0, table.len() as u32);
    for_each_fixed_chunk(&plan, &mut table, columns, |row| {
        for n in row {
            *n = (*n + 1.0).log2();
        }
    });
    println!("the logarithm of 1024 is {}", table[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="whole_table.py"}
from array import array

from flynnel import kernels

rows, columns = 1000, 1000
# The table is one array: row 0, then row 1, and so on.
table = array("d", range(1, rows * columns + 1))
logarithms = kernels.map(table, kernels.MapOp.Log2)
row, column = 1, 23
print(f"the logarithm of 1024 is {logarithms[row * columns + column]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="whole_table.ps1"}
Import-Module Flynnel

$rows = 1000
$columns = 1000
# The table is one array: row 0, then row 1, and so on.
[double[]] $table = 1..($rows * $columns)
$logarithms = Invoke-FlynnelMap -InputObject $table -Operation Log2
$row = 1
$column = 23
"the logarithm of 1024 is $($logarithms[$row * $columns + $column])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the logarithm of 1024 is 10
```

This table compares the ways for a table with 1,000 rows and 1,000
columns:

| Way | Time |
|---|---|
| Ordinary loop | 4.5 ms |
| One call for each row | 4.8 ms |
| One call for all the rows | 0.49 ms |

A call for one row is so short that the calling thread runs it alone, and
the workers do nothing.

## Do several steps in one call

In each call, the workers read the whole array from memory. If a step
needs only a few additions or multiplications, reading the array takes
longer than the calculation. In Rust, put the steps into one closure, so
that the workers read the array once:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/one_closure.rs"}
use flynnel::flat;

fn main() {
    let mut numbers: Vec<f64> = (0..10_000_000).map(f64::from).collect();
    flat::par_for_each_mut(&mut numbers, |n| {
        *n = *n * 1.8 + 32.0;
        *n *= 0.5;
        *n = n.abs();
    });
    println!("first {}, second {}", numbers[0], numbers[1]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
first 16, second 16.9
```

This table compares the ways for three short steps and 10,000,000
numbers:

| Way | Time |
|---|---|
| Ordinary loop with three steps | 3.4 ms |
| Three calls | 5.9 ms |
| One call with three steps | 2.4 ms |

In Python and PowerShell, each built-in operation is one call. Change the
array in place, so that Flynnel does not make a new array for each step.

## Give each worker its own result

If the workers add to one shared number, only one worker can change it at
a time and the others wait. Use `reduce_chunks` instead. Each worker then
has its own result, and Flynnel combines the results at the end:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/own_result.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::reduce_chunks;

fn main() {
    let numbers: Vec<u64> = (0..1_000_000).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let total = reduce_chunks(
        &plan,
        &numbers,
        || 0u64,
        |sum, chunk| sum + chunk.iter().map(|n| (n * n) % 7).sum::<u64>(),
        |a, b| a + b,
    );
    println!("total {total}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
total 1999998
```

This table compares the ways to add up 1,000,000 numbers:

| Way | Time |
|---|---|
| Ordinary loop | 0.94 ms |
| A `Mutex`, locked for each number | 3.3 ms |
| An atomic number, changed for each number | 1.6 ms |
| An atomic number, changed for each chunk | 0.14 ms |
| `reduce_chunks` | 0.12 ms |

## Give each kind of work its own line

Flynnel measures the items of a call. It saves the times for the line of
code that makes the call, and
[later calls from this line use them](How-Flynnel-Uses-A-Plan.md#what-later-calls-use).

A Rust program can have a function of its own that makes all the calls.
They then come from one line. When some of them have long items, Flynnel
expects long items in the others too. It gives a very short call to the
pool, and this takes longer than a loop.

Write `#[track_caller]` above your function. Flynnel then saves the times
for each line that calls your function:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/own_line.rs"}
use flynnel::flat;

#[track_caller]
fn change_all(numbers: &mut [f64], change: impl Fn(&mut f64) + Sync) {
    flat::par_for_each_mut(numbers, change);
}

fn main() {
    let mut numbers = vec![16.0; 10_000];
    change_all(&mut numbers, |x| *x = x.log2().sqrt());
    change_all(&mut numbers, |x| *x += 1.0);
    println!("first {}", numbers[0]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
first 3
```

This table shows how long it takes to add 1 to every number of an array.
Before each of these calls, the program made a call with 1,000 long
items:

| Numbers | Ordinary loop | One line for all calls | A line for each kind of work |
|---|---|---|---|
| 1,000 | 0.20 µs | 11 µs | 1.7 µs |
| 10,000 | 1.3 µs | 13 µs | 6.8 µs |
| 100,000 | 34 µs | 17 µs | 19 µs |

Make the call directly in your function. `#[track_caller]` has no effect
on a call inside a closure.

## Check that the call uses the workers

[See the steps of one call](Measure-A-Parallel-Call.md#see-the-steps-of-one-call).
If there is no `SlotPush` step, the call ran on the calling thread. These
are the reasons:

- The plan allows only one worker.
- The time for one item in the plan is too short, so Flynnel calculates
  that the whole job is not worth sharing.
- Flynnel measured the items, and the whole job is too short for the pool.
- The pool took longer than the calling thread in the calls before, for
  example because other programs use all the processors. Flynnel
  [tries the pool again later](How-Flynnel-Uses-A-Plan.md#when-the-pool-takes-longer-than-the-calling-thread).

The calling thread measures the items in several parts, so it also
notices when later items take longer than the first ones. It can run up
to a quarter of the items before that. If you know that the first items
are much shorter than the others,
[put the time for one item in the plan](How-To-Write-A-Plan.md#set-the-time-for-one-item).

Then
[check how many workers the call can use](How-To-Limit-Workers.md#check-the-limit).
The number is lower than the number of processors if something limits it:
the plan, the environment variable `FLYNNEL_SCHED_WORKERS`, or the
operating system. A container often has such a limit.

## Check for other programs

If other programs are busy, the workers must share the processors with
them. This program works on one thread for half a second. It prints how
much of this time the thread really had a processor.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/busy_computer.rs"}
use std::time::{Duration, Instant};

use flynnel::sched::occupancy::OccupancyWindow;

fn main() {
    let window = OccupancyWindow::start();
    let start = Instant::now();
    while start.elapsed() < Duration::from_millis(500) {}
    match window.sample().percent() {
        Some(percent) => println!("the thread had a processor {percent}% of the time"),
        None => println!("this system cannot measure it"),
    }
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="busy_computer.py"}
import time

from flynnel.sched.occupancy import OccupancyWindow

window = OccupancyWindow.start()
start = time.perf_counter()
while time.perf_counter() - start < 0.5:
    pass
percent = window.sample().percent()
if percent is None:
    print("this system cannot measure it")
else:
    print(f"the thread had a processor {percent}% of the time")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="busy_computer.ps1"}
Import-Module Flynnel

$percent = (Measure-FlynnelOccupancy -Seconds 0.5).Percent
if ($null -eq $percent) {
    'this system cannot measure it'
} else {
    "the thread had a processor $percent% of the time"
}
```
{{< /tab >}}

{{< /tabs >}}

On a quiet computer the number is close to 100. A lower number means that
other programs used the processor for the rest of the time. One thread
can still get close to 100 when only some of the processors are busy, so
also look at the total load of the computer, for example in the Task
Manager on Windows or with `top` on Linux.
