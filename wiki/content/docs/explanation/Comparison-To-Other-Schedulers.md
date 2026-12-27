---
title: Flynnel And Other Libraries
weight: 8
---

Other libraries also run work in parallel, and one of them may fit your
program better than Flynnel. This page describes the common ones for each
language. You can use Flynnel together with all of them.

| What your program does | What to use |
|---|---|
| Works on arrays, files or text with the operations that Flynnel has | Flynnel |
| Runs your own Rust code on many items | Flynnel or [rayon](#rayon) |
| Runs a function that you compile to WebAssembly, from Rust, Python or PowerShell | [Flynnel](How-To-Run-WebAssembly-Functions.md) |
| Runs your own Python code on several processors | [`multiprocessing`](#multiprocessing) |
| Runs your own PowerShell code on several processors | [`ForEach-Object -Parallel`](#foreach-object--parallel) |
| Waits for many network connections in Rust | [tokio](#tokio) |
| Starts one or two threads that run for a long time in Rust | [`std::thread`](#stdthread-and-crossbeam) |

## Rust

### rayon

[rayon](https://github.com/rayon-rs/rayon) changes an iterator into a
parallel iterator. You write `numbers.par_iter()` instead of
`numbers.iter()`, and most iterator functions work as before. Use rayon
when your code already uses iterators, or when you want to change as little
of it as possible.

Flynnel has no parallel iterators. Its functions take a slice and a
closure. Use Flynnel when you need one of these things:

- A plan for each call, which sets for example the number of workers.
- Built-in operations for arrays, files and text.
- The same operations in Rust, Python and PowerShell.
- Work on a graphics card, alone or together with the processor.
- Workers that stay with the memory of their processor, on a computer with
  several processors.
- Several versions of a calculation that run at the same time, of which you
  keep one result.

This table compares the two libraries for the same calculations. The times
on this page were measured on an AMD Ryzen 9 7900X with Windows 11. Each
library used 24 threads.

| Calculation | Ordinary loop | Flynnel | rayon |
|---|---|---|---|
| Logarithms of 10,000 numbers | 0.041 ms | 0.018 ms | 0.051 ms |
| Logarithms of 1,000,000 numbers | 4.2 ms | 0.47 ms | 0.50 ms |
| A sum of 1,000,000 short calculations | 0.79 ms | 0.095 ms | 0.15 ms |
| The [search for the most steps](How-To-Handle-Uneven-Work.md) among 1,000,000 numbers | 79 ms | 4.9 ms | 5.2 ms |
| A sorted copy of 1,000,000 numbers | 20 ms | 3.0 ms | 4.2 ms |
| 1,000 items of 10 µs each | 10 ms | 0.51 ms | 0.55 ms |

A program can use both. Each library then has its own threads, one for each
logical processor. If both work at the same time, their threads share the
processors.

Flynnel is based on ideas and code of rayon. The source file
[`jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs),
which puts workers to sleep and wakes them, comes from rayon.

### tokio

[tokio](https://tokio.rs) runs async code. It is made for programs that
wait for many things at the same time, for example a web server. A few
threads are enough for this, because a waiting task uses no thread.

A long calculation in async code blocks one of these threads. Start the
calculation with `spawn_blocking`. tokio then uses another thread for it,
and this thread can make the Flynnel call. The program needs this
dependency:

```sh
cargo add tokio --features rt-multi-thread
```

```rust {filename="src/bin/with_tokio.rs"}
use flynnel::{JobPlan, for_each_chunk};

/// Doubles every number and returns the sum.
fn double_and_add(mut numbers: Vec<u64>) -> u64 {
    let plan = JobPlan::new(0, numbers.len() as u32);
    for_each_chunk(&plan, &mut numbers, |chunk| {
        for n in chunk {
            *n *= 2;
        }
    });
    numbers.iter().sum()
}

fn main() {
    let runtime = tokio::runtime::Runtime::new().expect("tokio starts");
    runtime.block_on(async {
        let numbers: Vec<u64> = (0..100_000).collect();
        let sum = tokio::task::spawn_blocking(move || double_and_add(numbers))
            .await
            .expect("the calculation does not panic");
        println!("the sum is {sum}");
    });
}
```

```text {filename="Output"}
the sum is 9999900000
```

### `std::thread` and crossbeam

The standard library starts single threads with `std::thread`. This is the
right tool for a thread that does one thing for the whole run of the
program. For many short jobs, use Flynnel or rayon, because their threads
already exist when a job starts.

[crossbeam](https://docs.rs/crossbeam) has queues and other tools for
programs that manage their own threads. Flynnel has queues too.
[How To Send Items Between Threads](How-To-Send-Items-Between-Threads.md)
describes them.

## Python

### NumPy

[NumPy](https://numpy.org) calculates with whole arrays and has many more
functions than Flynnel. Most of them run on one processor. The functions of
Flynnel use all processors, and they accept NumPy arrays.

This table compares the two for the same calculations:

| Operation | NumPy, 100,000 numbers | Flynnel, 100,000 numbers | NumPy, 10,000,000 numbers | Flynnel, 10,000,000 numbers |
|---|---|---|---|---|
| Sum | 0.019 ms | 0.033 ms | 3.7 ms | 0.84 ms |
| Square root | 0.11 ms | 0.13 ms | 11 ms | 9.2 ms |
| Base-2 logarithm | 0.45 ms | 0.19 ms | 44 ms | 12 ms |
| Sort | 0.75 ms | 0.64 ms | 95 ms | 34 ms |
| Histogram with 100 bins | 1.1 ms | 0.11 ms | 49 ms | 2.1 ms |

[How To Pass Arrays Quickly](How-To-Pass-Arrays-Quickly.md) describes how
Flynnel reads an array.

### `multiprocessing`

In the usual version of Python, only one thread at a time runs Python code.
The module `multiprocessing` therefore starts several processes. Each
process runs your function for some of the items. Python copies the
arguments to the processes and copies the results back.

The workers of Flynnel cannot run a Python function. Use `multiprocessing`
for your own Python functions, and Flynnel for the operations that it has.
Flynnel can also call a function that you write in another language and
compile to WebAssembly, as
[How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md)
shows. It runs in the same process, so no second Python has to start.

## PowerShell

### `ForEach-Object -Parallel`

PowerShell 7 can run a script block for several items at the same time.
It uses five threads, or as many as you set with `-ThrottleLimit`. Use it
for your own commands, for example to ask many computers for their status.

The workers of Flynnel cannot run a script block. They can run a function
that you compile to
[WebAssembly](How-To-Run-WebAssembly-Functions.md). For the operations
that Flynnel has, its commands do the work without running PowerShell code
for each item.

This table compares these ways for 200 files with 15,000 lines each, which
are 187 MB in all. The first two columns used `Select-String` for the
search and `[IO.File]::ReadAllLines` for the lines. The last column used
`Search-FlynnelFile` and `Measure-FlynnelFileLine`.

| Task | One file after the other | `ForEach-Object -Parallel` | Flynnel |
|---|---|---|---|
| Find the lines with a word | 620 ms | 390 ms | 57 ms |
| Count the lines | 440 ms | 620 ms | 11 ms |

## Where the method comes from

Flynnel and rayon divide work in the same way. A thread without work takes
a part of the work of another thread. This method is called work stealing.
It became known through [Cilk](https://en.wikipedia.org/wiki/Cilk), a
programming language that was developed at MIT in the 1990s.
[How Workers Find Work](Internals-Work-Stealing.md) describes how Flynnel
does it.
