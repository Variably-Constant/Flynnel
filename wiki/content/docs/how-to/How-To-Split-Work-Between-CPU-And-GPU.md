---
title: How To Split Work Between CPU And GPU
weight: 20
---

A long calculation can run on the workers, on the graphics card (GPU), or
on both at the same time. This guide shows three functions for this. It
is for Rust.

| What you want | Function |
|---|---|
| Use the workers or the card, whichever takes less time. | `hybrid_auto` |
| Give one part of an array to the workers and the other part to the card. | `hybrid_auto_split` |
| Prepare each input on the processor, calculate on the card, and process the result on the processor. | `hybrid_pipeline` |

[How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md) explains how to
write a program for the card. The examples here use one that repeats a
short calculation 30 or 100 times for each number.

## Use the faster one

You write the calculation twice, once for the workers and once for the
card. Both must give the same result. `hybrid_auto` measures both and
then uses the faster one.

```rust {filename="src/bin/faster_one.rs"}
use std::sync::Arc;

use flynnel::backend::wgpu::{WgpuBackend, adapters};
use flynnel::backend::{DispatchBackend, KernelArg, KernelHandle};
use flynnel::{JobPlan, flat, hybrid_auto};

/// The calculation for the graphics card.
const PROGRAM: &str = "
@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;

@compute @workgroup_size(64)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) {
        var n = numbers[id.x];
        for (var i = 0; i < 100; i++) {
            n = (n ^ (n >> 16)) * 1664525u;
        }
        numbers[id.x] = n;
    }
}
";

/// The same calculation on the workers.
fn on_workers(mut numbers: Vec<u32>) -> Vec<u32> {
    flat::par_for_each_mut(&mut numbers, |n| {
        for _ in 0..100 {
            *n = (*n ^ (*n >> 16)).wrapping_mul(1_664_525);
        }
    });
    numbers
}

/// Copies the numbers to the card, runs the program, and copies the results back.
fn on_card(card: &WgpuBackend, mix: KernelHandle, mut numbers: Vec<u32>) -> Vec<u32> {
    let memory = card.upload(&numbers).expect("a copy to the card");
    let count = numbers.len() as u32;
    card.dispatch_kernel_sync(mix, count, &[KernelArg::Buffer(&memory)]).expect("a run");
    card.copy_out(&memory, &mut numbers).expect("a copy from the card");
    numbers
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if adapters()?.is_empty() {
        println!("this computer has no graphics card that Flynnel can use");
        return Ok(());
    }
    let card = Arc::new(WgpuBackend::open(0)?);
    let mix = card.register_kernel("mix", PROGRAM.as_bytes())?;

    let numbers: Vec<u32> = (0..1_000_000).collect();
    let plan = JobPlan::new(0, 1_000_000);
    for call in 1..=5 {
        let (first, second) = (numbers.clone(), numbers.clone());
        let card = Arc::clone(&card);
        let (result, place) =
            hybrid_auto(&plan, || on_workers(first), move || on_card(&card, mix, second));
        println!("call {call}: {place:?}, last number {}", result[999_999]);
    }
    Ok(())
}
```

On a computer with an AMD Ryzen 9 7900X and an NVIDIA RTX 5070, the
first run of this program printed:

```text
call 1: Race, last number 1476395008
call 2: Race, last number 1476395008
call 3: Backend, last number 1476395008
call 4: Backend, last number 1476395008
call 5: Backend, last number 1476395008
```

The second value that `hybrid_auto` returns tells you what ran:

| Value | Meaning |
|---|---|
| `Race` | Both ran at the same time, and Flynnel measured how long each took. |
| `Cpu` | Only the workers' version ran. |
| `Backend` | Only the card's version ran. |

The first two calls run both versions. Flynnel then uses the faster one.
From time to time it runs both again, because the times can change when
other programs use the computer.

Flynnel saves the measured times on the disk. When you start the program
again, it uses the faster version from the first call.
[How To Calibrate A Computer](How-To-Calibrate-A-Computer.md) shows where
the files are.

The number of items in the plan tells Flynnel how much work there is.
Flynnel measures small and large amounts of work separately, so the
workers can do the small jobs and the card the large ones.

The time of the card's version includes the copies to the card and back,
because they are inside the closure.

## Use both at the same time

`hybrid_auto_split` gives the first part of a slice to the workers and
the rest to the card. Both work at the same time.

```rust {filename="src/bin/both.rs"}
use std::sync::Arc;

use flynnel::backend::wgpu::{WgpuBackend, adapters};
use flynnel::backend::{DispatchBackend, KernelArg, KernelHandle};
use flynnel::{JobPlan, flat, hybrid_auto_split};

/// The calculation for the graphics card.
const PROGRAM: &str = "
@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;

@compute @workgroup_size(64)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) {
        var n = numbers[id.x];
        for (var i = 0; i < 30; i++) {
            n = (n ^ (n >> 16)) * 1664525u;
        }
        numbers[id.x] = n;
    }
}
";

/// The same calculation on the workers.
fn on_workers(numbers: &mut [u32]) {
    flat::par_for_each_mut(numbers, |n| {
        for _ in 0..30 {
            *n = (*n ^ (*n >> 16)).wrapping_mul(1_664_525);
        }
    });
}

/// Copies the numbers to the card, runs the program, and copies the results back.
fn on_card(card: &WgpuBackend, mix: KernelHandle, numbers: &mut [u32]) {
    let memory = card.upload(numbers).expect("a copy to the card");
    let count = numbers.len() as u32;
    card.dispatch_kernel_sync(mix, count, &[KernelArg::Buffer(&memory)]).expect("a run");
    card.copy_out(&memory, numbers).expect("a copy from the card");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if adapters()?.is_empty() {
        println!("this computer has no graphics card that Flynnel can use");
        return Ok(());
    }
    let card = Arc::new(WgpuBackend::open(0)?);
    let mix = card.register_kernel("mix", PROGRAM.as_bytes())?;

    let mut numbers: Vec<u32> = (0..4_000_000).collect();
    let plan = JobPlan::new(0, 4_000_000);
    for call in 1..=10 {
        let card = Arc::clone(&card);
        let report =
            hybrid_auto_split(&plan, &mut numbers, on_workers, move |part| on_card(&card, mix, part));
        println!("call {call}: {} on the workers, {} on the card", report.cpu_items, report.backend_items);
    }
    Ok(())
}
```

In the first call, each side gets half of the numbers. Flynnel measures
how long each side takes. In the next calls, it gives the faster side
more numbers, so that both sides finish at about the same time. Each side
always gets at least 5 percent of the numbers.

This table shows the times on the computer that is named above. Only the
number of steps for each number is different in each row:

| Steps for each number | Workers alone | Card alone | Both |
|---|---|---|---|
| 10 | 0.74 ms | 2.3 ms | 0.98 ms |
| 20 | 1.7 ms | 2.4 ms | 1.7 ms |
| 30 | 2.5 ms | 2.4 ms | 2.2 ms |
| 50 | 4.1 ms | 2.4 ms | 2.7 ms |
| 100 | 19 ms | 2.5 ms | 5.0 ms |

With 30 steps, the workers alone and the card alone took about the same
time, and both together were faster. In the other rows, both together were
not faster than the better side alone. Measure both sides alone before you
use this function. If one side is clearly faster, use `hybrid_auto`.

`hybrid_auto_split_ranges` does the same but passes the positions of the
numbers and not the numbers. Use it when the data is already in the
memory of the card.

## Prepare, calculate and process at the same time

Some programs do the same three steps for many inputs: they prepare the
input on the processor, calculate on the card, and process the result on
the processor. `hybrid_pipeline` runs each step on its own thread. While
the card calculates one input, the first thread prepares the next one.

```rust {filename="src/bin/three_steps.rs"}
use std::sync::Arc;

use flynnel::backend::wgpu::{WgpuBackend, adapters};
use flynnel::backend::{DispatchBackend, KernelArg, KernelHandle};
use flynnel::{JobPlan, hybrid_pipeline};

/// The calculation for the graphics card.
const PROGRAM: &str = "
@group(0) @binding(0) var<storage, read_write> numbers: array<u32>;

@compute @workgroup_size(64)
fn mix(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) {
        var n = numbers[id.x];
        for (var i = 0; i < 100; i++) {
            n = (n ^ (n >> 16)) * 1664525u;
        }
        numbers[id.x] = n;
    }
}
";

/// Step 1: makes the numbers of one table.
fn prepare(table: u32) -> Vec<u32> {
    (0..1_000_000).map(|i| i ^ table).collect()
}

/// Step 2: runs the program on the card.
fn calculate(card: &WgpuBackend, mix: KernelHandle, mut numbers: Vec<u32>) -> Vec<u32> {
    let memory = card.upload(&numbers).expect("a copy to the card");
    let count = numbers.len() as u32;
    card.dispatch_kernel_sync(mix, count, &[KernelArg::Buffer(&memory)]).expect("a run");
    card.copy_out(&memory, &mut numbers).expect("a copy from the card");
    numbers
}

/// Step 3: finds the largest number of the table.
fn largest(numbers: Vec<u32>) -> u32 {
    numbers.into_iter().max().expect("a number")
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if adapters()?.is_empty() {
        println!("this computer has no graphics card that Flynnel can use");
        return Ok(());
    }
    let card = Arc::new(WgpuBackend::open(0)?);
    let mix = card.register_kernel("mix", PROGRAM.as_bytes())?;

    let results = hybrid_pipeline(
        &JobPlan::new(0, 8),
        0..8u32,
        prepare,
        move |numbers| calculate(&card, mix, numbers),
        largest,
    );
    println!("largest number of each table: {results:?}");
    Ok(())
}
```

The results are in the same order as the inputs.

This table shows the times on the computer that is named above. Each table
has 1,000,000 numbers.

| Tables | One step after the other | `hybrid_pipeline` |
|---|---|---|
| 8 | 12 ms | 7.6 ms |
| 100 | 150 ms | 85 ms |

This helps most when the three steps take about the same time. If one
step takes much longer than the other two, the whole job takes about as
long as that step alone.

## Errors and panics

If the card's closure panics, the call panics too, after the workers'
part has finished. In the examples, `expect` turns an error of the card
into a panic. `hybrid_auto` does not run the other version when one of
them fails.

## Related pages

- [Sched Module Reference](Sched-Module-Reference.md#hybrid) describes
  each function in detail.
- [How To Run CUDA Programs](How-To-Run-CUDA-Programs.md) and
  [How To Run JAX Functions](How-To-Run-JAX-Functions.md) show other ways
  to run a program on a device.
