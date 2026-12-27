---
title: How To Run Blocks On Your Own Threads
weight: 15
---

The built-in operations usually run on Flynnel's workers. If your program
already has a group of threads, you can run an operation on them instead.
You then do not have two groups of threads that compete for the
processors.

## How an operation is divided

Each built-in operation can give you a job. A job is the work of one call,
divided into numbered blocks. Some operations have several phases. For
example, the sort of a long array has three. It counts how many numbers
are in each range of values, moves the numbers of a range together, and
then sorts each range.

You run a job like this:

1. Run every block of the first phase once. You can use any threads and
   any order.
2. Close the phase. Flynnel then prepares the next phase.
3. Repeat this until there are no more phases.
4. Take the result.

## Run the blocks on four threads

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/own_threads.rs"}
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

use flynnel::kernels::{self, Refusal};

fn main() -> Result<(), Refusal> {
    let numbers: Vec<f64> = (1..=1_000_000).rev().map(f64::from).collect();
    let job = kernels::sort(&numbers, false);

    // `drive` calls the closure once for each phase.
    let sorted = kernels::drive(job, |blocks, run_block| {
        let next = AtomicUsize::new(0);
        thread::scope(|scope| {
            for _thread in 0..4 {
                scope.spawn(|| {
                    // Takes the next block until there are none left.
                    loop {
                        let block = next.fetch_add(1, Ordering::Relaxed);
                        if block >= blocks {
                            break;
                        }
                        run_block(block).expect("each block runs once");
                    }
                });
            }
        });
        Ok(())
    })?;
    println!("lowest {}, highest {}", sorted[0], sorted[999_999]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="own_threads.py"}
from array import array
from concurrent.futures import ThreadPoolExecutor

from flynnel import kernels

numbers = array("d", range(1_000_000, 0, -1))
job = kernels.sort_job(numbers)

with ThreadPoolExecutor(max_workers=4) as threads:
    phase = 0
    while (blocks := job.blocks(phase)) is not None:
        # Runs every block of this phase and waits for all of them.
        list(threads.map(job.run, [phase] * blocks, range(blocks)))
        job.end_phase(phase)
        phase += 1

ordered = job.finish()
print(f"lowest {ordered[0]:.0f}, highest {ordered[-1]:.0f}")
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
lowest 1, highest 1000000
```

The size of the blocks does not depend on the threads, so the result is
the same with any number of threads.

If a block is run twice, or not at all, Flynnel returns an error that
names the block.

In Rust, every function in `flynnel::kernels` returns a job. In Python,
the functions whose names end in `_job` do: `map_job`, `sort_job`,
`file_hash_job` and others.

## Run everything on one thread

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/one_thread.rs"}
use flynnel::kernels::{self, Refusal};

fn main() -> Result<(), Refusal> {
    let numbers = [3.0, 1.0, 2.0];
    let sorted = kernels::drive_serial(kernels::sort(&numbers, false))?;
    println!("{sorted:?}");
    Ok(())
}
```

```text {filename="Output"}
[1.0, 2.0, 3.0]
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="one_thread.py"}
from flynnel import kernels

ordered = kernels.drive_serial(kernels.sort_job([3, 1, 2]))
print(ordered.tolist())
```

```text {filename="Output"}
[1.0, 2.0, 3.0]
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="one_thread.ps1"}
Import-Module Flynnel

[double[]] $numbers = 3, 1, 2
$plan = New-FlynnelPlan -KOuter 0 -BatchSize 3 -Workers 1
"$(Invoke-FlynnelSort -InputObject $numbers -Plan $plan)"
```

```text {filename="Output"}
1 2 3
```
{{< /tab >}}

{{< /tabs >}}

In PowerShell, there are no jobs of this kind. With a plan for one worker,
a command runs on the thread of your script.
