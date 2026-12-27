---
title: How To Run Work In The Background
weight: 7
---

A Flynnel call returns when the work is done. This guide shows how your
program can do something else during a call. It also shows how to give
less important work a lower priority, and how to stop it.

## Continue while a call runs

Make the call on a second thread. In PowerShell, use the parameter
`-AsJob`, which does this for you.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/continue.rs"}
use std::thread;

use flynnel::flat;

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    let call = thread::spawn(move || {
        flat::par_for_each_mut(&mut numbers, |n| *n = n.log2());
        numbers
    });
    println!("the program continues");
    let logarithms = call.join().expect("the second thread");
    println!("the logarithm of 1024 is {}", logarithms[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="continue_during_call.py"}
from array import array
from concurrent.futures import ThreadPoolExecutor

from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
with ThreadPoolExecutor(max_workers=1) as threads:
    call = threads.submit(kernels.map, numbers, kernels.MapOp.Log2)
    print("the program continues")
    logarithms = call.result()
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="continue.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$job = Invoke-FlynnelMap -InputObject $numbers -Operation Log2 -AsJob
'the program continues'
$logarithms = Receive-Job $job -Wait -AutoRemoveJob
"the logarithm of 1024 is $($logarithms[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the program continues
the logarithm of 1024 is 10
```

In Python, the other threads run while Flynnel calculates in a new array,
as `map` does here. When a call uses your own array, as a sum or
`map_into` does, they wait until the call returns. If they must run
during such a call, make it a background call, as the next section shows.
Flynnel copies your array for a background call.

Several threads can make calls at the same time. The calls share the same
workers.

## Give way to more important calls

Suppose your program prepares some data in advance, and also has calls
whose results a user is waiting for. Put the preparation in the
background. Flynnel stops a background call when an ordinary call starts
on another thread. The ordinary call then gets the workers sooner.

A stopped call has no result. Run it again later. This program repeats
the background calculation until no other call stops it:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/give_way.rs"}
use std::thread;

use flynnel::sched::par_iter::{for_each_chunk_indexed, in_background_scope};
use flynnel::{JobPlan, flat};

/// Calculates the logarithms in the background.
fn logarithms(numbers: &[f64]) -> Vec<f64> {
    let plan = JobPlan::new(0, numbers.len() as u32);
    loop {
        let mut result = numbers.to_vec();
        let finished = in_background_scope(|| {
            for_each_chunk_indexed(&plan, &mut result, |_start, chunk| {
                for n in chunk {
                    *n = n.log2();
                }
            });
        });
        if finished.is_ok() {
            return result;
        }
        // An ordinary call stopped this one. Start again.
    }
}

fn main() {
    let numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    let mut others = numbers.clone();
    let background = thread::spawn(move || logarithms(&numbers));

    // Ten ordinary calls.
    for _call in 0..10 {
        flat::par_for_each_mut(&mut others, |n| *n += 1.0);
    }
    println!("the ordinary calls are done");
    let result = background.join().expect("the background thread");
    println!("the logarithm of 1024 is {}", result[1023]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="give_way.py"}
from array import array
from concurrent.futures import ThreadPoolExecutor

import flynnel
from flynnel import kernels


def logarithms(numbers):
    """Calculates the logarithms in the background."""
    while True:
        try:
            with flynnel.background_scope():
                return kernels.map(numbers, kernels.MapOp.Log2)
        except flynnel.BackgroundStopped:
            pass  # An ordinary call stopped this one. Start again.


numbers = array("d", range(1, 1_000_001))
with ThreadPoolExecutor(max_workers=1) as threads:
    background = threads.submit(logarithms, numbers)

    # Ten ordinary calls.
    for _call in range(10):
        kernels.reduce(numbers, kernels.ReduceOp.Sum)
    print("the ordinary calls are done")
    result = background.result()
print(f"the logarithm of 1024 is {result[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="give_way.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$plan = New-FlynnelPlan -KOuter 0 -BatchSize $numbers.Length | Update-FlynnelPlan -Background
$log2 = @{ InputObject = $numbers; Operation = 'Log2'; Plan = $plan; ErrorAction = 'SilentlyContinue' }
$job = Invoke-FlynnelMap @log2 -AsJob

# Ten ordinary calls.
foreach ($call in 1..10) {
    $null = Measure-FlynnelReduce -InputObject $numbers -Operation Sum
}
'the ordinary calls are done'

$result = Receive-Job $job -Wait -AutoRemoveJob -ErrorAction SilentlyContinue
while ($null -eq $result) {
    # An ordinary call stopped the job. Start again.
    $result = Invoke-FlynnelMap @log2
}
"the logarithm of 1024 is $($result[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the ordinary calls are done
the logarithm of 1024 is 10
```

A stopped call has already changed some of the items. Keep the original
data, as this program does, so that you can start again.

Divide long background work into several calls. You then repeat only the
call that was stopped, and not the work before it.

| Language | How to put a call in the background |
|---|---|
| Rust | `in_background_scope`, or a plan with `in_background()`. |
| Python | `with flynnel.background_scope():`, or a plan with `background=True`. |
| PowerShell | `Invoke-FlynnelBackgroundScope { ... }`, or a plan with `-Background`. |

In Rust, only `for_each_chunk_indexed`, `for_each_indexed`,
`for_each_chunk_ref` and `for_each_chunk_indexed_min_leaf` stop early.
The other functions always run to the end. With a plan instead of a
scope, `last_background_stopped()` tells you whether the last background
call of this thread was stopped.

## Stop the work yourself

You can also give a condition that stops the background work. This
program stops its work after 20 milliseconds:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/time_limit.rs"}
use std::time::{Duration, Instant};

use flynnel::sched::par_iter::{for_each_indexed, in_background_scope_until};
use flynnel::JobPlan;

fn main() {
    let plan = JobPlan::new(0, 100_000);
    let start = Instant::now();
    let result = in_background_scope_until(
        || start.elapsed() > Duration::from_millis(20),
        || {
            for_each_indexed(&plan, 100_000, 1, |_item| {
                // Each item takes one millisecond.
                let item = Instant::now();
                while item.elapsed() < Duration::from_millis(1) {}
            });
        },
    );
    match result {
        Ok(()) => println!("all the items are done"),
        Err(_) => println!("stopped before the end"),
    }
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="time_limit.py"}
import threading
from array import array

import flynnel
from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
flag = flynnel.StopFlag()
threading.Timer(0.02, flag.set).start()
try:
    with flynnel.background_scope(until=flag):
        for _step in range(10_000):
            kernels.sort(numbers)
    print("all the steps are done")
except flynnel.BackgroundStopped:
    print("stopped before the end")
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
stopped before the end
```

Flynnel checks the condition between chunks. The chunks that are already
running are finished first. In PowerShell,
`Invoke-FlynnelBackgroundScope` has the parameter `-Until`. It takes a
`[Flynnel.StopFlag]`, which another runspace can raise.
