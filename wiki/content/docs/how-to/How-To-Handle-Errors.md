---
title: How To Handle Errors
weight: 10
---

This guide shows the errors that a Flynnel call can give and how your
program can continue after each one.

| What happened | Rust | Python | PowerShell |
|---|---|---|---|
| An argument is wrong. | The function returns `Err` with a `Refusal`. | The call raises `ValueError`, `TypeError` or `OverflowError`. | The command writes an error. |
| A file could not be read. | The row for this file is an `Err`. | The file is in `refusals`. | The command writes one error for the file and continues. |
| A background call was stopped. | The scope returns `Err(BackgroundStopped)`. | The scope raises `flynnel.BackgroundStopped`. | The command writes an error with the id `FlynnelBackgroundStopped`. |
| Your closure panicked. | The call panics too. | | |

## A wrong argument

Flynnel checks the arguments before the workers start, so nothing has
been changed when you get this error. The message names the argument and
the reason. This program gives a dot product two arrays of different
lengths:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/wrong_argument.rs"}
use flynnel::kernels;

fn main() {
    let left = [1.0, 2.0, 3.0];
    let right = [1.0, 2.0];
    match kernels::dot_product(&left, &right) {
        Ok(_job) => println!("the job is ready to run"),
        Err(refusal) => println!("error: {refusal}"),
    }
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="wrong_argument.py"}
from flynnel import kernels

try:
    kernels.dot_product([1, 2, 3], [1, 2])
except ValueError as error:
    print(f"error: {error}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="wrong_argument.ps1"}
Import-Module Flynnel

[double[]] $left = 1, 2, 3
[double[]] $right = 1, 2
try {
    Get-FlynnelDotProduct -Left $left -Right $right -ErrorAction Stop
} catch {
    "error: $($_.Exception.Message)"
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
error: Left has 3 element(s) and Right has 2; a dot product needs the same length on both
```

In PowerShell, add `-ErrorAction Stop` when you want to catch an error.
Without it, some errors only appear in the console and the script
continues.

## A file that cannot be read

If one file is missing, you still get the results for all the other
files.
[Search And Check Files](Search-And-Check-Files.md#when-a-file-cannot-be-read)
shows how to find the files that failed. In PowerShell, `-ErrorAction
Stop` ends the command at the first file that cannot be read.

## An item that can fail

This section and the next one are for Rust. If the work on an item can
fail, return a `Result` from the closure. You then get one result for each
item, and one bad item does not stop the others:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/item_errors.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::collect_indexed;

fn main() {
    let texts = ["12", "7", "x", "30"];
    let plan = JobPlan::new(0, texts.len() as u32);
    let results = collect_indexed(&plan, texts.len(), 1, |i| texts[i].parse::<i32>());
    for (text, result) in texts.iter().zip(&results) {
        match result {
            Ok(number) => println!("{text}: {number}"),
            Err(error) => println!("{text}: {error}"),
        }
    }
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
12: 12
7: 7
x: invalid digit found in string
30: 30
```

To stop at the first error instead, collect the results once more:
`results.into_iter().collect::<Result<Vec<i32>, _>>()` returns all the
numbers, or the first error.

## A closure that panics

If a closure panics, Flynnel waits until the chunks that are running have
finished. The call then panics on the calling thread with the same
message. The workers keep running, so a program that catches the panic can
make new calls:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/catch_panic.rs"}
use std::panic;

use flynnel::flat;

fn main() {
    let mut numbers = vec![4, 2, 0, 5];
    let result = panic::catch_unwind(panic::AssertUnwindSafe(|| {
        flat::par_for_each_mut(&mut numbers, |n| *n = 100 / *n);
    }));
    println!("the first call failed: {}", result.is_err());

    let mut others = vec![1, 2, 3];
    flat::par_for_each_mut(&mut others, |n| *n *= 10);
    println!("the second call returned {others:?}");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the first call failed: true
the second call returned [10, 20, 30]
```

After a panic, some items of the slice are changed and others are not. Do
not use the slice again unless you can check each item.

This works only in programs that are built with `panic = "unwind"`, which
is the default. With `panic = "abort"`, the first panic ends the program.

## Messages in the console

Flynnel can also write messages to the standard error output. They start
with `flynnel:`.
[Getting Started](Getting-Started.md#messages-that-start-with-flynnel)
explains them.
