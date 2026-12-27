---
title: Run Your Own Code In Parallel
weight: 6
aliases:
  - /docs/tutorials/All-Primitives-Tutorial/
---

The built-in operations do common calculations. This tutorial shows how
to run a calculation of your own.

In Rust, you write the calculation as a closure and the workers run it.
The workers cannot run Python or PowerShell code, so in these languages
you combine several built-in operations. The first section does the same
calculation in all three languages. The other sections are for Rust.

If the built-in operations are not enough for a Python or PowerShell
program, write the calculation in a language that can be compiled to
WebAssembly. The workers can run a WebAssembly function.
[How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md)
shows how.

## Calculate standard scores

A standard score shows how far a value is from the mean, counted in
standard deviations. To calculate it, you subtract the mean from the
value and divide the result by the standard deviation.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/scores.rs"}
use flynnel::sched::par_iter::reduce_chunks;
use flynnel::{JobPlan, flat};

fn main() {
    let mut values: Vec<f64> = (0..1_000_000u32).map(|i| f64::from(i % 5)).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let count = values.len() as f64;

    let sum = reduce_chunks(&plan, &values, || 0.0, |s, c| s + c.iter().sum::<f64>(), |a, b| a + b);
    let mean = sum / count;
    let square = |v: &f64| (v - mean) * (v - mean);
    let squares = reduce_chunks(&plan, &values, || 0.0, |s, c| s + c.iter().map(square).sum::<f64>(), |a, b| a + b);
    let deviation = (squares / count).sqrt();

    flat::par_for_each_mut(&mut values, |v| *v = (*v - mean) / deviation);
    println!("mean {mean:.1}, standard deviation {deviation:.4}");
    println!("scores from {:.4} to {:.4}", values[0], values[4]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="scores.py"}
import math
from array import array

from flynnel import kernels
from flynnel.kernels import MapOp, ReduceOp

values = array("d", (i % 5 for i in range(1_000_000)))

mean = kernels.reduce(values, ReduceOp.Mean).value
deviation = math.sqrt(kernels.reduce(values, ReduceOp.Variance).value)

kernels.map_into(values, MapOp.Offset, addend=-mean)
kernels.map_into(values, MapOp.Scale, factor=1 / deviation)
print(f"mean {mean:.1f}, standard deviation {deviation:.4f}")
print(f"scores from {values[0]:.4f} to {values[4]:.4f}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="scores.ps1"}
Import-Module Flynnel

[double[]] $values = foreach ($i in 0..999999) { $i % 5 }

$mean = (Measure-FlynnelReduce $values -Operation Mean).Value
$deviation = [Math]::Sqrt((Measure-FlynnelReduce $values -Operation Variance).Value)

Update-FlynnelArray $values -Operation Offset -Addend (-$mean)
Update-FlynnelArray $values -Operation Scale -Factor (1 / $deviation)
'mean {0:F1}, standard deviation {1:F4}' -f $mean, $deviation
'scores from {0:F4} to {1:F4}' -f $values[0], $values[4]
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
mean 2.0, standard deviation 1.4142
scores from -1.4142 to 1.4142
```

In Rust, one closure does the last two steps, so the workers go through
the array once. In Python and PowerShell, the workers go through the
array once for each operation. All three programs change the array in
place, so Flynnel does not make a new array for each step.

## Run two closures at the same time

`flat::join` runs two closures at the same time and returns when both
have finished. The first result comes from the first closure, and the
second result from the second closure.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/two_closures.rs"}
use flynnel::flat;

fn main() {
    let text = "the quick brown fox jumps over the lazy dog ".repeat(10_000);
    let (words, longest) = flat::join(
        || text.split_whitespace().count(),
        || text.split_whitespace().map(str::len).max().expect("a text with words"),
    );
    println!("{words} words, the longest has {longest} letters");
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
90000 words, the longest has 5 letters
```

Both closures read the same string. A closure can use any variable of the
function around it, because `join` does not return until both closures
have finished.

If no other worker is free, one worker runs both closures, one after the
other. The result is the same.

## Divide a job into smaller jobs

A closure can call `join` too. This lets you solve a problem by dividing
it into two smaller problems, again and again. Quicksort works this way.
It moves the small values to the left half of the slice and the large
values to the right half. It then sorts the two halves at the same time.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/quicksort.rs"}
use flynnel::flat;

/// A part with this many values or fewer is sorted by one worker.
const SMALL: usize = 2_000;

fn quicksort(values: &mut [u64]) {
    if values.len() <= SMALL {
        values.sort_unstable();
        return;
    }
    let middle = values.len() / 2;
    let (left, _middle, right) = values.select_nth_unstable(middle);
    flat::join(|| quicksort(left), || quicksort(right));
}

fn main() {
    let mut values: Vec<u64> = (0..1_000_000).map(|i| i * 7_919 % 1_000_003).collect();
    quicksort(&mut values);
    println!("sorted: {}", if values.is_sorted() { "yes" } else { "no" });
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sorted: yes
```

Always stop dividing when a part is small. Each `join` takes some time.
Sorting a small part takes less time than dividing it again.

The two closures change different parts of the slice. The Rust compiler
checks this. A program in which two workers could change the same value
does not compile.

## Change a slice of your own type

The items of the slice can have any type that Rust allows you to send to
another thread. In this program each item is a particle. Each call moves
all the particles by one step.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/particles.rs"}
use flynnel::flat;

struct Particle {
    position: [f64; 2],
    speed: [f64; 2],
}

fn main() {
    let mut particles: Vec<Particle> = (0..200_000)
        .map(|i| Particle { position: [0.0, f64::from(i)], speed: [1.5, -0.5] })
        .collect();
    let seconds = 0.5;
    for _step in 0..10 {
        flat::par_for_each_chunk_mut(&mut particles, |chunk| {
            for p in chunk {
                p.position[0] += p.speed[0] * seconds;
                p.position[1] += p.speed[1] * seconds;
            }
        });
    }
    println!("particle 100 is at {:?}", particles[100].position);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
particle 100 is at [7.5, 97.5]
```

`par_for_each_chunk_mut` gives the closure a whole chunk, and
`par_for_each_mut` gives it one item at a time. Use the chunk version
when you want to prepare something once for each chunk, or when a loop
over a slice is easier to write.

## Calculate one result for each index

`collect_indexed` calls a closure once for each index. It returns the
results in a `Vec`, in the order of the indexes. This program adds up
each row of a matrix.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/row_sums.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::collect_indexed;

fn main() {
    let (rows, columns) = (500, 2_000);
    let matrix: Vec<u64> = (0..rows * columns).map(|i| (i % 10) as u64).collect();
    let plan = JobPlan::new(0, rows as u32);
    // Each chunk has at least 1 row.
    let sums: Vec<u64> = collect_indexed(&plan, rows, 1, |row| {
        matrix[row * columns..(row + 1) * columns].iter().sum()
    });
    println!("{} rows, the sum of row 0 is {}", sums.len(), sums[0]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
500 rows, the sum of row 0 is 9000
```

The third argument is the smallest number of indexes in a chunk. Use 1
when each index is a lot of work, such as a row, a file or an image. Use
a few hundred when each index is only a few additions. If the chunks are
too small, the workers spend more time taking chunks than running them.

`for_each_indexed` works the same way but returns nothing.

## Combine a slice into one result

`reduce_chunks` calculates one result from a whole slice. The result can
be a number, as in
[Process An Array](Process-An-Array.md#reduce-an-array-to-one-number), or
any other type. In this program it is a table with the number of times
each word occurs.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/word_counts.rs"}
use std::collections::HashMap;

use flynnel::JobPlan;
use flynnel::sched::par_iter::reduce_chunks;

fn main() {
    let lines: Vec<String> = (0..50_000)
        .map(|i| if i % 5 == 0 { "red green".to_string() } else { "green blue".to_string() })
        .collect();
    let plan = JobPlan::new(0, 50_000);
    let counts = reduce_chunks(
        &plan,
        &lines,
        // Makes an empty table.
        HashMap::<String, u64>::new,
        // Adds one chunk of lines to a table.
        |mut counts, chunk| {
            for word in chunk.iter().flat_map(|line| line.split(' ')) {
                *counts.entry(word.to_string()).or_default() += 1;
            }
            counts
        },
        // Combines two tables.
        |mut left, right| {
            for (word, count) in right {
                *left.entry(word).or_default() += count;
            }
            left
        },
    );
    println!("red {}, green {}, blue {}", counts["red"], counts["green"], counts["blue"]);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
red 10000, green 50000, blue 40000
```

Flynnel can split the slice at any place. Your closures must therefore
give the same result for every split. Combining tables A and B, and then
C, must give the same table as combining A with the combination of B and
C.

## Run a list of closures

`cooperative_join_n` runs any number of closures. It returns the results
in the same order as the list.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/report.rs"}
use flynnel::{JobPlan, cooperative_join_n};

fn main() {
    let closures: Vec<Box<dyn FnOnce() -> String + Send>> = vec![
        Box::new(|| format!("sum {}", (1..=100_000u64).sum::<u64>())),
        Box::new(|| format!("even squares {}", (1..=1_000u64).filter(|n| (n * n) % 2 == 0).count())),
        Box::new(|| format!("letters {}", ('a'..='z').count())),
    ];
    let plan = JobPlan::new(0, closures.len() as u32);
    for line in cooperative_join_n(&plan, closures) {
        println!("{line}");
    }
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum 5000050000
even squares 500
letters 26
```

These closures must own the data they use. Move the data into them with
`move`, or share it with an `Arc`.

## When a closure panics

If a closure panics, the call panics too, with the same message. This
happens on the thread that made the call, after the other chunks have
finished.

In the chunk that panicked, the items after the failed one are not done.
Do not use the slice after a panic unless you can check which items are
done. The workers keep running, and you can make another call.

## Where to go next

- [Measure A Parallel Call](Measure-A-Parallel-Call.md): the last
  tutorial.
- [How To Choose A Function](How-To-Choose-A-Function.md): a list of the
  parallel functions and what each one is for.
- [How To Handle Uneven Work](How-To-Handle-Uneven-Work.md): what to do
  when some items take much longer than others.
- [How To Run Blocks On Your Own Threads](How-To-Run-Blocks-On-Your-Own-Threads.md):
  run the built-in operations on threads your program already has.
