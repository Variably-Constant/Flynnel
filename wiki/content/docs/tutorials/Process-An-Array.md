---
title: Process An Array
weight: 2
---

In this tutorial you work with an array of one million temperature
readings. You convert the readings, compare two arrays, calculate the
mean and the highest reading, count the readings in groups, and sort
them. Each step is one call to Flynnel.

Every program makes its own readings, so you can run the programs in any
order. The readings start at 15.00 degrees Celsius, go up in steps of
0.25 to 34.75, and then start again at 15.00.

## Change every element

To convert Celsius to Fahrenheit, you multiply by 1.8 and add 32. In
Rust, you write both steps in one closure. In Python and PowerShell, you
use two built-in operations: `Scale` multiplies every element by a
number, and `Offset` adds a number to every element.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/convert.rs"}
use flynnel::flat;

fn main() {
    let mut readings: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    flat::par_for_each_mut(&mut readings, |r| *r = *r * 1.8 + 32.0);
    println!("lowest {:.2} F, highest {:.2} F", readings[0], readings[79]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="convert.py"}
from array import array

from flynnel import kernels

readings = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
scaled = kernels.map(readings, kernels.MapOp.Scale, factor=1.8)
fahrenheit = kernels.map(scaled, kernels.MapOp.Offset, addend=32)
print(f"lowest {fahrenheit[0]:.2f} F, highest {fahrenheit[79]:.2f} F")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="convert.ps1"}
Import-Module Flynnel

[double[]] $readings = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
$scaled = Invoke-FlynnelMap -InputObject $readings -Operation Scale -Factor 1.8
$fahrenheit = Invoke-FlynnelMap -InputObject $scaled -Operation Offset -Addend 32
'lowest {0:F2} F, highest {1:F2} F' -f $fahrenheit[0], $fahrenheit[79]
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
lowest 59.00 F, highest 94.55 F
```

The result has one element for each element of the input, in the same
order. These are the built-in operations for one array:

| Operation | Result for each element x |
|---|---|
| `Square` | x multiplied by x. |
| `Abs` | The absolute value of x, which is x without its sign. |
| `Negate` | x with the opposite sign. |
| `Reciprocal` | 1 divided by x. The result for 0 is infinity. |
| `Sqrt` | The square root of x. The result for a negative number is NaN. |
| `Log`, `Log2` | The natural logarithm or the base-2 logarithm. The result is NaN for a negative number and minus infinity for 0. |
| `Exp` | The number e raised to the power x. |
| `Round` | The nearest whole number. 2.5 becomes 3, and -2.5 becomes -3. |
| `Floor`, `Ceiling` | x rounded down, or x rounded up, to a whole number. |
| `Clamp` | x, but never less than `min` and never more than `max`. You must give both. |
| `Scale` | x multiplied by `factor`. |
| `Offset` | x plus `addend`. |

In PowerShell, these extra values are the parameters `-Min`, `-Max`,
`-Factor` and `-Addend`.

## Combine two arrays

Suppose you have two sensors, one indoors and one outdoors, that take a
reading at the same times. This program subtracts each outdoor reading
from the indoor reading taken at the same time.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/difference.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::for_each_chunk_triple;

fn main() {
    let outdoor: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    let indoor = vec![21.5f64; outdoor.len()];
    let mut difference = vec![0.0f64; outdoor.len()];
    // 0 means that each item is a plain number. 1_000_000 is the number of items.
    let plan = JobPlan::new(0, 1_000_000);
    for_each_chunk_triple(&plan, &mut difference, &indoor, &outdoor, |out, a, b| {
        for ((out, a), b) in out.iter_mut().zip(a).zip(b) {
            *out = a - b;
        }
    });
    println!("reading 0: {:.2}", difference[0]);
    println!("reading 79: {:.2}", difference[79]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="difference.py"}
from array import array

from flynnel import kernels

outdoor = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
indoor = array("d", [21.5]) * len(outdoor)
difference = kernels.zip(indoor, outdoor, kernels.ZipOp.Subtract)
print(f"reading 0: {difference[0]:.2f}")
print(f"reading 79: {difference[79]:.2f}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="difference.ps1"}
Import-Module Flynnel

[double[]] $outdoor = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
[double[]] $indoor = @(21.5) * $outdoor.Length
$difference = Invoke-FlynnelZip -Left $indoor -Right $outdoor -Operation Subtract
'reading 0: {0:F2}' -f $difference[0]
'reading 79: {0:F2}' -f $difference[79]
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
reading 0: 6.50
reading 79: -13.25
```

Both arrays must have the same length. The built-in operations for two
arrays are `Add`, `Subtract`, `Multiply`, `Divide`, `Min` and `Max`.

Most Rust functions need a [`JobPlan`](JobPlan-Reference.md), which
describes how much work there is. In Python and PowerShell, Flynnel makes
the plan from the length of the array.
[Understand Plans](Understand-Plans.md) explains plans and shows how to
write your own.

## Reduce an array to one number

To reduce an array means to calculate one number from all its elements,
such as the mean. Each worker calculates a result for its own part of the
array, and Flynnel combines these results into one. This program
calculates the mean, the highest reading, and the number of readings of
30 degrees or more.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/summary.rs"}
use flynnel::JobPlan;
use flynnel::sched::par_iter::reduce_chunks;

/// The result for one part of the readings.
struct Summary {
    sum: f64,
    highest: f64,
    hot: u64,
}

fn main() {
    let readings: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let summary = reduce_chunks(
        &plan,
        &readings,
        // The starting value for each part.
        || Summary { sum: 0.0, highest: f64::NEG_INFINITY, hot: 0 },
        // Adds one chunk of readings to a part's result.
        |mut part, chunk| {
            for &r in chunk {
                part.sum += r;
                part.highest = part.highest.max(r);
                part.hot += u64::from(r >= 30.0);
            }
            part
        },
        // Combines the results of two parts.
        |a, b| Summary { sum: a.sum + b.sum, highest: a.highest.max(b.highest), hot: a.hot + b.hot },
    );
    println!("mean {:.3}", summary.sum / readings.len() as f64);
    println!("highest {:.2}", summary.highest);
    println!("30 or more: {}", summary.hot);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="summary.py"}
from array import array

from flynnel import kernels
from flynnel.kernels import ReduceOp

readings = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
mean = kernels.reduce(readings, ReduceOp.Mean).value
highest = kernels.reduce(readings, ReduceOp.Max).value
hot = kernels.reduce(readings, ReduceOp.CountMatching, min=30, max=100).value
print(f"mean {mean:.3f}")
print(f"highest {highest:.2f}")
print(f"30 or more: {hot:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="summary.ps1"}
Import-Module Flynnel

[double[]] $readings = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
$mean = (Measure-FlynnelReduce -InputObject $readings -Operation Mean).Value
$highest = (Measure-FlynnelReduce -InputObject $readings -Operation Max).Value
$hot = (Measure-FlynnelReduce -InputObject $readings -Operation CountMatching -Min 30 -Max 100).Value
'mean {0:F3}' -f $mean
'highest {0:F2}' -f $highest
"30 or more: $hot"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
mean 24.875
highest 34.75
30 or more: 250000
```

The built-in reductions are `Sum`, `Min`, `Max`, `Mean`, `Variance`,
`Product` and `CountMatching`. `Variance` is the variance of the whole
array, not an estimate from a sample. `CountMatching` counts the elements
that are at least `min` and at most `max`.

For an empty array, the sum is 0, the product is 1 and the count is 0.
The other reductions have no result for an empty array. The value is then
`None` in Rust and Python, and `$null` in PowerShell.

## Make a histogram

A histogram divides a range into equal parts, called bins, and counts the
values in each bin. This program divides the range from 15 to 35 degrees
into four bins of 5 degrees each.

In Rust, the built-in operations are functions in `flynnel::kernels`.
Each function returns a job, which is the work split into numbered
blocks. You give the job to `run_job`, which runs the blocks on Flynnel's
workers and returns the result. `run_job` also takes a plan and the
number of elements in the array.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/bins.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let readings: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let job = kernels::histogram(&readings, 4, Some(15.0), Some(35.0))?;
    let histogram = run_job(&plan, readings.len(), job)?.expect("a histogram of a million readings");
    for bin in histogram.bins() {
        println!("{} to {}: {}", bin.low, bin.high, bin.count);
    }
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="bins.py"}
from array import array

from flynnel import kernels

readings = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
histogram = kernels.histogram(readings, 4, min=15, max=35)
for b in histogram.bins():
    print(f"{b.low:g} to {b.high:g}: {b.count}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="bins.ps1"}
Import-Module Flynnel

[double[]] $readings = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
Get-FlynnelHistogram -InputObject $readings -Bins 4 -Min 15 -Max 35 |
    ForEach-Object { "$($_.Low) to $($_.High): $($_.Count)" }
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
15 to 20: 250000
20 to 25: 250000
25 to 30: 250000
30 to 35: 250000
```

A value that is exactly between two bins is counted in the higher bin.
The last bin also includes the value at its upper end. If you do not give
a range, Flynnel uses the lowest and the highest value in the array. An
empty array has no histogram.

## Calculate a running total

A running total is the sum of all the values up to and including the
current one. It is also called a prefix sum. In this program each value
is the length of one step, 0.75 meters. The running total after each step
is the distance walked.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/distance.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let mut distance = vec![0.75f64; 1_000_000];
    let plan = JobPlan::new(0, 1_000_000);
    // Replaces each step with the distance walked so far.
    run_job(&plan, distance.len(), kernels::prefix_sum(&mut distance))?;
    println!("after 1000 steps: {} m", distance[999]);
    println!("after 1000000 steps: {} m", distance[999_999]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="distance.py"}
from array import array

from flynnel import kernels

steps = array("d", [0.75]) * 1_000_000
distance = kernels.prefix_sum(steps)
print(f"after 1000 steps: {distance[999]:.0f} m")
print(f"after 1000000 steps: {distance[999_999]:.0f} m")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="distance.ps1"}
Import-Module Flynnel

[double[]] $steps = @(0.75) * 1000000
$distance = Get-FlynnelPrefixSum -InputObject $steps
"after 1000 steps: $($distance[999]) m"
"after 1000000 steps: $($distance[999999]) m"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
after 1000 steps: 750 m
after 1000000 steps: 750000 m
```

Each total needs all the values before it, but the work can still be
split. First, the workers add up each block of the array. Flynnel then
adds these sums in order, which gives the total at the start of every
block. With these totals, the workers can write the running totals of all
the blocks at the same time.

## Sort an array

This program sorts the readings from lowest to highest. The middle
element of a sorted array is the median.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/median.rs"}
use flynnel::kernels::{self, Refusal};
use flynnel::{JobPlan, run_job};

fn main() -> Result<(), Refusal> {
    let readings: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    let plan = JobPlan::new(0, 1_000_000);
    let sorted = run_job(&plan, readings.len(), kernels::sort(&readings, false))?;
    println!("lowest {:.2}, median {:.2}, highest {:.2}", sorted[0], sorted[500_000], sorted[999_999]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="median.py"}
from array import array

from flynnel import kernels

readings = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
ordered = kernels.sort(readings)
print(f"lowest {ordered[0]:.2f}, median {ordered[500_000]:.2f}, highest {ordered[-1]:.2f}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="median.ps1"}
Import-Module Flynnel

[double[]] $readings = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
$sorted = Invoke-FlynnelSort -InputObject $readings
'lowest {0:F2}, median {1:F2}, highest {2:F2}' -f $sorted[0], $sorted[500000], $sorted[-1]
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
lowest 15.00, median 25.00, highest 34.75
```

Flynnel divides the numbers into ranges, for example from 15 to 17 and
from 17 to 19. The workers first move the numbers of each range together.
They then sort the ranges, and each worker takes different ones. The call
returns a new array and does not change the input.

To sort from highest to lowest, pass `true` in Rust, `descending=True` in
Python or `-Descending` in PowerShell. NaN counts as higher than every
number.

## Change an array in place

Some of the calls above return a new array and leave the input as it was.
If you do not need the old values, you can change the input array
instead. This is faster, because Flynnel does not have to make a second
array. In this program the sensor measured 5 degrees too high, so the
program subtracts 5 from every reading.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/correct.rs"}
use flynnel::flat;

fn main() {
    let mut readings: Vec<f64> = (0..1_000_000u32).map(|i| 15.0 + f64::from(i % 80) / 4.0).collect();
    flat::par_for_each_mut(&mut readings, |r| *r -= 5.0);
    println!("first reading: {:.2}", readings[0]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="correct.py"}
from array import array

from flynnel import kernels

readings = array("d", (15 + (i % 80) / 4 for i in range(1_000_000)))
kernels.map_into(readings, kernels.MapOp.Offset, addend=-5)
print(f"first reading: {readings[0]:.2f}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="correct.ps1"}
Import-Module Flynnel

[double[]] $readings = foreach ($i in 0..999999) { 15 + ($i % 80) / 4 }
Update-FlynnelArray -InputObject $readings -Operation Offset -Addend -5
'first reading: {0:F2}' -f $readings[0]
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
first reading: 10.00
```

In Python, the array must contain 64-bit floating-point numbers and you
must be able to write to it. An `array("d")` and a NumPy `float64` array
both work. A list does not. In PowerShell, the array must be a
`[double[]]`.

## How the work is split

| Call | What each worker does | How the results are combined |
|---|---|---|
| Change every element, combine two arrays | Writes the results for its own part of the array. | The parts are already in the right place. |
| Reduce | Calculates a result for its own part. | Flynnel combines the results from first to last. |
| Histogram | Counts the values in its own part. | Flynnel adds the counts for each bin. |
| Running total | Adds up its own part, and then writes the totals. | Each part starts from the total of the parts before it. |
| Sort | Sorts some of the ranges of values. | The ranges are already in the right order. |

## Why you always get the same result

When you add floating-point numbers in a different order, the last digits
of the sum can change. The built-in operations always add in the same
order. They split the array into blocks, and the size of the blocks
depends only on the length of the array. They then combine the results of
the blocks from first to last. The number of workers makes no difference,
so you get exactly the same result on every computer.

`reduce_chunks` in Rust works differently. It can split the slice in a
different way each time, so the last digits of a floating-point sum can
change from one call to the next. The readings in this tutorial are
multiples of 0.25, which a computer stores exactly, so the mean above is
always 24.875. If you need the same digits every time, use
`kernels::reduce` with `run_job`.

## Where to go next

- [Search And Check Files](Search-And-Check-Files.md): the next tutorial.
- [How To Pass Arrays Quickly](How-To-Pass-Arrays-Quickly.md): the
  fastest kinds of array to use in Python and PowerShell.
- [How To Choose A Function](How-To-Choose-A-Function.md): a list of the
  parallel functions and what each one is for.
