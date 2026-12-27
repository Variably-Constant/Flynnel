---
title: How To Pass Arrays Quickly
weight: 4
---

In Rust, Flynnel works directly on your slice, so this guide is for
Python and PowerShell. In these languages, the time of a call also
depends on the array that you pass. Flynnel reads an array of 64-bit
floating-point numbers directly from your program's memory. It has to
copy and convert the numbers of any other array or list first, which can
take longer than the calculation. This guide shows how to avoid copies.

## Use an array of 64-bit floating-point numbers

The built-in operations calculate with 64-bit floating-point numbers. An
array of this type stores its numbers next to each other in memory, and
Flynnel uses them there. It converts an array of another number type in
one step. A Python list and an untyped PowerShell array have a separate
object for each number. Flynnel has to convert these objects one after
the other, which takes the longest.

{{< tabs >}}

{{< tab name="Python" >}}
```python {filename="typed_array.py"}
from array import array

from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
logarithms = kernels.map(numbers, kernels.MapOp.Log2)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="typed_array.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
"the logarithm of 1024 is $($logarithms[1023])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the logarithm of 1024 is 10
```

In Python, `array("d")` makes an array of 64-bit floating-point numbers.
A NumPy array of the type `float64` contains such numbers too. The other
number types of `array` also work, and so do NumPy arrays of the type
`float32` or one of the integer types. Flynnel converts their numbers in
every call.

In PowerShell, `1..1000000` alone makes an untyped array, which can
contain any kind of value. With `[double[]]` in front of the variable,
PowerShell converts it to an array of 64-bit floating-point numbers.
Arrays such as `[int[]]` and `[float[]]` also work, and Flynnel converts
their numbers in every call.

This table shows the time for the sum of 1,000,000 numbers. The times on
this page were measured on an AMD Ryzen 9 7900X with Windows 11.

| Numbers | Python | PowerShell |
|---|---|---|
| An array of 64-bit floating-point numbers | 0.19 ms | 0.26 ms |
| An array of whole numbers | 1.4 ms | 1.6 ms |
| A Python list or an untyped PowerShell array | 6.3 ms | 5.6 ms |

A 64-bit integer above 9,007,199,254,740,992 can be rounded when Flynnel
converts it.

## Convert a list only once

If you use the numbers of a list or of an untyped array in more than one
call, convert it first. The conversion then happens once and not in every
call.

{{< tabs >}}

{{< tab name="Python" >}}
```python {filename="convert_list.py"}
from array import array

from flynnel import kernels

prices = [2.5, 10.0, 7.25, 4.0]
numbers = array("d", prices)
print("sum:", kernels.reduce(numbers, kernels.ReduceOp.Sum).value)
print("highest:", kernels.reduce(numbers, kernels.ReduceOp.Max).value)
```

```text {filename="Output"}
sum: 23.75
highest: 10.0
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="convert_list.ps1"}
Import-Module Flynnel

$prices = 2.5, 10, 7.25, 4
[double[]] $numbers = $prices
"sum: $((Measure-FlynnelReduce -InputObject $numbers -Operation Sum).Value)"
"highest: $((Measure-FlynnelReduce -InputObject $numbers -Operation Max).Value)"
```

```text {filename="Output"}
sum: 23.75
highest: 10
```
{{< /tab >}}

{{< /tabs >}}

In PowerShell, a part of an array is an untyped array again, also when
the whole array has a type. For example, write
`[double[]] $part = $numbers[0..999]` to give the first 1,000 numbers a
type.

## Change the array in place

An operation that returns an array first makes this array as a copy of
your numbers. One thread makes the copy, before the workers start. If you
do not need the old numbers, change your own array. Flynnel then copies
nothing, and your program has one array in memory and not two.

{{< tabs >}}

{{< tab name="Python" >}}
```python {filename="in_place.py"}
from array import array

from flynnel import kernels

numbers = array("d", [4, 9, 16, 25])
kernels.map_into(numbers, kernels.MapOp.Sqrt)
print("square roots:", numbers.tolist())

# Changes only the last two numbers.
kernels.map_into(memoryview(numbers)[2:], kernels.MapOp.Negate)
print("last two negated:", numbers.tolist())
```

```text {filename="Output"}
square roots: [2.0, 3.0, 4.0, 5.0]
last two negated: [2.0, 3.0, -4.0, -5.0]
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="in_place.ps1"}
Import-Module Flynnel

[double[]] $numbers = 4, 9, 16, 25
Update-FlynnelArray -InputObject $numbers -Operation Sqrt
"square roots: $numbers"
```

```text {filename="Output"}
square roots: 2 3 4 5
```
{{< /tab >}}

{{< /tabs >}}

In Python, `map_into`, `zip_into` and `prefix_sum_into` change the array.
A `memoryview` lets you change only a part of it. In PowerShell,
`Update-FlynnelArray` changes the array.

This table shows the time to calculate the absolute values of 1,000,000
numbers:

| Result | Python | PowerShell |
|---|---|---|
| In a new array | 1.3 ms | 1.3 ms |
| In the same array | 0.17 ms | 0.26 ms |

## Do not change an array during a call

This section matters only when several threads of your program use the
same array. Flynnel reads your array while it calculates, so the array
must stay the same until the call returns.

In Python, the other threads of your program wait while Flynnel uses your
array, so they cannot change it. They run while Flynnel calculates in a
new array. For a call
[in the background](How-To-Run-Work-In-The-Background.md), Flynnel copies
your array first, and the other threads run during the calculation.

In PowerShell, a script in another runspace can change the array while a
command reads it. The command then calculates with old and new numbers.
With `-AsJob`, the command copies the array before the job starts, so
your script can change the array during the job.

## In PowerShell, use the parameter and not the pipeline

When you send an array through the pipeline with `|`, PowerShell sends
one element at a time. The command then runs once for each number. Give
the array to the parameter `-InputObject` instead.

{{< tabs >}}

{{< tab name="PowerShell" >}}
```powershell {filename="parameter.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..5
$parameter = Measure-FlynnelReduce -InputObject $numbers -Operation Sum
$pipeline = $numbers | Measure-FlynnelReduce -Operation Sum
"with the parameter: $($parameter.Value)"
"with the pipeline: $($pipeline.Value)"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
with the parameter: 15
with the pipeline: 1 2 3 4 5
```

You can send the result of one Flynnel command straight to the next one,
because Flynnel sends its result as one array:

{{< tabs >}}

{{< tab name="PowerShell" >}}
```powershell {filename="two_commands.ps1"}
Import-Module Flynnel

[double[]] $numbers = 1..5
$sum = Invoke-FlynnelMap -InputObject $numbers -Operation Square |
    Measure-FlynnelReduce -Operation Sum
"the sum of the squares is $($sum.Value)"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the sum of the squares is 55
```

If you save the first result in a variable, use `-InputObject` for the
second command.

## Make a few large calls

Every call needs some time that does not depend on the size of the array.
If you can, put all the numbers in one array and call the function once.

This table shows the time to calculate the logarithms of 1,000,000 numbers:

| Calls | Python | PowerShell |
|---|---|---|
| 1,000 calls with 1,000 numbers each | 6.0 ms | 31 ms |
| One call with 1,000,000 numbers | 1.7 ms | 1.4 ms |

## Use the result as it is

The result of an operation on an array is an `array("d")` in Python and a
`[double[]]` in PowerShell. You can pass it to the next call without
converting it. In Python, `numpy.frombuffer(result)` makes a NumPy array
that uses the same memory, so it copies nothing.
