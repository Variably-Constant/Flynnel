---
title: Flynnel Wiki
toc: false
---

<p align="center">
  <img src="flynnel-logo.png" alt="Flynnel logo" width="200" />
</p>

Flynnel runs one job on all the processors of your computer at the same
time. You can use it from Rust, Python, PowerShell and C. It has ready-made
operations for arrays, files and text. In Rust, it also runs your own
closures. In Python and PowerShell, it runs functions that you write in
another language and compile to WebAssembly.

This program calculates the square root of a million numbers:

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/roots.rs"}
use flynnel::flat;

fn main() {
    let mut numbers: Vec<f64> = (0..1_000_000).map(f64::from).collect();
    flat::par_for_each_mut(&mut numbers, |n| *n = n.sqrt());
    println!("the square root of 144 is {}", numbers[144]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="roots.py"}
from array import array

from flynnel import kernels

numbers = array("d", range(1_000_000))
roots = kernels.map(numbers, kernels.MapOp.Sqrt)
print(f"the square root of 144 is {roots[144]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="roots.ps1"}
Import-Module Flynnel

[double[]] $numbers = 0..999999
$roots = Invoke-FlynnelMap -InputObject $numbers -Operation Sqrt
"the square root of 144 is $($roots[144])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
the square root of 144 is 12
```

[Getting Started](Getting-Started.md) shows how to install Flynnel and run
this kind of program.

## Find what you need

{{< cards >}}
  {{< card link="docs/tutorials/" title="Tutorials" subtitle="Learn Flynnel step by step. Each page builds small programs and explains every new part." icon="academic-cap" >}}
  {{< card link="docs/how-to/" title="How-To Guides" subtitle="Do one particular task, such as reading many files or using a graphics card." icon="cog" >}}
  {{< card link="docs/explanation/" title="Explanation" subtitle="Understand what Flynnel does during a call, and why." icon="book-open" >}}
  {{< card link="docs/reference/" title="Reference" subtitle="Look up a function, a command, a type or a setting." icon="document-text" >}}
{{< /cards >}}

## Common tasks

| What you want to do | Page |
|---|---|
| Calculate with an array | [Process An Array](Process-An-Array.md) |
| Search or check many files | [Search And Check Files](Search-And-Check-Files.md) |
| Count, find or change text | [Work With Text](Work-With-Text.md) |
| Run your own code | [Run Your Own Code In Parallel](Run-Your-Own-Code-In-Parallel.md) |
| Run your own function on all processors from Python or PowerShell | [How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md) |
| Find the right function | [How To Choose A Function](How-To-Choose-A-Function.md) |
| Make a slow call faster | [How To Find Out Why A Call Is Slow](How-To-Find-Out-Why-A-Call-Is-Slow.md) |
| Use a graphics card | [How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md) |

## What Flynnel does not do

- It does not run async code. For programs that wait for many network
  connections, use an async library.
  [Flynnel And Other Libraries](Comparison-To-Other-Schedulers.md#tokio)
  shows how to use both together.
- It does not run your Python functions or PowerShell script blocks on
  several processors. In these languages, you use the operations that
  Flynnel has, or
  [functions that you compile to WebAssembly](How-To-Run-WebAssembly-Functions.md).
- It does not send work to other computers.
- It does not translate Rust code into a program for a graphics card. You
  write that program in the language of the card.

## License

Flynnel has the MIT license. The text is in the file
[LICENSE](https://github.com/Variably-Constant/Flynnel/blob/main/LICENSE)
of the repository.
