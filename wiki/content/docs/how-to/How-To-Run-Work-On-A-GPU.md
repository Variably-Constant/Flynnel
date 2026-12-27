---
title: How To Run Work On A GPU
weight: 19
---

A graphics card (GPU) can run the same short program for thousands of
numbers at the same time. This guide shows how to write such a program
and start it from Rust or PowerShell. It works with the cards of all
manufacturers, because Flynnel uses the library wgpu for it.

[How To Check What A Computer Has](How-To-Check-What-A-Computer-Has.md)
shows how to find out whether there is a graphics card.

## When a graphics card helps

A graphics card has its own memory. The numbers must be copied to the
card, and the results must be copied back. A card is therefore faster
only when the calculation for each number is long.

This table shows the times of the same calculation on the workers and on a
card. Each step is one multiplication, one addition and two bit
operations. The times of the card include both copies. The computer had
an AMD Ryzen 9 7900X, an NVIDIA RTX 5070 and Windows 11.

| Numbers | Steps for each number | Workers | Card |
|---|---|---|---|
| 10,000 | 1 | 0.015 ms | 0.27 ms |
| 10,000 | 100 | 0.09 ms | 0.25 ms |
| 10,000 | 10,000 | 5.5 ms | 0.39 ms |
| 1,000,000 | 1 | 0.14 ms | 1.1 ms |
| 1,000,000 | 100 | 6.1 ms | 1.1 ms |

If the workers are fast enough for your job, use them. The program is
then simpler, and it runs on every computer.

## Write and run a program

The program for the card is written in the language WGSL. This one
squares one million numbers.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/squares_on_gpu.rs"}
use flynnel::backend::wgpu::{WgpuBackend, adapters};
use flynnel::backend::{DispatchBackend, KernelArg};

/// The program for the graphics card.
const PROGRAM: &str = "
@group(0) @binding(0) var<storage, read_write> numbers: array<f32>;

@compute @workgroup_size(64)
fn squares(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) {
        numbers[id.x] = numbers[id.x] * numbers[id.x];
    }
}
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if adapters()?.is_empty() {
        println!("this computer has no graphics card that Flynnel can use");
        return Ok(());
    }
    // Opens the first graphics card.
    let card = WgpuBackend::open(0)?;

    // Copies the numbers to the memory of the card.
    let mut numbers: Vec<f32> = (0..1_000_000).map(|i| i as f32).collect();
    let memory = card.upload(&numbers)?;

    // Compiles the program and runs it once for each number.
    let squares = card.register_kernel("squares", PROGRAM.as_bytes())?;
    card.dispatch_kernel_sync(squares, 1_000_000, &[KernelArg::Buffer(&memory)])?;

    // Copies the results back.
    card.copy_out(&memory, &mut numbers)?;
    println!("the square of 1000 is {}", numbers[1000]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="squares_on_gpu.ps1"}
Import-Module Flynnel

# The program for the graphics card.
$program = @'
@group(0) @binding(0) var<storage, read_write> numbers: array<f32>;

@compute @workgroup_size(64)
fn squares(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < arrayLength(&numbers)) {
        numbers[id.x] = numbers[id.x] * numbers[id.x];
    }
}
'@

if (-not (Get-FlynnelWgpuAdapter)) {
    'this computer has no graphics card that Flynnel can use'
    return
}
# Opens the first graphics card.
$card = New-FlynnelWgpuDevice -DeviceId 0

# Copies the numbers to the memory of the card.
[float[]] $numbers = 0..999999
$memory = New-FlynnelWgpuBuffer -Device $card -Data $numbers

# Compiles the program and runs it once for each number.
$squares = New-FlynnelWgpuKernel -Device $card -Name squares -Wgsl $program
$null = Invoke-FlynnelWgpuKernel -Kernel $squares -Binding @{ numbers = $memory } -Invocations 1000000

# Copies the results back.
$results = Read-FlynnelWgpuBuffer -Buffer $memory -As Single
"the square of 1000 is $($results[1000])"
```
{{< /tab >}}

{{< /tabs >}}

On a computer with a graphics card, both programs print:

```text
the square of 1000 is 1000000
```

## How the program for the card works

| Part | Meaning |
|---|---|
| `var<storage, read_write> numbers: array<f32>` | The memory on the card that the program reads and changes. `f32` is a 32-bit floating-point number. |
| `@workgroup_size(64)` | The card runs the program for groups of 64 numbers. |
| `id.x` | The position of the number that this run works on. |
| `if (id.x < arrayLength(&numbers))` | Protects the end of the array. The number of runs is rounded up to full groups, so the last group can go past the end. |

A card runs at most 65,535 groups in one launch. With groups of 64, that
is 4,194,240 numbers. A launch with more numbers returns an error. For a
longer array, use `@workgroup_size(256)`, which is enough for 16,776,960
numbers, or launch the program once for each part of the array.

WGSL has 32-bit numbers. It has no 64-bit floating-point numbers. The
[WGSL specification](https://www.w3.org/TR/WGSL/) describes the whole
language.

## Make it faster

- Keep the data in the memory of the card when several programs use it
  one after the other. Copy only the final result back.
- Compile a program once and run it many times.
- Start with a large array. Starting a program on the card takes some
  time, and this time is the same for a small array.

In Rust, `dispatch_kernel` starts a program and does not wait for it. A
later `read` waits until the program has finished. In PowerShell,
`-NoWait` does the same.

## Other kinds of programs

- If you have a program for NVIDIA cards, see
  [How To Run CUDA Programs](How-To-Run-CUDA-Programs.md).
- To calculate on a Google TPU, or to use a calculation that is written
  with JAX, see [How To Run JAX Functions](How-To-Run-JAX-Functions.md).
- To use the processor and the card together, see
  [How To Split Work Between CPU And GPU](How-To-Split-Work-Between-CPU-And-GPU.md).
- [Backend System](Backend-System.md) describes every function.
