---
title: How To Run CUDA Programs
weight: 21
aliases:
  - /docs/how-to/Reference-Backends-CUDA-And-TPU/
---

CUDA is NVIDIA's language for programs that run on its graphics cards.
With Flynnel, your Rust or PowerShell program copies numbers to the card,
runs a CUDA program there and copies the results back.

This guide needs an NVIDIA graphics card and its driver. If you want one
program that runs on the graphics cards of all manufacturers, use
[How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md) instead.

## Write the program

This program adds 1 to each number. Many threads on the card run it at
the same time, and each thread works on one number:

```cpp
extern "C" __global__ void add_one(unsigned *data, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] += 1;
}
```

Translate it to PTX with NVIDIA's compiler `nvcc`, which is part of the
CUDA toolkit:

```sh
nvcc --ptx add_one.cu -o add_one.ptx
```

PTX is a text. The driver translates it for the card when your program
starts, so the computer that runs your program needs only the driver.

If the computer has the CUDA toolkit, PowerShell can also translate the
CUDA program itself. Give its text to `New-FlynnelGpuWideKernel -Cuda`.

## Run the program

The two programs here contain the PTX text, so that you can run them at
once. In your own program, read the file with
`include_str!("add_one.ptx")` in Rust, or with
`Get-Content -Raw add_one.ptx` in PowerShell.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/cuda.rs"}
use flynnel::backend::cuda::CudaBackend;
use flynnel::{DispatchBackend, KernelArg};

/// Adds 1 to each number, as PTX.
const ADD_ONE: &str = "
.version 7.0
.target sm_70
.address_size 64

.visible .entry add_one(.param .u64 data, .param .u32 n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [data];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];
    add.u32 %r7, %r6, 1;
    st.global.u32 [%rd4], %r7;
DONE:
    ret;
}
";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let card = match CudaBackend::new() {
        Ok(card) => card,
        Err(error) => {
            println!("no NVIDIA graphics card: {error}");
            return Ok(());
        }
    };
    let add_one = card.register_ptx("add_one", ADD_ONE)?;

    // Copies the numbers to the card, runs the program, and copies them back.
    let mut numbers: Vec<u32> = (0..1000).collect();
    let memory = card.upload(&numbers)?;
    card.dispatch_kernel(add_one, 1000, &[memory.arg(), KernelArg::U32(1000)])?;
    card.copy_out(&memory, &mut numbers)?;
    println!("first: {}, last: {}", numbers[0], numbers[999]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="cuda.ps1"}
Import-Module Flynnel

# Adds 1 to each number, as PTX.
$addOne = @'
.version 7.0
.target sm_70
.address_size 64

.visible .entry add_one(.param .u64 data, .param .u32 n)
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<5>;

    ld.param.u64 %rd1, [data];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r5, 4;
    add.s64 %rd4, %rd2, %rd3;
    ld.global.u32 %r6, [%rd4];
    add.u32 %r7, %r6, 1;
    st.global.u32 [%rd4], %r7;
DONE:
    ret;
}
'@

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'no NVIDIA graphics card'
    return
}
# Prepares the card for the commands below.
$null = New-FlynnelGpuPeer
try {
    $kernel = New-FlynnelGpuWideKernel -Entry add_one -Ptx $addOne

    # Copies the numbers to the card, runs the program, and copies them back.
    [uint32[]] $numbers = 0..999
    $memory = New-FlynnelGpuResident -Data $numbers
    $null = Invoke-FlynnelGpuWideKernel -Kernel $kernel -Buffer $memory -Scalar 1000 -BlockThreads 256
    $results = Read-FlynnelGpuResident $memory -As UInt32
    "first: $($results[0]), last: $($results[999])"
} finally {
    $null = Remove-FlynnelGpuPeer
}
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an NVIDIA graphics card, both programs print:

```text
first: 1, last: 1000
```

- The first argument of the CUDA program is the address of the numbers on
  the card. The second is how many numbers there are. Flynnel cannot check
  whether the arguments match the program.
- In PowerShell, `-Buffer` gives the addresses and `-Scalar` gives the
  numbers, in this order. The CUDA program must take its arguments in the
  same order.
- The line `.target sm_70` names the oldest cards that can run the
  program. `sm_70` includes the GTX 16 series, the RTX 20 series and all
  later cards.

## See also

- [CUDA, TPU And WebAssembly Backends](Device-Backends-Reference.md#cudabackend)
  lists every function, and has a program that uses two queues of the
  card at the same time.
- [How To Run Many Small Jobs On An NVIDIA GPU](How-To-Run-Many-Small-Jobs-On-An-NVIDIA-GPU.md)
  keeps one program running on the card, which makes small jobs faster.
