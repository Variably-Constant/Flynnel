---
title: How To Run Many Small Jobs On An NVIDIA GPU
weight: 22
---

Normally, a program for a graphics card is started again for each piece
of work. Each start takes time. For a small piece of work, the start can
take longer than the work itself.

Flynnel can start one program that stays on the card and waits for jobs.
Your program then sends it a job by writing a few bytes to memory that
the card also reads. This guide shows how to send such jobs, how to keep
data on the card between them, and how to write a job of your own.

It works with NVIDIA cards only. For the cards of other manufacturers,
see [How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md).

## When it helps

This table shows how long one small job takes, from the call until the
results are in the memory of your program. The job adds 1 to 1,000
numbers. The computer had an AMD Ryzen 9 7900X, an NVIDIA RTX 5070 and
Windows 11.

| Way | Time |
|---|---|
| Start a program with wgpu | 160 µs |
| Start a program with CUDA | 20 µs |
| Send a job to the program that stays on the card | 14 µs |

Use it when you have many jobs, each job is short, and each job sends and
returns only a few numbers. You can send up to 4,080 bytes with one job.
For one long calculation over a large array, start a normal program
instead.

## Send a job

This program sends 1,000 numbers to the card. The built-in job
`OP_SUM_U32` adds them and returns the sum.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/sum_job.rs"}
use std::time::Duration;

use flynnel::backend::{as_bytes, as_bytes_mut};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, OP_SUM_U32};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Starts the program that waits on the card.
    let mut card = match GpuPeer::init(GpuPeerConfig::default()) {
        Ok(card) => card,
        Err(error) => {
            println!("no NVIDIA graphics card: {error}");
            return Ok(());
        }
    };

    let numbers: Vec<u32> = (0..1000).collect();
    let job = card.submit(OP_SUM_U32, as_bytes(&numbers))?;

    // Waits until the job has finished, for at most five seconds.
    card.wait(job, Duration::from_secs(5))?;
    let mut sum = [0u64];
    card.read_result(job, as_bytes_mut(&mut sum))?;
    // Frees the place of the job, so that another job can use it.
    card.reap(job)?;

    println!("the sum is {}", sum[0]);
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="sum_job.ps1"}
Import-Module Flynnel

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'no NVIDIA graphics card'
    return
}
# Starts the program that waits on the card.
$null = New-FlynnelGpuPeer
try {
    [uint32[]] $numbers = 0..999
    $job = Submit-FlynnelGpuOp -Op SumU32 -Payload $numbers

    # Waits until the job has finished, and returns the first 8 bytes of its result.
    $done = Wait-FlynnelGpuOp -Ticket $job -ResultBytes 8
    "the sum is $([BitConverter]::ToUInt64($done.Result, 0))"
} finally {
    $null = Remove-FlynnelGpuPeer
}
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an NVIDIA graphics card, both programs print:

```text
the sum is 499500
```

The sum is a 64-bit number, so its size is 8 bytes.

## Send several jobs at the same time

You do not have to wait for one job before you send the next one. The
card has four lanes. A lane is a row of places for jobs, and the card
works on all lanes at the same time. Flynnel puts each new job on the
next lane that has a free place.

Take the results in the order in which you sent the jobs. On one lane,
the place of a job can only be freed after the places of all earlier
jobs.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/eight_jobs.rs"}
use std::time::Duration;

use flynnel::backend::{as_bytes, as_bytes_mut};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig, OP_SUM_U32};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut card = match GpuPeer::init(GpuPeerConfig::default()) {
        Ok(card) => card,
        Err(error) => {
            println!("no NVIDIA graphics card: {error}");
            return Ok(());
        }
    };

    // Sends eight jobs without waiting.
    let mut jobs = Vec::new();
    for part in 0..8u32 {
        let numbers: Vec<u32> = (part * 100..(part + 1) * 100).collect();
        jobs.push(card.submit(OP_SUM_U32, as_bytes(&numbers))?);
    }

    // Takes the results in the same order.
    let mut total = 0;
    for job in jobs {
        card.wait(job, Duration::from_secs(5))?;
        let mut sum = [0u64];
        card.read_result(job, as_bytes_mut(&mut sum))?;
        card.reap(job)?;
        total += sum[0];
    }
    println!("the sum of all parts is {total}");
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="eight_jobs.ps1"}
Import-Module Flynnel

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'no NVIDIA graphics card'
    return
}
$null = New-FlynnelGpuPeer
try {
    # Sends eight jobs without waiting.
    $jobs = foreach ($part in 0..7) {
        [uint32[]] $numbers = ($part * 100)..($part * 100 + 99)
        Submit-FlynnelGpuOp -Op SumU32 -Payload $numbers
    }

    # Takes the results in the same order.
    $total = 0
    foreach ($job in $jobs) {
        $done = Wait-FlynnelGpuOp -Ticket $job -ResultBytes 8
        $total += [BitConverter]::ToUInt64($done.Result, 0)
    }
    "the sum of all parts is $total"
} finally {
    $null = Remove-FlynnelGpuPeer
}
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an NVIDIA graphics card, both programs print:

```text
the sum of all parts is 319600
```

## Write your own job and keep data on the card

The built-in jobs are examples. For real work you write your own job in
CUDA C. Flynnel compiles it together with the program that waits on the
card. This needs the CUDA toolkit from NVIDIA on the computer.

The job below searches a table. The table is copied to the card once and
stays there. Each job sends one number and returns the position of the
closest number in the table.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/search_job.rs"}
use std::time::Duration;

use flynnel::backend::{as_bytes, as_bytes_mut};
use flynnel::gpu_peer::{GpuPeer, GpuPeerConfig};

/// The number of the job that JOBS defines. Your own jobs start at 100.
const SEARCH: u32 = 100;

/// The jobs, in CUDA C.
const JOBS: &str = r#"
__shared__ float best[1024];
__shared__ unsigned best_at[1024];

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    if (op != 100u) return 1u;
    const float* table = (const float*)block;
    unsigned length = count / 4u;
    float wanted = *(volatile float*)payload;

    // Each thread looks at its own part of the table.
    float smallest = 3.4e38f;
    unsigned at = 0u;
    for (unsigned i = threadIdx.x; i < length; i += blockDim.x) {
        float distance = fabsf(table[i] - wanted);
        if (distance < smallest) { smallest = distance; at = i; }
    }
    best[threadIdx.x] = smallest;
    best_at[threadIdx.x] = at;
    __syncthreads();

    // The first thread compares what the threads found.
    if (threadIdx.x == 0u) {
        for (unsigned t = 1u; t < blockDim.x; ++t) {
            if (best[t] < smallest) { smallest = best[t]; at = best_at[t]; }
        }
        *(volatile unsigned*)(payload + 4) = at;
    }
    return 0u;
}
"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = GpuPeerConfig {
        user_ops_cuda: Some(JOBS.to_string()),
        ..GpuPeerConfig::default()
    };
    let mut card = match GpuPeer::init(config) {
        Ok(card) => card,
        Err(error) => {
            println!("no NVIDIA graphics card, or no CUDA toolkit: {error}");
            return Ok(());
        }
    };

    // Copies the table to the card, where it stays.
    let table: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.5).collect();
    let on_card = card.pin_bulk(as_bytes(&table))?;

    for wanted in [3.6f32, 1234.4, 4000.0] {
        let job = card.submit_user(SEARCH, Some(&on_card), as_bytes(&[wanted]))?;
        card.wait(job, Duration::from_secs(5))?;
        // Two numbers that Flynnel uses, the number that was sent, and the position.
        let mut result = [0u32; 4];
        card.read_result(job, as_bytes_mut(&mut result))?;
        card.reap(job)?;
        let position = result[3] as usize;
        println!("{wanted} is closest to {} at position {position}", table[position]);
    }

    card.unpin(on_card)?;
    Ok(())
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="search_job.ps1"}
Import-Module Flynnel

# The jobs, in CUDA C. Your own jobs start at number 100.
$jobs = @'
__shared__ float best[1024];
__shared__ unsigned best_at[1024];

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    if (op != 100u) return 1u;
    const float* table = (const float*)block;
    unsigned length = count / 4u;
    float wanted = *(volatile float*)payload;

    // Each thread looks at its own part of the table.
    float smallest = 3.4e38f;
    unsigned at = 0u;
    for (unsigned i = threadIdx.x; i < length; i += blockDim.x) {
        float distance = fabsf(table[i] - wanted);
        if (distance < smallest) { smallest = distance; at = i; }
    }
    best[threadIdx.x] = smallest;
    best_at[threadIdx.x] = at;
    __syncthreads();

    // The first thread compares what the threads found.
    if (threadIdx.x == 0u) {
        for (unsigned t = 1u; t < blockDim.x; ++t) {
            if (best[t] < smallest) { smallest = best[t]; at = best_at[t]; }
        }
        *(volatile unsigned*)(payload + 4) = at;
    }
    return 0u;
}
'@

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'no NVIDIA graphics card'
    return
}
try {
    $null = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -UserOpsCuda $jobs)
} catch {
    "the jobs were not compiled: $_"
    return
}
try {
    # Copies the table to the card, where it stays.
    [float[]] $table = foreach ($i in 0..9999) { $i * 0.5 }
    $onCard = New-FlynnelGpuResident -Data $table

    foreach ($wanted in 3.6, 1234.4, 4000) {
        $job = Submit-FlynnelGpuOp -UserOp 100 -Resident $onCard -Payload ([float[]] $wanted)
        $done = Wait-FlynnelGpuOp -Ticket $job -ResultBytes 16
        # The position comes after two numbers that Flynnel uses and the number that was sent.
        $position = [BitConverter]::ToUInt32($done.Result, 12)
        "$wanted is closest to $($table[$position]) at position $position"
    }
} finally {
    $null = Remove-FlynnelGpuPeer
}
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an NVIDIA graphics card and the CUDA toolkit, both
programs print:

```text
3.6 is closest to 3.5 at position 7
1234.4 is closest to 1234.5 at position 2469
4000 is closest to 4000 at position 8000
```

### How the job works

| Part | Meaning |
|---|---|
| `op` | The number of the job. One function can define several jobs. Return 1 for a number that it does not define. |
| `block` and `count` | The address and the size in bytes of the data on the card. |
| `payload` | The bytes that you sent. The job writes its result to the same place. |
| `threadIdx.x` and `blockDim.x` | The number of this thread, and how many threads work on the job together. |
| `__syncthreads()` | Waits until all threads of the job are at this line. |

The result starts with 8 bytes that Flynnel uses. The byte that the job
writes at `payload + 4` is therefore byte 12 of the result.

All threads must call `__syncthreads()` equally often. If some threads
return early, the other threads wait for them, and the job does not
finish.

If a computer has no CUDA toolkit, compile the job to PTX on another
computer and use `user_ops_ptx` in Rust or `-UserOpsPtx` in PowerShell.
[User ops as PTX](GPU-Peer-Reference.md#user-ops-as-ptx) shows the
commands.

## Related pages

- [How To Calculate With Matrices](How-To-Calculate-With-Matrices.md)
  uses the same program on the card for matrix calculations.
- [GPU Peer Reference](GPU-Peer-Reference.md) describes every function
  and every setting.
