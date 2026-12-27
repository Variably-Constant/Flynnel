---
title: How To Check What A Computer Has
weight: 12
---

This guide shows how a program can find out how many processors a computer
has, and whether there is a graphics card (GPU) that Flynnel can use.

## Processors and memory

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/processors.rs"}
use flynnel::cpu_info::cpu_info;
use flynnel::numa_topology::numa_topology;

fn main() {
    let cpu = cpu_info();
    println!("logical processors: {}", cpu.logical_threads);
    println!("physical cores: {}", cpu.physical_cores);
    println!("memory nodes: {}", numa_topology().num_nodes);
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="processors.ps1"}
Import-Module Flynnel

$cpu = Get-FlynnelCpuInfo
"logical processors: $($cpu.LogicalThreads)"
"physical cores: $($cpu.PhysicalCores)"
"memory nodes: $((Get-FlynnelTopology).NodeCount)"
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an AMD Ryzen 9 7900X, both programs printed:

```text
logical processors: 24
physical cores: 12
memory nodes: 1
```

| Name | Meaning |
|---|---|
| Physical core | One complete processor on the chip. |
| Logical processor | A place where the operating system can run a thread. Many physical cores have two of them. |
| Memory node | A group of processors with its own part of the memory. Most desktop computers have one. Servers can have several. [Processors And Memory](NUMA-And-Topology.md) explains what this means for speed. |

The number of logical processors is the number that this process may use.
It is lower when the operating system or a container limits the process.

## Graphics cards and other devices

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/devices.rs"}
use flynnel::backend::detect::detect_all;

fn main() {
    for device in detect_all() {
        println!("found: {}", device.name());
    }
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="devices.ps1"}
Import-Module Flynnel

Get-FlynnelBackend | Where-Object Detected | ForEach-Object { "found: $($_.Name)" }
```
{{< /tab >}}

{{< /tabs >}}

The program prints one line for each kind of device it finds:

| Name | Device |
|---|---|
| `cpu` | The processor. It is always in the list. |
| `cuda` | An NVIDIA graphics card with its driver. |
| `rocm` | An AMD graphics card with the ROCm software. |
| `metal` | A graphics card in an Apple computer. |
| `wgpu` | Any graphics card that can be used through Vulkan, Direct3D 12, Metal or OpenGL. |
| `tpu` | A Google TPU, which is a processor for machine learning. |
| `ane` | The Neural Engine in an Apple computer. |
| `wasm` | WebAssembly programs, which run on the processor. |
| `shared-mem` | Worker processes on the same computer. |

In Rust, `wgpu`, `wasm` and `shared-mem` are not in the list if you turn
off the Cargo features `wgpu-reference`, `wasm-reference` and
`shared-memory-worker-reference`. These features are on by default.

Flynnel does not use a graphics card on its own. Your program must give
it work. [How To Run Work On A GPU](How-To-Run-Work-On-A-GPU.md) shows
how to use one.

## Details of a graphics card

{{< tabs >}}

{{< tab name="PowerShell" >}}
```powershell {filename="graphics_cards.ps1"}
Import-Module Flynnel

Get-FlynnelWgpuAdapter | ForEach-Object { "$($_.Name), $($_.DeviceType), $($_.Api)" }
if (Get-FlynnelBackend | Where-Object { $_.Name -eq 'cuda' -and $_.Detected }) {
    $card = Get-FlynnelCudaDevice
    '{0}: {1:F1} GiB of memory' -f $card.Name, ($card.MemoryBytes / 1GB)
}
```
{{< /tab >}}

{{< /tabs >}}

On the computer above, the program printed:

```text
NVIDIA GeForce RTX 5070, DiscreteGpu, Vulkan
AMD Radeon(TM) Graphics, IntegratedGpu, Vulkan
NVIDIA GeForce RTX 5070, DiscreteGpu, Dx12
AMD Radeon(TM) Graphics, IntegratedGpu, Dx12
Microsoft Basic Render Driver, Cpu, Dx12
NVIDIA GeForce RTX 5070: 11.9 GiB of memory
```

A card is listed once for each interface (`Vulkan`, `Dx12`) through which
it can be used. `Microsoft Basic Render Driver` is not a graphics card.
It is a program in Windows that does the same work on the processor.
