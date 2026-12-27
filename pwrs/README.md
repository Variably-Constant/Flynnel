# Flynnel for PowerShell

This module runs work on all the processors of your computer. Its commands
calculate with arrays, read many files, and search and change text. They
can also use a graphics card. The commands call the Rust library Flynnel
directly.

The module runs on Windows x64 and Linux x64. It needs PowerShell 7.4 or
later, or Windows PowerShell 5.1.

```powershell
Install-Module Flynnel
```

## Example

```powershell
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
"the logarithm of 1024 is $($logarithms[1023])"
```

```text
the logarithm of 1024 is 10
```

[Getting Started](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/)
explains this example.
[How To Choose A Function](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Choose-A-Function/)
lists the command for each task.

## Groups of commands

| Group | Examples |
|---|---|
| Arrays | `Invoke-FlynnelMap`, `Measure-FlynnelReduce`, `Invoke-FlynnelSort` |
| Files | `Search-FlynnelFile`, `Measure-FlynnelFileLine`, `Measure-FlynnelFileHash` |
| Text | `Search-FlynnelText`, `Split-FlynnelText`, `Update-FlynnelText` |
| Plans | `New-FlynnelPlan`, `Resolve-FlynnelPlan` |
| Workers | `Start-FlynnelPool`, `Get-FlynnelWorker` |
| Graphics cards | `New-FlynnelWgpuDevice`, `Invoke-FlynnelWgpuKernel`, `New-FlynnelGpuPeer` |
| Matrices | `Invoke-FlynnelGpuGemm`, `Invoke-FlynnelGpuSolve` |
| Code from other languages | `Invoke-FlynnelWasmKernel`, `Invoke-FlynnelJaxKernel` |
| Queues | `New-FlynnelRing`, `Send-FlynnelItem`, `Receive-FlynnelItem` |
| Measurements | `Get-FlynnelLeafStat`, `Get-FlynnelTraceEvent`, `Get-FlynnelCalibration` |
| The computer | `Get-FlynnelCpuInfo`, `Get-FlynnelTopology`, `Get-FlynnelBackend` |

The [reference](https://wiki.variablyconstant.com/flynnel/reference/PowerShell-Module-Reference/)
describes every command. `Get-Help <command> -Online` opens it. Each
command also has a shorter name, for example `Invoke-FlyMap` for
`Invoke-FlynnelMap`.

## Before you start

- Give a command the whole array in one call. A command that is called for
  each number does no work in parallel.
- Use an array with a type, such as `[double[]]`.
  [How To Pass Arrays Quickly](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Pass-Arrays-Quickly/)
  shows how much time this saves.
- The commands cannot run a script block on several processors. They run
  the operations that the module has, and functions that you compile to
  WebAssembly.
  [How To Run WebAssembly Functions](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-WebAssembly-Functions/)
  shows how to run a calculation of your own.

## Build and test the module

You need Rust and the tool [cargo-pwrs](https://crates.io/crates/cargo-pwrs).
Run these commands in a copy of the repository:

```powershell
cargo pwrs build --release --manifest-dir pwrs
cargo pwrs test --release --manifest-dir pwrs
```

The tests use the module that the first command has built. The script
`bench/KernelShapes.ps1` measures the commands. It compares each one with a
single worker and with ordinary PowerShell code.

The program `src/bin/census.rs` compares the module with the Rust library.
It fails when the library has a public item that the module does not have
and that `census.toml` does not list with a reason.

## License

MIT. Copyright (c) 2026 Mark Newton.
