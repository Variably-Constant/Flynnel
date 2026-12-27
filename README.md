<div align="center">

<img src="https://github.com/Variably-Constant/Flynnel/raw/main/assets/Flynnel%20Logo%20Small.png" alt="Flynnel logo" width="260"/>

# Flynnel

**Runs your work on all the processors of your computer, from Rust, Python, PowerShell and C.**

[![crates.io](https://img.shields.io/crates/v/flynnel.svg?style=flat-square&color=fc8d62)](https://crates.io/crates/flynnel)
[![docs.rs](https://img.shields.io/docsrs/flynnel?style=flat-square&color=66c2a5)](https://docs.rs/flynnel)
[![PowerShell Gallery](https://img.shields.io/powershellgallery/v/Flynnel?style=flat-square&label=PowerShell%20Gallery&color=5391FE)](https://www.powershellgallery.com/packages/Flynnel)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square)](https://github.com/Variably-Constant/Flynnel/blob/main/LICENSE)

**[Documentation](https://wiki.variablyconstant.com/flynnel/)** | [Quick start](#quick-start) | [Tutorial](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) | [API reference](https://docs.rs/flynnel) | [PowerShell reference](https://wiki.variablyconstant.com/flynnel/reference/PowerShell-Module-Reference/) | [Changelog](https://github.com/Variably-Constant/Flynnel/blob/main/CHANGELOG.md)

You call one function, for example to sort an array or to search a thousand files. Flynnel divides the work into parts, runs the parts on all processors at the same time, and returns the result. In Rust, it runs your own closures in the same way. In Python and PowerShell, it runs functions that you compile to WebAssembly.

</div>

---

<details>
<summary><b>Table of contents</b></summary>

- [Features](#features)
- [Quick start](#quick-start)
- [When to use Flynnel](#when-to-use-flynnel)
- [Documentation](#documentation)
- [Performance](#performance)
- [Cargo features](#cargo-features)
- [Platforms](#platforms)
- [About the name](#about-the-name)
- [Credits and influences](#credits-and-influences)
- [Citations](#citations)
- [Use of AI Tools](#use-of-ai-tools)
- [License](#license)
- [Contributing](#contributing)

</details>

---

## Features

<details open>
<summary><b>What you get</b></summary>

- [Arrays](https://wiki.variablyconstant.com/flynnel/tutorial/Process-An-Array/): calculate with every number, combine two arrays, add up, count and sort.
- [Files](https://wiki.variablyconstant.com/flynnel/tutorial/Search-And-Check-Files/): count lines, find text and calculate hashes in many files at the same time.
- [Text in memory](https://wiki.variablyconstant.com/flynnel/tutorial/Work-With-Text/): count, find, split and replace.
- [Your own Rust code](https://wiki.variablyconstant.com/flynnel/tutorial/Run-Your-Own-Code-In-Parallel/): run closures for the chunks of a slice, for each index, or side by side.
- [Plans](https://wiki.variablyconstant.com/flynnel/tutorial/Understand-Plans/): describe a call, for example how many processors it may use.
- [Background work](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-Work-In-The-Background/): give a call a low priority, and stop it when you need to.
- [Graphics cards](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-Work-On-A-GPU/): run programs on a card, or [use the card and the processor together](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Split-Work-Between-CPU-And-GPU/).
- [Small matrices](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Calculate-With-Matrices/): multiply thousands of them in one call, solve equations and find eigenvalues.
- [WebAssembly functions](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-WebAssembly-Functions/): run your own calculation on all processors from Python and PowerShell too.
- [JAX functions](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-JAX-Functions/) and [CUDA programs](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Run-CUDA-Programs/): send them arrays and receive their results.
- [Races](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Race-Several-Versions/): run several versions of a calculation, and keep the first or the best result.
- [Measurements](https://wiki.variablyconstant.com/flynnel/tutorial/Measure-A-Parallel-Call/): see how long each part of a call took and which processor ran it.
- The same built-in operations in Rust, Python and PowerShell.

</details>

## Quick start

| Language | Command that installs Flynnel |
|---|---|
| Rust | `cargo add flynnel` |
| Python | `pip install flynnel` |
| PowerShell | `Install-Module Flynnel` |

Each of these programs calculates the base-2 logarithm of a million numbers and prints `the logarithm of 1024 is 10`.

In Rust, the closure runs on all processors:

```rust
use flynnel::flat;

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    flat::par_for_each_mut(&mut numbers, |n| *n = n.log2());
    println!("the logarithm of 1024 is {}", numbers[1023]);
}
```

In Python and PowerShell, you choose one of the built-in operations:

```python
from array import array
from flynnel import kernels

numbers = array("d", range(1, 1_000_001))
logarithms = kernels.map(numbers, kernels.MapOp.Log2)
print(f"the logarithm of 1024 is {logarithms[1023]:g}")
```

```powershell
Import-Module Flynnel

[double[]] $numbers = 1..1000000
$logarithms = Invoke-FlynnelMap -InputObject $numbers -Operation Log2
"the logarithm of 1024 is $($logarithms[1023])"
```

[Getting Started](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) explains these programs. [How To Choose A Function](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Choose-A-Function/) lists the functions for each task in every language.

## When to use Flynnel

Flynnel is made for jobs with many parts that do not depend on each other, such as the numbers of an array, the files of a folder or the rows of a table. An ordinary loop is faster when the whole job takes only a few microseconds.

Flynnel does these things for you:

- It starts the threads, divides the work between them and waits for them. Your program needs no threads or locks of its own.
- It measures your computer and your calls. The times set how the next calls are divided.
- It gives a thread that has finished early some work of another thread, so all processors stay busy when some parts take longer.
- Its built-in operations return the same result with any number of processors, also for a sum of floating-point numbers.

[Flynnel And Other Libraries](https://wiki.variablyconstant.com/flynnel/explanation/Comparison-To-Other-Schedulers/) describes when rayon, tokio, NumPy or `ForEach-Object -Parallel` fits better.

## Documentation

The [wiki](https://wiki.variablyconstant.com/flynnel/) has four sections:

- [Tutorials](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) teach Flynnel step by step.
- [How-to guides](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Choose-A-Function/) each show one task.
- [Explanations](https://wiki.variablyconstant.com/flynnel/explanation/How-A-Call-Runs/) describe what Flynnel does during a call.
- The reference lists every function, command, type and setting for [Rust](https://wiki.variablyconstant.com/flynnel/reference/Sched-Module-Reference/), [Python](https://wiki.variablyconstant.com/flynnel/reference/Python-Package-Reference/), [PowerShell](https://wiki.variablyconstant.com/flynnel/reference/PowerShell-Module-Reference/) and [C](https://wiki.variablyconstant.com/flynnel/reference/C-Library-Reference/).

## Performance

These times were measured on an AMD Ryzen 9 7900X with 24 logical processors and Windows 11.

| Calculation | Ordinary loop | Flynnel |
|---|---|---|
| Logarithms of 1,000,000 numbers in Rust | 4.2 ms | 0.48 ms |
| The same in Python | 68 ms | 1.6 ms |
| The same in PowerShell | 450 ms | 1.8 ms |
| 100 square roots for each of 100,000 numbers in Rust | 34 ms | 2.3 ms |

The [Benchmarks](https://wiki.variablyconstant.com/flynnel/reference/Benchmarks/) page has more results and the commands that measure them.

## Cargo features

All features are on by default. You can build with all of them on any computer, because the libraries for CUDA and JAX are loaded only when your program uses them.

<details>
<summary><b>Table of the features</b></summary>

| Feature | Dependencies | What it adds |
|---|---|---|
| `verify-chain` | `blake3` | Comparing two results by a short value that is calculated from all their bytes. |
| `persisted-calibration` | `memmap2` | A file with the measurements of the computer, so that a new process can read them. |
| `cuda-reference` | `cudarc` | The backend for CUDA programs on NVIDIA graphics cards. |
| `gpu-peer` | `cudarc`, `memmap2`, `xxhash-rust` | Many small jobs and calculations with small matrices on NVIDIA graphics cards. |
| `tpu-jax-reference` | `serde`, `serde_json` | The backend for JAX programs. It needs Python and JAX when the program runs. |
| `wasm-reference` | `wasmtime` | The backend for WebAssembly programs. |
| `wgpu-reference` | `wgpu`, `naga`, `glow` | The backend for graphics cards through Vulkan, Metal, Direct3D 12 or OpenGL ES. |
| `shared-memory-worker-reference` | `memmap2` | Work in other processes on the same computer. |
| `link-markers` | None | Names for 16 values of the scheduler, which the tool `nm` can find in a compiled program. |

</details>

This dependency builds Flynnel for the processor only:

```toml
flynnel = { version = "0.7", default-features = false, features = ["verify-chain"] }
```

## Platforms

- The Rust crate needs Rust 1.98 or later.
- The Python package needs Python 3.11 or later.
- The PowerShell module needs PowerShell 7.4 or later, or Windows PowerShell 5.1. It runs on Windows x64 and Linux x64.
- Flynnel is tested on Windows 11 and Ubuntu 24.04.
- A JAX program needs Python and JAX on the computer. A CUDA program needs an NVIDIA graphics card and its driver.

## About the name

The name combines Flynn and flannel. Michael J. Flynn divided parallel computers into four classes in 1966. Flynnel has functions for these classes and for four more. [Kinds Of Parallel Work](https://wiki.variablyconstant.com/flynnel/explanation/Extended-Flynn-Taxonomy/) describes all eight. Flannel is a fabric, which is made of two sets of threads that cross each other.

## Credits and influences

Flynnel is based on rayon-core 1.13. The form of its jobs, the signals that end a call, and the method that puts workers to sleep come from there. Niko Matsakis wrote rayon, and Josh Stone and others maintain it. rayon brought the method of Cilk to Rust, which Frigo, Leiserson and Randall developed at MIT.

<details>
<summary><b>Research that Flynnel uses</b></summary>

- [ARCAS](https://arxiv.org/abs/2503.11460) schedules work by groups of cores that share a cache. Flynnel finds these groups on AMD, Intel, ARM and Apple processors.
- [MoMA](https://arxiv.org/abs/2501.07535) generates code for numbers of many words. The function `k_join` divides such calculations.
- [Libfork](https://arxiv.org/abs/2402.18480) describes two ways to take work from another thread. Flynnel uses the one that is called child stealing.
- [Adaptive Asynchronous Work-Stealing](https://arxiv.org/abs/2401.04494) looks for work first where the last search was successful. Flynnel does the same.
- [Helper Without Threads](https://arxiv.org/abs/2009.00202) loads data into the cache before it is needed. Flynnel does this for a job that a worker takes from another one.
- SLAW (Guo, Zhao, Cavé and Sarkar, IPDPS 2010) divides work further when other threads take parts of it. Flynnel divides chunks in the same way.
- The POSIX function [`mmap`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html) and the crate [memmap2](https://crates.io/crates/memmap2) give several processes the same memory. The worker processes use this.
- [Ray](https://www.usenix.org/conference/osdi18/presentation/moritz) (Moritz et al., OSDI '18) sends a number for a function to another process instead of its code. The worker processes do the same.

</details>

## Citations

If you cite Flynnel in academic work, please also cite the sources it builds on.

<details>
<summary><b>BibTeX</b></summary>

```bibtex
@article{Flynn1966,
  author    = {Flynn, Michael J.},
  title     = {Very High-Speed Computing Systems},
  journal   = {Proceedings of the IEEE},
  volume    = {54},
  number    = {12},
  pages     = {1901--1909},
  year      = {1966},
  doi       = {10.1109/PROC.1966.5273}
}

@inproceedings{Frigo1998Cilk5,
  author    = {Frigo, Matteo and Leiserson, Charles E. and Randall, Keith H.},
  title     = {The Implementation of the {Cilk-5} Multithreaded Language},
  booktitle = {Proc. ACM SIGPLAN Conference on Programming Language Design and Implementation (PLDI '98)},
  pages     = {212--223},
  year      = {1998},
  doi       = {10.1145/277650.277725}
}

@inproceedings{ChaseLev2005,
  author    = {Chase, David and Lev, Yossi},
  title     = {Dynamic Circular Work-Stealing Deque},
  booktitle = {Proc. 17th Annual ACM Symposium on Parallelism in Algorithms and Architectures (SPAA '05)},
  pages     = {21--28},
  year      = {2005},
  doi       = {10.1145/1073970.1073974}
}

@inproceedings{Moritz2018Ray,
  author    = {Moritz, Philipp and Nishihara, Robert and Wang, Stephanie and Tumanov, Alexey and Liaw, Richard and Liang, Eric and Elibol, Melih and Yang, Zongheng and Paul, William and Jordan, Michael I. and Stoica, Ion},
  title     = {{Ray}: A Distributed Framework for Emerging {AI} Applications},
  booktitle = {13th USENIX Symposium on Operating Systems Design and Implementation (OSDI 18)},
  pages     = {561--577},
  year      = {2018},
  isbn      = {978-1-939133-08-3},
  address   = {Carlsbad, CA},
  publisher = {USENIX Association},
  month     = oct,
  url       = {https://www.usenix.org/conference/osdi18/presentation/moritz}
}

@misc{POSIXmmap2024,
  author       = {{IEEE and The Open Group}},
  title        = {{POSIX.1-2024: mmap, munmap - map or unmap pages of memory}},
  year         = {2024},
  howpublished = {IEEE Std 1003.1-2024 / The Open Group Base Specifications Issue 8},
  url          = {https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html}
}
```

</details>

The arXiv preprints and the SLAW reference are linked under [Credits](#credits-and-influences).

## Use of AI Tools

The author used Claude (Anthropic) via the Claude Code CLI for code development assistance, documentation drafting, and benchmark scripting during the preparation of this repository. All technical decisions, scheduler architecture, dispatch primitive design, and final content were determined by the author. The Rust implementation, unit tests, and benchmark results were independently verified by the author through zero-warning `cargo build` / `cargo clippy` / `cargo doc` passes, the full unit-test suite, and end-to-end executions of the demo binaries on Zen+ Ryzen 7 2700, Intel Xeon Cascade Lake, and AMD EPYC Genoa 9B14 hosts.

## License

MIT; see [LICENSE](https://github.com/Variably-Constant/Flynnel/blob/main/LICENSE).

A handful of Flynnel source files contain code derived from third-party projects: the JEC sleep protocol, the `JobRef` vtable shape, and the `CoreLatch` state machine are all adapted from rayon-core 1.13.0. The upstream copyright notices and license texts those projects require are reproduced verbatim in [THIRD-PARTY-LICENSES.md](https://github.com/Variably-Constant/Flynnel/blob/main/THIRD-PARTY-LICENSES.md).

## Contributing

Issues and pull requests are welcome at [github.com/Variably-Constant/Flynnel](https://github.com/Variably-Constant/Flynnel). For a larger change, please open an issue first, so that we can discuss the design.
