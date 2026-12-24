<div align="center">

<img src="https://github.com/Variably-Constant/Flynnel/raw/main/assets/Flynnel%20Logo%20Small.png" alt="Flynnel logo" width="260"/>

# Flynnel

**A K-aware, NUMA-aware work-stealing scheduler with extended-Flynn-taxonomy dispatch.**

[![crates.io](https://img.shields.io/crates/v/flynnel.svg?style=flat-square&color=fc8d62)](https://crates.io/crates/flynnel)
[![docs.rs](https://img.shields.io/docsrs/flynnel?style=flat-square&color=66c2a5)](https://docs.rs/flynnel)
[![PowerShell Gallery](https://img.shields.io/powershellgallery/v/Flynnel?style=flat-square&label=PowerShell%20Gallery&color=5391FE)](https://www.powershellgallery.com/packages/Flynnel)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg?style=flat-square)](https://github.com/Variably-Constant/Flynnel/blob/main/LICENSE)

**[Documentation](https://wiki.variablyconstant.com/flynnel/)** | [Quick start](#quick-start) | [Tutorial](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) | [API reference](https://docs.rs/flynnel) | [PowerShell reference](https://wiki.variablyconstant.com/flynnel/reference/PowerShell-Module-Reference/) | [Changelog](https://github.com/Variably-Constant/Flynnel/blob/main/CHANGELOG.md)

Parallel schedulers usually treat every job the same: fork it, join it, done. Flynnel also checks the shape of the parallel work in each call and routes it to the primitive that fits: independent fork-join, a cooperative cross-core call, a CPU and accelerator pipeline, or a speculative race. One [`JobPlan`](https://wiki.variablyconstant.com/flynnel/reference/JobPlan-Reference/) describes the call; the dispatcher does the rest.

</div>

---

<details>
<summary><b>Table of contents</b></summary>

- [Features](#features)
- [Quick start](#quick-start)
- [Why Flynnel](#why-flynnel)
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

- [Fork-join and data-parallel walks](https://wiki.variablyconstant.com/flynnel/reference/Sched-Module-Reference/): `join`, `for_each_chunk`, `for_each_indexed`, `collect_indexed` and `reduce_chunks` on a work-stealing pool.
- [Cooperative calls](https://wiki.variablyconstant.com/flynnel/explanation/Extended-Flynn-Taxonomy/): `cooperative_join_n` runs N closures under one sync boundary and returns their results in the order given.
- Racing: `race_variants`, plus hedged, quorum, duel, consensus, anytime, tournament and statistical races.
- [CPU and accelerator together](https://wiki.variablyconstant.com/flynnel/reference/Backend-System/): `join_hybrid`, `hybrid_pipeline`, and measured placement through `hybrid_auto` and `dispatch_accel`.
- [Adaptive plans](https://wiki.variablyconstant.com/flynnel/reference/JobPlan-Reference/): `JobPlan::new` classifies each call from its size, and each call site refines its routing from its own measured leaf times.
- A [dispatch profile](https://wiki.variablyconstant.com/flynnel/reference/Sched-Module-Reference/#host-dispatch-profile) measured on the running host sets when work runs on the calling thread and when a dispatch wakes sleeping workers.
- [NUMA-aware worker pools](https://wiki.variablyconstant.com/flynnel/explanation/NUMA-And-Topology/) whose SMT siblings run only while a dispatch with SMT on is in flight.
- Backends for CUDA, TPU through JAX, WebAssembly, wgpu and a cross-process shared-memory worker, plus a [GPU peer](https://wiki.variablyconstant.com/flynnel/reference/GPU-Peer-Reference/) with resident device memory and batched linear algebra.
- A [PowerShell module](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Use-The-PowerShell-Module/) over the same scheduler, published on the PowerShell Gallery.

</details>

## Quick start

```toml
[dependencies]
flynnel = "0.7"
```

```rust
use flynnel::{JobPlan, for_each_chunk, join};

fn main() {
    // Two independent halves on the work-stealing pool.
    let plan = JobPlan::new(8, 1024);
    let (low, high) = join(
        &plan,
        || (0..1024u64).sum::<u64>(),
        || (1024..2048u64).sum::<u64>(),
    );
    println!("join: {low} + {high} = {}", low + high);

    // A data-parallel walk: the slice is split into leaves across the workers.
    let mut data: Vec<u64> = (0..100_000).collect();
    let plan = JobPlan::new(0, data.len() as u32);
    for_each_chunk(&plan, &mut data, |chunk| {
        for x in chunk {
            *x *= 2;
        }
    });
    println!("for_each_chunk: last = {}", data[data.len() - 1]);
}
```

```text
join: 523776 + 1572352 = 2096128
for_each_chunk: last = 199998
```

The PowerShell module installs from the PowerShell Gallery:

```powershell
Install-Module Flynnel
```

The [Getting Started](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) tutorial installs Flynnel, builds a plan and runs work on the pool, and [All Primitives](https://wiki.variablyconstant.com/flynnel/tutorial/All-Primitives-Tutorial/) runs each scheduling primitive once.

## Why Flynnel

Real workloads rarely fit one shape of parallel. A numerical solver runs independent fork-join across its outer loop, switches to a cooperative cross-core reduction at the inner loop, then races a fast and a faithful variant at the convergence check. A Bayesian inference loop wants the CPU and GPU to overlap stage by stage across iterations.

Without a scheduler that knows the difference, each shape gets hand-rolled: `rayon::scope` for one, a homegrown `Mutex<Vec>` reduction for another, a bespoke channel pipeline for the GPU stages. Each glue layer is a place where the wrong primitive costs a multiplicative factor in coordination overhead, most of all at fine grain, where per-task setup and barrier latency dominate the leaf body.

Flynnel ships a primitive for each shape, all behind one `JobPlan`:

| Shape of work | Primitive | Flynn axis |
|---|---|---|
| Independent fork-join | `join`, `for_each_chunk` | MIMD |
| Cooperative cross-core call with identical closures | `cooperative_join_n` | SIMC |
| Cooperative call with one role per closure | `cooperative_join_n` | MIMC |
| Speculative variant race (fast, faithful, correctly rounded) | `race_variants` | MISD |
| Explore every candidate, return the best | `explore_select` | MIMD |
| Hedged, quorum, duel, consensus, anytime, tournament and statistical races | `race_any`, `race_quorum`, `race_refute`, `race_agree`, `race_deadline`, `race_tournament`, `race_statistical` | MISD and MIMD |
| One CPU and accelerator pair | `join_hybrid` | MIMT |
| An iterated CPU and accelerator pipeline | `hybrid_pipeline` | MIMT |

An accelerator is any backend registered through the `DispatchBackend` trait. Flynnel ships backends for NVIDIA CUDA, Google TPU through JAX, WebAssembly through wasmtime, wgpu, and a cross-process shared-memory worker, and the MIMT primitives work with whatever a caller registers.

## Documentation

The [wiki](https://wiki.variablyconstant.com/flynnel/) covers the rest:

- Tutorials: [Getting Started](https://wiki.variablyconstant.com/flynnel/tutorial/Getting-Started/) and [All Primitives](https://wiki.variablyconstant.com/flynnel/tutorial/All-Primitives-Tutorial/).
- How-to guides: [the PowerShell module](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Use-The-PowerShell-Module/), [writing a backend](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Write-A-Backend/), [the shared-memory worker backend](https://wiki.variablyconstant.com/flynnel/how-to/How-To-Use-The-Shared-Memory-Worker-Backend/) and [the reference backends](https://wiki.variablyconstant.com/flynnel/how-to/Reference-Backends-CUDA-And-TPU/).
- Explanation: [architecture](https://wiki.variablyconstant.com/flynnel/explanation/Architecture-Overview/), [work stealing internals](https://wiki.variablyconstant.com/flynnel/explanation/Internals-Work-Stealing/), [the extended Flynn taxonomy](https://wiki.variablyconstant.com/flynnel/explanation/Extended-Flynn-Taxonomy/), [NUMA and topology](https://wiki.variablyconstant.com/flynnel/explanation/NUMA-And-Topology/), [the shared-memory worker backend](https://wiki.variablyconstant.com/flynnel/explanation/Shared-Memory-Worker-Backend/) and [how Flynnel compares with other schedulers](https://wiki.variablyconstant.com/flynnel/explanation/Comparison-To-Other-Schedulers/).
- Reference: [JobPlan](https://wiki.variablyconstant.com/flynnel/reference/JobPlan-Reference/), [the sched module](https://wiki.variablyconstant.com/flynnel/reference/Sched-Module-Reference/), [foundation types](https://wiki.variablyconstant.com/flynnel/reference/Foundation-Types-Reference/), [the backend system](https://wiki.variablyconstant.com/flynnel/reference/Backend-System/), [the GPU peer](https://wiki.variablyconstant.com/flynnel/reference/GPU-Peer-Reference/), [cache residency](https://wiki.variablyconstant.com/flynnel/reference/Cache-Residency-Reference/), [environment variables](https://wiki.variablyconstant.com/flynnel/reference/Environment-Variables/), [benchmarks](https://wiki.variablyconstant.com/flynnel/reference/Benchmarks/), [the PowerShell module](https://wiki.variablyconstant.com/flynnel/reference/PowerShell-Module-Reference/) and [the glossary](https://wiki.variablyconstant.com/flynnel/reference/Glossary/).

## Performance

Measured results, with their hosts and the commands that reproduce them, are on the [Benchmarks](https://wiki.variablyconstant.com/flynnel/reference/Benchmarks/) page. Three of them:

- `hybrid_pipeline` ran MCMC, batched CG and MCTS 1.84x to 2.35x faster than the sequential CPU loop on a Ryzen 7 2700 with an RTX 3070.
- A warp-cooperative CUDA kernel dispatched through the backend ran 313x faster than the sequential CPU baseline on the same host.
- A cross-process call through the shared-memory backend costs 342 to 881 ns on a Ryzen 7 2700, against 909.5 ns for a `std::sync::mpsc` round trip ([Shared-Memory Worker Backend](https://wiki.variablyconstant.com/flynnel/explanation/Shared-Memory-Worker-Backend/)).

## Cargo features

Every feature below is on by default. None needs a toolkit at build time: cudarc loads libcuda at run time, and the TPU backend reports itself unavailable when python3 or jax is missing.

<details>
<summary><b>Feature table</b></summary>

| Feature | Pulls in | What it enables |
|---|---|---|
| `verify-chain` | `blake3` | BLAKE3-rooted trace verification for bit-exact CPU and accelerator reproducibility. |
| `persisted-calibration` | `memmap2` | The calibration table that lets a process read the host's stored dispatch profile instead of measuring it. |
| `cuda-reference` | `cudarc` (dynamic loading) | The reference CUDA backend, with no CUDA SDK at build time. |
| `gpu-peer` | `cudarc`, `memmap2`, `xxhash-rust` | The GPU as a peer: a driver-registered mapped region, doorbell lanes, a resident device pool, L2 persistence, external buffers and semaphores, and batched linear algebra. |
| `tpu-jax-reference` | `serde`, `serde_json` | The TPU backend through a Python JAX bridge; needs python3 and jax at run time. |
| `wasm-reference` | `wasmtime` (Cranelift and runtime) | The WebAssembly backend, pure Rust with no host runtime library. |
| `wgpu-reference` | `wgpu`, `naga`, `glow` | The wgpu backend over Vulkan, Metal, Direct3D 12 or OpenGL ES. |
| `shared-memory-worker-reference` | `memmap2` | The cross-process shared-memory worker backend. |
| `link-markers` | | `#[unsafe(no_mangle)]` on the scheduler's 16 `__flynnel_marker_*` statics, so `nm` finds each by name in a binary that links the scheduler. |

</details>

A lean CPU-only build turns the defaults off:

```toml
flynnel = { version = "0.7", default-features = false, features = ["verify-chain"] }
```

## Platforms

- Rust 1.98 or later, edition 2024.
- Measured on Windows 11 on a Ryzen 9 7900X, and on Ubuntu 24.04 and FreeBSD in virtual machines on a Ryzen 7 5700G.
- CUDA backends: cudarc loads libcuda at run time, so no CUDA SDK is needed to build.
- TPU backend: needs python3 and jax at run time; without them `TpuJaxBackend::new` returns `BackendError::DeviceUnavailable` and routing falls back to the CPU backend.
- WebAssembly backend: wasmtime is a pure-Rust crate, self-contained at build and run time.
- Shared-memory worker backend: one host only, because the shared mapping relies on one kernel page cache.
- CPU pinning: `core_affinity` is a required dependency; where pinning is not supported, the OS places the threads.

## About the name

A pun on Flynn and flannel. Michael J. Flynn classified parallel architectures in 1966 along two axes, instruction streams and data streams; Flynnel extends his four classes to eight. Flannel is cloth woven from two crossed sets of threads, warp and weft. The work-stealing lineage runs from MIT's Cilk to Rust's rayon to Flynnel.

## Credits and influences

Flynnel's worker layout, its two-word `JobRef`, its four-state `CoreLatch` and its JEC sleep protocol come from rayon-core 1.13. rayon, by Niko Matsakis and maintained by Josh Stone and others, brought Cilk's fork-join model (Frigo, Leiserson and Randall, MIT) to Rust. [Comparison To Other Schedulers](https://wiki.variablyconstant.com/flynnel/explanation/Comparison-To-Other-Schedulers/) describes what Flynnel takes from each.

<details>
<summary><b>Research it draws on</b></summary>

- [ARCAS](https://arxiv.org/abs/2503.11460): chiplet-aware scheduling; Flynnel detects the local cache-sharing cluster on AMD, Intel, aarch64 Linux and Apple Silicon.
- [MoMA](https://arxiv.org/abs/2501.07535): multi-word modular codegen, the `k_join` driver's target.
- [Libfork](https://arxiv.org/abs/2402.18480): continuation stealing; Flynnel ships child stealing.
- Olivier-Prins: hierarchical, leader-driven cross-NUMA stealing.
- [Adaptive Asynchronous Work-Stealing](https://arxiv.org/abs/2401.04494): the last-successful-victim-first order of the peer-steal loop.
- [Helper Without Threads](https://arxiv.org/abs/2009.00202): prefetching a stolen job's captured state into L2 when a peer claims it.
- SLAW (Guo, Zhao, Cavé and Sarkar, IPDPS 2010): refilling the split budget under steal pressure.
- POSIX [`mmap` with `MAP_SHARED`](https://pubs.opengroup.org/onlinepubs/9799919799/functions/mmap.html), wrapped by [memmap2](https://crates.io/crates/memmap2): the shared-memory backend's deque and latch arena.
- [Ray](https://www.usenix.org/conference/osdi18/presentation/moritz) (Moritz et al., OSDI '18): sending a closure id, not closure code, between processes.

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

Issues and PRs welcome at [github.com/Variably-Constant/Flynnel](https://github.com/Variably-Constant/Flynnel). For larger changes, please open an issue first to discuss the design, especially anything that adds a new dispatch profile or a new Flynn axis.
