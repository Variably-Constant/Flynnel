---
title: Benchmarks
weight: 7
---

Reference guide to Flynnel's bench harness. All benches are under `benches/` and use [criterion 0.8.2](https://crates.io/crates/criterion) unless the `[[bench]]` entry sets `harness = false` (in which case they are standalone binaries with `fn main()`).

## Reproducing the numbers

```bash
# Data-parallel + inline-collapse
cargo bench --bench inline_collapse

# Cold-cache one-off dispatch latency (harness=false)
cargo bench --bench cold_workloads

# Cross-batch-size, cross-per-item-cost sweep
cargo bench --bench parameter_sweep

# Scheduler primitive isolation
cargo bench --bench sched_overhead_isolation

# Full Flynn-axes (needs CUDA)
cargo bench --bench flynn_axes --features cuda-reference

# Pipelined MIMT coupled algorithms
cargo bench --bench mimt_coupled --features cuda-reference
```

Criterion writes per-group HTML reports to `target/criterion/<group>/<bench>/report/index.html`; open `target/criterion/report/index.html` for the dashboard. The standalone-binary benches (`cold_workloads`, others tagged `harness = false` in `Cargo.toml`) write their table to stdout.

## Bench categories

Flynnel's benches split into five categories with different purposes:

| Category | Bench files | What it measures |
|---|---|---|
| Dispatch overhead isolation | `sched_overhead_isolation`, `join_overhead`, `dispatcher_routing` | Per-call scheduler cost (nanoseconds) on empty / near-empty closures. Isolates the plumbing cost from the workload cost. |
| Data-parallel workloads | `inline_collapse`, `parameter_sweep`, `cold_workloads` | End-to-end wall-clock on realistic parallel workloads across per-item-cost and batch-size axes. |
| Cross-process backend | `chase_lev_mmf` | Per-op cost of the memory-mapped Chase-Lev deque that backs the `shared-memory-worker-reference` cross-process dispatch. |
| Wait-strategy A/B | `parker_wait_strategy` | Parker wake latency on the kernel park, MONITORX and WAITPKG, beside the wait controller's adaptive arm. |
| Cross-mode dispatch | `flynn_axes`, `mimt_coupled`, `simc_cooperative`, `simc_n12_bisect` | The SIMD / SIMC / MIMD / MIMT / MISD extended-Flynn-taxonomy path costs, including CPU+GPU hybrid dispatch (`join_hybrid`, `hybrid_pipeline`, `cooperative_join_n`, `race_variants`). |

## Workload classes

The data-parallel benches run five workload classes, each isolating one dispatch policy. The profiles' defaults are in [`DispatchProfile`](Foundation-Types-Reference.md#dispatchprofile).

| Class | Op shape (per element) | Per-element cost | Dispatch policy exercised | Winning profile |
|---|---|---|---|---|
| Fine-Grain | 3-deep sqrt chain | ~20 ns | Inline collapse: total work below the dispatch crossover runs on the calling thread without paying the fork cost. | None: the inline path runs, with no parallel dispatch. |
| Latency-Bound | 100-deep sqrt chain | ~600 ns | SMT activation on the FP dependency-chain stall pattern: each `sqrtsd` stalls and siblings fill the bubbles. | `LatencyBound`: SMT on, 4x oversubscription. |
| Port-Bound | 50-deep u128 IMUL chain | ~12-15 ns | SMT deactivation on the port-saturating pattern: one IMUL port, so siblings contend and lower throughput. | `PortBound`: SMT off, 2x oversubscription. |
| Memory-Bound | Cache-miss gather (SpMV, PageRank) | 500-2000 ns | Prefetch and oversubscription to interleave stalls. | `MemoryBound`: SMT on, cache-miss interleave. |
| Streaming | Byte scan, image kernel, histogram | ~10-50 ns | Coarser leaves for bandwidth-bound work, with SMT parked because siblings on one core contend for the same L2 and L3 bandwidth. | `Streaming`: SMT off, 2x oversubscription. |

## Bench audit (per the hard rule)

Every bench in this tree was audited against three questions before publication:

1. Does the bench invoke the primitive's named feature? Example: a "join_overhead" bench must actually call `join()` on the arena, not a hand-rolled variant.
2. Does it impose surplus locks / allocs / indirection vs baseline? Example: using `Vec::new()` inside the measured body inflates times relative to a hoisted allocation.
3. Is the primitive sized / configured for the workload? Example: a `MIN_LEAF_ITEMS=256` bench floor kills granularity for a 4-item workload, understating parallelism.

Audit comments are inline in the bench source above each contender.

## Which `JobPlan` the published bench data uses

Bench transparency: every flynnel cell in this tree measures the adaptive default (`JobPlan::new(K, batch)`) unless the row name says otherwise. Concretely:

- Adaptive rows (headline cells): `JobPlan::new(K, n)` constructed inside `iter_batched_ref`. `JobPlan::new` classifies from its own `K` and `n` and reads no process-wide profile; `KGating::Auto` lets the AdaptiveWorker set KHL vs Fcl per worker.
- `flynnel_for_profile_*` rows (variant cells): `JobPlan::set_profile(K, n, DispatchProfile::*)` constructed inside `iter_batched_ref`. These pin the override for the row's named profile (`LatencyBound` activates SMT siblings; `PortBound` parks them; `MemoryBound` activates them with cache-miss interleaving defaults).
- `flynnel_v_*` rows (per-variant cells): `JobPlan::new(K, n).with_bisect_variant(v)` for one of the two pinned [`BisectVariant`](Foundation-Types-Reference.md#bisectvariant) entries. On AMD + `PortBound` + the right batch size the adaptive routing resolves to the same variant automatically (see [`adaptive_variant_routing`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_variant_routing.rs)).

Adaptive-switching coverage. `JobPlan::new(K, batch)` runs the static classifier on its own arguments (the process-global class does not drive it; the global drives `AdaptiveDispatcher::build_plan` and the observer's auto-migration). The `migrate_workload_class()` propagation path is verified by `workload_class_migration_propagates` in [`src/sched/adaptive_profile.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs); end-to-end routing of the adaptive default across real consumer workload shapes (tier promotion, measured first items, per-site measurement) is verified by [`tests/consumer_shapes_e2e.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/tests/consumer_shapes_e2e.rs).

## Default thread count

| Config | Default thread count on 16-logical-thread host |
|------|------------------------------------------------|
| `JobPlan::new()` (adaptive default) | 16 (all logical threads) |
| `FLYNNEL_SCHED_PHYSICAL_ONLY=on` | 8 (physical cores only) |
| `FLYNNEL_SCHED_WORKERS=N` | N per NUMA node |

Flynnel's out-of-the-box default uses all logical threads. Users with IMUL-saturated workloads where SMT siblings contest the execution port can opt into physical-cores-only via `FLYNNEL_SCHED_PHYSICAL_ONLY=on`.

## Bench harness details

### `cold_workloads` (standalone binary)

`benches/cold_workloads.rs` runs each workload shape 10 times with a mandatory 100 ms sleep between samples. The sleep forces the JEC sleep coordinator to park workers between calls, matching the real one-off dispatch latency that CLI tools / notebook cells / API handlers see, as opposed to criterion's back-to-back iterations, which leave workers hot and hide the wake-on-push latency.

Shapes covered:
- `nmfd_5x100ms`: 5 items x 100ms each (small-N heavy-per-item)
- `shallow_4x10ms`, `shallow_8x10ms`, `shallow_16x10ms`: shallow bisect depth x 10ms items
- `medium_32x1ms`, `medium_128x500us`: balanced medium workloads
- `deep_1024x100us`: deep-recursion bisect
- `stream_16k_10us`: streaming many-light-items

Each cell reports median + p10 + p90 durations to stderr and appends one markdown row to stdout.

### `parameter_sweep` (criterion)

`benches/parameter_sweep.rs` sweeps 4 per-item cost profiles (`10ns`, `1us`, `100us`, `10ms`) x 10 sizes (`[1, 2, 4, 8, 16, 32, 64, 128, 1024, 10000]`) x 3 contenders (serial baseline, `flynnel_default`, `flynnel_hinted`). Skips cells where total work would exceed ~5 seconds. Uses `sqrt_chain(seed, iters)` as the workload primitive (compiler can not elide because the result feeds the next iteration's input).

### `sched_overhead_isolation` (criterion)

`benches/sched_overhead_isolation.rs` measures the near-zero-work case: `join(&plan, || (), || ())` and single-item `for_each_chunk`. Isolates per-dispatch plumbing cost from the workload cost. Numbers here are the floor below which no scheduler primitive can go.

### `join_overhead` (criterion)

`benches/join_overhead.rs` covers `join()`, `join_context()`, `join_default()` with light bodies. Isolates the per-call cost of each `join` surface at the shipping default so the overhead each entry point pays is directly comparable.

### Cross-process backend microbench

`benches/chase_lev_mmf.rs` measures per-op push / steal / pop cost of the memory-mapped Chase-Lev deque that backs the [`shared-memory-worker-reference`](https://github.com/Variably-Constant/Flynnel/blob/main/src/backend/shared_mem/) cross-process backend. The numbers characterize the mmap-backed deque under the same push / steal patterns the in-process `chase_lev_local` deque handles.

### `parker_wait_strategy` (criterion)

Times the parker's wake, unpark to return, on each wait it can take: the kernel park, MONITORX where CPUID reports it, and WAITPKG where it runs, idle and against busy threads, and the wait controller's adaptive arm beside them. The controller in [`sched::sleep`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs) makes the same comparison at run time each time the pool parks a worker; the bench is how its verdicts are read.

### Flynn-axes bench (`flynn_axes` + `simc_*` + `mimt_coupled`)

The full extended-Flynn-taxonomy coverage:

- MIMD: baseline `for_each_chunk` data-parallel path
- SIMC: `cooperative_join_n` cross-core cooperative SIMD (SIMT-style within a CPU worker set)
- MISD: `race_variants` speculative variant racing (approx / faithful / correct arms racing)
- SIMT: per-call H2D, persistent device buffer, warp-cooperative CUDA kernel
- MIMT single-pair: `join_hybrid` for one CPU + one GPU stage
- MIMT pipelined: `hybrid_pipeline` for iterated coupled CPU+GPU algorithms (MCMC / batched CG / MCTS-NN)

### Accelerator speedups

`cargo bench --bench flynn_axes --features cuda-reference` and `cargo bench --bench mimt_coupled --features cuda-reference` time the accelerator paths against the sequential CPU baseline. Two hosts: a Ryzen 7 2700 (16 threads) with an RTX 3070, and a Xeon Cascade Lake (12 threads) with an NVIDIA L4.

| Axis | Workload | Ryzen 7 2700 + RTX 3070 | Xeon Cascade Lake + L4 |
|---|---|---|---|
| SIMT | Per-call H2D + kernel + D2H | 6.66x faster | 6.97x faster (3.67 ms vs 25.62 ms CPU) |
| SIMT | Persistent device buffer | 255x faster | 602x faster (42.5 us vs 25.62 ms CPU) |
| SIMT | Warp-cooperative (`shfl.sync.bfly`) | 313x faster | 1830x faster (14.0 us vs 25.62 ms CPU), 3.04x faster than the persistent buffer |
| MIMT | Pipelined Metropolis MCMC | 1.96x faster | 1.52x faster (hybrid 321.8 ms vs sequential 487.9 ms) |
| MIMT | Pipelined batched CG | 2.35x faster | 2.48x faster (hybrid 214.4 ms vs sequential 532.4 ms) |
| MIMT | Pipelined AlphaZero-shape MCTS | 1.84x faster | 1.74x faster (hybrid 204.0 ms vs sequential 355.7 ms) |

The RTX 3070's MIMT rows ran at `CYCLES_PER_SAMPLE = 64`. On a TPU host the device closure becomes a `TpuJaxBackend::dispatch_kernel` call and the rest of the pipeline is unchanged.

## Configuration overrides

| Env var | Effect |
|---|---|
| `FLYNNEL_SCHED_PHYSICAL_ONLY=on` | Cap worker pool to physical cores (no SMT siblings). |
| `FLYNNEL_SCHED_WORKERS=N` | Set worker count per NUMA node to `N`. |
| `FLYNNEL_SCHED_STRATEGY=yield\|park\|waitpkg` | Force worker wait strategy. Default: set by [`WaitStrategy::pick`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/sleep.rs). |
| `FLYNNEL_TRACE_DISPATCH=1` | Emit per-join dispatch trace to stderr (JOIN_CALL_COUNT / JOIN_A_BODY_NS / JOIN_WAIT_NS accumulators). |
| `FLYNNEL_LOCKLATCH_DIAGNOSE=1` | Diagnostic wait/exit tracing on `LockLatch`. |

Full list at [Environment Variables reference](Environment-Variables.md).

## Bench hosts

The recorded cross-host numbers on this page and in the README come from sweeps on a local Windows 4C/8T box, a Linux VM on Zen 3 (16 threads), a Linux VPS on EPYC (32 threads), a Colab Xeon Cascade Lake (12T + L4), and a Zen+ Ryzen 7 2700 (16T + RTX 3070). Raw sweep artifacts are not kept in the repository; rerun the named bench on the target host to reproduce a number.
