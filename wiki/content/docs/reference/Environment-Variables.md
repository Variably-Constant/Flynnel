---
title: Environment Variables
weight: 5
---

Flynnel reads the following environment variables. All are optional, and the defaults suit general-purpose CPU compute. Most are read once per process, at their first use, and a later change to them has no effect, so a variable is set before the process starts or before anything in it uses Flynnel. `FLYNNEL_ENABLE_FLAT_FANOUT` and `FLYNNEL_REDUCE_CHUNKS_CHUNKS` are read at each `reduce_chunks` call.

## Scheduler tuning

### `FLYNNEL_SCHED_WORKERS=N`

Workers per NUMA node. `N` is a positive integer; anything else is ignored. On a host with several NUMA nodes the total is `N` times the node count.

Default: every logical CPU in a node, counted from node 0's CPU mask (see [`cpu_info()`](NUMA-And-Topology.md#cpuinfo)).

Use it to:

- Cap the worker count below the physical-core count, leaving other processes room.
- Fix the count for reproducible benchmark runs.

### `FLYNNEL_SCHED_PHYSICAL_ONLY=on|1|true`

Restricts the pool to physical cores. SMT siblings stay parked unless a plan built with `JobPlan::with_smt()` activates them for its call.

Default: off. The default pool uses every logical CPU, which gives the best throughput on most workloads. Set this for work that saturates the integer multiplier (multi-precision arithmetic, tight Karatsuba loops, NTT butterflies), where an SMT sibling competes for the same execution port and adds no throughput.

### `FLYNNEL_SCHED_SMT=off|0|false`

The same as `FLYNNEL_SCHED_PHYSICAL_ONLY=on`. Any other value has no effect, since the default pool already uses the SMT siblings.

### `FLYNNEL_SCHED_PIN=on|1|true`

Pins each worker to a CPU: worker `i` binds to `core_ids[i % core_ids.len()]` from `core_affinity::get_core_ids()`.

Default: off, and any value other than `on`, `1` or `true` leaves it off. Pinning slows wall-clock time under concurrent system load, because a pinned worker cannot move to an idle CPU, so it suits a dedicated benchmark host or a strict-NUMA experiment.

### `FLYNNEL_SCHED_SMT_AS_IO=on|1|true`

Creates the SMT-sibling [`IoPool`](Sched-Module-Reference.md#io_pool) for work that is not compute.

Default: off; the pool is not created and `global_io_pool()` returns `None`.

When it is on, one worker per physical core parks on the SMT sibling and runs:

- Background calibration runs ([`spawn_calibration`](Sched-Module-Reference.md#spawn_calibration)).
- BLAKE3 verification of stripe outputs ([`VerifyChain::submit_chunk`](Sched-Module-Reference.md#verifychain)).
- Prefetch sweeps ([`prefetch_into_l2` / `prefetch_into_l3`](Sched-Module-Reference.md#prefetch)).
- Background memory zeroing ([`bg_zero::prepare`](Sched-Module-Reference.md#bg_zero)).
- The background steal-rate observer ([`spawn_observer`](Sched-Module-Reference.md#split_observer)).

Do not submit compute work to this pool: its workers run on the SMT siblings of the compute cores and compete for the same multiply and FMA units when both pools are busy.

### `FLYNNEL_SPIN_WINDOW_ROUNDS=N`

Sets the JEC sleep protocol's spin window: the yield rounds a sleepy worker spins before it locks the condvar. Read by [`src/sched/jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs).

Default: 500 rounds (about 500 us on a 16-thread Zen+ pool). A sweep of `[100, 150, 200, 300, 500, 800]` on a 12-thread Xeon Cascade Lake measured it as that host's best window: Heavy/100k medians of 6.81 ms at 100, 6.40 ms at 200, 6.34 ms at 500 and 6.35 ms at 800.

Setting this variable fixes the window and turns the adaptive controller off.

### `FLYNNEL_ADAPTIVE_SPIN=1`

Turns on the adaptive spin-window controller in [`src/sched/jec_sleep.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/jec_sleep.rs): when parks dominate (a bursty workload misses the window again and again) the controller shrinks the window toward its 8-round floor, and when rescues dominate it grows it back toward the default. The window never grows past the default, so a throughput workload is not slowed. The same as calling `set_spin_adaptive(true)` at startup. Only `1` turns it on.

Default: off, with the fixed 500-round window.

### `FLYNNEL_TRACE=on|1|true`

Traces scheduler events per thread, each with a TSC timestamp: dispatch enter and exit, leaf start and end, join push and wait begin and end, and on the external path the slot push, the caller's wait end, and the wrapped join's start and end on the worker. Read by [`src/sched/trace.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/trace.rs); `examples/trace_dispatch.rs` traces one dispatch of a given shape and writes every thread's rows to stderr.

Default: off. Tracing adds an atomic increment per event, so turn it on only to diagnose scheduler behavior.

### `FLYNNEL_TRACE_DISPATCH=<any value>`

Traces each `join_in_worker` call to stderr, accumulating three process-wide counters: `JOIN_CALL_COUNT` (calls), `JOIN_A_BODY_NS` (cycles spent in the `a` closure) and `JOIN_WAIT_NS` (cycles spent waiting after `a` returned). The wait fraction is `JOIN_WAIT_NS / (JOIN_A_BODY_NS + JOIN_WAIT_NS)`; a high fraction means dispatch overhead is the bottleneck. Read by [`src/sched/arena.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/arena.rs) through `dispatch_trace_enabled()`, which reads the variable once and caches it, so the hot path pays one load a call.

Default: off.

### `FLYNNEL_MODEL_REPORT=<any value>`

Reports to stderr a chunked walk that had a `task_overhead_ns` and still could not use the Tiny-Tasks model, so the overhead sized nothing and the split fell back to the caller's `min_leaf`. The model needs a per-item cost, stated by the caller or measured on the first items of the call; an overhead on its own does nothing.

A per-item cost without an overhead is not reported. That cost alone sets the tier, the inline collapse, the adaptive leaf floor and the seed depth, so such a plan is not doing nothing.

A line is printed whenever the `(items, task_overhead_ns)` shape differs from the last one reported, so a size sweep prints once per size rather than once per dispatch. Read by [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs) through `model_reporting()`, which reads it once.

Default: off.

### `FLYNNEL_SEED_DEPTH=<any value>`

Reports to stderr the leaf count the cost model targeted and the power of two the dispatch seeded instead (a target of 33 seeds 64), whenever the shape of items and per-item cost differs from the last one reported. The difference is what the caller pays in dispatch. Read once, by [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs).

Default: off.

### `FLYNNEL_SEED_HYSTERESIS=0`

Turns off seed-depth hysteresis, which makes a change of seed depth wait for a second reading that agrees before it takes effect. Only `0` turns it off; `set_seed_hysteresis` sets it from code, and `seed_hysteresis()` reports it.

Default: on.

### `FLYNNEL_HOST_PROFILE_NS=<dispatch>,<collapse>,<wake>`

Fixes the host dispatch profile at the three nanosecond counts given and skips the calibration. Read by [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs) in `calibrate_host_dispatch`.

For comparing this scheduler against one that does not measure its own dispatch cost. Without a fixed profile the two arms differ in whether they adapt as well as in how they schedule, and the ratio mixes the two; the same profile on both sides leaves only the scheduling difference, and the adaptive gain can then be reported separately.

All three fields are required, because fixing some and measuring the rest makes a profile that is neither. Zero is refused in any field, since a collapse threshold of zero is what marks a profile as not yet calibrated. A value that does not parse is reported on stderr and the host is measured instead, so a mistyped value is reported rather than used as some other value.

```sh
export FLYNNEL_HOST_PROFILE_NS=4000,12000,20000
```

```powershell
PS> $env:FLYNNEL_HOST_PROFILE_NS = '4000,12000,20000'
```

Default: unset, and the host is measured.

### `FLYNNEL_PROFILE_SAMPLES=<any value>`

Prints every sample behind each point of the host dispatch calibration to stderr: the minimum, the median, the maximum and the sorted samples. Read by [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs) in `measure_host_dispatch`, so it costs nothing outside the one calibration a process runs.

The profile reports the fastest of nine samples per point, which estimates the left tail rather than the center. This variable shows how far apart those are on a given host: on a Ryzen 7 2700 a serial point repeats to within a percent (4000 ns against a 4100 ns median), while a dispatched point reads 6200 ns against a 9600 ns median of the same nine samples.

The bias is deliberate. A median follows the heavy tail upward, and a high reading raises the collapse threshold and moves work off the pool: a median-based calibration measured a 38 700 ns dispatch cost and took the light 10k cell from 25.8 to 49.4 us. Under-estimating dispatch costs bounded overhead on work that did not need the pool; over-estimating it gives up the parallelism entirely.

Default: off.

### `FLYNNEL_LOCKLATCH_DIAGNOSE=1|true`

Logs each `LockLatch::wait()` entry and exit as the crate's notes: to stderr, or in a session that imported the PowerShell module, to the verbose stream of the module's commands. Read by [`src/sched/latch.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/latch.rs) through `locklatch_diagnose_enabled()`, which reads it once, so the wait path pays one load a call.

Default: off. For diagnosing how the external-dispatch fallback waits.

### `FLYNNEL_ENABLE_FLAT_FANOUT=<any value except 0, false or empty>`

Turns on the flat-fanout path in `reduce_chunks` ([`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs)). The default path is bisect only: the bench audit measured flat as slower for the measured `reduce_chunks` workloads, because each round's `external_dispatch` and `LockLatch` overhead dominates. For A/B experiments in the source.

The flat path runs only for a `reduce` that takes little time. To measure this, each of the first 16 calls of a source line folds a few items twice more and times one `reduce`, while this variable is set.

Default: off.

### `FLYNNEL_REDUCE_CHUNKS_CHUNKS=N`

Sets the `reduce_chunks` target chunk count, for the chunk-count investigation harness. Read by [`src/sched/par_iter.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/par_iter.rs); production callers do not set it.

Default: unset, and the plan sets the chunk count.

## Calibration

A process measures its host's dispatch cost once and, with the `persisted-calibration` feature (on by default), stores the result in a per-host table, so a later process reads it instead of measuring. Measured placement stores its readings in the same place.

### `FLYNNEL_CALIBRATION_DIR=<folder>`

The folder for the calibration table, created when the first table is written.

Default: `%LOCALAPPDATA%\flynnel\calibration` on Windows, and `$XDG_CACHE_HOME/flynnel/calibration` or `~/.cache/flynnel/calibration` elsewhere. Pointing it at an empty folder makes every reading start cold, so a run reads nothing that earlier processes on the host measured.

### `FLYNNEL_CALIBRATION_MAX_AGE_S=N`

How many seconds a stored calibration serves before a process measures again. `0` means no bound: a record then serves until the table's layout version changes. A value that does not parse is reported and the default used.

Default: 86 400 (one day).

### `FLYNNEL_SERVE_POLICY=spread|any|occupancy|spread:<per-mille>`

Which stored records a process serves instead of measuring:

- `spread`, the default: a record the trust check admits, which is one another draw has agreed with, so a new table serves from its third start.
- `any`: any record that was measured.
- `occupancy`: a record whose measuring thread was on a core for at least `FLYNNEL_OCCUPANCY_FLOOR_PER_MILLE` of its interval.
- `spread:<per-mille>`: the spread checked against the bound given rather than the default one.

A value that does not parse is reported, and the default policy runs.

### `FLYNNEL_OCCUPANCY_FLOOR_PER_MILLE=N`

The floor `occupancy` judges a record against, in parts per thousand. A value that does not parse is reported and the default used.

Default: 900. A quiet draw on the host measured read 998 to 999 and a loaded one 664 to 799.

### `FLYNNEL_OCCUPANCY=<any value>`

Reports each calibration to stderr: a measured draw with its occupancy and spread, or a record read from the table with its age, in the form `FLYNNEL_HOST_PROFILE_NS` takes, so a draw taken under known conditions can be fixed into a later process.

Default: off.

## Levers

Runtime switches for the mechanisms that handle a noisy host, defined in [`src/sched/levers.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/levers.rs). Each is one binary's two arms of an A/B, so a mechanism can be measured against the same code without it. An unset, empty, `0`, `off` or `false` value is off and anything else is on; for the four that default on, only an off value changes them.

| Variable | Default | Effect when on |
|----------|---------|----------------|
| `FLYNNEL_LEVER_ONCORE_SPREAD` | On | Takes the classifier's per-item spread from the thread's own clock instead of wall time, so descheduling does not read as irregular work; two thread-clock reads on each sampled leaf. |
| `FLYNNEL_LEVER_ALLOWED_WIDTH` | On | Caps a plan's worker count by the CPUs the process may use now, re-read every 250 ms, so a narrowed affinity mask or cgroup quota changes the sizing. |
| `FLYNNEL_LEVER_CALIBRATION_REFUSAL` | On | Declines to replace a stored calibration whose dispatch cost is cheaper than a new draw's; off, the newest draw replaces it. |
| `FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED` | On | Parks a join waiter whose spin budget is spent in the kernel, but only while a yield in the process has recently given its core away; otherwise it yields. |
| `FLYNNEL_LEVER_BATCH_WEIGHT` | Off | Weights a leaf batch by the share of its interval the pool spent on a core, so a contended batch counts for less. |
| `FLYNNEL_LEVER_SMT_WINDOW` | Off | Sets SMT from the window the site's classifier last read, rather than from its lifetime cv², which never decays. |
| `FLYNNEL_LEVER_LATCH_MONITOR` | Off | Waits for a foreign caller's latch through a spin floor, then bounded monitor waits on the latch's own cache line, then the park. |
| `FLYNNEL_LEVER_BACKEND_SPIN_MONITOR` | Off | Waits for a shared-memory backend's result with bounded monitor waits on the result cell's line after a floor of polls. |
| `FLYNNEL_LEVER_KERNEL_PHASE_SITES` | Off | Measures each phase of a declared kernel run through the PowerShell module at a site of its own, keyed by the kernel, the phase and the base-2 logarithm of the block size. |
| `FLYNNEL_LEVER_SPIN_MONITOR` | Off | Spends an idle worker's spin rounds in bounded monitor waits on the sleep coordinator's counters, on a host with MONITORX or WAITPKG. |
| `FLYNNEL_LEVER_JOIN_PARK` | Off | Parks every join waiter whose spin budget is spent in the kernel instead of yielding. |
| `FLYNNEL_LEVER_SLOT_PARK_NOW` | Off | Gives the outside caller's slot-wait parker no yield rounds, so it goes from the sleep handshake straight to the park. |
| `FLYNNEL_LEVER_WASM_LOCAL_STORE` | Off | Gives each thread a wasmtime store of its own per kernel, instantiated on that thread's first dispatch, instead of one shared store behind a lock. |

The measurements behind each default are on its function in `levers.rs`. To see which arm a process runs, print the switches beside the result:

{{< tabs >}}

{{< tab name="Rust" >}}

```rust {filename="levers.rs"}
fn main() {
    println!("{}", flynnel::sched::levers::describe());
}
```

```text {filename="Output"}
oncore_spread=true batch_weight=false smt_window=false allowed_width=true calibration_refusal=true latch_monitor=false backend_spin_monitor=false kernel_phase_sites=false spin_monitor=false join_park=false join_park_oversubscribed=true slot_park_now=false wasm_local_store=false spin_adaptive=false spin_window=500 serve_policy=Spread occupancy_floor=900
```

{{< /tab >}}

{{< tab name="Python" >}}

```python {filename="levers.py"}
from flynnel.sched import levers

print(levers.describe())
```

```text {filename="Output"}
oncore_spread=true batch_weight=false smt_window=false allowed_width=true calibration_refusal=true latch_monitor=false backend_spin_monitor=false kernel_phase_sites=false spin_monitor=false join_park=false join_park_oversubscribed=true slot_park_now=false wasm_local_store=false spin_adaptive=false spin_window=500 serve_policy=Spread occupancy_floor=900
```

{{< /tab >}}

{{< tab name="PowerShell" >}}

```powershell {filename="levers.ps1"}
Import-Module Flynnel

# A row for each switch: its name, the value in force, its variable and default.
Get-FlynnelLever | ForEach-Object { "$($_.Name)=$($_.Value)" }
```

```text {filename="Output"}
oncore_spread=true
batch_weight=false
smt_window=false
allowed_width=true
calibration_refusal=true
latch_monitor=false
backend_spin_monitor=false
kernel_phase_sites=false
spin_monitor=false
join_park=false
join_park_oversubscribed=true
slot_park_now=false
wasm_local_store=false
spin_adaptive=false
spin_window=500
serve_policy=spread
occupancy_floor=900
```

{{< /tab >}}

{{< /tabs >}}

The output above is a process with none of the variables set. `Set-FlynnelLever` writes a switch's variable and reads back the value in force, and warns when the switch had already been read; `FLYNNEL_SPIN_WINDOW_ROUNDS` and `FLYNNEL_ADAPTIVE_SPIN` are not levers in this sense, and `Set-FlynnelSpinWindow` and `Set-FlynnelSpinAdaptive` move them at any time.

## TPU JAX backend (feature `tpu-jax-reference`)

### `TPU_NAME`

Set by Google Cloud TPU VM images. `detect::tpu_available()` reads it as a sign that a TPU device is present. Flynnel never sets or writes it. `TpuJaxBackend` looks for `python3`, then `python`, on `PATH`.

## Detection probes

The detection helpers in `flynnel::backend::detect` read no variables besides `TPU_NAME`; they load shared libraries and look for device files. Each caches its result for the process: a probe runs once, or once per caller when first callers meet, and the first result stored is the one used.

## Quick reference

| Variable | Default | Effect |
|----------|---------|--------|
| `FLYNNEL_SCHED_WORKERS=N` | Logical CPUs per node | Sets the workers per NUMA node. |
| `FLYNNEL_SCHED_PHYSICAL_ONLY=on` | Off | Restricts the pool to physical cores. |
| `FLYNNEL_SCHED_SMT=off` | SMT on | The same as `FLYNNEL_SCHED_PHYSICAL_ONLY=on`. |
| `FLYNNEL_SCHED_PIN=on` | Off | Pins each worker to a CPU. |
| `FLYNNEL_SCHED_SMT_AS_IO=on` | Off | Creates the SMT-sibling IO pool. |
| `FLYNNEL_SPIN_WINDOW_ROUNDS=N` | 500 | Fixes the JEC sleep spin window and turns adaptation off. |
| `FLYNNEL_ADAPTIVE_SPIN=1` | Off | Turns on the adaptive spin-window controller. |
| `FLYNNEL_TRACE=on` | Off | Traces scheduler events. |
| `FLYNNEL_TRACE_DISPATCH=<any>` | Off | Traces each `join_in_worker` call to stderr. |
| `FLYNNEL_MODEL_REPORT=<any>` | Off | Reports a `task_overhead_ns` the Tiny-Tasks model could not use. |
| `FLYNNEL_SEED_DEPTH=<any>` | Off | Reports each shape's target and seeded leaf counts. |
| `FLYNNEL_SEED_HYSTERESIS=0` | On | Turns seed-depth hysteresis off. |
| `FLYNNEL_HOST_PROFILE_NS=d,c,w` | Unset, measured | Fixes the host dispatch profile and skips the calibration. |
| `FLYNNEL_PROFILE_SAMPLES=<any>` | Off | Prints every sample behind each calibration point to stderr. |
| `FLYNNEL_LOCKLATCH_DIAGNOSE=1` | Off | Logs each `LockLatch::wait()` as notes. |
| `FLYNNEL_ENABLE_FLAT_FANOUT=1` | Off | Turns on the flat-fanout path in `reduce_chunks`. |
| `FLYNNEL_REDUCE_CHUNKS_CHUNKS=N` | Unset | Sets the `reduce_chunks` target chunk count. |
| `FLYNNEL_CALIBRATION_DIR=<folder>` | Per-user cache | Sets the calibration table's folder. |
| `FLYNNEL_CALIBRATION_MAX_AGE_S=N` | 86 400 | Sets how long a stored calibration serves. |
| `FLYNNEL_SERVE_POLICY=<policy>` | `spread` | Sets which stored records a process serves. |
| `FLYNNEL_OCCUPANCY_FLOOR_PER_MILLE=N` | 900 | Sets the `occupancy` policy's floor. |
| `FLYNNEL_OCCUPANCY=<any>` | Off | Reports each calibration draw or read. |
| `FLYNNEL_LEVER_*` | See [Levers](#levers) | Turns one noisy-host mechanism on or off. |
| `TPU_NAME=...` | Not set by Flynnel | Signals a TPU to the detection probe. |
