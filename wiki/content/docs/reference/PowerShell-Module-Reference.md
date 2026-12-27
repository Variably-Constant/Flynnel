---
title: PowerShell Module Reference
weight: 10
---

This page lists every command of the Flynnel PowerShell module, with the objects and enumerations that the commands use. [Getting Started](Getting-Started.md) installs the module and runs a first command.

The module has 197 commands, 129 object types and 55 enumerations. Every command also has a shorter name with the prefix `Fly`. The tables show it in the column "Alias".

`Get-Help <command> -Full` shows the parameters of a command, what each one means, and examples.

## The host (9 commands)

What the scheduler reads before it sizes anything.

| Command | Alias |
|---|---|
| `Get-FlynnelCpuInfo` | `Get-FlyCpuInfo` |
| `Get-FlynnelTopology` | `Get-FlyTopology` |
| `Get-FlynnelNumaDistance` | `Get-FlyNumaDistance` |
| `Get-FlynnelNodeCpu` | `Get-FlyNodeCpu` |
| `Get-FlynnelLatencyTable` | `Get-FlyLatencyTable` |
| `Get-FlynnelHwClass` | `Get-FlyHwClass` |
| `Get-FlynnelCacheAllocation` | `Get-FlyCacheAllocation` |
| `New-FlynnelCacheReservation` | `New-FlyCacheReservation` |
| `Get-FlynnelConstant` | `Get-FlyConstant` |

Objects: `Flynnel.CpuInfo`, `Flynnel.Topology`, `Flynnel.NumaDistance`, `Flynnel.NodeCpus`, `Flynnel.LatencyTable`, `Flynnel.HwClassInfo`, `Flynnel.CacheAllocation`, `Flynnel.CacheReservation`, `Flynnel.Constant`.

Enumerations: `Flynnel.Vendor`, `Flynnel.NumaSource`, `Flynnel.ClusterSource`, `Flynnel.HwClass`.

`Get-FlynnelLatencyTable` is calibrated once per process by a ping-pong sweep and cached, so the first call in a session pays for the sweep and later calls do not.

A host with no resctrl is not an error: `Get-FlynnelCacheAllocation` comes back with `Supported` false and zero counts, because an absent row and an absent facility read alike to a script. `New-FlynnelCacheReservation` returns the ways when the reservation is released, disposed or collected, so a session that ends without releasing does not leave a class of service reserved.

`Get-FlynnelConstant` reads the crate's format and tuning constants, such as the calibration file's layout version and the routing gate's launch amortization factor, and the linear-algebra kernel text it embeds, by their names in the crate. A number comes back in `Value` and a text in `Text`; `-Name` takes wildcards, and a name without one that matches no constant is refused.

## Plans (6 commands)

A plan is the unit every other family takes. Each `With` method returns a fresh plan and leaves the one it was called on alone, so a base plan can be varied without being consumed.

| Command | Alias |
|---|---|
| `New-FlynnelPlan` | `New-FlyPlan` |
| `Update-FlynnelPlan` | `Update-FlyPlan` |
| `Resolve-FlynnelPlan` | `Resolve-FlyPlan` |
| `Get-FlynnelKBand` | `Get-FlyKBand` |
| `Get-FlynnelDispatchProfile` | `Get-FlyDispatchProfile` |
| `Invoke-FlynnelBackgroundScope` | `Invoke-FlyBackgroundScope` |

Objects: `Flynnel.JobPlan`, `Flynnel.ResolvedPlan`, `Flynnel.ProfileRow`, `Flynnel.StopFlag`.

Enumerations: `Flynnel.DispatchProfile`, `Flynnel.SchedTier`, `Flynnel.Variant`, `Flynnel.BisectVariant`, `Flynnel.DequeTier`, `Flynnel.LeafShape`, `Flynnel.CooperativeRouting`, `Flynnel.VariantRouting`, `Flynnel.WorkloadShape`.

A plan can be background work. `Update-FlynnelPlan -Background` sets the plan's `Background`, and `-Background:$false` clears it (the crate's [`JobPlan::in_background`](JobPlan-Reference.md#background-bool)).

A kernel run under such a plan stops at the first boundary that finds a foreground dispatch running on the pool: between leaves, or between the blocks a leaf runs one at a time. It then writes a non-terminating `FlynnelBackgroundStopped` error, category `OperationStopped`, in place of its output, since a phase with blocks unrun has no true result to write.

A racing arm under such a plan gives the stop as its refusal. The native chunk runner runs a background plan as a foreground one, because its v1 contract returns 0 only when every chunk ran.

A script can be background work. `Invoke-FlynnelBackgroundScope { ... }` runs a script with the work its commands put on the pool from the calling thread in the background lane, as the crate's `in_background_scope` does for Rust. The first kernel dispatch that stops ends the script there: its output is discarded and the command writes `FlynnelBackgroundStopped` in its place. A script that runs through writes its output.

Three kinds of work in a scope are not stopped part-way:

- The racing, accelerator, hybrid and linear-algebra commands run every leaf of their dispatches in the lane, so a race still starts every attempt together.
- The native chunk runner runs every chunk as foreground work, as its v1 contract fixes.
- A command run with `-AsJob` runs on a job's own thread, where its dispatches are foreground work.

Scopes nest, and a stop ends the innermost.

`-Until` takes a `Flynnel.StopFlag`, made with `[Flynnel.StopFlag]::new()` and set with `Raise()` and `Lower()`. Raising it stops the script's dispatches at their next boundary, as a foreground dispatch on the pool would. It is for foreground work the pool cannot see, such as a script in another runspace that makes no dispatch, and a scope's flag applies to the scopes inside it.

## The pool (13 commands)

The arena a plan dispatches into, and the dials that change how it waits.

| Command | Alias |
|---|---|
| `Start-FlynnelPool` | `Start-FlyPool` |
| `Get-FlynnelPool` | `Get-FlyPool` |
| `Get-FlynnelWorker` | `Get-FlyWorker` |
| `Get-FlynnelSpinWindow` | `Get-FlySpinWindow` |
| `Set-FlynnelSpinWindow` | `Set-FlySpinWindow` |
| `Set-FlynnelSpinAdaptive` | `Set-FlySpinAdaptive` |
| `Reset-FlynnelSpinStats` | `Reset-FlySpinStats` |
| `Get-FlynnelSplitMultiplier` | `Get-FlySplitMultiplier` |
| `Set-FlynnelSplitMultiplier` | `Set-FlySplitMultiplier` |
| `Reset-FlynnelSplitStats` | `Reset-FlySplitStats` |
| `Start-FlynnelSplitObserver` | `Start-FlySplitObserver` |
| `New-FlynnelIoPool` | `New-FlyIoPool` |
| `Get-FlynnelIoPool` | `Get-FlyIoPool` |

Objects: `Flynnel.Pool`, `Flynnel.WorkerStat`, `Flynnel.SpinState`, `Flynnel.SplitState`, `Flynnel.IoPool`.

Every dial here is process-wide. A script that changes one changes it for everything in the session that dispatches through this module's library. Each `Set-` command reads its value back and writes what is now in force, so a caller never has to assume the write landed.

`Get-FlynnelWorker` writes one row per worker in one call rather than one call per worker. The table runs past the pool's workers into the external slots a foreign thread pushes through; `IsWorker` tells them apart, and emitting them unmarked would give a caller a set of permanently idle workers that do not exist.

`Get-FlynnelSpinWindow` reports `TotalIdleYields` beside the window, so the counter and the window it is judged against come back together. It also reports how waiting workers end their waits: `ParkEvents` and `RescueEvents`, counted from the last `Reset-FlynnelSpinStats`, and `SelfRescues`, `SleeplessBackoffs` and `MonitorRounds`, counted from process start. `MonitorRounds` stays at zero unless the `spin_monitor` lever is on.

`Flynnel.Pool` has `ForegroundWaiting`: whether, at the read, a dispatch from a thread outside the pool with a plan not in the background is using the pool's workers, which is what a background plan's dispatch stops for. The pool's start-up calibration dispatches from a thread of its own, so it can read true while a pool is starting.

`Start-FlynnelSplitObserver` runs on the IO pool and resubmits itself each window, so without an IO pool it cannot start. The crate's own start is a silent no-op in that case; this warns instead, because a multiplier nothing is retuning reads exactly like one that is.

`Get-FlynnelIoPool` writes a warning and nothing when the process has no global IO pool, rather than an empty pool: an empty pool and an absent one are different states and a null result cannot say which.

`Measure-FlynnelFileHash -UseIoPool` reads its files on the threads of the process's own IO pool. The process has that pool when `FLYNNEL_SCHED_SMT_AS_IO` is set before the first dispatch. `Start-FlynnelSplitObserver` uses the same pool. No command submits work to a pool that you make with `New-FlynnelIoPool`, so the threads of such a pool stay idle.

## Kernels (18 commands)

The work that actually runs on the pool. Each takes an optional `-Plan`, and `-Verbose` reports the plan that ran the work, the workers it resolved to and its leaves per worker.

Arrays and numbers:

| Command | Alias |
|---|---|
| `Invoke-FlynnelMap` | `Invoke-FlyMap` |
| `Update-FlynnelArray` | `Update-FlyArray` |
| `Invoke-FlynnelZip` | `Invoke-FlyZip` |
| `Measure-FlynnelReduce` | `Measure-FlyReduce` |
| `Get-FlynnelPrefixSum` | `Get-FlyPrefixSum` |
| `Get-FlynnelHistogram` | `Get-FlyHistogram` |
| `Get-FlynnelDotProduct` | `Get-FlyDotProduct` |
| `Invoke-FlynnelSort` | `Invoke-FlySort`, `Sort-FlynnelArray`, `Sort-FlyArray` |

Files:

| Command | Alias |
|---|---|
| `Measure-FlynnelFileHash` | `Measure-FlyFileHash` |
| `Test-FlynnelFileHash` | `Test-FlyFileHash` |
| `Search-FlynnelFile` | `Search-FlyFile` |
| `Measure-FlynnelFileLine` | `Measure-FlyFileLine` |
| `Measure-FlynnelFileByte` | `Measure-FlyFileByte` |

Text:

| Command | Alias |
|---|---|
| `Search-FlynnelText` | `Search-FlyText` |
| `Measure-FlynnelTextCount` | `Measure-FlyTextCount` |
| `Split-FlynnelText` | `Split-FlyText` |
| `Update-FlynnelText` | `Update-FlyText` |

The pool's own primitives:

| Command | Alias |
|---|---|
| `Measure-FlynnelPrimitive` | `Measure-FlyPrimitive` |

Objects: `Flynnel.Reduction`, `Flynnel.HistogramBin`, `Flynnel.Histogram`, `Flynnel.FileHash`, `Flynnel.HashCheck`, `Flynnel.FileMatch`, `Flynnel.FileMeasure`, `Flynnel.TextMatch`, `Flynnel.TextMeasure`, `Flynnel.PrimitiveRun`.

Enumerations: `Flynnel.MapOp` (fourteen element-wise operations), `Flynnel.ZipOp` (six pairwise), `Flynnel.ReduceOp` (seven reductions), `Flynnel.TextTransform`, `Flynnel.Primitive`.

The declared kernels cut their own blocks and run them through one chunk runner, so none of them uses the pool's other primitives. `Measure-FlynnelPrimitive` runs one declared element operation through `reduce_chunks`, `for_each_chunk`, `for_each_chunk_indexed` or `collect_indexed` and writes the sum of the results, which is how a script measures the primitives against each other on one body.

The array commands take an array or a list of numbers of any type, one number, or an empty array. They calculate with `[double]` numbers. A command reads a `[double[]]` directly from the memory of the script, and converts an array of another number type, such as an `[int[]]`, in one step.

In an untyped array, such as `1..10`, every element is a separate object. When all of them are numbers of one type, .NET first copies them into a typed array. Otherwise the command converts them one after the other. [How To Pass Arrays Quickly](How-To-Pass-Arrays-Quickly.md) shows how to make a typed array and how much time it saves.

The file commands resolve a path as PowerShell does. A relative path starts from the current folder of the session, and a path can use a drive that `New-PSDrive` made. All of them but `Test-FlynnelFileHash` also take the files that `Get-ChildItem` writes, one file at a time. A file that could not be read gives an error with the path in `TargetObject`.

`Get-FlynnelHistogram` takes `-AsArray` to write bare counts instead of one `Flynnel.HistogramBin` record per bin. At 50,000 bins the record shape is the pipeline's cost, not the kernel's.

## Observation (14 commands)

The dispatch counters, the trace ring, the pool's leaf statistics, occupancy, call sites, and which shape the last reduce took.

| Command | Alias |
|---|---|
| `Get-FlynnelTraceState` | `Get-FlyTraceState` |
| `Set-FlynnelTraceState` | `Set-FlyTraceState` |
| `Get-FlynnelTrace` | `Get-FlyTrace` |
| `Get-FlynnelTraceEvent` | `Get-FlyTraceEvent` |
| `Clear-FlynnelTrace` | `Clear-FlyTrace` |
| `Request-FlynnelTraceFlush` | `Request-FlyTraceFlush` |
| `Get-FlynnelLeafStat` | `Get-FlyLeafStat` |
| `Reset-FlynnelLeafStat` | `Reset-FlyLeafStat` |
| `Measure-FlynnelOccupancy` | `Measure-FlyOccupancy` |
| `Get-FlynnelThreadTick` | `Get-FlyThreadTick` |
| `Get-FlynnelReducePath` | `Get-FlyReducePath` |
| `Get-FlynnelSpread` | `Get-FlySpread` |
| `Get-FlynnelCallSite` | `Get-FlyCallSite` |
| `Reset-FlynnelCallSite` | `Reset-FlyCallSite` |

Objects: `Flynnel.TraceState`, `Flynnel.TraceCounters`, `Flynnel.TraceEvent`, `Flynnel.LeafStats`, `Flynnel.Occupancy`, `Flynnel.Spread`, `Flynnel.CallSite`.

Enumerations: `Flynnel.NoReading`, `Flynnel.ReducePath`, `Flynnel.TraceEventKind`.

`Get-FlynnelReducePath` reports `Flat` or `Bisect` for a fold that the pool ran. It reports `Caller` for a fold on the calling thread, because the plan allows one worker or because the pool would not make the call shorter.

`Set-FlynnelTraceState` turns the trace ring on or off while the process runs, which an environment variable read once at start cannot do from inside the process. `Get-FlynnelTraceState` reports `EnabledBy`: the variable until a setter has run, and the command after.

`Get-FlynnelTraceEvent` reads the trace ring of the thread running the command, oldest event first, and leaves it as it was; `Clear-FlynnelTrace` empties it.

A dispatch is entered on the thread that runs it, so the ring contains the caller's side of the dispatches that thread entered: a slot push and the wait after it, the leaves it ran itself, any park the wait took. Each worker's ring is its own, and `Request-FlynnelTraceFlush` writes it to stderr.

Each event has one time: `Tsc`, the time-stamp counter, on x86-64, and `ElapsedNs`, nanoseconds since the process first read the trace clock, elsewhere. The other column is null.

`Get-FlynnelSpread` reports two statistics rather than one. The spread reads the extremes and one stalled sample moves it; the interquartile range reads the middle half and does not. A run with a wide spread and a narrow range was steady with an interruption in it, which is a different finding from one that was not steady.

`Get-FlynnelCallSite` is the per-location half: the scheduler stores a classifier per source location, so two callers of the same kernel with different workloads each get their own rather than averaging into one. `Reset-FlynnelCallSite` clears what they recorded, which is what lets two arms of a comparison run in the same process. It supports `-WhatIf` and prompts for confirmation first.

## Calibration (15 commands)

What the scheduler measured about this host, the settings it derived from those measurements, and how to make it measure again.

| Command | Alias |
|---|---|
| `Get-FlynnelCalibration` | `Get-FlyCalibration` |
| `Get-FlynnelClassThreshold` | `Get-FlyClassThreshold` |
| `Measure-FlynnelClassThreshold` | `Measure-FlyClassThreshold` |
| `Get-FlynnelHostDispatch` | `Get-FlyHostDispatch` |
| `Measure-FlynnelHostDispatch` | `Measure-FlyHostDispatch` |
| `Get-FlynnelKGating` | `Get-FlyKGating` |
| `Measure-FlynnelKGating` | `Measure-FlyKGating` |
| `Get-FlynnelSeedHysteresis` | `Get-FlySeedHysteresis` |
| `Set-FlynnelSeedHysteresis` | `Set-FlySeedHysteresis` |
| `Get-FlynnelWorkloadClass` | `Get-FlyWorkloadClass` |
| `Get-FlynnelHostStamp` | `Get-FlyHostStamp` |
| `Get-FlynnelCalibrationStore` | `Get-FlyCalibrationStore` |
| `Get-FlynnelCpuCalibration` | `Get-FlyCpuCalibration` |
| `Get-FlynnelAccelCalibration` | `Get-FlyAccelCalibration` |
| `Clear-FlynnelCalibrationStore` | `Clear-FlyCalibrationStore` |

Objects: `Flynnel.Calibration`, `Flynnel.ClassThresholds`, `Flynnel.ThresholdCalibration`, `Flynnel.HostDispatch`, `Flynnel.KGatingResult`, `Flynnel.HostStamp`, `Flynnel.CalibrationStore`, `Flynnel.CpuCalibration`, `Flynnel.AccelCalibration`.

Enumerations: `Flynnel.Source`, `Flynnel.KGating`, `Flynnel.AccelKind`, `Flynnel.WorkloadClass`.

`Get-FlynnelCalibration` reports all of it in one call.

The store is shared by every process on the host, so `Clear-FlynnelCalibrationStore` prompts for confirmation first and supports `-WhatIf`. It does not delete the file: other processes have it mapped, and it is cleared by publishing a zeroed record under the same writer lease and the same lock every reader uses.

A stored CPU record says what its trust verdict is made of. `IsTrustworthy` is `Samples` and `Confirmations` both above zero, not a spread test, because reproducibility is a property of two draws and no statistic over one draw's samples substitutes for a second draw agreeing. `OccupancyPerMille` is beside them: the spread says whether the samples agreed with each other, and only occupancy says whether they agreed on the wrong number because a neighbor was using half the machine.

## Rings (9 commands)

The scheduler's own in-process queues, each bound over a byte payload because a script has no Rust type to offer.

| Command | Alias | Shape |
|---|---|---|
| `New-FlynnelRing` | `New-FlyRing` | Multi-producer multi-consumer, both ends on one object. |
| `New-FlynnelSpscRing` | `New-FlySpscRing` | One producer, one consumer; no compare-and-swap on either side. |
| `New-FlynnelMpscRing` | `New-FlyMpscRing` | One shared ring behind n producers. |
| `New-FlynnelComposedMpsc` | `New-FlyComposedMpsc` | One dedicated ring per producer, read round-robin. |
| `New-FlynnelComposedMpmc` | `New-FlyComposedMpmc` | An n-by-m grid of dedicated rings. |
| `New-FlynnelInjector` | `New-FlyInjector` | The fork queue on its own, under the steal protocol. |
| `New-FlynnelNotifyRing` | `New-FlyNotifyRing` | A ring that wakes a parked consumer on every send. |
| `Send-FlynnelItem` | `Send-FlyItem` | Pipeline push. |
| `Receive-FlynnelItem` | `Receive-FlyItem` | Pipeline pop. |

Objects: `Flynnel.Ring`, `Flynnel.SpscProducer`, `Flynnel.SpscConsumer`, `Flynnel.MpscProducer`, `Flynnel.MpscConsumer`, `Flynnel.ComposedConsumer`, `Flynnel.GridProducer`, `Flynnel.GridConsumer`, `Flynnel.Injector`, `Flynnel.NotifySender`, `Flynnel.NotifyReceiver`, `Flynnel.PushOutcome`, `Flynnel.PopOutcome`, `Flynnel.RingStat`, `Flynnel.Rings`.

The statics of `Flynnel.Rings` build the shapes that come as several objects, in the order their `New-` command writes them, so `$p, $c = [Flynnel.Rings]::Spsc(1024)` unpacks as `New-FlynnelSpscRing -Capacity 1024` does.

Enumerations: `Flynnel.PushKind`, `Flynnel.PopKind`, `Flynnel.RingRole`, `Flynnel.RingKind`.

Methods on a push side: `Push`, `PushMany`, `Stat`. On a pop side: `Pop`, `PopMany`, `Stat`. A ring or an injector, which drives both ends, also has `Len`, `IsEmpty` and `IsFull`. A notify sender adds `Shutdown`. Every handle has `Id`, `Role`, `Kind` and, where it is one of a set, `Index`. `Kind` names the object's class, and it is what `Send-FlynnelItem` and `Receive-FlynnelItem` read to find the handle inside whichever of the eleven they are passed.

A ring refuses; it does not park. A full ring returns the item and the caller retries, backs off or drops it. A push returns `Accepted`, and a refused push also returns the item it refused, so a full ring costs a retry and never costs data, including through `Send-FlynnelItem`, which writes a refused item back to the pipeline instead of dropping it.

A batch stops at the first refusal rather than skipping past it, because a ring is ordered and continuing would deliver later items ahead of an earlier one. The outcomes come back one per item attempted, so their count says how far it got.

The blocking forms are not bound. `push_blocking`, `pop_blocking`, `Injector::push`, `NotifySender::send` and `NotifyReceiver::recv` each wait inside Rust with no way to see the pipeline's stopping flag; a script calling one would hang a host that Ctrl-C cannot interrupt, and `push_blocking` on a ring nobody drains spins forever by construction. The try-forms are what is bound.

`PopKind.Closed` is declared and never returned. A notify hub's shutdown flag is private and has no reader, and the one call that would distinguish a closed hub from an empty one is a send, which on a live hub enqueues the probe and delivers a phantom item to whichever consumer takes it first. So an exhausted hub reads `Empty`, and a script sees the shutdown only through its own `Shutdown` call or a send that returns `Closed`.

`DepthKnown` on a stat row says whether `Depth`, `IsEmpty` and `IsFull` mean anything for that shape. Only the general ring, the injector and the notify handles expose a reader for the ring behind them; on the rest a zero depth would otherwise read as an empty ring.

An SPSC producer and consumer have a `Cell` cursor and no synchronization because the crate expects exactly one thread on each. Each ring object contains its handle and admits one call into it at a time, so a second runspace calling the same object waits for the first call to return, and the one-thread-at-a-time contract stays true however many runspaces share an object. A batch takes the object's lock for the whole batch. The two ends come back as two objects so a producer and a consumer can run on two threads at once.

## Backends and accelerator ops (12 commands)

What devices this host has, where an operation would run, one dispatch of the crate's linear-algebra accelerator ops, and accelerator ops a script registers.

| Command | Alias | Description |
|---|---|---|
| `Get-FlynnelBackend` | `Get-FlyBackend` | A row per backend kind, on every host. |
| `Test-FlynnelBackend` | `Test-FlyBackend` | Runs the probe now rather than at startup. |
| `Get-FlynnelCudaDevice` | `Get-FlyCudaDevice` | A row per CUDA device the driver counts, read without a context. |
| `Get-FlynnelWgpuAdapter` | `Get-FlyWgpuAdapter` | A row per adapter wgpu lists on the host, read without opening a device. |
| `Get-FlynnelAccelOp` | `Get-FlyAccelOp` | Every registered operation and its bindings, or those `-Name` matches. |
| `Get-FlynnelAccelTarget` | `Get-FlyAccelTarget` | Where one would route under a plan. |
| `New-FlynnelAccelDevice` | `New-FlyAccelDevice` | Owns a device's accelerator context while the object exists. |
| `Invoke-FlynnelAccelOp` | `Invoke-FlyAccelOp` | One batched GEMM, eigen or SVD, routed by the op's measured placement. |
| `Register-FlynnelAccelOp` | `Register-FlyAccelOp` | Registers an op whose CPU side is a script block. |
| `Unregister-FlynnelAccelOp` | `Unregister-FlyAccelOp` | Unregisters it now rather than when its object goes. |
| `Set-FlynnelAccelKernel` | `Set-FlyAccelKernel` | Binds a kernel to an op on one backend. |
| `Invoke-FlynnelUserAccelOp` | `Invoke-FlyUserAccelOp` | One dispatch of a script's op, routed by its measured placement. |

Objects: `Flynnel.Backend`, `Flynnel.BackendProbe`, `Flynnel.CudaDevice`, `Flynnel.WgpuAdapter`, `Flynnel.AccelOp`, `Flynnel.AccelTarget`, `Flynnel.AccelDevice`, `Flynnel.AccelRun`, `Flynnel.UserAccelOp`, `Flynnel.AccelDispatch`.

Enumerations: `Flynnel.BackendKind`, `Flynnel.AccelSide`.

A device context exists as long as something references it. A context is one CUDA device's backend, registered, and the crate's three linear-algebra ops, registered and bound to it.

A `Flynnel.AccelDevice` references one until it is disposed or collected; `Invoke-FlynnelAccelOp` without `-Device` references one for its own duration. Every reference to one device shares one context.

When the last lets go, the ops are unregistered and their slots go back, and the backend is unregistered and dropped, so `Get-FlynnelAccelOp` and the `Registered` column of `Get-FlynnelBackend` show the context exactly while it exists. On a host with no CUDA driver the context contains the ops alone and every dispatch runs the CPU implementation.

One dispatch, routed by what the op's site has measured. `Invoke-FlynnelAccelOp` uploads the operands into the backend's own device buffers for the call, so a script never sees a device address and no GPU peer is needed.

A size bucket nothing has dispatched races: the kernel runs, then the CPU implementation, and the `Flynnel.AccelRun` row contains both times and `MaxAbsDifference` between the two results. A warm bucket runs on the side that measured faster, and races again on the site's re-probe cadence.

`ResultFrom` says whose result `Values`, `Vectors` and `U` contain. Each op records its measurements at a site of its own per device; a `-Plan` with its own site records them there.

An absent device is a row, never a missing row. The module ships with every backend feature on, so the code for each is present everywhere and absence is always a runtime fact.

`-Name` takes a text or a pattern. `Get-FlynnelAccelOp -Name gemm` lists every operation whose name contains `gemm`. A name with a wildcard character is matched against the whole name as `-like` matches it, without regard to case, so `Get-FlynnelAccelOp -Name 'flynnel.linalg.*'` lists the three linear-algebra ops while a device context has them registered.

`Uuid` and `Luid` name a CUDA device to another API. `Uuid` contains the sixteen bytes Vulkan reports as a physical device's `deviceUUID`, null where the driver gives none; `Luid` contains the eight bytes of the LUID D3D12 and DXGI report for an adapter, null outside Windows. They find the device that made a buffer or semaphore for `Import-FlynnelGpuBuffer` or `Import-FlynnelGpuSemaphore`.

Registered, Available and Detected are three questions. Registered is whether an implementation is in the process registry; Available is whether the host's probe found the runtime; Detected is whether the crate's own sweep listed it. They come apart in both directions: a CUDA runtime loads on a machine with no card, and a consumer-registered backend is registered with no probe having passed. Each row also includes the text of what its probe looked at.

A capability of zero is not a capability. An unregistered backend has no implementation to read them from, so its capability columns are zeros; `CapabilitiesKnown` separates that from a measured zero, which the CPU backend genuinely has for host-to-device bandwidth.

`Register-FlynnelWgpuDevice`, `Register-FlynnelWasmBackend` and `Register-FlynnelJaxBackend` each register a backend that a script started. There is no cmdlet that registers a backend implementation of a script's own, since `register_backend` takes an `Arc<dyn DispatchBackend>`. The ops a device context registers are the crate's own linear-algebra ops, which stay registered for the context's lifetime.

An accelerator op of a script's own. `Register-FlynnelAccelOp` registers an op whose CPU side is a script block, and the op stays registered until its `Flynnel.UserAccelOp` is disposed or collected, or `Unregister-FlynnelAccelOp` takes it back.

`Set-FlynnelAccelKernel` binds a kernel to it on one backend. The kernel is source or a module's bytes, compiled on the backend registered under `-Kind` and `-DeviceId`, or a `Flynnel.WgpuKernel` whose device is the backend registered under its id.

`Invoke-FlynnelUserAccelOp` dispatches it once. The script runs on the pipeline thread inside the dispatch, with the count and `-CpuArguments`; the kernel receives `-Arguments` by position, as `Invoke-FlynnelWgpuKernel -Count` passes them.

A cold size bucket races, running the kernel and then the script, so the two must leave the same result and tolerate running one after the other. An error the script raises is raised after the `Flynnel.AccelDispatch` row is written.

## The wgpu device (11 commands)

A GPU or a software device wgpu opens, through Vulkan, Metal, Direct3D 12 or OpenGL ES: its buffers, kernels compiled from WGSL or SPIR-V, and launches. `Get-FlynnelWgpuAdapter` lists what can be opened.

| Command | Alias | Description |
|---|---|---|
| `New-FlynnelWgpuDevice` | `New-FlyWgpuDevice` | Opens an adapter as a device and measures its launch latency, upload rate and submit cost. |
| `Set-FlynnelWgpuDevice` | `Set-FlyWgpuDevice` | Sets whether its launches that do not wait are submitted on the calling thread or on a submission thread. |
| `Register-FlynnelWgpuDevice` | `Register-FlyWgpuDevice` | Puts it in the process's backend registry under its id. |
| `Unregister-FlynnelWgpuDevice` | `Unregister-FlyWgpuDevice` | Takes it out, if it is still the backend registered there. |
| `Wait-FlynnelWgpuDevice` | `Wait-FlyWgpuDevice` | Waits until the work submitted so far has finished. |
| `Get-FlynnelWgpuLimit` | `Get-FlyWgpuLimit` | A row per limit it was opened with, or those `-Name` matches. |
| `New-FlynnelWgpuBuffer` | `New-FlyWgpuBuffer` | Allocates memory on it, and with `-Data` copies an array of numbers into the memory. |
| `Write-FlynnelWgpuBuffer` | `Write-FlyWgpuBuffer` | Writes an array of numbers into a buffer. |
| `Read-FlynnelWgpuBuffer` | `Read-FlyWgpuBuffer` | Reads a buffer back as one array of the type that `-As` names. |
| `New-FlynnelWgpuKernel` | `New-FlyWgpuKernel` | Compiles a kernel from WGSL or SPIR-V and reads what it declares. |
| `Invoke-FlynnelWgpuKernel` | `Invoke-FlyWgpuKernel` | Launches a kernel, by name or by position. |

Objects: `Flynnel.WgpuDevice`, `Flynnel.WgpuLimit`, `Flynnel.WgpuBuffer`, `Flynnel.WgpuKernelBinding`, `Flynnel.WgpuKernel`, `Flynnel.WgpuLaunch`.

Enumerations: `Flynnel.WgpuSubmitMode`, `Flynnel.NumberType`.

`-Data` and `-Immediates` take an array of numbers of one type, such as `[float[]]` or `[uint32[]]`, and copy its bytes unchanged. An untyped array, such as `1..10`, is refused unless every value in it is a `[byte]`. Cast it to the type that the kernel reads: `[uint32[]] (1..10)`. `-As` names the type of the array that a read returns, one of the ten values of `Flynnel.NumberType`: `Byte`, `SByte`, `Int16`, `UInt16`, `Int32`, `UInt32`, `Int64`, `UInt64`, `Single` and `Double`. Without `-As` the array is a `[byte[]]`.

A device closes with the last object that references it. A `Flynnel.WgpuBuffer` and a `Flynnel.WgpuKernel` each reference the device that made them, so a device stays open after its own object goes while any of them exists. Dispose them, or let them be collected. WARP takes one device at a time, and a second `New-FlynnelWgpuDevice` on it is refused until they are gone. A registration lasts until `Unregister-FlynnelWgpuDevice` or until the device object goes, whichever is first.

A launch by name takes `-Binding`, which maps each binding the kernel uses, by its variable name or `group:binding`, to a resource:

| Value | Binds |
|---|---|
| A `Flynnel.WgpuBuffer` | The whole buffer. |
| A table of `Buffer`, `Size` and `Offset` if it is not 0 | That part of it, the offset a multiple of the device's alignment for the binding's kind, which `Get-FlynnelWgpuLimit` reads. |
| An array of numbers of one type | A copy made for this launch, zero-filled to what the binding needs. |

The size is `-Invocations`, rounded up to whole workgroups, `-Workgroups`, or `-IndirectBuffer` with `-IndirectOffset`, whose buffer was made with `-Indirect` and contains three u32 counts. Fewer than three numbers leave the other axes at 1. `-Immediates` is the immediate data the kernel reads, from its first byte, and zeros fill the rest.

A launch by position takes `-Count` with `-Arguments`, and launches as a dispatch through the backend trait does. Buffers and arrays of numbers bind in the kernel's group, then binding order, and `[int]`, `[uint32]`, `[long]`, `[uint64]`, `[single]` and `[double]` values fill its immediate data in order. Count is the invocations in x.

A launch waits with no timeout unless `-NoWait` says otherwise. After `-NoWait`, `Wait-FlynnelWgpuDevice` or a read of a buffer waits. `-Timed` reads how long the device spent in the pass into `DeviceNs`, which stays null on a device with no timestamp queries, and it cannot take `-NoWait`. `-AsJob` runs the launch and its wait as a job.

A kernel goes to the driver as written. A kernel that faults or hangs the device can lose it, and a lost device refuses every later call on it. A kernel stays compiled until the device closes, and a device can have 1024 of them.

## WebAssembly (9 commands)

Functions of WebAssembly modules, which run inside the PowerShell process. One command calls a function once, or once for each number of an array on Flynnel's workers. [How To Run WebAssembly Functions](How-To-Run-WebAssembly-Functions.md) has complete examples.

| Command | Alias | Description |
|---|---|---|
| `New-FlynnelWasmBackend` | `New-FlyWasmBackend` | Starts WebAssembly in this process. |
| `Register-FlynnelWasmBackend` | `Register-FlyWasmBackend` | Puts it in the process's backend registry under its id. |
| `Unregister-FlynnelWasmBackend` | `Unregister-FlyWasmBackend` | Takes it out, if it is still the backend registered there. |
| `New-FlynnelWasmKernel` | `New-FlyWasmKernel` | Compiles a module and returns one of its functions. |
| `Invoke-FlynnelWasmKernel` | `Invoke-FlyWasmKernel` | Calls the function once, or once for each number of an array, and writes what it returns. |
| `New-FlynnelWasmInstance` | `New-FlyWasmInstance` | Makes a copy of the module with a memory of its own. |
| `Write-FlynnelWasmInstance` | `Write-FlyWasmInstance` | Copies an array of numbers into that memory. |
| `Invoke-FlynnelWasmInstance` | `Invoke-FlyWasmInstance` | Calls a function of the copy and writes what it returns. |
| `Read-FlynnelWasmInstance` | `Read-FlyWasmInstance` | Copies numbers out of that memory, as one array of the type that `-As` names. |

Objects: `Flynnel.WasmBackend`, `Flynnel.WasmKernel`, `Flynnel.WasmInstance`.

Enumeration: `Flynnel.WasmType`.

`New-FlynnelWasmKernel` takes the file of the module with `-Path`, or its bytes with `-Module`. The properties `Parameters` and `Results` show the type of each number that the function takes and returns: `I32`, `I64`, `F32` or `F64`. The command refuses a module that needs functions of its host, and a function that takes or returns anything else than these numbers.

`Invoke-FlynnelWasmKernel -Arguments` calls the function once and writes each number that it returns. With `-InputObject`, the command makes these calls:

| `-InputObject` | Calls |
|---|---|
| An array of numbers | One call for each number, which is the function's first argument. |
| A list of arrays, such as `$a, $b` | One call for each position, with the number that each array has there. The arrays have the same length, and a single number in the list is the same in every call. |
| One number | One call, as with `-Arguments`. |

`-Arguments` then gives the parameters after those, which are the same in every call. The results come back as one typed array in the order of the input. A function that is called this way returns one number. The calls run on several copies of the module, so the function must not use what an earlier call left in the memory of the module.

A number of any type is converted to the type of its parameter. A number that does not fit, such as 2.5 for an `I32`, is refused before the function runs. WebAssembly has one type for signed and unsigned integers. The results are signed, and `-Unsigned` returns them as unsigned.

A function that takes an array reads the array from the memory of its module. `Write-FlynnelWasmInstance` copies a typed array to the byte `-Offset` of a copy's memory. `Invoke-FlynnelWasmInstance` calls the function with the position and the length of the array. `Read-FlynnelWasmInstance` copies the results out.

## JAX (5 commands)

Python functions that JAX compiles for the processor, a graphics card or a TPU. JAX runs in a Python process of its own, which is the first `python3` or `python` of the `PATH` that can import JAX. The process ends when the backend's object and all of its kernels are disposed or collected.

| Command | Alias | Description |
|---|---|---|
| `New-FlynnelJaxBackend` | `New-FlyJaxBackend` | Starts JAX in a Python process of its own. |
| `Register-FlynnelJaxBackend` | `Register-FlyJaxBackend` | Puts it in the process's backend registry under its id. |
| `Unregister-FlynnelJaxBackend` | `Unregister-FlyJaxBackend` | Takes it out, if it is still the backend registered there. |
| `New-FlynnelJaxKernel` | `New-FlyJaxKernel` | Registers a Python function, from its source or from a file. |
| `Invoke-FlynnelJaxKernel` | `Invoke-FlyJaxKernel` | Calls the function with numbers and arrays, and writes what it returns. |

Objects: `Flynnel.JaxBackend`, `Flynnel.JaxKernel`.

The first parameter of the Python function is the `-Count` of the call, and the others are its `-Arguments`. An argument is a number, an array such as a `[float[]]` or a `[float[,]]`, or an array of arrays that have the same length. The command writes each array or number that the function returns. An array with several dimensions comes back as a .NET array with those dimensions, so `$table[1, 2]` is the third number of the second row.

JAX uses 32-bit numbers by default, and a `[double[]]` or a `[long[]]` is refused then. Cast it to `[float[]]` or `[int[]]`, or start the source with `jax.config.update("jax_enable_x64", True)`. One `[double]` number takes the type of the array that the function combines it with.

## Hybrid (4 commands)

The CPU half and the device half of one call, and what the scheduler records from running them.

| Command | Alias | Shape |
|---|---|---|
| `Measure-FlynnelHybridJoin` | `Measure-FlyHybridJoin` | Two halves concurrently at a fixed share. |
| `Measure-FlynnelHybridPlacement` | `Measure-FlyHybridPlacement` | The side this call site measured as faster. |
| `Measure-FlynnelHybridSplit` | `Measure-FlyHybridSplit` | A range divided by measured per-item cost. |
| `Measure-FlynnelHybridPipeline` | `Measure-FlyHybridPipeline` | A three-stage CPU-device-CPU pipeline. |

Objects: `Flynnel.HybridJoin`, `Flynnel.HybridPlacement`, `Flynnel.HybridSplit`, `Flynnel.HybridPipeline`.

Enumeration: `Flynnel.Placement`.

These measure; they do not transform your data. A hybrid shape splits one call between the calling thread and one backend thread, and `Invoke-FlynnelMap` puts the whole pool on the same work. The work these run is declared and synthetic, sized by `-Count` and weighted by `-Repetitions`, and nothing crosses the boundary but the report.

With no device registered the backend half is the CPU backend. Both halves still run concurrently and the timings are real; every row includes `BackendIsCpu` so a reading taken that way is never read as a device measurement.

Racing is the calibration. A cold size bucket runs both sides and times each, and a warm bucket runs only the cheaper one. A warm bucket races again after 32 calls, multiplied by how many times slower the slower side was, so the model follows a change in the workload or in the load on the device. A bucket pays double work once rather than needing an offline pass.

The measured state belongs to the cmdlet, not to your script. The site is this module's own source location, so every caller in a session shares one per size bucket. `Get-FlynnelCallSite` reads it and `Reset-FlynnelCallSite` clears it.

A cold size does not start even. `Measure-FlynnelHybridSplit` reads the site's overall ratio at a size it has no data for, so an even first share means the site as a whole is even.

The model records per-item cost as a whole number of nanoseconds, so at the default of one repetition both sides truncate to the same integer and no difference can be resolved. `-BackendRepetitions` makes the backend side dearer per item, which is how the model can be seen to respond on a host with no device.

A call more than twice as dear per item as a side's figure counts only when the next call is that dear too, so a lone stalled call leaves the share where it was, and a side that has become dearer moves it one call late.

## The GPU peer (7 commands)

The GPU joins the scheduler as a shared-memory peer over a driver-registered mapped region.

| Command | Alias | Description |
|---|---|---|
| `Get-FlynnelPeerWatchdog` | `Get-FlyPeerWatchdog` | What bounds a piece of device work, on any host. |
| `Get-FlynnelWavePlan` | `Get-FlyWavePlan` | Which frontier a wave should use. |
| `Get-FlynnelLinalgMethod` | `Get-FlyLinalgMethod` | Which method a decomposition of this size and batch takes. |
| `New-FlynnelGpuPeerConfig` | `New-FlyGpuPeerConfig` | The settings a peer starts from. |
| `New-FlynnelGpuPeer` | `New-FlyGpuPeer` | Starts the peer. |
| `Get-FlynnelGpuPeer` | `Get-FlyGpuPeer` | The live peer, or a row saying there is none. |
| `Remove-FlynnelGpuPeer` | `Remove-FlyGpuPeer` | Tears it down now. |

Objects: `Flynnel.PeerWatchdog`, `Flynnel.WavePlan`, `Flynnel.LinalgChoice`, `Flynnel.GpuPeerConfig`, `Flynnel.GpuPeer`.

Enumerations: `Flynnel.DriverModel`, `Flynnel.Frontier`, `Flynnel.LinalgOp`, `Flynnel.LinalgMethod`, `Flynnel.JacobiShape`.

Three of these need no device. The watchdog reading is the driver model and the registry, the wave planner is a cost model over numbers the caller supplies, and the linalg method is set from the size and the batch. All three give the same result on a machine with no card, which is what makes them the ones a script can rely on before a peer exists.

A failed read is treated as covered. Where the driver model or the TDR setting cannot be read, the documented delay is taken and `Basis` says which read failed. The direction is deliberate: a watchdog that is present and treated as absent ends in a device reset, while one treated as present only shortens slices.

`DelayNs` is null, never zero. A bound of two seconds and no bound at all must not be the same column value, and `Applies` is what a script branches on.

One peer per process. It owns a device context, a mapped region and a resident kernel; a start made while one runs is refused. Teardown is a cmdlet rather than a Dispose on a handle, because a handle released by the garbage collector would free a device context at a moment the script does not control.

Starting a peer replaces a caller's own CUDA context. The peer works on the device primary context. `DisplacedForeignContext` says when that happened, so a consumer sees it here rather than at a launch far from the cause.

The team width is clamped to the device. A team wider than the device loses ranks at its barrier. `TeamSize` is what ran, `BlocksPerLaneRequested` is what was requested, and `TeamNarrowed` says whether the clamp fired.

A start serves the device's stored calibration when a probe agrees with it. `CalibrationServed` says whether it did. `StoredLaunchNs` and `StoredRttMedianNs` are the stored record's medians and `ProbeLaunchNs` and `ProbeRttMedianNs` the probe's, each null where nothing was read.

The resident pool is compressible up to 256 MiB. On a device that offers generic compression, a pool of at most 256 MiB is compressible memory, and a larger one is with `-CompressLargePool`. `PoolCompressed` says which.

## The GPU device (46 commands)

Work on the running peer: ops on its lanes, buffers resident on the device, buffers and semaphores another API exported, the poller, L2 persistence, device memory, waves, kernels launched across the whole device, a buffer mirrored between host and device, and batched linear algebra.

| Command | Alias | Description |
|---|---|---|
| `Submit-FlynnelGpuOp` | `Submit-FlyGpuOp` | Submits a payload or a resident buffer to a built-in op or a user op. |
| `Wait-FlynnelGpuOp` | `Wait-FlyGpuOp` | Waits on a ticket, reads its result and frees its slot. |
| `Test-FlynnelGpuOp` | `Test-FlyGpuOp` | Whether a ticket has completed, without waiting. |
| `Get-FlynnelGpuLane` | `Get-FlyGpuLane` | Each lane's team and outstanding tickets. |
| `New-FlynnelGpuResident` | `New-FlyGpuResident` | Copies an array of numbers into the resident pool. |
| `Write-FlynnelGpuResident` | `Write-FlyGpuResident` | Overwrites a resident buffer. |
| `Read-FlynnelGpuResident` | `Read-FlyGpuResident` | Reads a resident buffer back as one array of the type that `-As` names. |
| `Remove-FlynnelGpuResident` | `Remove-FlyGpuResident` | Frees a resident buffer. |
| `New-FlynnelGpuRecipe` | `New-FlyGpuRecipe` | Pins bytes a user op computes on the device from resident buffers. |
| `Get-FlynnelGpuRecipe` | `Get-FlyGpuRecipe` | What a recipe's op has shown and what its calls route by. |
| `Remove-FlynnelGpuRecipe` | `Remove-FlyGpuRecipe` | Forgets what was measured for a recipe's op. |
| `Import-FlynnelGpuBuffer` | `Import-FlyGpuBuffer` | Maps a buffer D3D12 or Vulkan exported as a resident buffer. |
| `Copy-FlynnelGpuResident` | `Copy-FlyGpuResident` | Copies a pool buffer into an imported one, as an op on its lane. |
| `Import-FlynnelGpuSemaphore` | `Import-FlyGpuSemaphore` | Imports a fence or timeline semaphore D3D12 or Vulkan exported. |
| `Send-FlynnelGpuSignal` | `Send-FlyGpuSignal` | Sets an imported semaphore to a value. |
| `Remove-FlynnelGpuSemaphore` | `Remove-FlyGpuSemaphore` | Releases an imported semaphore. |
| `Suspend-FlynnelGpuPoller` | `Suspend-FlyGpuPoller` | Pauses the poller. |
| `Resume-FlynnelGpuPoller` | `Resume-FlyGpuPoller` | Lets it relaunch. |
| `Get-FlynnelGpuL2` | `Get-FlyGpuL2` | The device's L2-persistence ceilings. |
| `Measure-FlynnelGpuL2` | `Measure-FlyGpuL2` | A hot set re-read with and without persisting. |
| `Get-FlynnelGpuMemory` | `Get-FlyGpuMemory` | The device's memory in use by every process. |
| `New-FlynnelGpuWave` | `New-FlyGpuWave` | Creates a wave in a resident span. |
| `Submit-FlynnelGpuWave` | `Submit-FlyGpuWave` | Runs a slice of a wave through a user op. |
| `Measure-FlynnelGpuWaveCost` | `Measure-FlyGpuWaveCost` | Measures what waves cost on this device and stores it. |
| `Get-FlynnelGpuWave` | `Get-FlyGpuWave` | What a wave's header records. |
| `Get-FlynnelGpuWaveBlock` | `Get-FlyGpuWaveBlock` | Each block of a wave's team. |
| `Get-FlynnelGpuWaveRow` | `Get-FlyGpuWaveRow` | Each row of a wave's reorder buffer. |
| `Add-FlynnelGpuWaveSegment` | `Add-FlyGpuWaveSegment` | Links segments into a wave from the host. |
| `Set-FlynnelGpuWaveSegment` | `Set-FlyGpuWaveSegment` | Reports host-run segments into its reorder buffer. |
| `Get-FlynnelGpuWaveCost` | `Get-FlyGpuWaveCost` | What waves cost on this device, where measured. |
| `Remove-FlynnelGpuWave` | `Remove-FlyGpuWave` | Frees a wave's span. |
| `New-FlynnelGpuWideKernel` | `New-FlyGpuWideKernel` | Compiles CUDA C with NVRTC, or loads PTX, for a launch across the whole device. |
| `Invoke-FlynnelGpuWideKernel` | `Invoke-FlyGpuWideKernel` | Launches one over resident buffers and u32 scalars. |
| `Wait-FlynnelGpuWideKernel` | `Wait-FlyGpuWideKernel` | Waits for every wide launch queued so far. |
| `Remove-FlynnelGpuWideKernel` | `Remove-FlyGpuWideKernel` | Removes a wide kernel from the peer. |
| `New-FlynnelGpuMirror` | `New-FlyGpuMirror` | A buffer stored on whichever side last worked on it. |
| `Invoke-FlynnelGpuMirror` | `Invoke-FlyGpuMirror` | One measured step over a mirror, on host or device. |
| `Read-FlynnelGpuMirror` | `Read-FlyGpuMirror` | A mirror's current numbers, as one array of the type that `-As` names. |
| `Remove-FlynnelGpuMirror` | `Remove-FlyGpuMirror` | Frees a mirror. |
| `Invoke-FlynnelGpuGemm` | `Invoke-FlyGpuGemm` | A batch of matrix products: exact, Ozaki or split with the CPU. |
| `Invoke-FlynnelGpuEigen` | `Invoke-FlyGpuEigen` | A batch of symmetric eigendecompositions. |
| `Invoke-FlynnelGpuSvd` | `Invoke-FlyGpuSvd` | A batch of thin singular value decompositions. |
| `Invoke-FlynnelGpuLu` | `Invoke-FlyGpuLu` | A batch of LU factorizations, with each determinant. |
| `Invoke-FlynnelGpuSolve` | `Invoke-FlyGpuSolve` | Solves or inverts from those factorizations. |
| `Invoke-FlynnelGpuEinsum` | `Invoke-FlyGpuEinsum` | A batched einsum over one or two operands. |
| `Get-FlynnelEinsumSpec` | `Get-FlyEinsumSpec` | What an einsum spec computes for given shapes, with no device. |

`-Data`, `-Payload`, `-Params` and `-Arguments` take an array of numbers of one type, and `-As` names the type that a read returns, as for the [wgpu buffers](#the-wgpu-device-11-commands).

`New-FlynnelGpuResident -Shared` shares a buffer's blocks with every other `-Shared` buffer of the same bytes on the peer, matched by xxh3-128 over the bytes, so only the first copy crosses the bus (the crate's `pin_shared` and `pin_bulk_shared`). Each buffer is removed on its own and the blocks go back with the last; `Write-FlynnelGpuResident` refuses the blocks while another buffer shares them, and the row's `Shared` shows which buffers were made this way. `-Shared` copies before it returns and runs on the lane its first copy used, so it takes neither `-NoWait` nor `-Lane`.

Objects: `Flynnel.GpuTicket`, `Flynnel.GpuOpResult`, `Flynnel.GpuLane`, `Flynnel.GpuResident`, `Flynnel.GpuRecipe`, `Flynnel.GpuSemaphore`, `Flynnel.GpuL2`, `Flynnel.GpuL2Benchmark`, `Flynnel.GpuMemory`, `Flynnel.GpuWave`, `Flynnel.GpuWaveStats`, `Flynnel.GpuWaveBlock`, `Flynnel.GpuWaveRow`, `Flynnel.GpuWaveCosts`, `Flynnel.GpuWideKernel`, `Flynnel.GpuWideLaunch`, `Flynnel.GpuMirror`, `Flynnel.GpuMirrorStep`, `Flynnel.GpuGemm`, `Flynnel.GpuEigen`, `Flynnel.GpuSvd`, `Flynnel.GpuLu`, `Flynnel.GpuEinsum`, `Flynnel.EinsumSpec`.

Enumerations: `Flynnel.GpuOp`, `Flynnel.GpuResidentOp`, `Flynnel.GpuMemoryHandle`, `Flynnel.GpuSemaphoreHandle`, `Flynnel.GpuOpStatus`, `Flynnel.WaveResume`, `Flynnel.WaveSliceBudget`, `Flynnel.WaveSliceState`, `Flynnel.WaveSegmentReport`, `Flynnel.MirrorState`, `Flynnel.GpuGemmMethod`, `Flynnel.GpuSolver`.

Everything here belongs to one peer. Tickets, buffers, semaphores, waves and mirrors have the `Epoch` of the peer that made them, and a call naming one from a peer since removed is refused. A buffer, semaphore, wave or mirror is freed once; a second removal is refused rather than freeing it twice. Removing the peer frees everything it owned.

A lane frees its slots in submission order. `Wait-FlynnelGpuOp` waits on a lane's oldest outstanding ticket and names it when another is requested. `Get-FlynnelGpuLane` says what is outstanding on each lane.

A slot copy reaps a ticket of its own. `-ThroughSlot` on the resident and mirror commands is refused while any ticket is outstanding or the poller is paused, moves whole 32-bit words, and covers one block at most. A bulk copy, the default, is byte-exact, any size the pool has, and refused if it runs past the buffer.

A buffer another API exported is written in place. `Import-FlynnelGpuBuffer` takes the value of a handle open in this process, which stays the caller's, with the size of the whole memory object, and the row it returns has `Imported` set.

- The bulk copies of `Write-FlynnelGpuResident` and `Read-FlynnelGpuResident` write and read it, and `-ThroughSlot` is refused.
- `Copy-FlynnelGpuResident` moves a pool buffer into it on the pool buffer's lane, after every op submitted there before it.
- `Remove-FlynnelGpuResident` releases it. While an op on it has not finished, the release is refused and the buffer stays.

`Send-FlynnelGpuSignal` belongs after `Wait-FlynnelGpuOp` on the tickets that wrote what the other API reads. Its values must rise past any the other API has queued a signal of on the same semaphore: on an RTX 5070 the driver refused a lower one.

A wide kernel runs across the whole device. `New-FlynnelGpuWideKernel -Entry addk -Cuda $source` compiles an `extern "C" __global__` function with NVRTC, and `-Ptx` loads PTX, which needs only the driver.

Its parameters are a device pointer for each `-Buffer` of `Invoke-FlynnelGpuWideKernel`, then a u32 for each `-Scalar`, and a grid-stride loop makes it correct at any grid size. `-BlockThreads` is clamped to 1 to 1024, and `-GridBlocks` 0, the default, sizes the grid from the first scalar; the `Flynnel.GpuWideLaunch` row shows what ran.

The text goes to the driver unchanged, and nothing checks what the kernel does with the addresses: a write past a buffer goes into its neighbors in the pool, and a fault can take the peer down.

The wide path does not order itself against the lanes' tickets, so an op on a buffer is waited on first. `-NoWait` returns once the launch is queued, and launches queue in order. `Wait-FlynnelGpuWideKernel` waits for them, a bulk read or write runs after them, and a free or a slot copy waits for them first.

Of the built-in ops, only those that read their own payload are offered. The copy ops address any pool block by index, so they run only inside the resident commands.

User ops come from the peer's config. `New-FlynnelGpuPeerConfig` takes them in one of three forms:

- `-UserOpsCuda` takes CUDA C defining `flynnel_user_op`, compiled by NVRTC when the peer starts, with `-UserOpsNvrtcOption` passing NVRTC options verbatim.
- `-UserOpsPtx` takes PTX built ahead of time, which needs no NVRTC.
- `-UserOpsNative` takes relocatable native code built ahead of time, one cubin or fatbinary to an entry (for example `[System.IO.File]::ReadAllBytes('my_ops.fatbin')`), which the driver links with nothing compiled when the peer starts.

A peer has one such hook, so a config takes only one of the three, and the op's contract is the [GPU peer reference's](GPU-Peer-Reference.md#writing-a-user-op). The text goes to the driver unchanged: a kernel with a bad address faults the device, one that never returns trips the driver's watchdog, and either can take the peer down with it.

`Submit-FlynnelGpuOp -UserOp` runs an op, `Submit-FlynnelGpuWave` runs a slice of a wave through one, and `Measure-FlynnelGpuWaveCost` measures what waves cost through Flynnel's own op, which comes with any user ops. On a peer that composed none, `UserOps` on `Get-FlynnelGpuPeer` is false and these are refused.

A recipe is a buffer a user op computes. `New-FlynnelGpuRecipe -Op 100 -Bytes $n -InputBuffer $x -HostScript $twin` pins bytes the op computes on the device from resident buffers, so none of them cross the bus. It writes the buffer, with its ticket after it when the op has not finished; that ticket is waited on before the buffer is read.

The script does the same IEEE arithmetic in the same order on the pipeline thread, with the op composed under `--fmad=false`. It receives the inputs' bytes as an array of byte arrays, the params, and a byte array to fill in place:

```powershell {filename="recipe.ps1"}
Import-Module Flynnel

if (-not (Test-FlynnelBackend -Kind Cuda).Available) {
    'the CUDA driver did not load'
    return
}

# Op 100 squares the f64s of its one input. The payload contains the input
# count and the params' length as two u32s, then each input's offset from
# the output in bytes as an i64 and its length as a u64; thread 0 reads the
# offset once for the block.
$ops = @'
__shared__ long long input_at;

extern "C" __device__ unsigned flynnel_user_op(
    unsigned op, unsigned char* block, unsigned count,
    volatile unsigned char* payload, unsigned team_rank, unsigned team_size)
{
    if (op != 100u) return 1u;
    if (threadIdx.x == 0u) {
        input_at = *(volatile long long*)(payload + 8u);
    }
    __syncthreads();
    double* y = (double*)block;
    const double* a = (const double*)(block + input_at);
    for (unsigned i = threadIdx.x; i < count / 8u; i += blockDim.x) {
        y[i] = a[i] * a[i];
    }
    return 0u;
}
'@
$config = New-FlynnelGpuPeerConfig -Lanes 2 -VramBlockBytes 65536 -VramBlocks 64 `
    -UserOpsCuda $ops -UserOpsNvrtcOption '--fmad=false'
try {
    $null = New-FlynnelGpuPeer -Config $config
} catch {
    if ($_.Exception.Message -notmatch 'this host has none to load') { throw }
    'no NVRTC to compile the op with'
    return
}
try {
    $values = [double[]](1.5, -2.0, 0.25, 3.0)
    $x = New-FlynnelGpuResident -Data $values

    # The same IEEE arithmetic in the same order, on the pipeline thread.
    $twin = {
        param($inputs, $params, $output)
        for ($i = 0; $i -lt $output.Length; $i += 8) {
            $v = [BitConverter]::ToDouble($inputs[0], $i)
            [Array]::Copy([BitConverter]::GetBytes($v * $v), 0, $output, $i, 8)
        }
    }
    $y, $t = New-FlynnelGpuRecipe -Op 100 -Bytes $x.Bytes -InputBuffer $x -HostScript $twin
    if ($t) { Wait-FlynnelGpuOp -Ticket $t | Out-Null }
    $squares = Read-FlynnelGpuResident -Resident $y -As Double
    if (($squares -join ', ') -ne '2.25, 4, 0.0625, 9') { throw "the recipe computed $($squares -join ', ')" }
    "squares: $($squares -join ', ')"
    Remove-FlynnelGpuResident -Resident $y
    Remove-FlynnelGpuResident -Resident $x
} finally {
    Remove-FlynnelGpuPeer | Out-Null
}
```

An op's first call runs the op, then the script, and compares every byte, so make it a small one. It waits for its own ticket, and it is refused while its lane has one outstanding.

On any difference the op is refused until `Remove-FlynnelGpuRecipe` forgets it, and `ResidualBytes` on `Get-FlynnelGpuRecipe` says how many bytes differed; later calls are not compared. A script that throws fails the call and gives the output's blocks back.

Calls then route as the [GPU peer reference](GPU-Peer-Reference.md#device-resident-blocks-the-pool-the-scheduler-owns-by-index) describes, and `Get-FlynnelGpuRecipe -Bytes` reports what a size routes by. The host route's rate includes the script's time.

Every linear-algebra command has `-OnCpu`. It runs the crate's single-threaded reference with no device and no peer. GEMM, LU and einsum on the device match it bit for bit; eigenvalues and singular values match to rounding, and `-Sorted` orders them whatever kernel ran. Shapes are checked before anything is sent to the device. Ozaki needs M and N multiples of 32 and K a multiple of 32 up to 16,384, and `-ErrorBound` reports the error bound its result stays within.

## Verification and the mode region (4 commands)

| Command | Alias | Description |
|---|---|---|
| `New-FlynnelVerifyChain` | `New-FlyVerifyChain` | A chain that roots a sequence of chunks. |
| `Compare-FlynnelVerifyChain` | `Compare-FlyVerifyChain` | Whether two chains agree, and where they first do not. |
| `Get-FlynnelMatrixBackend` | `Get-FlyMatrixBackend` | Every registered tile backend. |
| `Test-FlynnelModeRegion` | `Test-FlyModeRegion` | Whether a region's exit pairs its enter. |

Objects: `Flynnel.VerifyChain`, `Flynnel.VerifyComparison`, `Flynnel.MatrixBackend`, `Flynnel.ModeRegionCheck`.

Enumeration: `Flynnel.VerifyHasher`.

Methods on a chain: `Add`, `AddMany`, `Root`.

The comparison names an index, not just a disagreement. The crate's chain returns a root and nothing else, so the module stores a digest of each chunk alongside it. A chain computes its root once and stores it, because the crate's `finalize` consumes the hasher and a second call would return thirty-two zero bytes.

A prefix is not a corrupted chunk. Two chains of different lengths that agree on every chunk they both have report `LengthsDiffer` with no diverging index.

Two hashers root differently over the same bytes. A comparison across them says nothing about the traces, so `HashersDiffer` is a column and the cmdlet warns.

`Get-FlynnelMatrixBackend` writes one row, the scalar fallback. The crate includes the CGRA substrate and no tile backend implements it yet, so a host with AMX or SME has nothing here to select. That row shows it, where an empty listing would read as a family that failed to enumerate.

## Levers (5 commands)

The runtime switches, the width this process is allowed, and which stored calibration it will serve.

| Command | Alias | Shape |
|---|---|---|
| `Get-FlynnelLever` | `Get-FlyLever` | Every switch, one by name, or those a wildcard pattern matches. |
| `Set-FlynnelLever` | `Set-FlyLever` | Writes one, then reads back what took effect. |
| `Get-FlynnelAllowedWidth` | `Get-FlyAllowedWidth` | The width this process may use. |
| `Get-FlynnelOccupancyFloor` | `Get-FlyOccupancyFloor` | The floor as a lever row. |
| `Get-FlynnelServePolicy` | `Get-FlyServePolicy` | Which stored calibration is served to peers. |

Objects: `Flynnel.Lever`, `Flynnel.AllowedWidth`, `Flynnel.ServePolicyState`.

Enumeration: `Flynnel.ServePolicy`.

A lever resolves once, on first read, and stays resolved for the life of the process. Each one is stored in a set-once cell. Setting the environment variable after something has read it changes the variable and not the behavior.

So `Set-FlynnelLever` writes, reads the effective value back, and warns by name when the two disagree. That disagreement is the case where the lever had already resolved. `Get-FlynnelLever` reports the same comparison as a column, so a script can see before it sets.

Reading resolves too. A `Get` on a lever nothing has touched fixes it at whatever the variable says at that moment. Set first, then read.

A name is exact and a pattern is not. `Get-FlynnelLever -Name oncore_spread` writes that lever and refuses a name no lever has, listing the ones there are. `Get-FlynnelLever -Name 'spin_*'` writes every lever the pattern matches, without regard to case, and nothing when none does.

Agreement is not proof the lever is still unresolved. Disagreement proves it resolved before the variable was last written; agreement is consistent with both. The column is named for what it measures.

## Cross-process (4 commands)

Work that crosses a process boundary, and how it is routed there.

| Command | Alias | Shape |
|---|---|---|
| `Get-FlynnelCrossProcessVariant` | `Get-FlyCrossProcessVariant` | Which deque variant a shape would use. |
| `Get-FlynnelCrossProcessRoute` | `Get-FlyCrossProcessRoute` | The routing table behind that result. |
| `Measure-FlynnelCrossProcessRouting` | `Measure-FlyCrossProcessRouting` | What each variant costs for a shape on this host. |
| `Get-FlynnelPassRegistry` | `Get-FlyPassRegistry` | The passes this process has registered. |

Objects: `Flynnel.DequeVariantInfo`, `Flynnel.CrossProcessRoute`, `Flynnel.CrossProcessMeasurement`, `Flynnel.PassRegistry`.

Enumeration: `Flynnel.DequeVariant`.

The wire sends an id, never code. A cross-process job cannot contain a closure, because the peer cannot dereference a pointer into this process's heap. It contains `(closure_id, args)` and the peer looks the id up in its own pass registry. That is the same shape the accelerator ops use at the device boundary, and it is what lets a script use the family at all: a script names a pass the peer already has.

All four work without a peer process existing. The variant a dispatch of a given shape would use is determined from the shape and the host, which is what a script sizing a dispatch wants before starting one; the registry reading is a reading of this process.

`Measure-FlynnelCrossProcessRouting` times each variant the way the crate's calibration does: its backend on temporary mapped files with drain threads of its own in this process, a warm-up, then `Iterations` rounds of `ExpectedBurstSize` dispatches, waiting on the last of each. It writes one `Flynnel.CrossProcessMeasurement` per variant with `NsPerCall`, null for a variant too narrow for the arguments, `Fastest`, and `RoutedVariant`, the variant the routing table returns for the same shape. Nothing is pinned: the table the calibration writes into is made for the call and dropped.

Submitting work to a peer is not bound. Nor is the calibration that re-measures the routing table. Both need a second process.

## Racing (4 commands)

Several attempts at one piece of work, and what taking the first of them buys.

| Command | Alias | Shape |
|---|---|---|
| `Measure-FlynnelRaceAny` | `Measure-FlyRaceAny` | Takes the first arm to finish, signals the rest to stop. |
| `Measure-FlynnelExploreSelect` | `Measure-FlyExploreSelect` | Runs every arm to the end, returns the fastest. |
| `Measure-FlynnelPlanRace` | `Measure-FlyPlanRace` | One declared kernel under each candidate plan; the first home wins. |
| `Measure-FlynnelPlanExplore` | `Measure-FlyPlanExplore` | One declared kernel under every candidate plan to the end; the fastest wins. |

Objects: `Flynnel.RaceOutcome`, `Flynnel.RaceArm`, `Flynnel.PlanArm`.

The plan pair races plans rather than attempts. Every arm maps the same input with one declared kernel, each over its own copy, made before any arm starts, and under its own plan from `-Plan`, all at once on one pool. Each candidate records its dispatch measurements at a site of its own.

A losing race arm stops at the next block it would start, and its `Flynnel.PlanArm` row contains `BlocksDone` out of `Blocks` and no checksum. Every row contains `StartedNs`, how long after the call began that arm started mapping, which is how a row shows that the arms started together.

The winner is the plan that finished first while the others contended for the same workers. That is what hedging across plans needs to know, and a sweep of each plan alone does not show it.

They measure opposite things and are worth running as a pair. The race reports `TailRatio`, the slowest arm's time over the winner's, which is what hedging trimmed on this host; 1.0 is a race that saved nothing. The exploration cancels nothing, because a slow explorer that finds the best result is the point of that shape, so what it reports is what exploring costs.

The call returns when every arm has returned. Canceling a loser stops it spending more; it does not make the call return early. `SlowestArmNs` is what the call actually waited for.

`CanceledEarly` zero means different things in the two shapes. On a race it means every loser finished before the winner's signal arrived, which is a fact about how even this host is. On an exploration it is the shape: nothing is canceled. Raise `-Count` or `-Repetitions` to give a signal time to arrive.

Only two of the crate's nine racing entry points are bound. The other seven need an arm that can decline a contract it failed, refute a peer, or disagree with one. Every body this module can offer is a declared deterministic kernel, so a cmdlet over `race_agree` would always report unanimous: a property of the binding rather than of the work.

## The native entry (2 commands)

For a native library in this process that runs work on this module's worker pool rather than starting a pool of its own.

| Command | Alias |
|---|---|
| `Get-FlynnelNativeEntry` | `Get-FlyNativeEntry` |
| `New-FlynnelNativePlan` | `New-FlyNativePlan` |

Objects: `Flynnel.NativeEntry`, `Flynnel.NativePlan`.

`Flynnel.NativeEntry` has the addresses of the module's native entry points, `RunChunksPlanV1` among them, `AbiVersion`, `KernelsRevision`, which a library linking the crate compares with its own `kernels::REVISION` to know the cmdlets give the same results as its kernels, `PlanHandle`, true where the plan entry is present, and `PoolStarted`, read without starting the pool.

`Flynnel.NativePlan` has `Handle`, a nonzero 64-bit number that names a `Flynnel.JobPlan` to `flynnel_run_chunks_plan_v1`, and the plan's `KOuter` and `BatchSize`. The handle is valid while the object exists; call `Dispose()` or let the object go, and a call naming it runs no body and returns -2, as a call naming 0 or a number never issued does.

A plan handle is for one kind of call. `flynnel_run_chunks_v1` sizes its plan to each call's item count; `flynnel_run_chunks_plan_v1` runs the call under the plan the handle names, resolved as `-Plan` is on the kernel cmdlets, with the call's site key still naming the site.

An address can go stale. It stays callable for the life of the process, because the library PWRS loaded is never freed, but a reload after a rebuild loads a new copy at a new address with a pool of its own. A caller reads the address again whenever the process has loaded a native library since it last read it, and one serving several runspaces stores an address per runspace.

## The Flynnel drive

A running scheduler, browsed. `Import-Module` creates it; there is nothing to mount.

```text
Flynnel:\
  host\         topology, cpu, latency, cache
  pool\         summary, spin, split, workers\<n>
  sites\        one per call site the scheduler has materialized
  backends\     one per backend kind, present on this host or not
    accel-ops\  one per registered accelerator operation
  calibration\  summary, thresholds, store
  trace\        enabled, events
  peer\         summary, watchdog, lanes, waves\<id>, while a GPU peer is running
```

`Get-ChildItem Flynnel:\ -Depth 1` walks the tree one level at a time, and a wildcard path such as `Get-Item Flynnel:\host\c*` resolves as on any drive.

Read only, and by not implementing rather than by refusing. There is no `New-Item`, `Remove-Item` or `Set-Content`: the binding framework's own defaults return an error for every write. A drive that could change the scheduler would be a second way to do what the `Set-` commands already do, and two ways to write one setting is how they drift apart.

`Get-ItemProperty` reads an item's object. `Get-ItemProperty Flynnel:\host\cpu -Name LogicalThreads` returns that property of the leaf's `Flynnel.CpuInfo`, `Get-ItemPropertyValue` returns the value alone, and with no `-Name` every property comes back. A name is matched without regard to case, a wildcard name takes every property it matches, and a name the object lacks is refused with the list it has. `trace\events` and `peer\lanes` are refused, because their properties belong to each row `Get-Content` streams. `Set-ItemProperty` and the other commands that change a property are writes, and are refused.

Every leaf is the object its command writes, built by the same function: `Flynnel:\host\cpu` returns the same `Flynnel.CpuInfo` as `Get-FlynnelCpuInfo`. The suite compares them field by field, so the two cannot drift apart.

A leaf therefore has no `Name`. A `Flynnel.CpuInfo` has no such property and adding one would make the drive's object differ from the command's. `PSChildName` is the name, supplied by the engine from the path. Containers do have `Name`, because their object is the provider's own.

A level that cannot be read is still listed. `peer\` exists on a host with no GPU and enumerates nothing; `host\latency` is a leaf that exists and contains no rows where the ping-pong sweep could not run, and `calibration\store` contains none where no calibration directory is configured. A missing path and a missing reading look alike to a script, and only one of them is worth retrying.

`trace\events` and `peer\lanes` are the leaves with many rows. `Get-Content` streams one `Flynnel.TraceEvent` per event, the rows `Get-FlynnelTraceEvent` writes, and one `Flynnel.GpuLane` per lane of the running peer, as `Get-FlynnelGpuLane` writes them; `Get-Item` returns each leaf's rows as one object. Like the command, `trace\events` reads the ring of the thread doing the reading.

`pool\workers` is built in one pass, not one call into Rust per child. Its children are matched against the names the level lists, so `5` finds worker five and `05` finds nothing. The external slots a foreign thread pushes through are left out: they are real rows and they are not workers, and `Get-FlynnelWorker -IncludeExternalSlot` is how a caller who wants them gets them.

## Conventions across every family

An empty value (`$null`) means that nothing was measured. Some numbers have a second property that shows whether they were measured:

- `HasPushed` belongs to the burst ratio of the pool, which is 0.5 before anything is pushed.
- `DepthKnown` belongs to the depth of a ring.
- `CapabilitiesKnown` belongs to the capabilities of a backend.

A setting that Flynnel can measure has a property `Source`, which shows where its value comes from:

| `Source` | Meaning |
|---|---|
| `Measured` | A command of this module measured it in this process. |
| `Stored` | It comes from the calibration file, with the time of that measurement. |
| `Default` | It is the constant that Flynnel uses when nothing was measured. |
| `Unattributed` | It differs from that constant, and no command of this module has measured it. |

A command that takes a measurement has the verb `Measure`. `Get-FlynnelHostDispatch` is the exception. The first call in a process can wait 10 to 40 ms for a measurement, and `ThisCallMeasured` in its row shows whether it did.

Every call from a script takes time, so the commands and methods take whole arrays. On an AMD Ryzen 9 7900X, reading a property of an object took about 0.3 µs, and one `Push` into a ring about 1.3 µs. One pipeline record into `Send-FlynnelItem` took about 1.5 µs in PowerShell 7.7 and 2 µs in Windows PowerShell 5.1. [`pwrs/bench/CallShapes.ps1`](https://github.com/Variably-Constant/Flynnel/blob/main/pwrs/bench/CallShapes.ps1) measures these times.

No cmdlet takes a script block to run on a worker. A script block runs only on the thread that owns the pipeline. The pool runs the work that this module declares, and the functions of [WebAssembly modules](#webassembly-9-commands), which are the way to run code of your own on it.

The scheduler's notes arrive on the verbose stream, never on standard error. A note is a line the scheduler writes for whoever runs the program: a calibration outcome, a device that would not start, the waits `FLYNNEL_LOCKLATCH_DIAGNOSE` reports.

In a session that imported the module, every command writes the notes collected since the last command on its verbose stream as `Flynnel noted: <note>`, and again as it returns, so `-Verbose` on the command whose work raised a note shows it. A command run without `-Verbose` takes the notes and writes none of them. A note raised after `Remove-Module` waits for the first command after the next import.

Long and input-sized commands run as jobs. Forty commands take `-AsJob`: the kernels over arrays, text and files, the linear algebra and accelerator calls, the calls of wgpu, wide, WebAssembly and JAX kernels, the calibration draws, the racing, hybrid and cross-process measurements, `Measure-FlynnelOccupancy`, `Compare-FlynnelVerifyChain`, `Measure-FlynnelGpuL2` and `Invoke-FlynnelGpuMirror`. The job runs the body the command runs inline and writes the same rows, which `Receive-Job` returns; records piped into one call run in order in one job, and the notes go to the job's verbose stream. A measurement that reads its own thread, such as `Measure-FlynnelOccupancy`, reads the job's.

A value one parameter cannot take is refused while binding. The refusal is a ParameterArgumentValidationError naming the parameter, so the command never runs and no job starts. A check that compares two parameters, or a value with a device's state, runs in the command.

Listings page, and commands that change state support confirmation. The listing commands take `-Skip`, `-First` and `-IncludeTotalCount`. A command that changes the pool, a lever, the trace, a calibration setting or a GPU peer's state, reserves a cache allocation or opens an accelerator context takes `-WhatIf` and `-Confirm`.

Every command's help links here, so `Get-Help <command> -Online` opens this page.

## See also

- [Getting Started](Getting-Started.md).
- [How To Choose A Function](How-To-Choose-A-Function.md).
- [Python Package Reference](Python-Package-Reference.md).
- [C Library Reference](C-Library-Reference.md).
- [JobPlan Reference](JobPlan-Reference.md).
- [Sched Module Reference](Sched-Module-Reference.md).
- [Environment Variables](Environment-Variables.md).
