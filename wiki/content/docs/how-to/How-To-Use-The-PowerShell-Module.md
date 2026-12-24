---
title: How To Use The PowerShell Module
weight: 3
---

Flynnel as PowerShell commands and objects, bound straight to the Rust with [PWRS](https://crates.io/crates/PoWerRuSt). The cmdlets are the library: nothing here shells out, and no result is parsed from text.

183 commands, 124 object types and 53 enumerations. Every command also has a shorter name with the `Fly` prefix, so `Measure-FlyReduce` is `Measure-FlynnelReduce`.

Windows x64 and Linux x64 in one module, on PowerShell 7 and Windows PowerShell 5.1. Each program on this page is a whole script: save it and run it with `pwsh -File <name>.ps1`.

## Getting it

```powershell
PS> Install-Module Flynnel
```

The module crate is `pwrs/` in this repository. It is not a workspace member and it depends on the scheduler by path, so a build from source runs from its own directory, and `cargo pwrs test` runs the Pester suites against the built module in both hosts:

```sh
cargo pwrs build --release --manifest-dir pwrs
cargo pwrs test --release --manifest-dir pwrs
```

## The one rule

**Anything over many items crosses in one call.**

Measured at this boundary in the sibling SubEtha module's `bench/CallShapes.ps1`, on PowerShell 7.6 and Windows PowerShell 5.1:

| What | 7.6 | 5.1 |
|---|---|---|
| A method call | 1907 ns | 651 ns |
| The same call batched 1000 at a time | 4.5 ns | 3.0 ns |
| One pipeline record | 1712 ns | 7955 ns |
| A ring, one Push or Pop per item | 4848 ns | 2013 ns |
| A ring, 256 items packed into one call | 39 ns | 22 ns |

Dividing the first row by the second gives 424 on 7.6 and 217 on 5.1: that is what batching is worth per item at the boundary itself.

The pipeline row is separate and is paid before any cmdlet body runs. One second divided by 1712 ns is about 584,000 records on 7.6; divided by 7955 ns it is about 126,000 on 5.1. Those are divisions of a measured per-record cost, not a statement about what any particular cmdlet does with a record once it has one.

So every cmdlet and method that can take many items takes them all in one call. Per-record forms exist where a script wants to interleave with other pipeline stages, and each gives what a record costs in its own help.

## Pass a typed array

`[double[]]$x` crosses as one pinned copy. An untyped `@(...)` of boxed objects crosses element by element, and the penalty measured on the two hosts is 185 times on one and 296 on the other.

```powershell {filename="sum.ps1"}
Import-Module Flynnel

# One pinned crossing. The same numbers as @(1..200000) would cross one
# boxed element at a time.
[double[]] $data = 1..200000
$sum = (Measure-FlynnelReduce -InputObject $data -Operation Sum).Value
"sum: $sum"
```

```text {filename="Output"}
sum: 20000100000
```

A kernel's result is also a typed array, so one kernel's output feeds the next without a conversion in between.

## A first path through it

Build a plan, start the pool, run a kernel on it. `Get-FlynnelTopology` and `Get-FlynnelCpuInfo` show what the scheduler reads about the host before it sizes anything.

```powershell {filename="first.ps1"}
Import-Module Flynnel

# A plan is the unit every other family takes. Update-FlynnelPlan writes a
# changed copy and leaves the plan it was given alone.
$plan = New-FlynnelPlan -KOuter 8 -BatchSize 200000
$resolved = Resolve-FlynnelPlan -Plan $plan
if ($resolved.ResolvedWorkers -lt 1) { throw 'the plan resolved to no workers' }

# The pool the plan dispatches into, started deliberately rather than on
# the first dispatch, so the start is not inside a measurement.
$pool = Start-FlynnelPool
if ($pool.TotalWorkers -lt 1) { throw 'the pool has no workers' }

[double[]] $data = 1, 4, 9
$roots = Invoke-FlynnelMap -InputObject $data -Operation Sqrt -Plan $plan
"square roots: $($roots -join ', ')"
```

```text {filename="Output"}
square roots: 1, 2, 3
```

`-Verbose` on any kernel reports the items, the plan's data size and batch, the workers it resolved to, its leaves per worker and its tier.

## Rings, when work moves between stages

The scheduler's own in-process queues are bound over a byte payload, because a script has no Rust type to offer.

Two things determine how a script uses them.

**A ring refuses; it does not park.** A full ring returns the item and the caller retries, backs off or drops it. `PushMany` pushes in order and stops at the first item the ring refuses: its outcomes are one per item it tried, `Accepted` true for each taken and false, with the item, for the one refused. What was not taken is that item and every item after it, so a full ring costs a retry and never costs data.

```powershell {filename="ring.ps1"}
Import-Module Flynnel

$ring = New-FlynnelRing -Capacity 4
try {
    [byte[][]] $batch = @(foreach ($i in 1..6) { , [byte[]] @($i) })
    $outcomes = $ring.PushMany($batch)
    $taken = @($outcomes | Where-Object Accepted).Count
    $retry = $batch[$taken..($batch.Count - 1)]
    "taken: $taken, to retry: $($retry.Count)"
    "popped: $($ring.PopMany(256).Count)"
} finally {
    $ring.Dispose()
}
```

```text {filename="Output"}
taken: 4, to retry: 2
popped: 4
```

**The blocking forms are not bound.** The crate has `push_blocking`, `pop_blocking`, `NotifySender::send` and `NotifyReceiver::recv`; none of them is bound in PowerShell. Each waits inside Rust with no way to see the pipeline's stopping flag, so calling one would hang a host that Ctrl-C cannot stop, and `push_blocking` on a ring nobody drains spins forever by construction. A script that wants to wait writes the loop, where its own `Start-Sleep` and Ctrl-C both work.

The two ends of a single-producer single-consumer ring come back as two objects, because the ring is only correct with one thread on each:

```powershell {filename="wait.ps1"}
Import-Module Flynnel

$producer, $consumer = New-FlynnelSpscRing -Capacity 16
try {
    $null = $producer.PushMany([byte[][]] @([byte[]] @(1), [byte[]] @(2), [byte[]] @(3)))
    $received = 0
    $deadline = (Get-Date).AddSeconds(5)
    while ($received -lt 3 -and (Get-Date) -lt $deadline) {
        $got = $consumer.PopMany(256)
        if ($got.Count -eq 0) { Start-Sleep -Milliseconds 5; continue }
        $received += $got.Count
    }
    "received: $received"
} finally {
    $producer.Dispose()
    $consumer.Dispose()
}
```

```text {filename="Output"}
received: 3
```

Every handle has `Role`, and a handle to one end of a ring with several, an SPSC or composed ring's, also has `Index`, so a grid's handles are split by role rather than by counting:

```powershell {filename="grid.ps1"}
Import-Module Flynnel

$all = New-FlynnelComposedMpmc -Capacity 256 -Producers 4 -Consumers 2
try {
    $producers = @($all | Where-Object Role -eq Producer)
    $consumers = @($all | Where-Object Role -eq Consumer)
    "producers: $($producers.Count), consumers: $($consumers.Count)"
} finally {
    $all | ForEach-Object { $_.Dispose() }
}
```

```text {filename="Output"}
producers: 4, consumers: 2
```

Disposing a handle frees its ring. `Dispose` is the generated one and the garbage collector calls it too, so a `try`/`finally` is the ordinary idiom and a forgotten handle is not a permanent leak.

## Checking what this machine can do before using it

Five checks work on any host, including one with no accelerator of any kind. Each is worth running before the work rather than after it. What they print is this host's, so the program has no fixed output.

```powershell {filename="checks.ps1"}
Import-Module Flynnel

# What the processor is, and whether a worker here can wait without a
# syscall. WAITPKG is Intel's pair and MONITORX AMD's; no AMD part has
# WAITPKG. WaitpkgRuns is whether the reported pair ran here.
Get-FlynnelCpuInfo |
    Select-Object Vendor, Family, Model, PhysicalCores, LogicalThreads,
                  HasWaitpkg, WaitpkgRuns, HasMonitorx

# Which backends exist, which are reachable, and which this host's own
# sweep found. Three separate columns, because they come apart.
Get-FlynnelBackend | Select-Object Kind, Registered, Available, Detected

# What bounds one piece of GPU work. On Windows this is the timeout
# detection and recovery setting; Applies false means nothing bounds it.
$w = Get-FlynnelPeerWatchdog
if ($w.Applies) { "device work must finish inside $($w.DelaySeconds) s" }
else            { "no watchdog: $($w.Basis)" }

# Which cross-process deque a dispatch of this shape would use, and
# whether a measurement or the fixed rule set it.
Get-FlynnelCrossProcessRoute -ArgsInlineBytes 8 -NDrainThreads 4 -ExpectedBurstSize 32 |
    Select-Object Variant, FromExplicitCell, HeuristicVariant, PayloadFits

# Which frontier a wave should use, from costs you measured.
Get-FlynnelWavePlan -Width 32 -BarrierNs 4000 -GenerationNs 90000 |
    Select-Object Frontier, RebalanceEvery, CostPerGenerationNs, GlobalCostNs
```

Every one of these returns a plan or a reading and launches nothing. The watchdog reading loads NVML once and caches it, because neither the hardware nor the driver configuration can change under a running process; the other four access nothing outside this process.

**A feature column is whether the instruction decodes, not whether it is worth using.** `HasMonitorx` true means a worker can wait in-core rather than in a kernel park, and whether that is faster is a property of the part and the load. `HasWaitpkg` is what CPUID reports and `WaitpkgRuns` whether the three instructions ran once in this process without a fault, which a hypervisor that reports them without enabling them makes false. A park starts on the kernel park on every host, and the scheduler races the monitor wait the host has, WAITPKG where it runs and MONITORX otherwise, against it, and uses whichever wakes faster here. A wait whose monitor does not stay armed ends in the kernel park on its own; the next wait tries again.

**A failed read does not mean absent.** Where the watchdog's driver model or registry read fails, the documented delay is taken and `Basis` names which read failed. A watchdog that is present and treated as absent ends in a device reset; one treated as present only shortens slices.

## Starting a GPU peer

```powershell {filename="peer.ps1"}
Import-Module Flynnel

if (-not (Get-FlynnelBackend | Where-Object { $_.Kind -eq 'Cuda' -and $_.Available })) {
    'no CUDA driver on this host'
    return
}

try {
    $peer = New-FlynnelGpuPeer -Config (New-FlynnelGpuPeerConfig -Lanes 4 -VramBlocks 32)
    if ($peer.TeamNarrowed) {
        "asked for $($peer.BlocksPerLaneRequested) blocks a lane, ran $($peer.TeamSize)"
    }
    if ($peer.DisplacedForeignContext) {
        'your own CUDA context was replaced by the device primary one'
    }
    'the peer started'
} finally {
    Remove-FlynnelGpuPeer | Out-Null
}
```

One peer per process: it owns the device context, the mapped region and the resident kernel, and a second start is refused rather than quietly contending. Teardown is a command and not a `Dispose`, because a handle the garbage collector releases would free a device context at a moment the script does not control.

## Measuring where work should run

The hybrid commands do not transform your data; `Invoke-FlynnelMap` does that, and on a host with no device it is faster at it, because it puts the whole pool on the work while a hybrid shape splits one call two ways. What the hybrid commands produce is the placement reading.

```powershell {filename="placement.ps1"}
Import-Module Flynnel

# The first call in a size bucket this host has not measured races both sides.
"first call: $((Measure-FlynnelHybridPlacement -Count 65536 -Operation Sqrt).Placement)"
```

```text {filename="Output"}
first call: Race
```

The first call in a size bucket comes back `Race`: with nothing measured yet, both sides run and both are timed. Later calls in the same bucket run one side, and every thirty-second call races again so the model follows drift.

The readings are stored in the host's calibration table, under `%LOCALAPPDATA%\flynnel\calibration` on Windows and `$XDG_CACHE_HOME/flynnel/calibration` or `~/.cache/flynnel/calibration` elsewhere, and a new process starts from what earlier ones measured. Once a bucket has raced twice on a host, its first call in a later process runs one side. `FLYNNEL_CALIBRATION_DIR` names another folder, and an empty one starts cold, as the output above does. Twenty calls grouped by placement, `1..20 | ForEach-Object { Measure-FlynnelHybridPlacement -Count 65536 -Operation Sqrt } | Group-Object Placement`, show how this host settles.

On a host with no registered device the backend side is the CPU backend, called through a thread hand-off, so the model settles on `Cpu`. Every row includes `BackendIsCpu`, so a reading taken that way is never mistaken for a device measurement.

## Reading a number the module gives you

Two conventions matter before quoting anything.

**A counter that has measured nothing shows it.** The pool's burst ratio starts at 0.5 with nothing pushed, which is not a measurement of a half-burst workload; `HasPushed` is what tells the two apart. A ring's stat row includes `DepthKnown`, because the SPSC, MPSC, composed and grid handles expose no reader for the ring behind them and a zero depth from one of those would otherwise read as an empty ring.

**A trust verdict names what it is made of.** A stored CPU calibration's `IsTrustworthy` is `Samples` and `Confirmations` both above zero, not a spread test: reproducibility is a property of two draws, and no statistic over one draw's samples substitutes for a second draw agreeing. `OccupancyPerMille` is next to them, because the spread is whether the samples agreed with each other and only occupancy is whether they agreed on the wrong number because a neighbor was using half the machine.

`Get-FlynnelSpread` reports two statistics over a caller's samples rather than one. The spread reads the extremes and one stalled sample moves it; the interquartile range reads the middle half and does not. A run with a wide spread and a narrow range was steady with an interruption in it, which is a different finding from one that was not steady.

## What the module does not do

It never runs a PowerShell script block on a Flynnel worker.

A script block runs only on the thread that owns the pipeline: the binding framework's pipeline token is `!Send`, and the managed side refuses a stream call made from another thread. Work that runs on the pool is therefore work this module declares: the kernels over arrays, files and text, the accelerator ops, and the bodies the racing and hybrid commands take by name.

The adjacent rule is a contract rather than something the compiler enforces. `PsObject` is `Send + Sync` and its `get` and `pin` call the managed vtable on `&self`, so a `Send + Sync` closure *can* capture one and call it, and one such call attaches that worker to the runtime for the life of the process, making it a GC root suspended at safepoints. So: resolve every managed value before the parallel section and pass the closure plain Rust data.

## Where to look next

- [PowerShell Module Reference](../reference/PowerShell-Module-Reference.md): every command by family, with its objects and enumerations.
- [JobPlan Reference](../reference/JobPlan-Reference.md): what a plan contains and how it resolves.
- [Environment Variables](../reference/Environment-Variables.md): the switches the scheduler reads at startup, including `FLYNNEL_SCHED_SMT_AS_IO` and `FLYNNEL_TRACE`.
