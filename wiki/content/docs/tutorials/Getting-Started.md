---
title: Getting Started
weight: 1
---

This page installs Flynnel, builds a plan, and runs work on Flynnel's
pool of worker threads. Each step shows the same task in every language
that has it: Rust, Python and PowerShell. Save a step's program for your
language in one folder and run it from there.

## Install

The crate needs Rust 1.98 or later. The Python package needs Python 3.11
or later. The PowerShell module runs in PowerShell 7.4 or later and in
Windows PowerShell 5.1.

{{< tabs >}}

{{< tab name="Rust" >}}
```toml
[dependencies]
flynnel = "0.7"
```
{{< /tab >}}

{{< tab name="Python" >}}
```sh
pip install flynnel
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell
PS> Install-Module Flynnel
```
{{< /tab >}}

{{< /tabs >}}

The Rust programs on this page are binaries of one package that depends
on `flynnel`, each in its `src/bin` folder. Run one by its name, here the
first, `plan`:

{{< tabs >}}

{{< tab name="Rust" >}}
```sh
cargo run --release --bin plan
```
{{< /tab >}}

{{< tab name="Python" >}}
```sh
python plan.py
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell
PS> pwsh -File plan.ps1
```
{{< /tab >}}

{{< /tabs >}}

## Build a plan

A plan tells the scheduler how big the work is: the log2 of the data
size, here 8 for 2^8 sub-units, and the number of items, here 100,000.
The data size alone sets a tier band. The tier the plan resolves to also
depends on the batch, any cost estimate and this host's topology, and so
does its worker count, which is why the program checks the count rather
than printing it.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/plan.rs"}
use flynnel::JobPlan;
use flynnel::sched::plan::kband_for;

fn main() {
    let plan = JobPlan::new(8, 100_000);
    println!("band: {:?}", kband_for(8));
    // Starts the pool if it is not running yet.
    let workers = plan.resolved_workers();
    assert!(workers >= 1, "the plan resolved to no workers");
    println!("workers: at least one");
}
```
```text {filename="Output"}
band: Hierarchical
workers: at least one
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="plan.py"}
import flynnel
from flynnel.sched.plan import kband_for

plan = flynnel.JobPlan(8, 100_000)
print("band:", kband_for(8))
# Starts the pool if it is not running yet.
workers = plan.resolve().resolved_workers
assert workers >= 1, "the plan resolved to no workers"
print("workers: at least one")
```
```text {filename="Output"}
band: SchedTier.Hierarchical
workers: at least one
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="plan.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 8 -BatchSize 100000
"band: $(Get-FlynnelKBand -KOuter 8)"
# Starts the pool if it is not running yet.
$workers = ($plan | Resolve-FlynnelPlan).ResolvedWorkers
if ($workers -lt 1) { throw 'the plan resolved to no workers' }
'workers: at least one'
```
```text {filename="Output"}
band: Hierarchical
workers: at least one
```
{{< /tab >}}

{{< /tabs >}}

Python prints an enum value with its class name in front of it.

## Run work on the pool

Each program squares the numbers from 0 to 999,999 on the pool. In Rust
the work is your own closure: `for_each_chunk` splits the slice into
chunks and runs the closure on each chunk on a worker, every chunk a
separate part of the slice. In Python and PowerShell the work is one of
Flynnel's declared kernels, here the map kernel's Square operation, which
runs on the pool the same way and returns a new array.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/square.rs"}
use flynnel::{JobPlan, for_each_chunk};

fn main() {
    let mut numbers: Vec<f64> = (0..1_000_000).map(f64::from).collect();
    let plan = JobPlan::new(8, 1_000_000);
    for_each_chunk(&plan, &mut numbers, |chunk: &mut [f64]| {
        for n in chunk {
            *n *= *n;
        }
    });
    println!("42 squared is {}", numbers[42]);
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="square.py"}
from flynnel import kernels

numbers = [float(n) for n in range(1_000_000)]
squared = kernels.map(numbers, kernels.MapOp.Square)
print(f"42 squared is {squared[42]:g}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="square.ps1"}
Import-Module Flynnel

[double[]] $numbers = 0..999999
$squared = Invoke-FlynnelMap -InputObject $numbers -Operation Square
"42 squared is $($squared[42])"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
42 squared is 1764
```

## Say what the work is like

A dispatch profile names the kind of work, and the plan sets its SMT
request from it. `PortBound` is work that keeps the execution units busy,
which a second thread on the same core would compete with, so the plan
does not request the SMT siblings.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/profile.rs"}
use flynnel::{DispatchProfile, JobPlan};

fn main() {
    let plan = JobPlan::set_profile(8, 100_000, DispatchProfile::PortBound);
    let uses = if plan.effective_use_smt() { "yes" } else { "no" };
    println!("uses the SMT siblings: {uses}");
}
```
{{< /tab >}}

{{< tab name="Python" >}}
```python {filename="profile.py"}
import flynnel

plan = flynnel.JobPlan(8, 100_000, profile=flynnel.DispatchProfile.PortBound)
uses = "yes" if plan.resolve().effective_use_smt else "no"
print(f"uses the SMT siblings: {uses}")
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="profile.ps1"}
Import-Module Flynnel

$plan = New-FlynnelPlan -KOuter 8 -BatchSize 100000 -Profile PortBound
$uses = if (($plan | Resolve-FlynnelPlan).EffectiveUseSmt) { 'yes' } else { 'no' }
"uses the SMT siblings: $uses"
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
uses the SMT siblings: no
```

## Fork and join your own code

`join` runs two closures at once when the plan resolves to a parallel
tier, and returns their results in the order the closures were given,
whichever worker ran which.

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/join.rs"}
use flynnel::{JobPlan, join};

fn main() {
    let plan = JobPlan::new(8, 1024);
    let (low, high) = join(&plan, || (0..512u64).sum::<u64>(), || (512..1024u64).sum::<u64>());
    println!("sum: {}", low + high);
}
```
{{< /tab >}}

{{< /tabs >}}

```text {filename="Output"}
sum: 523776
```

## Where to go next

- [JobPlan Reference](../reference/JobPlan-Reference.md): every setting a plan has.
- [All Primitives Tutorial](All-Primitives-Tutorial.md): every scheduling primitive in one page.
- [Sched Module Reference](../reference/Sched-Module-Reference.md): `race`, `cooperative_join_n`, `join_hybrid`, `hybrid_pipeline` and the rest.
- [PowerShell Module Reference](../reference/PowerShell-Module-Reference.md): every cmdlet.
- [Backend System](../reference/Backend-System.md): running work on a GPU, a TPU or another registered backend.
