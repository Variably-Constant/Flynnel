---
title: How To Calibrate A Computer
weight: 11
---

Some jobs are so short that an ordinary loop is faster than the workers.
To find these jobs, Flynnel measures how long it takes to start a
parallel call on your computer. This measurement is called calibration.

The calibration is automatic, so most programs need nothing from this
guide. Use it to see the result, to measure again, or to choose where the
result is saved.

## When Flynnel measures

The first call of a process starts the measurement on a separate thread,
so the call does not wait for it. Flynnel saves the result in a file for
later processes. They use the saved result when two measurements have
given about the same values. After one day, a new process measures again.

## See the result

{{< tabs >}}

{{< tab name="Rust" >}}
```rust {filename="src/bin/calibration.rs"}
use flynnel::sched::par_iter::host_dispatch_profile;

fn main() {
    let times = host_dispatch_profile();
    println!("time to start a parallel call: {} ns", times.dispatch_cost_ns);
    println!("shortest job for the workers: {} ns", times.collapse_threshold_ns);
}
```
{{< /tab >}}

{{< tab name="PowerShell" >}}
```powershell {filename="calibration.ps1"}
Import-Module Flynnel

$times = Get-FlynnelHostDispatch
"time to start a parallel call: $($times.DispatchCostNs) ns"
"shortest job for the workers: $($times.CollapseThresholdNs) ns"
```
{{< /tab >}}

{{< /tabs >}}

On a computer with an AMD Ryzen 9 7900X and Windows 11, the program
printed:

```text
time to start a parallel call: 3600 ns
shortest job for the workers: 3600 ns
```

If you put the time for one item in the plan, Flynnel calculates the time
for the whole job. A job that is shorter than the second value runs on
the calling thread. Without a time in the plan, Flynnel measures the
first items of the job. The workers then get the rest only when they take
over at least this much work.

## Measure again

If the computer was busy during the measurement, the values can be too
high. Some jobs then run on the calling thread although the workers would
be faster. To start again, delete the files in this folder:

| System | Folder |
|---|---|
| Windows | `%LOCALAPPDATA%\flynnel\calibration` |
| Other systems | `$XDG_CACHE_HOME/flynnel/calibration`, or `~/.cache/flynnel/calibration` if this variable is not set |

In PowerShell, the command `Clear-FlynnelCalibrationStore` does the same
for the current computer.

Then start your program twice while the computer is quiet. In PowerShell,
`Measure-FlynnelHostDispatch` measures at once and uses the new values in
the current session.

## Choose the folder

Set the environment variable `FLYNNEL_CALIBRATION_DIR` to the full path
of another folder. This helps when a program cannot write to its home
folder, for example in a container. If you put the folder on a volume
that stays, a new container does not have to measure again.

## Use the same values in every run

When you compare two versions of a program, give both the same values.
Otherwise a different calibration can change the result of the
comparison. The variable `FLYNNEL_HOST_PROFILE_NS` sets the values and
turns the measurement off:

```sh
FLYNNEL_HOST_PROFILE_NS=3600,3600,3200 ./my_program
```

The numbers are in nanoseconds. The first is the time to start a call, and
the second is the shortest job for the workers. The
[Sched Module Reference](Sched-Module-Reference.md#host-dispatch-profile)
explains the third number and how each one is measured.
