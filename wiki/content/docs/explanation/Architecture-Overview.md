---
title: The Parts Of Flynnel
weight: 3
---

This page describes the parts of Flynnel and how they work together. You
do not need it to use Flynnel. Read it when you want to know what happens
behind the functions you call, or when you want to read the source code.

## The parts

| Part | What it does | Where to read more |
|---|---|---|
| Functions | Your program calls these to run work in parallel, for example `for_each_chunk`, `join` and `join_hybrid`. | [Sched Module Reference](Sched-Module-Reference.md) |
| Built-in operations | Calculate with arrays, files and text without a closure of yours. Each one cuts its input into blocks and combines the results of the blocks. | [How To Choose A Function](How-To-Choose-A-Function.md) |
| Plan | Describes one call: how many items there are, how long one takes, and how many workers may take part. | [JobPlan Reference](JobPlan-Reference.md) |
| Pool | Runs the work on one worker thread for each processor. | [How Workers Find Work](Internals-Work-Stealing.md) |
| Saved times | Contain the measured times of each place in your program that makes a parallel call. The next call from the same place uses them. | [How Flynnel Uses A Plan](How-Flynnel-Uses-A-Plan.md) |
| Measurements of the computer | Contain the number of processors, the groups that share memory, and the time it takes to start a parallel call. | [Processors And Memory](NUMA-And-Topology.md) |
| Backends | Run work outside the pool, for example on a graphics card. | [Backend System](Backend-System.md) |
| GPU peer | Runs many small jobs on an NVIDIA graphics card without starting a program for each one. | [GPU-Peer Reference](GPU-Peer-Reference.md) |
| Worker processes | Run work in other processes, which exchange data with your program through shared memory. | [Worker Processes](Shared-Memory-Worker-Backend.md) |
| PowerShell module, Python package and C library | Give programs in these languages the functions of the Rust crate. | [PowerShell](PowerShell-Module-Reference.md), [Python](Python-Package-Reference.md), [C](C-Library-Reference.md) |

## How the parts work together

A parallel call uses the parts in this order:

1. Your program calls a function. It gives the function a plan, or the
   function makes one from the number of items.
2. The function looks up the saved times of the line that made the call.
3. It compares the time for all the items with the time it takes to start
   a parallel call on this computer. A very short job runs on the calling
   thread.
4. Any other job goes to the pool. The workers cut the items into chunks
   and run them.
5. Flynnel saves the times of the chunks, and the call returns.

[How A Call Runs](How-A-Call-Runs.md) explains these steps in detail.

Only a few functions use a backend. `join_hybrid` and the other functions
that begin with `hybrid_` run one part of the work on the processor and
another part on the backend that the plan names. When the plan names no
backend, or one that your program has not registered, they use the backend
for the processor.

A backend is separate from the pool. Your program can therefore add a
backend of its own, and the functions, plans and saved times work with it
as they do with the ones Flynnel has.

## The pool has one group of workers for each NUMA node

Some computers have several processor packages, and each package has its
own memory. A processor and its memory are called a NUMA node. Most
desktop computers and laptops have one node.

Flynnel starts a group of workers for each node. The workers of a node
take work from each other, but not from the workers of another node, so
the data stays in the memory of one node.
[Processors And Memory](NUMA-And-Topology.md) describes how Flynnel finds
the nodes.

## Where the source code is

| Folder or file | Contents |
|---|---|
| [`src/sched/`](https://github.com/Variably-Constant/Flynnel/tree/main/src/sched) | The parallel functions, the plan and the pool. |
| [`src/kernels/`](https://github.com/Variably-Constant/Flynnel/tree/main/src/kernels) | The built-in operations. |
| [`src/backend/`](https://github.com/Variably-Constant/Flynnel/tree/main/src/backend) | The backends, and the worker processes in `shared_mem`. |
| [`src/gpu_peer/`](https://github.com/Variably-Constant/Flynnel/tree/main/src/gpu_peer) | The GPU peer. |
| [`src/cpu_info.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/cpu_info.rs), [`src/numa_topology.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/numa_topology.rs) | What Flynnel finds out about the processors and the memory. |
| [`pwrs/`](https://github.com/Variably-Constant/Flynnel/tree/main/pwrs) | The PowerShell module. |
| [`py/`](https://github.com/Variably-Constant/Flynnel/tree/main/py) | The Python package. |
| [`capi/`](https://github.com/Variably-Constant/Flynnel/tree/main/capi) | The C library. |
