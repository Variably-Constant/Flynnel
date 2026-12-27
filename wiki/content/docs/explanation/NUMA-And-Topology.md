---
title: Processors And Memory
weight: 5
---

This page explains which parts of a computer make parallel work fast or
slow, and what Flynnel finds out about them.
[How To Check What A Computer Has](How-To-Check-What-A-Computer-Has.md)
shows how to print the values for your own computer.

## Cores and logical processors

A core is one complete processor on the chip. Many cores can run two
threads at the same time. The operating system then shows such a core as
two logical processors. Intel calls this Hyper-Threading, and the general
name is SMT.

The two threads of a core share the parts of the core that calculate. When
one thread waits for data from memory, the other one can use them. When
both threads calculate without waiting, each of them is slower than it
would be alone.

By default, Flynnel starts one worker for each logical processor.
[How To Limit Workers](How-To-Limit-Workers.md) shows how to start one
worker for each core instead.

## Caches

A cache is a small and fast memory on the chip. Every core has its own
caches, and a group of cores shares a larger one, the L3 cache.

When two threads use the same data, the data moves between their caches.
This table shows how long that takes for one value. It was measured on an
AMD Ryzen 9 7900X, which has two groups of six cores:

| Where the two threads run | Time for one value |
|---|---|
| On the same core | 12 ns |
| On two cores with the same L3 cache | 21 ns |
| On two cores with different L3 caches | 156 ns |

A parallel call is therefore fast when each chunk works on its own data,
and slow when all chunks change the same value.
[How To Find Out Why A Call Is Slow](How-To-Find-Out-Why-A-Call-Is-Slow.md)
shows an example of this with measured times.

## NUMA nodes

Some computers have several processor chips, and each chip has its own part
of the memory. A chip and its memory are called a NUMA node. A core can use
all of the memory, but the memory of another node is slower. Most desktop
computers and laptops have one node. Servers often have two or more.

Flynnel starts a group of workers for each node. One call uses the workers
of one node only, so its data can stay in the memory of that node. This is
the node in the plan, or the node of the thread that makes the call.

A program can use the workers of all nodes with one call for each node,
from different threads:

```rust {filename="src/bin/all_nodes.rs"}
use flynnel::{JobPlan, for_each_chunk, numa_topology};

fn main() {
    let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
    let nodes = numa_topology().num_nodes;
    let size = numbers.len().div_ceil(nodes as usize);
    std::thread::scope(|threads| {
        for (node, part) in (0..nodes).zip(numbers.chunks_mut(size)) {
            threads.spawn(move || {
                let plan = JobPlan::new(0, part.len() as u32).with_numa_hint(node);
                for_each_chunk(&plan, part, |chunk: &mut [f64]| {
                    for n in chunk {
                        *n = n.sqrt();
                    }
                });
            });
        }
    });
    println!("nodes: {nodes}, last result: {}", numbers[999_999]);
}
```

On a computer with one node, the program prints:

```text {filename="Output"}
nodes: 1, last result: 1000
```

## What Flynnel does with these values

- It starts the workers. The number of workers for each node is the number
  of its logical processors, unless a setting changes it.
- It gives a call to the workers of the right node.
- It uses the processor's maker to choose how `for_each_chunk` cuts its
  items when a plan has the profile `PortBound`. On AMD processors, the
  method depends on the number of items.
- It uses the groups of cores with a shared cache for jobs that only near
  workers may take.
  [How Workers Find Work](Internals-Work-Stealing.md#queues-for-near-and-far-workers)
  describes this.

Flynnel reads each value once, when your program needs it for the first
time.

## `CpuInfo`

`flynnel::cpu_info::cpu_info()` returns this information about the
processor. The source is
[`src/cpu_info.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/cpu_info.rs).

| Field | Meaning |
|---|---|
| `logical_threads` | The number of logical processors that your program can use. |
| `physical_cores` | The number of cores that your program can use, as the operating system counts them. |
| `smt_threads_per_core` | How many threads a core runs at the same time. When the cores differ, it is the number for the cores that run the most. |
| `smt_threads_log2` | The base-2 logarithm of that number: 0 for one thread, 1 for two. |
| `vendor` | `Intel`, `Amd` or `Other`. It is `Other` on processors that are not x86-64. |
| `family`, `model`, `stepping` | The numbers with which the maker names the processor. They are 0 on processors that are not x86-64. |

Some processors have cores of two kinds, for example eight cores with two
threads and four cores with one. Such a processor has 12 cores and 20
logical processors.

When your program can use only some of the logical processors,
`physical_cores` is their share of the cores. A program that can use four
of 24 logical processors on 12 cores has two cores.

## `NumaTopology`

`flynnel::numa_topology()` returns this information about the nodes. The
source is
[`src/numa_topology.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/numa_topology.rs).

| Field | Meaning |
|---|---|
| `num_nodes` | The number of NUMA nodes. |
| `node_of_cpu` | The node of each logical processor. |
| `distances` | How far the nodes are from each other. The number is 10 inside a node and higher between two nodes. |
| `cluster_size_log2` | The base-2 logarithm of the number of logical processors that share an L3 cache, rounded down. It is 0 when Flynnel did not find such a group. |
| `cluster_source` | Where the value of `cluster_size_log2` comes from. |
| `source` | Where the information about the nodes comes from. |

On the Ryzen 9 7900X, 12 logical processors share an L3 cache.
`cluster_size_log2` is 3, which means groups of eight.

| Function | What it returns |
|---|---|
| `distance(a, b)` | The distance between two nodes. It is 10 when one of them does not exist. |
| `is_multi_node()` | Whether there are two or more nodes. |
| `cpus_in_node(node)` | The logical processors of a node. |
| `NumaTopology::detect()` | The same information, read again. |
| `NumaTopology::fallback()` | One node with all logical processors. |

Flynnel gets the nodes from the operating system:

| System | Source of the nodes | Source of the distances |
|---|---|---|
| Linux | The folder `/sys/devices/system/node`. | The same folder. |
| Windows | The function `GetLogicalProcessorInformationEx`. | Windows has no function for them. Flynnel uses 10 and 20. |
| macOS and others | None. Flynnel uses one node. | None. |

It gets the size of the groups with a shared cache from the processor or
the system:

| Processor | Source |
|---|---|
| AMD, x86-64 | CPUID leaf `0x8000_001D`. |
| Intel, x86-64 | CPUID leaf `0x1F`. Processors before Sapphire Rapids do not report a group there. |
| ARM, on Linux | The files `topology/cluster_id` in `/sys/devices/system/cpu`. |
| Apple, on macOS | The system value `hw.perflevel0.physicalcpu`. |

## `TopologyLatencyTable`

`flynnel::sched::topology_latency_table()` measures how long a value takes
from each logical processor to each other one. The table in
[Caches](#caches) was made with it. Flynnel does not use these times
itself. They are there for you to read.

The first call measures all pairs and saves the result. On the
Ryzen 9 7900X, it took 0.2 to 0.4 seconds. The function returns `None` when
the system does not let a thread choose its processor.

| Function or field | Meaning |
|---|---|
| `n()` | The number of logical processors that were measured. |
| `latency_ns(from, to)` | The time from one to another in nanoseconds. It is 0 when both are the same. |
| `min_offdiag_ns()`, `max_offdiag_ns()`, `mean_offdiag_ns()` | The shortest, the longest and the mean time between two different ones. |
| `format_as_matrix()` | The whole table as text. |
| `iters` | How many times each pair exchanged a value. |
| `calibration_wall_ns` | How long the whole measurement took. |

`flynnel::sched::numa_latency::calibrate_table(iters)` measures again
without saving the result. `iters` can be 32 to 4,096. The default is 200.
