---
title: NUMA and Topology
weight: 5
---

Flynnel probes three independent facts about the host. Each caches its result in a process-level set-once cell: a probe runs once per process, or once per caller when first callers meet, and the first result stored is the one used.

{{< tabs >}}

{{< tab name="Rust" >}}

```rust {filename="topology.rs"}
use flynnel::cpu_info::cpu_info;
use flynnel::numa_topology;
use flynnel::sched::topology_latency_table;

fn main() {
    let cpu = cpu_info();
    println!(
        "{:?} family {} model {}: {} logical threads, {} a core, {} physical cores",
        cpu.vendor, cpu.family, cpu.model, cpu.logical_threads, cpu.smt_threads_per_core, cpu.physical_cores
    );
    let topo = numa_topology();
    println!(
        "{} NUMA nodes from {:?}; clusters of 2^{} logical processors from {:?}",
        topo.num_nodes, topo.source, topo.cluster_size_log2, topo.cluster_source
    );
    for node in 0..topo.num_nodes {
        println!("node {node}: {} logical CPUs", topo.cpus_in_node(node).len());
    }
    match topology_latency_table() {
        Some(table) => println!(
            "{} cores measured, mean core-to-core latency {:.0} ns",
            table.n(),
            table.mean_offdiag_ns()
        ),
        None => println!("no cores could be pinned, so no latency table"),
    }
}
```

{{< /tab >}}

{{< tab name="PowerShell" >}}

```powershell {filename="topology.ps1"}
Import-Module Flynnel

Get-FlynnelCpuInfo | Format-List
Get-FlynnelTopology | Format-List
Get-FlynnelLatencyTable | Select-Object -First 4 | Format-Table
```

{{< /tab >}}

{{< /tabs >}}

## `CpuInfo`

Defined in [`src/cpu_info.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/cpu_info.rs); `flynnel::cpu_info::cpu_info()` returns the cached `&'static CpuInfo`.

| Field | Source |
|-------|--------|
| `logical_threads` | `std::thread::available_parallelism()`. |
| `smt_threads_per_core` | On x86-64, 2 when CPUID leaf 1's EDX bit 28 (HTT) is set and 1 otherwise; 1 on other architectures. |
| `smt_threads_log2` | 0 for one thread a core, 1 for two. |
| `physical_cores` | `logical_threads / smt_threads_per_core`, at least 1. |
| `vendor` | `Intel`, `Amd` or `Other`, from CPUID leaf 0's vendor string; `Other` off x86-64. |
| `family`, `model`, `stepping` | CPUID leaf 1's EAX, with the extended family and model added as Intel's SDM and AMD's APM define them; 0 off x86-64. |

The HTT bit says the package can run more than one logical processor, not that a core runs two, and the probe does not compare it with the thread count. So on an x86-64 host with SMT turned off, or with cores that have none, `smt_threads_per_core` is still 2 and `physical_cores` is half the real count. Intel hybrid parts (two-thread P-cores beside one-thread E-cores) read as two threads a core.

On other architectures the probe reports one thread a core, which under-reports a POWER8 or POWER9 host running eight; a caller can construct a `CpuInfo` with the right values.

The `vendor` field sets the bisect-variant routing (see [`BisectVariant`](Foundation-Types-Reference.md#bisectvariant)).

## `NumaTopology`

Defined in [`src/numa_topology.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/numa_topology.rs); `flynnel::numa_topology()` returns the cached `&'static NumaTopology`.

| Field | Meaning |
|-------|---------|
| `num_nodes` | The number of NUMA nodes this process sees. |
| `node_of_cpu[i]` | The NUMA node of logical CPU `i`; its length is the logical thread count. |
| `distances[i][j]` | The symmetric NUMA distance matrix, by the SLIT convention: 10 for the same node, higher for farther. |
| `cluster_size_log2` | The base-2 logarithm of the logical processors in the smallest group that shares one L3 slice or its equivalent. Zero where no chiplet boundary was found, as on a Skylake-X mesh or a single-die ARMv7 part. |
| `cluster_source` | Which probe set `cluster_size_log2`: `None`, `AmdCpuidCcx`, `IntelCpuidModule`, `ArmSysfsCluster` or `AppleSysctlPerflevel`. |
| `source` | Which NUMA probe produced the snapshot: `LinuxSysfs`, `WindowsGlpiEx` or `Fallback`. |

### NUMA detection, per platform

| Platform | Path |
|----------|------|
| Linux | Reads `/sys/devices/system/node/nodeN/cpulist` for each CPU's node and `/sys/devices/system/node/nodeN/distance` for the SLIT. |
| Windows | Calls `GetLogicalProcessorInformationEx(RelationNumaNode)` for each CPU's node. Win32 exposes no SLIT, so the distances are 10 within a node and 20 between nodes. |
| macOS and others | The single-node fallback. An Apple M-series part is one NUMA domain. |

A probe that produces a distance matrix of the wrong shape is replaced by that uniform 10 and 20 matrix rather than failing later.

### Cluster-size detection

Separately from the NUMA partitioning, the probe finds the size of the local cache-sharing cluster: how many logical processors share one L3 slice or its equivalent. The work-stealing deques group worker indices by that size to label a thief's distance from its victim: two workers whose indices differ only in the lowest bit as SMT siblings (`SmtLocal`), two in the same cluster-sized group as one cluster (`IntraCcx`), and any other pair as `Public`.

| Vendor and architecture | Probe | Returns |
|-------------------------|-------|---------|
| x86-64, `AuthenticAMD` | CPUID leaf `0x8000_001D`, sub-leaf 3, the deterministic cache leaf for L3. | The CCX size, the cores sharing one L3 slice. |
| x86-64, `GenuineIntel` | CPUID leaf `1Fh` v2 extended topology, the Module domain. | The module or tile size, Sapphire Rapids and later. |
| aarch64, Linux | `/sys/devices/system/cpu/cpu0/topology/cluster_id`, agreed across CPUs. | The DSU cluster size, ARMv8 DynamIQ. |
| aarch64, macOS | `sysctl hw.perflevel0.physicalcpu`. | The Apple silicon P-cluster size. |
| Other | None. | 0. |

The field stores the base-2 logarithm of the cluster size in logical processors, rounded down: 3 for an 8-core AMD CCX (Zen 1 to 4) and for an Apple M1 Pro's 8 P-cores, 3 for a one-tile Sapphire Rapids part of about 15 cores, and `log2(total_cores)` for a Graviton with one large cluster. The Intel Module domain is the counterpart of AMD's CCX, read from a different leaf: type 3 in CPUID `1Fh`, by the `CPU_DOMAIN` enum in Intel's [SDM-Processor-Topology-Enumeration](https://github.com/intel/SDM-Processor-Topology-Enumeration) reference, the chiplet boundary on Sapphire Rapids and later.

### Methods

| Method | Returns |
|--------|---------|
| `distance(a, b)` | The distance between nodes `a` and `b`, and 10 when either is out of range. |
| `is_multi_node()` | Whether `num_nodes` is 2 or more. |
| `cpus_in_node(node)` | The logical CPU ids in `node`. |
| `NumaTopology::fallback()` | The single-node snapshot used on macOS, when a probe fails, and in tests. |
| `NumaTopology::detect()` | A fresh probe; the cached `numa_topology()` still returns the snapshot it took first. |

## `TopologyLatencyTable`

Defined in [`src/sched/numa_latency.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/numa_latency.rs); `flynnel::sched::topology_latency_table()` returns the cached `Option<&'static TopologyLatencyTable>`.

The sync latency between each pair of cores, measured by ping-pong between pinned threads. No dispatch path reads it; it reports the host's latencies for a caller to inspect. It measures sync latency only, not transfer throughput, and never reads the SLIT, whose numbers are relative integers rather than nanoseconds.

| Member | Meaning |
|--------|---------|
| `n()` | The number of cores measured. |
| `latency_ns(src, dst)` | The one-way sync latency from `src` to `dst` in nanoseconds; 0 when `src` equals `dst` or either is out of range. |
| `min_offdiag_ns()`, `max_offdiag_ns()`, `mean_offdiag_ns()` | The smallest, largest and mean latency between distinct cores. |
| `format_as_matrix()` | The table as a text matrix, for debugging. |
| `iters` | The ping-pong iterations each pair ran. |
| `calibration_wall_ns` | The wall time the sweep took. |

The table is symmetric, with zeros on the diagonal.

| Function or constant | Meaning |
|----------------------|---------|
| `topology_latency_table()` | The cached table, measured on first use; `None` when `core_affinity::get_core_ids()` reports no core to pin to. |
| `calibrate_table(iters)` | One measurement, not cached, at `iters` iterations a pair, clamped to 32 through 4096. |
| `CALIBRATION_BUDGET` | 500 ms. No calibration applies it: the process-wide table's first calibration has no time limit and no fallback. |
| `DEFAULT_PING_PONG_ITERS`, `MIN_PING_PONG_ITERS`, `MAX_PING_PONG_ITERS` | 200, 32 and 4096. |

## How they compose

When a [`JobPlan`](JobPlan-Reference.md) is dispatched:

1. [`pick_tier(plan, numa_topology())`](Foundation-Types-Reference.md#schedtier) returns the scheduler tier. It reads `is_multi_node()`: on a single-node host the `Hierarchical` band runs as `Local`, or as `Inline` when its batch is under 32 and nothing promotes it.
2. The pool sizes each node's workers. By default each node gets as many primaries as node 0 has logical CPUs. `FLYNNEL_SCHED_WORKERS=N` sets N a node, and `FLYNNEL_SCHED_PHYSICAL_ONLY=on` or `FLYNNEL_SCHED_SMT=off` sets the node's physical cores, its logical CPUs over the SMT width from `cpu_info()`. Where the primaries leave some of a node's logical CPUs uncovered, the node also gets `primaries * (smt - 1)` SMT siblings, parked except during a dispatch with `use_smt`.
3. `NumaAlloc` reads `numa_topology()` to resolve `NUMA_NODE_LOCAL` to the calling thread's node.

The three probes are independent. The latency table is measured on the first call to `topology_latency_table()`, so a program that never calls it never runs the sweep.
