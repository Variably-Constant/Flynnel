---
title: Foundation Types Reference
weight: 2
---

The vocabulary every Flynnel call site uses. Nine small types: [`Variant`](#variant), [`SchedTier`](#schedtier), [`HwClass`](#hwclass), [`DispatchProfile`](#dispatchprofile), [`OpClass`](#opclass-trait), [`WorkloadClass`](#workloadclass), [`WorkloadShape`](#workloadshape), [`KGating`](#kgating) and [`BisectVariant`](#bisectvariant). Each enum derives `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq` and `Hash` and depends on nothing outside the crate.

## `Variant`

Defined in [`src/foundation.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/foundation.rs).

```rust,ignore {listing="true"}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Variant {
    #[default]
    Correct,
    Faithful,
    Fast,
}
...
pub const ALL: [Variant; 3] = [Variant::Correct, Variant::Faithful, Variant::Fast];
...
pub fn requires_bit_exact(self) -> bool {
```

The precision contract a primitive offers. A primitive that can support several variants ships all three; one that cannot, such as an equality test, ships one and says which.

| Variant | Meaning | Use for |
|---------|---------|---------|
| `Correct` | A bit-exact, correctly rounded result. The verification chain (BLAKE3 over per-stripe outputs, with Merkle-root agreement across replicas) uses this variant. | Reproducible results, CPU and GPU bit parity, and replica verification. |
| `Faithful` | Within 1 ulp of the exact result, not necessarily correctly rounded, in exchange for about twice the throughput. | Work that tolerates a 1-ulp envelope. |
| `Fast` | A best-effort result with a bounded but unspecified error. | Inner iterates of refinement schemes that recover precision elsewhere, such as Newton seeds and AGM start points. |

`Variant::ALL` lists the variants by accuracy, highest first. `requires_bit_exact` is true only for `Correct`. `Display` writes `correct`, `faithful` or `fast`. The enum's default is `Correct`; every `JobPlan` constructor sets `Faithful`.

## `SchedTier`

Defined in [`src/foundation.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/foundation.rs).

```rust,ignore {listing="true"}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SchedTier {
    #[default]
    Inline,
    Local,
    Hierarchical,
    Federated,
}
...
pub const ALL: [SchedTier; 4] = [
    SchedTier::Inline,
    SchedTier::Local,
    SchedTier::Hierarchical,
    SchedTier::Federated,
];
...
pub fn spin_rounds(self) -> u32 {
```

Which scheduler tier runs a job. [`pick_tier`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/plan.rs) sets it per call: `kband_for(k_outer)` gives a band, and the batch size, the overrides below and the NUMA topology then move the job within it.

| Tier | Execution | Band |
|------|-----------|------|
| `Inline` | Serial in the caller, with no scheduler overhead. | `k_outer` 4 or under. A batch of 256 or more, or any override below, promotes it to `Local`. |
| `Local` | Work-stealing in one arena inside one NUMA node: child stealing, randomized victims, a Chase-Lev deque. | `k_outer` 5 to 7. A batch under 32 with no override folds it to `Inline`. |
| `Hierarchical` | One arena per NUMA node, with leader-driven steals across arenas. | `k_outer` 8 to 10. On a single-node host it is `Local`, with the same fold under 32. |
| `Federated` | Per-NUMA arenas, tiered storage and per-NUMA constant replication, in a FLINT-style pull pool. | `k_outer` 11 or more. |

The overrides:

- A `leaf_shape` other than `Unknown` is the caller stating the work is parallel, and at a batch of 8 or more it moves an `Inline`-band job to `Local` whatever `k_outer` is. It is the one unambiguous opt-in, because the classifier fills `bisect_variant` and `estimated_per_item_ns` with its own defaults.
- A stated `estimated_per_item_ns` whose product with `batch_size` is at least the host's measured collapse threshold promotes at any batch size. A cost the classifier filled in does not.
- A matrix-extension `hw_class` with more than one item and no stated cost promotes a batch that would otherwise run inline.
- `use_smt` promotes in the same way.

`SchedTier::ALL` lists the tiers by ascending parallelism cost. `spin_rounds` gives the `thread::yield_now()` rounds a worker runs before parking: 0 for `Inline`, 8 for `Local`, 32 for `Hierarchical` and 0 for `Federated`, chosen from observations on Zen+ and Skylake-X. `Display` writes `inline`, `local`, `hierarchical` or `federated`. The default is `Inline`.

## `HwClass`

Defined in [`src/foundation.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/foundation.rs).

```rust,ignore {listing="true"}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum HwClass {
    #[default]
    Scalar,
    Sse2,
    Avx2,
    Avx512f,
    Avx512Bf16,
    Avx512Vnni,
    Avx512Vbmi2,
    AvxVnniVex,
    Gfni,
    Avx512Fp16,
    Avx10_2,
    Neon,
    Sve2,
    Sme,
    AmxBf16,
    AmxInt8,
    AmxFp16,
    TensorCoreHopper,
    TensorCoreBlackwell,
}
...
pub fn is_matrix_extension(self) -> bool {
```

The hardware class a primitive may target, which selects the kernel variant the scheduler dispatches to. It is orthogonal to `SchedTier`.

| Class | Regime | Hardware | `Display` |
|-------|--------|----------|-----------|
| `Scalar` | Scalar | Always available. | `scalar` |
| `Sse2` | Vector | Every x86-64. | `sse2` |
| `Avx2` | Vector, with FMA | Haswell and later, Zen 2 and later. | `avx2` |
| `Avx512f` | Vector | Skylake-X and later, Zen 4 and later. | `avx512f` |
| `Avx512Bf16` | Vector, bf16 | Sapphire Rapids and later, a Zen 4 client subset. | `avx512bf16` |
| `Avx512Vnni` | Vector, int8 dot | Cascade Lake and later, Zen 4 desktop. | `avx512vnni` |
| `Avx512Vbmi2` | Vector, byte and word compress, expand and funnel shift | Ice Lake and later, Zen 4 and later. | `avx512vbmi2` |
| `AvxVnniVex` | Vector, VEX-encoded int8 dot | Hybrid Intel clients whose E-cores have no AVX-512 (Alder Lake, Raptor Lake). | `avx-vnni` |
| `Gfni` | Vector, per-byte bit permutation at 128 and 256 bits | The same hybrid parts. | `gfni` |
| `Avx512Fp16` | Vector, full f16 arithmetic | Sapphire Rapids and later. | `avx512fp16` |
| `Avx10_2` | Vector, the versioned converged ISA: 512 bits on every core, bf16 arithmetic, FP8 converts | Detected through CPUID leaf 0x24's version field. | `avx10.2` |
| `Neon` | Vector | ARMv8. | `neon` |
| `Sve2` | Vector, scalable | ARMv9. | `sve2` |
| `Sme` | Matrix extension | ARMv9-A SME, Apple M4 and later. | `sme` |
| `AmxBf16` | Matrix extension | Intel AMX BF16, Sapphire Rapids and later. | `amx-bf16` |
| `AmxInt8` | Matrix extension | Intel AMX INT8, Sapphire Rapids and later. | `amx-int8` |
| `AmxFp16` | Matrix extension | Intel AMX FP16, Granite Rapids and later. | `amx-fp16` |
| `TensorCoreHopper` | Matrix extension | NVIDIA sm_90 with WGMMA and TMA. | `tc-hopper` |
| `TensorCoreBlackwell` | Matrix extension | NVIDIA sm_100 with tcgen05, tensor memory and dual-SM 256x256 MMA. | `tc-blackwell` |

`is_matrix_extension` is true for `Sme`, the three `Amx` classes and the two tensor-core classes. Those need mode-region batching (see [`mode_region::run_in_region`](Sched-Module-Reference.md#mode_region)), because a kernel's entry cost is paid per region rather than per op, and declaring one steers [`SchedTier`](#schedtier): a tile batch too small to clear the inline fold dispatches instead of running on the caller. The smallest tile such a class means is a multiply-accumulate over a 16x16 block. The vector classes steer nothing, since they say nothing the batch size does not.

The class states the regime, not that the host has the unit. It describes the shape of the work: tile dispatch, entered as a mode region, with entry costs paid per region. `ScalarFallback` lets `run_in_region` code compile and run where the extension is absent, so a matrix-extension class on vector hardware emulating tile ops is accurate. The default is `Scalar`.

## `DispatchProfile`

Defined in [`src/dispatch_profile.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/dispatch_profile.rs).

```rust,ignore {listing="true"}
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DispatchProfile {
    LatencyBound,
    PortBound,
    MemoryBound,
    Streaming,
    Unspecified,
}
...
pub fn default_ns_per_elem(self) -> Option<u32> {
...
pub fn default_oversubscription_log2(self) -> u8 {
...
pub fn is_latency_bound(self) -> bool {
...
pub fn use_mailbox_routing(self) -> bool {
...
pub fn deque_tier_hint(self) -> Option<crate::sched::deque_tier::DequeTier> {
```

The scheduler's own classification of a dispatch. It needs two facts about a job: whether SMT siblings help (latency-bound and memory-bound work) or hurt (port-bound and streaming work), and roughly what each element costs. A profile names both, so the per-call tuning (leaf count, inline collapse, SMT activation) has its inputs without the caller setting each knob.

| Profile | SMT siblings | Cost per element | Oversubscription (`log2`) | Use for |
|---------|--------------|------------------|---------------------------|---------|
| `LatencyBound` | Active | 600 ns | 2, four leaves a worker | Long dependency chains: chained sqrt or division, Newton iteration, FMA chains with register dependencies, branchy adaptive integrators. |
| `PortBound` | Parked | 12 ns | 1, two leaves a worker | A saturated issue port: chained integer multiply, throughput-bound packed SIMD with no dependency between elements. |
| `MemoryBound` | Active | 50 ns | 1 | Independent loads at unpredictable addresses: sparse matvec, pointer chasing, gather and scatter, hash probes. |
| `Streaming` | Parked | 50 ns | 1 | Sequential bandwidth-bound scans: byte scans, histograms, per-pixel image kernels, CSV parsing, where two siblings on one core share the same L2 and L3 bandwidth. |
| `Unspecified` | Parked | None | 1 | No profile information; cost-derived oversubscription is off. |

`use_mailbox_routing` is false and `deque_tier_hint` is `None` for every profile: routing a bisection's right halves through the SMT-sibling mailbox, or pinning them to a narrower deque tier, concentrated the load on one SMT pair and regressed Compute/100k seven times and Heavy/100k six times on a Zen+ Ryzen 7 2700. `JobPlan::with_mailbox_routing(true)` and `JobPlan::with_deque_tier_hint` turn them on for a workload known to fit.

`DispatchProfile` implements [`OpClass`](#opclass-trait), so it works with [`JobPlan::for_op_generic`](JobPlan-Reference.md#for_op_generic), and [`JobPlan::set_profile`](JobPlan-Reference.md#set_profile) sets all three knobs from it in one call. A crate with a richer classification of its own implements `OpClass` on its enum and maps each variant to a `DispatchProfile` to get the same tuning.

## `OpClass` trait

Defined in [`src/op_class.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/op_class.rs).

```rust,ignore {listing="true"}
pub trait OpClass: Copy + Clone + Eq + Hash + Debug + 'static {
    fn is_latency_bound(&self) -> bool;
}
```

The trait a domain-specific op enum implements. [`JobPlan::for_op_generic`](JobPlan-Reference.md#for_op_generic) reads this one boolean and stores it as the plan's `use_smt`. For the full defaults (cost estimate and oversubscription), map the enum to a `DispatchProfile` and use `set_profile`.

```rust {filename="op_class.rs"}
use flynnel::{JobPlan, OpClass};

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum MyOp {
    Compress,
    Encrypt,
    HashLookup,
}

impl OpClass for MyOp {
    /// A hash lookup chases pointers and stalls; the other two keep
    /// their execution ports busy.
    fn is_latency_bound(&self) -> bool {
        matches!(self, MyOp::HashLookup)
    }
}

fn main() {
    for op in [MyOp::Compress, MyOp::Encrypt, MyOp::HashLookup] {
        let plan = JobPlan::for_op_generic(8, 1024, op);
        println!("{op:?}: use_smt = {}", plan.use_smt);
    }
}
```

```text {filename="Output"}
Compress: use_smt = false
Encrypt: use_smt = false
HashLookup: use_smt = true
```

The op is read when the plan is built; a dispatch (`join`, `for_each_chunk`, `cooperative_join_n`) reads `plan.use_smt`, not the op.

## `WorkloadClass`

Defined in [`src/sched/adaptive_profile.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_profile.rs).

```rust,ignore {listing="true"}
pub enum WorkloadClass {
    FineGrain,
    PortBound,
    LatencyBound,
    MemoryBound,
    Streaming,
}
...
pub fn to_dispatch_profile(self) -> DispatchProfile {
...
pub fn migrate_workload_class(class: WorkloadClass) {
...
pub fn active_workload_class() -> WorkloadClass {
```

The classification an application states for its workload, which maps to a [`DispatchProfile`](#dispatchprofile). The application observes its workload, from measured per-item times or from what it knows, and calls [`migrate_workload_class`](Sched-Module-Reference.md#adaptive_profile) when the active class no longer fits.

| Class | Profile | Use for |
|-------|---------|---------|
| `FineGrain` | `PortBound` | A tiny per-item cost, under about 50 ns, where dispatch overhead dominates and the inline collapse sizes the call. |
| `PortBound` | `PortBound` | About 50 to 500 ns an item on a saturated port, typically integer multiply or FMA. |
| `LatencyBound` | `LatencyBound` | Over about 500 ns an item, with long floating-point dependency chains; SMT siblings fill the stalls. |
| `MemoryBound` | `MemoryBound` | Irregular memory-bound access: sparse matvec, pointer chasing, hash probes; SMT siblings overlap the misses. |
| `Streaming` | `Streaming` | Sequential bandwidth-bound scans: byte scans, image kernels, histograms; SMT siblings stay parked. |

`FineGrain` and `PortBound` share `DispatchProfile::PortBound` because the inline collapse sizes each call separately from SMT activation. `migrate_workload_class` stores the class's profile as the process-wide active profile with one release store, and `active_workload_class` reads it back with one acquire load. Two things read the active profile: an `AdaptiveDispatcher` with no class of its own, when it builds a plan, and the leaf observer, which compares the class it measures against it before migrating it. `JobPlan::new` does not read it; it classifies from its own `k_outer` and `batch_size`. A dispatch pays nothing for any of this.

## `WorkloadShape`

Defined in [`src/sched/workload_shape.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/workload_shape.rs).

```rust,ignore {listing="true"}
pub enum WorkloadShape {
    Streaming,
    ProducerFast {
        burst: u32,
    },
    WorkSteal {
        n_consumers: u32,
        batch_size: u32,
    },
    Cooperative {
        n_cores: u32,
    },
    VariantRace {
        n_variants: u32,
    },
}
...
pub const fn hints(self) -> WorkloadShapeHints {
...
pub struct WorkloadShapeHints {
    pub use_mailbox_routing: bool,
    pub oversubscription_log2: Option<u8>,
    pub use_burst: bool,
```

A statement of what the workload is, which [`JobPlan::with_workload_shape`](JobPlan-Reference.md#builder-methods) turns into three knobs once, when the plan is built, so the dispatch path stays plain atomic operations.

| Shape | Flynn axis | Knobs, from `hints()` |
|-------|------------|-----------------------|
| `Streaming` | SISD | Nothing set; the plan uses its own oversubscription. |
| `ProducerFast { burst }` | SIMC | Burst on; oversubscription 2 at a burst of 64 or more, else 1. |
| `WorkSteal { n_consumers, batch_size }` | MIMD | Oversubscription 2 at 8 or more consumers, else 1. |
| `Cooperative { n_cores }` | SIMC or MIMC | Burst on, and mailbox routing at 8 or more cores. |
| `VariantRace { n_variants }` | MISD | Oversubscription 0, one leaf a racer. |

A builder that sets the same knobs (`with_mailbox_routing`, `with_oversubscription_log2`) wins when it comes after `with_workload_shape`.

## `KGating`

Defined in [`src/sched/k_gating.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/k_gating.rs).

```rust,ignore {listing="true"}
pub enum KGating {
    CounterOnly,
    PerSlot,
    Auto,
}
...
pub fn resolved(self) -> KGating {
...
pub fn calibrate_k_gating() -> KGating {
```

Selects a worker's deque backing. Every `AdaptiveWorker` has an `AtomicU32` tag naming one of two backings, and a migration is one release store per worker; each push and pop reads the tag with one relaxed load before branching to the active backing.

| Variant | Backing | Suits |
|---------|---------|-------|
| `CounterOnly` | Fcl: one `bottom` counter for both ordering and publication, the Chase-Lev family. | Cores with smaller store buffers, such as in-order ARM and embedded parts. |
| `PerSlot` | KHL: a Vyukov sequence per slot, which spreads publication across an array of `seq` atomics. | Cores with large store buffers, such as Zen+ and Sapphire Rapids; on Zen+, KHL measured 1.74 to 1.99 times as fast as the baseline Chase-Lev deque, and Fcl 1.38 to 1.60. |
| `Auto` | The host calibration's winner. | Any host; `resolved()` returns the winner, read from the host's calibration table where one is stored and measured otherwise. |

`LocalArena::migrate_all_workers_k_gating` asks every worker to switch its tag: each worker switches its own at its next idle, and an external slot switches when a caller next claims it, so nothing is pushed to a backing that has gone dormant, and a busy worker uses its current backing until then. `AdaptiveDispatcher::migrate_k_gating` calls it. A plan cannot set the backing for one dispatch, because the tag belongs to the worker. [`calibrate_k_gating`](Sched-Module-Reference.md#k_gating) runs the per-host probe.

## `BisectVariant`

Defined in [`src/sched/plan.rs`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/plan.rs).

```rust,ignore {listing="true"}
pub enum BisectVariant {
    ProducerMaxLenWorkers,
    RayonStyleReplenish,
}
...
pub fn with_bisect_variant(mut self, variant: BisectVariant) -> Self {
```

Selects one of two alternative bisect policies for a call. With none set (`bisect_variant` is `None`), a dispatch uses the continuation-steal lazy bisect: the first level always splits, seeding one leaf per worker, and later levels run inline unless the dispatching worker's deque shows real steal pressure.

| Variant | What it changes | Measured |
|---------|-----------------|----------|
| `ProducerMaxLenWorkers` | Caps the upfront leaf count at one per worker, the count rayon's `LengthSplitter` starts with. | Zen 3 5700G, Compute/100k: 19.6 percent faster than the default. |
| `RayonStyleReplenish` | Starts at one leaf a worker and, on an observed steal, replenishes to `max(workers, splits / 2)`, as rayon 1.12's `Splitter::try_split` does. | Zen 3 5700G, Compute/10k: 37.6 percent faster than the default. |

[`adaptive_variant_routing`](https://github.com/Variably-Constant/Flynnel/blob/main/src/sched/adaptive_variant_routing.rs) sets the variant when a plan is built with `set_profile` or `JobPlan::new`, by a process-wide `VariantRouting`:

```rust,ignore {listing="true"}
pub enum VariantRouting {
    #[default]
    Auto,
    Default,
    ComputeBatchAdaptive,
}
...
pub fn active_variant_routing() -> VariantRouting {
...
pub fn migrate_variant_routing(routing: VariantRouting) {
```

`Auto` resolves from CPUID: `ComputeBatchAdaptive` on AMD and `Default` on Intel and others. `Default` sets no variant. `ComputeBatchAdaptive` sets `ProducerMaxLenWorkers` for a `PortBound` profile at a batch of 50 000 or more (`COMPUTE_BATCH_LARGE_N`) and `RayonStyleReplenish` below it, and none for any other profile; `WorkloadClass::FineGrain` and `PortBound` both map to that profile.

On a 12-thread Xeon Cascade Lake, a 44-thread EPYC 9B14 and a 16-thread Zen 3 5700G it won on AMD Compute and never slowed AMD Heavy, lost 5 to 9 percent on Intel Compute and Heavy/100k, and tied on Genoa, which is why only AMD defaults to it. `with_bisect_variant` on a plan takes precedence over the routing.
