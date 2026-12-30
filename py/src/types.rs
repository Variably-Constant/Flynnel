//! The enums more than one family names.
//!
//! Each is the crate's own enum under the same variant names, so a reader of
//! Flynnel's documentation finds what they expect, and each is where the
//! crate puts it: at the package root when the crate re-exports it there,
//! otherwise in the submodule named for its crate module. One macro declares
//! each with a conversion each way that matches every variant by name, so a
//! variant the crate adds fails this build until it is mirrored here.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use crate::module_at;

/// Declares a Python enum that copies a crate enum, variant for variant,
/// with a `From` conversion each way and the dotted path it is registered
/// at. The module name and path are passed as single tokens, so the class
/// attribute gets a plain string. The crate's path is passed as identifiers
/// joined by `::`, because a `path` fragment cannot be followed by `in` and
/// an identifier can. The conversions refer to the crate's enum through a
/// local alias, because the path is a repetition of its own and cannot be
/// used inside the repetition over the variants. A variant may give the
/// crate's discriminant (`Name = 3`); the Python enum's integer value is
/// then that number.
macro_rules! mirror_enum {
    (
        $(#[$doc:meta])*
        $name:ident mirrors $($krate:ident)::+ in $module:tt at $at:tt {
            $($(#[$vdoc:meta])* $variant:ident $(= $value:literal)?,)+
        }
    ) => {
        $(#[$doc])*
        #[pyclass(module = $module, eq, eq_int, frozen, hash, from_py_object)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $($(#[$vdoc])* $variant $(= $value)?,)+
        }

        impl $name {
            /// The class's dotted path under the package root; empty
            /// for the root itself.
            pub(crate) const AT: &'static str = $at;
        }

        impl From<$($krate)::+> for $name {
            fn from(value: $($krate)::+) -> Self {
                type Mirror = $($krate)::+;
                match value {
                    $(Mirror::$variant => Self::$variant,)+
                }
            }
        }

        impl From<$name> for $($krate)::+ {
            fn from(value: $name) -> Self {
                type Mirror = $($krate)::+;
                match value {
                    $($name::$variant => Mirror::$variant,)+
                }
            }
        }
    };
}

pub(crate) use mirror_enum;

mirror_enum! {
    /// How the scheduler classifies a dispatch, which sets SMT activation
    /// and the per-element cost estimate together.
    DispatchProfile mirrors flynnel::DispatchProfile in "flynnel" at "" {
        /// Long dependency chains, where an SMT sibling fills the bubbles
        /// between stalls. Siblings active, four times oversubscribed.
        LatencyBound,
        /// Issue-port saturated, where a sibling only contests the same
        /// execution unit. Siblings parked, twice oversubscribed.
        PortBound,
        /// Irregular memory work, where a sibling overlaps its own misses
        /// with the first one's stalls. Siblings active.
        MemoryBound,
        /// Sequential streaming, where two threads on one core halve each
        /// other's bandwidth. Siblings parked, twice oversubscribed.
        Streaming,
        /// The caller said nothing: conservative defaults and no cost
        /// estimate, which also turns off the cost-derived tuning.
        Unspecified,
    }
}

mirror_enum! {
    /// Which scheduler tier runs a job.
    SchedTier mirrors flynnel::SchedTier in "flynnel" at "" {
        /// No scheduler at all: serial in the caller, which is right when
        /// any dispatch would cost more than the work.
        Inline,
        /// The workers of one NUMA node, which take work from each other.
        Local,
        /// Runs in the same way as Local. It is the tier of the larger items,
        /// with k_outer 8 to 10, on a computer with several NUMA nodes.
        Hierarchical,
        /// Runs in the same way as Local. It is the tier of the largest items,
        /// with k_outer 11 or more.
        Federated,
    }
}

mirror_enum! {
    /// The accuracy a primitive is asked for.
    Variant mirrors flynnel::Variant in "flynnel" at "" {
        /// Bit-exact and correctly rounded, which is what the verification
        /// chain compares.
        Correct,
        /// Within one unit in the last place, not necessarily correctly
        /// rounded.
        Faithful,
        /// Best effort, with a bounded but unstated error.
        Fast,
    }
}

mirror_enum! {
    /// The kernel target a plan selects. A class is a code path, not a
    /// device: the backend family reports which classes this host can use.
    HwClass mirrors flynnel::HwClass in "flynnel" at "" {
        /// Plain scalar, available everywhere.
        Scalar,
        /// SSE2, which every x86_64 has.
        Sse2,
        /// AVX2 with FMA.
        Avx2,
        /// AVX-512 Foundation.
        Avx512f,
        /// AVX-512 BF16.
        Avx512Bf16,
        /// AVX-512 VNNI.
        Avx512Vnni,
        /// AVX-512 VBMI2, the byte and word compress-expand rung.
        Avx512Vbmi2,
        /// VEX-encoded AVX-VNNI, for hybrid clients whose efficiency cores
        /// have no AVX-512.
        AvxVnniVex,
        /// GFNI at 128 or 256 bits without AVX-512.
        Gfni,
        /// AVX-512 FP16, full half-precision arithmetic.
        Avx512Fp16,
        /// AVX10.2, the converged vector ISA.
        Avx10_2,
        /// ARMv8 NEON.
        Neon,
        /// ARMv9 SVE2.
        Sve2,
        /// ARMv9-A Scalable Matrix Extension.
        Sme,
        /// Intel AMX BF16 tiles.
        AmxBf16,
        /// Intel AMX INT8 tiles.
        AmxInt8,
        /// Intel AMX FP16 tiles.
        AmxFp16,
        /// NVIDIA Hopper tensor cores.
        TensorCoreHopper,
        /// NVIDIA Blackwell tensor cores.
        TensorCoreBlackwell,
    }
}

mirror_enum! {
    /// Which bisect shape a dispatch uses when the default lazy-steal one is
    /// overridden.
    BisectVariant mirrors flynnel::BisectVariant in "flynnel" at "" {
        /// Clamp the upfront leaf count to one per worker, so the tree is
        /// shallower than the shipped baseline.
        ProducerMaxLenWorkers,
        /// Start at one leaf per worker and replenish on each observed
        /// steal, the rayon formula.
        RayonStyleReplenish,
    }
}

mirror_enum! {
    /// How far a pushed right-half may be stolen from, in cache-coherence
    /// distance.
    DequeTier mirrors flynnel::sched::deque_tier::DequeTier
        in "flynnel.sched.deque_tier" at "sched.deque_tier" {
        /// The same physical core, where SMT siblings share L1d. Only the
        /// sibling may steal.
        SmtLocal,
        /// The same cluster, sharing L2 or L3. About thirty nanoseconds to
        /// bounce a line.
        IntraCcx,
        /// The same socket across clusters. Fifty to a hundred.
        CrossCcx,
        /// Anywhere, including across nodes. About two hundred.
        Public,
    }
}

mirror_enum! {
    /// What a caller knows about the shape of one leaf's work, which lets
    /// the classifier route correctly on the first call instead of after
    /// the observer has refined it.
    LeafShape mirrors flynnel::LeafShape in "flynnel" at "" {
        /// Compute bound on the issue port: integer multiply, FMA, compare.
        /// Siblings would contest the same port.
        PortCompute,
        /// Compute bound on a long floating-point dependency chain.
        /// Siblings fill the bubbles.
        LatencyCompute,
        /// Sequential streaming, bound by per-core bandwidth.
        Streaming,
        /// Irregular access: gather, scatter, pointer chase.
        Gather,
        /// Mixed or unknown, which falls back to the heuristics.
        Unknown,
    }
}

mirror_enum! {
    /// The class a site's observer derives from what it measured, or that a
    /// caller states outright.
    WorkloadClass mirrors flynnel::WorkloadClass in "flynnel" at "" {
        /// Tiny per-item cost, under about fifty nanoseconds, where
        /// dispatching costs more than the work.
        FineGrain,
        /// Fifty to five hundred nanoseconds an item, port saturated.
        PortBound,
        /// Over five hundred, on long floating-point chains.
        LatencyBound,
        /// Irregular memory.
        MemoryBound,
        /// Sequential streaming.
        Streaming,
    }
}

mirror_enum! {
    /// Which shape an N-way cooperative join takes.
    CooperativeRouting mirrors flynnel::sched::adaptive_cooperative::CooperativeRouting
        in "flynnel.sched.adaptive_cooperative" at "sched.adaptive_cooperative" {
        /// Defer: a plan defers to the process tag, and the tag defers to
        /// the population heuristic.
        Auto,
        /// The tree bisect, whose amortized setup wins for short closures.
        ForceTree,
        /// Mailbox distribution, one closure per peer, for an N that
        /// matches the pool.
        ForceMailbox,
        /// Deque fan-out, for closures whose costs differ enough that
        /// mailbox concentration would pin a slow one.
        ForceDeque,
    }
}

mirror_enum! {
    /// Which bisect-variant routing table the process consults.
    VariantRouting mirrors flynnel::sched::adaptive_variant_routing::VariantRouting
        in "flynnel.sched.adaptive_variant_routing" at "sched.adaptive_variant_routing" {
        /// Take the CPUID-resolved default for this vendor.
        Auto,
        /// No variant routing: every dispatch uses the default lazy-steal
        /// bisect.
        Default,
        /// Batch-size-adaptive selection for port-bound work, which is the
        /// CPUID default on AMD.
        ComputeBatchAdaptive,
    }
}

/// The defaults each dispatch profile has, read from the crate's own
/// table.
#[pymethods]
impl DispatchProfile {
    /// The profile's default per-element cost in nanoseconds, or None where
    /// it supplies none.
    fn default_ns_per_elem(&self) -> Option<u32> {
        flynnel::DispatchProfile::from(*self).default_ns_per_elem()
    }

    /// Log2 of the profile's default leaves per worker.
    fn default_oversubscription_log2(&self) -> u8 {
        flynnel::DispatchProfile::from(*self).default_oversubscription_log2()
    }

    /// Whether the profile wakes the SMT siblings.
    fn is_latency_bound(&self) -> bool {
        flynnel::DispatchProfile::from(*self).is_latency_bound()
    }

    /// Whether the profile routes through the SMT-sibling mailbox.
    fn use_mailbox_routing(&self) -> bool {
        flynnel::DispatchProfile::from(*self).use_mailbox_routing()
    }

    /// The coherence tier the profile pins the right-half push to, or None
    /// for the default broad steal.
    fn deque_tier_hint(&self) -> Option<DequeTier> {
        flynnel::DispatchProfile::from(*self)
            .deque_tier_hint()
            .map(DequeTier::from)
    }
}

/// Adds every enum here to the extension, each at its own path.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    module_at(root, DispatchProfile::AT)?.add_class::<DispatchProfile>()?;
    module_at(root, SchedTier::AT)?.add_class::<SchedTier>()?;
    module_at(root, Variant::AT)?.add_class::<Variant>()?;
    module_at(root, HwClass::AT)?.add_class::<HwClass>()?;
    module_at(root, BisectVariant::AT)?.add_class::<BisectVariant>()?;
    module_at(root, DequeTier::AT)?.add_class::<DequeTier>()?;
    module_at(root, LeafShape::AT)?.add_class::<LeafShape>()?;
    module_at(root, WorkloadClass::AT)?.add_class::<WorkloadClass>()?;
    module_at(root, CooperativeRouting::AT)?.add_class::<CooperativeRouting>()?;
    module_at(root, VariantRouting::AT)?.add_class::<VariantRouting>()?;
    Ok(())
}
