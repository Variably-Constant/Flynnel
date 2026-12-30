//! # Flynnel
//!
//! Runs work on all the processors of a computer. You call one function. It
//! divides the work into parts, runs the parts on several threads at the same
//! time, and returns when the work is done.
//!
//! ## A first program
//!
//! The closure runs for every number, on all processors:
//!
//! ```
//! use flynnel::flat;
//!
//! let mut numbers: Vec<f64> = (1..=1_000_000).map(f64::from).collect();
//! flat::par_for_each_mut(&mut numbers, |n| *n = n.log2());
//! assert_eq!(numbers[1023], 10.0);
//! ```
//!
//! ## Which function to use
//!
//! | What you want | Functions |
//! |---|---|
//! | Change every item of a slice. | [`flat::par_for_each_mut`], [`for_each_chunk`] |
//! | Call a closure for every index, or for every part of a slice that it only reads. | [`for_each_indexed`], [`for_each_chunk_ref`] |
//! | Calculate one result from all indices, such as a sum. | [`sched::par_iter::reduce_chunks`] |
//! | Make a `Vec` with one item for every index. | [`sched::par_iter::collect_indexed`] |
//! | Run a built-in operation on an array, a text or files. | [`run_job`] with a type from [`kernels`] |
//! | Run two closures at the same time. | [`join`], [`flat::join`] |
//! | Run a list of closures at the same time. | [`cooperative_join_n`] |
//! | Run several versions of a calculation and use one result. | [`race_variants`], [`race_any`], [`explore_select`] |
//! | Use the processor and a graphics card at the same time. | [`join_hybrid`], [`hybrid_auto`], [`hybrid_auto_split`], [`hybrid_pipeline`] |
//!
//! Most functions take a [`JobPlan`], which describes the work: how many items
//! there are and how long one item takes. The functions in [`flat`] do not
//! need one. The module [`backend`] runs programs on a device, such as a
//! graphics card. The module [`sched`] has more functions for special cases.
//!
//! The [documentation](https://wiki.variablyconstant.com/flynnel/) has
//! tutorials and guides for Rust, Python and PowerShell.
//!
//! ## About the name
//!
//! In 1966, Michael J. Flynn divided computers into four classes: SISD, SIMD,
//! MISD and MIMD. The page
//! [Kinds Of Parallel Work](https://wiki.variablyconstant.com/flynnel/explanation/Extended-Flynn-Taxonomy/)
//! lists the functions of this crate for these classes and for four more.
//!
//! ## Sources
//!
//! The scheduler uses methods from these works:
//!
//! - rayon-core 1.13: the form of a job in a queue, the latch that a thread
//!   waits on, and the way workers go to sleep.
//! - ARCAS, arXiv:2503.11460: work that stays on one chiplet. See
//!   [`crate::numa_topology::NumaTopology::cluster_size_log2`].
//! - Libfork, arXiv:2402.18480: two ways to take work from another thread. This
//!   crate uses the one that is called child stealing.
//! - Olivier and Prins, ROSS '11: one worker of a node takes work from another
//!   node.
//! - arXiv:2401.04494: a worker first tries the queue that last had work for
//!   it.
//! - arXiv:2009.00202: a worker loads the data of a stolen job early.

#![deny(missing_docs)]
// Module-level docs in this crate intentionally reference private
// implementation details (algorithm constants like MIN_LEAF_ITEMS,
// HEARTBEAT_CYCLES; impl-detail state like the SET / UNSET latch
// constants) when explaining the reason for a design. Allow rustdoc to
// link to them without warning.
#![allow(rustdoc::private_intra_doc_links)]
// A link to an item behind a feature resolves with that feature on and
// dangles with it off, and neither `cargo check` configuration sees it
// because neither runs rustdoc. Rustdoc's own default for this lint is
// a warning, which a gate reading exit codes cannot act on, so the
// crate denies it and the doc leg gains the power to fail.
#![deny(rustdoc::broken_intra_doc_links)]

/// A note for whoever runs the program, formatted as `eprintln!`
/// formats and delivered through [`notice::set_sink`]'s sink, or to
/// stderr when none is installed. Defined ahead of every module so each
/// one can use it.
macro_rules! notice {
    ($($arg:tt)*) => {
        $crate::notice::emit(::core::format_args!($($arg)*))
    };
}

pub mod backend;
pub mod cpu_info;
pub mod dispatch_profile;
pub mod flat;
pub mod foundation;
#[cfg(feature = "gpu-peer")]
pub mod gpu_peer;
pub mod kernels;
pub mod notice;
pub mod numa_topology;
pub mod op_class;
pub mod sched;

pub use backend::{
    Backend, BackendCapabilities, BackendError, BackendRef, DispatchBackend, KernelArg,
    KernelHandle, backend_by_id, backends, cpu_backend, register_backend, unregister_backend,
    with_backend_by_id,
};
pub use backend::accel_op::{
    AccelOpId, AccelReport, RegisteredAccelOp, accel_op_name, accel_target,
    bind_accel_kernel, bind_accel_kernel_handle, dispatch_accel, register_accel_op,
    registered_accel_ops, unregister_accel_op,
};
pub use dispatch_profile::DispatchProfile;
pub use foundation::{HwClass, SchedTier, Variant};
pub use numa_topology::{NumaSource, NumaTopology, numa_topology};
pub use op_class::OpClass;

// Workhorse scheduling primitives, re-exported at the crate root so
// the common idiom is `flynnel::join` / `flynnel::for_each_chunk`
// rather than the deeper `flynnel::sched::arena::join` /
// `flynnel::sched::par_iter::for_each_chunk` paths. The deeper paths
// remain valid as aliases for callers that prefer the namespacing.
pub use sched::adaptive_profile::{LeafShape, WorkloadClass};
pub use sched::{BisectVariant, JobPlan};
pub use sched::arena::{join, join_context, join_default};
pub use sched::cooperative::cooperative_join_n;
pub use sched::call_site::{
    CallSiteState, Placement, RegisteredKeyedSite, RegisteredSite, SiteRef, caller_site,
    registered_keyed_sites, registered_sites, reset_all_sites, site_for_key, site_for_location,
};
pub use sched::cat::{CatCapability, CatError, L3Reservation};
pub use sched::{
    reset_spin_stats, set_spin_adaptive, set_spin_window, spin_adapt_decisions, spin_window,
    total_backend_monitor_arms, total_backend_monitor_waits, total_idle_yields,
    total_join_parks, total_latch_monitor_arms, total_latch_monitor_waits,
    total_long_yields, total_monitor_rounds, total_park_events, total_rescue_events,
    total_self_rescues, total_sleepless_backoffs, yield_histogram,
};
pub use sched::hybrid::{
    SplitReport, hybrid_auto, hybrid_auto_split, hybrid_auto_split_ranges, hybrid_pipeline,
    join_hybrid,
};
pub use sched::k_join::{k_join, k_join_with_plan};
pub use sched::{run_job, run_job_from};
pub use sched::par_iter::{for_each_chunk, for_each_chunk_ref, for_each_indexed};
pub use sched::par_iter::BackgroundStopped;
#[cfg(panic = "unwind")]
pub use sched::par_iter::{in_background_scope, in_background_scope_until};
pub use sched::race::{
    Agreement, Anytime, CancelToken, Settled, StatOpts, StatOutcome, explore_select, race_agree,
    race_any, race_deadline, race_quorum, race_refute, race_statistical, race_tournament,
    race_variants,
};
#[cfg(feature = "shared-memory-worker-reference")]
pub use sched::marshal::{Marshal, register_marshal_handler};
