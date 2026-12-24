//! Declarative workload-shape API for `JobPlan`.
//!
//! The user describes their workload declaratively and the plan
//! takes its mailbox routing and oversubscription factor from the
//! shape, so user code stops naming `with_mailbox_routing` and
//! `with_oversubscription_log2` directly.
//!
//! The mapping runs once at plan construction and adds nothing to
//! the per-call dispatch path.
//!
//! ## The shape taxonomy
//!
//! Five workload shapes that map cleanly to the Flynn-axis
//! taxonomy + the K-hierarchy:
//!
//! | Shape          | Flynn axis | Burst | Mailbox                 | Oversubscription |
//! |----------------|------------|-------|-------------------------|------------------|
//! | `Streaming`    | SISD       | no    | no                      | plan's own       |
//! | `ProducerFast` | SIMC       | yes   | no                      | 2 at burst >= 64 |
//! | `WorkSteal`    | MIMD       | no    | no                      | 2 at 8 consumers |
//! | `Cooperative`  | SIMC/MIMC  | yes   | yes when `n_cores >= 8` | plan's own       |
//! | `VariantRace`  | MISD       | no    | no                      | 0                |
//!
//! ## Mapping vs the existing K-axis hints
//!
//! [`WorkloadShape`] is the high-level API. Internally it maps to
//! the existing low-level hints already on `JobPlan`:
//! - `use_mailbox_routing`: sends `join`'s right half to an idle SMT
//!   sibling's mailbox
//! - `oversubscription_log2`: leaf-count multiplier for splitting
//!
//! Power users keep direct access to the low-level hints; the
//! shape API is the convenience surface that captures the common
//! cases without forcing the user to learn the K-axis vocabulary.

#![allow(clippy::missing_errors_doc)]

/// Declarative high-level workload-shape hint. Maps to the
/// low-level K-axis hints on [`crate::sched::JobPlan`] via
/// [`JobPlan::with_workload_shape`](crate::sched::JobPlan::with_workload_shape).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum WorkloadShape {
    /// Single-producer streaming: SISD work that goes through the
    /// scheduler only for orchestration. Leaves mailbox routing off
    /// and the plan's oversubscription factor as it is.
    Streaming,
    /// Producer-fast burst: SIMC pattern where the producer emits
    /// N jobs rapidly (cooperative_join_n_flat fan-out, parallel
    /// loop chunking). Sets an oversubscription factor of 2 at a
    /// burst of 64 or more, and 1 below it.
    ProducerFast {
        /// Approximate burst size (number of jobs the producer
        /// emits between waits). Used to size the oversubscription
        /// hint; larger bursts get more steal headroom.
        burst: u32,
    },
    /// Many-consumer work-stealing: MIMD pattern where independent
    /// workers steal from each other's deques. Sets an
    /// oversubscription factor of 2 at 8 consumers or more, and 1
    /// below.
    WorkSteal {
        /// Number of cooperating consumers.
        n_consumers: u32,
        /// Approximate per-consumer batch size; `hints` does not
        /// read it.
        batch_size: u32,
    },
    /// Cooperative cross-core work: SIMC/MIMC pattern. Turns
    /// mailbox routing on at 8 cores or more, and leaves the plan's
    /// oversubscription factor as it is.
    Cooperative {
        /// Number of cores participating in the cooperative
        /// dispatch; 8 or more turns mailbox routing on.
        n_cores: u32,
    },
    /// Variant racing: MISD pattern where the same work runs in
    /// multiple variants (correct / faithful / fast) and the first
    /// to finish wins. Sets an oversubscription factor of 0, one
    /// leaf a worker.
    VariantRace {
        /// Number of variant racers (typically 2-3); `hints` does
        /// not read it.
        n_variants: u32,
    },
}

/// Plan-level adjustments derived from a [`WorkloadShape`]. Used
/// by [`crate::JobPlan::with_workload_shape`] to set multiple
/// low-level hints atomically.
#[derive(Copy, Clone, Debug)]
pub struct WorkloadShapeHints {
    /// Whether to enable mailbox routing for the right-half push
    /// in `join`.
    pub use_mailbox_routing: bool,
    /// Oversubscription factor `log2(leaves_per_worker)`. None
    /// means "use the plan's existing oversubscription_log2".
    pub oversubscription_log2: Option<u8>,
    /// Whether the shape is a burst one. Nothing reads it: a
    /// cooperative fan-out always pushes in bursts, and `join`
    /// always pushes one job.
    pub use_burst: bool,
}

impl WorkloadShape {
    /// Resolve the shape to the low-level hints. Pure mapping;
    /// zero per-op cost.
    pub const fn hints(self) -> WorkloadShapeHints {
        match self {
            WorkloadShape::Streaming => WorkloadShapeHints {
                use_mailbox_routing: false,
                oversubscription_log2: None,
                use_burst: false,
            },
            WorkloadShape::ProducerFast { burst } => WorkloadShapeHints {
                use_mailbox_routing: false,
                // Larger bursts get more oversubscription so each
                // worker has steal-headroom for variance.
                oversubscription_log2: Some(if burst >= 64 { 2 } else { 1 }),
                use_burst: true,
            },
            WorkloadShape::WorkSteal {
                n_consumers,
                batch_size: _,
            } => WorkloadShapeHints {
                use_mailbox_routing: false,
                // Many consumers benefit from oversubscription;
                // few don't.
                oversubscription_log2: Some(if n_consumers >= 8 { 2 } else { 1 }),
                use_burst: false,
            },
            WorkloadShape::Cooperative { n_cores } => WorkloadShapeHints {
                // The plan's flag routes `join`'s right half to an
                // idle SMT sibling's mailbox. A cooperative fan-out
                // takes its mailbox shape from the call made and
                // `mailbox_gate` in cooperative.rs, not from this flag.
                use_mailbox_routing: n_cores >= 8,
                oversubscription_log2: None,
                use_burst: true,
            },
            WorkloadShape::VariantRace { n_variants: _ } => WorkloadShapeHints {
                use_mailbox_routing: false,
                // One leaf a worker, whatever the racer count.
                oversubscription_log2: Some(0),
                use_burst: false,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_maps_to_minimal_hints() {
        let h = WorkloadShape::Streaming.hints();
        assert!(!h.use_mailbox_routing);
        assert!(!h.use_burst);
    }

    #[test]
    fn producer_fast_enables_burst() {
        let h = WorkloadShape::ProducerFast { burst: 64 }.hints();
        assert!(h.use_burst);
        assert_eq!(h.oversubscription_log2, Some(2));
    }

    #[test]
    fn producer_fast_small_burst_lower_oversubscription() {
        let h = WorkloadShape::ProducerFast { burst: 8 }.hints();
        assert_eq!(h.oversubscription_log2, Some(1));
    }

    #[test]
    fn work_steal_does_not_burst() {
        let h = WorkloadShape::WorkSteal { n_consumers: 4, batch_size: 16 }.hints();
        assert!(!h.use_burst);
        assert_eq!(h.oversubscription_log2, Some(1));
    }

    #[test]
    fn cooperative_enables_mailbox_at_threshold() {
        let small = WorkloadShape::Cooperative { n_cores: 4 }.hints();
        assert!(!small.use_mailbox_routing);
        let large = WorkloadShape::Cooperative { n_cores: 16 }.hints();
        assert!(large.use_mailbox_routing);
        assert!(large.use_burst);
    }

    #[test]
    fn variant_race_does_not_burst() {
        let h = WorkloadShape::VariantRace { n_variants: 3 }.hints();
        assert!(!h.use_burst);
        assert_eq!(h.oversubscription_log2, Some(0));
    }
}
