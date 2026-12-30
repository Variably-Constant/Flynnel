//! Job plans: the settings a caller gives the scheduler for dispatching a
//! job.
//!
//! A plan is a value. It contains what the caller requested and nothing
//! derived. It is rebuilt into the crate's own `JobPlan` on each use,
//! because the crate's plan also has a per-call-site identity that the
//! scheduler attaches itself:
//!
//! ```python
//! plan = flynnel.JobPlan(8, 100_000, smt=True, workers=4)
//! plan = plan.replace(variant=flynnel.Variant.Faithful)
//! resolved = plan.resolve()
//! ```
//!
//! `JobPlan.replace` returns a changed copy and leaves the plan it was
//! called on alone. `JobPlan.resolve` returns what the plan does on this
//! host. Those figures are on the resolution rather than on the plan,
//! because they describe a host, not what the caller requested.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::types::{
    BisectVariant, CooperativeRouting, DequeTier, DispatchProfile, HwClass, LeafShape, SchedTier,
    Variant,
};

/// The shape of the work a plan describes: a name plus the numbers that name
/// needs, which are separate fields of the plan.
#[pyclass(
    module = "flynnel.sched.workload_shape",
    name = "WorkloadShape",
    eq,
    eq_int,
    frozen,
    hash,
    from_py_object
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WorkloadShapeKind {
    /// Single-producer streaming: orchestration only, no burst and no
    /// mailbox route.
    Streaming,
    /// A producer emitting several jobs between waits, which takes the burst
    /// push path. Needs shape_burst.
    ProducerFast,
    /// Independent consumers stealing from each other. Needs shape_consumers
    /// and shape_batch_size.
    WorkSteal,
    /// Cooperative cross-core work, which turns the mailbox route on. Needs
    /// shape_cores.
    Cooperative,
    /// Racing several implementations of the same work, where each push is a
    /// distinct entry rather than a burst. Needs shape_variants.
    VariantRace,
}

/// A scheduling plan: the data size, the batch, and every hint the caller
/// has given about how the work should run.
///
/// Built as `JobPlan(k_outer, batch_size, **options)`, with every option a
/// keyword. Every field is what the caller requested; `resolve()` returns
/// what this host resolves it to.
#[pyclass(module = "flynnel", name = "JobPlan", frozen, eq)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Log2 of the data size, which sets the tier band.
    #[pyo3(get)]
    pub k_outer: u8,
    /// How many items the dispatch covers.
    #[pyo3(get)]
    pub batch_size: u32,
    /// The dispatch profile named when the plan was built. None means the
    /// plan takes the process's current adaptive profile.
    #[pyo3(get)]
    pub profile: Option<DispatchProfile>,
    /// Whether the plan is built with none of the host's adaptive state, for
    /// a measurement whose subject is that state.
    #[pyo3(get)]
    pub bare: bool,
    /// Whether the caller requested the SMT siblings. What the plan does
    /// with them is `effective_use_smt` on the resolution, because a profile
    /// can overrule the request.
    #[pyo3(get)]
    pub smt: bool,
    /// Whether the plan's dispatches are background work, which gives way
    /// once a foreground dispatch is running on the pool.
    #[pyo3(get)]
    pub background: bool,
    /// A pinned worker count, which stops the plan resolving one.
    #[pyo3(get)]
    pub workers: Option<u32>,
    /// A NUMA node to prefer.
    #[pyo3(get)]
    pub numa_hint: Option<u32>,
    /// The kernel target class.
    #[pyo3(get)]
    pub hw_class: Option<HwClass>,
    /// The accuracy variant requested for the work.
    #[pyo3(get)]
    pub variant: Option<Variant>,
    /// The caller's leaf shape, which lets the classifier route correctly on
    /// the first call rather than after it has taken measurements.
    #[pyo3(get)]
    pub leaf_shape: Option<LeafShape>,
    /// The per-item cost estimate in nanoseconds. The leaf-width model needs
    /// this and task_overhead_ns together.
    #[pyo3(get)]
    pub per_item_ns: Option<u32>,
    /// The overhead of one task, in nanoseconds.
    #[pyo3(get)]
    pub task_overhead_ns: Option<u32>,
    /// How long one task runs, in nanoseconds.
    #[pyo3(get)]
    pub task_span_ns: Option<u32>,
    /// How many tasks there effectively are.
    #[pyo3(get)]
    pub effective_task_count: Option<u32>,
    /// Log2 of the in-kernel lane count.
    #[pyo3(get)]
    pub k_inner_log2: Option<u8>,
    /// A per-element cost in nanoseconds.
    #[pyo3(get)]
    pub cost_ns_per_elem: Option<u32>,
    /// How long a worker spins before it yields, in nanoseconds.
    #[pyo3(get)]
    pub spin_before_yield_ns: Option<u64>,
    /// Log2 of the leaves wanted per worker.
    #[pyo3(get)]
    pub oversubscription_log2: Option<u8>,
    /// A pinned bisect variant.
    #[pyo3(get)]
    pub bisect_variant: Option<BisectVariant>,
    /// A coherence tier to pin the right-half push to.
    #[pyo3(get)]
    pub deque_tier_hint: Option<DequeTier>,
    /// Whether the SMT-sibling mailbox route is pinned on or off.
    #[pyo3(get)]
    pub mailbox_routing: Option<bool>,
    /// The shape an N-way cooperative join takes.
    #[pyo3(get)]
    pub cooperative_routing: Option<CooperativeRouting>,
    /// The workload shape, which sets the mailbox route, the
    /// oversubscription and the burst path together.
    #[pyo3(get)]
    pub shape: Option<WorkloadShapeKind>,
    /// Jobs a ProducerFast shape emits between waits.
    #[pyo3(get)]
    pub shape_burst: Option<u32>,
    /// Consumers a WorkSteal shape has.
    #[pyo3(get)]
    pub shape_consumers: Option<u32>,
    /// What each WorkSteal consumer handles.
    #[pyo3(get)]
    pub shape_batch_size: Option<u32>,
    /// Cores a Cooperative shape spans.
    #[pyo3(get)]
    pub shape_cores: Option<u32>,
    /// Implementations a VariantRace shape races.
    #[pyo3(get)]
    pub shape_variants: Option<u32>,
}

impl Plan {
    /// Sets one option by its keyword, refusing a keyword the plan does not
    /// have. None clears an optional setting.
    fn apply(&mut self, key: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        match key {
            "k_outer" => self.k_outer = value.extract()?,
            "batch_size" => self.batch_size = value.extract()?,
            "profile" => self.profile = value.extract()?,
            "bare" => self.bare = value.extract()?,
            "smt" => self.smt = value.extract()?,
            "background" => self.background = value.extract()?,
            "workers" => self.workers = value.extract()?,
            "numa_hint" => self.numa_hint = value.extract()?,
            "hw_class" => self.hw_class = value.extract()?,
            "variant" => self.variant = value.extract()?,
            "leaf_shape" => self.leaf_shape = value.extract()?,
            "per_item_ns" => self.per_item_ns = value.extract()?,
            "task_overhead_ns" => self.task_overhead_ns = value.extract()?,
            "task_span_ns" => self.task_span_ns = value.extract()?,
            "effective_task_count" => self.effective_task_count = value.extract()?,
            "k_inner_log2" => self.k_inner_log2 = value.extract()?,
            "cost_ns_per_elem" => self.cost_ns_per_elem = value.extract()?,
            "spin_before_yield_ns" => self.spin_before_yield_ns = value.extract()?,
            "oversubscription_log2" => self.oversubscription_log2 = value.extract()?,
            "bisect_variant" => self.bisect_variant = value.extract()?,
            "deque_tier_hint" => self.deque_tier_hint = value.extract()?,
            "mailbox_routing" => self.mailbox_routing = value.extract()?,
            "cooperative_routing" => self.cooperative_routing = value.extract()?,
            "shape" => self.shape = value.extract()?,
            "shape_burst" => self.shape_burst = value.extract()?,
            "shape_consumers" => self.shape_consumers = value.extract()?,
            "shape_batch_size" => self.shape_batch_size = value.extract()?,
            "shape_cores" => self.shape_cores = value.extract()?,
            "shape_variants" => self.shape_variants = value.extract()?,
            other => {
                return Err(PyTypeError::new_err(format!(
                    "JobPlan has no option named {other:?}"
                )));
            }
        }
        Ok(())
    }

    /// Sets every option in a keyword dictionary.
    fn apply_all(&mut self, options: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        let Some(options) = options else {
            return Ok(());
        };
        for (key, value) in options.iter() {
            let key: String = key.extract()?;
            self.apply(&key, &value)?;
        }
        Ok(())
    }

    /// Refuses what the scheduler would refuse, now rather than at whichever
    /// call first used the plan: bare with a profile, a pinned count of zero
    /// workers, a shape without its numbers, and anything the crate's own
    /// plan refuses.
    fn check(&self) -> PyResult<()> {
        if self.bare && self.profile.is_some() {
            return Err(PyValueError::new_err(
                "bare and profile cannot both be given: bare takes none of the host's \
                 adaptive state and profile names one. Pass one or neither.",
            ));
        }
        if self.workers == Some(0) {
            return Err(PyValueError::new_err("workers must be at least one"));
        }
        self.to_job_plan()?;
        Ok(())
    }

    /// The crate's own plan, built from what the caller requested.
    pub(crate) fn to_job_plan(&self) -> PyResult<flynnel::JobPlan> {
        let mut plan = match (self.bare, self.profile) {
            (true, _) => flynnel::JobPlan::bare(self.k_outer, self.batch_size),
            (false, Some(profile)) => {
                flynnel::JobPlan::set_profile(self.k_outer, self.batch_size, profile.into())
            }
            (false, None) => flynnel::JobPlan::new(self.k_outer, self.batch_size),
        };
        if self.smt {
            plan = plan.with_smt();
        }
        if self.background {
            plan = plan.in_background();
        }
        if let Some(v) = self.hw_class {
            plan = plan.with_hw_class(v.into());
        }
        if let Some(v) = self.variant {
            plan = plan.with_variant(v.into());
        }
        if let Some(v) = self.numa_hint {
            plan = plan.with_numa_hint(v);
        }
        if let Some(v) = self.leaf_shape {
            plan = plan.with_leaf_shape(v.into());
        }
        if let Some(v) = self.per_item_ns {
            plan = plan.with_estimated_per_item_ns(v);
        }
        if let Some(v) = self.task_overhead_ns {
            plan = plan.with_task_overhead_ns(v);
        }
        if let Some(v) = self.task_span_ns {
            plan = plan.with_task_span_ns(v);
        }
        if let Some(v) = self.effective_task_count {
            plan = plan.with_effective_task_count(v);
        }
        if let Some(v) = self.k_inner_log2 {
            plan = plan.with_k_inner_log2(v);
        }
        if let Some(v) = self.cost_ns_per_elem {
            plan = plan.with_cost_ns_per_elem(v);
        }
        if let Some(v) = self.spin_before_yield_ns {
            plan = plan.with_spin_before_yield_ns(v);
        }
        if let Some(v) = self.oversubscription_log2 {
            plan = plan.with_oversubscription_log2(v);
        }
        if let Some(v) = self.bisect_variant {
            plan = plan.with_bisect_variant(v.into());
        }
        if let Some(v) = self.deque_tier_hint {
            plan = plan.with_deque_tier_hint(v.into());
        }
        if let Some(v) = self.mailbox_routing {
            plan = plan.with_mailbox_routing(v);
        }
        if let Some(v) = self.cooperative_routing {
            plan = plan.with_cooperative_routing(v.into());
        }
        // A shape sets the mailbox route, the oversubscription and the burst
        // path together, so it is applied after the options it would
        // otherwise overwrite one at a time.
        if let Some(shape) = self.shape {
            plan = plan.with_workload_shape(self.workload_shape(shape)?);
        }
        // Applied after the shape, so a worker count the caller pinned
        // survives a shape that implies a different one.
        if let Some(v) = self.workers {
            plan = plan.with_workers(v);
        }
        Ok(plan)
    }

    /// The crate's workload shape, refusing a shape whose numbers are missing
    /// rather than putting a zero in their place.
    fn workload_shape(
        &self,
        shape: WorkloadShapeKind,
    ) -> PyResult<flynnel::sched::workload_shape::WorkloadShape> {
        use flynnel::sched::workload_shape::WorkloadShape as W;
        let need = |value: Option<u32>, name: &str| -> PyResult<u32> {
            match value {
                Some(v) => Ok(v),
                None => Err(PyValueError::new_err(format!(
                    "the {shape:?} shape needs {name}; a shape is a name plus the numbers it \
                     needs, and a zero here would be a number nobody gave"
                ))),
            }
        };
        Ok(match shape {
            WorkloadShapeKind::Streaming => W::Streaming,
            WorkloadShapeKind::ProducerFast => W::ProducerFast {
                burst: need(self.shape_burst, "shape_burst")?,
            },
            WorkloadShapeKind::WorkSteal => W::WorkSteal {
                n_consumers: need(self.shape_consumers, "shape_consumers")?,
                batch_size: need(self.shape_batch_size, "shape_batch_size")?,
            },
            WorkloadShapeKind::Cooperative => W::Cooperative {
                n_cores: need(self.shape_cores, "shape_cores")?,
            },
            WorkloadShapeKind::VariantRace => W::VariantRace {
                n_variants: need(self.shape_variants, "shape_variants")?,
            },
        })
    }

    /// Everything the plan resolves to on this host. Runs without the GIL:
    /// resolving reads the process's pool, and starts it when it is not
    /// running.
    fn resolved(&self) -> PyResult<ResolvedPlan> {
        let p = self.to_job_plan()?;
        let workers = p.resolved_workers();
        Ok(ResolvedPlan {
            k_outer: p.k_outer,
            batch_size: p.batch_size,
            profile_explicit: p.profile_explicit,
            variant: p.variant.into(),
            hw_class: p.hw_class.into(),
            leaf_shape: p.leaf_shape.into(),
            tier: flynnel::sched::plan::pick_tier(&p, flynnel::numa_topology()).into(),
            resolved_workers: workers as u64,
            caller_pinned: p.caller_pinned(),
            effective_use_smt: p.effective_use_smt(),
            effective_ns_per_elem: p.effective_ns_per_elem(),
            effective_oversubscription_log2: p.effective_oversubscription_log2(),
            effective_leaves_per_worker: p.effective_leaves_per_worker() as u64,
            effective_spin_before_yield_ns: p.effective_spin_before_yield_ns(),
            estimated_total_ns: p.estimated_total_ns(),
            k_inner_lanes: p.k_inner_lanes() as u64,
            optimal_chunk_count: p.optimal_chunk_count(workers),
            backend: format!("{:?}", p.pick_backend().id()),
            deque_tier_hint: p.deque_tier_hint.map(DequeTier::from),
            use_mailbox_routing: p.use_mailbox_routing,
        })
    }
}

#[pymethods]
impl Plan {
    /// Builds a plan from the data size, the batch and any options, refusing
    /// what the scheduler refuses.
    #[new]
    #[pyo3(signature = (k_outer, batch_size, **options))]
    fn new(k_outer: u8, batch_size: u32, options: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut plan = Plan {
            k_outer,
            batch_size,
            ..Plan::default()
        };
        plan.apply_all(options)?;
        plan.check()?;
        Ok(plan)
    }

    /// A copy of this plan with the options given changed, leaving this plan
    /// alone. An option not given is left unchanged; None clears one.
    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut next = self.clone();
        next.apply_all(changes)?;
        next.check()?;
        Ok(next)
    }

    /// Everything this plan resolves to on this host, in one object: the
    /// workers, the tier, the leaf width, the backend and the rest.
    fn resolve(&self, py: Python<'_>) -> PyResult<ResolvedPlan> {
        let plan = self.clone();
        py.detach(move || plan.resolved())
    }
}

/// Everything a plan resolves to on this host.
#[pyclass(module = "flynnel", frozen)]
#[derive(Clone, Debug)]
pub struct ResolvedPlan {
    /// Log2 of the data size the plan was built for.
    #[pyo3(get)]
    pub k_outer: u8,
    /// The batch size the plan was built for.
    #[pyo3(get)]
    pub batch_size: u32,
    /// Whether a dispatch profile was named when the plan was built. The
    /// crate's plan does not store the profile: it applies it to the SMT
    /// request, the cost estimate and the oversubscription, so the profile's
    /// effect is read from those.
    #[pyo3(get)]
    pub profile_explicit: bool,
    /// The accuracy variant in force.
    #[pyo3(get)]
    pub variant: Variant,
    /// The kernel target class in force.
    #[pyo3(get)]
    pub hw_class: HwClass,
    /// The leaf shape in force.
    #[pyo3(get)]
    pub leaf_shape: LeafShape,
    /// The tier this plan dispatches at on this host.
    #[pyo3(get)]
    pub tier: SchedTier,
    /// How many workers it resolves to.
    #[pyo3(get)]
    pub resolved_workers: u64,
    /// Whether the caller pinned the plan's tuning: a named profile, an
    /// explicit per-item cost, or a declared leaf shape. A pinned plan
    /// overrides a site's measured class. A pinned worker count is not
    /// tuning and does not set it.
    #[pyo3(get)]
    pub caller_pinned: bool,
    /// Whether the SMT siblings are actually requested. The profile can
    /// override the caller's request.
    #[pyo3(get)]
    pub effective_use_smt: bool,
    /// The per-element cost in force, from the caller's estimate or the
    /// profile's default. None when neither supplies one.
    #[pyo3(get)]
    pub effective_ns_per_elem: Option<u32>,
    /// Log2 of the leaves wanted per worker, in force.
    #[pyo3(get)]
    pub effective_oversubscription_log2: u8,
    /// Leaves per worker, in force.
    #[pyo3(get)]
    pub effective_leaves_per_worker: u64,
    /// How long a worker spins before it yields, in force.
    #[pyo3(get)]
    pub effective_spin_before_yield_ns: u64,
    /// The whole dispatch's estimated cost in nanoseconds. None when the
    /// leaf-width model has nothing to solve.
    #[pyo3(get)]
    pub estimated_total_ns: Option<u64>,
    /// In-kernel lanes.
    #[pyo3(get)]
    pub k_inner_lanes: u64,
    /// The leaf count the width model recommends. None when the model is
    /// unsolvable, which is not the same as a count of zero.
    #[pyo3(get)]
    pub optimal_chunk_count: Option<u32>,
    /// The backend this plan uses.
    #[pyo3(get)]
    pub backend: String,
    /// The coherence tier the right-half push is pinned to, if any.
    #[pyo3(get)]
    pub deque_tier_hint: Option<DequeTier>,
    /// Whether the SMT-sibling mailbox route is on.
    #[pyo3(get)]
    pub use_mailbox_routing: bool,
}

/// Which scheduler tier a data size falls in before any other input is
/// considered. The tier a whole plan resolves to is `JobPlan.resolve().tier`.
#[pyfunction]
fn kband_for(k_outer: u8) -> SchedTier {
    flynnel::sched::plan::kband_for(k_outer).into()
}

/// Adds the plan family to the extension: the plan and its resolution at the
/// root, where the crate re-exports `JobPlan`, and the shape and the band at
/// their crate modules.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    root.add_class::<Plan>()?;
    root.add_class::<ResolvedPlan>()?;
    crate::module_at(root, "sched.workload_shape")?.add_class::<WorkloadShapeKind>()?;
    let plan = crate::module_at(root, "sched.plan")?;
    plan.add_function(wrap_pyfunction!(kband_for, &plan)?)?;
    Ok(())
}
