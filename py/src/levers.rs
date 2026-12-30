//! The scheduler's switches, at `flynnel.sched.levers`. Each function
//! returns the setting in effect in this process, as read from its
//! environment variable. The crate reads the variable once, at the first
//! call from anywhere in the process, and every call after that returns
//! the same value. A switch that is on by default is turned off by
//! setting its variable to 0.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::levers;

/// Which calibration records a process serves at start instead of drawing
/// its own, the FLYNNEL_SERVE_POLICY switch.
#[pyclass(module = "flynnel.sched.levers", frozen, eq)]
#[derive(PartialEq)]
pub struct ServePolicy {
    inner: levers::ServePolicy,
}

const _: () = crate::fits_python::<ServePolicy>();

#[pymethods]
impl ServePolicy {
    /// Spread, the shipped arm, for a record another draw agreed with; Any
    /// for anything measured; Occupancy for the share of its interval the
    /// measuring thread held a core, against occupancy_floor_per_mille();
    /// SpreadAt for the spread against a bound the caller supplied.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            levers::ServePolicy::Spread => "Spread",
            levers::ServePolicy::Any => "Any",
            levers::ServePolicy::Occupancy => "Occupancy",
            levers::ServePolicy::SpreadAt(_bound) => "SpreadAt",
        }
    }

    /// SpreadAt's bound, or None for every other kind.
    #[getter]
    fn bound(&self) -> Option<u32> {
        match self.inner {
            levers::ServePolicy::SpreadAt(bound) => Some(bound),
            levers::ServePolicy::Spread
            | levers::ServePolicy::Any
            | levers::ServePolicy::Occupancy => None,
        }
    }

    fn __repr__(&self) -> String {
        format!("ServePolicy({:?})", self.inner)
    }
}

/// The serve policy this process runs under.
#[pyfunction]
fn serve_policy() -> ServePolicy {
    ServePolicy {
        inner: levers::serve_policy(),
    }
}

/// The occupancy floor, in thousandths, the Occupancy serve policy judges a
/// draw against: FLYNNEL_OCCUPANCY_FLOOR_PER_MILLE.
#[pyfunction]
fn occupancy_floor_per_mille() -> u32 {
    levers::occupancy_floor_per_mille()
}

/// FLYNNEL_LEVER_ONCORE_SPREAD, on unless set to 0.
#[pyfunction]
fn oncore_spread() -> bool {
    levers::oncore_spread()
}

/// FLYNNEL_LEVER_BATCH_WEIGHT, off unless set: a leaf batch weighted by the
/// share of its interval the pool spent on a core.
#[pyfunction]
fn batch_weight() -> bool {
    levers::batch_weight()
}

/// FLYNNEL_LEVER_WASM_LOCAL_STORE, off unless set.
#[pyfunction]
fn wasm_local_store() -> bool {
    levers::wasm_local_store()
}

/// FLYNNEL_LEVER_LATCH_MONITOR, off unless set: a latch waited on with a
/// monitor wait.
#[pyfunction]
fn latch_monitor() -> bool {
    levers::latch_monitor()
}

/// FLYNNEL_LEVER_BACKEND_SPIN_MONITOR, off unless set: a backend's spin
/// polls replaced by a monitor wait.
#[pyfunction]
fn backend_spin_monitor() -> bool {
    levers::backend_spin_monitor()
}

/// FLYNNEL_LEVER_KERNEL_PHASE_SITES, off unless set: each phase of a
/// declared kernel records its measurements at a keyed call site of its own.
#[pyfunction]
fn kernel_phase_sites() -> bool {
    levers::kernel_phase_sites()
}

/// FLYNNEL_LEVER_SLOT_PARK_NOW, off unless set.
#[pyfunction]
fn slot_park_now() -> bool {
    levers::slot_park_now()
}

/// FLYNNEL_LEVER_JOIN_PARK, off unless set: a join waiter parks.
#[pyfunction]
fn join_park() -> bool {
    levers::join_park()
}

/// FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED, on unless set to 0: a join
/// waiter parks where a yield would lose the core.
#[pyfunction]
fn join_park_oversubscribed() -> bool {
    levers::join_park_oversubscribed()
}

/// FLYNNEL_LEVER_SPIN_MONITOR, off unless set: an idle worker's spin rounds
/// become monitor waits.
#[pyfunction]
fn spin_monitor() -> bool {
    levers::spin_monitor()
}

/// FLYNNEL_LEVER_SMT_WINDOW, off unless set.
#[pyfunction]
fn smt_from_window() -> bool {
    levers::smt_from_window()
}

/// FLYNNEL_LEVER_ALLOWED_WIDTH, on unless set to 0.
#[pyfunction]
fn allowed_width() -> bool {
    levers::allowed_width()
}

/// FLYNNEL_LEVER_CALIBRATION_REFUSAL, on unless set to 0.
#[pyfunction]
fn calibration_refusal() -> bool {
    levers::calibration_refusal()
}

/// Every switch on one line, as the crate logs them.
#[pyfunction]
fn describe() -> String {
    levers::describe()
}

/// Adds the switches to `flynnel.sched.levers`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let at = crate::module_at(root, "sched.levers")?;
    at.add_class::<ServePolicy>()?;
    at.add_function(wrap_pyfunction!(serve_policy, &at)?)?;
    at.add_function(wrap_pyfunction!(occupancy_floor_per_mille, &at)?)?;
    at.add_function(wrap_pyfunction!(oncore_spread, &at)?)?;
    at.add_function(wrap_pyfunction!(batch_weight, &at)?)?;
    at.add_function(wrap_pyfunction!(wasm_local_store, &at)?)?;
    at.add_function(wrap_pyfunction!(latch_monitor, &at)?)?;
    at.add_function(wrap_pyfunction!(backend_spin_monitor, &at)?)?;
    at.add_function(wrap_pyfunction!(kernel_phase_sites, &at)?)?;
    at.add_function(wrap_pyfunction!(slot_park_now, &at)?)?;
    at.add_function(wrap_pyfunction!(join_park, &at)?)?;
    at.add_function(wrap_pyfunction!(join_park_oversubscribed, &at)?)?;
    at.add_function(wrap_pyfunction!(spin_monitor, &at)?)?;
    at.add_function(wrap_pyfunction!(smt_from_window, &at)?)?;
    at.add_function(wrap_pyfunction!(allowed_width, &at)?)?;
    at.add_function(wrap_pyfunction!(calibration_refusal, &at)?)?;
    at.add_function(wrap_pyfunction!(describe, &at)?)?;
    Ok(())
}
