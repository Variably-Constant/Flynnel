//! The Python form of the crate's `sched::sleep` module, imported as
//! `flynnel.sched.sleep`. A parker lets one thread wait until another thread
//! wakes it. A wait strategy says how a parker waits. The wait controller
//! compares the two strategies during the parks that happen in normal work,
//! and switches parkers to the faster one. monitor_doubts counts the waits
//! in which the host's monitor wait did not work. The counts of monitor
//! waits and armings are at the package's root, because the crate re-exports
//! them at its root.

use std::ffi::CStr;
use std::thread::{self, ThreadId};

use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::sleep;

use crate::module_at;
use crate::types::mirror_enum;

mirror_enum! {
    /// How a parker waits after its spin rounds.
    WaitStrategy mirrors flynnel::sched::sleep::WaitStrategy
        in "flynnel.sched.sleep" at "sched.sleep" {
        /// The kernel park. It works on every host, and every parker starts
        /// with it.
        StdPark,
        /// `UMONITOR` and `UMWAIT`, which stop the logical processor until a
        /// store to the watched cache line, an interrupt or a deadline,
        /// without a system call. Used where the host runs `WAITPKG`.
        Waitpkg,
        /// `MONITORX` and `MWAITX`: a user-mode monitor wait that also wakes
        /// on a store. Used where the host reports `MONITORX`.
        Monitorx,
    }
}

#[pymethods]
impl WaitStrategy {
    /// The strategy a parker built by Parker() starts with, and goes back to
    /// whenever the controller has not measured a faster one: the kernel
    /// park, on every host.
    #[staticmethod]
    fn baseline() -> Self {
        sleep::WaitStrategy::baseline().into()
    }

    /// The strategy the next park on this host would use: the baseline until
    /// the controller has measured a cheaper one.
    #[staticmethod]
    fn pick() -> Self {
        sleep::WaitStrategy::pick().into()
    }
}

/// What the wait controller has measured: each wait's mean wake cost and how
/// many timed wakes it is based on, the strategy in use, how often that has
/// changed, and the running score of which wait was faster in each timed
/// pair.
#[pyclass(module = "flynnel.sched.sleep", frozen, eq)]
#[derive(PartialEq)]
pub struct WaitControllerReport {
    inner: sleep::WaitControllerReport,
}

#[pymethods]
impl WaitControllerReport {
    /// Mean wake cost of the baseline wait in nanoseconds, 0 if untried.
    #[getter]
    fn baseline_ns(&self) -> u64 {
        self.inner.baseline_ns
    }

    /// Mean wake cost of the monitor wait in nanoseconds, 0 if untried.
    #[getter]
    fn challenger_ns(&self) -> u64 {
        self.inner.challenger_ns
    }

    /// Timed wakes included in baseline_ns.
    #[getter]
    fn baseline_samples(&self) -> u32 {
        self.inner.baseline_samples
    }

    /// Timed wakes included in challenger_ns.
    #[getter]
    fn challenger_samples(&self) -> u32 {
        self.inner.challenger_samples
    }

    /// The strategy a park would use now.
    #[getter]
    fn in_use(&self) -> WaitStrategy {
        self.inner.in_use.into()
    }

    /// How many times the strategy in use has changed.
    #[getter]
    fn switches(&self) -> u64 {
        self.inner.switches
    }

    /// Parks a thread takes between probes, a probe being one pair of timed
    /// parks. It is at the controller's minimum while the faster wait still
    /// changes, and rises toward its maximum once the faster wait stays the
    /// same.
    #[getter]
    fn probe_every(&self) -> u32 {
        self.inner.probe_every
    }

    /// Timed pairs the monitor wait won, minus those the baseline won, capped
    /// at a fixed limit either way. The controller switches strategy by this
    /// score. The two means are what each wait cost, and they can disagree
    /// with the score: one very slow wake moves a mean a lot and moves the
    /// score by one pair.
    #[getter]
    fn score(&self) -> i32 {
        self.inner.score
    }

    fn __repr__(&self) -> String {
        let report = &self.inner;
        format!(
            "WaitControllerReport(baseline_ns={}, challenger_ns={}, baseline_samples={}, \
             challenger_samples={}, in_use=WaitStrategy.{:?}, switches={}, probe_every={}, \
             score={})",
            report.baseline_ns,
            report.challenger_ns,
            report.baseline_samples,
            report.challenger_samples,
            WaitStrategy::from(report.in_use),
            report.switches,
            report.probe_every,
            report.score,
        )
    }
}

/// The process's wait controller. It times the host's monitor wait against
/// the kernel park during the parks that happen in normal work, and switches
/// the parkers that follow it to whichever wakes faster on this host. There
/// is one per process; wait_controller() returns it.
#[pyclass(module = "flynnel.sched.sleep", frozen)]
pub struct WaitController {
    inner: &'static sleep::WaitController,
}

#[pymethods]
impl WaitController {
    /// What the controller has measured so far. Zero samples on one side
    /// means that wait has never been tried, which is different from a wait
    /// that was tried and found slow.
    fn report(&self) -> WaitControllerReport {
        WaitControllerReport {
            inner: self.inner.report(),
        }
    }
}

/// Returns the process-wide wait controller.
#[pyfunction]
fn wait_controller() -> WaitController {
    WaitController {
        inner: sleep::wait_controller(),
    }
}

/// Returns two numbers. The first is how many waits, since the process
/// started, found that the host's monitor wait did not work. The second is
/// how long the checked arms of the most recent such wait took, in `RDTSC`
/// cycles (time-stamp counter ticks); an arm is one setup of the monitor
/// wait. Each such wait fell back to its own slower path, and none changes
/// how the waits after it start.
#[pyfunction]
fn monitor_doubts() -> (u32, u64) {
    sleep::monitor_doubts()
}

/// The warning a call of monitor_wait_held raises.
const MONITOR_WAIT_HELD: &CStr = c"monitor_wait_held is deprecated: no wait turns the monitor wait off for the whole process. Call monitor_doubts(), which counts the waits in which the monitor wait did not work";

/// Always returns True: no wait turns the monitor wait off for the whole
/// process. The crate marks this function deprecated, so a call raises a
/// DeprecationWarning; monitor_doubts() counts the waits in which the monitor
/// wait did not work.
#[pyfunction]
fn monitor_wait_held(py: Python<'_>) -> PyResult<bool> {
    let category = py.get_type::<PyDeprecationWarning>();
    PyErr::warn(py, category.as_any(), MONITOR_WAIT_HELD, 1)?;
    #[allow(deprecated)]
    let held = sleep::monitor_wait_held();
    Ok(held)
}

/// A park and unpark primitive for one thread. The thread that builds it
/// waits on it with park_until; any thread wakes it with unpark, or ends its
/// waits with shutdown.
///
/// A wait checks its predicate spin_rounds times, yielding between checks,
/// and then waits by its strategy until it is woken or shut down. A kernel
/// park has no deadline, so a park that nothing wakes does not return.
#[pyclass(module = "flynnel.sched.sleep", frozen)]
pub struct Parker {
    /// In a Box, because the crate aligns a parker to its own 64-byte cache
    /// line and Python aligns an instance to only 16 bytes.
    inner: Box<sleep::Parker>,
    /// The thread that built the parker, the only thread its unpark wakes.
    owner: ThreadId,
}

const _: () = crate::fits_python::<WaitControllerReport>();
const _: () = crate::fits_python::<WaitController>();
const _: () = crate::fits_python::<Parker>();

#[pymethods]
impl Parker {
    /// Builds a parker for the calling thread that follows the wait
    /// controller, so a strategy the controller switches to after the parker
    /// is built applies to its next park.
    #[new]
    fn new(spin_rounds: u32) -> Self {
        Self {
            inner: Box::new(sleep::Parker::new(spin_rounds)),
            owner: thread::current().id(),
        }
    }

    /// Builds a parker for the calling thread that always uses one wait
    /// strategy, which the controller does not change. Raises ValueError for
    /// a strategy this host cannot run: Waitpkg where the host does not run
    /// `WAITPKG`, Monitorx where it does not report `MONITORX`.
    #[staticmethod]
    fn with_strategy(spin_rounds: u32, wait_strategy: WaitStrategy) -> PyResult<Self> {
        let (runs, needs) = match wait_strategy {
            WaitStrategy::StdPark => (true, ""),
            WaitStrategy::Waitpkg => (flynnel::cpu_info::waitpkg_runs(), "WAITPKG"),
            WaitStrategy::Monitorx => (flynnel::cpu_info::has_monitorx(), "MONITORX"),
        };
        if !runs {
            return Err(PyValueError::new_err(format!(
                "this host does not run {needs}, which the {wait_strategy:?} wait uses"
            )));
        }
        Ok(Self {
            inner: Box::new(sleep::Parker::with_strategy(spin_rounds, wait_strategy.into())),
            owner: thread::current().id(),
        })
    }

    /// The strategy a park starting now would use: the fixed one, or the
    /// controller's current setting, which can differ between two calls.
    fn wait_strategy(&self) -> WaitStrategy {
        self.inner.wait_strategy().into()
    }

    /// Waits, with the GIL released, until is_ready() returns true, the
    /// parker is woken, or it is shut down. is_ready is called on this thread
    /// with the GIL held. Returns False on shutdown and True otherwise,
    /// including a wake where is_ready() was false, so the caller checks its
    /// own condition again. An exception from is_ready ends the wait and is
    /// raised here. Raises RuntimeError on any thread but the one that built
    /// the parker, because unpark wakes only that thread.
    fn park_until(&self, py: Python<'_>, is_ready: Py<PyAny>) -> PyResult<bool> {
        if thread::current().id() != self.owner {
            return Err(PyRuntimeError::new_err(
                "park_until must run on the thread that built the parker, because unpark wakes only that thread",
            ));
        }
        let mut raised = None;
        let woken = py.detach(|| {
            self.inner.park_until(|| {
                Python::attach(|py| {
                    match is_ready.bind(py).call0().and_then(|value| value.is_truthy()) {
                        Ok(ready) => ready,
                        Err(err) => {
                            raised = Some(err);
                            true
                        }
                    }
                })
            })
        });
        match raised {
            Some(err) => Err(err),
            None => Ok(woken),
        }
    }

    /// Wakes the parker's thread. Under the kernel park, a wake sent while
    /// the thread is not parked is stored for its next park; a monitor wait
    /// sees only the wakes sent after its park_until began.
    fn unpark(&self) {
        self.inner.unpark()
    }

    /// Signals shutdown and wakes the thread; its park_until then returns
    /// False.
    fn shutdown(&self) {
        self.inner.shutdown()
    }

    /// Whether shutdown has been signaled.
    fn is_shutdown(&self) -> bool {
        self.inner.is_shutdown()
    }
}

/// Adds the family at `flynnel.sched.sleep`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = module_at(root, WaitStrategy::AT)?;
    module.add_class::<WaitStrategy>()?;
    module.add_class::<Parker>()?;
    module.add_class::<WaitController>()?;
    module.add_class::<WaitControllerReport>()?;
    module.add_function(wrap_pyfunction!(wait_controller, &module)?)?;
    module.add_function(wrap_pyfunction!(monitor_doubts, &module)?)?;
    module.add_function(wrap_pyfunction!(monitor_wait_held, &module)?)?;
    Ok(())
}
