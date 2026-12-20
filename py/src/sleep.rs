//! How a thread sleeps, at `flynnel.sched.sleep` as the crate keeps it: the
//! parker one thread waits on and others wake, the wait strategies a parker
//! chooses between, the process's wait controller, which races them in the
//! parks taken anyway, and the count of waits whose monitor did not hold.
//! The counts of monitor waits and armings the crate re-exports at its root
//! sit at the package's root.

use std::ffi::CStr;
use std::thread::{self, ThreadId};

use pyo3::exceptions::{PyDeprecationWarning, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::sleep;

use crate::module_at;
use crate::types::mirror_enum;

mirror_enum! {
    /// How a parker waits once its spin floor is spent.
    WaitStrategy mirrors flynnel::sched::sleep::WaitStrategy
        in "flynnel.sched.sleep" at "sched.sleep" {
        /// The kernel park: works on every host, and is the wait each parker
        /// starts on.
        StdPark,
        /// `UMONITOR` and `UMWAIT`, which halt the logical processor until a
        /// store to the watched line, an interrupt or a deadline, without a
        /// system call. Runs where the host runs `WAITPKG`.
        Waitpkg,
        /// `MONITORX` and `MWAITX`: a user-mode monitor wait with the same
        /// wake on a store. Runs where the host reports `MONITORX`.
        Monitorx,
    }
}

#[pymethods]
impl WaitStrategy {
    /// The strategy a parker built by Parker() starts on, and returns to
    /// whenever the controller has no verdict: the kernel park, on every
    /// host.
    #[staticmethod]
    fn baseline() -> Self {
        sleep::WaitStrategy::baseline().into()
    }

    /// The strategy the next park on this host would use: the baseline until
    /// the controller has measured something cheaper.
    #[staticmethod]
    fn pick() -> Self {
        sleep::WaitStrategy::pick().into()
    }
}

/// What the wait controller has measured: each wait's mean wake cost and how
/// many timed wakes made it, the strategy in use, how often that has changed,
/// and the running score that decides it.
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

    /// Timed wakes folded into baseline_ns.
    #[getter]
    fn baseline_samples(&self) -> u32 {
        self.inner.baseline_samples
    }

    /// Timed wakes folded into challenger_ns.
    #[getter]
    fn challenger_samples(&self) -> u32 {
        self.inner.challenger_samples
    }

    /// The strategy a park would use now.
    #[getter]
    fn in_use(&self) -> WaitStrategy {
        self.inner.in_use.into()
    }

    /// Times the verdict changed which strategy is in use.
    #[getter]
    fn switches(&self) -> u64 {
        self.inner.switches
    }

    /// Parks a thread takes between probes: the controller's floor while the
    /// answer is unsettled, widening toward its ceiling once the answer stops
    /// changing.
    #[getter]
    fn probe_every(&self) -> u32 {
        self.inner.probe_every
    }

    /// Pairs the monitor wait has won less those the baseline has won,
    /// saturating either way. This is what decides; the two means are what
    /// each wait cost, and they can disagree, since a mean answers to its
    /// largest draws and the score does not.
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

/// The process's wait controller, which races the host's monitor wait
/// against the kernel park in parks taken anyway and moves the parkers that
/// follow it to whichever wakes faster here. There is one per process, which
/// wait_controller() answers.
#[pyclass(module = "flynnel.sched.sleep", frozen)]
pub struct WaitController {
    inner: &'static sleep::WaitController,
}

#[pymethods]
impl WaitController {
    /// What the controller has measured. Zero samples on a side means that
    /// wait has never been tried, which differs from having been tried and
    /// found slow.
    fn report(&self) -> WaitControllerReport {
        WaitControllerReport {
            inner: self.inner.report(),
        }
    }
}

/// The process-wide wait controller.
#[pyfunction]
fn wait_controller() -> WaitController {
    WaitController {
        inner: sleep::wait_controller(),
    }
}

/// Waits that found the host's monitor not holding, since process start, and
/// how long the judged arms took in the most recent of them in `RDTSC`
/// cycles, as a pair. Each such wait ended in its own fallback, and none
/// changes how the waits after it start.
#[pyfunction]
fn monitor_doubts() -> (u32, u64) {
    sleep::monitor_doubts()
}

/// What a call of monitor_wait_held warns, in the crate's words.
const MONITOR_WAIT_HELD: &CStr = c"monitor_wait_held is deprecated: no wait gives the monitor up for the process; read monitor_doubts(), which counts the waits that found it not holding";

/// Always True: no wait gives the monitor up for the process. The crate
/// deprecates it, so a call warns with DeprecationWarning; monitor_doubts()
/// counts the waits that found the monitor not holding.
#[pyfunction]
fn monitor_wait_held(py: Python<'_>) -> PyResult<bool> {
    let category = py.get_type::<PyDeprecationWarning>();
    PyErr::warn(py, category.as_any(), MONITOR_WAIT_HELD, 1)?;
    #[allow(deprecated)]
    let held = sleep::monitor_wait_held();
    Ok(held)
}

/// A park and unpark primitive for one thread. The thread that builds it
/// waits on it with park_until; any thread wakes it with unpark or ends its
/// waits with shutdown.
///
/// A wait polls its predicate spin_rounds times, yielding between polls, and
/// then waits by its strategy until it is woken or shut down. A kernel park
/// has no deadline, so a park that nothing wakes does not return.
#[pyclass(module = "flynnel.sched.sleep", frozen)]
pub struct Parker {
    /// Boxed, since the crate aligns a parker to its own cache line and
    /// Python places an instance at 16 bytes.
    inner: Box<sleep::Parker>,
    /// The thread that built the parker, the only one its unpark wakes.
    owner: ThreadId,
}

const _: () = crate::fits_python::<WaitControllerReport>();
const _: () = crate::fits_python::<WaitController>();
const _: () = crate::fits_python::<Parker>();

#[pymethods]
impl Parker {
    /// A parker for the calling thread that follows the wait controller, so a
    /// verdict reached after it was built applies to its next park.
    #[new]
    fn new(spin_rounds: u32) -> Self {
        Self {
            inner: Box::new(sleep::Parker::new(spin_rounds)),
            owner: thread::current().id(),
        }
    }

    /// A parker for the calling thread pinned to one wait strategy, which the
    /// controller will not move. Raises ValueError for a strategy this host
    /// cannot execute: Waitpkg where the host does not run `WAITPKG`, Monitorx
    /// where it does not report `MONITORX`.
    #[staticmethod]
    fn with_strategy(spin_rounds: u32, wait_strategy: WaitStrategy) -> PyResult<Self> {
        let (runs, needs) = match wait_strategy {
            WaitStrategy::StdPark => (true, ""),
            WaitStrategy::Waitpkg => (flynnel::cpu_info::waitpkg_runs(), "WAITPKG"),
            WaitStrategy::Monitorx => (flynnel::cpu_info::has_monitorx(), "MONITORX"),
        };
        if !runs {
            return Err(PyValueError::new_err(format!(
                "this host does not run {needs}, which the {wait_strategy:?} wait executes"
            )));
        }
        Ok(Self {
            inner: Box::new(sleep::Parker::with_strategy(spin_rounds, wait_strategy.into())),
            owner: thread::current().id(),
        })
    }

    /// The strategy a park starting now would use: the pinned one, or the
    /// controller's current verdict, which can differ between two calls.
    fn wait_strategy(&self) -> WaitStrategy {
        self.inner.wait_strategy().into()
    }

    /// Waits, with the GIL released, until is_ready() answers true, the
    /// parker is woken, or it is shut down. is_ready is called on this thread
    /// with the GIL held. Answers False on shutdown and True otherwise, a wake
    /// that found is_ready() false included, so the caller re-checks its own
    /// condition. An exception from is_ready ends the wait and is raised here.
    /// Raises RuntimeError on any thread but the one that built the parker,
    /// the only one its unpark wakes.
    fn park_until(&self, py: Python<'_>, is_ready: Py<PyAny>) -> PyResult<bool> {
        if thread::current().id() != self.owner {
            return Err(PyRuntimeError::new_err(
                "park_until runs on the thread that built the parker, the only thread its unpark wakes",
            ));
        }
        let mut raised = None;
        let woken = py.detach(|| {
            self.inner.park_until(|| {
                Python::attach(|py| {
                    match is_ready.bind(py).call0().and_then(|answer| answer.is_truthy()) {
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

    /// Wakes the parker's thread. Under the kernel park a wake sent while the
    /// thread is not parked is kept for its next park; a monitor wait sees the
    /// wakes sent after its park_until began.
    fn unpark(&self) {
        self.inner.unpark()
    }

    /// Signals shutdown and wakes the thread, whose park_until then answers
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
