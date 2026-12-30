//! The Python form of the crate's `sched::numa_latency` module, imported as
//! `flynnel.sched.numa_latency`. For each pair of the host's cores it
//! measures how long a write on one core takes to be seen on the other. Two
//! threads pinned to the pair pass a cache line back and forth, a ping-pong,
//! and half the round trip is the one-way latency. A table can be measured
//! fresh or read as the process-wide table, which the first read measures.
//! The module also has the measurement's iteration limits and time budget.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::numa_latency;

use crate::module_at;

/// The family's path under the package root.
const AT: &str = "sched.numa_latency";

/// One-way sync latency between the host's cores in nanoseconds: a symmetric
/// matrix with zeros on its diagonal, over at most 32 of the cores.
#[pyclass(module = "flynnel.sched.numa_latency", frozen)]
pub struct TopologyLatencyTable {
    inner: numa_latency::TopologyLatencyTable,
}

const _: () = crate::fits_python::<TopologyLatencyTable>();

#[pymethods]
impl TopologyLatencyTable {
    /// Cores the table covers.
    fn n(&self) -> usize {
        self.inner.n()
    }

    /// One-way latency in nanoseconds from core `src` to core `dst`, or 0
    /// when they are one core or either is out of range.
    fn latency_ns(&self, src: usize, dst: usize) -> u32 {
        self.inner.latency_ns(src, dst)
    }

    /// The mean off-diagonal latency in nanoseconds, 0.0 for a table of one
    /// core.
    fn mean_offdiag_ns(&self) -> f64 {
        self.inner.mean_offdiag_ns()
    }

    /// The least non-zero off-diagonal latency in nanoseconds, or 0 when
    /// none is above zero.
    fn min_offdiag_ns(&self) -> u32 {
        self.inner.min_offdiag_ns()
    }

    /// The greatest off-diagonal latency in nanoseconds.
    fn max_offdiag_ns(&self) -> u32 {
        self.inner.max_offdiag_ns()
    }

    /// The table as text: a header line, then a row for each core.
    fn format_as_matrix(&self) -> String {
        self.inner.format_as_matrix()
    }

    /// The round trips per pair the calibration was asked for.
    #[getter]
    fn iters(&self) -> u32 {
        self.inner.iters
    }

    /// What the calibration sweep took, in nanoseconds.
    #[getter]
    fn calibration_wall_ns(&self) -> u64 {
        self.inner.calibration_wall_ns
    }

    fn __repr__(&self) -> String {
        format!(
            "TopologyLatencyTable(n={}, iters={})",
            self.inner.n(),
            self.inner.iters
        )
    }
}

/// A fresh table, measured with `iters` round trips per pair of cores, which
/// the crate limits to the range MIN_PING_PONG_ITERS to MAX_PING_PONG_ITERS. The
/// GIL is released while the pinned threads measure. None where the host
/// gives no list of cores to pin to.
#[pyfunction]
fn calibrate_table(py: Python<'_>, iters: u32) -> Option<TopologyLatencyTable> {
    py.detach(|| numa_latency::calibrate_table(iters))
        .map(|inner| TopologyLatencyTable { inner })
}

/// The process-wide table, measured with DEFAULT_PING_PONG_ITERS on the
/// first read, with the GIL released, and stored for every read after it.
/// None where the host gives no list of cores to pin to.
#[pyfunction]
fn topology_latency_table(py: Python<'_>) -> Option<TopologyLatencyTable> {
    py.detach(|| numa_latency::topology_latency_table().cloned())
        .map(|inner| TopologyLatencyTable { inner })
}

/// Adds the family at `flynnel.sched.numa_latency`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = module_at(root, AT)?;
    module.add_class::<TopologyLatencyTable>()?;
    module.add_function(wrap_pyfunction!(calibrate_table, &module)?)?;
    module.add_function(wrap_pyfunction!(topology_latency_table, &module)?)?;
    // Round trips per pair: the process-wide table's count, and the lowest
    // and highest count a pair runs; a request outside them is clamped.
    module.add(
        "DEFAULT_PING_PONG_ITERS",
        numa_latency::DEFAULT_PING_PONG_ITERS,
    )?;
    module.add("MIN_PING_PONG_ITERS", numa_latency::MIN_PING_PONG_ITERS)?;
    module.add("MAX_PING_PONG_ITERS", numa_latency::MAX_PING_PONG_ITERS)?;
    // The crate's CALIBRATION_BUDGET, as a timedelta. No calibration
    // reads it: the process-wide table's first calibration has no time
    // limit and no fallback.
    module.add("CALIBRATION_BUDGET", numa_latency::CALIBRATION_BUDGET)?;
    Ok(())
}
