//! The split observer, at `flynnel.sched.split_observer` as the crate keeps
//! it: the multiplier the pool's split budget scales by, the leaf-time
//! counters the observer derives it from, and the readings taken from them.
//! The pool's recording hooks and the observer's sampling step are left to
//! the pool, as the census records.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::split_observer;

use crate::module_at;

/// Where the family sits under the package root.
const AT: &str = "sched.split_observer";

/// A snapshot of the leaf-time counters: the leaves timed, their summed and
/// squared times, and the items they covered.
#[pyclass(module = "flynnel.sched.split_observer", frozen)]
pub struct LeafStats {
    inner: split_observer::LeafStats,
}

const _: () = crate::fits_python::<LeafStats>();

#[pymethods]
impl LeafStats {
    /// A snapshot from its five counters, as the crate's struct is built.
    #[new]
    fn new(count: u64, sum_ns: u64, sumsq_scaled: u64, items: u64, sumsq_per_item: u64) -> Self {
        Self {
            inner: split_observer::LeafStats {
                count,
                sum_ns,
                sumsq_scaled,
                items,
                sumsq_per_item,
            },
        }
    }

    /// Leaves observed.
    #[getter]
    fn count(&self) -> u64 {
        self.inner.count
    }

    /// Summed leaf wall-clock times, in nanoseconds.
    #[getter]
    fn sum_ns(&self) -> u64 {
        self.inner.sum_ns
    }

    /// Summed squared leaf times, in the observer's fixed-point scale.
    #[getter]
    fn sumsq_scaled(&self) -> u64 {
        self.inner.sumsq_scaled
    }

    /// Items the observed leaves covered; zero when no leaf carried a count,
    /// which the per-item readings answer as None.
    #[getter]
    fn items(&self) -> u64 {
        self.inner.items
    }

    /// Each leaf's squared time over its item count, summed over the leaves,
    /// in the scale of sumsq_scaled.
    #[getter]
    fn sumsq_per_item(&self) -> u64 {
        self.inner.sumsq_per_item
    }

    fn __repr__(&self) -> String {
        let stats = &self.inner;
        format!(
            "LeafStats(count={}, sum_ns={}, sumsq_scaled={}, items={}, sumsq_per_item={})",
            stats.count, stats.sum_ns, stats.sumsq_scaled, stats.items, stats.sumsq_per_item,
        )
    }
}

/// The leaf-time counters as one snapshot; an update made while it is taken
/// lands in the next.
#[pyfunction]
fn snapshot_leaf_stats() -> LeafStats {
    LeafStats {
        inner: split_observer::snapshot_leaf_stats(),
    }
}

/// Zeroes the leaf-time counters.
#[pyfunction]
fn reset_leaf_stats() {
    split_observer::reset_leaf_stats()
}

/// Mean leaf time in nanoseconds over the recorded leaves, or None below
/// four leaves.
#[pyfunction]
fn observed_mean_leaf_ns() -> Option<u64> {
    split_observer::observed_mean_leaf_ns()
}

/// Mean cost of one item in nanoseconds across the leaves of `stats`, or
/// None below four leaves and when no leaf carried an item count.
#[pyfunction]
fn observed_per_item_ns(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::observed_per_item_ns(stats.inner)
}

/// cv^2 per mille of per-item cost, weighted by the items each leaf covered,
/// or None on observed_per_item_ns's terms and when the mean item costs
/// under 256 ns, where the squares cannot resolve a spread.
#[pyfunction]
fn per_item_cv_squared_per_mille(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::per_item_cv_squared_per_mille(stats.inner)
}

/// cv^2 per mille of whole-leaf times, or None below four leaves and when
/// the mean leaf is under 256 ns. It moves when the same work is split into
/// leaves of other sizes, which per_item_cv_squared_per_mille does not.
#[pyfunction]
fn leaf_cv_squared_per_mille(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::leaf_cv_squared_per_mille(stats.inner)
}

/// The multiplier, in units of workers, the pool's split budget scales by.
#[pyfunction]
fn split_multiplier() -> u32 {
    split_observer::split_multiplier()
}

/// Sets the split multiplier, clamped to 1 through 8.
#[pyfunction]
fn set_split_multiplier(value: u32) {
    split_observer::set_split_multiplier(value)
}

/// Starts the observer, which sleeps 200 ms between samples on the IO pool
/// and sets the split multiplier from each sample's steal rate and leaf
/// spread. Only the first call starts it, and in a process with no IO pool
/// it does nothing.
#[pyfunction]
fn spawn_observer() {
    split_observer::spawn_observer()
}

/// Adds the family at `flynnel.sched.split_observer`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = module_at(root, AT)?;
    module.add_class::<LeafStats>()?;
    module.add_function(wrap_pyfunction!(snapshot_leaf_stats, &module)?)?;
    module.add_function(wrap_pyfunction!(reset_leaf_stats, &module)?)?;
    module.add_function(wrap_pyfunction!(observed_mean_leaf_ns, &module)?)?;
    module.add_function(wrap_pyfunction!(observed_per_item_ns, &module)?)?;
    module.add_function(wrap_pyfunction!(per_item_cv_squared_per_mille, &module)?)?;
    module.add_function(wrap_pyfunction!(leaf_cv_squared_per_mille, &module)?)?;
    module.add_function(wrap_pyfunction!(split_multiplier, &module)?)?;
    module.add_function(wrap_pyfunction!(set_split_multiplier, &module)?)?;
    module.add_function(wrap_pyfunction!(spawn_observer, &module)?)?;
    // Recorded leaves between the auto-classifier's ticks.
    module.add(
        "AUTO_CLASSIFY_QUANTUM",
        split_observer::AUTO_CLASSIFY_QUANTUM,
    )?;
    Ok(())
}
