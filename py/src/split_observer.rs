//! The Python form of the crate's `sched::split_observer` module, imported
//! as `flynnel.sched.split_observer`. The split budget is the number of
//! pieces, or leaves, the pool splits a dispatch into, and it scales with a
//! multiplier. The observer sets that multiplier from counters of how long
//! leaves take. This module has the multiplier, the counters and the
//! statistics computed from them. The pool's recording hooks and the
//! observer's sampling step are not bound; the census lists why.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::split_observer;

use crate::module_at;

/// The family's path under the package root.
const AT: &str = "sched.split_observer";

/// A snapshot of the leaf-time counters: how many leaves were timed, their
/// summed and squared times, and the items they covered.
#[pyclass(module = "flynnel.sched.split_observer", frozen)]
pub struct LeafStats {
    inner: split_observer::LeafStats,
}

const _: () = crate::fits_python::<LeafStats>();

#[pymethods]
impl LeafStats {
    /// Builds a snapshot from its five counters, the same fields as the
    /// crate's struct.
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

    /// Items the observed leaves covered. Zero when no leaf recorded an item
    /// count, and then the per-item statistics return None.
    #[getter]
    fn items(&self) -> u64 {
        self.inner.items
    }

    /// Each leaf's squared time divided by its item count, summed over the
    /// leaves, in the scale of sumsq_scaled.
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

/// Returns the leaf-time counters as one snapshot. An update made while the
/// snapshot is taken appears in the next one.
#[pyfunction]
fn snapshot_leaf_stats() -> LeafStats {
    LeafStats {
        inner: split_observer::snapshot_leaf_stats(),
    }
}

/// Sets the leaf-time counters to zero.
#[pyfunction]
fn reset_leaf_stats() {
    split_observer::reset_leaf_stats()
}

/// The mean leaf time in nanoseconds over the recorded leaves, or None with
/// fewer than four leaves.
#[pyfunction]
fn observed_mean_leaf_ns() -> Option<u64> {
    split_observer::observed_mean_leaf_ns()
}

/// The mean cost of one item in nanoseconds across the leaves of `stats`, or
/// None with fewer than four leaves or when no leaf recorded an item count.
#[pyfunction]
fn observed_per_item_ns(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::observed_per_item_ns(stats.inner)
}

/// The squared coefficient of variation (cv^2, a measure of spread) of the
/// cost per item, weighted by the items each leaf covered, in parts per
/// thousand. None when observed_per_item_ns returns None, or when the mean
/// item costs under 256 ns, because the stored squares are too coarse to
/// show a spread that small.
#[pyfunction]
fn per_item_cv_squared_per_mille(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::per_item_cv_squared_per_mille(stats.inner)
}

/// The squared coefficient of variation of whole-leaf times, in parts per
/// thousand, or None with fewer than four leaves or a mean leaf under
/// 256 ns. It changes when the same work is split into leaves of other
/// sizes; per_item_cv_squared_per_mille does not.
#[pyfunction]
fn leaf_cv_squared_per_mille(stats: PyRef<'_, LeafStats>) -> Option<u64> {
    split_observer::leaf_cv_squared_per_mille(stats.inner)
}

/// The multiplier, in units of workers, that the pool's split budget scales
/// with.
#[pyfunction]
fn split_multiplier() -> u32 {
    split_observer::split_multiplier()
}

/// Sets the split multiplier, limited to the range 1 to 8.
#[pyfunction]
fn set_split_multiplier(value: u32) {
    split_observer::set_split_multiplier(value)
}

/// Starts the observer on the IO pool. It sleeps 200 ms between samples and
/// sets the split multiplier from each sample's steal rate and leaf spread.
/// Only the first call starts it, and in a process with no IO pool it does
/// nothing.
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
