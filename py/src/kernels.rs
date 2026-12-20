//! The declared kernels: the crate's `flynnel::kernels` jobs run on
//! Flynnel's own pool, under `flynnel.kernels`. The array kernels are here;
//! the file kernels are in [`files`] and the text kernels in [`text`].
//!
//! Every kernel's partition, per-block work and combine is the crate's, so
//! an answer here matches the module's and the native runner's to the bit:
//! a job cuts its input from the input alone and folds its blocks in block
//! order, so neither the worker count nor the plan reaches an answer.
//!
//! An array crosses as one copy each way. A float64 buffer (an
//! `array.array('d')`, a numpy float64 array, a memoryview) is copied into
//! Rust while the GIL is held, any other sequence is read element by
//! element, and an array answer comes back as `array.array('d')`. The job
//! runs with the GIL released. A `*_into` form copies its answer back into
//! the writable buffer it was given.
//!
//! `plan` is optional everywhere. Without one the kernel builds a plan
//! whose band comes from the item count, capped at the Hierarchical band.
//! A plan governs how the job's blocks are dispatched, never the blocks, so
//! it never changes the answer. A background plan, or a background scope
//! open on the calling thread, makes the dispatch background work, and one
//! that stops raises `BackgroundStopped` and answers nothing.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyFloat, PyModule};

use flynnel::kernels::{self, BlockError, Job, Refusal, RefusalId};
use flynnel::sched::par_iter::{for_each_chunk_indexed_min_leaf, last_background_stopped};

use crate::plan::Plan;
use crate::scope;
use crate::slot::OnceSlot;
use crate::types::mirror_enum;

mod describe;
mod files;
mod jobs;
mod text;

mirror_enum! {
    /// An element-wise operation over one array.
    MapOp mirrors flynnel::kernels::MapOp in "flynnel.kernels" at "kernels" {
        /// `x * x`.
        Square,
        /// The magnitude.
        Abs,
        /// `-x`.
        Negate,
        /// `1 / x`, which answers an infinity at zero.
        Reciprocal,
        /// The square root, which answers NaN below zero.
        Sqrt,
        /// The natural logarithm, NaN below zero and negative infinity at
        /// zero.
        Log,
        /// The base-2 logarithm, on the same terms as Log.
        Log2,
        /// `e` to the power x.
        Exp,
        /// To the nearest integer, halves away from zero.
        Round,
        /// To the largest integer at or below x.
        Floor,
        /// To the smallest integer at or above x.
        Ceiling,
        /// Held within min and max, both of which are required.
        Clamp,
        /// Multiplied by factor.
        Scale,
        /// Added to addend.
        Offset,
    }
}

mirror_enum! {
    /// A pairwise operation over two arrays of the same length.
    ZipOp mirrors flynnel::kernels::ZipOp in "flynnel.kernels" at "kernels" {
        /// `left + right`.
        Add,
        /// `left - right`.
        Subtract,
        /// `left * right`.
        Multiply,
        /// `left / right`, which answers an infinity where right is zero.
        Divide,
        /// The smaller of the two.
        Min,
        /// The larger of the two.
        Max,
    }
}

mirror_enum! {
    /// A reduction over one array to a single number.
    ReduceOp mirrors flynnel::kernels::ReduceOp in "flynnel.kernels" at "kernels" {
        /// The total.
        Sum,
        /// The smallest element.
        Min,
        /// The largest element.
        Max,
        /// The arithmetic mean.
        Mean,
        /// The population variance, by the pairwise-combining form, so a
        /// large mean does not cancel the spread away.
        Variance,
        /// The product of every element.
        Product,
        /// How many elements sit within min and max inclusive.
        CountMatching,
    }
}

/// What a reduction answered.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct Reduction {
    /// The operation that produced it.
    #[pyo3(get)]
    operation: ReduceOp,
    /// How many elements it read.
    #[pyo3(get)]
    count: u64,
    /// The answer. None for a reduction with no defined value over an empty
    /// input, which is every one but Sum, Product and CountMatching.
    #[pyo3(get)]
    value: Option<f64>,
}

/// One bin of a histogram.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct HistogramBin {
    /// The bin's position, counting from zero.
    #[pyo3(get)]
    index: u32,
    /// The lowest value the bin takes.
    #[pyo3(get)]
    low: f64,
    /// The lowest value the next bin takes. The last bin takes this value
    /// itself, so the whole range is covered.
    #[pyo3(get)]
    high: f64,
    /// How many elements landed here.
    #[pyo3(get)]
    count: u64,
}

/// A whole histogram, with the counts in bin order.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct Histogram {
    inner: kernels::Histogram,
}

#[pymethods]
impl Histogram {
    /// The lowest value the first bin takes.
    #[getter]
    fn low(&self) -> f64 {
        self.inner.low
    }

    /// The highest value the last bin takes, which that bin takes itself.
    #[getter]
    fn high(&self) -> f64 {
        self.inner.high
    }

    /// How wide one bin is. Zero when every element has one value, which
    /// puts all of them in the first bin.
    #[getter]
    fn width(&self) -> f64 {
        self.inner.width
    }

    /// How many elements landed in each bin, in bin order.
    #[getter]
    fn counts(&self) -> Vec<u64> {
        self.inner.counts.clone()
    }

    /// One row per bin: bin `i` runs from `low + width * i` to
    /// `low + width * (i + 1)`.
    fn bins(&self) -> Vec<HistogramBin> {
        self.inner
            .bins()
            .into_iter()
            .map(|bin| HistogramBin {
                index: bin.index,
                low: bin.low,
                high: bin.high,
                count: bin.count,
            })
            .collect()
    }
}

// ---------------------------------------------------------------------
// Crossing
// ---------------------------------------------------------------------

/// A float64 input copied into Rust while the GIL is held: a buffer of
/// doubles crosses as one copy, any other sequence element by element.
fn read_f64(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    match PyBuffer::<f64>::get(value) {
        Ok(buffer) => buffer.to_vec(value.py()),
        Err(not_a_buffer) => match value.extract::<Vec<f64>>() {
            Ok(values) => Ok(values),
            Err(not_a_sequence) => Err(PyTypeError::new_err(format!(
                "expected a float64 buffer or a sequence of numbers ({not_a_buffer}; \
                 {not_a_sequence})"
            ))),
        },
    }
}

/// The writable float64 buffer an in-place kernel copies its answer into.
fn writable_f64(value: &Bound<'_, PyAny>) -> PyResult<PyBuffer<f64>> {
    let buffer = PyBuffer::<f64>::get(value)?;
    if buffer.readonly() {
        return Err(PyTypeError::new_err(
            "the buffer is read-only, so the answer cannot be written back into it",
        ));
    }
    Ok(buffer)
}

/// An array answer as `array.array('d')`.
fn to_array<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    let mut bytes = Vec::with_capacity(size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_ne_bytes());
    }
    py.import("array")?
        .getattr("array")?
        .call1(("d", PyBytes::new(py, &bytes)))
}

// ---------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------

/// A kernel's refusal as the exception it raises: an argument the kernel
/// cannot take is a ValueError, an unreadable input an OSError, and a state
/// the kernel's own logic says cannot arise a RuntimeError.
fn refusal_err(r: Refusal) -> PyErr {
    match r.id {
        RefusalId::Argument => PyValueError::new_err(r.message),
        RefusalId::Unreadable => PyOSError::new_err(r.message),
        RefusalId::Internal => PyRuntimeError::new_err(r.message),
    }
}

/// The band for an item count, capped at the top of the Hierarchical range:
/// the tier pick collapses Hierarchical to Local on a single-NUMA host and
/// has no such collapse for Federated.
fn band_for(n: usize) -> u8 {
    if n <= 1 {
        return 0;
    }
    let bits = usize::BITS - (n - 1).leading_zeros();
    bits.min(10) as u8
}

/// The plan a dispatch runs under: the caller's if they gave one, otherwise
/// one sized to the input.
fn kernel_plan(caller: Option<&Plan>, n: usize) -> PyResult<flynnel::JobPlan> {
    match caller {
        Some(plan) => plan.to_job_plan(),
        None => Ok(flynnel::JobPlan::new(
            band_for(n),
            n.min(u32::MAX as usize) as u32,
        )),
    }
}

/// Runs a job's blocks on the pool, phase by phase, and answers what it
/// answers. Called with the GIL released.
///
/// Each kernel learns at the call site of whoever called this, so every
/// kernel keeps a classifier of its own; with the `kernel_phase_sites` lever
/// on, each phase learns at a keyed site of its own instead. A site the
/// caller's plan already carries wins either way.
#[track_caller]
fn run_on_pool<J: Job>(plan: &flynnel::JobPlan, job: J, items: usize) -> PyResult<J::Answer> {
    let caller = std::panic::Location::caller();
    let kernel = flynnel::sched::levers::kernel_phase_sites().then(|| kernel_id(caller));
    let located = (*plan).with_site_if_none(flynnel::sched::call_site::caller_site());
    scope::run(|| drive_phases(plan, kernel, located, job, items))?
}

/// [`run_on_pool`]'s phases, each dispatched under `located` or, with
/// `kernel` set, at the phase's own keyed site.
fn drive_phases<J: Job>(
    plan: &flynnel::JobPlan,
    kernel: Option<u64>,
    located: flynnel::JobPlan,
    job: J,
    items: usize,
) -> PyResult<J::Answer> {
    let mut phase = 0usize;
    let mut stopped = false;
    let answer = kernels::drive(job, |n, body| {
        let dispatch = match kernel {
            Some(kernel) => {
                let key = phase_site_key(kernel, phase, items.div_ceil(n.max(1)));
                (*plan).with_site_if_none(flynnel::sched::call_site::site_for_key(key))
            }
            None => located,
        };
        phase += 1;
        // The phase's first error; one a later block raises is dropped.
        let first: OnceSlot<BlockError> = OnceSlot::new();
        let mut blocks = vec![(); n];
        for_each_chunk_indexed_min_leaf(&dispatch, &mut blocks, 1, |start, chunk| {
            for b in start..start + chunk.len() {
                if let Err(e) = body(b) {
                    first.put(e);
                }
            }
        });
        stopped |= dispatch.background && last_background_stopped();
        match first.take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    });
    if stopped {
        return Err(scope::stopped());
    }
    answer.map_err(refusal_err)
}

/// A kernel's identity for [`phase_site_key`]: its call site, hashed.
fn kernel_id(at: &std::panic::Location<'_>) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::hash::DefaultHasher::new();
    at.file().hash(&mut hasher);
    at.line().hash(&mut hasher);
    at.column().hash(&mut hasher);
    hasher.finish()
}

/// The keyed site one phase of a kernel learns at under
/// `kernel_phase_sites`: the kernel, the phase, and the base-2 logarithm of
/// the phase's block size in items, hashed into one key.
fn phase_site_key(kernel: u64, phase: usize, block_items: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::hash::DefaultHasher::new();
    kernel.hash(&mut hasher);
    phase.hash(&mut hasher);
    block_items.max(1).ilog2().hash(&mut hasher);
    hasher.finish()
}

// ---------------------------------------------------------------------
// The array kernels
// ---------------------------------------------------------------------

fn map_on_pool(
    plan: &flynnel::JobPlan,
    values: &mut [f64],
    op: kernels::MapOp,
    operands: kernels::MapOperands,
) -> PyResult<()> {
    let items = values.len();
    let job = kernels::map(values, op, operands).map_err(refusal_err)?;
    run_on_pool(plan, job, items)
}

fn zip_on_pool(
    plan: &flynnel::JobPlan,
    left: &mut [f64],
    right: &[f64],
    op: kernels::ZipOp,
) -> PyResult<()> {
    let items = left.len();
    let job = kernels::zip(left, right, op).map_err(refusal_err)?;
    run_on_pool(plan, job, items)
}

fn prefix_sum_on_pool(plan: &flynnel::JobPlan, values: &mut [f64]) -> PyResult<()> {
    let items = values.len();
    run_on_pool(plan, kernels::prefix_sum(values), items)
}

/// Applies `op` to every element of `data`, answering a new array.
#[pyfunction]
#[pyo3(
    name = "map",
    signature = (data, op, *, min=None, max=None, factor=None, addend=None, plan=None)
)]
#[allow(clippy::too_many_arguments)]
fn map_kernel<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    op: MapOp,
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut values = read_f64(data)?;
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| map_on_pool(&plan, &mut values, op.into(), operands))?;
    to_array(py, &values)
}

/// Applies `op` to every element of the writable float64 buffer `data`, in
/// place.
#[pyfunction]
#[pyo3(signature = (data, op, *, min=None, max=None, factor=None, addend=None, plan=None))]
#[allow(clippy::too_many_arguments)]
fn map_into<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    op: MapOp,
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<()> {
    let target = writable_f64(data)?;
    let mut values = target.to_vec(py)?;
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| map_on_pool(&plan, &mut values, op.into(), operands))?;
    target.copy_from_slice(py, &values)
}

/// Combines `left` and `right` element by element with `op`, answering a
/// new array.
#[pyfunction]
#[pyo3(name = "zip", signature = (left, right, op, *, plan=None))]
fn zip_kernel<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    op: ZipOp,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut values = read_f64(left)?;
    let other = read_f64(right)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| zip_on_pool(&plan, &mut values, &other, op.into()))?;
    to_array(py, &values)
}

/// Combines `left` and `right` element by element with `op`, writing the
/// answer into the writable float64 buffer `left`.
#[pyfunction]
#[pyo3(signature = (left, right, op, *, plan=None))]
fn zip_into<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    op: ZipOp,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<()> {
    let target = writable_f64(left)?;
    let mut values = target.to_vec(py)?;
    let other = read_f64(right)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| zip_on_pool(&plan, &mut values, &other, op.into()))?;
    target.copy_from_slice(py, &values)
}

/// Reduces `data` to one number. `min` and `max` are CountMatching's
/// bounds and are read by no other operation.
#[pyfunction]
#[pyo3(signature = (data, op, *, min=None, max=None, plan=None))]
fn reduce<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    op: ReduceOp,
    min: Option<f64>,
    max: Option<f64>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Reduction> {
    let values = read_f64(data)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    let answer = py.detach(|| {
        let job = kernels::reduce(&values, op.into(), min, max).map_err(refusal_err)?;
        run_on_pool(&plan, job, values.len())
    })?;
    Ok(Reduction {
        operation: answer.operation.into(),
        count: answer.count,
        value: answer.value,
    })
}

/// The running total of `data`, answering a new array.
#[pyfunction]
#[pyo3(signature = (data, *, plan=None))]
fn prefix_sum<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut values = read_f64(data)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| prefix_sum_on_pool(&plan, &mut values))?;
    to_array(py, &values)
}

/// The running total of the writable float64 buffer `data`, in place.
#[pyfunction]
#[pyo3(signature = (data, *, plan=None))]
fn prefix_sum_into<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<()> {
    let target = writable_f64(data)?;
    let mut values = target.to_vec(py)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    py.detach(|| prefix_sum_on_pool(&plan, &mut values))?;
    target.copy_from_slice(py, &values)
}

/// Bins `data` into `bins` equal-width buckets over `[min, max]`, each bound
/// taken from the data where it is not given. None for an empty input.
#[pyfunction]
#[pyo3(signature = (data, bins, *, min=None, max=None, plan=None))]
fn histogram<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    bins: u32,
    min: Option<f64>,
    max: Option<f64>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Option<Histogram>> {
    let values = read_f64(data)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    let answer = py.detach(|| {
        let job = kernels::histogram(&values, bins, min, max).map_err(refusal_err)?;
        run_on_pool(&plan, job, values.len())
    })?;
    Ok(answer.map(|inner| Histogram { inner }))
}

/// The dot product of `left` and `right`, which must have one length.
#[pyfunction]
#[pyo3(signature = (left, right, *, plan=None))]
fn dot_product<'py>(
    py: Python<'py>,
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<f64> {
    let first = read_f64(left)?;
    let second = read_f64(right)?;
    let plan = kernel_plan(plan.as_deref(), first.len())?;
    py.detach(|| {
        let job = kernels::dot_product(&first, &second).map_err(refusal_err)?;
        run_on_pool(&plan, job, first.len())
    })
}

/// `data` sorted, ascending unless `descending`, answering a new array.
#[pyfunction]
#[pyo3(signature = (data, *, descending=false, plan=None))]
fn sort<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    descending: bool,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let values = read_f64(data)?;
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    let sorted = py.detach(|| run_on_pool(&plan, kernels::sort(&values, descending), values.len()))?;
    to_array(py, &sorted)
}

// ---------------------------------------------------------------------
// One element operation
// ---------------------------------------------------------------------

/// One element operation with its operands, applied to a value or to an
/// array on the calling thread.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct Element {
    inner: kernels::Element,
}

const _: () = crate::fits_python::<Histogram>();
const _: () = crate::fits_python::<Element>();

#[pymethods]
impl Element {
    /// `op` with the operands it needs, refused as ValueError when one is
    /// missing or the bounds cannot hold a value.
    #[new]
    #[pyo3(signature = (op, *, min=None, max=None, factor=None, addend=None))]
    fn new(
        op: MapOp,
        min: Option<f64>,
        max: Option<f64>,
        factor: Option<f64>,
        addend: Option<f64>,
    ) -> PyResult<Self> {
        let operands = kernels::MapOperands {
            min,
            max,
            factor,
            addend,
        };
        kernels::Element::new(op.into(), operands)
            .map(|inner| Self { inner })
            .map_err(refusal_err)
    }

    /// The operation applied to one value.
    fn apply(&self, x: f64) -> f64 {
        self.inner.apply(x)
    }

    /// The operation applied to every element of `data` on the calling
    /// thread, with the GIL released, answering a new array.
    fn apply_slice<'py>(
        &self,
        py: Python<'py>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let mut values = read_f64(data)?;
        let element = self.inner;
        py.detach(|| element.apply_slice(&mut values));
        to_array(py, &values)
    }
}

// ---------------------------------------------------------------------
// The array kernels' jobs
// ---------------------------------------------------------------------

/// Copies `values` back into the writable float64 buffer `target` and
/// answers None, as a `*_into` kernel does.
fn write_back(py: Python<'_>, values: &[f64], target: &Py<PyAny>) -> PyResult<Py<PyAny>> {
    writable_f64(target.bind(py))?.copy_from_slice(py, values)?;
    Ok(py.None())
}

/// The job behind `map`, answering the new array.
#[pyfunction]
#[pyo3(signature = (data, op, *, min=None, max=None, factor=None, addend=None))]
fn map_job(
    data: &Bound<'_, PyAny>,
    op: MapOp,
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
) -> PyResult<jobs::Job> {
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    let owned = jobs::Owned::new(
        read_f64(data)?,
        |values| kernels::map(values, op.into(), operands),
        |py, (), values| Ok(to_array(py, values)?.unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("map", owned))
}

/// The job behind `map_into`, writing its answer into the writable float64
/// buffer `data` when it finishes.
#[pyfunction]
#[pyo3(signature = (data, op, *, min=None, max=None, factor=None, addend=None))]
fn map_into_job(
    data: &Bound<'_, PyAny>,
    op: MapOp,
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
) -> PyResult<jobs::Job> {
    let values = writable_f64(data)?.to_vec(data.py())?;
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    let owned = jobs::Owned::new(
        (values, data.clone().unbind()),
        |(values, _target)| kernels::map(values, op.into(), operands),
        |py, (), (values, target)| write_back(py, values, target),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("map_into", owned))
}

/// The job behind `zip`, answering the new array.
#[pyfunction]
fn zip_job(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>, op: ZipOp) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        (read_f64(left)?, read_f64(right)?),
        |(values, other)| kernels::zip(values, other, op.into()),
        |py, (), (values, _other)| Ok(to_array(py, values)?.unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("zip", owned))
}

/// The job behind `zip_into`, writing its answer into the writable float64
/// buffer `left` when it finishes.
#[pyfunction]
fn zip_into_job(
    left: &Bound<'_, PyAny>,
    right: &Bound<'_, PyAny>,
    op: ZipOp,
) -> PyResult<jobs::Job> {
    let values = writable_f64(left)?.to_vec(left.py())?;
    let owned = jobs::Owned::new(
        (values, read_f64(right)?, left.clone().unbind()),
        |(values, other, _target)| kernels::zip(values, other, op.into()),
        |py, (), (values, _other, target)| write_back(py, values, target),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("zip_into", owned))
}

/// The job behind `reduce`, answering its Reduction.
#[pyfunction]
#[pyo3(signature = (data, op, *, min=None, max=None))]
fn reduce_job(
    data: &Bound<'_, PyAny>,
    op: ReduceOp,
    min: Option<f64>,
    max: Option<f64>,
) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        read_f64(data)?,
        |values| kernels::reduce(values, op.into(), min, max),
        |py, answer, _values| {
            let reduction = Reduction {
                operation: answer.operation.into(),
                count: answer.count,
                value: answer.value,
            };
            Ok(Py::new(py, reduction)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("reduce", owned))
}

/// The job behind `prefix_sum`, answering the new array.
#[pyfunction]
fn prefix_sum_job(data: &Bound<'_, PyAny>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        read_f64(data)?,
        |values| Ok(kernels::prefix_sum(values)),
        |py, (), values| Ok(to_array(py, values)?.unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("prefix_sum", owned))
}

/// The job behind `prefix_sum_into`, writing its answer into the writable
/// float64 buffer `data` when it finishes.
#[pyfunction]
fn prefix_sum_into_job(data: &Bound<'_, PyAny>) -> PyResult<jobs::Job> {
    let values = writable_f64(data)?.to_vec(data.py())?;
    let owned = jobs::Owned::new(
        (values, data.clone().unbind()),
        |(values, _target)| Ok(kernels::prefix_sum(values)),
        |py, (), (values, target)| write_back(py, values, target),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("prefix_sum_into", owned))
}

/// The job behind `histogram`, answering its Histogram, or None for an
/// empty input.
#[pyfunction]
#[pyo3(signature = (data, bins, *, min=None, max=None))]
fn histogram_job(
    data: &Bound<'_, PyAny>,
    bins: u32,
    min: Option<f64>,
    max: Option<f64>,
) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        read_f64(data)?,
        |values| kernels::histogram(values, bins, min, max),
        |py, answer, _values| match answer {
            Some(inner) => Ok(Py::new(py, Histogram { inner })?.into_any()),
            None => Ok(py.None()),
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("histogram", owned))
}

/// The job behind `dot_product`, answering the number.
#[pyfunction]
fn dot_product_job(left: &Bound<'_, PyAny>, right: &Bound<'_, PyAny>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        (read_f64(left)?, read_f64(right)?),
        |(first, second)| kernels::dot_product(first, second),
        |py, product, _inputs| Ok(PyFloat::new(py, product).into_any().unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("dot_product", owned))
}

/// The job behind `sort`, answering the sorted array.
#[pyfunction]
#[pyo3(signature = (data, *, descending=false))]
fn sort_job(data: &Bound<'_, PyAny>, descending: bool) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        read_f64(data)?,
        |values| Ok(kernels::sort(values, descending)),
        |py, sorted, _values| Ok(to_array(py, &sorted)?.unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("sort", owned))
}

/// Adds the kernels to the extension, under `flynnel.kernels` as the crate
/// keeps them under `flynnel::kernels`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::module_at(root, MapOp::AT)?.add_class::<MapOp>()?;
    crate::module_at(root, ZipOp::AT)?.add_class::<ZipOp>()?;
    crate::module_at(root, ReduceOp::AT)?.add_class::<ReduceOp>()?;
    let at = crate::module_at(root, "kernels")?;
    at.add_class::<Reduction>()?;
    at.add_class::<Histogram>()?;
    at.add_class::<HistogramBin>()?;
    at.add_function(wrap_pyfunction!(map_kernel, &at)?)?;
    at.add_function(wrap_pyfunction!(map_into, &at)?)?;
    at.add_function(wrap_pyfunction!(zip_kernel, &at)?)?;
    at.add_function(wrap_pyfunction!(zip_into, &at)?)?;
    at.add_function(wrap_pyfunction!(reduce, &at)?)?;
    at.add_function(wrap_pyfunction!(prefix_sum, &at)?)?;
    at.add_function(wrap_pyfunction!(prefix_sum_into, &at)?)?;
    at.add_function(wrap_pyfunction!(histogram, &at)?)?;
    at.add_function(wrap_pyfunction!(dot_product, &at)?)?;
    at.add_function(wrap_pyfunction!(sort, &at)?)?;
    at.add_class::<Element>()?;
    at.add_function(wrap_pyfunction!(map_job, &at)?)?;
    at.add_function(wrap_pyfunction!(map_into_job, &at)?)?;
    at.add_function(wrap_pyfunction!(zip_job, &at)?)?;
    at.add_function(wrap_pyfunction!(zip_into_job, &at)?)?;
    at.add_function(wrap_pyfunction!(reduce_job, &at)?)?;
    at.add_function(wrap_pyfunction!(prefix_sum_job, &at)?)?;
    at.add_function(wrap_pyfunction!(prefix_sum_into_job, &at)?)?;
    at.add_function(wrap_pyfunction!(histogram_job, &at)?)?;
    at.add_function(wrap_pyfunction!(dot_product_job, &at)?)?;
    at.add_function(wrap_pyfunction!(sort_job, &at)?)?;
    jobs::register(root)?;
    describe::register(root)?;
    files::register(root)?;
    text::register(root)?;
    Ok(())
}
