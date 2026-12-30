//! The declared kernels: the crate's `flynnel::kernels` jobs run on
//! Flynnel's own pool, under `flynnel.kernels`. The array kernels are here;
//! the file kernels are in [`files`] and the text kernels in [`text`].
//!
//! Every kernel's partition, per-block work and combine is the crate's, so
//! a result here matches the module's and the native runner's to the bit.
//! A job splits its input into blocks that depend on the input alone, and
//! combines the blocks in block order, so neither the worker count nor the
//! plan changes a result.
//!
//! An array of integers, float32 or float64 numbers (an `array.array`, a NumPy
//! array, a memoryview) is read in one step, and any other sequence one
//! element at a time.
//!
//! A calculation that returns a number or a histogram reads an array of
//! doubles where it is, and a `*_into` form changes one there. Both hold the
//! GIL meanwhile, so no Python code can use the array ([`in_place`] has the
//! exceptions). Numbers of another type are copied first and become doubles.
//!
//! A calculation that returns an array returns an `array.array('d')`. It
//! copies its input into that array while the GIL is held, and calculates
//! there with the GIL released.
//!
//! `plan` is optional everywhere. Without one the kernel builds a plan
//! whose band comes from the item count, capped at the Hierarchical band.
//! A plan governs how the job's blocks are dispatched, never the blocks, so
//! it never changes the result. A background plan, or a background scope
//! open on the calling thread, makes the dispatch background work, and one
//! that stops raises `BackgroundStopped` and returns no value.

use pyo3::buffer::{ElementType, PyBuffer};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyModule};

use flynnel::kernels::{self, Job, Refusal, RefusalId};

use crate::numbers::{self, ArrayNumber, WithArray, in_native_order, typed_array, with_array};
use crate::plan::Plan;
use crate::scope;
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
        /// `1 / x`, which gives an infinity at zero.
        Reciprocal,
        /// The square root, which gives NaN below zero.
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
        /// Limited to the range min to max, both of which are required.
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
        /// `left / right`, which gives an infinity where right is zero.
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
        /// How many elements are between min and max, inclusive.
        CountMatching,
    }
}

/// What a reduction returns.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct Reduction {
    /// The operation that produced it.
    #[pyo3(get)]
    operation: ReduceOp,
    /// How many elements it read.
    #[pyo3(get)]
    count: u64,
    /// The result. None for a reduction with no defined value over an empty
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

/// Whether a dispatch of `plan` may use the numbers of a caller's array where
/// they are, while the GIL is held.
///
/// No Python code runs then that could change or read them. A background
/// dispatch needs the GIL released, since it stops for the work of another
/// thread or when another thread sets its flag. In a build for a Python
/// without a GIL, other threads run at any time.
fn in_place(plan: &flynnel::JobPlan) -> bool {
    cfg!(not(Py_GIL_DISABLED)) && !plan.background && !scope::is_open()
}

/// The numbers of a Python value: the value's own memory when it has its
/// doubles in one run there, or a copy of them.
enum Numbers {
    InOneRun(PyBuffer<f64>),
    Copied(Vec<f64>),
}

impl Numbers {
    /// How many numbers there are.
    fn count(&self) -> usize {
        match self {
            Self::InOneRun(buffer) => buffer.item_count(),
            Self::Copied(numbers) => numbers.len(),
        }
    }

    /// The numbers where they are.
    ///
    /// # Safety
    ///
    /// The GIL is held as long as the slice is used.
    unsafe fn slice(&self) -> &[f64] {
        match self {
            Self::InOneRun(buffer) => match buffer.as_slice_ptr() {
                // SAFETY: the buffer is open, which keeps its memory in
                // place, and no Python code changes it while the GIL is held.
                Some(numbers) => unsafe { numbers.as_ref() },
                None => &[],
            },
            Self::Copied(numbers) => numbers,
        }
    }

    /// A copy of the numbers.
    fn into_vec(self, py: Python<'_>) -> PyResult<Vec<f64>> {
        match self {
            Self::InOneRun(buffer) => buffer.to_vec(py),
            Self::Copied(numbers) => Ok(numbers),
        }
    }

    /// The numbers apart from the memory of `other`: a copy when they share
    /// some of it.
    fn apart_from(self, py: Python<'_>, other: &PyBuffer<f64>) -> PyResult<Self> {
        let memory = |buffer: &PyBuffer<f64>| {
            let first = buffer.buf_ptr().addr();
            first..first + buffer.len_bytes()
        };
        let shared = match &self {
            Self::InOneRun(buffer) => {
                let (mine, others) = (memory(buffer), memory(other));
                mine.start < others.end && others.start < mine.end
            }
            Self::Copied(_) => false,
        };
        if shared { self.into_vec(py).map(Self::Copied) } else { Ok(self) }
    }

    /// The numbers of `value`, an array or any other sequence of numbers.
    fn of(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Some(numbers) = Self::in_buffer(value)? {
            return Ok(numbers);
        }
        match numbers::in_one_row(value)?.extract::<Vec<f64>>() {
            Ok(numbers) => Ok(Self::Copied(numbers)),
            Err(refused) => Err(PyTypeError::new_err(format!(
                "expected an array or a sequence of numbers ({refused})"
            ))),
        }
    }

    /// The numbers of `value` when it is a [typed array](typed_array). Any other
    /// value is read as a sequence, whose numbers Python itself reads.
    fn in_buffer(value: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        /// Copies the numbers of an array as doubles.
        struct Doubles<'py>(Python<'py>);
        impl WithArray for Doubles<'_> {
            type Done = Numbers;

            fn with<T: ArrayNumber>(self, array: PyBuffer<T>) -> PyResult<Numbers> {
                let doubles = |numbers: &[T]| numbers.iter().map(|number| number.double()).collect();
                numbers::read(self.0, &array, doubles).map(Numbers::Copied)
            }
        }

        let Some(array) = typed_array(value)? else {
            return Ok(None);
        };
        let doubles = matches!(
            ElementType::from_format(array.format()),
            ElementType::Float { bytes: 8 }
        );
        if doubles && array.is_c_contiguous() {
            return Ok(Some(Self::InOneRun(array.into_typed()?)));
        }
        with_array(array, Doubles(value.py()))
    }
}

/// The writable float64 buffer an in-place kernel copies its result into.
fn writable_f64(value: &Bound<'_, PyAny>) -> PyResult<PyBuffer<f64>> {
    let buffer = PyBuffer::<f64>::get(value)?;
    if !in_native_order(&buffer) {
        return Err(PyTypeError::new_err(
            "the numbers of the buffer have the byte order of another kind of computer, so a \
             result cannot be written back into it",
        ));
    }
    numbers::check_writable(&buffer)?;
    Ok(buffer)
}

/// The numbers of a Python value as doubles, copied while the GIL is held.
fn read_f64(value: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    Numbers::of(value)?.into_vec(value.py())
}

/// Copies of `inputs`, made while the GIL is held.
fn copies<const N: usize>(py: Python<'_>, inputs: [Numbers; N]) -> PyResult<Vec<Vec<f64>>> {
    inputs.into_iter().map(|numbers| numbers.into_vec(py)).collect()
}

/// What `work` returns for the numbers of each of `inputs`, which it only
/// reads.
///
/// `work` runs with the GIL held when it reads an array [in place](in_place).
/// Otherwise it reads copies with the GIL released, which are freed before the
/// GIL is taken again.
fn reading<const N: usize, R: Send>(
    py: Python<'_>,
    inputs: [Numbers; N],
    plan: &flynnel::JobPlan,
    work: impl FnOnce([&[f64]; N]) -> PyResult<R> + Send,
) -> PyResult<R> {
    let any_array = inputs.iter().any(|numbers| matches!(numbers, Numbers::InOneRun(_)));
    if any_array && in_place(plan) {
        // SAFETY: the GIL is held until `work` returns.
        return work(inputs.each_ref().map(|numbers| unsafe { numbers.slice() }));
    }
    let copies = copies(py, inputs)?;
    py.detach(move || work(std::array::from_fn(|i| copies[i].as_slice())))
}

/// Lets `work` change the numbers of the writable buffer `target`. It reads the
/// numbers of `inputs`, which share no memory with `target`.
///
/// `work` runs with the GIL held when it uses the array [in place](in_place).
/// Otherwise it changes a copy with the GIL released, which is then copied back.
fn changing<const N: usize>(
    py: Python<'_>,
    target: &PyBuffer<f64>,
    inputs: [Numbers; N],
    plan: &flynnel::JobPlan,
    work: impl FnOnce(&mut [f64], [&[f64]; N]) -> PyResult<()> + Send,
) -> PyResult<()> {
    if in_place(plan)
        && let Some(mut values) = target.as_slice_ptr()
    {
        // SAFETY: the buffer is open and writable, and the caller makes sure
        // that no input shares its memory. The GIL is held until `work`
        // returns, so no Python code uses the numbers.
        return unsafe { work(values.as_mut(), inputs.each_ref().map(|numbers| numbers.slice())) };
    }
    let mut values = target.to_vec(py)?;
    let copies = copies(py, inputs)?;
    py.detach(|| work(&mut values, std::array::from_fn(|i| copies[i].as_slice())))?;
    target.copy_from_slice(py, &values)
}

/// An array result as `array.array('d')`.
fn to_array<'py>(py: Python<'py>, values: &[f64]) -> PyResult<Bound<'py, PyAny>> {
    numbers::to_array(py, "d", values)
}

/// The `array.array('d')` that a call returns, while Rust calculates in it.
struct NewArray<'py> {
    array: Bound<'py, PyAny>,
    /// Keeps the array's memory in place, since an array with an open view
    /// refuses to be resized. `None` for an array without numbers.
    view: Option<PyBuffer<f64>>,
}

impl<'py> NewArray<'py> {
    /// An array with a copy of the numbers of `data`.
    fn with_numbers_of(data: &Bound<'py, PyAny>) -> PyResult<Self> {
        let py = data.py();
        let array = match Numbers::of(data)? {
            // SAFETY: the buffer is open until the array is made, which keeps
            // its memory in place.
            Numbers::InOneRun(buffer) => unsafe {
                numbers::array_from_memory(py, "d", buffer.buf_ptr().cast(), buffer.len_bytes())?
            },
            Numbers::Copied(numbers) => to_array(py, &numbers)?,
        };
        let view = if array.is_empty()? { None } else { Some(PyBuffer::get(&array)?) };
        Ok(Self { array, view })
    }

    /// The array's numbers.
    fn numbers(&mut self) -> &mut [f64] {
        match self.view.as_ref().and_then(PyBuffer::as_slice_ptr) {
            // SAFETY: the view keeps the memory in place, and nothing else
            // refers to the array, which `with_numbers_of` made.
            Some(mut numbers) => unsafe { numbers.as_mut() },
            None => &mut [],
        }
    }
}

/// A new `array.array('d')` with the numbers of `data`, after `work` has
/// changed them in place. `work` runs with the GIL released, and is given
/// the plan for that many numbers.
fn changed_copy<'py>(
    data: &Bound<'py, PyAny>,
    plan: Option<&Plan>,
    work: impl FnOnce(&flynnel::JobPlan, &mut [f64]) -> PyResult<()> + Send,
) -> PyResult<Bound<'py, PyAny>> {
    let mut result = NewArray::with_numbers_of(data)?;
    let numbers = result.numbers();
    let plan = kernel_plan(plan, numbers.len())?;
    data.py().detach(|| work(&plan, numbers))?;
    Ok(result.array)
}

// ---------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------

/// A kernel's refusal as the exception it raises: an argument the kernel
/// cannot take is a ValueError, an unreadable input an OSError, a stopped
/// background dispatch a BackgroundStopped, and a state the kernel's own
/// logic says cannot arise a RuntimeError.
fn refusal_err(r: Refusal) -> PyErr {
    match r.id {
        RefusalId::Argument => PyValueError::new_err(r.message),
        RefusalId::Unreadable => PyOSError::new_err(r.message),
        RefusalId::BackgroundStopped => scope::stopped(),
        RefusalId::Internal => PyRuntimeError::new_err(r.message),
    }
}

/// The band for an item count, capped at the top of the Hierarchical range:
/// resolving the tier collapses Hierarchical to Local on a single-NUMA host and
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
pub(crate) fn kernel_plan(caller: Option<&Plan>, n: usize) -> PyResult<flynnel::JobPlan> {
    match caller {
        Some(plan) => plan.to_job_plan(),
        None => Ok(flynnel::JobPlan::new(
            band_for(n),
            n.min(u32::MAX as usize) as u32,
        )),
    }
}

/// Runs a job's blocks on the pool and returns what the job returns.
/// `items` is the length of the job's input. Called with the GIL released.
///
/// Each kernel is measured at the source line that called this.
#[track_caller]
fn run_on_pool<J: Job>(plan: &flynnel::JobPlan, job: J, items: usize) -> PyResult<J::Answer> {
    let from = std::panic::Location::caller();
    scope::run(|| flynnel::run_job_from(from, plan, items, job))?.map_err(refusal_err)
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

/// Applies `op` to every element of `data` and returns a new array.
#[pyfunction]
#[pyo3(
    name = "map",
    signature = (data, op, *, min=None, max=None, factor=None, addend=None, plan=None)
)]
#[allow(clippy::too_many_arguments)]
fn map_kernel<'py>(
    data: &Bound<'py, PyAny>,
    op: MapOp,
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    changed_copy(data, plan.as_deref(), |plan, values| {
        map_on_pool(plan, values, op.into(), operands)
    })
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
    let operands = kernels::MapOperands {
        min,
        max,
        factor,
        addend,
    };
    let plan = kernel_plan(plan.as_deref(), target.item_count())?;
    changing(py, &target, [], &plan, |values, []| {
        map_on_pool(&plan, values, op.into(), operands)
    })
}

/// Combines `left` and `right` element by element with `op` and returns a
/// new array.
#[pyfunction]
#[pyo3(name = "zip", signature = (left, right, op, *, plan=None))]
fn zip_kernel<'py>(
    left: &Bound<'py, PyAny>,
    right: &Bound<'py, PyAny>,
    op: ZipOp,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut result = NewArray::with_numbers_of(left)?;
    let values = result.numbers();
    let plan = kernel_plan(plan.as_deref(), values.len())?;
    reading(left.py(), [Numbers::of(right)?], &plan, |[other]| {
        zip_on_pool(&plan, values, other, op.into())
    })?;
    Ok(result.array)
}

/// Combines `left` and `right` element by element with `op`, writing the
/// result into the writable float64 buffer `left`.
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
    let other = Numbers::of(right)?.apart_from(py, &target)?;
    let plan = kernel_plan(plan.as_deref(), target.item_count())?;
    changing(py, &target, [other], &plan, |values, [other]| {
        zip_on_pool(&plan, values, other, op.into())
    })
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
    let numbers = Numbers::of(data)?;
    let plan = kernel_plan(plan.as_deref(), numbers.count())?;
    let answer = reading(py, [numbers], &plan, |[values]| {
        let job = kernels::reduce(values, op.into(), min, max).map_err(refusal_err)?;
        run_on_pool(&plan, job, values.len())
    })?;
    Ok(Reduction {
        operation: answer.operation.into(),
        count: answer.count,
        value: answer.value,
    })
}

/// The running total of `data`, returned as a new array.
#[pyfunction]
#[pyo3(signature = (data, *, plan=None))]
fn prefix_sum<'py>(
    data: &Bound<'py, PyAny>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    changed_copy(data, plan.as_deref(), prefix_sum_on_pool)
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
    let plan = kernel_plan(plan.as_deref(), target.item_count())?;
    changing(py, &target, [], &plan, |values, []| prefix_sum_on_pool(&plan, values))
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
    let numbers = Numbers::of(data)?;
    let plan = kernel_plan(plan.as_deref(), numbers.count())?;
    let answer = reading(py, [numbers], &plan, |[values]| {
        let job = kernels::histogram(values, bins, min, max).map_err(refusal_err)?;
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
    let inputs = [Numbers::of(left)?, Numbers::of(right)?];
    let plan = kernel_plan(plan.as_deref(), inputs[0].count())?;
    reading(py, inputs, &plan, |[first, second]| {
        let job = kernels::dot_product(first, second).map_err(refusal_err)?;
        run_on_pool(&plan, job, first.len())
    })
}

/// Returns a new array with the numbers of `data` in ascending order, or in
/// descending order when `descending` is true. NaN counts as higher than
/// every number, and 0.0 as higher than -0.0.
#[pyfunction]
#[pyo3(signature = (data, *, descending=false, plan=None))]
fn sort<'py>(
    data: &Bound<'py, PyAny>,
    descending: bool,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Bound<'py, PyAny>> {
    changed_copy(data, plan.as_deref(), |plan, values| {
        let sorted = run_on_pool(plan, kernels::sort(values, descending), values.len())?;
        values.copy_from_slice(&sorted);
        Ok(())
    })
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
    /// Builds `op` with the operands it needs. Raises ValueError when one is
    /// missing or no value fits between the bounds.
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

    /// Applies the operation to every element of `data` on the calling
    /// thread, with the GIL released, and returns a new array.
    fn apply_slice<'py>(&self, data: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let element = self.inner;
        changed_copy(data, None, |_plan, values| {
            element.apply_slice(values);
            Ok(())
        })
    }
}

// ---------------------------------------------------------------------
// The array kernels' jobs
// ---------------------------------------------------------------------

/// Copies `values` back into the writable float64 buffer `target` and
/// returns None, as a `*_into` kernel does.
fn write_back(py: Python<'_>, values: &[f64], target: &Py<PyAny>) -> PyResult<Py<PyAny>> {
    writable_f64(target.bind(py))?.copy_from_slice(py, values)?;
    Ok(py.None())
}

/// The job behind `map`, which returns the new array.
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

/// The job behind `map_into`, writing its result into the writable float64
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

/// The job behind `zip`, which returns the new array.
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

/// The job behind `zip_into`, writing its result into the writable float64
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

/// The job behind `reduce`, which returns its Reduction.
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

/// The job behind `prefix_sum`, which returns the new array.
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

/// The job behind `prefix_sum_into`, writing its result into the writable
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

/// The job behind `histogram`, which returns its Histogram, or None for an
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

/// The job behind `dot_product`, which returns the number.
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

/// The job behind `sort`, which returns the sorted array.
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

/// Adds the kernels to the extension under `flynnel.kernels`, the Python
/// form of the crate's `flynnel::kernels` module.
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
