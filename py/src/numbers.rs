//! Numbers on their way between Python and Rust: the typed arrays that a call
//! takes and the `array.array` that it returns.

use std::ffi::c_char;

use pyo3::buffer::{Element, ElementType, PyBuffer, PyUntypedBuffer};
use pyo3::exceptions::{PyBufferError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;

use flynnel::backend::Number;

/// A type of number that an array can hold: an integer of 8 to 64 bits,
/// float32 or float64.
pub(crate) trait ArrayNumber: Number + Element + Default {
    /// The nearest float64.
    fn double(self) -> f64;
}

macro_rules! array_numbers {
    ($($number:ty),+) => {$(
        impl ArrayNumber for $number {
            fn double(self) -> f64 {
                self as f64
            }
        }
    )+};
}

array_numbers!(i8, u8, i16, u16, i32, u32, i64, u64, f32, f64);

/// What is done with an array, for every type its numbers can have.
pub(crate) trait WithArray {
    type Done;

    fn with<T: ArrayNumber>(self, array: PyBuffer<T>) -> PyResult<Self::Done>;
}

/// The memory of `value` when it is an array whose elements Rust can read: they
/// have this computer's byte order and are at multiples of their size. A
/// ctypes array gives `None`, because its buffer does not describe its strides.
pub(crate) fn typed_array(value: &Bound<'_, PyAny>) -> PyResult<Option<PyUntypedBuffer>> {
    // SAFETY: the value is alive, and the call reads its type alone.
    if unsafe { ffi::PyObject_CheckBuffer(value.as_ptr()) } == 0 {
        return Ok(None);
    }
    let array = match PyUntypedBuffer::get(value) {
        Ok(array) => array,
        Err(refused) if refused.is_instance_of::<PyBufferError>(value.py()) => return Ok(None),
        Err(refused) => return Err(refused),
    };
    // A `c` element is a bytes object in Python and not a number.
    let readable = in_native_order(&array)
        && aligned(&array)
        && !array.format().to_bytes().ends_with(b"c");
    Ok(readable.then_some(array))
}

/// Does `work` with `array`. Returns `None` when its elements are not numbers of
/// the types of [`ArrayNumber`].
pub(crate) fn with_array<W: WithArray>(
    array: PyUntypedBuffer,
    work: W,
) -> PyResult<Option<W::Done>> {
    use ElementType::{Float, SignedInteger, UnsignedInteger};
    let done = match ElementType::from_format(array.format()) {
        Float { bytes: 8 } => work.with::<f64>(array.into_typed()?),
        Float { bytes: 4 } => work.with::<f32>(array.into_typed()?),
        SignedInteger { bytes: 1 } => work.with::<i8>(array.into_typed()?),
        SignedInteger { bytes: 2 } => work.with::<i16>(array.into_typed()?),
        SignedInteger { bytes: 4 } => work.with::<i32>(array.into_typed()?),
        SignedInteger { bytes: 8 } => work.with::<i64>(array.into_typed()?),
        UnsignedInteger { bytes: 1 } => work.with::<u8>(array.into_typed()?),
        UnsignedInteger { bytes: 2 } => work.with::<u16>(array.into_typed()?),
        UnsignedInteger { bytes: 4 } => work.with::<u32>(array.into_typed()?),
        UnsignedInteger { bytes: 8 } => work.with::<u64>(array.into_typed()?),
        _other => return Ok(None),
    };
    done.map(Some)
}

/// What `read` returns for the numbers of `array`, row after row. Numbers in one
/// run are read where they are, and others are copied first.
pub(crate) fn read<T: ArrayNumber, R>(
    py: Python<'_>,
    array: &PyBuffer<T>,
    read: impl FnOnce(&[T]) -> R,
) -> PyResult<R> {
    match array.as_slice_ptr() {
        // SAFETY: the buffer is open until the call returns, which keeps its
        // memory in place, and no Python code runs while the numbers are read.
        Some(numbers) => Ok(read(unsafe { numbers.as_ref() })),
        None => Ok(read(&array.to_vec(py)?)),
    }
}

/// `value` as a sequence that has one number after the other. The elements of a
/// NumPy table are its rows, and `ravel` gives the numbers of all its rows.
pub(crate) fn in_one_row<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    match value.getattr_opt("ravel")? {
        Some(ravel) => ravel.call0(),
        None => Ok(value.clone()),
    }
}

/// Whether the format of `buffer` is one element in this computer's byte order.
/// A format can name the other order, and PyO3 then reads the numbers with
/// their bytes reversed.
pub(crate) fn in_native_order(buffer: &PyUntypedBuffer) -> bool {
    matches!(buffer.format().to_bytes(), [_] | [b'@' | b'=', _])
}

/// Whether the first element of `buffer` is at an address that is a multiple of
/// the element's size, which PyO3 requires of a buffer it reads as numbers. An
/// array over part of a file's bytes can start anywhere.
fn aligned(buffer: &PyUntypedBuffer) -> bool {
    buffer
        .buf_ptr()
        .addr()
        .is_multiple_of(buffer.item_size().max(1))
}

/// Refuses a buffer that a call cannot write into.
pub(crate) fn check_writable(buffer: &PyUntypedBuffer) -> PyResult<()> {
    if buffer.readonly() {
        return Err(PyTypeError::new_err(
            "the buffer is read-only, so the result cannot be written back into it",
        ));
    }
    Ok(())
}

/// A new `array.array` with a copy of `numbers`. `code` is the type code that
/// the module `array` has for them.
pub(crate) fn to_array<'py, T: Number>(
    py: Python<'py>,
    code: &str,
    numbers: &[T],
) -> PyResult<Bound<'py, PyAny>> {
    // SAFETY: `numbers` is borrowed until the call returns.
    unsafe { array_from_memory(py, code, numbers.as_ptr().cast(), size_of_val(numbers)) }
}

/// A new `array.array` of the type `code` with a copy of the `bytes` bytes at
/// `first`.
///
/// # Safety
///
/// `first` points at `bytes` bytes in one run, which stay there until the call
/// returns.
pub(crate) unsafe fn array_from_memory<'py>(
    py: Python<'py>,
    code: &str,
    first: *const c_char,
    bytes: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let array = py.import("array")?.getattr("array")?.call1((code,))?;
    if bytes == 0 {
        return Ok(array);
    }
    // SAFETY: the caller's contract covers the memory, and the view is
    // released before the call returns, so nothing reads through it later.
    let view = unsafe {
        let view = ffi::PyMemoryView_FromMemory(first.cast_mut(), bytes as isize, ffi::PyBUF_READ);
        Bound::from_owned_ptr_or_err(py, view)?
    };
    let copied = array.call_method1("frombytes", (&view,));
    view.call_method0("release")?;
    copied?;
    Ok(array)
}
