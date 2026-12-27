//! `flynnel.backend.tpu_jax`: Python functions that JAX runs in a Python
//! process of its own.
//!
//! An argument is a number or an array that states the type of its numbers,
//! because JAX compiles a function for the types of its arguments. An array is
//! copied to the process, and a result is copied back as a memoryview. The
//! calls wait with the GIL released.

use std::mem::ManuallyDrop;

use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyMemoryView, PyModule, PyTuple};

use flynnel::backend::DispatchBackend;
use flynnel::backend::tpu_jax::{self as crate_jax, JaxArray, TpuJaxBackend as Backend};

use super::{BackendError, KernelHandle, argument, error, named, next_backend, started};

/// `bytes`, which are numbers of `size` bytes each, between this computer's
/// byte order and that of a [`JaxArray`], which is little-endian.
fn little_endian(mut bytes: Vec<u8>, size: usize) -> Vec<u8> {
    if cfg!(target_endian = "big") {
        for number in bytes.chunks_exact_mut(size) {
            number.reverse();
        }
    }
    bytes
}

/// JAX's name for the numbers of an array. `format` is their format in Python's
/// module `struct`, and `size` is how many bytes each of them has. `None` for
/// elements that are not numbers, or that have another byte order than this
/// computer's.
fn dtype_of(format: &str, size: usize) -> Option<String> {
    let native = if cfg!(target_endian = "big") { '>' } else { '<' };
    let kind = match format.trim_start_matches(['@', '=', native]) {
        "?" => return Some("bool".into()),
        "b" | "h" | "i" | "l" | "q" | "n" => "int",
        "B" | "H" | "I" | "L" | "Q" | "N" => "uint",
        "e" | "f" | "d" => "float",
        _ => return None,
    };
    Some(format!("{kind}{}", size * 8))
}

/// The format of numbers of the type `dtype` in Python's module `struct`, or
/// `None` for a type that Python has no format for, such as `bfloat16`.
fn format_of(dtype: &str) -> Option<&'static str> {
    Some(match dtype {
        "bool" => "?",
        "int8" => "b",
        "uint8" => "B",
        "int16" => "h",
        "uint16" => "H",
        "int32" => "i",
        "uint32" => "I",
        "int64" => "q",
        "uint64" => "Q",
        "float16" => "e",
        "float32" => "f",
        "float64" => "d",
        _ => return None,
    })
}

/// A Python value as an argument of a JAX function.
fn to_jax(value: &Bound<'_, PyAny>) -> PyResult<JaxArray> {
    // SAFETY: the value is alive, and each call reads its type alone.
    let (is_array, is_whole, is_sequence) = unsafe {
        let value = value.as_ptr();
        (
            ffi::PyObject_CheckBuffer(value) != 0,
            ffi::PyIndex_Check(value) != 0,
            ffi::PySequence_Check(value) != 0,
        )
    };
    if is_array {
        return array_to_jax(&PyMemoryView::from(value)?);
    }
    if is_sequence {
        return Err(PyTypeError::new_err(format!(
            "a {} does not state the type of its numbers. Pass an array that does, such as \
             array.array('f', ...) or a NumPy array",
            value.get_type().name()?
        )));
    }
    if value.is_instance_of::<PyBool>() {
        return Ok(JaxArray::from_number(value.extract::<bool>()?));
    }
    if !is_whole {
        return Ok(JaxArray::from_number(value.extract::<f64>()?));
    }
    match (value.extract::<i64>(), value.extract::<u64>()) {
        (Ok(number), _) => Ok(JaxArray::from_number(number)),
        (_, Ok(number)) => Ok(JaxArray::from_number(number)),
        (Err(wrong), _) if !wrong.is_instance_of::<PyOverflowError>(value.py()) => Err(wrong),
        _ => Err(PyValueError::new_err(format!("{value} does not fit into 64 bits"))),
    }
}

fn array_to_jax(array: &Bound<'_, PyMemoryView>) -> PyResult<JaxArray> {
    let format: String = array.getattr("format")?.extract()?;
    let size: usize = array.getattr("itemsize")?.extract()?;
    let shape: Vec<usize> = array.getattr("shape")?.extract()?;
    let Some(dtype) = dtype_of(&format, size) else {
        return Err(PyTypeError::new_err(format!(
            "the array has elements of the format '{format}', and a JAX function takes integers, \
             floating-point numbers and booleans in this computer's byte order"
        )));
    };
    let bytes = array.call_method0("tobytes")?;
    let bytes = bytes.cast::<PyBytes>()?.as_bytes().to_vec();
    JaxArray::from_bytes(&dtype, &shape, little_endian(bytes, size)).map_err(|refusal| error(&refusal))
}

/// A result of a JAX function: a number, or an array as a memoryview.
fn from_jax<'py>(py: Python<'py>, array: &JaxArray) -> PyResult<Bound<'py, PyAny>> {
    let dtype = array.dtype();
    let Some(format) = format_of(dtype) else {
        return Err(BackendError::new_err(format!(
            "the JAX function returned {dtype} numbers, which have no type in Python. Return them as \
             another type, for example with .astype(jnp.float32)"
        )));
    };
    let shape = array.shape();
    let count: usize = shape.iter().product();
    let size = array.as_bytes().len() / count.max(1);
    let bytes = PyBytes::new(py, &little_endian(array.as_bytes().to_vec(), size));
    let bytes = PyMemoryView::from(&bytes)?;
    match shape {
        [] => bytes.call_method1("cast", (format,))?.get_item(0),
        // A memoryview cannot have several dimensions and no numbers.
        _ if count == 0 => bytes.call_method1("cast", (format,)),
        _ => bytes.call_method1("cast", (format, shape.to_vec())),
    }
}

/// JAX in a Python process of its own.
///
/// JAX is a Python package that compiles calculations with arrays for the
/// processor, a graphics card or a TPU. A program whose own Python has JAX can
/// import it and needs no backend. The backend is for a program whose Python
/// cannot import JAX, and for one that keeps JAX in another process.
///
/// The process is the first `python3` or `python` of the PATH that can import
/// JAX. It takes seconds to start, because Python imports JAX then. It ends when
/// this object is collected. `device_id` is the number of the backend. JAX
/// chooses the device itself.
#[pyclass(module = "flynnel.backend.tpu_jax", frozen)]
pub struct TpuJaxBackend {
    backend: ManuallyDrop<Backend>,
    id: u64,
    /// The number that the backend was made with.
    #[pyo3(get)]
    device_id: u32,
}

const _: () = crate::fits_python::<TpuJaxBackend>();

impl Drop for TpuJaxBackend {
    /// Waits for the end of the process with the GIL released, so that other
    /// Python threads run during the wait.
    fn drop(&mut self) {
        // SAFETY: the object is being dropped, so nothing uses its backend again.
        let backend = unsafe { ManuallyDrop::take(&mut self.backend) };
        Python::attach(|py| py.detach(|| drop(backend)));
    }
}

#[pymethods]
impl TpuJaxBackend {
    /// Starts Python with JAX. Raises BackendError when no Python of the PATH can
    /// import JAX.
    #[new]
    #[pyo3(signature = (device_id=0))]
    fn new(py: Python<'_>, device_id: u32) -> PyResult<Self> {
        let backend = py.detach(|| started(|| Backend::with_device(device_id)))?;
        Ok(Self {
            backend: ManuallyDrop::new(backend),
            id: next_backend(),
            device_id,
        })
    }

    /// The devices that JAX runs on, as JAX names them.
    fn devices(&self) -> Vec<String> {
        self.backend.devices()
    }

    /// Registers the function `name` of the Python source `source` and returns a
    /// handle of it.
    ///
    /// The source can use `jax` and `jnp`, which is `jax.numpy`, without
    /// importing them. The function's first parameter is the `count` of a call,
    /// and the others are its arguments.
    fn register_kernel(&self, py: Python<'_>, name: String, source: String) -> PyResult<KernelHandle> {
        let handle = py
            .detach(|| self.backend.register_kernel(&name, source.as_bytes()))
            .map_err(|refusal| error(&refusal))?;
        Ok(KernelHandle {
            name,
            handle,
            backend: self.id,
            signature: None,
        })
    }

    /// Calls the function with `count` and `arguments`, and returns a list of
    /// what it returns: one item, or an item for each value of a tuple or list.
    ///
    /// An argument is a number, or an array that states the type of its numbers,
    /// such as an `array.array` or a NumPy array of any shape. A result is a
    /// number, or an array as a memoryview with the shape that JAX gave it.
    /// `tolist()` gives the numbers of a memoryview, and `numpy.asarray` makes a
    /// NumPy array from it without a copy.
    ///
    /// JAX uses 32-bit numbers by default, and an array of 64-bit numbers is
    /// refused then. Pass an array of float32 or int32 numbers, or start the
    /// source with `jax.config.update("jax_enable_x64", True)`. One Python number
    /// takes the type of the array that the function combines it with.
    ///
    /// JAX compiles the function on its first call, and again for another count
    /// and for arguments of another shape or type.
    #[pyo3(signature = (handle, count, *arguments))]
    fn call<'py>(
        &self,
        py: Python<'py>,
        handle: &KernelHandle,
        count: u32,
        arguments: &Bound<'py, PyTuple>,
    ) -> PyResult<Vec<Bound<'py, PyAny>>> {
        handle.check_backend(self.id)?;
        let mut arrays = Vec::with_capacity(arguments.len());
        for (position, value) in arguments.iter().enumerate() {
            arrays.push(to_jax(&value).map_err(|cause| named(py, &argument(position), cause))?);
        }
        let results = py
            .detach(|| self.backend.call(handle.handle, count, &arrays))
            .map_err(|refusal| error(&refusal))?;
        results.iter().map(|array| from_jax(py, array)).collect()
    }
}

/// How many responses of JAX in this process came after their caller had stopped
/// waiting for them.
#[pyfunction]
fn replies_unclaimed() -> u64 {
    crate_jax::replies_unclaimed()
}

/// Adds the class and the function to the extension under
/// `flynnel.backend.tpu_jax`, the Python form of the crate's
/// `flynnel::backend::tpu_jax` module.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let at = crate::module_at(root, "backend.tpu_jax")?;
    at.add_class::<TpuJaxBackend>()?;
    at.add_function(wrap_pyfunction!(replies_unclaimed, &at)?)
}
