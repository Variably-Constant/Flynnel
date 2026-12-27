//! `flynnel.backend.wasm`: functions of WebAssembly modules that a Python
//! program calls.
//!
//! A WebAssembly function states the types of its parameters, so a number of
//! any type becomes a number of its parameter's type. One that does not fit is
//! refused before the function runs. The functions run with the GIL released.

use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyString, PyTuple};
use pyo3::{IntoPyObjectExt, PyErr};

use flynnel::backend::wasm::{
    BACKGROUND_STOPPED, WasmArray, WasmBackend as Backend, WasmInstance as Instance,
    WasmSignature as Signature, WasmType as Type, WasmValue,
};
use flynnel::backend::{BackendError as Refusal, DispatchBackend, KernelArg};

use super::{KernelHandle, argument, error, named, next_backend, started};
use crate::kernels::kernel_plan;
use crate::numbers::{self, ArrayNumber, WithArray, typed_array, with_array};
use crate::plan::Plan;
use crate::scope;
use crate::types::mirror_enum;

mirror_enum! {
    /// One of WebAssembly's four types of numbers.
    WasmType mirrors flynnel::backend::wasm::WasmType
        in "flynnel.backend.wasm" at "backend.wasm" {
        /// An integer of 32 bits, signed or unsigned.
        I32,
        /// An integer of 64 bits, signed or unsigned.
        I64,
        /// A floating-point number of 32 bits.
        F32,
        /// A floating-point number of 64 bits.
        F64,
    }
}

/// What a WebAssembly function takes and what it returns.
#[pyclass(module = "flynnel.backend.wasm", frozen)]
pub struct WasmSignature {
    /// The type of each parameter, in order.
    #[pyo3(get)]
    parameters: Vec<WasmType>,
    /// The type of each number that the function returns, in order.
    #[pyo3(get)]
    results: Vec<WasmType>,
}

impl From<&Signature> for WasmSignature {
    fn from(signature: &Signature) -> Self {
        let types = |types: &[Type]| types.iter().map(|&ty| ty.into()).collect();
        Self {
            parameters: types(&signature.parameters),
            results: types(&signature.results),
        }
    }
}

// ---------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------

/// The exception for a number that does not fit into its parameter's type.
fn misfit(refusal: Refusal) -> PyErr {
    PyValueError::new_err(match refusal {
        Refusal::Launch(why) => why,
        other => other.to_string(),
    })
}

/// Whether `value` can have numbers one after the other. Text cannot.
fn is_sequence(value: &Bound<'_, PyAny>) -> bool {
    // SAFETY: the value is alive, and the call reads its type alone.
    let sequence = unsafe { ffi::PySequence_Check(value.as_ptr()) != 0 };
    sequence && !value.is_instance_of::<PyString>()
}

/// A Python number as a number of the type `parameter`. Rust stores it as an
/// array with one number.
fn one_number(parameter: Type, value: &Bound<'_, PyAny>) -> PyResult<WasmArray> {
    let whole = matches!(parameter, Type::I32 | Type::I64)
        // SAFETY: the value is alive, and the call reads its type alone.
        && unsafe { ffi::PyIndex_Check(value.as_ptr()) != 0 };
    if !whole {
        let number: f64 = value.extract()?;
        return WasmArray::from_numbers(parameter, &[number]).map_err(misfit);
    }
    let py = value.py();
    let made = match (value.extract::<i64>(), value.extract::<u64>()) {
        (Ok(number), _) => WasmArray::from_numbers(parameter, &[number]),
        (_, Ok(number)) => WasmArray::from_numbers(parameter, &[number]),
        (Err(wrong), _) if !wrong.is_instance_of::<PyOverflowError>(py) => return Err(wrong),
        _ => return Err(PyValueError::new_err(format!("{value} does not fit into 64 bits"))),
    };
    made.map_err(misfit)
}

/// The numbers of `value`, which is an array, another sequence or one number,
/// as numbers of the type `parameter`.
fn numbers_for(parameter: Type, value: &Bound<'_, PyAny>) -> PyResult<WasmArray> {
    struct OfType<'py>(Python<'py>, Type);
    impl WithArray for OfType<'_> {
        type Done = Result<WasmArray, Refusal>;

        fn with<T: ArrayNumber>(self, array: PyBuffer<T>) -> PyResult<Self::Done> {
            let Self(py, parameter) = self;
            numbers::read(py, &array, |numbers| WasmArray::from_numbers(parameter, numbers))
        }
    }

    if let Some(array) = typed_array(value)?
        && let Some(made) = with_array(array, OfType(value.py(), parameter))?
    {
        return made.map_err(misfit);
    }
    if !is_sequence(value) {
        return one_number(parameter, value);
    }
    let value = &numbers::in_one_row(value)?;
    let of_one_type = match parameter {
        Type::I32 | Type::I64 => value
            .extract::<Vec<i64>>()
            .map(|numbers| WasmArray::from_numbers(parameter, &numbers)),
        Type::F32 | Type::F64 => value
            .extract::<Vec<f64>>()
            .map(|numbers| WasmArray::from_numbers(parameter, &numbers)),
    };
    match of_one_type {
        Ok(made) => made.map_err(misfit),
        Err(_another_type) => each_alone(parameter, value),
    }
}

/// The numbers of a sequence whose elements have several types, each converted
/// alone.
fn each_alone(parameter: Type, sequence: &Bound<'_, PyAny>) -> PyResult<WasmArray> {
    macro_rules! gathered {
        ($type:ident) => {{
            let mut all = Vec::new();
            for (position, value) in sequence.try_iter()?.enumerate() {
                let number = one_number(parameter, &value?).map_err(|cause| {
                    let name = format!("the number at position {position}");
                    named(sequence.py(), &name, cause)
                })?;
                match number {
                    WasmArray::$type(number) => all.extend(number),
                    other => unreachable!("{other:?} for a parameter of the type {parameter:?}"),
                }
            }
            WasmArray::$type(all)
        }};
    }
    Ok(match parameter {
        Type::I32 => gathered!(I32),
        Type::I64 => gathered!(I64),
        Type::F32 => gathered!(F32),
        Type::F64 => gathered!(F64),
    })
}

/// Refuses a call with more or fewer arguments than the function `name` has
/// parameters.
fn check_count(name: &str, signature: &Signature, given: usize) -> PyResult<()> {
    let takes = signature.parameters.len();
    if given == takes {
        return Ok(());
    }
    let plural = if takes == 1 { "" } else { "s" };
    Err(PyTypeError::new_err(format!(
        "the function {name} takes {takes} argument{plural}, and was given {given}"
    )))
}

/// The arguments of one call of the function `name`. `arrays` is the way to
/// pass an array.
fn call_arguments(
    name: &str,
    signature: &Signature,
    arguments: &Bound<'_, PyTuple>,
    arrays: &str,
) -> PyResult<Vec<KernelArg<'static>>> {
    check_count(name, signature, arguments.len())?;
    signature
        .parameters
        .iter()
        .zip(arguments)
        .enumerate()
        .map(|(position, (&parameter, value))| {
            let is_array = match typed_array(&value)? {
                Some(array) => array.dimensions() > 0,
                None => is_sequence(&value),
            };
            if is_array {
                return Err(PyTypeError::new_err(format!(
                    "{} is an array, and it takes one number. {arrays}",
                    argument(position)
                )));
            }
            let number = numbers_for(parameter, &value)
                .map_err(|cause| named(value.py(), &argument(position), cause))?;
            Ok(match number {
                WasmArray::I32(number) => KernelArg::I32(number[0]),
                WasmArray::I64(number) => KernelArg::I64(number[0]),
                WasmArray::F32(number) => KernelArg::F32(number[0]),
                WasmArray::F64(number) => KernelArg::F64(number[0]),
            })
        })
        .collect()
}

/// What one call returned: `None`, a number, or a tuple of numbers.
fn returned<'py>(
    py: Python<'py>,
    values: &[WasmValue],
    unsigned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let number = |value: &WasmValue| match *value {
        WasmValue::I32(number) if unsigned => (number as u32).into_bound_py_any(py),
        WasmValue::I32(number) => number.into_bound_py_any(py),
        WasmValue::I64(number) if unsigned => (number as u64).into_bound_py_any(py),
        WasmValue::I64(number) => number.into_bound_py_any(py),
        WasmValue::F32(number) => number.into_bound_py_any(py),
        WasmValue::F64(number) => number.into_bound_py_any(py),
    };
    match values {
        [] => Ok(py.None().into_bound(py)),
        [one] => number(one),
        several => {
            let numbers = several.iter().map(number).collect::<PyResult<Vec<_>>>()?;
            Ok(PyTuple::new(py, numbers)?.into_any())
        }
    }
}

/// The results of many calls as an `array.array`.
fn returned_array<'py>(
    py: Python<'py>,
    numbers: &WasmArray,
    unsigned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    match numbers {
        WasmArray::I32(numbers) => {
            numbers::to_array(py, if unsigned { "I" } else { "i" }, numbers)
        }
        WasmArray::I64(numbers) => {
            numbers::to_array(py, if unsigned { "Q" } else { "q" }, numbers)
        }
        WasmArray::F32(numbers) => numbers::to_array(py, "f", numbers),
        WasmArray::F64(numbers) => numbers::to_array(py, "d", numbers),
    }
}

// ---------------------------------------------------------------------
// The backend
// ---------------------------------------------------------------------

/// WebAssembly in this process, which compiles modules and runs their
/// functions.
///
/// A WebAssembly module is a file with the extension `.wasm`, which the
/// compilers of many languages can make. Its functions can read and write only
/// the memory of their own module. `device_id` is the number of the backend,
/// and it changes nothing about how the functions run.
#[pyclass(module = "flynnel.backend.wasm", frozen)]
pub struct WasmBackend {
    backend: Backend,
    id: u64,
    /// The number that the backend was made with.
    #[pyo3(get)]
    device_id: u32,
}

const _: () = crate::fits_python::<WasmBackend>();

impl WasmBackend {
    /// The crate's handle and the types of a kernel of this backend.
    fn kernel<'a>(
        &self,
        handle: &'a KernelHandle,
    ) -> PyResult<(flynnel::KernelHandle, &'a Signature)> {
        handle.check_backend(self.id)?;
        match &handle.signature {
            Some(signature) => Ok((handle.handle, signature)),
            None => unreachable!("a WebAssembly kernel without the types of its function"),
        }
    }
}

#[pymethods]
impl WasmBackend {
    /// Starts WebAssembly in this process.
    #[new]
    #[pyo3(signature = (device_id=0))]
    fn new(py: Python<'_>, device_id: u32) -> PyResult<Self> {
        Ok(Self {
            backend: py.detach(|| started(|| Backend::with_device(device_id)))?,
            id: next_backend(),
            device_id,
        })
    }

    /// Compiles the module whose bytes are `source` and returns a handle of the
    /// function that it exports as `name`.
    ///
    /// Raises BackendError for a module that needs functions of its host, and
    /// for a function that takes or returns something other than integers and
    /// floating-point numbers of 32 or 64 bits.
    fn register_kernel(
        &self,
        py: Python<'_>,
        name: String,
        source: Vec<u8>,
    ) -> PyResult<KernelHandle> {
        let (handle, signature) = py
            .detach(|| {
                let handle = self.backend.register_kernel(&name, &source)?;
                Ok((handle, self.backend.signature(handle)?))
            })
            .map_err(|refusal| error(&refusal))?;
        Ok(KernelHandle {
            name,
            handle,
            backend: self.id,
            signature: Some(signature),
        })
    }

    /// The types that the function of `handle` takes and returns.
    fn signature(&self, handle: &KernelHandle) -> PyResult<WasmSignature> {
        Ok(self.kernel(handle)?.1.into())
    }

    /// Calls the function once, with one number for each parameter, and returns
    /// what it returns: `None`, a number, or a tuple of numbers.
    ///
    /// WebAssembly has one type for signed and unsigned integers. The results
    /// are signed, and `unsigned` returns them as unsigned. Calls of one kernel
    /// use one memory and run one after the other.
    #[pyo3(signature = (handle, *arguments, unsigned=false))]
    fn call<'py>(
        &self,
        py: Python<'py>,
        handle: &KernelHandle,
        arguments: &Bound<'py, PyTuple>,
        unsigned: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (kernel, signature) = self.kernel(handle)?;
        let arrays = "WasmBackend.call_arrays calls the function once for each number of an array";
        let arguments = call_arguments(&handle.name, signature, arguments, arrays)?;
        let values: Vec<WasmValue> = py
            .detach(|| self.backend.call(kernel, &arguments))
            .map_err(|refusal| error(&refusal))?;
        returned(py, &values, unsigned)
    }

    /// Calls the function once for each number of an array, on Flynnel's
    /// workers, and returns the results as an `array.array` in the same order.
    ///
    /// Give an array or another sequence of numbers for each parameter. The
    /// first call takes the first number of each. The arrays have the same
    /// length, and a single number is the same in every call. A function that is
    /// called this way returns one number.
    ///
    /// The calls run on several copies of the module, so the function must not
    /// use what an earlier call left in the memory of the module. A time that
    /// `plan` states for each item is the time of one call. `unsigned` returns
    /// integers as unsigned.
    #[pyo3(signature = (handle, *arguments, plan=None, unsigned=false))]
    fn call_arrays<'py>(
        &self,
        py: Python<'py>,
        handle: &KernelHandle,
        arguments: &Bound<'py, PyTuple>,
        plan: Option<PyRef<'py, Plan>>,
        unsigned: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let (kernel, signature) = self.kernel(handle)?;
        check_count(&handle.name, signature, arguments.len())?;
        let mut arrays = Vec::with_capacity(arguments.len());
        for (position, (&parameter, value)) in signature.parameters.iter().zip(arguments).enumerate() {
            let numbers = numbers_for(parameter, &value)
                .map_err(|cause| named(py, &argument(position), cause))?;
            arrays.push(numbers);
        }
        let lengths = || arrays.iter().map(WasmArray::len);
        let calls = match lengths().any(|length| length == 0) {
            true => 0,
            false => lengths().fold(1, usize::max),
        };
        let plan = kernel_plan(plan.as_deref(), calls)?;
        let results = py
            .detach(|| scope::run(|| self.backend.call_arrays(&plan, kernel, &arrays)))?
            .map_err(|refusal| match &refusal {
                Refusal::Launch(why) if why == BACKGROUND_STOPPED => scope::stopped(),
                _ => error(&refusal),
            })?;
        returned_array(py, &results, unsigned)
    }

    /// A copy of the kernel's module with a memory of its own. The module is
    /// not compiled again.
    ///
    /// Use a copy for a function that takes an array, because an array is
    /// passed through the memory of the module.
    fn instance(&self, py: Python<'_>, handle: &KernelHandle) -> PyResult<WasmInstance> {
        let (kernel, _signature) = self.kernel(handle)?;
        py.detach(|| self.backend.instance(kernel))
            .map(|instance| WasmInstance { instance })
            .map_err(|refusal| error(&refusal))
    }
}

// ---------------------------------------------------------------------
// Copies with a memory of their own
// ---------------------------------------------------------------------

/// A copy of a WebAssembly module with a memory of its own, which
/// `WasmBackend.instance` makes.
///
/// One thread at a time can use a copy. A call from a second thread raises
/// RuntimeError while the first one runs.
#[pyclass(module = "flynnel.backend.wasm")]
pub struct WasmInstance {
    instance: Instance,
}

const _: () = crate::fits_python::<WasmInstance>();

/// The exception for a value that is not an array with a type.
fn no_array() -> PyErr {
    PyTypeError::new_err(
        "expected an array that states the type of its numbers, such as array.array('d', ...) \
         or a NumPy array",
    )
}

#[pymethods]
impl WasmInstance {
    /// Calls the function that the module exports as `name`, with one number for
    /// each parameter, and returns what it returns, as `WasmBackend.call` does.
    ///
    /// The function uses the memory of this copy, so it reads what `write` put
    /// there and what earlier calls left.
    #[pyo3(signature = (name, *arguments, unsigned=false))]
    fn call<'py>(
        &mut self,
        py: Python<'py>,
        name: &str,
        arguments: &Bound<'py, PyTuple>,
        unsigned: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let signature = self.instance.signature(name).map_err(|refusal| error(&refusal))?;
        let arrays = "WasmInstance.write copies an array into the memory of the module";
        let arguments = call_arguments(name, &signature, arguments, arrays)?;
        let instance = &mut self.instance;
        let values: Vec<WasmValue> = py
            .detach(|| instance.call(name, &arguments))
            .map_err(|refusal| error(&refusal))?;
        returned(py, &values, unsigned)
    }

    /// The types that the function `name` takes and returns.
    fn signature(&mut self, name: &str) -> PyResult<WasmSignature> {
        match self.instance.signature(name) {
            Ok(signature) => Ok((&signature).into()),
            Err(refusal) => Err(error(&refusal)),
        }
    }

    /// The size of the module's memory in bytes now, 0 for a module that exports
    /// none. A function can make the memory larger.
    fn memory_bytes(&self) -> usize {
        self.instance.memory_bytes()
    }

    /// Copies the numbers of an array into the memory of the module, from the
    /// byte `position` on. They keep their type.
    fn write(&mut self, position: usize, numbers: &Bound<'_, PyAny>) -> PyResult<()> {
        struct Write<'a, 'py>(Python<'py>, &'a mut Instance, usize);
        impl WithArray for Write<'_, '_> {
            type Done = Result<(), Refusal>;

            fn with<T: ArrayNumber>(self, array: PyBuffer<T>) -> PyResult<Self::Done> {
                let Self(py, instance, position) = self;
                numbers::read(py, &array, |numbers| instance.write(position, numbers))
            }
        }

        let array = typed_array(numbers)?.ok_or_else(no_array)?;
        let written = with_array(array, Write(numbers.py(), &mut self.instance, position))?;
        written.ok_or_else(no_array)?.map_err(|refusal| error(&refusal))
    }

    /// Fills the writable array `numbers` with numbers of its type from the
    /// memory of the module, from the byte `position` on.
    fn read(&self, position: usize, numbers: &Bound<'_, PyAny>) -> PyResult<()> {
        struct Read<'a, 'py>(Python<'py>, &'a Instance, usize);
        impl WithArray for Read<'_, '_> {
            type Done = Result<(), Refusal>;

            fn with<T: ArrayNumber>(self, array: PyBuffer<T>) -> PyResult<Self::Done> {
                let Self(py, instance, position) = self;
                numbers::check_writable(&array)?;
                let mut copy = vec![T::default(); array.item_count()];
                match instance.read(position, &mut copy) {
                    Ok(()) => array.copy_from_slice(py, &copy).map(Ok),
                    Err(refusal) => Ok(Err(refusal)),
                }
            }
        }

        let array = typed_array(numbers)?.ok_or_else(no_array)?;
        let read = with_array(array, Read(numbers.py(), &self.instance, position))?;
        read.ok_or_else(no_array)?.map_err(|refusal| error(&refusal))
    }
}

/// Adds the classes to the extension under `flynnel.backend.wasm`, the Python
/// form of the crate's `flynnel::backend::wasm` module.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let at = crate::module_at(root, WasmType::AT)?;
    at.add_class::<WasmType>()?;
    at.add_class::<WasmSignature>()?;
    at.add_class::<WasmBackend>()?;
    at.add_class::<WasmInstance>()
}
