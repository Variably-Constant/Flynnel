//! JAX functions a script calls: the Python process that runs them, and
//! kernels made from Python source.
//!
//! # What holds what
//!
//! A kernel holds the backend that registered it. The Python process of a
//! backend ends once its object and every kernel of it are disposed or
//! collected.
//!
//! # Arrays
//!
//! .NET stores the numbers of an array with several dimensions row by row, as
//! JAX does, so its bytes are copied in one call each way.

use std::sync::Arc;

use pwrs::object::property;
use pwrs::prelude::*;

use flynnel::backend::registry::{backend_by_id, register_backend, unregister_backend};
use flynnel::backend::tpu_jax::{JaxArray, TpuJaxBackend, replies_unclaimed};
use flynnel::backend::{BackendError, BackendRef, DispatchBackend, KernelHandle, as_bytes};

use crate::backends::opened;
use crate::host::arg_err;
use crate::numbers::{FromNumbers, NetNumber, converted_doubles, is_array, numbers_into};
use crate::paths::FilePath;

/// A backend's refusal as a terminating error, saying what was being done.
fn refused(doing: &str, e: &BackendError) -> PsError {
    crate::backends::refused("FlynnelJax", doing, e)
}

// ---------------------------------------------------------------------
// The backend
// ---------------------------------------------------------------------

/// JAX in a Python process of its own.
#[psclass(name = "Flynnel.JaxBackend", mode = proxy)]
pub struct JaxBackend {
    /// The id it registers under.
    pub device_id: u32,
    /// The devices JAX runs on, as JAX names them.
    pub devices: Vec<String>,
    #[psfield(skip)]
    backend: Arc<TpuJaxBackend>,
    #[psfield(skip)]
    as_dispatch: BackendRef,
}

/// The state of a `Flynnel.JaxBackend`.
#[psmethods]
impl JaxBackend {
    /// Whether this is the backend registered under its id now.
    pub fn registered(&self) -> PsResult<bool> {
        Ok(backend_by_id(&self.as_dispatch.id())
            .is_some_and(|held| Arc::ptr_eq(&held, &self.as_dispatch)))
    }

    /// How many responses of JAX in this process came after their caller had
    /// stopped waiting for them.
    pub fn replies_unclaimed(&self) -> PsResult<u64> {
        Ok(replies_unclaimed())
    }
}

impl Drop for JaxBackend {
    fn drop(&mut self) {
        unregister_backend(&self.as_dispatch);
    }
}

/// Starts JAX in a Python process of its own and returns the object that
/// registers functions with it.
///
/// JAX is a Python package that compiles calculations with arrays for the
/// processor, a graphics card or a TPU. The process is the first python3 or
/// python of the PATH that can import JAX. It takes seconds to start, because
/// Python imports JAX then.
///
/// The process runs while this object, or any kernel made with it, is in use.
/// Dispose them, or let them be collected, and it ends.
///
/// # Examples
///
/// `$jax = New-FlynnelJaxBackend; $jax.Devices`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelJaxBackend",
    alias = "New-FlyJaxBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.JaxBackend"]
)]
#[derive(Default)]
pub struct NewFlynnelJaxBackend {
    /// The id it goes by in the process's backend registry, as a Tpu backend.
    /// Zero when unset. JAX chooses the device itself.
    #[param(position = 0)]
    pub device_id: u32,
}

impl Cmdlet for NewFlynnelJaxBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let device_id = self.device_id;
        if !ps.should_process(&format!("JAX backend {device_id}"), "start Python with JAX")? {
            return Ok(());
        }
        let backend = opened("FlynnelJax", "starting Python with JAX", || {
            TpuJaxBackend::with_device(device_id)
        })?;
        let backend = Arc::new(backend);
        ps.write(JaxBackend {
            device_id,
            devices: backend.devices(),
            as_dispatch: backend.clone(),
            backend,
        })
    }
}

/// Puts a JAX backend in the process's backend registry under its id, replacing
/// any backend registered there, so an accelerator operation can bind a kernel
/// on it.
///
/// The registration lasts until Unregister-FlynnelJaxBackend or until the
/// object is disposed or collected.
///
/// # Examples
///
/// `Register-FlynnelJaxBackend -Backend $jax`
///
/// `$jax = New-FlynnelJaxBackend | Register-FlynnelJaxBackend -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Register",
    noun = "FlynnelJaxBackend",
    alias = "Register-FlyJaxBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.JaxBackend"]
)]
#[derive(Default)]
pub struct RegisterFlynnelJaxBackend {
    /// The backend to register.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<JaxBackend>,
    /// Write the backend after registering it.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for RegisterFlynnelJaxBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) =
            self.backend.with(|b| (b.device_id, Arc::clone(&b.as_dispatch)))?;
        if !ps.should_process(
            &format!("JAX backend {device_id}"),
            "put it in the process's backend registry",
        )? {
            return Ok(());
        }
        register_backend(backend);
        if self.pass_thru {
            ps.write(self.backend.object().clone())?;
        }
        Ok(())
    }
}

/// Takes a JAX backend out of the process's backend registry, if it is still
/// the backend registered under its id. A warning says when it was not, and
/// nothing changes then.
///
/// # Examples
///
/// `Unregister-FlynnelJaxBackend -Backend $jax`
///
/// `$jax | Unregister-FlynnelJaxBackend -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Unregister",
    noun = "FlynnelJaxBackend",
    alias = "Unregister-FlyJaxBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.JaxBackend"]
)]
#[derive(Default)]
pub struct UnregisterFlynnelJaxBackend {
    /// The backend to take out.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<JaxBackend>,
    /// Write the backend afterward.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for UnregisterFlynnelJaxBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) =
            self.backend.with(|b| (b.device_id, Arc::clone(&b.as_dispatch)))?;
        if !ps.should_process(
            &format!("JAX backend {device_id}"),
            "take it out of the process's backend registry",
        )? {
            return Ok(());
        }
        if !unregister_backend(&backend) {
            pwrs::warning!(
                ps,
                "JAX backend {device_id} is not the backend registered under its id, so nothing changed"
            )?;
        }
        if self.pass_thru {
            ps.write(self.backend.object().clone())?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Arrays
// ---------------------------------------------------------------------

/// Numbers as JAX receives them: the name of their type, how many there are,
/// and their bytes.
struct ToJax;

impl FromNumbers for ToJax {
    type Made = (&'static str, usize, Vec<u8>);

    fn made<T: NetNumber>(&self, numbers: &[T]) -> Self::Made {
        (T::DTYPE, numbers.len(), as_bytes(numbers).to_vec())
    }
}

/// `value` as an argument of a JAX function. `what` names it in a refusal.
fn to_jax(value: &PsObject, what: &str) -> PsResult<JaxArray> {
    if value.is_null() {
        return Err(arg_err(format!("{what} is $null")).terminating());
    }
    let type_name = value.type_name()?;
    match type_name.as_str() {
        "System.Boolean" => return Ok(JaxArray::from_number(bool::from_ps(value)?)),
        "System.Boolean[]" => return Ok(JaxArray::from_slice(&Vec::<bool>::from_ps(value)?)),
        _ => {}
    }
    if let Some((dtype, count, bytes)) = numbers_into(value, &type_name, &ToJax)? {
        let one_dimension = [count];
        let shape = if is_array(&type_name) { &one_dimension[..] } else { &[] };
        return shaped(dtype, shape, bytes, what);
    }
    if type_name.ends_with(",]") {
        return several_dimensions(value, &type_name, what);
    }
    if !is_array(&type_name) {
        return Err(arg_err(format!(
            "{what} is a {type_name}, and a JAX function takes a number or an array of numbers"
        ))
        .terminating());
    }
    let values = Vec::<PsObject>::from_ps(value)?;
    let of_arrays = match values.first() {
        Some(first) if !first.is_null() => is_array(&first.type_name()?),
        _ => false,
    };
    if of_arrays {
        return rows(&values, what);
    }
    let numbers = converted_doubles(value)
        .map_err(|refusal| arg_err(format!("{what}: {}", refusal.message)).terminating())?;
    Ok(JaxArray::from_slice(&numbers))
}

fn shaped(dtype: &str, shape: &[usize], bytes: Vec<u8>, what: &str) -> PsResult<JaxArray> {
    JaxArray::from_bytes(dtype, shape, bytes)
        .map_err(|e| arg_err(format!("{what}: {e}")).terminating())
}

/// Copies the bytes of one array of numbers over those of another. The two can
/// have different dimensions.
fn copy_bytes(from: &PsObject, to: &PsObject) -> PsResult<()> {
    let buffer = PsType::from_name("System.Buffer");
    let bytes = buffer.call_static("ByteLength", std::slice::from_ref(from))?;
    let start = 0_i32.into_ps()?;
    buffer.call_static("BlockCopy", &[from.clone(), start.clone(), to.clone(), start, bytes])?;
    Ok(())
}

/// An array with several dimensions, such as a `float[,]`.
fn several_dimensions(value: &PsObject, type_name: &str, what: &str) -> PsResult<JaxArray> {
    let dimensions = type_name.matches(',').count() + 1;
    let mut shape = Vec::with_capacity(dimensions);
    for dimension in 0..dimensions as i32 {
        shape.push(usize::from_ps(&value.call("GetLength", &[dimension.into_ps()?])?)?);
    }
    let element = value.call("GetType", &[])?.call("GetElementType", &[])?;
    let length = property(value, "Length")?;
    let flat = PsType::from_name("System.Array").call_static("CreateInstance", &[element, length])?;
    copy_bytes(value, &flat).map_err(|refusal| {
        arg_err(format!("{what} is a {type_name}, which has no numbers JAX can take: {}", refusal.message))
            .terminating()
    })?;
    let flat = to_jax(&flat, what)?;
    shaped(flat.dtype(), &shape, flat.as_bytes().to_vec(), what)
}

/// An array of arrays, such as `(1, 2), (3, 4)`, as one array with a dimension
/// more. The arrays have the same shape and one type of numbers.
fn rows(values: &[PsObject], what: &str) -> PsResult<JaxArray> {
    let mut first: Option<JaxArray> = None;
    let mut bytes = Vec::new();
    for (position, value) in values.iter().enumerate() {
        let what = format!("{what}[{position}]");
        let row = to_jax(value, &what)?;
        bytes.extend_from_slice(row.as_bytes());
        match &first {
            None => first = Some(row),
            Some(first) if first.shape() == row.shape() && first.dtype() == row.dtype() => {}
            Some(first) => {
                return Err(arg_err(format!(
                    "{what} has the shape {:?} and {} numbers, and the first array has the shape {:?} and \
                     {} numbers",
                    row.shape(),
                    row.dtype(),
                    first.shape(),
                    first.dtype()
                ))
                .terminating());
            }
        }
    }
    let Some(first) = first else {
        return Err(arg_err(format!("{what} is an array without values")).terminating());
    };
    let shape: Vec<usize> = std::iter::once(values.len()).chain(first.shape().iter().copied()).collect();
    shaped(first.dtype(), &shape, bytes, what)
}

/// A result as PowerShell has it: a number, an array, or an array with several
/// dimensions.
fn from_jax(array: &JaxArray) -> PsResult<PsObject> {
    macro_rules! numbers {
        ($number:ty) => {{
            let numbers = array
                .to_vec::<$number>()
                .map_err(|e| refused("reading what a JAX function returned", &e))?;
            match array.shape() {
                [] => numbers[0].into_ps(),
                [_] => PsArray(numbers).into_ps(),
                shape => with_dimensions(&PsArray(numbers).into_ps()?, shape),
            }
        }};
    }
    match array.dtype() {
        "bool" => numbers!(bool),
        "int8" => numbers!(i8),
        "uint8" => numbers!(u8),
        "int16" => numbers!(i16),
        "uint16" => numbers!(u16),
        "int32" => numbers!(i32),
        "uint32" => numbers!(u32),
        "int64" => numbers!(i64),
        "uint64" => numbers!(u64),
        "float32" => numbers!(f32),
        "float64" => numbers!(f64),
        other => Err(PsError::new(
            ErrorCategory::InvalidType,
            "FlynnelJax",
            format!(
                "the JAX function returned {other} numbers, which have no type in PowerShell. Return them as \
                 another type, for example with .astype(jnp.float32)"
            ),
        )
        .terminating()),
    }
}

/// A copy of `flat`, an array with one dimension, that has the dimensions
/// `shape`.
fn with_dimensions(flat: &PsObject, shape: &[usize]) -> PsResult<PsObject> {
    let element = flat.call("GetType", &[])?.call("GetElementType", &[])?;
    let lengths: Vec<i32> = shape.iter().map(|&length| length as i32).collect();
    let lengths = PsArray(lengths).into_ps()?;
    let table = PsType::from_name("System.Array").call_static("CreateInstance", &[element, lengths])?;
    copy_bytes(flat, &table)?;
    Ok(table)
}

// ---------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------

/// A Python function that JAX compiles when it is called.
#[psclass(name = "Flynnel.JaxKernel", mode = proxy)]
pub struct JaxKernel {
    /// The function's name in its source.
    pub name: String,
    #[psfield(skip)]
    handle: KernelHandle,
    #[psfield(skip)]
    backend: Arc<TpuJaxBackend>,
}

/// Registers a Python function with JAX and returns it as a kernel.
///
/// The source is Python that defines a function with the name -Name. It can use
/// `jax` and `jnp`, which is jax.numpy, without importing them. The function's
/// first parameter is the -Count of a call, and the others are its -Arguments.
///
/// JAX compiles the function on its first call, and again for another count and
/// for arguments of another shape or type.
///
/// # Examples
///
/// `$scale = New-FlynnelJaxKernel -Backend $jax -Name scale -Source 'def scale(count, numbers, factor): return numbers * factor'`
///
/// `$scale = $jax | New-FlynnelJaxKernel -Name scale -Path scale.py`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelJaxKernel",
    alias = "New-FlyJaxKernel",
    default_parameter_set = "Source",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.JaxKernel"]
)]
#[derive(Default)]
pub struct NewFlynnelJaxKernel {
    /// The backend to register the function with.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<JaxBackend>,
    /// The function's name in the source.
    #[param(mandatory, position = 1)]
    pub name: String,
    /// The Python source.
    #[param(mandatory, position = 2, set = "Source")]
    pub source: String,
    /// The file of the Python source.
    #[param(mandatory, set = "Path")]
    pub path: FilePath,
}

impl Cmdlet for NewFlynnelJaxKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let backend = self.backend.with(|b| Arc::clone(&b.backend))?;
        let source = if self.source.is_empty() {
            self.path.read()?
        } else {
            self.source.clone().into_bytes()
        };
        let name = self.name.clone();
        if !ps.should_process(&format!("the Python function {name}"), "register it with JAX")? {
            return Ok(());
        }
        let handle = backend
            .register_kernel(&name, &source)
            .map_err(|e| refused(&format!("registering the Python function {name}"), &e))?;
        ps.write(JaxKernel { name, handle, backend })
    }
}

/// Calls a JAX function and writes each array or number that it returns.
///
/// Each of the -Arguments is a number or an array of numbers. An array can have
/// several dimensions, such as a [float[,]] or arrays of the same length in an
/// array. A result with several dimensions is written in the same way, so
/// $result[1, 2] is the third number of its second row.
///
/// JAX uses 32-bit numbers by default. A [double[]] is refused then: cast it to
/// [float[]], or turn 64-bit numbers on with
/// jax.config.update("jax_enable_x64", True) at the start of the source. One
/// [double] number takes the type of the array that the function combines it
/// with.
///
/// # Examples
///
/// `$scaled = Invoke-FlynnelJaxKernel -Kernel $scale -Arguments ([float[]](1, 2, 3)), 2.5`
///
/// `$zeros = Invoke-FlynnelJaxKernel -Kernel $zeros -Count 100`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelJaxKernel",
    alias = "Invoke-FlyJaxKernel",
    output = ["System.Array", "System.ValueType"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelJaxKernel {
    /// The function to call.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub kernel: PsProxy<JaxKernel>,
    /// The function's arguments after the count, in order.
    #[param(position = 1)]
    pub arguments: Vec<PsObject>,
    /// The number the function receives as its first parameter, which it can use
    /// as the length of an array. Zero when unset.
    #[param]
    pub count: u32,
}

impl Cmdlet for InvokeFlynnelJaxKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelJaxKernel {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelJaxKernel {
    /// Calls the function and writes what it returns to `out`: the pipeline, or
    /// the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (name, handle, backend) =
            self.kernel.with(|k| (k.name.clone(), k.handle, Arc::clone(&k.backend)))?;
        let arguments = self
            .arguments
            .iter()
            .enumerate()
            .map(|(position, value)| to_jax(value, &format!("-Arguments[{position}]")))
            .collect::<PsResult<Vec<_>>>()?;
        let results = backend
            .call(handle, self.count, &arguments)
            .map_err(|e| refused(&format!("calling the JAX function {name}"), &e))?;
        for result in &results {
            out.write_object(&from_jax(result)?)?;
        }
        Ok(())
    }
}
