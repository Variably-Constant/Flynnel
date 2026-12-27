//! WebAssembly functions a script calls: the backend that compiles modules,
//! kernels, and copies of a module with a memory of their own.
//!
//! # What holds what
//!
//! A kernel holds the backend that compiled it, so the compiled modules of a
//! backend are freed once its object and every kernel of it are disposed or
//! collected. A copy of a module holds only its own memory.
//!
//! # Numbers
//!
//! A WebAssembly function states the types of its parameters, so a number of
//! any type becomes a number of its parameter's type. One that does not fit
//! is refused before the function runs.

use std::sync::Arc;

use pwrs::object::property;
use pwrs::prelude::*;

use flynnel::backend::registry::{backend_by_id, register_backend, unregister_backend};
use flynnel::backend::wasm::{
    BACKGROUND_STOPPED, WasmArray, WasmBackend as Backend, WasmInstance as Instance, WasmSignature,
    WasmType as Type, WasmValue,
};
use flynnel::backend::{BackendError, BackendRef, DispatchBackend, KernelArg, KernelHandle};

use crate::backends::opened;
use crate::host::arg_err;
use crate::kernels::{background_stopped_err, kernel_plan, say_plan};
use crate::numbers::{
    FromNumbers, NetNumber, NumberType, bytes_of, is_array, numbers_into, write_numbers,
};
use crate::paths::FilePath;
use crate::plan::Plan;

/// A backend's refusal as a terminating error, saying what was being done.
fn refused(doing: &str, e: &BackendError) -> PsError {
    crate::backends::refused("FlynnelWasm", doing, e)
}

// ---------------------------------------------------------------------
// The backend
// ---------------------------------------------------------------------

/// WebAssembly in this process, which compiles modules and runs their
/// functions.
#[psclass(name = "Flynnel.WasmBackend", mode = proxy)]
pub struct WasmBackend {
    /// The id it registers under.
    pub device_id: u32,
    /// How many threads can run its functions at the same time.
    pub max_threads_in_flight: u32,
    #[psfield(skip)]
    backend: Arc<Backend>,
    #[psfield(skip)]
    as_dispatch: BackendRef,
}

/// The state of a `Flynnel.WasmBackend`.
#[psmethods]
impl WasmBackend {
    /// Whether this is the backend registered under its id now.
    pub fn registered(&self) -> PsResult<bool> {
        Ok(backend_by_id(&self.as_dispatch.id())
            .is_some_and(|held| Arc::ptr_eq(&held, &self.as_dispatch)))
    }
}

impl Drop for WasmBackend {
    fn drop(&mut self) {
        unregister_backend(&self.as_dispatch);
    }
}

/// Starts WebAssembly in this process and returns the object that compiles
/// modules.
///
/// A WebAssembly module is a file with the extension .wasm, which the compilers
/// of many languages can make. Its functions run inside this process, and they
/// can read and write only the memory of their own module.
///
/// The compiled modules stay in memory while this object, or any kernel made
/// with it, is in use. Dispose them, or let them be collected, and the memory is
/// freed.
///
/// # Examples
///
/// `$wasm = New-FlynnelWasmBackend`
///
/// `$steps = New-FlynnelWasmBackend | New-FlynnelWasmKernel -Name steps -Path steps.wasm`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWasmBackend",
    alias = "New-FlyWasmBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WasmBackend"]
)]
#[derive(Default)]
pub struct NewFlynnelWasmBackend {
    /// The id it goes by in the process's backend registry. Zero when unset.
    #[param(position = 0)]
    pub device_id: u32,
}

impl Cmdlet for NewFlynnelWasmBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let device_id = self.device_id;
        if !ps.should_process(&format!("WebAssembly backend {device_id}"), "start it in this process")? {
            return Ok(());
        }
        let backend =
            opened("FlynnelWasm", &format!("starting WebAssembly backend {device_id}"), || {
                Backend::with_device(device_id)
            })?;
        let backend = Arc::new(backend);
        ps.write(WasmBackend {
            device_id,
            max_threads_in_flight: backend.capabilities().max_threads_in_flight,
            as_dispatch: backend.clone(),
            backend,
        })
    }
}

/// Puts a WebAssembly backend in the process's backend registry under its id,
/// replacing any backend registered there, so an accelerator operation can bind
/// a kernel on it.
///
/// The registration lasts until Unregister-FlynnelWasmBackend or until the
/// object is disposed or collected.
///
/// # Examples
///
/// `Register-FlynnelWasmBackend -Backend $wasm`
///
/// `$wasm = New-FlynnelWasmBackend | Register-FlynnelWasmBackend -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Register",
    noun = "FlynnelWasmBackend",
    alias = "Register-FlyWasmBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WasmBackend"]
)]
#[derive(Default)]
pub struct RegisterFlynnelWasmBackend {
    /// The backend to register.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<WasmBackend>,
    /// Write the backend after registering it.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for RegisterFlynnelWasmBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) =
            self.backend.with(|b| (b.device_id, Arc::clone(&b.as_dispatch)))?;
        if !ps.should_process(
            &format!("WebAssembly backend {device_id}"),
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

/// Takes a WebAssembly backend out of the process's backend registry, if it is
/// still the backend registered under its id. A warning says when it was not,
/// and nothing changes then.
///
/// # Examples
///
/// `Unregister-FlynnelWasmBackend -Backend $wasm`
///
/// `$wasm | Unregister-FlynnelWasmBackend -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Unregister",
    noun = "FlynnelWasmBackend",
    alias = "Unregister-FlyWasmBackend",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WasmBackend"]
)]
#[derive(Default)]
pub struct UnregisterFlynnelWasmBackend {
    /// The backend to take out.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<WasmBackend>,
    /// Write the backend afterward.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for UnregisterFlynnelWasmBackend {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) =
            self.backend.with(|b| (b.device_id, Arc::clone(&b.as_dispatch)))?;
        if !ps.should_process(
            &format!("WebAssembly backend {device_id}"),
            "take it out of the process's backend registry",
        )? {
            return Ok(());
        }
        if !unregister_backend(&backend) {
            pwrs::warning!(
                ps,
                "WebAssembly backend {device_id} is not the backend registered under its id, so nothing changed"
            )?;
        }
        if self.pass_thru {
            ps.write(self.backend.object().clone())?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------

/// One of WebAssembly's four types of numbers.
#[psenum(name = "Flynnel.WasmType")]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum WasmType {
    /// An integer of 32 bits, signed or unsigned.
    #[default]
    I32,
    /// An integer of 64 bits, signed or unsigned.
    I64,
    /// A floating-point number of 32 bits.
    F32,
    /// A floating-point number of 64 bits.
    F64,
}

impl From<&Type> for WasmType {
    fn from(ty: &Type) -> Self {
        match ty {
            Type::I32 => WasmType::I32,
            Type::I64 => WasmType::I64,
            Type::F32 => WasmType::F32,
            Type::F64 => WasmType::F64,
        }
    }
}

/// Numbers of the type that a parameter takes.
struct OfType(Type);

impl FromNumbers for OfType {
    type Made = Result<WasmArray, BackendError>;

    fn made<T: NetNumber>(&self, numbers: &[T]) -> Self::Made {
        WasmArray::from_numbers(self.0, numbers)
    }
}

/// The reason of a refusal alone, without the words the crate puts before it.
fn reason(e: BackendError) -> String {
    match e {
        BackendError::Launch(why) | BackendError::Memory(why) | BackendError::KernelCompile(why) => {
            why
        }
        BackendError::NotSupported | BackendError::DeviceUnavailable(_) => e.to_string(),
    }
}

/// The numbers of `value` as numbers of the type that a parameter takes.
/// `what` names the value in a refusal.
fn numbers_for(parameter: Type, value: &PsObject, what: &str) -> PsResult<WasmArray> {
    if value.is_null() {
        return Err(arg_err(format!("{what} is $null")).terminating());
    }
    let type_name = value.type_name()?;
    let made = match numbers_into(value, &type_name, &OfType(parameter))? {
        Some(made) => made,
        None if is_array(&type_name) => return each_alone(parameter, value, what),
        None => from_text(parameter, value)
            .map_err(|refusal| arg_err(format!("{what}: {}", refusal.message)).terminating())?,
    };
    made.map_err(|e| arg_err(format!("{what}: {}", reason(e))).terminating())
}

/// The numbers of an array whose values are of several types, or of a type
/// that is not a number, each converted alone.
fn each_alone(parameter: Type, array: &PsObject, what: &str) -> PsResult<WasmArray> {
    let values = Vec::<PsObject>::from_ps(array)?;
    macro_rules! gathered {
        ($type:ident) => {{
            let mut all = Vec::with_capacity(values.len());
            for (position, value) in values.iter().enumerate() {
                let what = format!("{what}[{position}]");
                if !value.is_null() && is_array(&value.type_name()?) {
                    return Err(arg_err(format!("{what} is an array inside an array")).terminating());
                }
                match numbers_for(parameter, value, &what)? {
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

/// A value that is not a number, such as text or a decimal, as a number.
///
/// PowerShell passes a negative number as text when it directly follows a
/// parameter's name, as in `-Arguments -9`. A whole number is read from the
/// text, because a double cannot hold every one of them.
fn from_text(
    parameter: Type,
    value: &PsObject,
) -> PsResult<Result<WasmArray, BackendError>> {
    let text = String::from_ps(value)?;
    let text = text.trim();
    Ok(match (text.parse::<i64>(), text.parse::<u64>()) {
        (Ok(whole), _) => WasmArray::from_numbers(parameter, &[whole]),
        (_, Ok(whole)) => WasmArray::from_numbers(parameter, &[whole]),
        _ => match f64::from_ps(value) {
            Ok(number) => WasmArray::from_numbers(parameter, &[number]),
            Err(refusal) => {
                return Err(arg_err(format!("'{text}' is not a number: {}", refusal.message)));
            }
        },
    })
}

/// The values of -Arguments, each after the words that name it in a refusal.
fn named(arguments: &[PsObject]) -> impl Iterator<Item = (String, &PsObject)> {
    let name = |(position, value)| (format!("-Arguments[{position}]"), value);
    arguments.iter().enumerate().map(name)
}

/// One number of a call as a number of its parameter's type. `what` names the
/// value in a refusal, and `arrays` is the way to pass an array.
fn one_number(parameter: Type, value: &PsObject, what: &str, arrays: &str) -> PsResult<WasmArray> {
    if !value.is_null() && is_array(&value.type_name()?) {
        return Err(arg_err(format!("{what} is an array, and it takes one number. {arrays}"))
            .terminating());
    }
    numbers_for(parameter, value, what)
}

/// Refuses a call with more or fewer arguments than the function `name` has
/// parameters. `arrays` is the way to pass an array.
fn check_count(name: &str, signature: &WasmSignature, given: usize, arrays: &str) -> PsResult<()> {
    let takes = signature.parameters.len();
    if given == takes {
        return Ok(());
    }
    let plural = if takes == 1 { "" } else { "s" };
    let hint = if given > takes { arrays } else { "" };
    let refusal =
        format!("the function {name} takes {takes} argument{plural}, and was given {given}. {hint}");
    Err(arg_err(refusal.trim_end()).terminating())
}

/// The arguments of one call of the function `name`. Each value comes after
/// the words that name it in a refusal.
fn call_arguments(
    name: &str,
    signature: &WasmSignature,
    values: &[(String, &PsObject)],
    arrays: &str,
) -> PsResult<Vec<KernelArg<'static>>> {
    check_count(name, signature, values.len(), arrays)?;
    signature
        .parameters
        .iter()
        .zip(values)
        .map(|(&parameter, (what, value))| {
            Ok(match one_number(parameter, value, what, arrays)? {
                WasmArray::I32(number) => KernelArg::I32(number[0]),
                WasmArray::I64(number) => KernelArg::I64(number[0]),
                WasmArray::F32(number) => KernelArg::F32(number[0]),
                WasmArray::F64(number) => KernelArg::F64(number[0]),
            })
        })
        .collect()
}

/// Writes what one call returned, each number as its own object.
fn write_values(out: &impl Streams, values: Vec<WasmValue>, unsigned: bool) -> PsResult<()> {
    for value in values {
        match value {
            WasmValue::I32(number) if unsigned => out.write(number as u32)?,
            WasmValue::I32(number) => out.write(number)?,
            WasmValue::I64(number) if unsigned => out.write(number as u64)?,
            WasmValue::I64(number) => out.write(number)?,
            WasmValue::F32(number) => out.write(number)?,
            WasmValue::F64(number) => out.write(number)?,
        }
    }
    Ok(())
}

/// Writes the results of many calls as one array.
fn write_array(out: &impl Streams, numbers: WasmArray, unsigned: bool) -> PsResult<()> {
    match numbers {
        WasmArray::I32(numbers) if unsigned => {
            out.write(PsArray(numbers.into_iter().map(|number| number as u32).collect()))
        }
        WasmArray::I32(numbers) => out.write(PsArray(numbers)),
        WasmArray::I64(numbers) if unsigned => {
            out.write(PsArray(numbers.into_iter().map(|number| number as u64).collect()))
        }
        WasmArray::I64(numbers) => out.write(PsArray(numbers)),
        WasmArray::F32(numbers) => out.write(PsArray(numbers)),
        WasmArray::F64(numbers) => out.write(PsArray(numbers)),
    }
}

// ---------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------

/// A function of a WebAssembly module, compiled and ready to call.
#[psclass(name = "Flynnel.WasmKernel", mode = proxy)]
pub struct WasmKernel {
    /// The name that the module exports the function under.
    pub name: String,
    /// The type of each parameter, in order.
    pub parameters: Vec<WasmType>,
    /// The type of each number that the function returns, in order.
    pub results: Vec<WasmType>,
    #[psfield(skip)]
    signature: WasmSignature,
    #[psfield(skip)]
    handle: KernelHandle,
    #[psfield(skip)]
    backend: Arc<Backend>,
}

/// Compiles a WebAssembly module and returns one of its functions as a kernel.
///
/// -Name is the name that the module exports the function under. The module is a
/// file, given with -Path, or its bytes, given with -Module. The object shows
/// the type of each parameter and of each number that the function returns.
///
/// A module that needs functions of its host is refused. So is a function that
/// takes or returns something other than integers and floating-point numbers of
/// 32 or 64 bits.
///
/// # Examples
///
/// `$steps = New-FlynnelWasmKernel -Backend $wasm -Name steps -Path steps.wasm`
///
/// `$steps = $wasm | New-FlynnelWasmKernel -Name steps -Module $bytes`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWasmKernel",
    alias = "New-FlyWasmKernel",
    default_parameter_set = "Path",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WasmKernel"]
)]
#[derive(Default)]
pub struct NewFlynnelWasmKernel {
    /// The backend to compile the module with.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub backend: PsProxy<WasmBackend>,
    /// The name that the module exports the function under.
    #[param(mandatory, position = 1)]
    pub name: String,
    /// The module's file.
    #[param(mandatory, position = 2, set = "Path")]
    pub path: FilePath,
    /// The module's bytes.
    #[param(mandatory, set = "Module")]
    pub module: PsObject,
}

impl Cmdlet for NewFlynnelWasmKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let backend = self.backend.with(|b| Arc::clone(&b.backend))?;
        let module = if self.module.is_null() {
            self.path.read()?
        } else {
            bytes_of(&self.module, "-Module")?
        };
        let name = self.name.clone();
        if !ps.should_process(&format!("the WebAssembly function {name}"), "compile its module")? {
            return Ok(());
        }
        let refused = |e| refused(&format!("compiling the WebAssembly function {name}"), &e);
        let handle = backend.register_kernel(&name, &module).map_err(refused)?;
        let signature = backend.signature(handle).map_err(refused)?;
        ps.write(WasmKernel {
            name: name.clone(),
            parameters: signature.parameters.iter().map(WasmType::from).collect(),
            results: signature.results.iter().map(WasmType::from).collect(),
            signature,
            handle,
            backend,
        })
    }
}

/// How a refusal says to pass an array to a kernel.
const EACH: &str =
    "To call a function once for each number of an array, give the array to -InputObject";

/// Calls a WebAssembly function and writes what it returns.
///
/// -Arguments calls it once, with one number for each parameter, and writes each
/// number that the function returns.
///
/// -InputObject calls it once for each number of an array, on Flynnel's workers,
/// and writes the results as one array in the same order. The array gives the
/// first parameter, and -Arguments gives the others, which are the same in every
/// call.
///
/// A list of arrays, such as $a, $b, gives the first parameters in order. The
/// first call takes the first number of each array. The arrays have the same
/// length, and a single number in the list is the same in every call.
///
/// The calls with -InputObject run on several copies of the module, so the
/// function must not use what an earlier call left in the module's memory.
///
/// # Examples
///
/// `Invoke-FlynnelWasmKernel -Kernel $steps -Arguments 27`
///
/// `$counts = Invoke-FlynnelWasmKernel -Kernel $steps -InputObject (1..100000)`
///
/// `$sums = Invoke-FlynnelWasmKernel -Kernel $add -InputObject $left, $right`
///
/// `$sums = Invoke-FlynnelWasmKernel -Kernel $add -InputObject $left -Arguments 10`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelWasmKernel",
    alias = "Invoke-FlyWasmKernel",
    default_parameter_set = "Once",
    output = ["System.Int32", "System.Int64", "System.Single", "System.Double"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct InvokeFlynnelWasmKernel {
    /// The function to call.
    #[param(mandatory, position = 0)]
    pub kernel: PsProxy<WasmKernel>,
    /// The number for each parameter, in order. With -InputObject, the numbers
    /// for the parameters that it does not give.
    #[param(position = 1)]
    pub arguments: Vec<PsObject>,
    /// An array with one number for each call, or a list of such arrays, one
    /// for each of the first parameters.
    #[param(mandatory, value_from_pipeline, set = "Each")]
    pub input_object: PsObject,
    /// Return integers as unsigned. WebAssembly has one type for signed and
    /// unsigned integers, and without this switch they are signed.
    #[param]
    pub unsigned: bool,
    /// The plan to run the calls under. A time that it states for each item is
    /// the time of one call.
    #[param(set = "Each")]
    pub plan: Option<Plan>,
}

impl Cmdlet for InvokeFlynnelWasmKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelWasmKernel {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelWasmKernel {
    /// Calls the function once, or once for each number, and writes the results
    /// to `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (name, signature, handle, backend) = self.kernel.with(|k| {
            (k.name.clone(), k.signature.clone(), k.handle, Arc::clone(&k.backend))
        })?;
        let refused = |e| refused(&format!("calling the WebAssembly function {name}"), &e);
        let input = &self.input_object;
        if input.is_null() || !is_array(&input.type_name()?) {
            let first = (!input.is_null()).then(|| ("-InputObject".to_owned(), input));
            let values: Vec<_> = first.into_iter().chain(named(&self.arguments)).collect();
            let arguments = call_arguments(&name, &signature, &values, EACH)?;
            let values = backend.call(handle, &arguments).map_err(refused)?;
            return write_values(out, values, self.unsigned);
        }
        let changing = arrays_of(input, signature.parameters.len())?;
        check_count(&name, &signature, changing.len() + self.arguments.len(), "")?;
        let (first, rest) = signature.parameters.split_at(changing.len());
        let mut arrays = Vec::with_capacity(signature.parameters.len());
        for (position, (&parameter, array)) in first.iter().zip(&changing).enumerate() {
            let what = match changing.len() {
                1 => "-InputObject".to_owned(),
                _ => format!("-InputObject[{position}]"),
            };
            arrays.push(numbers_for(parameter, array, &what)?);
        }
        for (&parameter, (what, number)) in rest.iter().zip(named(&self.arguments)) {
            arrays.push(one_number(parameter, number, &what, "Give the arrays to -InputObject")?);
        }
        let lengths = || arrays.iter().map(WasmArray::len);
        let calls = if lengths().any(|length| length == 0) { 0 } else { lengths().fold(0, usize::max) };
        let plan = kernel_plan(self.plan.as_ref(), calls)?;
        say_plan(out, &plan, calls, "Invoke-FlynnelWasmKernel")?;
        let results = crate::scope::run(|| {
            backend.call_arrays(&plan, handle, &arrays).map_err(|e| match &e {
                BackendError::Launch(why) if why == BACKGROUND_STOPPED => background_stopped_err(),
                _ => refused(e),
            })
        })?;
        write_array(out, results, self.unsigned)
    }
}

/// The arrays of `input`: the values of an untyped array that has an array
/// among its first `parameters` values, or `input` itself.
fn arrays_of(input: &PsObject, parameters: usize) -> PsResult<Vec<PsObject>> {
    if input.type_name()? == "System.Object[]" {
        let length = usize::from_ps(&property(input, "Length")?)?;
        for position in 0..length.min(parameters.max(1)) {
            let value = input.call("GetValue", &[(position as i32).into_ps()?])?;
            if !value.is_null() && is_array(&value.type_name()?) {
                return Vec::from_ps(input);
            }
        }
    }
    Ok(vec![input.clone()])
}

// ---------------------------------------------------------------------
// Copies with a memory of their own
// ---------------------------------------------------------------------

/// A copy of a WebAssembly module with a memory of its own.
#[psclass(name = "Flynnel.WasmInstance", mode = proxy)]
pub struct WasmInstance {
    /// The function of the kernel that it was made from.
    pub kernel: String,
    #[psfield(skip)]
    instance: Instance,
}

/// The state of a `Flynnel.WasmInstance`.
#[psmethods]
impl WasmInstance {
    /// The size of the module's memory in bytes now, 0 for a module that
    /// exports none. A function can make the memory larger.
    pub fn memory_bytes(&self) -> PsResult<u64> {
        Ok(self.instance.memory_bytes() as u64)
    }
}

/// Makes a copy of a kernel's module with a memory of its own.
///
/// Use a copy for a function that takes an array, because an array is passed
/// through the module's memory. Write-FlynnelWasmInstance copies the array in,
/// Invoke-FlynnelWasmInstance calls the function with the array's position and
/// length, and Read-FlynnelWasmInstance copies the results out. The module is
/// not compiled again.
///
/// # Examples
///
/// `$copy = New-FlynnelWasmInstance -Kernel $scale`
///
/// `$copy = $wasm | New-FlynnelWasmKernel -Name scale -Path scale.wasm | New-FlynnelWasmInstance`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWasmInstance",
    alias = "New-FlyWasmInstance",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WasmInstance"]
)]
#[derive(Default)]
pub struct NewFlynnelWasmInstance {
    /// The kernel whose module to copy.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub kernel: PsProxy<WasmKernel>,
}

impl Cmdlet for NewFlynnelWasmInstance {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (kernel, handle, backend) =
            self.kernel.with(|k| (k.name.clone(), k.handle, Arc::clone(&k.backend)))?;
        if !ps.should_process(&format!("the module of the WebAssembly function {kernel}"), "copy it")? {
            return Ok(());
        }
        let instance = backend.instance(handle).map_err(|e| {
            refused(&format!("copying the module of the WebAssembly function {kernel}"), &e)
        })?;
        ps.write(WasmInstance { kernel, instance })
    }
}

/// Calls a function of a module's copy and writes each number that it returns.
///
/// The function uses the copy's own memory, so it reads what
/// Write-FlynnelWasmInstance wrote there and what earlier calls left.
///
/// # Examples
///
/// `Invoke-FlynnelWasmInstance -Instance $copy -Arguments 0, 1000, 2.5`
///
/// `Invoke-FlynnelWasmInstance -Instance $copy -Name total -Arguments 0, 1000`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelWasmInstance",
    alias = "Invoke-FlyWasmInstance",
    output = ["System.Int32", "System.Int64", "System.Single", "System.Double"]
)]
#[derive(Default)]
pub struct InvokeFlynnelWasmInstance {
    /// The copy to call the function in.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub instance: PsProxy<WasmInstance>,
    /// The number for each parameter, in order.
    #[param(position = 1)]
    pub arguments: Vec<PsObject>,
    /// The function to call, by the name that the module exports it under. The
    /// function of the copy's kernel when unset.
    #[param]
    pub name: Option<String>,
    /// Return integers as unsigned. WebAssembly has one type for signed and
    /// unsigned integers, and without this switch they are signed.
    #[param]
    pub unsigned: bool,
}

impl Cmdlet for InvokeFlynnelWasmInstance {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let name = match &self.name {
            Some(name) => name.clone(),
            None => self.instance.with(|copy| copy.kernel.clone())?,
        };
        let refused = |e| refused(&format!("calling the WebAssembly function {name}"), &e);
        let signature =
            self.instance.with_mut(|copy| copy.instance.signature(&name))?.map_err(refused)?;
        let arrays = "Write-FlynnelWasmInstance copies an array into the module's memory";
        let given: Vec<_> = named(&self.arguments).collect();
        let arguments = call_arguments(&name, &signature, &given, arrays)?;
        let values =
            self.instance.with_mut(|copy| copy.instance.call(&name, &arguments))?.map_err(refused)?;
        write_values(ps, values, self.unsigned)
    }
}

/// Copies numbers into the memory of a module's copy.
///
/// -Data takes an array of numbers of one type, such as [int[]] or [double[]].
/// Its bytes are copied as they are. An untyped array, such as 1..10, is
/// refused: cast it to the type that the function reads. The numbers have to fit
/// into the memory.
///
/// # Examples
///
/// `Write-FlynnelWasmInstance -Instance $copy -Data ([double[]] (1.5, 2.5, 3.5))`
///
/// `Write-FlynnelWasmInstance -Instance $copy -Data $numbers -Offset 4096`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Write",
    noun = "FlynnelWasmInstance",
    alias = "Write-FlyWasmInstance",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct WriteFlynnelWasmInstance {
    /// The copy whose memory to write into.
    #[param(mandatory, position = 0)]
    pub instance: PsProxy<WasmInstance>,
    /// The array of numbers to write.
    #[param(mandatory, position = 1)]
    pub data: PsObject,
    /// The byte in the memory to start at. Zero when unset.
    #[param]
    pub offset: u64,
}

impl Cmdlet for WriteFlynnelWasmInstance {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let kernel = self.instance.with(|copy| copy.kernel.clone())?;
        let data = bytes_of(&self.data, "-Data")?;
        let (offset, len) = (self.offset, data.len());
        if !ps.should_process(
            &format!("the memory of a copy of the module of {kernel}"),
            &format!("overwrite {len} bytes of it at offset {offset}"),
        )? {
            return Ok(());
        }
        self.instance
            .with_mut(|copy| copy.instance.write(offset as usize, &data))?
            .map_err(|e| refused(&format!("writing to the memory of the module of {kernel}"), &e))
    }
}

/// Copies numbers out of the memory of a module's copy, and writes them as one
/// array.
///
/// -As names the type of the numbers. Without it the array is a byte[].
///
/// # Examples
///
/// `$results = Read-FlynnelWasmInstance -Instance $copy -As Double -Length 8000`
///
/// `$copy | Read-FlynnelWasmInstance -Offset 4096 -Length 16`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Read",
    noun = "FlynnelWasmInstance",
    alias = "Read-FlyWasmInstance",
    output = ["System.Byte[]"]
)]
#[derive(Default)]
pub struct ReadFlynnelWasmInstance {
    /// The copy whose memory to read.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub instance: PsProxy<WasmInstance>,
    /// The type of the numbers to return. Byte when unset.
    #[param(position = 1)]
    pub r#as: NumberType,
    /// The byte to start at. Zero when unset.
    #[param]
    pub offset: u64,
    /// How many bytes. The rest of the memory when unset.
    #[param]
    pub length: Option<u64>,
}

impl Cmdlet for ReadFlynnelWasmInstance {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (kernel, bytes) =
            self.instance.with(|copy| (copy.kernel.clone(), copy.instance.memory_bytes() as u64))?;
        let length = match self.length {
            Some(length) => length,
            None => bytes.saturating_sub(self.offset),
        };
        write_numbers(ps, self.r#as, length as usize, |out| {
            self.instance
                .with(|copy| copy.instance.read(self.offset as usize, out))?
                .map_err(|e| refused(&format!("reading the memory of the module of {kernel}"), &e))
        })
    }
}
