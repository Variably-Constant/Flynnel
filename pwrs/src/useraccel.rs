//! Accelerator operations a script registers: a script block as the CPU side,
//! kernels bound on any registered backend, and dispatches that the op's call
//! site routes to whichever side it has measured as faster.
//!
//! A dispatch runs the CPU side on the calling thread, so the script block runs
//! on the pipeline thread inside the dispatch. The script receives the count
//! and the -CpuArguments; the kernel receives the -Arguments.

use std::sync::Arc;

use pwrs::prelude::*;

use flynnel::backend::accel_op::{
    AccelOpId, bind_accel_kernel, bind_accel_kernel_handle, dispatch_accel, register_accel_op,
    unregister_accel_op,
};
use flynnel::backend::registry::backend_by_id;
use flynnel::backend::{Backend as CrateBackend, KernelArg};

use crate::backends::BackendKind;
use crate::host::arg_err;
use crate::hybrid::PlacementKind;

/// What a dispatch passes the CPU side, by its address in the dispatch's
/// arguments: the pipeline the script block runs on, the arguments it
/// receives, and the first error it raised.
struct ScriptCall<'a, 'p> {
    ps: &'a Pipeline<'p>,
    arguments: PsObject,
    failed: std::cell::Cell<Option<PsError>>,
}

/// A script's accelerator operation, registered while this object lives.
#[psclass(name = "Flynnel.UserAccelOp", mode = proxy)]
pub struct UserAccelOp {
    /// The name it registered under.
    pub name: String,
    /// Bytes each item moves across the bus, which the routing gate reads.
    pub bytes_per_item: u32,
    #[psfield(skip)]
    op: AccelOpId,
}

impl Drop for UserAccelOp {
    fn drop(&mut self) {
        unregister_accel_op(self.op);
    }
}

/// Registers an accelerator operation whose CPU side is a script block, and
/// returns it. The operation is unregistered when the object is disposed or
/// collected, or by Unregister-FlynnelAccelOp.
///
/// The script receives two arguments: the dispatch's count and the
/// -CpuArguments of Invoke-FlynnelUserAccelOp, as an array. A dispatch races a
/// cold size bucket, running the kernel and then the script, so the two must
/// leave the same result and tolerate running one after the other. What the
/// script writes to its output stream is dropped. A name another registered
/// operation already uses is refused.
///
/// # Examples
///
/// `$op = Register-FlynnelAccelOp -Name example.hash -BytesPerItem 4 -CpuScript { param($count, $arguments) ... }`
///
/// `$op = Register-FlynnelAccelOp example.copy 8 $cpu`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Register",
    noun = "FlynnelAccelOp",
    alias = "Register-FlyAccelOp",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.UserAccelOp"]
)]
#[derive(Default)]
pub struct RegisterFlynnelAccelOp {
    /// The name to register under.
    #[param(mandatory, position = 0)]
    pub name: String,
    /// Bytes each item moves across the bus, which the routing gate reads when
    /// it checks whether a transfer is worth making.
    #[param(mandatory, position = 1)]
    pub bytes_per_item: u32,
    /// The CPU side, run on the pipeline thread with the count and the CPU
    /// arguments.
    #[param(mandatory, position = 2)]
    pub cpu_script: PsScriptBlock,
}

impl Cmdlet for RegisterFlynnelAccelOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let name = self.name.clone();
        if flynnel::registered_accel_ops().iter().any(|op| op.name == name) {
            return Err(arg_err(format!("an accelerator operation named {name} is registered already"))
                .terminating());
        }
        if !ps.should_process(&format!("accelerator operation {name}"), "register it with a script as its CPU side")? {
            return Ok(());
        }
        let script = Arc::new(PsScriptBlock(self.cpu_script.0.clone()));
        let op = register_accel_op(&name, self.bytes_per_item, move |count: u32, args: &[KernelArg<'_>]| {
            let Some(KernelArg::U64(at)) = args.first() else {
                crate::notes::keep(
                    "[flynnel-pwrs] an accelerator operation with a script as its CPU side was dispatched \
                     outside Invoke-FlynnelUserAccelOp, so its script did not run",
                );
                return;
            };
            // SAFETY: Invoke-FlynnelUserAccelOp passes the address of a
            // ScriptCall that lives across the whole dispatch, which runs this
            // on the thread that made it.
            let call = unsafe { &*(*at as usize as *const ScriptCall<'_, '_>) };
            let ran = count.into_ps().and_then(|count| script.call(call.ps, &[count, call.arguments.clone()]));
            if let Err(error) = ran {
                let first = call.failed.take();
                call.failed.set(Some(match first {
                    Some(earlier) => earlier,
                    None => error,
                }));
            }
        });
        ps.write(UserAccelOp { name, bytes_per_item: self.bytes_per_item, op })
    }
}

/// Unregisters a script's accelerator operation now rather than when its
/// object goes. A dispatch already running keeps it until it returns.
///
/// # Examples
///
/// `Unregister-FlynnelAccelOp -Op $op`
///
/// `$op | Unregister-FlynnelAccelOp`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Unregister",
    noun = "FlynnelAccelOp",
    alias = "Unregister-FlyAccelOp",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct UnregisterFlynnelAccelOp {
    /// The operation.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub op: PsProxy<UserAccelOp>,
}

impl Cmdlet for UnregisterFlynnelAccelOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (name, op) = self.op.with(|o| (o.name.clone(), o.op))?;
        if !ps.should_process(&format!("accelerator operation {name}"), "unregister it")? {
            return Ok(());
        }
        if !unregister_accel_op(op) {
            pwrs::warning!(ps, "accelerator operation {name} was unregistered already")?;
        }
        Ok(())
    }
}

/// The id of the registered operation named `name`.
fn op_named(name: &str) -> PsResult<AccelOpId> {
    match flynnel::registered_accel_ops().into_iter().find(|op| op.name == name) {
        Some(found) => Ok(found.op),
        None => Err(PsError::new(
            ErrorCategory::ObjectNotFound,
            "FlynnelUnknownAccelOp",
            format!("no accelerator operation named {name} is registered; Get-FlynnelAccelOp lists them"),
        )
        .terminating()),
    }
}

/// Binds a kernel to an accelerator operation on one backend, replacing the
/// kernel it had there. A dispatch routes to it once the backend is
/// registered.
///
/// -Text or -Bytes is kernel source the backend compiles: PTX for Cuda, WGSL
/// or SPIR-V for Wgpu, the bytes of a module for Wasm, and Python for Tpu,
/// under -Entry. A dispatch drops what a WebAssembly or a Python function
/// returns, which Invoke-FlynnelWasmKernel and Invoke-FlynnelJaxKernel write
/// to the pipeline. -WgpuKernel binds a kernel already
/// compiled on a wgpu device, which has to be the backend registered under its
/// id. The kernel receives what the dispatch's -Arguments contain, as the
/// backend's dispatch_kernel_sync does. A binding names a kernel on the backend
/// registered at the time; after another backend is registered under that id,
/// bind again.
///
/// # Examples
///
/// `Set-FlynnelAccelKernel -Name example.hash -WgpuKernel $kernel`
///
/// `Set-FlynnelAccelKernel -Name example.hash -Kind Cuda -DeviceId 0 -Entry hash -Text $ptx`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelAccelKernel",
    alias = "Set-FlyAccelKernel",
    default_parameter_set = "Text",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct SetFlynnelAccelKernel {
    /// The operation's registered name.
    #[param(mandatory, position = 0, value_from_pipeline_by_property_name)]
    pub name: String,
    /// The kind of backend to compile the source on.
    #[param(mandatory, set = ["Text", "Bytes"])]
    pub kind: BackendKind,
    /// The backend's device id. Zero when unset.
    #[param(set = ["Text", "Bytes"])]
    pub device_id: u32,
    /// The kernel's entry point in the source.
    #[param(mandatory, set = ["Text", "Bytes"])]
    pub entry: String,
    /// The kernel's source as text.
    #[param(mandatory, set = "Text")]
    pub text: String,
    /// The kernel's source as bytes.
    #[param(mandatory, set = "Bytes")]
    pub bytes: Vec<u8>,
    /// A kernel compiled on a registered wgpu device.
    #[param(mandatory, set = "WgpuKernel")]
    pub wgpu_kernel: PsProxy<crate::wgpudev::WgpuKernel>,
}

impl Cmdlet for SetFlynnelAccelKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let op = op_named(&self.name)?;
        if self.wgpu_kernel.object().is_null() {
            let backend = self.kind.to_crate(self.device_id);
            let source = if self.bytes.is_empty() { self.text.as_bytes() } else { self.bytes.as_slice() };
            if !ps.should_process(&format!("accelerator operation {}", self.name), &format!("bind kernel {} on {backend:?}", self.entry))? {
                return Ok(());
            }
            return bind_accel_kernel(op, backend, &self.entry, source).map_err(|e| {
                PsError::new(
                    ErrorCategory::InvalidOperation,
                    "FlynnelAccelKernel",
                    format!("binding {} on {backend:?} to {}: {e}", self.entry, self.name),
                )
                .terminating()
            });
        }
        let (device_id, handle, registered_here) = self.wgpu_kernel.with(|k| {
            let backend = CrateBackend::Wgpu { device_id: k.device_id };
            let here = backend_by_id(&backend)
                .is_some_and(|held| core::ptr::eq(Arc::as_ptr(&held) as *const (), k.backend_address()));
            (k.device_id, k.kernel_handle(), here)
        })?;
        if !registered_here {
            return Err(arg_err(format!(
                "the kernel's wgpu device {device_id} is not the backend registered under its id; \
                 Register-FlynnelWgpuDevice registers it"
            ))
            .terminating());
        }
        if !ps.should_process(&format!("accelerator operation {}", self.name), &format!("bind a kernel of wgpu device {device_id}"))? {
            return Ok(());
        }
        bind_accel_kernel_handle(op, CrateBackend::Wgpu { device_id }, handle);
        Ok(())
    }
}

/// One dispatch of a script's accelerator operation: where it ran and what
/// each side cost.
#[psclass(name = "Flynnel.AccelDispatch")]
#[derive(Clone, Default)]
pub struct AccelDispatch {
    /// The operation's name.
    pub name: String,
    /// Where the call site's measured placement sent it. Race means the kernel
    /// ran and then the script, one after the other, and both were timed.
    pub placement: PlacementKind,
    /// Whether a kernel was resolved for this dispatch, whether or not it ran.
    pub routed_to_backend: bool,
    /// The backend resolved, Cpu when none was.
    pub backend: BackendKind,
    /// Its device id; zero when none was resolved.
    pub device_id: u32,
    /// Wall time of the script, empty when it did not run.
    pub cpu_ns: Option<u64>,
    /// Wall time of the kernel, empty when it did not run or failed.
    pub backend_ns: Option<u64>,
    /// The cost gate kept the dispatch on the CPU. Only a plan with an
    /// explicit per-item estimate is gated.
    pub gate_blocked: bool,
    /// A kernel launch failed and the script covered it.
    pub fell_back: bool,
    /// The failed launch's error, empty unless FellBack.
    pub fallback_error: Option<String>,
}

/// Dispatches a script's accelerator operation once, to its kernel or its
/// script as the operation's call site has measured as faster for this count.
///
/// A cold size bucket races: the kernel runs, then the script, and both are
/// timed. -Arguments are the kernel's, by position as the backend takes them:
/// for a wgpu kernel, Flynnel.WgpuBuffer objects and byte arrays bind in group,
/// then binding order, and [int], [uint32], [long], [uint64], [single] and
/// [double] values fill its immediate data. -CpuArguments get to the script as
/// its second argument. The placement is measured per operation; a -Plan
/// with its own site records its measurements there, and its backend hint
/// sets the backend.
///
/// An error the script raises is raised here after the row is written.
///
/// # Examples
///
/// `Invoke-FlynnelUserAccelOp -Op $op -Count 4096 -Arguments $words, ([uint32]16) -CpuArguments $words`
///
/// `$op | Invoke-FlynnelUserAccelOp -Count 64 -CpuArguments $state`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelUserAccelOp",
    alias = "Invoke-FlyUserAccelOp",
    output = ["Flynnel.AccelDispatch"]
)]
#[derive(Default)]
pub struct InvokeFlynnelUserAccelOp {
    /// The operation.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub op: PsProxy<UserAccelOp>,
    /// Items in the dispatch: the kernel's invocations and the script's count.
    #[param(mandatory, position = 1)]
    pub count: u32,
    /// The kernel's arguments, by position.
    #[param]
    pub arguments: Vec<PsObject>,
    /// What the script receives as its second argument.
    #[param]
    pub cpu_arguments: Vec<PsObject>,
    /// The plan the dispatch runs under. A bare plan at Count when unset.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

impl Cmdlet for InvokeFlynnelUserAccelOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (name, op) = self.op.with(|o| (o.name.clone(), o.op))?;
        let count = self.count;
        let args = self
            .arguments
            .iter()
            .enumerate()
            .map(|(position, value)| crate::wgpudev::positional_of(position, value, None))
            .collect::<PsResult<Vec<_>>>()?;
        let kernel_args: Vec<KernelArg<'_>> = args.iter().map(crate::wgpudev::Positional::as_kernel_arg).collect();
        let call = ScriptCall {
            ps,
            arguments: std::mem::take(&mut self.cpu_arguments).into_ps()?,
            failed: std::cell::Cell::new(None),
        };
        let site = flynnel::site_for_key(crate::accel::site_key(&name, None));
        let plan = crate::scope::lane(
            match &self.plan {
                Some(p) => p.to_job_plan()?,
                None => flynnel::JobPlan::bare(0, count),
            }
            .with_site_if_none(site),
        );
        let at = &call as *const ScriptCall<'_, '_> as usize as u64;
        let report = dispatch_accel(&plan, op, count, &[KernelArg::U64(at)], &kernel_args);
        let (backend, device_id) = match report.backend {
            Some(b) => (BackendKind::from(b), crate::backends::device_id_of(b)),
            None => (BackendKind::Cpu, 0),
        };
        ps.write(AccelDispatch {
            name,
            placement: report.placement.into(),
            routed_to_backend: report.backend.is_some(),
            backend,
            device_id,
            cpu_ns: report.cpu_ns,
            backend_ns: report.backend_ns,
            gate_blocked: report.gate_blocked,
            fell_back: report.fell_back,
            fallback_error: report.fallback_error,
        })?;
        match call.failed.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}
