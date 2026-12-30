//! Running the crate's linear-algebra accelerator ops from a script:
//! one dispatch routed to the CPU implementation or a bound device kernel
//! by the call site's measured placement.
//!
//! # A device context, held while something uses it
//!
//! An op is a CPU implementation plus kernels bound against a backend.
//! For the crate's three linear-algebra ops the module has one context
//! per CUDA device: the device's `CudaBackend`, registered, and the
//! crate's three linear-algebra ops, registered and bound to it. A
//! context lives exactly as long as something holds it. A
//! `Flynnel.AccelDevice` from `New-FlynnelAccelDevice` holds one until it
//! is disposed or collected, and a call to `Invoke-FlynnelAccelOp`
//! without `-Device` holds one for its own duration, sharing the
//! device's context with every object and call holding it at the time.
//! When the last holder lets go, the ops are unregistered and their
//! slots go back, the backend is unregistered if it is still the one
//! registered under its id, and the backend is dropped, which joins its
//! worker thread and releases its context.
//!
//! On a host with no CUDA device the context has the three ops with no
//! backend and no kernel bound, so every dispatch runs the CPU
//! implementation and its row reports it.
//!
//! # Where the operands go
//!
//! Each call uploads its operands into the context's backend's own device
//! buffers, which the call frees on return, and passes the crate the host
//! arrays and those buffers as the op's two views. No device address
//! gets to a script, and a call needs no GPU peer.

use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Weak};

use pwrs::prelude::*;

use flynnel::backend::accel_op::{AccelReport, dispatch_accel};
use flynnel::backend::cuda::{CudaBackend, DeviceBuffer};
use flynnel::backend::detect;
use flynnel::backend::registry::{backend_by_id, register_backend, unregister_backend};
use flynnel::backend::{Backend as CrateBackend, BackendError, BackendRef, KernelArg};
use flynnel::gpu_peer::linalg::{
    LINALG_BLOCK, LinalgAccelOps, bind_linalg_kernels_on, default_sweeps,
    register_linalg_accel_ops, sort_eigenpairs_ascending, sort_singular_descending,
};
use flynnel::sched::hazard::HazardDomain;

use crate::backends::BackendKind;
use crate::host::arg_err;
use crate::hybrid::PlacementKind;
use crate::linalg::{check_len, check_max};
use crate::numbers::Doubles;
use crate::validate::above_zero_u32;

/// The registered name of the batched GEMM op.
const GEMM: &str = "flynnel.linalg.gemm_batched_f64";
/// The registered name of the batched symmetric eigen op.
const SYEV: &str = "flynnel.linalg.syev_jacobi_f64";
/// The registered name of the batched SVD op.
const GESVD: &str = "flynnel.linalg.gesvd_jacobi_f64";

// ---------------------------------------------------------------------
// The device context
// ---------------------------------------------------------------------

/// One device's backend and the ops bound to it, or the ops alone on a
/// host with no CUDA device.
struct DeviceContext {
    /// The CUDA device, or `None` for the CPU-only context.
    device_id: Option<u32>,
    cuda: Option<Arc<CudaBackend>>,
    /// The same backend as the registry stores it, so the context installs
    /// and removes only its own.
    backend: Option<BackendRef>,
    ops: LinalgAccelOps,
}

impl DeviceContext {
    /// Opens a backend for CUDA device `device_id` and binds the three ops
    /// to it without registering the backend; [`DeviceContext::install`]
    /// does that once the context is published.
    fn cuda(device_id: u32) -> PsResult<Self> {
        #[cfg(test)]
        tests::BUILDS.fetch_add(1, Ordering::Relaxed);
        let cuda = Arc::new(CudaBackend::with_device(device_id).map_err(|e| {
            PsError::new(
                ErrorCategory::DeviceError,
                "FlynnelAccelDevice",
                format!("CUDA device {device_id} would not open: {e:?}"),
            )
            .terminating()
        })?);
        let ops = register_linalg_accel_ops();
        if let Err(e) = bind_linalg_kernels_on(&ops, &*cuda) {
            ops.unregister();
            return Err(PsError::new(
                ErrorCategory::DeviceError,
                "FlynnelAccelDevice",
                format!("binding the linear-algebra kernels to CUDA device {device_id}: {e:?}"),
            )
            .terminating());
        }
        let backend: BackendRef = cuda.clone();
        Ok(Self {
            device_id: Some(device_id),
            cuda: Some(cuda),
            backend: Some(backend),
            ops,
        })
    }

    /// The three ops with no backend, for a host with no CUDA device.
    fn cpu() -> Self {
        Self {
            device_id: None,
            cuda: None,
            backend: None,
            ops: register_linalg_accel_ops(),
        }
    }

    /// Registers this context's backend under its device's id unless it is
    /// already the one there. Callers run this on every context they take.
    fn install(&self) {
        if let Some(backend) = &self.backend
            && !backend_by_id(&backend.id()).is_some_and(|held| Arc::ptr_eq(&held, backend))
        {
            register_backend(Arc::clone(backend));
        }
    }
}

impl Drop for DeviceContext {
    fn drop(&mut self) {
        self.ops.unregister();
        if let Some(backend) = &self.backend {
            unregister_backend(backend);
        }
    }
}

/// One device's place among the contexts: the device, `None` for the
/// CPU-only context, and the context some holder has alive, if any.
///
/// A place is made the first time a call names its device, and kept for
/// the process, so there is one per device ever named, and a reader
/// walking the list never meets a freed one.
struct ContextPlace {
    device: Option<u32>,
    /// A boxed `Weak` to the device's context, or null before the first.
    /// It changes only by compare-exchange, and the one replaced goes to
    /// [`REPLACED`].
    live: AtomicPtr<Weak<DeviceContext>>,
    /// The place made before this one, written before this one is
    /// published and never after.
    next: *mut ContextPlace,
}

// SAFETY: `next` is written once, before the place is published by the
// compare-exchange on PLACES, and only read after; `live` is atomic. A
// place is never freed, so a reference to one stays valid.
unsafe impl Sync for ContextPlace {}

/// The newest place; each links to the one made before it.
static PLACES: AtomicPtr<ContextPlace> = AtomicPtr::new(core::ptr::null_mut());

/// Reads currently upgrading a place's `Weak`.
const READERS: usize = 64;
/// Replaced `Weak`s awaiting a sweep.
const RETIRED: usize = 64;

/// The `Weak`s a read may be upgrading, and the ones a newer context
/// replaced, freed once no read holds them.
static REPLACED: HazardDomain<Weak<DeviceContext>, READERS, RETIRED> = HazardDomain::new();

/// The place for `device`, made now if no earlier call has named it.
fn place_for(device: Option<u32>) -> &'static ContextPlace {
    let mut head = PLACES.load(Ordering::Acquire);
    let mut spare: Option<Box<ContextPlace>> = None;
    loop {
        let mut at = head;
        while !at.is_null() {
            // SAFETY: a published place is fully written and never freed.
            let place = unsafe { &*at };
            if place.device == device {
                return place;
            }
            at = place.next;
        }
        let mut fresh = spare.take().unwrap_or_else(|| {
            Box::new(ContextPlace {
                device,
                live: AtomicPtr::new(core::ptr::null_mut()),
                next: core::ptr::null_mut(),
            })
        });
        fresh.next = head;
        let fresh = Box::into_raw(fresh);
        match PLACES.compare_exchange(head, fresh, Ordering::AcqRel, Ordering::Acquire) {
            // SAFETY: published, and never freed from here on.
            Ok(_) => return unsafe { &*fresh },
            Err(newer) => {
                // Another caller added a place first, maybe this device's;
                // walk again from the newer head before adding this one.
                // SAFETY: never published, so this is its only owner.
                spare = Some(unsafe { Box::from_raw(fresh) });
                head = newer;
            }
        }
    }
}

/// The context for `device`, shared or made now, with its backend
/// installed. A caller that finds none builds one and publishes it by
/// compare-exchange; a caller that loses drops its own and takes the
/// winner's.
fn context_for(device: Option<u32>) -> PsResult<Arc<DeviceContext>> {
    let place = place_for(device);
    loop {
        // The guard is held across the build and the exchange, so the
        // `Weak` it read cannot be freed and its address reused by a later
        // publish before the exchange compares against it.
        //
        // SAFETY: a place holds null or a box, and the exchange below, which
        // alone takes one out, retires it here.
        let guard = unsafe { REPLACED.protect_any(&place.live) };
        if let Some(live) = guard.get().and_then(Weak::upgrade) {
            guard.release_from(&place.live);
            live.install();
            return Ok(live);
        }
        let seen = guard
            .get()
            .map_or(core::ptr::null_mut(), |weak| weak as *const _ as *mut Weak<DeviceContext>);
        let made = Arc::new(match device {
            Some(id) => DeviceContext::cuda(id)?,
            None => DeviceContext::cpu(),
        });
        let offered = Box::into_raw(Box::new(Arc::downgrade(&made)));
        // SeqCst because this unlink is one of the four operations in the
        // hazard domain's Dekker pair; see HazardDomain::retire.
        let exchanged =
            place
                .live
                .compare_exchange(seen, offered, Ordering::SeqCst, Ordering::Acquire);
        guard.release_from(&place.live);
        match exchanged {
            Ok(replaced) => {
                // SAFETY: `replaced` came from Box::into_raw or is null,
                // this exchange removed it from the only place a read
                // looks, and it is retired once.
                unsafe { REPLACED.retire(replaced) };
                made.install();
                return Ok(made);
            }
            Err(_newer) => {
                // SAFETY: never published, so this is its only owner.
                drop(unsafe { Box::from_raw(offered) });
                drop(made);
            }
        }
    }
}

/// The device a call or an object names: a CUDA device when the host
/// has a loadable driver and the device exists, the CPU-only context when
/// it has no driver and no device was named, refused otherwise.
fn resolve_device(asked: Option<u32>) -> PsResult<Option<u32>> {
    if !detect::cuda_available() {
        return match asked {
            None => Ok(None),
            Some(id) => Err(PsError::new(
                ErrorCategory::ObjectNotFound,
                "FlynnelNoCudaDevice",
                format!(
                    "there is no CUDA device {id}: no CUDA driver loads on this host. Without \
                     -DeviceId the ops run on the CPU"
                ),
            )
            .terminating()),
        };
    }
    let count = CudaBackend::device_count().map_err(|e| {
        PsError::new(
            ErrorCategory::DeviceError,
            "FlynnelNoCudaDevice",
            format!("the CUDA driver would not count its devices: {e:?}"),
        )
        .terminating()
    })?;
    let id = asked.unwrap_or(0);
    if id >= count {
        return Err(PsError::new(
            ErrorCategory::ObjectNotFound,
            "FlynnelNoCudaDevice",
            format!("there is no CUDA device {id}; the driver enumerates {count}"),
        )
        .terminating());
    }
    Ok(Some(id))
}

// ---------------------------------------------------------------------
// The device object
// ---------------------------------------------------------------------

/// A device's accelerator context, held for as long as this object
/// lives.
#[psclass(name = "Flynnel.AccelDevice", mode = proxy)]
pub struct AccelDevice {
    /// Cuda, or Cpu on a host with no CUDA device.
    pub kind: BackendKind,
    /// The CUDA device. Zero for the CPU-only context, which is not a
    /// device zero; Kind tells the two apart.
    pub device_id: u32,
    /// The device's name as the driver reports it, "cpu" for the
    /// CPU-only context, and empty when the driver would not say, which
    /// a warning reports.
    pub device_name: Option<String>,
    /// The ops this context has, by their registered names.
    pub operations: Vec<String>,
    #[psfield(skip)]
    context: Arc<DeviceContext>,
}

/// Holds a device's accelerator context: its CUDA backend, registered,
/// and the crate's three linear-algebra ops, registered and bound to it.
///
/// The context lives as long as this object, and as long as any other
/// object or running call that holds the same device's context.
/// Dispose the object, or let it be collected, and the ops and the
/// backend are unregistered once nothing else holds them. Holding one
/// across many Invoke-FlynnelAccelOp calls saves each call opening the
/// backend and loading the kernels, which a call without -Device does
/// for itself whenever no holder has the context open.
///
/// On a host with no CUDA driver this has the ops alone, Kind is Cpu,
/// and every dispatch runs the CPU implementation.
///
/// # Examples
///
/// `$dev = New-FlynnelAccelDevice`
///
/// `$dev = New-FlynnelAccelDevice -DeviceId 1`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelAccelDevice",
    alias = "New-FlyAccelDevice",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.AccelDevice"]
)]
#[derive(Default)]
pub struct NewFlynnelAccelDevice {
    /// The CUDA device. Device zero when unset; on a host with no CUDA
    /// driver, unset means the CPU-only context and any value is refused.
    #[param(position = 0)]
    pub device_id: Option<u32>,
}

impl Cmdlet for NewFlynnelAccelDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let device = resolve_device(self.device_id)?;
        let target = match device {
            Some(id) => format!("CUDA device {id}"),
            None => String::from("the CPU-only accelerator context"),
        };
        let action =
            "hold its accelerator context, opening it and registering its ops if nothing holds it";
        if !ps.should_process(&target, action)? {
            return Ok(());
        }
        let context = context_for(device)?;
        let device_name = match &context.cuda {
            Some(cuda) => match cuda.device_name() {
                Ok(name) => Some(name),
                Err(e) => {
                    pwrs::warning!(ps, "the driver would not report the device's name: {e:?}")?;
                    None
                }
            },
            None => Some("cpu".to_string()),
        };
        let (kind, device_id) = match context.device_id {
            Some(id) => (BackendKind::Cuda, id),
            None => (BackendKind::Cpu, 0),
        };
        ps.write(AccelDevice {
            kind,
            device_id,
            device_name,
            operations: vec![GEMM.to_string(), SYEV.to_string(), GESVD.to_string()],
            context,
        })
    }
}

// ---------------------------------------------------------------------
// One dispatch
// ---------------------------------------------------------------------

/// Which side's result a row has.
#[psenum(name = "Flynnel.AccelSide")]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum AccelSide {
    /// The CPU implementation's.
    #[default]
    Cpu,
    /// The device kernel's.
    Backend,
}

/// One accelerator-op dispatch: where it ran, what each side cost, and
/// the result.
#[psclass(name = "Flynnel.AccelRun")]
#[derive(Clone, Default)]
pub struct AccelRun {
    /// The op's registered name.
    pub name: String,
    /// Where the call site's measured placement sent it. Race means the
    /// kernel ran and then the CPU implementation, one after the other,
    /// and both were timed.
    pub placement: PlacementKind,
    /// Whether a device kernel was resolved for this dispatch, whether or
    /// not it ran.
    pub routed_to_backend: bool,
    /// The backend resolved, Cpu when none was.
    pub backend: BackendKind,
    /// Its device id; zero when none was resolved, which Backend tells
    /// apart from a device zero.
    pub device_id: u32,
    /// Wall time of the CPU implementation, empty when it did not run.
    pub cpu_ns: Option<u64>,
    /// Wall time of the kernel dispatch, empty when it did not run or
    /// failed.
    pub backend_ns: Option<u64>,
    /// The cost gate kept the dispatch on the CPU. Only a plan with
    /// an explicit per-item estimate is gated.
    pub gate_blocked: bool,
    /// A kernel launch failed and the CPU implementation covered it.
    pub fell_back: bool,
    /// The failed launch's error, empty unless FellBack.
    pub fallback_error: Option<String>,
    /// Whose result is in Values, Vectors and U: the device kernel's when
    /// it ran, the CPU implementation's otherwise.
    pub result_from: AccelSide,
    /// The largest absolute difference between the two sides' Values,
    /// when both ran; empty when one did. Vectors and U are left out: a
    /// vector and its negation are the same result, and the two solvers
    /// may each return either.
    pub max_abs_difference: Option<f64>,
    /// Matrices in the batch.
    pub batch: u32,
    /// Rows: of A and C for GEMM, of each matrix for SVD; N for eigen.
    pub m: u32,
    /// Columns: of B and C for GEMM, of each matrix for SVD and eigen.
    pub n: u32,
    /// GEMM's inner dimension; zero for eigen and SVD.
    pub k: u32,
    /// GEMM's C, eigen's eigenvalues, or SVD's singular values, packed
    /// back to back across the batch. Each matrix's eigenvalues ascend
    /// and its singular values descend, with Vectors and U in the same
    /// order, so the order is the same whichever side ran.
    pub values: Vec<f64>,
    /// Eigen's or SVD's right vectors when -Vectors was given, each
    /// matrix row-major; empty otherwise and for GEMM.
    pub vectors: Vec<f64>,
    /// SVD's U, each matrix row-major; empty for GEMM and eigen.
    pub u: Vec<f64>,
}

fn backend_err(what: &str, e: BackendError) -> PsError {
    PsError::new(ErrorCategory::DeviceError, "FlynnelAccelOp", format!("{what}: {e:?}"))
        .terminating()
}

/// Work-item count that makes the backend's 256-thread launch produce
/// exactly `blocks` blocks, as the crate's own wrappers compute it.
fn count_for(blocks: u64) -> PsResult<u32> {
    let too_many =
        || arg_err("the batch needs more device threads than one launch counts").terminating();
    let count = blocks.max(1).checked_mul(u64::from(LINALG_BLOCK)).ok_or_else(too_many)?;
    u32::try_from(count)
        .map_err(|e| arg_err(format!("the batch needs {count} device threads, past one launch: {e}")))
        .map_err(PsError::terminating)
}

/// An element count, refused when it does not fit an address.
fn elements(dims: &[u32]) -> PsResult<usize> {
    dims.iter()
        .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
        .ok_or_else(|| arg_err("the batch's element count does not fit this host").terminating())
}

/// What one side or the other produced, before the row is filled.
struct Answer {
    values: Vec<f64>,
    vectors: Vec<f64>,
    u: Vec<f64>,
}

/// The largest absolute difference between two results' values. Vectors
/// are left out: a vector and its negation are the same result, and two
/// solvers may each return either.
fn max_abs_difference(a: &Answer, b: &Answer) -> f64 {
    a.values
        .iter()
        .zip(&b.values)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// An eigen result in canonical order: each matrix's eigenvalues
/// ascending, its eigenvectors moved with them. The device's Jacobi and
/// the CPU's rotate in different orders and leave the same values in
/// different places; this is the order both are returned in.
fn canonical_eigen(answer: &mut Answer, n: usize, vectors: bool) {
    let v = if vectors { Some(answer.vectors.as_mut_slice()) } else { None };
    sort_eigenpairs_ascending(&mut answer.values, v, n);
}

/// An SVD result in canonical order: each matrix's singular values
/// descending, its left and right vectors moved with them.
fn canonical_svd(answer: &mut Answer, m: usize, n: usize, vectors: bool) {
    let v = if vectors { Some(answer.vectors.as_mut_slice()) } else { None };
    sort_singular_descending(&mut answer.u, &mut answer.values, v, m, n);
}

/// The dimensions a row reports.
#[derive(Clone, Copy)]
struct Shape {
    batch: u32,
    m: u32,
    n: u32,
    k: u32,
}

/// The row for one dispatch, taking the device's result when the kernel
/// ran and the host's otherwise.
fn run_row(name: &str, report: AccelReport, host: Answer, device: Option<Answer>, shape: Shape) -> AccelRun {
    let (backend, device_id) = match report.backend {
        Some(CrateBackend::Cuda { device_id }) => (BackendKind::Cuda, device_id),
        Some(other) => (BackendKind::from(other), 0),
        None => (BackendKind::Cpu, 0),
    };
    let difference = match (&device, report.cpu_ns) {
        (Some(d), Some(_)) => Some(max_abs_difference(&host, d)),
        _ => None,
    };
    let (answer, result_from) = match device {
        Some(d) => (d, AccelSide::Backend),
        None => (host, AccelSide::Cpu),
    };
    AccelRun {
        name: name.to_string(),
        placement: report.placement.into(),
        routed_to_backend: report.backend.is_some(),
        backend,
        device_id,
        cpu_ns: report.cpu_ns,
        backend_ns: report.backend_ns,
        gate_blocked: report.gate_blocked,
        fell_back: report.fell_back,
        fallback_error: report.fallback_error,
        result_from,
        max_abs_difference: difference,
        batch: shape.batch,
        m: shape.m,
        n: shape.n,
        k: shape.k,
        values: answer.values,
        vectors: answer.vectors,
        u: answer.u,
    }
}

/// Reads a device buffer back into a host array of its length.
fn read_back(cuda: &CudaBackend, buf: &DeviceBuffer<f64>, what: &str) -> PsResult<Vec<f64>> {
    let mut out = vec![0.0; buf.len()];
    cuda.copy_out(buf, &mut out).map_err(|e| backend_err(what, e))?;
    Ok(out)
}

/// A device output buffer of `len` elements, or none when `wanted` is
/// false.
fn optional_output(cuda: &CudaBackend, wanted: bool, len: usize, what: &str) -> PsResult<Option<DeviceBuffer<f64>>> {
    if !wanted {
        return Ok(None);
    }
    cuda.alloc_zeroed::<f64>(len).map(Some).map_err(|e| backend_err(what, e))
}

/// Runs one dispatch of the batched GEMM and returns its row.
fn dispatch_gemm(
    context: &DeviceContext,
    plan: &flynnel::JobPlan,
    a: &[f64],
    b: &[f64],
    shape: Shape,
) -> PsResult<AccelRun> {
    let Shape { batch, m, n, k } = shape;
    let mut c = vec![0.0; elements(&[batch, m, n])?];
    let tail = [
        KernelArg::U32(batch),
        KernelArg::U32(m),
        KernelArg::U32(n),
        KernelArg::U32(k),
        KernelArg::U32(k),
        KernelArg::U32(n),
        KernelArg::U32(n),
    ];
    let cpu_args = [
        KernelArg::U64(a.as_ptr() as u64),
        KernelArg::U64(b.as_ptr() as u64),
        KernelArg::U64(c.as_mut_ptr() as u64),
        tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6],
    ];
    let blocks = u64::from(m.div_ceil(16)) * u64::from(n.div_ceil(16)) * u64::from(batch);
    let count = count_for(blocks)?;
    let (report, device) = match context.cuda.as_deref() {
        Some(cuda) => {
            let da = cuda.upload(a).map_err(|e| backend_err("uploading A", e))?;
            let db = cuda.upload(b).map_err(|e| backend_err("uploading B", e))?;
            let dc = cuda.alloc_zeroed::<f64>(c.len()).map_err(|e| backend_err("allocating C", e))?;
            let kernel_args = [
                da.arg(), db.arg(), dc.arg(),
                tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6],
            ];
            let report = dispatch_accel(plan, context.ops.gemm, count, &cpu_args, &kernel_args);
            let device = match report.backend_ns {
                Some(_) => Some(Answer {
                    values: read_back(cuda, &dc, "reading C back")?,
                    vectors: Vec::new(),
                    u: Vec::new(),
                }),
                None => None,
            };
            (report, device)
        }
        None => (dispatch_accel(plan, context.ops.gemm, count, &cpu_args, &[]), None),
    };
    let host = Answer { values: c, vectors: Vec::new(), u: Vec::new() };
    Ok(run_row(GEMM, report, host, device, shape))
}

/// Runs one dispatch of the batched symmetric eigen and returns its row.
fn dispatch_syev(
    context: &DeviceContext,
    plan: &flynnel::JobPlan,
    a: &[f64],
    shape: Shape,
    sweeps: u32,
    want_vectors: bool,
) -> PsResult<AccelRun> {
    let Shape { batch, n, .. } = shape;
    let mut w = vec![0.0; elements(&[batch, n])?];
    let mut v = if want_vectors { vec![0.0; elements(&[batch, n, n])?] } else { Vec::new() };
    let v_host = if want_vectors { v.as_mut_ptr() as u64 } else { 0 };
    let tail = [
        KernelArg::U32(batch),
        KernelArg::U32(n),
        KernelArg::U32(sweeps),
        KernelArg::U32(u32::from(want_vectors)),
    ];
    let cpu_args = [
        KernelArg::U64(a.as_ptr() as u64),
        KernelArg::U64(w.as_mut_ptr() as u64),
        KernelArg::U64(v_host),
        tail[0], tail[1], tail[2], tail[3],
    ];
    let count = count_for(u64::from(batch))?;
    let (report, device) = match context.cuda.as_deref() {
        Some(cuda) => {
            let da = cuda.upload(a).map_err(|e| backend_err("uploading A", e))?;
            let dw = cuda.alloc_zeroed::<f64>(w.len()).map_err(|e| backend_err("allocating W", e))?;
            let dv = optional_output(cuda, want_vectors, v.len(), "allocating V")?;
            let v_arg = dv.as_ref().map_or(KernelArg::DevicePtr(0), DeviceBuffer::arg);
            let kernel_args = [da.arg(), dw.arg(), v_arg, tail[0], tail[1], tail[2], tail[3]];
            let report = dispatch_accel(plan, context.ops.syev, count, &cpu_args, &kernel_args);
            let device = match report.backend_ns {
                Some(_) => Some(Answer {
                    values: read_back(cuda, &dw, "reading W back")?,
                    vectors: match &dv {
                        Some(dv) => read_back(cuda, dv, "reading V back")?,
                        None => Vec::new(),
                    },
                    u: Vec::new(),
                }),
                None => None,
            };
            (report, device)
        }
        None => (dispatch_accel(plan, context.ops.syev, count, &cpu_args, &[]), None),
    };
    let n_us = n as usize;
    let mut host = Answer { values: w, vectors: v, u: Vec::new() };
    if report.cpu_ns.is_some() {
        canonical_eigen(&mut host, n_us, want_vectors);
    }
    let device = device.map(|mut d| {
        canonical_eigen(&mut d, n_us, want_vectors);
        d
    });
    Ok(run_row(SYEV, report, host, device, shape))
}

/// Runs one dispatch of the batched SVD and returns its row. The CPU
/// side overwrites its A with U, so it gets a copy and the caller's
/// array is left as it was.
fn dispatch_gesvd(
    context: &DeviceContext,
    plan: &flynnel::JobPlan,
    a: &[f64],
    shape: Shape,
    sweeps: u32,
    want_vectors: bool,
) -> PsResult<AccelRun> {
    let Shape { batch, m, n, .. } = shape;
    let mut u = a.to_vec();
    let mut sigma = vec![0.0; elements(&[batch, n])?];
    let mut v = if want_vectors { vec![0.0; elements(&[batch, n, n])?] } else { Vec::new() };
    let v_host = if want_vectors { v.as_mut_ptr() as u64 } else { 0 };
    let tail = [
        KernelArg::U32(batch),
        KernelArg::U32(m),
        KernelArg::U32(n),
        KernelArg::U32(sweeps),
        KernelArg::U32(u32::from(want_vectors)),
    ];
    let cpu_args = [
        KernelArg::U64(u.as_mut_ptr() as u64),
        KernelArg::U64(sigma.as_mut_ptr() as u64),
        KernelArg::U64(v_host),
        tail[0], tail[1], tail[2], tail[3], tail[4],
    ];
    let count = count_for(u64::from(batch))?;
    let (report, device) = match context.cuda.as_deref() {
        Some(cuda) => {
            let da = cuda.upload(a).map_err(|e| backend_err("uploading A", e))?;
            let ds = cuda
                .alloc_zeroed::<f64>(sigma.len())
                .map_err(|e| backend_err("allocating Sigma", e))?;
            let dv = optional_output(cuda, want_vectors, v.len(), "allocating V")?;
            let v_arg = dv.as_ref().map_or(KernelArg::DevicePtr(0), DeviceBuffer::arg);
            let kernel_args = [da.arg(), ds.arg(), v_arg, tail[0], tail[1], tail[2], tail[3], tail[4]];
            let report = dispatch_accel(plan, context.ops.gesvd, count, &cpu_args, &kernel_args);
            let device = match report.backend_ns {
                Some(_) => Some(Answer {
                    values: read_back(cuda, &ds, "reading Sigma back")?,
                    vectors: match &dv {
                        Some(dv) => read_back(cuda, dv, "reading V back")?,
                        None => Vec::new(),
                    },
                    u: read_back(cuda, &da, "reading U back")?,
                }),
                None => None,
            };
            (report, device)
        }
        None => (dispatch_accel(plan, context.ops.gesvd, count, &cpu_args, &[]), None),
    };
    let (m_us, n_us) = (m as usize, n as usize);
    let mut host = Answer { values: sigma, vectors: v, u };
    if report.cpu_ns.is_some() {
        canonical_svd(&mut host, m_us, n_us, want_vectors);
    }
    let device = device.map(|mut d| {
        canonical_svd(&mut d, m_us, n_us, want_vectors);
        d
    });
    Ok(run_row(GESVD, report, host, device, shape))
}

/// The keyed site where an op records its placement measurements on one
/// context, so the three ops, and a device's against the CPU-only
/// context's, are each measured separately.
pub(crate) fn site_key(op: &str, device: Option<u32>) -> u64 {
    let mut hash: u64 = 0xCBF2_9CE4_8422_2325;
    for byte in op.bytes() {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    hash ^ device.map_or(u64::MAX, u64::from)
}

/// Runs one of the crate's linear-algebra accelerator ops, routed to the
/// CPU implementation or the device kernel by the measured placement of
/// this op's call site for a batch of this size.
///
/// The three ops are the crate's batched GEMM (`-A`, `-B`, `-M`, `-N`,
/// `-K`), symmetric eigen (`-A`, `-N`) and SVD (`-A`, `-M`, `-N`, with
/// M at least N), every matrix row-major and a batch packed back to
/// back. Eigen and SVD take `-Vectors` for the right vectors and
/// `-Sweeps` for the Jacobi sweep budget.
///
/// A cold size bucket races: the kernel runs, then the CPU
/// implementation, both are timed, and the row includes both times and
/// MaxAbsDifference between their results. A warm bucket runs on the
/// side measured as faster. The placement is measured per op and per
/// device, at sites of this module's own.
///
/// `-Device` uses that object's context. Without it the call holds the
/// device's context for its own duration: it shares one an object or
/// another call holds, or opens one, which means opening the backend and
/// loading the kernels, and lets it go on return. A script calling this
/// many times holds a Flynnel.AccelDevice instead.
///
/// The operands are uploaded into the backend's own device buffers for
/// the call and freed on return; no GPU peer is needed. On a host with no
/// CUDA driver every dispatch runs the CPU implementation.
///
/// # Examples
///
/// `Invoke-FlynnelAccelOp flynnel.linalg.gemm_batched_f64 -A $a -B $b -Batch 8 -M 24 -N 20 -K 28`
///
/// `$dev = New-FlynnelAccelDevice; Invoke-FlynnelAccelOp flynnel.linalg.syev_jacobi_f64 -Device $dev -A $s -Batch 64 -N 16 -Vectors`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelAccelOp",
    alias = "Invoke-FlyAccelOp",
    output = ["Flynnel.AccelRun"],
    as_job = "runtime"
)]
#[derive(Default)]
pub struct InvokeFlynnelAccelOp {
    /// The op's registered name: flynnel.linalg.gemm_batched_f64,
    /// flynnel.linalg.syev_jacobi_f64 or flynnel.linalg.gesvd_jacobi_f64.
    #[param(mandatory, position = 0)]
    pub name: String,
    /// The batch's matrices: GEMM's left operands, or the matrices eigen
    /// or SVD decomposes.
    #[param(mandatory, position = 1)]
    pub a: Doubles,
    /// GEMM's right operands. Refused for eigen and SVD.
    #[param]
    pub b: Doubles,
    /// Matrices in the batch. One when unset.
    #[param(validate_with = above_zero_u32)]
    pub batch: Option<u32>,
    /// Rows: of each A and C for GEMM, of each matrix for SVD. Not taken
    /// by eigen.
    #[param(validate_with = above_zero_u32)]
    pub m: Option<u32>,
    /// Columns: of each B and C for GEMM; the order of each matrix for
    /// eigen; the columns of each matrix for SVD.
    #[param(mandatory, validate_with = above_zero_u32)]
    pub n: u32,
    /// GEMM's inner dimension. Not taken by eigen or SVD.
    #[param(validate_with = above_zero_u32)]
    pub k: Option<u32>,
    /// Include the right vectors as well, for eigen and SVD.
    #[param]
    pub vectors: bool,
    /// The Jacobi sweep budget for eigen and SVD. The crate's default for
    /// the size when unset.
    #[param]
    pub sweeps: Option<u32>,
    /// The device context to use. Unset, the call holds the device's
    /// context for its own duration.
    #[param]
    pub device: PsProxy<AccelDevice>,
    /// The CUDA device when -Device is unset. Device zero when unset.
    #[param]
    pub device_id: Option<u32>,
    /// The plan the dispatch runs under. A plan with an explicit
    /// per-item estimate is checked against the cost gate; one with its
    /// own site records its measurements there instead of at the op's.
    #[param]
    pub plan: Option<crate::plan::Plan>,
}

/// Each record gets to a job's thread as a clone, and a proxy has no
/// clone of its own, so the copy holds a second proxy over the same
/// device object.
impl Clone for InvokeFlynnelAccelOp {
    fn clone(&self) -> Self {
        Self {
            name: self.name.clone(),
            a: self.a.clone(),
            b: self.b.clone(),
            batch: self.batch,
            m: self.m,
            n: self.n,
            k: self.k,
            vectors: self.vectors,
            sweeps: self.sweeps,
            device: same_device(&self.device),
            device_id: self.device_id,
            plan: self.plan.clone(),
        }
    }
}

/// A second proxy over the object `device` holds, or none for a -Device
/// the caller did not give.
fn same_device(device: &PsProxy<AccelDevice>) -> PsProxy<AccelDevice> {
    if device.object().is_null() {
        return PsProxy::default();
    }
    match PsProxy::from_ps(device.object()) {
        Ok(proxy) => proxy,
        // from_ps refuses a null object, checked above, and a class not
        // declared as a proxy, and AccelDevice is declared as one.
        Err(refused) => {
            unreachable!("an AccelDevice proxy's own object converts back to one: {refused}")
        }
    }
}

impl InvokeFlynnelAccelOp {
    /// The op this call names, refused when it is not one of the three.
    fn op(&self) -> PsResult<&'static str> {
        match self.name.as_str() {
            GEMM => Ok(GEMM),
            SYEV => Ok(SYEV),
            GESVD => Ok(GESVD),
            other => Err(PsError::new(
                ErrorCategory::ObjectNotFound,
                "FlynnelUnknownAccelOp",
                format!(
                    "no accelerator operation this cmdlet runs is named '{other}'; it runs \
                     {GEMM}, {SYEV} and {GESVD}"
                ),
            )
            .terminating()),
        }
    }

    /// The call's dimensions, every operand checked against them before
    /// anything is uploaded.
    fn shape(&self, op: &str, on_device: bool) -> PsResult<Shape> {
        let batch = self.batch.unwrap_or(1);
        let n = self.n;
        let needs = |what: &str| arg_err(what).terminating();
        if op == GEMM {
            let m = self.m.ok_or_else(|| needs("GEMM needs -M"))?;
            let k = self.k.ok_or_else(|| needs("GEMM needs -K"))?;
            if self.vectors || self.sweeps.is_some() {
                return Err(needs("GEMM takes neither -Vectors nor -Sweeps"));
            }
            check_len("A", self.a.len(), elements(&[batch, m, k])?, "Batch x M x K")?;
            check_len("B", self.b.len(), elements(&[batch, k, n])?, "Batch x K x N")?;
            return Ok(Shape { batch, m, n, k });
        }
        if !self.b.is_empty() || self.k.is_some() {
            return Err(needs("eigen and SVD take neither -B nor -K"));
        }
        if self.a.iter().any(|x| !x.is_finite()) {
            return Err(needs(
                "eigen and SVD need every element of A finite; a NaN or an infinity leaves \
                 values with no order to return them in",
            ));
        }
        let m = if op == SYEV {
            if self.m.is_some() {
                return Err(needs("eigen takes -N alone; -M is GEMM's and SVD's"));
            }
            n
        } else {
            self.m.ok_or_else(|| needs("SVD needs -M"))?
        };
        if op == GESVD && m < n {
            return Err(needs(&format!(
                "SVD needs M at least N; this is {m} by {n}, so pass its transpose"
            )));
        }
        // The device kernels' limit, which binds whenever a kernel is
        // bound and a dispatch might take it.
        if on_device {
            check_max("M", m)?;
            check_max("N", n)?;
        }
        check_len("A", self.a.len(), elements(&[batch, m, n])?, "Batch x M x N")?;
        Ok(Shape { batch, m, n, k: 0 })
    }
}

impl Cmdlet for InvokeFlynnelAccelOp {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelAccelOp {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelAccelOp {
    /// Routes the op on the calling thread and writes the run to `out`:
    /// the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let op = self.op()?;
        let context = if self.device.object().is_null() {
            context_for(resolve_device(self.device_id)?)?
        } else {
            if self.device_id.is_some() {
                return Err(arg_err("-Device and -DeviceId name the device twice; give one")
                    .terminating());
            }
            let context = self.device.with(|d| Arc::clone(&d.context))?;
            context.install();
            context
        };
        let shape = self.shape(op, context.cuda.is_some())?;
        let sweeps = match self.sweeps {
            Some(s) => s,
            None => default_sweeps(shape.n as usize),
        };
        let site = flynnel::site_for_key(site_key(op, context.device_id));
        let plan = crate::scope::lane(
            match &self.plan {
                Some(p) => p.to_job_plan()?,
                None => flynnel::JobPlan::bare(0, shape.batch),
            }
            .with_site_if_none(site),
        );
        let row = match op {
            GEMM => dispatch_gemm(&context, &plan, &self.a, &self.b, shape)?,
            SYEV => dispatch_syev(&context, &plan, &self.a, shape, sweeps, self.vectors)?,
            _ => dispatch_gesvd(&context, &plan, &self.a, shape, sweeps, self.vectors)?,
        };
        drop(context);
        out.write(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flynnel::backend::accel_op::accel_target;
    use std::sync::atomic::AtomicUsize;

    /// Device contexts built, so a test can tell whether callers raced.
    pub(super) static BUILDS: AtomicUsize = AtomicUsize::new(0);

    fn same(a: Option<&BackendRef>, b: Option<&BackendRef>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    /// `context`'s backend is the one registered under `id`, and its three
    /// ops route to it.
    fn routed(context: &DeviceContext, id: CrateBackend) {
        let held = backend_by_id(&id).expect("the published context's backend is registered");
        assert!(same(Some(&held), context.backend.as_ref()));
        let plan = flynnel::JobPlan::bare(0, 1);
        for op in [context.ops.gemm, context.ops.syev, context.ops.gesvd] {
            assert_eq!(accel_target(&plan, op).map(|(b, _)| b), Some(id));
        }
    }

    /// Both ends of a cold-device race, in one test: both use device 0's
    /// registration.
    #[test]
    fn a_race_on_a_cold_device_publishes_one_context_routed_to_its_backend() {
        if !detect::cuda_available() {
            eprintln!("no CUDA driver on this host, so there is no device to build on");
            return;
        }
        let id = CrateBackend::Cuda { device_id: 0 };

        // Two builds left in the order a race can leave them: the published
        // one installs, then the other is dropped.
        let before = backend_by_id(&id);
        let published =
            DeviceContext::cuda(0).unwrap_or_else(|e| panic!("device 0 would not open: {e}"));
        let dropped = DeviceContext::cuda(0)
            .unwrap_or_else(|e| panic!("device 0 would not open a second time: {e}"));
        assert!(
            same(backend_by_id(&id).as_ref(), before.as_ref()),
            "a build registers no backend"
        );
        published.install();
        drop(dropped);
        routed(&published, id);
        drop(published);

        // Callers released together on a cold device, round after round
        // until two of them have built at once.
        const CALLERS: usize = 4;
        let mut raced = false;
        for _ in 0..8 {
            let built = BUILDS.load(Ordering::Relaxed);
            let ready = AtomicUsize::new(0);
            let got: Vec<Arc<DeviceContext>> = std::thread::scope(|s| {
                let callers: Vec<_> = (0..CALLERS)
                    .map(|_| {
                        s.spawn(|| {
                            ready.fetch_add(1, Ordering::AcqRel);
                            while ready.load(Ordering::Acquire) < CALLERS {
                                core::hint::spin_loop();
                            }
                            context_for(Some(0)).map_err(|e| e.to_string())
                        })
                    })
                    .collect();
                callers
                    .into_iter()
                    .map(|caller| match caller.join() {
                        Ok(Ok(context)) => context,
                        Ok(Err(e)) => panic!("a caller was refused a context: {e}"),
                        Err(panic) => std::panic::resume_unwind(panic),
                    })
                    .collect()
            });
            raced |= BUILDS.load(Ordering::Relaxed) - built >= 2;
            assert!(
                got.iter().all(|context| Arc::ptr_eq(context, &got[0])),
                "every caller holds the one published context"
            );
            routed(&got[0], id);
            if raced {
                break;
            }
        }
        assert!(raced, "no two of {CALLERS} callers built at once in 8 rounds");
    }
}
