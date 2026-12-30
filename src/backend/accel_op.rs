//! Automatic CPU/accelerator routing for registered ops.
//!
//! A Rust closure cannot execute on a GPU/TPU, so transparent
//! offload of arbitrary closures is impossible; what can be
//! automatic is routing an op declared once in both forms: a CPU
//! impl ([`register_accel_op`]) and a per-backend kernel
//! ([`bind_accel_kernel`]). Same id-crosses-not-code pattern as
//! `shared_mem::pass_registry`, applied at the device boundary.
//!
//! [`dispatch_accel`] routes in this order:
//! 1. Target: `plan.backend_hint`, else the active-backend tag,
//!    else the first bound-and-registered backend; none -> CPU.
//! 2. Cost gate: with an authoritative per-item cost, skip the
//!    accelerator when est_total < [`LAUNCH_AMORTIZATION_FACTOR`]
//!    x launch_latency + H2D time for `count * bytes_per_item`.
//!    Classifier-default costs never fire the gate.
//! 3. Measured placement: `CallSiteState::choose_placement` EWMAs
//!    per call site per log2-size bucket - race cold, exploit
//!    warm, re-race on the reprobe cadence.
//!
//! `cpu_args` / `kernel_args` are separate views (host vs device
//! pointers); each side touches only its own. Race, reprobe, and
//! launch-failure fallback run both sides sequentially (kernel
//! first), so the two impls must compute the same result and
//! tolerate running twice - the `hybrid_auto` contract. Every
//! failure lands on the CPU impl.

use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::backend::{
    Backend, BackendError, KernelArg, KernelHandle, backend_by_id, with_backend_by_id,
};
use crate::sched::hazard::{HazardDomain, HazardGuard, ReaderLease, ReaderSlot};
use crate::sched::call_site::{CallSiteState, Placement, caller_site, warm_mark};
use crate::sched::plan::JobPlan;

/// Multiple of the backend's reported launch latency that the
/// estimated total work must clear before the accelerator is
/// considered. The `>= 4x launch latency` rule of thumb documented
/// on [`crate::sched::hybrid::join_hybrid`], as code.
pub const LAUNCH_AMORTIZATION_FACTOR: u64 = 4;

/// Identifier for a registered accelerator-routable op. Returned by
/// [`register_accel_op`]; names that op until [`unregister_accel_op`]
/// removes it, and never names another one after that, because it
/// contains the generation of the slot it was issued for.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AccelOpId {
    index: u32,
    generation: u32,
}

/// CPU implementation of a registered op: invoked with the dispatch
/// `count` and the caller's `cpu_args` view.
type CpuImpl = Arc<dyn Fn(u32, &[KernelArg<'_>]) + Send + Sync>;

struct AccelOp {
    /// The slot generation its id contains.
    generation: u32,
    /// Diagnostic name; also the uniqueness key is not enforced,
    /// two registrations with one name are two distinct ops.
    name: String,
    /// Estimated host-to-device traffic per item in bytes, used by
    /// the static cost gate. Zero for device-resident ops.
    bytes_per_item: u32,
    cpu: CpuImpl,
    /// Per-backend kernel bindings in binding order. A `Vec` rather
    /// than a map so "first bound" is deterministic.
    ///
    /// Replaced whole rather than edited in place: binding happens at
    /// startup and reading happens on every dispatch, so the cost
    /// belongs on the writer. A reader follows the pointer under a
    /// hazard and the replaced list is freed once no reader holds it.
    kernels: AtomicPtr<Bindings>,
}

type Bindings = Vec<(Backend, KernelHandle)>;

impl Drop for AccelOp {
    fn drop(&mut self) {
        // The last reference to the op is going, and a reader protects
        // the list only while it holds one, so nothing can be reading
        // it.
        let list = *self.kernels.get_mut();
        if !list.is_null() {
            // SAFETY: the list came from Box::into_raw and only this op
            // gets to it.
            drop(unsafe { Box::from_raw(list) });
        }
    }
}

/// Ops the table holds at once. A slot an unregistered op left is used
/// again, so this bounds the ops live together rather than the ops a
/// process ever registers. An [`AccelOpId`] contains its slot, so there
/// is no hashing and no probing here.
const MAX_OPS: usize = 1024;

/// Reads that may be in flight at once: one for each thread that has
/// read the table, held until it exits.
const READERS: usize = 256;
/// Unlinked ops and replaced binding lists awaiting a sweep.
const RETIRED: usize = 64;

/// One table slot: the op it holds, the generation its next occupant
/// takes, and its link while it waits on the free list.
struct Slot {
    op: AtomicPtr<Arc<AccelOp>>,
    generation: AtomicU32,
    next_free: AtomicU32,
}

static SLOTS: [Slot; MAX_OPS] = [const {
    Slot {
        op: AtomicPtr::new(core::ptr::null_mut()),
        generation: AtomicU32::new(0),
        next_free: AtomicU32::new(0),
    }
}; MAX_OPS];
/// Slots given out at least once; the ones past it have never held an
/// op.
static HIGH_WATER: AtomicU32 = AtomicU32::new(0);
/// The free list's head: a tag in the high half that every change
/// moves, so a head seen twice is never mistaken for one unchanged, and
/// the slot's index plus one in the low half, zero when empty.
static FREE: AtomicU64 = AtomicU64::new(0);
static OPS: HazardDomain<Arc<AccelOp>, READERS, RETIRED> = HazardDomain::new();
static BINDINGS: HazardDomain<Bindings, READERS, RETIRED> = HazardDomain::new();

thread_local! {
    /// Where this thread publishes in each domain, read on every lookup.
    static OP_SLOT: ReaderSlot<Arc<AccelOp>> = const { ReaderSlot::new() };
    static BINDING_SLOT: ReaderSlot<Bindings> = const { ReaderSlot::new() };
    /// This thread's reader slot in each domain, claimed on its first
    /// read there and released when the thread exits.
    static OP_READER: ReaderLease<Arc<AccelOp>, READERS, RETIRED> = OPS.lease_with(&OP_SLOT);
    static BINDING_READER: ReaderLease<Bindings, READERS, RETIRED> = BINDINGS.lease_with(&BINDING_SLOT);
}

/// What `slot` holds, protected until the guard drops. A dispatch holds one
/// while it runs, and a CPU implementation or kernel that comes back to the
/// table gets a second one.
fn protect_slot(slot: &'static Slot) -> HazardGuard<'static, Arc<AccelOp>, READERS, RETIRED> {
    // SAFETY: a slot holds null or a box, and only `unregister_accel_op`
    // takes a box out, to retire it here. The guards of this module are
    // locals.
    unsafe { OPS.protect_local(&OP_SLOT, &OP_READER, &slot.op) }
}

/// `op`'s binding list, protected the same way.
fn protect_bindings(op: &AccelOp) -> HazardGuard<'_, Bindings, READERS, RETIRED> {
    // SAFETY: the pointer is a box from the registration on.
    // `update_bindings` retires what it replaces, and the last list goes
    // with the op, which the guard borrows.
    unsafe { BINDINGS.protect_local(&BINDING_SLOT, &BINDING_READER, &op.kernels) }
}

/// The op `op` names, while it is registered.
fn live_op(op: AccelOpId) -> Option<Arc<AccelOp>> {
    let slot = SLOTS.get(op.index as usize)?;
    let guard = protect_slot(slot);
    let found = guard
        .get()
        .filter(|held| held.generation == op.generation)
        .map(Arc::clone);
    guard.release_from(&slot.op);
    found
}

fn op_by_id(op: AccelOpId) -> Arc<AccelOp> {
    live_op(op).unwrap_or_else(|| unregistered(op))
}

/// The op `op` names, published until the guard drops, and the slot it
/// was read from, while it is registered.
fn live_guard(
    op: AccelOpId,
) -> Option<(&'static Slot, HazardGuard<'static, Arc<AccelOp>, READERS, RETIRED>)> {
    let slot = SLOTS.get(op.index as usize)?;
    let guard = protect_slot(slot);
    let current = guard.get()?.generation == op.generation;
    current.then_some((slot, guard))
}

fn unregistered(op: AccelOpId) -> ! {
    panic!(
        "AccelOpId {}.{} names no registered op: never issued by register_accel_op, or \
         unregistered since",
        op.index, op.generation
    )
}

/// A free slot's index, if any slot is waiting on the free list.
fn pop_free() -> Option<u32> {
    let mut head = FREE.load(Ordering::Acquire);
    loop {
        let top = head as u32;
        if top == 0 {
            return None;
        }
        let index = top - 1;
        let next = SLOTS[index as usize].next_free.load(Ordering::Relaxed);
        let moved = ((head >> 32).wrapping_add(1) << 32) | u64::from(next);
        match FREE.compare_exchange_weak(head, moved, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return Some(index),
            Err(seen) => head = seen,
        }
    }
}

/// Put `index` on the free list. Its slot holds no op.
fn push_free(index: u32) {
    let mut head = FREE.load(Ordering::Acquire);
    loop {
        SLOTS[index as usize]
            .next_free
            .store(head as u32, Ordering::Relaxed);
        let moved = ((head >> 32).wrapping_add(1) << 32) | u64::from(index + 1);
        match FREE.compare_exchange_weak(head, moved, Ordering::Release, Ordering::Acquire) {
            Ok(_) => return,
            Err(seen) => head = seen,
        }
    }
}

/// Replaces `op`'s binding list by a copy with `edit` applied, and starts
/// again from the newer list when another thread replaced it meanwhile.
fn update_bindings(op: &AccelOp, edit: impl Fn(&mut Bindings)) {
    loop {
        // Held until the exchange. The list is not freed during the copy
        // then, and no newer list has its address when the exchange
        // compares.
        let guard = protect_bindings(op);
        let current = guard.get().expect("a registered op has a binding list");
        let mut next = current.clone();
        edit(&mut next);
        let fresh = Box::into_raw(Box::new(next));
        // SeqCst because this unlink is one of the four operations in the
        // hazard domain's Dekker pair; see HazardDomain::retire for what an
        // AcqRel here would permit.
        let exchanged = op.kernels.compare_exchange(
            core::ptr::from_ref(current).cast_mut(),
            fresh,
            Ordering::SeqCst,
            Ordering::Acquire,
        );
        guard.release_from(&op.kernels);
        match exchanged {
            Ok(replaced) => {
                // SAFETY: the compare-exchange removed it from the only
                // source a reader can read, and it is retired once.
                unsafe { BINDINGS.retire(replaced) };
                return;
            }
            Err(newer) => {
                debug_assert_ne!(newer, fresh, "the new list was never published");
                // SAFETY: never published, so nothing else uses it.
                drop(unsafe { Box::from_raw(fresh) });
            }
        }
    }
}

/// Register an accelerator-routable op: a CPU implementation plus a
/// per-item H2D byte estimate for the cost gate. Kernel bindings
/// attach afterward via [`bind_accel_kernel`] /
/// [`bind_accel_kernel_handle`]; until one is bound, every dispatch
/// of this op runs the CPU implementation.
///
/// # Panics
///
/// When `MAX_OPS` ops are registered at once.
pub fn register_accel_op<F>(name: &str, bytes_per_item: u32, cpu: F) -> AccelOpId
where
    F: Fn(u32, &[KernelArg<'_>]) + Send + Sync + 'static,
{
    let index = pop_free().unwrap_or_else(|| {
        let fresh = HIGH_WATER.fetch_add(1, Ordering::AcqRel);
        assert!(
            (fresh as usize) < MAX_OPS,
            "accel op table holds {MAX_OPS} ops at once, all registered, and registering \
             {name:?} needs one more"
        );
        fresh
    });
    let slot = &SLOTS[index as usize];
    let generation = slot.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
    let op = Arc::new(AccelOp {
        generation,
        name: name.to_string(),
        bytes_per_item,
        cpu: Arc::new(cpu),
        kernels: AtomicPtr::new(Box::into_raw(Box::new(Bindings::new()))),
    });
    // The op is complete before the pointer that publishes it, so a
    // reader that sees a non-null slot sees a whole op. The slot came off
    // the free list or past the high-water mark, so it holds none.
    slot.op
        .store(Box::into_raw(Box::new(op)), Ordering::Release);
    AccelOpId { index, generation }
}

/// Remove the op `op` names. Returns whether it was removed: false when
/// it was never issued or is already gone.
///
/// Its slot is free for the next registration, and `op` never names that
/// one. A dispatch already running keeps the op it started with until
/// it returns; the CPU implementation and every binding are dropped once
/// nothing holds the op.
pub fn unregister_accel_op(op: AccelOpId) -> bool {
    let Some(slot) = SLOTS.get(op.index as usize) else {
        return false;
    };
    let guard = protect_slot(slot);
    let Some(held) = guard.get() else {
        return false;
    };
    if held.generation != op.generation {
        guard.release_from(&slot.op);
        return false;
    }
    let expected = held as *const Arc<AccelOp> as *mut Arc<AccelOp>;
    // The guard stays held across the exchange so `expected` cannot be
    // freed and its address taken by a later registration in this slot.
    // SeqCst because this unlink is one of the four operations in the
    // hazard domain's Dekker pair; see HazardDomain::retire.
    let exchanged =
        slot.op
            .compare_exchange(expected, core::ptr::null_mut(), Ordering::SeqCst, Ordering::Acquire);
    match exchanged {
        Ok(removed) => {
            drop(guard);
            // SAFETY: the exchange removed it from the only source a
            // reader reads, and it is retired once.
            unsafe { OPS.retire(removed) };
            push_free(op.index);
            true
        }
        // Another unregister unlinked it first, and that one's sweep may
        // have found it published here.
        Err(_moved_on) => {
            guard.release_from(&slot.op);
            false
        }
    }
}

/// Compile-and-bind: register `source` (backend-native kernel text,
/// e.g. PTX) under `entry` with the backend registered as `backend`,
/// and bind the resulting handle to `op`. Returns
/// [`BackendError::DeviceUnavailable`] when no such backend is
/// registered.
pub fn bind_accel_kernel(
    op: AccelOpId,
    backend: Backend,
    entry: &str,
    source: &[u8],
) -> Result<(), BackendError> {
    let be = backend_by_id(&backend).ok_or(BackendError::DeviceUnavailable(backend))?;
    let handle = be.register_kernel(entry, source)?;
    bind_accel_kernel_handle(op, backend, handle);
    Ok(())
}

/// Bind an already-registered kernel handle to `op` for `backend`.
/// For kernels the caller registered directly (or a custom backend
/// whose handles come from elsewhere). Rebinding the same backend
/// replaces the previous handle.
pub fn bind_accel_kernel_handle(op: AccelOpId, backend: Backend, handle: KernelHandle) {
    let op = op_by_id(op);
    update_bindings(&op, |bindings| {
        match bindings.iter_mut().find(|(b, _)| *b == backend) {
            Some(slot) => slot.1 = handle,
            None => bindings.push((backend, handle)),
        }
    });
}

/// The accelerator this op would route to right now, or `None` when
/// every dispatch runs on the CPU (no binding, or no bound backend
/// registered). Resolution order matches [`dispatch_accel`]: the
/// plan hint wins, then the process-global active backend, then the
/// first bound-and-registered backend.
pub fn accel_target(plan: &JobPlan, op: AccelOpId) -> Option<(Backend, KernelHandle)> {
    target_of(plan, &op_by_id(op))
}

/// [`accel_target`] for an op already looked up.
fn target_of(plan: &JobPlan, op: &AccelOp) -> Option<(Backend, KernelHandle)> {
    let guard = protect_bindings(op);
    // The list is installed when the op is registered, so an absent
    // one cannot happen, unlike an empty binding set, and either
    // way it routes to the CPU.
    let bound = guard.get()?;
    let bound_and_registered = |b: Backend| -> Option<(Backend, KernelHandle)> {
        let handle = bound.iter().find(|(k, _)| *k == b).map(|(_, h)| *h)?;
        with_backend_by_id(&b, |_| ())?;
        Some((b, handle))
    };
    if let Some(hint) = plan.backend_hint
        && let Some(found) = bound_and_registered(hint)
    {
        return Some(found);
    }
    let active = crate::sched::adaptive_backend::active_backend_id();
    if active != Backend::Cpu
        && let Some(found) = bound_and_registered(active)
    {
        return Some(found);
    }
    bound
        .iter()
        .find(|(b, _)| with_backend_by_id(b, |_| ()).is_some())
        .map(|(b, h)| (*b, *h))
}

/// Static cost-gate verdict for one dispatch. `None` when the plan
/// has no authoritative per-item cost (classifier defaults are
/// hints, not measurements); `Some(false)` when the estimated total
/// work cannot amortize the accelerator's launch latency plus the
/// H2D transfer for `count * bytes_per_item`.
pub(crate) fn cost_gate_pass(
    plan: &JobPlan,
    caps: &crate::backend::BackendCapabilities,
    count: u32,
    bytes_per_item: u32,
) -> Option<bool> {
    if !plan.estimated_per_item_ns_explicit {
        return None;
    }
    let per_item = plan.estimated_per_item_ns? as u64;
    let est_total_ns = per_item.saturating_mul(count as u64);
    let launch_ns =
        LAUNCH_AMORTIZATION_FACTOR.saturating_mul(caps.launch_latency_ns as u64);
    let bytes = (count as u64).saturating_mul(bytes_per_item as u64);
    let h2d_ns = bytes
        .saturating_mul(1_000_000_000)
        .checked_div(caps.h2d_bw_bytes_per_sec)
        .unwrap_or(0);
    Some(est_total_ns >= launch_ns.saturating_add(h2d_ns))
}

/// Outcome of one [`dispatch_accel`] call, for telemetry and tests.
#[derive(Debug, Clone)]
pub struct AccelReport {
    /// The placement set from the call site's measurements. [`Placement::Race`]
    /// means both sides ran and both samples were recorded.
    pub placement: Placement,
    /// The accelerator that was resolved for this dispatch, whether
    /// or not it ended up running. `None` when every path was CPU.
    pub backend: Option<Backend>,
    /// Wall time of the CPU implementation when it ran.
    pub cpu_ns: Option<u64>,
    /// End-to-end wall time of the kernel dispatch when it ran and
    /// succeeded (queueing + execution via
    /// [`crate::backend::DispatchBackend::dispatch_kernel_sync`]).
    pub backend_ns: Option<u64>,
    /// The static cost gate rejected the accelerator for this
    /// dispatch; the CPU implementation ran without a placement
    /// sample being recorded against the backend.
    pub gate_blocked: bool,
    /// A kernel launch was attempted and failed; the CPU
    /// implementation covered the dispatch.
    pub fell_back: bool,
    /// The launch error behind `fell_back`, rendered with `Debug`.
    pub fallback_error: Option<String>,
}

/// Route one dispatch of a registered op to the CPU implementation
/// or a bound accelerator kernel, per the three steps in the
/// module docs. `cpu_args` is passed to the CPU implementation;
/// `kernel_args` to [`crate::backend::DispatchBackend::dispatch_kernel_sync`]. The
/// call blocks until whichever side ran has completed.
///
/// The per-call-site measured state keys on the caller's source
/// location (`#[track_caller]`), or on the plan's explicit site when
/// [`JobPlan::with_site`](crate::sched::JobPlan::with_site) attached
/// one.
///
/// # Panics
///
/// Panics on an `op` id that [`register_accel_op`] never issued, or
/// one [`unregister_accel_op`] has removed.
#[track_caller]
pub fn dispatch_accel(
    plan: &JobPlan,
    op: AccelOpId,
    count: u32,
    cpu_args: &[KernelArg<'_>],
    kernel_args: &[KernelArg<'_>],
) -> AccelReport {
    // The op stays published for the whole dispatch, so dispatching
    // threads write no line they share.
    let (slot, guard) = live_guard(op).unwrap_or_else(|| unregistered(op));
    let held_op = guard
        .get()
        .expect("live_guard returns only a guard holding the op");
    let held: *const Arc<AccelOp> = held_op;
    let site = match plan.site {
        Some(site) => site,
        None => caller_site(),
    }
    .get();
    let report = dispatch_op(plan, held_op, site, count, cpu_args, kernel_args);
    drop(guard);
    // An unregister while this ran left the op to a later sweep, since
    // this dispatch had it published; sweeping here drops its CPU
    // implementation and bindings once the last dispatch returns. The
    // reader fence orders the guard's clear before this load against the
    // unregister's SeqCst unlink and sweep: either this load sees the
    // unlink, or that sweep saw the slot already clear.
    crate::sched::hazard::reader_fence();
    if !core::ptr::eq(slot.op.load(Ordering::SeqCst), held) {
        OPS.sweep();
    }
    report
}

/// One dispatch of an op held published, routed as [`dispatch_accel`]
/// documents.
fn dispatch_op(
    plan: &JobPlan,
    op: &AccelOp,
    site: &'static CallSiteState,
    count: u32,
    cpu_args: &[KernelArg<'_>],
    kernel_args: &[KernelArg<'_>],
) -> AccelReport {
    let run_cpu = |record: bool| -> u64 {
        let mark = warm_mark();
        let t0 = Instant::now();
        (op.cpu)(count, cpu_args);
        let ns = t0.elapsed().as_nanos() as u64;
        if record {
            site.record_placement_warm(mark, count, Some(ns), None);
        }
        ns
    };

    let unrouted = || AccelReport {
        placement: Placement::Cpu,
        backend: None,
        cpu_ns: Some(run_cpu(true)),
        backend_ns: None,
        gate_blocked: false,
        fell_back: false,
        fallback_error: None,
    };
    let Some((backend_id, handle)) = target_of(plan, op) else {
        return unrouted();
    };
    // The backend is lent for the whole dispatch, so dispatching threads
    // write no count they share. One unregistered since target_of found it
    // leaves the dispatch to the CPU, as an op with no target does.
    with_backend_by_id(&backend_id, |backend| {
        if cost_gate_pass(plan, &backend.capabilities(), count, op.bytes_per_item)
            == Some(false)
        {
            let cpu_ns = run_cpu(true);
            return AccelReport {
                placement: Placement::Cpu,
                backend: Some(backend_id),
                cpu_ns: Some(cpu_ns),
                backend_ns: None,
                gate_blocked: true,
                fell_back: false,
                fallback_error: None,
            };
        }

        let run_kernel = || -> Result<u64, BackendError> {
            let t0 = Instant::now();
            backend.dispatch_kernel_sync(handle, count, kernel_args)?;
            Ok(t0.elapsed().as_nanos() as u64)
        };

        let device = || crate::sched::call_site::device_key(backend_id);
        match site.choose_placement_on(count, device) {
            Placement::Cpu => {
                let cpu_ns = run_cpu(true);
                AccelReport {
                    placement: Placement::Cpu,
                    backend: Some(backend_id),
                    cpu_ns: Some(cpu_ns),
                    backend_ns: None,
                    gate_blocked: false,
                    fell_back: false,
                    fallback_error: None,
                }
            }
            Placement::Backend => {
                let mark = warm_mark();
                match run_kernel() {
                    Ok(ns) => {
                        site.record_placement_warm(mark, count, None, Some(ns));
                        AccelReport {
                            placement: Placement::Backend,
                            backend: Some(backend_id),
                            cpu_ns: None,
                            backend_ns: Some(ns),
                            gate_blocked: false,
                            fell_back: false,
                            fallback_error: None,
                        }
                    }
                    Err(e) => {
                        let cpu_ns = run_cpu(true);
                        AccelReport {
                            placement: Placement::Cpu,
                            backend: Some(backend_id),
                            cpu_ns: Some(cpu_ns),
                            backend_ns: None,
                            gate_blocked: false,
                            fell_back: true,
                            fallback_error: Some(format!("{e:?}")),
                        }
                    }
                }
            }
            Placement::Race => {
                // Sequential on purpose: the two sides may share logical
                // state through their argument views, and sequencing
                // (kernel, then CPU) keeps the race sound under the
                // idempotency contract without demanding disjoint
                // buffers from every op.
                let mark = warm_mark();
                let kernel_outcome = run_kernel();
                let cpu_ns = run_cpu(false);
                match kernel_outcome {
                    Ok(dev_ns) => {
                        site.record_placement_warm_on(mark, count, Some(cpu_ns), Some(dev_ns), device);
                        AccelReport {
                            placement: Placement::Race,
                            backend: Some(backend_id),
                            cpu_ns: Some(cpu_ns),
                            backend_ns: Some(dev_ns),
                            gate_blocked: false,
                            fell_back: false,
                            fallback_error: None,
                        }
                    }
                    Err(e) => {
                        site.record_placement_warm(mark, count, Some(cpu_ns), None);
                        AccelReport {
                            placement: Placement::Cpu,
                            backend: Some(backend_id),
                            cpu_ns: Some(cpu_ns),
                            backend_ns: None,
                            gate_blocked: false,
                            fell_back: true,
                            fallback_error: Some(format!("{e:?}")),
                        }
                    }
                }
            }
        }
    })
    .unwrap_or_else(unrouted)
}

/// Diagnostic name of a registered op.
pub fn accel_op_name(op: AccelOpId) -> String {
    op_by_id(op).name.clone()
}

/// One registered op, as [`registered_accel_ops`] returns it.
#[derive(Clone, Debug)]
pub struct RegisteredAccelOp {
    /// The id, usable with [`accel_target`] and [`dispatch_accel`] while
    /// the op stays registered.
    pub op: AccelOpId,
    /// The name it registered under.
    pub name: String,
    /// Bytes each item moves, which the gate reads to check whether
    /// a transfer is worth making.
    pub bytes_per_item: u32,
    /// Every backend this op has a kernel bound on. Empty means every
    /// dispatch of it runs the CPU implementation.
    pub kernels: Vec<Backend>,
}

/// Every op registered in this process, in the order they registered.
///
/// The registry is private and an `AccelOpId` cannot be constructed
/// from a number, so without this a caller holding no id from
/// [`register_accel_op`] has no way to get to an op at all - which is
/// the position anything inspecting the process from outside is in,
/// including a binding.
///
/// It copies as it walks and holds nothing a dispatch might want. Not
/// on any dispatch path: the routing in [`dispatch_accel`] gets to an
/// op by its slot and never enumerates.
///
/// An op registered in a slot the walk has passed is not in the result,
/// nor is one unregistered before the walk gets to it. An op the walk
/// reports was registered when it was read.
pub fn registered_accel_ops() -> Vec<RegisteredAccelOp> {
    let seen = (HIGH_WATER.load(Ordering::Acquire) as usize).min(MAX_OPS);
    let mut out = Vec::new();
    for (index, slot) in SLOTS[..seen].iter().enumerate() {
        let guard = protect_slot(slot);
        let found = guard.get().map(Arc::clone);
        guard.release_from(&slot.op);
        let Some(op) = found else {
            continue;
        };
        let kernels = match protect_bindings(&op).get() {
            Some(bindings) => bindings.iter().map(|(backend, _)| *backend).collect(),
            None => Vec::new(),
        };
        out.push(RegisteredAccelOp {
            op: AccelOpId {
                index: index as u32,
                generation: op.generation,
            },
            name: op.name.clone(),
            bytes_per_item: op.bytes_per_item,
            kernels,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendCapabilities, DispatchBackend, register_backend};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Stub accelerator: counts kernel dispatches, optional
    /// simulated failure.
    struct StubAccel {
        id: Backend,
        caps: BackendCapabilities,
        kernel_calls: AtomicU32,
        fail: bool,
    }

    impl DispatchBackend for StubAccel {
        fn id(&self) -> Backend {
            self.id
        }
        fn capabilities(&self) -> BackendCapabilities {
            self.caps
        }
        fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}
        fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
            work();
        }
        fn register_kernel(
            &self,
            _name: &str,
            _source: &[u8],
        ) -> Result<KernelHandle, BackendError> {
            Ok(KernelHandle(0xACCE1))
        }
        fn dispatch_kernel(
            &self,
            _handle: KernelHandle,
            _count: u32,
            _args: &[KernelArg<'_>],
        ) -> Result<(), BackendError> {
            if self.fail {
                return Err(BackendError::Launch("stub failure".into()));
            }
            self.kernel_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    fn fast_caps() -> BackendCapabilities {
        BackendCapabilities {
            simt_width: 32,
            max_threads_in_flight: 4096,
            launch_latency_ns: 1_000,
            h2d_bw_bytes_per_sec: 10_000_000_000,
        }
    }

    #[test]
    fn unbound_op_runs_cpu() {
        let cpu_calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_calls);
        let op = register_accel_op("unbound", 4, move |_n, _a| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        let plan = JobPlan::bare(0, 64);
        let report = dispatch_accel(&plan, op, 64, &[], &[]);
        assert_eq!(report.placement, Placement::Cpu);
        assert!(report.backend.is_none());
        assert_eq!(cpu_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cold_bucket_races_then_warm_exploits_faster_backend() {
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7001),
            caps: fast_caps(),
            kernel_calls: AtomicU32::new(0),
            fail: false,
        });
        register_backend(Arc::clone(&stub) as _);
        let cpu_calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_calls);
        let op = register_accel_op("race_then_exploit", 4, move |_n, _a| {
            c.fetch_add(1, Ordering::SeqCst);
            // The slow side: the stub kernel returns immediately, so
            // the EWMA must record Backend as the winner.
            std::thread::sleep(std::time::Duration::from_millis(3));
        });
        bind_accel_kernel(op, Backend::Custom(0x7001), "k", b"")
            .expect("stub registers any kernel");
        let plan = JobPlan::bare(0, 4096).with_backend(Backend::Custom(0x7001));

        // A cold bucket races until each side has two recorded samples; a
        // race timed across the pool's start or a calibration draw in
        // this process is not recorded and races again.
        // One call expression, so every dispatch below records its
        // measurements at one site.
        let dispatch = || dispatch_accel(&plan, op, 4096, &[], &[]);
        let mut races = 0u32;
        let mut report = dispatch();
        assert_eq!(report.placement, Placement::Race, "cold bucket races");
        while report.placement == Placement::Race {
            races += 1;
            report = dispatch();
        }
        assert!(races >= 2, "two samples a side before an estimate; raced {races}");
        assert_eq!(report.placement, Placement::Backend, "warm bucket exploits");
        // The races above count toward the re-probe ticks, one every 32nd
        // call, and a tick races once in the sides' ratio of them, which is
        // far above one here, so these seven calls run at most one race.
        let mut reprobes = 0u32;
        for _ in 0..7 {
            let r = dispatch();
            match r.placement {
                Placement::Backend => {}
                Placement::Race => reprobes += 1,
                other => panic!("warm bucket exploits, and this one placed {other:?}"),
            }
        }
        assert!(reprobes <= 1, "at most one re-probe race in these seven calls, and they had {reprobes}");
        assert_eq!(cpu_calls.load(Ordering::SeqCst), races + reprobes, "CPU ran only in the races");
        assert_eq!(stub.kernel_calls.load(Ordering::SeqCst), races + 8);
    }

    #[test]
    fn each_call_line_records_its_measurements_at_a_site_of_its_own() {
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7006),
            caps: fast_caps(),
            kernel_calls: AtomicU32::new(0),
            fail: false,
        });
        register_backend(Arc::clone(&stub) as _);
        let op = register_accel_op("site_per_line", 4, |_n, _a| {
            std::thread::sleep(std::time::Duration::from_millis(1));
        });
        bind_accel_kernel(op, Backend::Custom(0x7006), "k", b"").expect("stub binds");
        let plan = JobPlan::bare(0, 2048).with_backend(Backend::Custom(0x7006));

        // Every call through this one expression gets to the same site, so
        // its bucket races until it is warm and then exploits. No race
        // counts while another test measures the dispatch cost.
        let mut placements = Vec::new();
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while std::time::Instant::now() < limit {
            let placement = dispatch_accel(&plan, op, 2048, &[], &[]).placement;
            placements.push(placement);
            if placement == Placement::Backend {
                break;
            }
        }
        assert_eq!(placements[0], Placement::Race, "a line's first call races");
        assert_eq!(
            placements.last(),
            Some(&Placement::Backend),
            "the line's bucket warms: {placements:?}"
        );

        // A call on another line gets to a site of its own, cold at that bucket.
        let other = dispatch_accel(&plan, op, 2048, &[], &[]).placement;
        assert_eq!(other, Placement::Race, "another line's first call races at a site of its own");
    }

    #[test]
    fn gate_blocks_work_below_launch_amortization() {
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7002),
            caps: BackendCapabilities {
                launch_latency_ns: 100_000,
                ..fast_caps()
            },
            kernel_calls: AtomicU32::new(0),
            fail: false,
        });
        register_backend(Arc::clone(&stub) as _);
        let cpu_calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_calls);
        let op = register_accel_op("gated", 4, move |_n, _a| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        bind_accel_kernel(op, Backend::Custom(0x7002), "k", b"").expect("stub binds");
        // 100 items at an authoritative 10 ns each = 1 us total,
        // against a 400 us launch-amortization floor.
        let plan = JobPlan::bare(0, 100)
            .with_backend(Backend::Custom(0x7002))
            .with_estimated_per_item_ns(10);
        let r = dispatch_accel(&plan, op, 100, &[], &[]);
        assert!(r.gate_blocked, "gate must reject sub-breakeven work");
        assert_eq!(r.placement, Placement::Cpu);
        assert_eq!(stub.kernel_calls.load(Ordering::SeqCst), 0);
        assert_eq!(cpu_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn active_backend_tag_steers_hintless_dispatch() {
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7004),
            caps: fast_caps(),
            kernel_calls: AtomicU32::new(0),
            fail: false,
        });
        register_backend(Arc::clone(&stub) as _);
        let op = register_accel_op("tag_steered", 4, |_n, _a| {});
        bind_accel_kernel(op, Backend::Custom(0x7004), "k", b"").expect("stub binds");
        let hint_less = JobPlan::bare(0, 4096);

        // The migrate_backend Release-store is the whole steering
        // surface: same tag flip, same visibility contract as the
        // other adaptive axes. Restored to Cpu before the test
        // ends so parallel tests observe the default.
        crate::sched::adaptive_backend::migrate_backend(Backend::Custom(0x7004));
        let steered = accel_target(&hint_less, op);
        crate::sched::adaptive_backend::migrate_backend(Backend::Cpu);
        assert_eq!(
            steered.map(|(b, _)| b),
            Some(Backend::Custom(0x7004)),
            "hint-less resolution must honor the active-backend tag",
        );

        // A hint still wins over the tag, and the first-binding
        // fallback still resolves when the tag names Cpu.
        let hinted = JobPlan::bare(0, 4096).with_backend(Backend::Custom(0x7004));
        assert_eq!(
            accel_target(&hinted, op).map(|(b, _)| b),
            Some(Backend::Custom(0x7004)),
        );
        assert_eq!(
            accel_target(&hint_less, op).map(|(b, _)| b),
            Some(Backend::Custom(0x7004)),
            "first bound-and-registered backend resolves under a Cpu tag",
        );
    }

    #[test]
    fn binding_to_unregistered_backend_stays_cpu() {
        let cpu_calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_calls);
        let op = register_accel_op("ghost_backend", 4, move |_n, _a| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        bind_accel_kernel_handle(op, Backend::Custom(0x7BAD), KernelHandle(1));
        let plan = JobPlan::bare(0, 64);
        let r = dispatch_accel(&plan, op, 64, &[], &[]);
        assert_eq!(r.placement, Placement::Cpu);
        assert!(r.backend.is_none(), "unregistered binding is no target");
        assert_eq!(cpu_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn kernel_failure_falls_back_to_cpu() {
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7003),
            caps: fast_caps(),
            kernel_calls: AtomicU32::new(0),
            fail: true,
        });
        register_backend(Arc::clone(&stub) as _);
        let cpu_calls = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_calls);
        let op = register_accel_op("flaky", 4, move |_n, _a| {
            c.fetch_add(1, Ordering::SeqCst);
        });
        bind_accel_kernel(op, Backend::Custom(0x7003), "k", b"").expect("stub binds");
        let plan = JobPlan::bare(0, 512).with_backend(Backend::Custom(0x7003));
        let r = dispatch_accel(&plan, op, 512, &[], &[]);
        assert!(r.fell_back, "launch failure must be covered by CPU");
        assert_eq!(r.placement, Placement::Cpu);
        assert_eq!(cpu_calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cost_gate_math() {
        let plan = JobPlan::bare(0, 1000).with_estimated_per_item_ns(1000);
        let caps = fast_caps();
        // 1000 items * 1000 ns = 1 ms >> 4 us launch + tiny H2D.
        assert_eq!(cost_gate_pass(&plan, &caps, 1000, 4), Some(true));
        // Non-authoritative plan: no verdict.
        let hint_less = JobPlan::bare(0, 1000);
        assert_eq!(cost_gate_pass(&hint_less, &caps, 1000, 4), None);
        // Huge per-item H2D swamps the estimate.
        let heavy_bytes = cost_gate_pass(&plan, &caps, 1000, u32::MAX);
        assert_eq!(heavy_bytes, Some(false));
    }

    #[test]
    fn accel_op_name_round_trips() {
        let op = register_accel_op("named_op", 0, |_n, _a| {});
        assert_eq!(accel_op_name(op), "named_op");
    }

    #[test]
    fn the_registry_lists_an_op_with_its_bytes_and_its_bindings() {
        // The registry is process-wide and every other test in this
        // file registers into it, so this asserts about its own op by
        // name rather than about the vector's length or its last
        // entry, either of which would depend on test order.
        let op = register_accel_op("listed_op", 12, |_n, _a| {});
        let listed = registered_accel_ops();

        let mine = listed
            .iter()
            .find(|r| r.name == "listed_op")
            .expect("an op that registered is in the registry");
        assert_eq!(mine.op, op, "the id listed is the id register returned");
        assert_eq!(mine.bytes_per_item, 12);
        assert!(
            mine.kernels.is_empty(),
            "an op with nothing bound reports no kernels, which is what says every \
             dispatch of it runs the CPU implementation"
        );

        // And a binding shows up, so the column is not always empty.
        let stub = Arc::new(StubAccel {
            id: Backend::Custom(0x7005),
            caps: BackendCapabilities::cpu_defaults(),
            kernel_calls: AtomicU32::new(0),
            fail: false,
        });
        register_backend(Arc::clone(&stub) as _);
        bind_accel_kernel(op, Backend::Custom(0x7005), "k", b"").expect("stub binds");

        let after = registered_accel_ops();
        let mine = after
            .iter()
            .find(|r| r.name == "listed_op")
            .expect("still registered");
        assert_eq!(mine.kernels, vec![Backend::Custom(0x7005)]);
    }

    #[test]
    fn an_unregistered_op_is_gone_and_its_id_names_nothing() {
        let op = register_accel_op("unregistered_op", 0, |_n, _a| {});
        assert!(unregister_accel_op(op));
        assert!(!unregister_accel_op(op), "a second removal finds nothing");
        assert!(!registered_accel_ops().iter().any(|r| r.op == op));
        let stale = std::panic::catch_unwind(|| accel_op_name(op));
        assert!(stale.is_err(), "a removed id is refused, never matched to another op");
    }

    #[test]
    fn a_reused_slot_never_resolves_the_id_it_held_before() {
        let first = register_accel_op("reuse_first", 0, |_n, _a| {});
        assert!(unregister_accel_op(first));
        let second = register_accel_op("reuse_second", 0, |_n, _a| {});
        assert!(live_op(first).is_none());
        assert_eq!(accel_op_name(second), "reuse_second");
        if second.index == first.index {
            assert_ne!(second.generation, first.generation);
        }
        assert!(unregister_accel_op(second));
    }

    #[test]
    fn a_dispatch_in_flight_keeps_its_op_while_it_is_unregistered() {
        let mine = Arc::new(core::sync::atomic::AtomicU64::new(u64::MAX));
        let slot = Arc::clone(&mine);
        let ran = Arc::new(AtomicU32::new(0));
        let count = Arc::clone(&ran);
        let op = register_accel_op("self_removing", 0, move |_n, _a| {
            let me = AccelOpId {
                index: (slot.load(Ordering::SeqCst) >> 32) as u32,
                generation: slot.load(Ordering::SeqCst) as u32,
            };
            assert!(unregister_accel_op(me), "the op removes itself mid-dispatch");
            // The closure and what it captured are still alive here,
            // because the dispatch holds the op.
            count.fetch_add(1, Ordering::SeqCst);
        });
        mine.store((u64::from(op.index) << 32) | u64::from(op.generation), Ordering::SeqCst);
        let report = dispatch_accel(&JobPlan::bare(0, 1), op, 1, &[], &[]);
        assert_eq!(report.placement, Placement::Cpu);
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        assert!(live_op(op).is_none());
    }

    /// The outer op is still held after a dispatch inside it: removed then,
    /// it keeps what its closure captured until its own dispatch returns.
    #[test]
    fn a_dispatch_inside_a_dispatch_keeps_the_outer_op() {
        let inner = register_accel_op("nested_inner", 0, |_n, _a| {});
        let id = Arc::new(AtomicU64::new(0));
        let captured = Arc::new(());
        let (own_id, held) = (Arc::clone(&id), Arc::clone(&captured));
        let outer = register_accel_op("nested_outer", 0, move |_n, _a| {
            let report = dispatch_accel(&JobPlan::bare(0, 1), inner, 1, &[], &[]);
            assert_eq!(report.placement, Placement::Cpu);
            let own = own_id.load(Ordering::SeqCst);
            let own = AccelOpId { index: (own >> 32) as u32, generation: own as u32 };
            assert!(unregister_accel_op(own));
            assert_eq!(Arc::strong_count(&held), 2, "the dispatch holds its op");
        });
        id.store((u64::from(outer.index) << 32) | u64::from(outer.generation), Ordering::SeqCst);
        let report = dispatch_accel(&JobPlan::bare(0, 1), outer, 1, &[], &[]);
        assert_eq!(report.placement, Placement::Cpu);
        // Another test that lists the ops now can hold this one for a moment.
        let since = Instant::now();
        while Arc::strong_count(&captured) > 1 {
            assert!(since.elapsed().as_secs() < 30, "the op was never dropped");
            std::thread::yield_now();
        }
        assert!(unregister_accel_op(inner));
    }

    /// Two threads bind kernels to one op while a third one reads its
    /// bindings. No binding is lost.
    #[test]
    fn two_threads_that_bind_at_once_keep_every_binding() {
        const EACH: u32 = if cfg!(miri) { 12 } else { 200 };
        let op = register_accel_op("two_binders", 0, |_n, _a| {});
        let bound = || {
            registered_accel_ops()
                .into_iter()
                .find(|row| row.op == op)
                .expect("the op is registered")
                .kernels
        };
        std::thread::scope(|scope| {
            for thread in 0..2 {
                scope.spawn(move || {
                    for i in 0..EACH {
                        let backend = Backend::Custom(0x9_0000 + thread * EACH + i);
                        bind_accel_kernel_handle(op, backend, KernelHandle(1));
                    }
                });
            }
            scope.spawn(|| {
                let mut seen = 0;
                while seen < 2 * EACH as usize {
                    let now = bound().len();
                    assert!(now >= seen, "a binding was lost");
                    seen = now;
                }
            });
        });
        assert_eq!(bound().len(), 2 * EACH as usize);
        assert!(unregister_accel_op(op));
    }

    #[test]
    fn every_listed_id_resolves_to_the_name_it_was_listed_under() {
        // The id is an index into a private vector, so a listing that
        // paired the wrong id with a name would be undetectable from
        // outside and would send every later accel_target and
        // dispatch_accel at the wrong op.
        let a = register_accel_op("paired_a", 1, |_n, _a| {});
        let b = register_accel_op("paired_b", 2, |_n, _a| {});
        let listed = registered_accel_ops();
        assert!(listed.iter().any(|r| r.op == a) && listed.iter().any(|r| r.op == b));
        for row in listed {
            // Tests beside this one unregister their own ops, and an op
            // removed after the listing rightly resolves to nothing.
            if let Some(op) = live_op(row.op) {
                assert_eq!(
                    op.name, row.name,
                    "the id listed for {} resolves to a different op",
                    row.name
                );
            }
        }
    }
}
