//! Process-global backend registry. Consumers call
//! [`register_backend`] at startup; routing helpers
//! (`JobPlan::pick_backend`, `sched::join_hybrid`) look up via
//! [`backend_by_id`]; debug / observability paths walk via
//! [`backends`].
//!
//! The registry stores `Arc<dyn DispatchBackend>` keyed by
//! [`Backend`]. Multiple instances of the same class are
//! distinguished by their `device_id` so a multi-GPU host can host
//! several CUDA backends.
//!
//! The CPU backend ([`crate::backend::cpu::CpuBackend`]) is
//! auto-registered on first access; consumers never have to
//! register it manually. [`cpu_backend`] returns the canonical
//! shared `Arc` for it.
//!
//! A backend that is replaced or removed is not leaked. The registry's
//! reference goes to a hazard domain and is dropped once no lookup is
//! still cloning through it, so a backend nothing else holds is dropped
//! then, with whatever its `Drop` releases: a CUDA backend's worker
//! thread and its context.

use core::sync::atomic::{AtomicPtr, Ordering};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use crate::backend::{Backend, BackendRef, CpuBackend, DispatchBackend};
use crate::sched::hazard::{HazardDomain, HazardGuard, ReaderLease, ReaderSlot};
use crate::sched::set_once::FlagOnce;

/// Slot count of the backend table. One slot per distinct [`Backend`]
/// id, which is the CPU plus one per device per accelerator class, so
/// sixty-four leaves a multi-GPU host far from the edge. Registration
/// replaces rather than appends, so the population does not grow with
/// the number of hot-swaps.
const SLOTS: usize = 64;
const MASK: usize = SLOTS - 1;

/// One registered id and whatever is currently installed under it.
///
/// The id is written once, when the entry claims its slot. The
/// implementation behind it is replaceable and removable, so it is
/// accessed through a pointer a reader protects and a registrar swaps;
/// null means nothing is registered under the id now.
struct Entry {
    id: Backend,
    current: AtomicPtr<BackendRef>,
}

/// Open-addressed, insert-once table of entries, one per distinct id
/// ever registered. An entry is never freed, so a non-null slot is a
/// complete entry and a reader needs one atomic load per probe and no
/// lock; what an entry holds is what comes and goes.
static TABLE: [AtomicPtr<Entry>; SLOTS] = [const { AtomicPtr::new(core::ptr::null_mut()) }; SLOTS];

/// Lookups that may be cloning a backend at once: one for each thread
/// that has looked one up, held until it exits.
const READERS: usize = 256;

/// Replaced or removed references awaiting a sweep. Registration is a
/// startup act, so a handful at a time is the churn this sees.
const RETIRED: usize = 64;

/// The references a lookup may be cloning through.
static DOMAIN: HazardDomain<BackendRef, READERS, RETIRED> = HazardDomain::new();

thread_local! {
    /// Where this thread publishes in the domain, read on every lookup.
    static SLOT: ReaderSlot<BackendRef> = const { ReaderSlot::new() };
    /// This thread's reader slot, claimed on its first lookup and
    /// released when the thread exits.
    static READER: ReaderLease<BackendRef, READERS, RETIRED> = DOMAIN.lease_with(&SLOT);
}

/// What `entry` holds, protected until the guard drops. While
/// [`with_backend_by_id`] runs a caller's code, that thread's lookups get
/// guards of their own.
fn protect(entry: &'static Entry) -> HazardGuard<'static, BackendRef, READERS, RETIRED> {
    // SAFETY: an entry holds null or a box, and `replace` and
    // `unregister_backend` retire here what they take out of it. The guards
    // of this module are locals.
    unsafe { DOMAIN.protect_local(&SLOT, &READER, &entry.current) }
}

/// Put `fresh` in `entry` and retire what it replaced.
fn replace(entry: &Entry, fresh: *mut BackendRef) {
    // SeqCst because this unlink is one of the four operations in the
    // hazard domain's Dekker pair; see HazardDomain::retire.
    let previous = entry.current.swap(fresh, Ordering::SeqCst);
    // SAFETY: the swap removed it from the only source a lookup reads,
    // and it is retired once.
    unsafe { DOMAIN.retire(previous) };
}

/// Set once the CPU backend's default is installed. First accesses that
/// meet each install it only where nothing is installed under
/// [`Backend::Cpu`], so only one default is installed and a backend registered under
/// that id first is never replaced by it.
static CPU_READY: FlagOnce = FlagOnce::new();

/// A multiply-shift hasher for the table's keys: each word rotates the
/// state, is xored in, and the result is multiplied by the golden-ratio
/// constant, so the top bits depend on every word.
#[derive(Default)]
struct MulShift(u64);

impl MulShift {
    fn fold(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

impl Hasher for MulShift {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.fold(u64::from(b));
        }
    }
    fn write_u32(&mut self, n: u32) {
        self.fold(u64::from(n));
    }
    fn write_u64(&mut self, n: u64) {
        self.fold(n);
    }
    fn write_isize(&mut self, n: isize) {
        self.fold(n as u64);
    }
    fn write_usize(&mut self, n: usize) {
        self.fold(n as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

fn key_of(id: &Backend) -> u64 {
    let mut h = MulShift::default();
    id.hash(&mut h);
    h.finish()
}

/// The slot a probe for `id` starts at: the key's top bits, as many as
/// index [`SLOTS`], which the multiply has mixed.
fn probe_start(id: &Backend) -> usize {
    (key_of(id) >> (u64::BITS - SLOTS.trailing_zeros())) as usize
}

/// The entry for `id`, with the probe stopping at the first empty
/// slot, which is where an insert for this id would go.
fn find(id: &Backend) -> Option<&'static Entry> {
    let mut idx = probe_start(id);
    for _ in 0..SLOTS {
        let p = TABLE[idx].load(Ordering::Acquire);
        if p.is_null() {
            return None;
        }
        // SAFETY: a non-null slot holds a leaked Entry that is never
        // freed, moved or rehashed.
        let entry = unsafe { &*p };
        if entry.id == *id {
            return Some(entry);
        }
        idx = (idx + 1) & MASK;
    }
    None
}

/// Install `b` under `id`, replacing whatever was there. The replaced
/// reference is retired, so it is dropped once no lookup is cloning
/// through it.
fn install(id: Backend, b: BackendRef) {
    let fresh = Box::into_raw(Box::new(b));
    if let Some(entry) = find(&id) {
        replace(entry, fresh);
        return;
    }
    let mut prepared: Option<&'static Entry> = None;
    let mut idx = probe_start(&id);
    for _ in 0..SLOTS {
        let p = TABLE[idx].load(Ordering::Acquire);
        if p.is_null() {
            let entry = *prepared.get_or_insert_with(|| {
                &*Box::leak(Box::new(Entry {
                    id,
                    current: AtomicPtr::new(fresh),
                }))
            });
            let node = entry as *const Entry as *mut Entry;
            match TABLE[idx].compare_exchange(
                core::ptr::null_mut(),
                node,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(taken) => {
                    // SAFETY: as in find.
                    let other = unsafe { &*taken };
                    if other.id == id {
                        replace(other, fresh);
                        return;
                    }
                }
            }
        } else {
            // SAFETY: as in find.
            let other = unsafe { &*p };
            if other.id == id {
                replace(other, fresh);
                return;
            }
        }
        idx = (idx + 1) & MASK;
    }
    panic!("backend table full at {SLOTS} distinct ids; {id:?} could not be registered");
}

fn ensure_cpu() {
    CPU_READY.get_or_find(|| {
        let cpu: Arc<dyn DispatchBackend> = Arc::new(CpuBackend::new());
        install_if_absent(Backend::Cpu, cpu);
        true
    });
}

/// Install `b` under `id` only where nothing is installed under `id`,
/// dropping it otherwise.
fn install_if_absent(id: Backend, b: BackendRef) {
    let fresh = Box::into_raw(Box::new(b));
    let mut prepared: Option<&'static Entry> = None;
    let mut idx = probe_start(&id);
    for _ in 0..SLOTS {
        let p = TABLE[idx].load(Ordering::Acquire);
        let existing = if p.is_null() {
            let entry = *prepared.get_or_insert_with(|| {
                &*Box::leak(Box::new(Entry {
                    id,
                    current: AtomicPtr::new(fresh),
                }))
            });
            let node = entry as *const Entry as *mut Entry;
            match TABLE[idx].compare_exchange(
                core::ptr::null_mut(),
                node,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                // SAFETY: as in find.
                Err(taken) => unsafe { &*taken },
            }
        } else {
            // SAFETY: as in find.
            unsafe { &*p }
        };
        if existing.id == id {
            // SeqCst for the reason given in `replace`. A failure means a
            // backend is installed under `id` already, and it stays installed.
            if existing
                .current
                .compare_exchange(core::ptr::null_mut(), fresh, Ordering::SeqCst, Ordering::Acquire)
                .is_err()
            {
                // SAFETY: the exchange failed, so `fresh` was never
                // published and this call alone holds it.
                drop(unsafe { Box::from_raw(fresh) });
            }
            return;
        }
        idx = (idx + 1) & MASK;
    }
    panic!("backend table full at {SLOTS} distinct ids; {id:?} could not be registered");
}

/// Register a backend implementation with the process-global
/// registry. If a backend with the same [`Backend`] id is already
/// registered, this call replaces it. Replacement is the documented
/// hot-swap path for consumer crates that want to install a more
/// capable backend over the default.
pub fn register_backend(b: BackendRef) {
    ensure_cpu();
    let id = b.id();
    install(id, b);
}

/// Remove `b` from the registry, if it is still the backend registered
/// under its id. Returns whether it was removed: false when another
/// backend has replaced it, when it was removed already, or when it is
/// the CPU backend, which is never removed.
///
/// The registry's reference is retired, so `b` is dropped once no
/// lookup is cloning through it and no other holder keeps it.
pub fn unregister_backend(b: &BackendRef) -> bool {
    let id = b.id();
    if id == Backend::Cpu {
        return false;
    }
    let Some(entry) = find(&id) else {
        return false;
    };
    let guard = protect(entry);
    let Some(installed) = guard.get() else {
        return false;
    };
    if !Arc::ptr_eq(installed, b) {
        return false;
    }
    let expected = installed as *const BackendRef as *mut BackendRef;
    // The guard stays held across the exchange, so `expected` cannot be
    // freed and its address reused by a later registration of another
    // backend, which the exchange would then remove in its place.
    // SeqCst for the reason given in `replace`. A failure means a
    // registration or another removal moved the entry on since the
    // check, and what it holds now is not `b`.
    let exchanged = entry.current.compare_exchange(
        expected,
        core::ptr::null_mut(),
        Ordering::SeqCst,
        Ordering::Acquire,
    );
    drop(guard);
    match exchanged {
        Ok(removed) => {
            // SAFETY: the exchange removed it from the only source a
            // lookup reads, and it is retired once.
            unsafe { DOMAIN.retire(removed) };
            true
        }
        Err(_moved_on) => false,
    }
}

/// Run `f` on the backend registered under `id`, lent for the call
/// instead of cloned, so the call leaves the backend's shared count
/// alone. `None` if no backend with that exact id (including matching
/// `device_id`) is registered. A lookup `f` makes, itself or through the
/// backend it calls, takes a hazard slot of its own. A backend
/// unregistered or replaced while `f` runs is dropped when `f` returns,
/// unless another holder keeps it. A caller that keeps the backend uses
/// [`backend_by_id`].
pub fn with_backend_by_id<R>(id: &Backend, f: impl FnOnce(&BackendRef) -> R) -> Option<R> {
    ensure_cpu();
    let entry = find(id)?;
    // SAFETY: as in `protect`.
    unsafe { DOMAIN.with_local(&SLOT, &READER, &entry.current, |held| held.map(f)) }
}

/// Look up a backend by id. Returns `None` if no backend with that
/// exact id (including matching `device_id`) is registered.
pub fn backend_by_id(id: &Backend) -> Option<BackendRef> {
    ensure_cpu();
    let entry = find(id)?;
    protect(entry).get().cloned()
}

/// Snapshot every registered backend. Useful for telemetry and
/// for the `JobPlan::pick_backend` fallback path that returns the
/// best-available backend when no explicit hint is set.
///
/// Slot order has no meaning, and a registration landing in an
/// earlier slot after the walk has passed it is not in the snapshot,
/// nor is one removed before the walk gets to it. A backend the walk
/// reports was registered at the moment it was read.
pub fn backends() -> Vec<BackendRef> {
    ensure_cpu();
    let mut out = Vec::new();
    for slot in TABLE.iter() {
        let p = slot.load(Ordering::Acquire);
        if p.is_null() {
            continue;
        }
        // SAFETY: as in find.
        let entry = unsafe { &*p };
        if let Some(installed) = protect(entry).get() {
            out.push(Arc::clone(installed));
        }
    }
    out
}

/// Canonical [`Arc`] for the always-available CPU backend.
/// Equivalent to `backend_by_id(&Backend::Cpu).unwrap()`, but
/// infallible: the CPU backend is auto-registered on first access
/// and [`unregister_backend`] refuses to remove it.
pub fn cpu_backend() -> BackendRef {
    backend_by_id(&Backend::Cpu).expect("CPU backend is auto-registered")
}

/// Forces the registry to initialize so the CPU backend is present.
/// Most callers do not need this - any registry access auto-inits.
/// Exposed for explicit-init callers that want predictable startup
/// timing (e.g. registering several consumer backends at program
/// start and observing the registry state right after).
///
/// Returns true once the CPU backend is observable, which is always
/// after this call.
pub fn ensure_default_registered() -> bool {
    backend_by_id(&Backend::Cpu).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{BackendCapabilities, KernelArg, KernelHandle};

    struct StubBackend(Backend);
    impl DispatchBackend for StubBackend {
        fn id(&self) -> Backend {
            self.0
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                simt_width: 32,
                max_threads_in_flight: 1024,
                launch_latency_ns: 10_000,
                h2d_bw_bytes_per_sec: 25_000_000_000,
            }
        }
        fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}
        fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {}
    }

    #[test]
    fn cpu_backend_auto_registers() {
        ensure_default_registered();
        let b = backend_by_id(&Backend::Cpu);
        assert!(b.is_some());
    }

    #[test]
    fn cpu_backend_helper_is_infallible() {
        let cpu = cpu_backend();
        assert_eq!(cpu.id(), Backend::Cpu);
    }

    #[test]
    fn register_then_lookup_round_trip() {
        let stub = Arc::new(StubBackend(Backend::Cuda { device_id: 7 }));
        register_backend(stub);
        let found = backend_by_id(&Backend::Cuda { device_id: 7 });
        assert!(found.is_some());
        assert_eq!(
            found.unwrap().id(),
            Backend::Cuda { device_id: 7 }
        );
    }

    #[test]
    fn distinct_device_ids_register_independently() {
        let a = Arc::new(StubBackend(Backend::Cuda { device_id: 100 }));
        let b = Arc::new(StubBackend(Backend::Cuda { device_id: 101 }));
        register_backend(a);
        register_backend(b);
        assert!(backend_by_id(&Backend::Cuda { device_id: 100 }).is_some());
        assert!(backend_by_id(&Backend::Cuda { device_id: 101 }).is_some());
    }

    #[test]
    fn missing_backend_lookup_returns_none() {
        let res = backend_by_id(&Backend::Custom(999_999));
        assert!(res.is_none());
    }

    #[test]
    fn with_backend_by_id_lends_a_registered_backend_and_returns_none_for_a_missing_one() {
        register_backend(Arc::new(StubBackend(Backend::Custom(0x5103))));
        assert_eq!(with_backend_by_id(&Backend::Custom(0x5103), |b| b.id()), Some(Backend::Custom(0x5103)));
        assert_eq!(with_backend_by_id(&Backend::Custom(999_998), |b| b.id()), None);
    }

    #[test]
    fn a_lookup_inside_with_backend_by_id_reads_the_backend_it_names() {
        register_backend(Arc::new(StubBackend(Backend::Custom(0x5104))));
        let ids = with_backend_by_id(&Backend::Cpu, |outer| {
            let cloned = backend_by_id(&Backend::Custom(0x5104)).map(|b| b.id());
            let lent = with_backend_by_id(&Backend::Custom(0x5104), |b| b.id());
            (outer.id(), cloned, lent)
        });
        assert_eq!(
            ids,
            Some((Backend::Cpu, Some(Backend::Custom(0x5104)), Some(Backend::Custom(0x5104)))),
            "a clone and a nested lend inside a lend each read their own backend"
        );
    }

    #[test]
    fn backends_snapshot_includes_cpu() {
        let all = backends();
        assert!(all.iter().any(|b| b.id() == Backend::Cpu));
    }

    #[test]
    fn register_replaces_existing_id() {
        let a = Arc::new(StubBackend(Backend::Custom(7777)));
        register_backend(a);
        let b = Arc::new(StubBackend(Backend::Custom(7777)));
        register_backend(b);
        let found = backend_by_id(&Backend::Custom(7777)).unwrap();
        assert_eq!(found.id(), Backend::Custom(7777));
    }

    /// A stub that counts its drops, so a test can see the registry let
    /// go of it.
    struct Counted(Backend, Arc<core::sync::atomic::AtomicU32>);
    impl DispatchBackend for Counted {
        fn id(&self) -> Backend {
            self.0
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::cpu_defaults()
        }
        fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}
        fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {}
    }
    impl Drop for Counted {
        fn drop(&mut self) {
            self.1.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn counted(id: u32) -> (BackendRef, Arc<core::sync::atomic::AtomicU32>) {
        let drops = Arc::new(core::sync::atomic::AtomicU32::new(0));
        (Arc::new(Counted(Backend::Custom(id), Arc::clone(&drops))), drops)
    }

    #[test]
    fn a_replaced_backend_is_dropped_rather_than_leaked() {
        let (first, first_drops) = counted(0x5101);
        register_backend(first);
        let (second, _) = counted(0x5101);
        register_backend(second);
        // The test held no clone of the first, so the registry's
        // reference was its last, and retiring it with no lookup in
        // flight drops it at once.
        assert_eq!(first_drops.load(Ordering::SeqCst), 1);
        assert!(backend_by_id(&Backend::Custom(0x5101)).is_some(), "the second is registered");
    }

    #[test]
    fn unregister_removes_only_the_backend_it_was_given() {
        let (installed, drops) = counted(0x5102);
        register_backend(Arc::clone(&installed));
        let (stranger, _) = counted(0x5102);
        assert!(!unregister_backend(&stranger), "an unregistered value under the same id is refused");
        assert!(backend_by_id(&Backend::Custom(0x5102)).is_some());

        assert!(unregister_backend(&installed));
        assert!(backend_by_id(&Backend::Custom(0x5102)).is_none());
        assert!(!unregister_backend(&installed), "a second removal finds nothing");
        assert!(!backends().iter().any(|b| b.id() == Backend::Custom(0x5102)));

        assert_eq!(drops.load(Ordering::SeqCst), 0, "the test still holds it");
        drop(installed);
        assert_eq!(drops.load(Ordering::SeqCst), 1);

        let (again, _) = counted(0x5102);
        register_backend(again);
        assert!(backend_by_id(&Backend::Custom(0x5102)).is_some(), "the id registers again");
    }

    #[test]
    fn a_backend_unregistered_while_lent_is_dropped_when_the_lend_returns() {
        let (lent, drops) = counted(0x5105);
        register_backend(lent);
        let removed = with_backend_by_id(&Backend::Custom(0x5105), |b| {
            let removed = unregister_backend(b);
            assert_eq!(drops.load(Ordering::SeqCst), 0, "the lend keeps it while the closure runs");
            removed
        });
        assert_eq!(removed, Some(true), "the lent backend was the registered one");
        assert_eq!(drops.load(Ordering::SeqCst), 1, "the lend's return dropped it");
        assert!(backend_by_id(&Backend::Custom(0x5105)).is_none());
    }

    #[test]
    fn an_install_if_absent_never_replaces_what_is_installed() {
        let (first, first_drops) = counted(0x5106);
        install_if_absent(Backend::Custom(0x5106), Arc::clone(&first));
        let (second, second_drops) = counted(0x5106);
        install_if_absent(Backend::Custom(0x5106), second);
        assert_eq!(second_drops.load(Ordering::SeqCst), 1, "the second is dropped, not installed");
        let found = backend_by_id(&Backend::Custom(0x5106)).expect("the first stays installed");
        assert!(Arc::ptr_eq(&found, &first), "the installed backend is the first");
        assert_eq!(first_drops.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn the_cpu_backend_is_never_removed() {
        assert!(!unregister_backend(&cpu_backend()));
        assert!(backend_by_id(&Backend::Cpu).is_some());
    }

    #[test]
    fn stub_backend_kernel_methods_default_to_not_supported() {
        let stub = StubBackend(Backend::Cuda { device_id: 0 });
        let result = stub.register_kernel("k", b"");
        assert!(result.is_err());
        let launch = stub.dispatch_kernel(KernelHandle(0), 1, &[KernelArg::I32(0)]);
        assert!(launch.is_err());
    }
}
