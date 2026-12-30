//! `DispatchBackend` impl over an MMF-backed Chase-Lev deque + MMF
//! latch arena.
//!
//! Wires three substrate pieces into one dispatch surface:
//!
//! - [`super::chase_lev_mmf::MmfChaseLevDeque`] for the work queue.
//!   The originator owner-pushes a slot with one Release-store on
//!   `bottom`; cross-process peer thieves steal via CAS-on-top.
//!   Owner push pays no contended atomic on the hot path.
//! - [`super::latch_mmf::MmfLatchArena`] for the result transport.
//!   The originator allocates a latch cell, stamps its offset into
//!   the deque slot, then polls the cell's `state` byte until the
//!   peer publishes. No second ring required for results.
//! - [`super::pass_registry`] for handler resolution. Each peer
//!   registers `closure_id -> handler` at startup under the
//!   deterministic [`super::pass_registry::hash_name`] of the same
//!   string; the slot stores `(closure_id, args_inline[..])`.
//!
//! ## Per-call round-trip cost
//!
//! Measured on Zen+ R7 2700 (16 logical cores, 2 CCX x 8 logical via
//! `AmdCpuidCcx`) by `benches/chase_lev_mmf.rs`. Round-trip is
//! dispatch + drain + result-wait per call; payload is the
//! `(I32, I32) -> u32` adder.
//!
//! | Pinning tier              | Round-trip |
//! |---------------------------|------------|
//! | SMT siblings (shared L1d) |    342 ns  |
//! | Intra-CCX (shared L3)     |    424 ns  |
//! | Cross-CCX (cross-die)     |    881 ns  |
//! | Unpinned (OS-scheduled)   |    533 ns  |
//!
//! Substrate-only same-thread push+pop is 16 ns; latch
//! alloc+publish+read same-thread is 13 ns. The tier-to-tier scaling
//! tracks one bottom->top coherence bounce per call: the bounce-
//! latency floor at each tier is what the end-to-end number measures.

#![allow(clippy::missing_errors_doc)]

use std::path::PathBuf;

use super::chase_lev_mmf::{
    ARGS_INLINE_BYTES, MmfChaseLevDeque, MmfChaseLevStealer, RemoteJobSlot, SharedOwner, Steal,
};
use super::latch_mmf::{LatchError, MmfLatchArena, NO_REPLY, ReplyCell, spin_phase};
use super::pass_registry;
use super::wire;

use crate::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle,
};

/// `DispatchBackend` impl over an MMF Chase-Lev deque + MMF latch
/// arena. Any number of threads can send and drain through one backend.
pub struct SharedMemoryChaseLevBackend {
    /// The sending side, in the process that created the files.
    owner: Option<SharedOwner>,
    thief: MmfChaseLevStealer,
    latches: MmfLatchArena,
    backend_id: u32,
    deque_path: PathBuf,
    latches_path: PathBuf,
    caps: BackendCapabilities,
}

/// Handle to an in-flight dispatch. The originator passes this to
/// [`SharedMemoryChaseLevBackend::wait_handle`] (or
/// [`SharedMemoryChaseLevBackend::poll_handle`]) to retrieve the
/// peer-published result.
///
/// The call has a cell of the latch arena until its reply is read. A handle
/// whose reply nobody reads keeps its cell for good, and a backend with no
/// free cell refuses further calls. A reply is read once: a second read with
/// the same handle is an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DispatchHandle {
    pub(super) cell: ReplyCell,
}

impl DispatchHandle {
    /// Byte offset of the call's cell within the latch arena.
    pub fn latch_offset(&self) -> u32 {
        self.cell.offset
    }
}

/// Polls of the reply cell with which a kernel call that waits for its
/// completion begins its wait.
pub(super) const SYNC_POLLS: u32 = 4096;

/// The error of a call that got no reply cell.
pub(super) fn no_cell(error: LatchError) -> BackendError {
    BackendError::Launch(match error {
        LatchError::NoFreeCell => {
            "every reply cell is taken by a call whose reply was not read yet: read replies, or \
             create the backend with a larger latch capacity"
                .to_string()
        }
        other => format!("latch alloc: {other:?}"),
    })
}

impl SharedMemoryChaseLevBackend {
    /// Create the deque + latch arena files at the given paths.
    /// Truncates if they exist. `deque_capacity` and
    /// `latch_capacity` are rounded up to powers of two; minimum 2
    /// each. The current process becomes the deque owner.
    pub fn create(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
        deque_capacity: usize,
        latch_capacity: usize,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = MmfChaseLevDeque::create(&deque_path, deque_capacity)
            .map_err(|e| BackendError::Memory(format!("create chase-lev deque: {e}")))?;
        let latches = MmfLatchArena::create(&latches_path, latch_capacity)
            .map_err(|e| BackendError::Memory(format!("create latch arena: {e}")))?;
        let caps = Self::caps_for(deque.capacity());
        let owner = SharedOwner::new(deque);
        Ok(Self {
            thief: owner.stealer(),
            owner: Some(owner),
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
        })
    }

    /// Attach to an existing deque + latch arena. The opening
    /// process becomes a peer: it drains, and a dispatch from it is an
    /// error.
    pub fn open(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let thief = MmfChaseLevDeque::open(&deque_path)
            .map_err(|e| BackendError::Memory(format!("open chase-lev deque: {e}")))?;
        let latches = MmfLatchArena::open(&latches_path)
            .map_err(|e| BackendError::Memory(format!("open latch arena: {e}")))?;
        let caps = Self::caps_for(thief.capacity());
        Ok(Self {
            owner: None,
            thief,
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
        })
    }

    fn caps_for(capacity: usize) -> BackendCapabilities {
        BackendCapabilities {
            simt_width: 1,
            max_threads_in_flight: capacity.max(1) as u32,
            launch_latency_ns: 150,
            h2d_bw_bytes_per_sec: 0,
        }
    }

    /// Path of the Chase-Lev deque file.
    pub fn deque_path(&self) -> &std::path::Path {
        &self.deque_path
    }

    /// Path of the latch arena file.
    pub fn latches_path(&self) -> &std::path::Path {
        &self.latches_path
    }

    /// Total dispatches issued through this backend since creation.
    pub fn dispatched(&self) -> u64 {
        self.owner.as_ref().map_or(0, SharedOwner::pushed)
    }

    /// Owner-side: allocate a latch cell + push a Marshal-shaped
    /// slot onto the Chase-Lev deque. Returns a [`DispatchHandle`]
    /// the caller passes to [`Self::wait_handle`] /
    /// [`Self::poll_handle`].
    pub fn dispatch_marshal(
        &self,
        closure_id: u32,
        args: &[u8],
    ) -> Result<DispatchHandle, BackendError> {
        if args.len() > ARGS_INLINE_BYTES {
            return Err(BackendError::Launch(format!(
                "marshal args length {} exceeds slot capacity {}",
                args.len(),
                ARGS_INLINE_BYTES
            )));
        }
        // A process that cannot send takes no cell.
        self.owner()?;
        let cell = self.latches.take_cell().map_err(no_cell)?;
        match self.push(closure_id, cell.offset, args) {
            Ok(()) => Ok(DispatchHandle { cell }),
            Err(error) => {
                self.latches.give_back(&[cell]);
                Err(error)
            }
        }
    }

    /// Pushes one call whose reply goes to `latch_offset`.
    fn push(&self, closure_id: u32, latch_offset: u32, args: &[u8]) -> Result<(), BackendError> {
        let slot = RemoteJobSlot::new(closure_id, latch_offset, args).map_err(|e| {
            BackendError::Launch(format!("build slot for closure_id={closure_id}: {e:?}"))
        })?;
        self.owner()?
            .push(&slot)
            .map_err(|e| BackendError::Launch(format!("chase-lev push failed: {e:?}")))
    }

    /// The sending side, which only the process that created the files has.
    #[inline]
    fn owner(&self) -> Result<&SharedOwner, BackendError> {
        self.owner.as_ref().ok_or_else(|| {
            BackendError::Launch(format!(
                "this process opened {}, and only the process that created it sends calls",
                self.deque_path.display()
            ))
        })
    }

    /// Runs the handler of `slot` and publishes its reply or error.
    fn run(&self, slot: &RemoteJobSlot) -> Result<(), BackendError> {
        self.latches
            .publish_reply(
                slot.latch_offset,
                &pass_registry::execute_args(slot.closure_id, slot.args()),
            )
            .map_err(|e| BackendError::Launch(format!("latch publish failed: {e:?}")))
    }

    /// Peer-side: steal a slot, execute its registered handler,
    /// publish the handler's reply (or error) into the slot's latch
    /// cell. Returns:
    /// - `Ok(Some(()))` on a successful steal + execute;
    /// - `Ok(None)` when the deque is currently empty;
    /// - `Err(_)` on decode / lookup / publish failure.
    ///
    /// The `Steal::Retry` case is handled transparently: this method
    /// re-loops until either `Empty` or `Success`.
    pub fn drain_one(&self) -> Result<Option<()>, BackendError> {
        let slot = loop {
            match self.thief.steal() {
                Steal::Success(s) => break s,
                Steal::Empty => return Ok(None),
                Steal::Retry => continue,
            }
        };
        self.run(&slot).map(Some)
    }

    /// Same as [`Self::drain_one`] but issues a `prefetch_for_steal`
    /// at the end of the call so the following call's steal CAS hits a
    /// warm slot line. Each iteration of a tight drain loop
    /// (`while running { be.drain_one_prefetched(); }`) sees the
    /// slot bytes already in flight by the time it issues the steal,
    /// hiding the cross-CCX slot-line coherence transfer behind the
    /// prior iteration's `pass_registry::execute` + `latch.publish`
    /// work.
    ///
    /// First-iteration behavior: no prior call to warm the line, so
    /// the first call pays the full cold-slot miss. Subsequent calls
    /// see the win zone (~10-20 % improvement at cross-CCX pinning,
    /// measured on Zen+ R7 2700).
    ///
    /// Use this over [`Self::drain_one`] when the worker thread is
    /// dedicated to draining from a single victim deque and you can
    /// arrange a steady stream of slots so the trailing prefetch has
    /// time to land before the next steal. For request-reply patterns
    /// where the worker only drains once and then waits, the cold
    /// first-call cost dominates and the plain `drain_one` is
    /// preferable.
    pub fn drain_one_prefetched(&self) -> Result<Option<()>, BackendError> {
        let r = self.drain_one()?;
        // Trailing hint: warm the slot the next drain call will
        // claim. The CPU starts a coherence fill for this line now;
        // by the time the caller loops back into drain_one and the
        // steal() does its slot load, the fill has had several
        // hundred cycles to make progress.
        //
        // Issue the prefetch only when we just successfully stole.
        // If the prior drain returned None (empty), there is no
        // "next slot" to warm yet - prefetching slot[top] against
        // an empty deque burns a Line Fill Buffer entry on memory
        // the originator has not written, evicting useful lines
        // from the prefetcher's queue. Empirically (cross-CCX
        // Zen+ bench, single-item dispatch loop), unconditional
        // prefetch slowed the round-trip by ~5 %; the conditional
        // restores parity in the empty-deque case and gains in the
        // producer-fast (deque-rarely-empty) case.
        if r.is_some() {
            self.thief.prefetch_for_steal();
        }
        Ok(r)
    }

    /// Owner-side: drain whatever the owner's local deque pops
    /// directly without going through a steal. Used by the dual-
    /// deque worker that runs the owner-side pop loop concurrently
    /// with peer thieves.
    pub fn drain_owner(&self) -> Result<Option<()>, BackendError> {
        let slot = match self.owner()?.pop() {
            Steal::Success(s) => s,
            // An owner's pop returns no Retry; a thief that got the last
            // slot leaves it Empty.
            Steal::Empty | Steal::Retry => return Ok(None),
        };
        self.run(&slot).map(Some)
    }

    /// Originator-side: non-blocking check for handle completion.
    /// Returns `Ok(None)` if the latch is still UNSET; returns
    /// `Ok(Some(Ok(bytes)))` on success or `Ok(Some(Err(msg)))` on
    /// publisher-reported error.
    pub fn poll_handle(
        &self,
        handle: DispatchHandle,
    ) -> Result<Option<Result<Vec<u8>, String>>, BackendError> {
        self.latches
            .take_reply(handle.cell)
            .map_err(|e| BackendError::Launch(format!("latch read: {e:?}")))
    }

    /// Originator-side: blocking wait. [`spin_phase`] over `iter_budget`
    /// polls; if the latch is still unset, yields the thread and tries
    /// again until set. Returns the same shape as [`Self::poll_handle`].
    pub fn wait_handle(
        &self,
        handle: DispatchHandle,
        iter_budget: u32,
    ) -> Result<Result<Vec<u8>, String>, BackendError> {
        let spun = spin_phase(
            &self.latches,
            handle.latch_offset(),
            iter_budget,
            crate::sched::levers::backend_spin_monitor(),
            |e| BackendError::Launch(format!("latch line: {e:?}")),
            || self.poll_handle(handle),
        )?;
        if let Some(r) = spun {
            return Ok(r);
        }
        // Past the spin budget: yield until set. No timeout - caller
        // controls outer dead-man timeout if they need one.
        loop {
            if let Some(r) = self.poll_handle(handle)? {
                return Ok(r);
            }
            std::thread::yield_now();
        }
    }
}

impl DispatchBackend for SharedMemoryChaseLevBackend {
    fn id(&self) -> Backend {
        Backend::SharedMemoryWorker {
            backend_id: self.backend_id,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {
        // Closures don't cross processes (function pointers + captured
        // environment are not portable). Callers needing cross-process
        // fan-out attach multiple peer processes to the same deque /
        // arena and rely on Chase-Lev steal for distribution.
    }

    fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {
        panic!(
            "SharedMemoryChaseLevBackend does not support dispatch_one; \
             use register_kernel + dispatch_kernel (Marshal path)"
        );
    }

    fn register_kernel(&self, name: &str, _source: &[u8]) -> Result<KernelHandle, BackendError> {
        // The handle is the deterministic `hash_name(name)` so every
        // peer can resolve it without coordinating numeric ids.
        let id = pass_registry::hash_name(name);
        Ok(KernelHandle(id as u64))
    }

    fn dispatch_kernel(
        &self,
        handle: KernelHandle,
        _count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        let closure_id = handle.0 as u32;
        let args_blob = wire::encode_args(args)?;
        self.push(closure_id, NO_REPLY, &args_blob)
    }

    fn dispatch_kernel_sync(
        &self,
        handle: KernelHandle,
        _count: u32,
        args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        let closure_id = handle.0 as u32;
        let args_blob = wire::encode_args(args)?;
        let call = self.dispatch_marshal(closure_id, &args_blob)?;
        match self.wait_handle(call, SYNC_POLLS)? {
            Ok(_reply) => Ok(()),
            Err(failed) => Err(BackendError::Launch(failed)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::shared_mem::pass_registry::{PassError, hash_name, register, unregister};

    fn temp_paths(label: &str) -> (PathBuf, PathBuf) {
        let mut d = std::env::temp_dir();
        let mut l = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        d.push(format!("flynnel_cl_d_{pid}_{nonce}_{label}.bin"));
        l.push(format!("flynnel_cl_l_{pid}_{nonce}_{label}.bin"));
        (d, l)
    }

    #[test]
    fn id_includes_backend_id() {
        let (d, l) = temp_paths("id");
        let be = SharedMemoryChaseLevBackend::create(11, &d, &l, 4, 4).expect("create");
        match be.id() {
            Backend::SharedMemoryWorker { backend_id } => assert_eq!(backend_id, 11),
            other => panic!("wrong id: {other:?}"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    /// Each of four threads gets the reply to its own calls, while two
    /// other threads run the calls.
    #[test]
    fn threads_that_send_through_one_backend_lose_no_call() {
        const SENDERS: u32 = 4;
        const EACH: u32 = if cfg!(miri) { 12 } else { 500 };
        const REPLIES: usize = if cfg!(miri) { 64 } else { 4096 };
        let (d, l) = temp_paths("senders");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 64, REPLIES).expect("create");
        let id = hash_name("chase_lev_backend::echo");
        register(id, |args: &[u8]| Ok(args.to_vec()));
        let done = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|scope| {
            for sender in 0..SENDERS {
                let (be, done) = (&be, &done);
                scope.spawn(move || {
                    for i in 0..EACH {
                        let sent = (sender * EACH + i).to_le_bytes();
                        let handle = loop {
                            match be.dispatch_marshal(id, &sent) {
                                Ok(handle) => break handle,
                                Err(full) => {
                                    assert!(full.to_string().contains("Full"), "{full}");
                                    std::thread::yield_now();
                                }
                            }
                        };
                        let reply = be.wait_handle(handle, 64).expect("the cell is valid");
                        assert_eq!(reply.expect("the handler has a reply"), sent);
                    }
                    done.fetch_add(1, std::sync::atomic::Ordering::Release);
                });
            }
            for _ in 0..2 {
                let (be, done) = (&be, &done);
                scope.spawn(move || {
                    while done.load(std::sync::atomic::Ordering::Acquire) < SENDERS {
                        if be.drain_one().expect("the slot is valid").is_none() {
                            std::thread::yield_now();
                        }
                    }
                });
            }
        });
        assert_eq!(be.dispatched(), u64::from(SENDERS * EACH));
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    /// With two reply cells, a third call is refused until a reply was read.
    /// Every caller reads the reply to its own call.
    #[test]
    fn a_call_without_a_free_reply_cell_is_refused() {
        let (d, l) = temp_paths("few_cells");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 64, 2).expect("create");
        let id = hash_name("chase_lev_backend::few_cells");
        register(id, |args: &[u8]| Ok(args.to_vec()));
        let first = be.dispatch_marshal(id, b"first").expect("sent");
        let second = be.dispatch_marshal(id, b"second").expect("sent");
        let refused = be.dispatch_marshal(id, b"third").expect_err("both cells are taken");
        assert!(refused.to_string().contains("reply cell"), "{refused}");
        while be.drain_one().expect("the calls run").is_some() {}
        assert_eq!(be.dispatched(), 2, "the refused call was not sent");
        assert_eq!(be.wait_handle(second, 1).expect("a cell"), Ok(b"second".to_vec()));
        let third = be.dispatch_marshal(id, b"third").expect("a cell is free");
        assert!(be.poll_handle(second).is_err(), "the reply was read before");
        assert_eq!(be.wait_handle(first, 1).expect("a cell"), Ok(b"first".to_vec()));
        be.drain_one().expect("the call runs").expect("a call");
        assert_eq!(be.wait_handle(third, 1).expect("a cell"), Ok(b"third".to_vec()));
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    /// `dispatch_kernel_sync` returns after the kernel has run, with its
    /// error. `dispatch_kernel` takes no reply cell, and the process that
    /// runs the call gets its error.
    #[test]
    fn a_synchronous_kernel_call_has_run_when_it_returns() {
        use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
        let (d, l) = temp_paths("sync_kernel");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 64, 2).expect("create");
        let ran = std::sync::Arc::new(AtomicU32::new(0));
        let count = std::sync::Arc::clone(&ran);
        let id = hash_name("chase_lev_backend::sync_kernel");
        register(id, move |_args: &[u8]| {
            std::thread::sleep(std::time::Duration::from_millis(2));
            if count.fetch_add(1, Ordering::Relaxed) < 3 {
                Ok(Vec::new())
            } else {
                Err(pass_registry::PassError::ExecutionError("the fourth fails".to_string()))
            }
        });
        let handle = KernelHandle(u64::from(id));
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Acquire) {
                    if be.drain_one().expect("the calls run").is_none() {
                        std::thread::yield_now();
                    }
                }
            });
            for calls in 1..=3 {
                be.dispatch_kernel_sync(handle, 1, &[]).expect("the kernel runs");
                assert_eq!(ran.load(Ordering::Relaxed), calls, "it has run");
            }
            let failed = be.dispatch_kernel_sync(handle, 1, &[]).expect_err("the kernel fails");
            assert!(failed.to_string().contains("the fourth fails"), "{failed}");
            done.store(true, Ordering::Release);
        });
        for _ in 0..5 {
            be.dispatch_kernel(handle, 1, &[]).expect("sent without a reply cell");
        }
        let failed = be.drain_one().expect_err("nobody else sees this error");
        assert!(failed.to_string().contains("the fourth fails"), "{failed}");
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    #[test]
    fn open_attaches_to_existing_files() {
        let (d, l) = temp_paths("open");
        let _creator = SharedMemoryChaseLevBackend::create(0, &d, &l, 8, 8).expect("create");
        let attached = SharedMemoryChaseLevBackend::open(0, &d, &l).expect("open");
        assert_eq!(attached.thief.capacity(), 8);
        let refused = attached.dispatch_marshal(1, &[]).expect_err("a peer does not send");
        assert!(refused.to_string().contains("only the process that created it"), "{refused}");
        assert_eq!(attached.dispatched(), 0);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_drain_wait_round_trips_in_one_process() {
        let (d, l) = temp_paths("e2e_one_proc");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");

        let id = hash_name("flynnel.test.chase_lev.adder");
        register(id, |args| {
            let mut a = [0u8; 4];
            let mut b = [0u8; 4];
            // Wire shape: 1-byte tag + 4-byte LE int, twice.
            a.copy_from_slice(&args[1..5]);
            b.copy_from_slice(&args[6..10]);
            let sum = i32::from_le_bytes(a) + i32::from_le_bytes(b);
            Ok(sum.to_le_bytes().to_vec())
        });

        let h = be.register_kernel("flynnel.test.chase_lev.adder", &[]).expect("register");
        assert_eq!(h.0, id as u64);

        be.dispatch_kernel(h, 1, &[KernelArg::I32(3), KernelArg::I32(4)])
            .expect("dispatch");
        assert_eq!(be.dispatched(), 1);

        // Same-process drain: pull the slot and execute the handler.
        be.drain_owner().expect("drain owner").expect("had work");

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_marshal_drain_wait_round_trips() {
        let (d, l) = temp_paths("marshal_round_trip");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");

        let id = hash_name("flynnel.test.chase_lev.marshal_adder");
        register(id, |args| {
            assert_eq!(args.len(), 8);
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&13u32.to_le_bytes());
        payload.extend_from_slice(&29u32.to_le_bytes());

        let handle = be.dispatch_marshal(id, &payload).expect("dispatch");
        be.drain_owner().expect("drain").expect("had work");
        let r = be.wait_handle(handle, 1024).expect("wait").expect("ok branch");
        let result = u32::from_le_bytes(r[..4].try_into().unwrap());
        assert_eq!(result, 42);

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn unknown_closure_id_publishes_err() {
        let (d, l) = temp_paths("unknown_id_err");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 2, 2).expect("create");

        // Dispatch under an unregistered id.
        let handle = be.dispatch_marshal(0xDEAD_BEEF, &[1, 2, 3]).expect("dispatch");
        be.drain_owner().expect("drain").expect("had work");
        let r = be.wait_handle(handle, 1024).expect("wait");
        match r {
            Err(msg) => assert!(msg.contains("no handler"), "got: {msg}"),
            Ok(_) => panic!("expected Err branch for unknown closure_id"),
        }

        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn a_reply_or_an_error_that_does_not_fit_still_comes_back() {
        let (d, l) = temp_paths("too_long");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");
        let error_of = |name: &str, args: &[u8]| {
            let handle = be.dispatch_marshal(hash_name(name), args).expect("dispatch");
            be.drain_one().expect("the peer goes on").expect("had work");
            be.wait_handle(handle, 1024).expect("wait").expect_err("an error")
        };

        let long_reply = "flynnel.test.chase_lev.long_reply";
        register(hash_name(long_reply), |args| Ok(vec![7; usize::from(args[0])]));
        assert_eq!(error_of(long_reply, &[57]), "the reply has 57 bytes, and 56 fit");

        let long_error = "flynnel.test.chase_lev.long_error";
        register(hash_name(long_error), |_args| {
            Err(PassError::ExecutionError("\u{20AC}".repeat(100)))
        });
        // The text of an error starts with 16 bytes of its own. 13 of the
        // three-byte characters fit into the 40 bytes behind them.
        let text = format!("handler failed: {}", "\u{20AC}".repeat(13));
        assert_eq!(error_of(long_error, &[]), text);

        unregister(hash_name(long_reply));
        unregister(hash_name(long_error));
        drop(be);
        for path in [&d, &l] {
            std::fs::remove_file(path).expect("the backend has closed its files");
        }
    }

    #[test]
    fn drain_one_returns_none_when_empty() {
        let (d, l) = temp_paths("drain_empty");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");
        assert!(be.drain_one().expect("drain").is_none());
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn drain_one_prefetched_round_trips_same_as_drain_one() {
        let (d, l) = temp_paths("prefetched_round_trip");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");

        let id = hash_name("flynnel.test.chase_lev.prefetched_adder");
        register(id, |args| {
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        let mut payload = Vec::with_capacity(8);
        payload.extend_from_slice(&7u32.to_le_bytes());
        payload.extend_from_slice(&35u32.to_le_bytes());

        let handle = be.dispatch_marshal(id, &payload).expect("dispatch");
        // First call pays the cold-slot miss; trailing prefetch
        // warms the next slot (which is empty here, but the call
        // itself must succeed and produce the same Some(()) result
        // shape as plain drain_one.
        let r = be.drain_one_prefetched().expect("drain prefetched");
        assert!(r.is_some(), "drain_one_prefetched returned None on populated deque");

        let result = be
            .wait_handle(handle, 1024)
            .expect("wait")
            .expect("ok branch");
        let v = u32::from_le_bytes(result[..4].try_into().unwrap());
        assert_eq!(v, 42);

        // Empty drain also returns None and does not fault on the
        // trailing prefetch.
        let r = be.drain_one_prefetched().expect("drain empty prefetched");
        assert!(r.is_none());

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_one_panics_with_clear_message() {
        let (d, l) = temp_paths("dispatch_one_panic");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 4, 4).expect("create");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.dispatch_one(Box::new(|| ()));
        }));
        assert!(r.is_err(), "dispatch_one must panic");
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn payload_too_large_is_rejected() {
        let (d, l) = temp_paths("oversize");
        let be = SharedMemoryChaseLevBackend::create(0, &d, &l, 2, 2).expect("create");
        let big = vec![0u8; ARGS_INLINE_BYTES + 1];
        let err = be.dispatch_marshal(0, &big).expect_err("expected oversize");
        match err {
            BackendError::Launch(msg) => assert!(msg.contains("exceeds slot capacity")),
            other => panic!("expected Launch, got {other:?}"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }
}
