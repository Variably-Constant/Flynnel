//! `DispatchBackend` impl over an MMF-backed LOH deque + MMF latch
//! arena. Companion to [`super::chase_lev_backend::SharedMemoryChaseLevBackend`]
//! that targets bursty-dispatch workloads where many items are pushed
//! per coherence interval.
//!
//! ## When to pick LOH over Chase-Lev
//!
//! - **Bursty dispatch** (parallel-for fan-out, fork-join leaves):
//!   the per-burst migration amortizes the per-item ring-tail update
//!   over the whole batch. Chase-Lev pays a Release-store on `bottom`
//!   per item; LOH pays one Release-store on `tail` per batch.
//! - **Single-item request-reply**: LOH degenerates to one push +
//!   one auto-flush per item, no amortization, so it does not beat
//!   Chase-Lev. Use Chase-Lev for that shape.

#![allow(clippy::missing_errors_doc)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::chase_lev_backend::{DispatchHandle, SYNC_POLLS, no_cell};
use super::lcrq_lifo::{LOH_ARGS_INLINE_BYTES, LohDeque, LohLifoEntry, Steal};
use super::latch_mmf::{MmfLatchArena, NO_REPLY, spin_phase};
use super::pass_registry;
use super::wire;

use crate::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle,
};

/// The entry of one call, whose reply goes to `latch_offset`.
fn entry(closure_id: u32, latch_offset: u32, args: &[u8]) -> Result<LohLifoEntry, BackendError> {
    LohLifoEntry::new(closure_id, latch_offset, args).map_err(|e| {
        BackendError::Launch(format!(
            "LOH marshal args length {} exceeds slot capacity {LOH_ARGS_INLINE_BYTES}: {e:?}",
            args.len()
        ))
    })
}

/// `DispatchBackend` impl over an MMF LOH deque + MMF latch arena.
pub struct SharedMemoryLohBackend {
    deque: LohDeque,
    latches: MmfLatchArena,
    backend_id: u32,
    deque_path: PathBuf,
    latches_path: PathBuf,
    caps: BackendCapabilities,
    dispatched: AtomicU64,
}

impl SharedMemoryLohBackend {
    /// Create the deque + latch arena files. Truncates if they exist.
    /// `flush_threshold` is the LIFO length at which auto-flush
    /// fires; the originator's hot path absorbs `flush_threshold - 1`
    /// pushes without touching the ring.
    pub fn create(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
        deque_capacity: usize,
        latch_capacity: usize,
        flush_threshold: usize,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = LohDeque::create(&deque_path, deque_capacity, flush_threshold)
            .map_err(|e| BackendError::Memory(format!("create LOH deque: {e}")))?;
        let latches = MmfLatchArena::create(&latches_path, latch_capacity)
            .map_err(|e| BackendError::Memory(format!("create latch arena: {e}")))?;
        let caps = Self::caps_for(deque.capacity());
        Ok(Self {
            deque,
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
            dispatched: AtomicU64::new(0),
        })
    }

    /// Attach to an existing LOH deque + latch arena.
    pub fn open(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
        flush_threshold: usize,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = LohDeque::open(&deque_path, flush_threshold)
            .map_err(|e| BackendError::Memory(format!("open LOH deque: {e}")))?;
        let latches = MmfLatchArena::open(&latches_path)
            .map_err(|e| BackendError::Memory(format!("open latch arena: {e}")))?;
        let caps = Self::caps_for(deque.capacity());
        Ok(Self {
            deque,
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
            dispatched: AtomicU64::new(0),
        })
    }

    fn caps_for(capacity: usize) -> BackendCapabilities {
        BackendCapabilities {
            simt_width: 1,
            max_threads_in_flight: capacity.max(1) as u32,
            launch_latency_ns: 250,
            h2d_bw_bytes_per_sec: 0,
        }
    }

    /// Path of the LOH deque file.
    pub fn deque_path(&self) -> &std::path::Path {
        &self.deque_path
    }

    /// Path of the latch arena file.
    pub fn latches_path(&self) -> &std::path::Path {
        &self.latches_path
    }

    /// Total dispatches issued through this backend since creation.
    pub fn dispatched(&self) -> u64 {
        self.dispatched.load(Ordering::Relaxed)
    }

    /// Owner-side: stage one Marshal-shaped item in the local LIFO.
    /// May auto-flush per the configured threshold. Returns a
    /// [`DispatchHandle`] the caller waits on with
    /// [`Self::wait_handle`].
    pub fn dispatch_marshal(
        &self,
        closure_id: u32,
        args: &[u8],
    ) -> Result<DispatchHandle, BackendError> {
        if args.len() > LOH_ARGS_INLINE_BYTES {
            return Err(BackendError::Launch(format!(
                "LOH marshal args length {} exceeds slot capacity {}",
                args.len(),
                LOH_ARGS_INLINE_BYTES
            )));
        }
        let cell = self.latches.take_cell().map_err(no_cell)?;
        match self.push(closure_id, cell.offset, args) {
            Ok(()) => Ok(DispatchHandle { cell }),
            Err(error) => {
                self.latches.give_back(&[cell]);
                Err(error)
            }
        }
    }

    /// Stages one call whose reply goes to `latch_offset`.
    fn push(&self, closure_id: u32, latch_offset: u32, args: &[u8]) -> Result<(), BackendError> {
        self.deque
            .push(entry(closure_id, latch_offset, args)?)
            .map_err(|e| BackendError::Launch(format!("LOH push failed: {e:?}")))?;
        self.dispatched.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// Owner-side: stage N Marshal-shaped items and flush them with
    /// one claim on the ring's tail, so the thief sees every item by
    /// the time this call returns. LOH's amortization win comes from
    /// this one ring update per batch, where Chase-Lev pays its
    /// bookkeeping per item. Returns one [`DispatchHandle`] per item,
    /// in caller-supplied order.
    ///
    /// An error means that no item of the batch was sent or will be. A
    /// batch with more items than the ring has slots is always an error.
    pub fn dispatch_marshal_batch(
        &self,
        items: &[(u32, &[u8])],
    ) -> Result<Vec<DispatchHandle>, BackendError> {
        let cells = self.latches.take_cells(items.len()).map_err(no_cell)?;
        let built: Result<Vec<_>, _> =
            items.iter().zip(&cells).map(|((id, args), cell)| entry(*id, cell.offset, args)).collect();
        let sent = built.and_then(|entries| {
            self.deque.send(&entries).map_err(|e| {
                BackendError::Launch(format!("LOH flush of {} calls failed: {e:?}", entries.len()))
            })
        });
        match sent {
            Ok(()) => {
                self.dispatched.fetch_add(items.len() as u64, Ordering::Relaxed);
                Ok(cells.into_iter().map(|cell| DispatchHandle { cell }).collect())
            }
            Err(error) => {
                self.latches.give_back(&cells);
                Err(error)
            }
        }
    }

    /// Owner-side: explicit flush of any pending LIFO items.
    pub fn flush(&self) -> Result<usize, BackendError> {
        self.deque
            .flush()
            .map_err(|e| BackendError::Launch(format!("LOH flush failed: {e:?}")))
    }

    /// Peer-side: steal one slot, execute its registered handler,
    /// publish the reply into the latch cell.
    pub fn drain_one(&self) -> Result<Option<()>, BackendError> {
        let slot = loop {
            match self.deque.steal() {
                Steal::Success(s) => break s,
                Steal::Empty => return Ok(None),
                Steal::Retry => continue,
            }
        };
        let reply = pass_registry::execute_args(slot.closure_id, slot.args());
        self.latches
            .publish_reply(slot.latch_offset, &reply)
            .map_err(|e| BackendError::Launch(format!("latch publish failed: {e:?}")))?;
        Ok(Some(()))
    }

    /// Originator-side non-blocking poll.
    pub fn poll_handle(
        &self,
        handle: DispatchHandle,
    ) -> Result<Option<Result<Vec<u8>, String>>, BackendError> {
        self.latches
            .take_reply(handle.cell)
            .map_err(|e| BackendError::Launch(format!("latch read: {e:?}")))
    }

    /// Originator-side blocking wait: [`spin_phase`] over `iter_budget`
    /// polls, then yields until the result is set.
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
        loop {
            if let Some(r) = self.poll_handle(handle)? {
                return Ok(r);
            }
            std::thread::yield_now();
        }
    }
}

impl DispatchBackend for SharedMemoryLohBackend {
    fn id(&self) -> Backend {
        Backend::SharedMemoryWorker {
            backend_id: self.backend_id,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {
        // Closures don't cross processes. Cross-process fan-out is
        // achieved by attaching multiple peer processes to the same
        // LOH deque and relying on the per-thief CAS-on-head to
        // distribute slots.
    }

    fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {
        panic!(
            "SharedMemoryLohBackend does not support dispatch_one; \
             use register_kernel + dispatch_kernel (Marshal path)"
        );
    }

    fn register_kernel(&self, name: &str, _source: &[u8]) -> Result<KernelHandle, BackendError> {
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
        let sent = self.dispatch_marshal_batch(&[(closure_id, &args_blob)])?;
        for call in sent {
            if let Err(failed) = self.wait_handle(call, SYNC_POLLS)? {
                return Err(BackendError::Launch(failed));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::shared_mem::pass_registry::{hash_name, register, unregister};

    fn temp_paths(label: &str) -> (PathBuf, PathBuf) {
        let mut d = std::env::temp_dir();
        let mut l = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        d.push(format!("flynnel_loh_be_d_{pid}_{nonce}_{label}.bin"));
        l.push(format!("flynnel_loh_be_l_{pid}_{nonce}_{label}.bin"));
        (d, l)
    }

    #[test]
    fn id_includes_backend_id() {
        let (d, l) = temp_paths("id");
        let be = SharedMemoryLohBackend::create(7, &d, &l, 4, 4, 1).expect("create");
        match be.id() {
            Backend::SharedMemoryWorker { backend_id } => assert_eq!(backend_id, 7),
            other => panic!("wrong id: {other:?}"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    /// A batch that does not fit is refused whole, so a caller that tries
    /// again sends each of its calls once.
    #[test]
    fn a_refused_batch_sends_nothing() {
        let (d, l) = temp_paths("refused");
        let be = SharedMemoryLohBackend::create(0, &d, &l, 8, 64, 2).expect("create");
        let id = hash_name("flynnel.test.loh.refused");
        let ran: std::sync::Arc<[AtomicU64; 10]> = Default::default();
        let count = std::sync::Arc::clone(&ran);
        register(id, move |args| {
            count[args[0] as usize].fetch_add(1, Ordering::Relaxed);
            Ok(args.to_vec())
        });
        let args: Vec<[u8; 1]> = (0..10).map(|n| [n]).collect();
        let calls: Vec<(u32, &[u8])> = args.iter().map(|arg| (id, arg.as_slice())).collect();
        let mut handles = be.dispatch_marshal_batch(&calls[..5]).expect("five fit into eight");
        assert!(be.dispatch_marshal_batch(&calls[5..]).is_err(), "five more do not");
        assert!(be.dispatch_marshal_batch(&calls).is_err(), "ten never do");
        let too_long = [0u8; LOH_ARGS_INLINE_BYTES + 1];
        assert!(be.dispatch_marshal_batch(&[calls[5], (id, &too_long)]).is_err());
        assert_eq!(be.flush().expect("nothing is staged"), 0);
        while be.drain_one().expect("the calls run").is_some() {}
        handles.extend(be.dispatch_marshal_batch(&calls[5..]).expect("the ring is empty"));
        while be.drain_one().expect("the calls run").is_some() {}
        assert!(ran.iter().all(|times| times.load(Ordering::Relaxed) == 1), "{ran:?}");
        assert_eq!(be.dispatched(), 10);
        for (n, handle) in handles.into_iter().enumerate() {
            assert_eq!(be.wait_handle(handle, 1).expect("a cell"), Ok(vec![n as u8]));
        }
        assert!(be.latches.take_cells(64).is_ok(), "refused calls keep no reply cell");
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    /// `dispatch_kernel_sync` returns after the kernel has run, also when the
    /// flush threshold is far away.
    #[test]
    fn a_synchronous_kernel_call_has_run_when_it_returns() {
        use std::sync::atomic::AtomicBool;
        let (d, l) = temp_paths("sync_kernel");
        let be = SharedMemoryLohBackend::create(0, &d, &l, 8, 8, 100).expect("create");
        let id = hash_name("flynnel.test.loh.sync_kernel");
        let ran = std::sync::Arc::new(AtomicBool::new(false));
        let has_run = std::sync::Arc::clone(&ran);
        register(id, move |_args| {
            std::thread::sleep(std::time::Duration::from_millis(5));
            has_run.store(true, Ordering::Relaxed);
            Ok(Vec::new())
        });
        std::thread::scope(|scope| {
            scope.spawn(|| {
                while be.drain_one().expect("the call runs").is_none() {
                    std::thread::yield_now();
                }
            });
            be.dispatch_kernel_sync(KernelHandle(u64::from(id)), 1, &[]).expect("the kernel runs");
            assert!(ran.load(Ordering::Relaxed), "it has run");
        });
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    #[test]
    fn dispatch_marshal_round_trips_single_item() {
        let (d, l) = temp_paths("single");
        // flush_threshold = 1 makes per-item dispatch behave like a
        // single-item-in-flight backend (each push immediately migrates).
        let be = SharedMemoryLohBackend::create(0, &d, &l, 4, 4, 1).expect("create");

        let id = hash_name("flynnel.test.loh.adder");
        register(id, |args| {
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        let mut args = [0u8; 8];
        args[..4].copy_from_slice(&13u32.to_le_bytes());
        args[4..].copy_from_slice(&29u32.to_le_bytes());
        let h = be.dispatch_marshal(id, &args).expect("dispatch");
        be.drain_one().expect("drain").expect("had work");
        let r = be.wait_handle(h, 1024).expect("wait").expect("ok branch");
        let v = u32::from_le_bytes(r[..4].try_into().unwrap());
        assert_eq!(v, 42);

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_marshal_batch_amortizes_flush() {
        let (d, l) = temp_paths("batch");
        // flush_threshold = 16; the batch flush at end of
        // dispatch_marshal_batch forces a single migration over all
        // 8 items, never waiting for the auto-flush threshold.
        let be = SharedMemoryLohBackend::create(0, &d, &l, 16, 32, 16).expect("create");

        let id = hash_name("flynnel.test.loh.batch_adder");
        register(id, |args| {
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        let mut payloads = Vec::with_capacity(8);
        for i in 0..8u32 {
            let mut p = [0u8; 8];
            p[..4].copy_from_slice(&i.to_le_bytes());
            p[4..].copy_from_slice(&(i * 2).to_le_bytes());
            payloads.push(p);
        }
        let items: Vec<(u32, &[u8])> = payloads.iter().map(|p| (id, p.as_slice())).collect();
        let handles = be.dispatch_marshal_batch(&items).expect("dispatch_batch");
        assert_eq!(handles.len(), 8);

        // Drain all 8.
        for _ in 0..8 {
            loop {
                match be.drain_one().expect("drain") {
                    Some(()) => break,
                    None => std::hint::spin_loop(),
                }
            }
        }
        // Verify every handle's result.
        for (i, h) in handles.iter().enumerate() {
            let r = be.wait_handle(*h, 1024).expect("wait").expect("ok");
            let v = u32::from_le_bytes(r[..4].try_into().unwrap());
            assert_eq!(v, i as u32 + i as u32 * 2);
        }

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn unknown_closure_id_publishes_err() {
        let (d, l) = temp_paths("unknown");
        let be = SharedMemoryLohBackend::create(0, &d, &l, 4, 4, 1).expect("create");
        let h = be.dispatch_marshal(0xDEAD_BEEF, &[1, 2]).expect("dispatch");
        be.drain_one().expect("drain").expect("had work");
        let r = be.wait_handle(h, 1024).expect("wait");
        match r {
            Err(msg) => assert!(msg.contains("no handler"), "got: {msg}"),
            Ok(_) => panic!("expected Err"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_one_panics() {
        let (d, l) = temp_paths("panic");
        let be = SharedMemoryLohBackend::create(0, &d, &l, 4, 4, 1).expect("create");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.dispatch_one(Box::new(|| ()));
        }));
        assert!(r.is_err());
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn payload_too_large_rejected() {
        let (d, l) = temp_paths("oversize");
        let be = SharedMemoryLohBackend::create(0, &d, &l, 4, 4, 1).expect("create");
        let big = vec![0u8; LOH_ARGS_INLINE_BYTES + 1];
        let err = be.dispatch_marshal(0, &big).expect_err("oversize");
        match err {
            BackendError::Launch(msg) => assert!(msg.contains("exceeds slot capacity")),
            other => panic!("expected Launch, got {other:?}"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }
}
