//! `DispatchBackend` impl over the [`super::khpd::KhpdDeque`] +
//! [`super::latch_mmf::MmfLatchArena`].
//!
//! Companion to [`super::chase_lev_backend::SharedMemoryChaseLevBackend`]
//! and [`super::loh_backend::SharedMemoryLohBackend`] that targets
//! the same producer-fast batched-dispatch workload as LOH but with
//! a different amortization mechanism: K items per cache-line
//! publication, one CAS-on-head per K items, instead of N items
//! migrating through N independent ring slots.

#![allow(clippy::missing_errors_doc)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::chase_lev_backend::{DispatchHandle, no_cell};
use super::khpd::{KHPD_ARGS_INLINE_BYTES, KhpdDeque, LINE_ITEMS, LineItem, Steal};
use super::latch_mmf::{MmfLatchArena, ReplyCell, spin_phase};
use super::pass_registry;

use crate::backend::{Backend, BackendCapabilities, BackendError, DispatchBackend, KernelHandle};

/// The item of one call, whose reply goes to `cell`.
pub(super) fn item(closure_id: u32, cell: ReplyCell, args: &[u8]) -> Result<LineItem, BackendError> {
    LineItem::new(closure_id, cell.offset, args).map_err(|e| {
        BackendError::Launch(format!(
            "args length {} exceeds slot capacity {KHPD_ARGS_INLINE_BYTES}: {e:?}",
            args.len()
        ))
    })
}

/// Runs the handler of each item and publishes its reply. A reply that
/// cannot be published does not keep the other items from running, and is
/// part of the error at the end.
pub(super) fn run_items(latches: &MmfLatchArena, items: &[LineItem]) -> Result<(), BackendError> {
    let mut failed = Vec::new();
    for item in items {
        let reply = pass_registry::execute_args(item.closure_id, &item.args_inline);
        if let Err(e) = latches.publish_reply(item.latch_offset, &reply) {
            failed.push(format!("latch publish for closure_id={}: {e:?}", item.closure_id));
        }
    }
    if failed.is_empty() { Ok(()) } else { Err(BackendError::Launch(failed.join("; "))) }
}

/// `DispatchBackend` impl over the KHPD deque + MMF latch arena.
pub struct SharedMemoryKhpdBackend {
    deque: KhpdDeque,
    latches: MmfLatchArena,
    backend_id: u32,
    deque_path: PathBuf,
    latches_path: PathBuf,
    caps: BackendCapabilities,
    dispatched: AtomicU64,
}

impl SharedMemoryKhpdBackend {
    /// Create the deque + latch arena files.
    pub fn create(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
        deque_capacity: usize,
        latch_capacity: usize,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = KhpdDeque::create(&deque_path, deque_capacity)
            .map_err(|e| BackendError::Memory(format!("create KHPD deque: {e}")))?;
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

    /// Attach to an existing KHPD deque + latch arena.
    pub fn open(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = KhpdDeque::open(&deque_path)
            .map_err(|e| BackendError::Memory(format!("open KHPD deque: {e}")))?;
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
            max_threads_in_flight: (capacity * LINE_ITEMS).max(1) as u32,
            launch_latency_ns: 200,
            h2d_bw_bytes_per_sec: 0,
        }
    }

    /// Path of the KHPD deque file.
    pub fn deque_path(&self) -> &std::path::Path {
        &self.deque_path
    }

    /// Path of the latch arena file.
    pub fn latches_path(&self) -> &std::path::Path {
        &self.latches_path
    }

    /// Total items dispatched.
    pub fn dispatched(&self) -> u64 {
        self.dispatched.load(Ordering::Relaxed)
    }

    /// Owner-side: stage one item + auto-flush at LINE_ITEMS.
    /// Returns a [`DispatchHandle`] the caller waits on.
    pub fn dispatch_marshal(
        &self,
        closure_id: u32,
        args: &[u8],
    ) -> Result<DispatchHandle, BackendError> {
        if args.len() > KHPD_ARGS_INLINE_BYTES {
            return Err(BackendError::Launch(format!(
                "KHPD args length {} exceeds slot capacity {}",
                args.len(),
                KHPD_ARGS_INLINE_BYTES
            )));
        }
        let cell = self.latches.take_cell().map_err(no_cell)?;
        match item(closure_id, cell, args).and_then(|item| self.send(&[item], LINE_ITEMS)) {
            Ok(()) => Ok(DispatchHandle { cell }),
            Err(error) => {
                self.latches.give_back(&[cell]);
                Err(error)
            }
        }
    }

    /// Owner-side: stage N items, then publish in one call. This is
    /// the producer-fast entry point. An error means that no item of the
    /// batch was sent or will be. A batch with more lines of
    /// [`LINE_ITEMS`] items than the deque has is always an error.
    pub fn dispatch_marshal_batch(
        &self,
        items: &[(u32, &[u8])],
    ) -> Result<Vec<DispatchHandle>, BackendError> {
        let cells = self.latches.take_cells(items.len()).map_err(no_cell)?;
        let built: Result<Vec<_>, _> =
            items.iter().zip(&cells).map(|((id, args), cell)| item(*id, *cell, args)).collect();
        // One publish drains the pending buffer into ceil(N / LINE_ITEMS)
        // lines with one claim on the tail.
        match built.and_then(|line_items| self.send(&line_items, 1)) {
            Ok(()) => Ok(cells.into_iter().map(|cell| DispatchHandle { cell }).collect()),
            Err(error) => {
                self.latches.give_back(&cells);
                Err(error)
            }
        }
    }

    /// Stages `items`, publishes the thread's items when they are
    /// `threshold` or more, and counts them. An error leaves nothing of
    /// `items` behind.
    fn send(&self, items: &[LineItem], threshold: usize) -> Result<(), BackendError> {
        self.deque
            .send(items, threshold)
            .map_err(|e| BackendError::Launch(format!("KHPD publish: {e:?}")))?;
        self.dispatched.fetch_add(items.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Owner-side: explicit flush of any pending items.
    pub fn flush(&self) -> Result<usize, BackendError> {
        self.deque
            .publish()
            .map_err(|e| BackendError::Launch(format!("KHPD flush: {e:?}")))
    }

    /// Peer-side: steal one publication line and execute every item
    /// in it via the local pass_registry. Returns:
    /// - `Ok(Some(n))` on a successful claim of `n` items
    /// - `Ok(None)` when ring empty
    pub fn drain_one_line(&self) -> Result<Option<usize>, BackendError> {
        let result = loop {
            match self.deque.steal_line() {
                Steal::Success(r) => break r,
                Steal::Empty => return Ok(None),
                Steal::Retry => continue,
            }
        };
        run_items(&self.latches, &result.items[..result.n_items])?;
        Ok(Some(result.n_items))
    }

    /// Originator-side non-blocking poll on a single dispatch handle.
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

impl DispatchBackend for SharedMemoryKhpdBackend {
    fn id(&self) -> Backend {
        Backend::SharedMemoryWorker {
            backend_id: self.backend_id,
        }
    }

    fn capabilities(&self) -> BackendCapabilities {
        self.caps
    }

    fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}

    fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {
        panic!(
            "SharedMemoryKhpdBackend does not support dispatch_one; \
             use dispatch_marshal / dispatch_marshal_batch"
        );
    }

    fn register_kernel(&self, name: &str, _source: &[u8]) -> Result<KernelHandle, BackendError> {
        let id = pass_registry::hash_name(name);
        Ok(KernelHandle(id as u64))
    }

    fn dispatch_kernel(
        &self,
        _handle: KernelHandle,
        _count: u32,
        _args: &[crate::backend::KernelArg<'_>],
    ) -> Result<(), BackendError> {
        // KHPD's slot has 8-byte inline args; the generic
        // `KernelArg` wire format needs at least 10 bytes for the
        // adder case. Callers route through `dispatch_marshal` /
        // `dispatch_marshal_batch` with raw payloads instead.
        Err(BackendError::NotSupported)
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
        d.push(format!("flynnel_khpd_be_d_{pid}_{nonce}_{label}.bin"));
        l.push(format!("flynnel_khpd_be_l_{pid}_{nonce}_{label}.bin"));
        (d, l)
    }

    #[test]
    fn dispatch_marshal_batch_round_trips() {
        let (d, l) = temp_paths("batch_round_trip");
        let be = SharedMemoryKhpdBackend::create(0, &d, &l, 16, 64).expect("create");

        let id = hash_name("flynnel.test.khpd.adder");
        register(id, |args| {
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        let mut payloads = Vec::with_capacity(6);
        for i in 0..6u32 {
            let mut p = [0u8; 8];
            p[..4].copy_from_slice(&i.to_le_bytes());
            p[4..].copy_from_slice(&(i * 2).to_le_bytes());
            payloads.push(p);
        }
        let items: Vec<(u32, &[u8])> = payloads.iter().map(|p| (id, p.as_slice())).collect();
        let handles = be.dispatch_marshal_batch(&items).expect("dispatch");
        assert_eq!(handles.len(), 6);

        // Drain (2 publication lines for 6 items).
        let mut drained = 0;
        while drained < 6 {
            match be.drain_one_line().expect("drain") {
                Some(n) => drained += n,
                None => std::hint::spin_loop(),
            }
        }
        for (i, h) in handles.iter().enumerate() {
            let r = be.wait_handle(*h, 1024).expect("wait").expect("ok");
            let v = u32::from_le_bytes(r[..4].try_into().unwrap());
            assert_eq!(v, i as u32 + i as u32 * 2);
        }

        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    /// A call or a batch that a full ring refuses is not staged, so a caller
    /// that tries again sends it once. The calls staged before it are sent.
    #[test]
    fn a_refused_call_runs_once_after_a_retry() {
        let (d, l) = temp_paths("refused");
        let be = SharedMemoryKhpdBackend::create(0, &d, &l, 2, 64).expect("create");
        let id = hash_name("flynnel.test.khpd.refused");
        let ran: std::sync::Arc<[AtomicU64; 12]> = Default::default();
        let count = std::sync::Arc::clone(&ran);
        register(id, move |args| {
            count[args[0] as usize].fetch_add(1, Ordering::Relaxed);
            Ok(args.to_vec())
        });
        let mut handles: Vec<_> =
            (0..8u8).map(|n| be.dispatch_marshal(id, &[n; 8]).expect("sent or staged")).collect();
        let batch: [(u32, &[u8]); 3] = [(id, &[9; 8]), (id, &[10; 8]), (id, &[11; 8])];
        assert!(be.dispatch_marshal(id, &[8; 8]).is_err(), "two lines are the ring");
        assert!(be.dispatch_marshal_batch(&batch).is_err());
        while be.drain_one_line().expect("the calls run").is_some() {}
        handles.push(be.dispatch_marshal(id, &[8; 8]).expect("sent with the two before it"));
        handles.extend(be.dispatch_marshal_batch(&batch).expect("sent"));
        while be.drain_one_line().expect("the calls run").is_some() {}
        assert!(ran.iter().all(|times| times.load(Ordering::Relaxed) == 1), "{ran:?}");
        assert_eq!(be.dispatched(), 12);
        for (n, handle) in handles.into_iter().enumerate() {
            assert_eq!(be.wait_handle(handle, 1).expect("a cell"), Ok(vec![n as u8; 8]));
        }
        assert!(be.latches.take_cells(64).is_ok(), "refused calls keep no reply cell");
        assert!(unregister(id).is_some(), "the handler was registered");
        drop(be);
        std::fs::remove_file(&d).expect("the deque's file is removed");
        std::fs::remove_file(&l).expect("the arena's file is removed");
    }

    #[test]
    fn dispatch_marshal_auto_flushes_at_line_items() {
        let (d, l) = temp_paths("auto_flush");
        let be = SharedMemoryKhpdBackend::create(0, &d, &l, 8, 32).expect("create");

        let id = hash_name("flynnel.test.khpd.add2");
        register(id, |args| {
            let a = u32::from_le_bytes(args[0..4].try_into().unwrap());
            let b = u32::from_le_bytes(args[4..8].try_into().unwrap());
            Ok((a + b).to_le_bytes().to_vec())
        });

        // Stage LINE_ITEMS items; the LINE_ITEMS-th call auto-flushes.
        let mut handles = Vec::new();
        for i in 0..LINE_ITEMS as u32 {
            let mut p = [0u8; 8];
            p[..4].copy_from_slice(&i.to_le_bytes());
            p[4..].copy_from_slice(&(10 + i).to_le_bytes());
            handles.push(be.dispatch_marshal(id, &p).expect("dispatch"));
        }
        // Drain the published line.
        match be.drain_one_line().expect("drain") {
            Some(n) => assert_eq!(n, LINE_ITEMS),
            None => panic!("expected drained line"),
        }
        for (i, h) in handles.iter().enumerate() {
            let r = be.wait_handle(*h, 1024).expect("wait").expect("ok");
            let v = u32::from_le_bytes(r[..4].try_into().unwrap());
            assert_eq!(v, (i as u32) + (10 + i as u32));
        }
        unregister(id);
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn dispatch_one_panics() {
        let (d, l) = temp_paths("panic");
        let be = SharedMemoryKhpdBackend::create(0, &d, &l, 2, 8).expect("create");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.dispatch_one(Box::new(|| ()));
        }));
        assert!(r.is_err());
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }

    #[test]
    fn oversize_args_rejected() {
        let (d, l) = temp_paths("oversize");
        let be = SharedMemoryKhpdBackend::create(0, &d, &l, 2, 8).expect("create");
        let big = vec![0u8; KHPD_ARGS_INLINE_BYTES + 1];
        let err = be.dispatch_marshal(0, &big).expect_err("oversize");
        match err {
            BackendError::Launch(msg) => assert!(msg.contains("exceeds slot capacity")),
            other => panic!("expected Launch, got {other:?}"),
        }
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }
}
