//! `DispatchBackend` impl over [`super::urd::UrdDeque`] + MMF
//! latch arena. Push-based cross-process dispatch with one
//! per-thief mailbox cache line; the owner targets a thief by
//! round-robin (or by an explicit thief index).

#![allow(clippy::missing_errors_doc)]

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use super::chase_lev_backend::{DispatchHandle, no_cell};
use super::khpd::{KHPD_ARGS_INLINE_BYTES, LineItem};
use super::khpd_backend::{item, run_items};
use super::latch_mmf::{MmfLatchArena, spin_phase};
use super::pass_registry;
use super::stager::StagingTable;
use super::urd::{Drain, MAILBOX_ITEMS, SharedUrd, UrdDeque};

use crate::backend::{Backend, BackendCapabilities, BackendError, DispatchBackend, KernelHandle};

/// `DispatchBackend` impl over a URD deque + MMF latch arena. Any number
/// of threads can send and drain through one backend.
pub struct SharedMemoryUrdBackend {
    deque: SharedUrd,
    latches: MmfLatchArena,
    backend_id: u32,
    deque_path: PathBuf,
    latches_path: PathBuf,
    caps: BackendCapabilities,
    /// Items in published batches. Staged items are counted by `pending`.
    published: AtomicU64,
    /// Staging buffers, one per staging thread. Items accumulate in
    /// the caller's own buffer until `flush()` (or auto-flush at
    /// MAILBOX_ITEMS) publishes one mailbox-worth via
    /// [`UrdDeque::publish_round_robin`].
    ///
    /// A buffer per thread rather than one behind a mutex: staging is
    /// owner-side, so there is nothing to exclude, and it is the
    /// faster arm besides. See [`super::stager`] for the measurement.
    pending: StagingTable<LineItem>,
}

impl SharedMemoryUrdBackend {
    /// Create the URD deque + latch arena.
    pub fn create(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
        n_mailboxes: usize,
        latch_capacity: usize,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = UrdDeque::create(&deque_path, n_mailboxes)
            .map(SharedUrd::new)
            .map_err(|e| BackendError::Memory(format!("create URD deque: {e}")))?;
        let latches = MmfLatchArena::create(&latches_path, latch_capacity)
            .map_err(|e| BackendError::Memory(format!("create latch arena: {e}")))?;
        let caps = Self::caps_for(deque.n_mailboxes());
        Ok(Self {
            deque,
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
            published: AtomicU64::new(0),
            pending: StagingTable::new(),
        })
    }

    /// Attach to an existing URD deque + latch arena.
    pub fn open(
        backend_id: u32,
        deque_path: impl Into<PathBuf>,
        latches_path: impl Into<PathBuf>,
    ) -> Result<Self, BackendError> {
        let deque_path = deque_path.into();
        let latches_path = latches_path.into();
        let deque = UrdDeque::open(&deque_path)
            .map(SharedUrd::new)
            .map_err(|e| BackendError::Memory(format!("open URD deque: {e}")))?;
        let latches = MmfLatchArena::open(&latches_path)
            .map_err(|e| BackendError::Memory(format!("open latch arena: {e}")))?;
        let caps = Self::caps_for(deque.n_mailboxes());
        Ok(Self {
            deque,
            latches,
            backend_id,
            deque_path,
            latches_path,
            caps,
            published: AtomicU64::new(0),
            pending: StagingTable::new(),
        })
    }

    fn caps_for(n_mailboxes: usize) -> BackendCapabilities {
        BackendCapabilities {
            simt_width: 1,
            max_threads_in_flight: (n_mailboxes * MAILBOX_ITEMS).max(1) as u32,
            launch_latency_ns: 150,
            h2d_bw_bytes_per_sec: 0,
        }
    }

    /// Path of the URD deque file.
    pub fn deque_path(&self) -> &std::path::Path {
        &self.deque_path
    }

    /// Path of the latch arena file.
    pub fn latches_path(&self) -> &std::path::Path {
        &self.latches_path
    }

    /// Total items dispatched.
    pub fn dispatched(&self) -> u64 {
        self.published.load(Ordering::Relaxed) + self.pending.staged_total() as u64
    }

    /// Publishes one batch to the next mailbox and counts it.
    fn send(&self, batch: &[LineItem]) -> Result<(), BackendError> {
        let sent = self
            .deque
            .publish_round_robin(batch)
            .map_err(|e| BackendError::Launch(format!("URD publish: {e:?}")))?;
        self.published.fetch_add(sent as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Owner-side: stage one item + auto-flush at MAILBOX_ITEMS.
    /// Returns a [`DispatchHandle`] the caller waits on.
    pub fn dispatch_marshal(
        &self,
        closure_id: u32,
        args: &[u8],
    ) -> Result<DispatchHandle, BackendError> {
        if args.len() > KHPD_ARGS_INLINE_BYTES {
            return Err(BackendError::Launch(format!(
                "URD args length {} exceeds slot capacity {}",
                args.len(),
                KHPD_ARGS_INLINE_BYTES
            )));
        }
        let cell = self.latches.take_cell().map_err(no_cell)?;
        // Published straight out of the caller's own buffer. The
        // buffer belongs to this thread, so holding it across the
        // publish blocks nobody, and clearing it afterward keeps its
        // capacity where handing the vector away would make the next
        // batch allocate. When the publish fails, this call's item is
        // taken back, so an error means that the call was not sent and
        // will not be.
        let sent = item(closure_id, cell, args).and_then(|item| {
            self.pending.with_mine(|buffer| {
                buffer.push(item);
                if buffer.len() < MAILBOX_ITEMS {
                    return Ok(());
                }
                match self.send(buffer) {
                    Ok(()) => {
                        buffer.clear();
                        Ok(())
                    }
                    Err(error) => {
                        buffer.pop();
                        Err(error)
                    }
                }
            })
        });
        match sent {
            Ok(()) => Ok(DispatchHandle { cell }),
            Err(error) => {
                self.latches.give_back(&[cell]);
                Err(error)
            }
        }
    }

    /// Owner-side: stage N items, then publish in round-robin
    /// batches of MAILBOX_ITEMS items each. This is the
    /// producer-fast entry point.
    pub fn dispatch_marshal_batch(
        &self,
        items: &[(u32, &[u8])],
    ) -> Result<Vec<DispatchHandle>, BackendError> {
        let cells = self.latches.take_cells(items.len()).map_err(no_cell)?;
        // Every item is built before the first is sent, so arguments that
        // do not fit send nothing.
        let built: Result<Vec<_>, _> =
            items.iter().zip(&cells).map(|((id, args), cell)| item(*id, *cell, args)).collect();
        // Publish in MAILBOX_ITEMS-sized chunks via round-robin.
        let sent = built.and_then(|line_items| {
            line_items.chunks(MAILBOX_ITEMS).try_for_each(|chunk| self.send(chunk))
        });
        match sent {
            Ok(()) => Ok(cells.into_iter().map(|cell| DispatchHandle { cell }).collect()),
            Err(error) => {
                self.latches.give_back(&cells);
                Err(error)
            }
        }
    }

    /// Owner-side: explicit flush of the calling thread's staged
    /// items. Each staging thread accumulates and flushes its own, so
    /// this leaves every other thread's buffer where it is.
    pub fn flush(&self) -> Result<usize, BackendError> {
        self.pending.with_mine(|buffer| {
            // The buffer has less than one mailbox of items, because
            // dispatch_marshal publishes a full one. It is cleared once they
            // are sent.
            let staged = buffer.len();
            self.send(buffer)?;
            buffer.clear();
            Ok(staged)
        })
    }

    /// Peer-side: drain one mailbox (`mailbox_idx`) and execute
    /// every item via the local pass_registry.
    pub fn drain_mailbox(&self, mailbox_idx: usize) -> Result<Option<usize>, BackendError> {
        let result = match self.deque.drain_mailbox(mailbox_idx) {
            Drain::Success(r) => r,
            Drain::Empty => return Ok(None),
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

impl DispatchBackend for SharedMemoryUrdBackend {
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
            "SharedMemoryUrdBackend does not support dispatch_one; \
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
        // Same rationale as KHPD: 8-byte inline args don't fit the
        // generic KernelArg wire envelope. Callers route through
        // dispatch_marshal / dispatch_marshal_batch with raw 8-byte
        // payloads.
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
        d.push(format!("flynnel_urd_be_d_{pid}_{nonce}_{label}.bin"));
        l.push(format!("flynnel_urd_be_l_{pid}_{nonce}_{label}.bin"));
        (d, l)
    }

    /// Four threads send through one mailbox while two others drain it, and
    /// each call has its own reply.
    #[test]
    fn threads_that_send_through_one_mailbox_lose_no_call() {
        const SENDERS: u32 = 4;
        const EACH: u32 = if cfg!(miri) { 12 } else { 300 };
        const REPLIES: usize = if cfg!(miri) { 64 } else { 4096 };
        let (d, l) = temp_paths("senders");
        let be = SharedMemoryUrdBackend::create(0, &d, &l, 1, REPLIES).expect("create");
        let id = hash_name("urd_backend::echo");
        register(id, |args: &[u8]| Ok(args.to_vec()));
        let done = std::sync::atomic::AtomicU32::new(0);
        std::thread::scope(|scope| {
            for sender in 0..SENDERS {
                let (be, done) = (&be, &done);
                scope.spawn(move || {
                    for i in 0..EACH {
                        let sent = u64::from(sender * EACH + i).to_le_bytes();
                        let handle = be.dispatch_marshal(id, &sent).expect("the call is staged");
                        assert_eq!(be.flush().expect("the batch is sent"), 1);
                        let reply = be.wait_handle(handle, 64).expect("the cell is valid");
                        assert_eq!(reply.expect("the handler has a reply"), sent);
                    }
                    done.fetch_add(1, Ordering::Release);
                });
            }
            for _ in 0..2 {
                let (be, done) = (&be, &done);
                scope.spawn(move || {
                    while done.load(Ordering::Acquire) < SENDERS {
                        if be.drain_mailbox(0).expect("the items are valid").is_none() {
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

    #[test]
    fn dispatch_marshal_batch_round_trips_across_mailboxes() {
        let (d, l) = temp_paths("batch");
        // n_mailboxes=4 so 6 items (2 batches of MAILBOX_ITEMS=3
        // each) land in different mailboxes via round-robin. This
        // eliminates the `publish_to` spin-wait that would deadlock
        // under parallel-test load when only a single mailbox is
        // available and no concurrent drain thread is running. The
        // test drains all 4 mailboxes sequentially after dispatch.
        let be = SharedMemoryUrdBackend::create(0, &d, &l, 4, 64).expect("create");
        let id = hash_name("flynnel.test.urd.adder");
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
        let items: Vec<(u32, &[u8])> =
            payloads.iter().map(|p| (id, p.as_slice())).collect();
        // With 4 mailboxes and 2 batches, round-robin lands batch 0
        // in mailbox 0 and batch 1 in mailbox 1. Neither publish
        // call spin-waits because both target mailboxes are EMPTY
        // (fresh init).
        let handles = be.dispatch_marshal_batch(&items).expect("dispatch");
        assert_eq!(handles.len(), 6);

        // Drain every mailbox (sequential; no concurrency required).
        let mut total_drained = 0usize;
        for mb in 0..4 {
            if let Some(n) = be.drain_mailbox(mb).expect("drain") {
                total_drained += n;
            }
        }
        assert_eq!(total_drained, 6, "all 6 items must drain across mailboxes 0..3");

        // Every handle's latch was published by drain_mailbox; wait
        // resolves immediately. The handle->mailbox mapping is
        // round-robin-positional, so handles[0..3] land in
        // mailbox 0's published batch and handles[3..6] in mailbox 1.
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
    fn dispatch_one_panics() {
        let (d, l) = temp_paths("panic");
        let be = SharedMemoryUrdBackend::create(0, &d, &l, 1, 8).expect("create");
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.dispatch_one(Box::new(|| ()));
        }));
        assert!(r.is_err());
        std::fs::remove_file(&d).ok();
        std::fs::remove_file(&l).ok();
    }
}
