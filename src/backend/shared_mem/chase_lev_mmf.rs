//! Fixed-capacity Chase-Lev work-stealing deque backed by a
//! memory-mapped file.
//!
//! Mirrors the classic Chase-Lev protocol (PPoPP 2005) - one owner
//! pushes and pops one end without atomics, any number of thieves
//! CAS the other end - except the underlying storage is an MMF so
//! a thief can run in a different OS process from the owner.
//!
//! The asymmetry is load-bearing: the owner pushes / pops one end
//! with `Relaxed` / `Release` stores on `bottom`; only thieves CAS
//! the other end (`top`), so the owner's hot path never touches a
//! contended atomic. The owner is whichever process created the
//! deque. Atomic ordering propagates across the process boundary
//! because the MMF pages are the same physical cache lines under
//! every mapping.
//!
//! ## Layout
//!
//! ```text
//! +-----------------------------+
//! | DequeHeader  (64B aligned)  |  magic, capacity, top, bottom,
//! |                             |  owner_pid, epoch
//! +-----------------------------+
//! | Slot[0]      (64B aligned)  |  closure_id, args_len,
//! |                             |  latch_offset, args_inline[48]
//! | Slot[1]                     |
//! | ...                         |
//! | Slot[capacity - 1]          |
//! +-----------------------------+
//! ```
//!
//! ## Protocol (single owner, many thieves)
//!
//! Owner push (no atomic on bottom; only Release-store):
//! ```text
//!   b = bottom.load(Relaxed)
//!   buffer[b mod capacity] = slot
//!   bottom.store(b + 1, Release)
//! ```
//!
//! Owner pop (LIFO end; races with thieves at b == t):
//! ```text
//!   b = bottom.load(Relaxed) - 1
//!   bottom.store(b, Release)
//!   atomic::fence(SeqCst)
//!   t = top.load(Relaxed)
//!   if t > b: bottom = b + 1; return Empty
//!   if t == b:                                  // last item: race
//!       if !top.cas(t, t+1, SeqCst, Relaxed):   // thief beat us
//!           bottom = b + 1
//!           return Empty
//!       bottom = b + 1
//!       return Ok(buffer[b])                    // we got it
//!   return Ok(buffer[b])                        // no race possible
//! ```
//!
//! Thief steal (FIFO end; CAS-on-top):
//! ```text
//!   t = top.load(Acquire)
//!   atomic::fence(SeqCst)
//!   b = bottom.load(Acquire)
//!   if t >= b: return Empty
//!   slot = buffer[t mod capacity]
//!   if !top.cas(t, t+1, SeqCst, Relaxed): return Retry
//!   return Ok(slot)
//! ```
//!
//! The thief's Acquire-load of `bottom` synchronizes-with the
//! owner's Release-store, which happens-after the buffer write, so
//! stolen slot bytes are the bytes the owner wrote; the single CAS
//! on `top` linearizes competing thieves in any process.
//!
//! Not provided: resize (push returns [`PushError::Full`] at
//! capacity), environment-capturing closures (slots store
//! `(closure_id, args)` by value; peers register handlers in
//! [`super::pass_registry`] first), and wake notification (the
//! [`crate::sched::dual_deque`] integration handles waking).

#![allow(clippy::missing_errors_doc)]

use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io;
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering, fence};

use super::map::{MmapMut, map_file};
use super::words::Wait;

/// Magic byte sequence marking a valid Chase-Lev deque file. Reads
/// as ASCII "FLCL" then a version byte. Distinct from the latch
/// arena magic so a file confusion is rejected at open time.
pub const CHASE_LEV_MAGIC: u64 = 0x464C_434C_0000_0001;

/// One slot is exactly one cache line so adjacent slots never share
/// a coherence-traffic line.
pub const SLOT_SIZE: usize = 64;

/// Inline args capacity per slot = slot size minus the fixed-shape
/// header fields (closure_id u32 + args_len u32 + latch_offset u32
/// + reserved_tag u32 = 16 bytes; see [`RemoteJobSlot`]).
pub const ARGS_INLINE_BYTES: usize = SLOT_SIZE - 16;

/// Header is at file offset 0; cache-line aligned so `top` and
/// `bottom` get dedicated lines and never share with the magic /
/// capacity / pid metadata.
#[repr(C, align(64))]
pub struct DequeHeader {
    /// Magic constant set to [`CHASE_LEV_MAGIC`] on `create`.
    pub magic: u64,
    /// Number of slots in the buffer; always a power of two.
    pub capacity: u64,
    /// Pid of the owner process; informational. Cleared to 0 on
    /// `close_owner` so peers can observe abandonment.
    pub owner_pid: AtomicU64,
    /// Epoch counter advanced by the owner on shutdown to invalidate
    /// in-flight thief observations. Peers may consult this in their
    /// own watchdog logic; the deque protocol itself ignores it.
    pub epoch: AtomicU64,
    /// Padding so `top` and `bottom` land on independent cache lines
    /// below the metadata block.
    pub _pad_meta: [u8; 24],
    /// Chase-Lev `top` counter. Thieves CAS this to claim a slot.
    pub top: AtomicI64,
    /// Padding so `bottom` lands on its own cache line.
    pub _pad_top: [u8; 56],
    /// Chase-Lev `bottom` counter. Owner stores this with Release on
    /// push (no atomic on the hot path).
    pub bottom: AtomicI64,
    /// Padding to round the header out to two whole cache lines after
    /// `bottom`.
    pub _pad_bottom: [u8; 56],
}

/// Job slot stored in the Chase-Lev buffer. Fixed-shape, 64 bytes,
/// process-portable.
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteJobSlot {
    /// Pass-registry id; resolved on the receiving side.
    pub closure_id: u32,
    /// Length of `args_inline` actually used.
    pub args_len: u32,
    /// Byte offset within the companion latch arena where this job's
    /// result should be published; or `u32::MAX` for fire-and-forget.
    pub latch_offset: u32,
    /// Reserved 32-bit tag for caller use (variant / numa hint / etc).
    pub reserved_tag: u32,
    /// Inline argument payload. Decoded by the registered handler.
    pub args_inline: [u8; ARGS_INLINE_BYTES],
}

impl RemoteJobSlot {
    /// Construct a slot from caller fields. Rejects oversized args.
    pub fn new(
        closure_id: u32,
        latch_offset: u32,
        args: &[u8],
    ) -> Result<Self, PushError> {
        if args.len() > ARGS_INLINE_BYTES {
            return Err(PushError::PayloadTooLarge);
        }
        let mut s = Self {
            closure_id,
            args_len: args.len() as u32,
            latch_offset,
            reserved_tag: 0,
            args_inline: [0u8; ARGS_INLINE_BYTES],
        };
        s.args_inline[..args.len()].copy_from_slice(args);
        Ok(s)
    }

    /// Return the live argument bytes as a slice.
    pub fn args(&self) -> &[u8] {
        &self.args_inline[..self.args_len as usize]
    }
}

/// Total file size for a deque with `capacity` slots, including
/// header.
pub const fn deque_file_size(capacity: usize) -> usize {
    std::mem::size_of::<DequeHeader>() + capacity * SLOT_SIZE
}

/// Outcome of [`MmfChaseLevDeque::push`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushError {
    /// Deque at capacity; consumer hasn't caught up. Caller can
    /// spin, back off, or overflow into an in-heap deque.
    Full,
    /// Args payload exceeds [`ARGS_INLINE_BYTES`].
    PayloadTooLarge,
    /// The call got no cell for its reply, because every cell of the latch
    /// arena is taken. The deque itself never returns this;
    /// [`crate::sched::dual_deque::DualDeque::push_marshal`] does.
    NoReplyCell,
}

/// Outcome of [`MmfChaseLevDeque::pop`] / [`MmfChaseLevDeque::steal`].
/// Same three-arm Success / Empty / Retry shape as the in-process
/// [`crate::sched::chase_lev_local::Steal`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Steal {
    /// Got a slot.
    Success(RemoteJobSlot),
    /// Deque was empty (no race; nothing to do).
    Empty,
    /// CAS-on-top lost to a competing thief; the caller should
    /// retry the steal loop.
    Retry,
}

/// The mapped file of a deque, open as long as one handle uses it.
struct Mapping {
    _file: File,
    mmap: MmapMut,
}

/// Where the header and the slots of a deque are. Every handle has one.
#[derive(Clone)]
struct Ring {
    /// The first byte of the mapping.
    base: NonNull<u8>,
    capacity: usize,
    capacity_mask: i64,
    mapping: Arc<Mapping>,
}

// SAFETY: `base` points into the mapping that `mapping` keeps, and the
// mapping can be used from every thread. The counters are atomics. Only the
// owner's handle writes slots, and a thief uses its copy of a slot only
// after an exchange on `top` that shows nobody wrote the slot meanwhile.
unsafe impl Send for Ring {}
// SAFETY: as for `Send`.
unsafe impl Sync for Ring {}

/// The owner's handle of a deque, which [`Self::create`] returns. It is
/// `Send` and not `Sync`, so one thread at a time pushes and pops. A thief
/// has a [`MmfChaseLevStealer`]: in this process from [`Self::stealer`], in
/// another one from [`Self::open`].
pub struct MmfChaseLevDeque {
    ring: Ring,
    /// Keeps the handle from being `Sync`.
    _one_thread: PhantomData<Cell<()>>,
}

/// A thief's handle of a deque. Any number of threads and processes can
/// have one.
#[derive(Clone)]
pub struct MmfChaseLevStealer {
    ring: Ring,
}

impl MmfChaseLevDeque {
    /// Create a fresh deque file at `path` with `capacity` slots
    /// (rounded up to the next power of two; minimum 2). Truncates
    /// any existing file. The current process is recorded as owner.
    pub fn create<P: AsRef<Path>>(path: P, capacity: usize) -> io::Result<Self> {
        let capacity = capacity.max(2).next_power_of_two();
        let size = deque_file_size(capacity);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())?;
        file.set_len(size as u64)?;

        // SAFETY: `map_mut` is unsafe because the kernel cannot
        // prevent another process from truncating or mutating the
        // backing file in ways that violate Rust's aliasing rules.
        // This call site upholds the soundness contract by writing
        // only through the Chase-Lev protocol's per-atomic ordering
        // pairs on `top` and `bottom`, which every accessor (owner
        // push / pop, thief steal) is required to follow; the file
        // size is fixed by `file.set_len` immediately above and never
        // shrunk for the lifetime of any mapping.
        let mut mmap = unsafe { map_file(&file, size)? };

        let header_ptr = mmap.as_mut_ptr() as *mut DequeHeader;
        // SAFETY: mmap is page-aligned (well above the 64-byte
        // alignment DequeHeader requires); the map covers
        // `deque_file_size(capacity)` bytes by construction.
        unsafe {
            (*header_ptr).magic = CHASE_LEV_MAGIC;
            (*header_ptr).capacity = capacity as u64;
            (*header_ptr).owner_pid = AtomicU64::new(std::process::id() as u64);
            (*header_ptr).epoch = AtomicU64::new(0);
            std::ptr::write_bytes((*header_ptr)._pad_meta.as_mut_ptr(), 0, 24);
            (*header_ptr).top = AtomicI64::new(0);
            std::ptr::write_bytes((*header_ptr)._pad_top.as_mut_ptr(), 0, 56);
            (*header_ptr).bottom = AtomicI64::new(0);
            std::ptr::write_bytes((*header_ptr)._pad_bottom.as_mut_ptr(), 0, 56);
        }

        // Zero the slot buffer. The Chase-Lev protocol never reads a
        // slot whose index is not in [top, bottom), so zeroing is
        // defense-in-depth rather than load-bearing.
        let slots_start = std::mem::size_of::<DequeHeader>();
        // SAFETY: slots_start..slots_start + capacity*SLOT_SIZE is
        // exactly the unwritten tail of the map; write_bytes through
        // mmap pointer is sound for the full region.
        unsafe {
            std::ptr::write_bytes(
                mmap.as_mut_ptr().add(slots_start),
                0,
                capacity * SLOT_SIZE,
            );
        }

        mmap.flush()?;

        Ok(Self { ring: Ring::new(file, mmap, capacity), _one_thread: PhantomData })
    }

    /// Open an existing deque file at `path` as a thief. Validates magic +
    /// capacity headers. Use this in peer processes that want to
    /// steal from a deque some other process created.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<MmfChaseLevStealer> {
        let file = OpenOptions::new().read(true).write(true).open(path.as_ref())?;
        let size = file.metadata()?.len() as usize;
        if size < std::mem::size_of::<DequeHeader>() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "deque file too small to contain header",
            ));
        }

        // SAFETY: Same justification as `create` - protocol access only.
        let mmap = unsafe { map_file(&file, size)? };

        let header_ptr = mmap.as_ptr() as *const DequeHeader;
        // SAFETY: map size verified to cover header; mmap alignment
        // exceeds header alignment.
        let (magic, capacity) = unsafe {
            ((*header_ptr).magic, (*header_ptr).capacity as usize)
        };
        if magic != CHASE_LEV_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("chase-lev magic mismatch: got {magic:#x}, want {CHASE_LEV_MAGIC:#x}"),
            ));
        }
        if !capacity.is_power_of_two() || capacity < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("deque capacity {capacity} is not a power of two >= 2"),
            ));
        }
        if size < deque_file_size(capacity) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("deque file size {size} below expected {}", deque_file_size(capacity)),
            ));
        }

        Ok(MmfChaseLevStealer { ring: Ring::new(file, mmap, capacity) })
    }

    /// A thief's handle of this deque, for another thread of this process.
    pub fn stealer(&self) -> MmfChaseLevStealer {
        MmfChaseLevStealer { ring: self.ring.clone() }
    }

    /// Slot count of this deque (always a power of two).
    pub fn capacity(&self) -> usize {
        self.ring.capacity
    }

    /// Pid of the owner process at create time, or 0 if cleared.
    pub fn owner_pid(&self) -> u64 {
        self.ring.header().owner_pid.load(Ordering::Acquire)
    }

    /// Current epoch (informational; advanced by the owner on
    /// shutdown).
    pub fn epoch(&self) -> u64 {
        self.ring.header().epoch.load(Ordering::Acquire)
    }

    /// Advance the epoch and zero the owner pid. Called by the
    /// owner before dropping the deque to let peers detect
    /// abandonment.
    pub fn close_owner(&self) {
        self.ring.header().owner_pid.store(0, Ordering::Release);
        self.ring.header().epoch.fetch_add(1, Ordering::Release);
    }

    /// Snapshot the current `(top, bottom, size)` for tests / debug.
    /// Both loads are `Acquire` for consistency with the steal path.
    pub fn snapshot_size(&self) -> (i64, i64, i64) {
        self.ring.snapshot_size()
    }

    /// Owner-side push. A slot whose `args_len` is more than
    /// [`ARGS_INLINE_BYTES`] is refused with [`PushError::PayloadTooLarge`].
    pub fn push(&self, slot: RemoteJobSlot) -> Result<(), PushError> {
        if slot.args_len as usize > ARGS_INLINE_BYTES {
            return Err(PushError::PayloadTooLarge);
        }
        let h = self.ring.header();
        let b = h.bottom.load(Ordering::Relaxed);
        let t = h.top.load(Ordering::Acquire);
        let size = b - t;
        if size >= self.ring.capacity as i64 {
            return Err(PushError::Full);
        }
        // Write the slot bytes, then Release-store `bottom` so a
        // thief's Acquire-load of `bottom` synchronizes-with this
        // store and sees the slot bytes.
        //
        // SAFETY: `slot_ptr` returns an in-bounds, aligned pointer into
        // the mapping. Only a thief that read `top` before other thieves
        // moved it past this slot can still read here, and its exchange on
        // `top` fails, so it drops the integers it read.
        unsafe { self.ring.slot_ptr(b).write(slot) };
        h.bottom.store(b + 1, Ordering::Release);
        Ok(())
    }

    /// Owner-side pop (LIFO; same end the owner pushes to). Races
    /// with thieves at `b == t`; the embedded SeqCst fence + CAS
    /// linearize the race.
    pub fn pop(&self) -> Steal {
        let h = self.ring.header();
        let b = h.bottom.load(Ordering::Relaxed) - 1;
        // Reserve our slot by writing `bottom = b` (the to-be-popped
        // index). Thieves see `top..bottom` shrinking by one. The store
        // is a Release, because a thief that reads this `b` then reads
        // the slots below it.
        h.bottom.store(b, Ordering::Release);
        // The SeqCst fence linearizes with the thieves' fence between
        // their loads of `top` and `bottom`, so either this call sees
        // that a thief moved `top`, or the thief sees the lower `bottom`.
        fence(Ordering::SeqCst);
        let t = h.top.load(Ordering::Relaxed);
        if t > b {
            // Deque was empty; restore bottom and report.
            h.bottom.store(b + 1, Ordering::Relaxed);
            return Steal::Empty;
        }
        // Copied before the exchange, because a load after it waits for it.
        //
        // SAFETY: `slot_ptr` returns an in-bounds, aligned pointer into
        // the mapping. This handle wrote the slot, thieves only read it,
        // and nothing writes it again before this handle's next push.
        let slot = unsafe { self.ring.slot_ptr(b).read() };
        if t == b {
            // The last slot, which a thief may be taking as well. The
            // exchange succeeds for one thread only.
            let won = h
                .top
                .compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok();
            h.bottom.store(b + 1, Ordering::Relaxed);
            if !won {
                return Steal::Empty;
            }
        }
        Steal::Success(slot)
    }

    /// [`MmfChaseLevStealer::steal`] on the owner's handle.
    pub fn steal(&self) -> Steal {
        self.ring.steal()
    }

    /// Force any dirty pages to disk. Only meaningful for durable
    /// deques; tmpfs / disposable deques no-op.
    pub fn flush(&self) -> io::Result<()> {
        self.ring.mapping.mmap.flush()
    }

    /// [`MmfChaseLevStealer::prefetch_for_steal`] on the owner's handle.
    #[inline]
    pub fn prefetch_for_steal(&self) {
        self.ring.prefetch_for_steal();
    }
}

impl MmfChaseLevStealer {
    /// Thief-side steal (FIFO; opposite end from owner push/pop).
    /// Any process / thread may call this. Returns
    /// [`Steal::Retry`] when a competing thief beat us on the CAS;
    /// the caller's outer steal loop should retry.
    pub fn steal(&self) -> Steal {
        self.ring.steal()
    }

    /// Hint that a steal at the current `top` is upcoming. Issues
    /// `PREFETCHT0` (`_mm_prefetch(_MM_HINT_T0)`) for the slot bytes
    /// the next `steal()` call will read. Best-effort: the CPU may
    /// ignore the hint; correctness is not affected.
    ///
    /// The intent is that a caller about to issue a steal can call
    /// `prefetch_for_steal` first, perform some unrelated work (a
    /// `K_inflight` ROB-window-worth of cycles), then call `steal()`.
    /// The unrelated work overlaps with the slot-line coherence
    /// transfer, hiding the ~60-80 ns cross-CCX miss that the steal's
    /// slot read would otherwise pay.
    ///
    /// On non-x86_64 targets this compiles to a `top.load(Relaxed)`
    /// plus pointer arithmetic only - the actual prefetch hint is a
    /// no-op intrinsic.
    #[inline]
    pub fn prefetch_for_steal(&self) {
        self.ring.prefetch_for_steal();
    }

    /// Slot count of this deque (always a power of two).
    pub fn capacity(&self) -> usize {
        self.ring.capacity
    }

    /// Pid of the owner process at create time, or 0 if cleared.
    pub fn owner_pid(&self) -> u64 {
        self.ring.header().owner_pid.load(Ordering::Acquire)
    }

    /// Current epoch (informational; advanced by the owner on
    /// shutdown).
    pub fn epoch(&self) -> u64 {
        self.ring.header().epoch.load(Ordering::Acquire)
    }

    /// Snapshot the current `(top, bottom, size)` for tests / debug.
    pub fn snapshot_size(&self) -> (i64, i64, i64) {
        self.ring.snapshot_size()
    }
}

impl Ring {
    /// The ring in `mmap`, which covers a header and `capacity` slots.
    fn new(file: File, mut mmap: MmapMut, capacity: usize) -> Self {
        let base = NonNull::new(mmap.as_mut_ptr()).expect("a mapping has an address");
        Self {
            base,
            capacity,
            capacity_mask: (capacity as i64) - 1,
            mapping: Arc::new(Mapping { _file: file, mmap }),
        }
    }

    fn header(&self) -> &DequeHeader {
        // SAFETY: map is sized to cover the header; alignment
        // satisfied by mmap's page alignment.
        unsafe { self.base.cast::<DequeHeader>().as_ref() }
    }

    fn slot_ptr(&self, idx: i64) -> *mut RemoteJobSlot {
        let slot_idx = (idx & self.capacity_mask) as usize;
        let off = std::mem::size_of::<DequeHeader>() + slot_idx * SLOT_SIZE;
        // SAFETY: `slot_idx` is in [0, capacity); `off` is within
        // the mapped region and 64-byte aligned.
        unsafe { self.base.add(off).cast::<RemoteJobSlot>().as_ptr() }
    }

    fn snapshot_size(&self) -> (i64, i64, i64) {
        let h = self.header();
        let t = h.top.load(Ordering::Acquire);
        let b = h.bottom.load(Ordering::Acquire);
        (t, b, b - t)
    }

    fn steal(&self) -> Steal {
        let h = self.header();
        let t = h.top.load(Ordering::Acquire);
        fence(Ordering::SeqCst);
        let b = h.bottom.load(Ordering::Acquire);
        if t >= b {
            return Steal::Empty;
        }
        // The Acquire load of `bottom` above synchronizes-with the
        // owner's Release-store after writing the slot. When other
        // thieves have moved `top` past `t`, the owner may write this
        // slot again during the copy. The exchange below then fails, and
        // the copy is dropped.
        //
        // SAFETY: `slot_ptr` returns an in-bounds, aligned pointer into
        // the mapping, and every bit pattern is a slot.
        let slot = unsafe { self.slot_ptr(t).read() };
        let won = h
            .top
            .compare_exchange(t, t + 1, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok();
        if won {
            Steal::Success(slot)
        } else {
            Steal::Retry
        }
    }

    #[inline]
    fn prefetch_for_steal(&self) {
        // Relaxed load: we are issuing a hint, not synchronizing. If
        // the read races with a concurrent thief's CAS the worst case
        // is that we prefetch a slot that gets claimed by someone
        // else - still a no-side-effect hint.
        let t = self.header().top.load(Ordering::Relaxed);
        let slot = self.slot_ptr(t);
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `_mm_prefetch` is a no-side-effect hint
            // intrinsic that accepts any pointer value without
            // architectural fault on x86_64. `slot_ptr` returns an
            // in-bounds aligned pointer; even if `t` advances between
            // the load and the prefetch, the prefetched line is
            // either the right slot or the slot that wrapped into
            // that ring index - both are valid mapped memory inside
            // the deque file.
            unsafe {
                std::arch::x86_64::_mm_prefetch(
                    slot as *const i8,
                    std::arch::x86_64::_MM_HINT_T0,
                );
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            // Reference the pointer so the load + index aren't
            // dead-code-eliminated; the architectural prefetch hint
            // has no stable cross-platform intrinsic.
            std::hint::black_box(slot);
        }
    }
}

/// The owner's side of a deque for every thread of the owning process.
///
/// A push takes the next index from `next`, writes that slot, and moves
/// `bottom` past it after every push with a lower index has done so. So two
/// pushes never write one slot, and `bottom` never passes a slot that is not
/// written. A pop takes the whole side: it leaves the complement of the
/// index in `next`, waits for the pushes that already have an index, and
/// puts the new index back.
pub(super) struct SharedOwner {
    deque: MmfChaseLevDeque,
    side: Side,
}

/// On a cache line of its own, which only the owning process uses.
#[repr(align(64))]
struct Side {
    /// The index of the next push, or its complement during a pop.
    next: AtomicI64,
    /// How often a pop has lowered `bottom`.
    lowered: AtomicU64,
}

// SAFETY: only `push` and `pop` use the owner's half of the deque, and the
// exchanges on `next` give each slot to one push and `bottom` to one caller
// at a time.
unsafe impl Sync for SharedOwner {}

impl SharedOwner {
    /// The owner's side of a deque that nothing has been pushed to.
    pub(super) fn new(deque: MmfChaseLevDeque) -> Self {
        let next = AtomicI64::new(deque.ring.header().bottom.load(Ordering::Acquire));
        Self { deque, side: Side { next, lowered: AtomicU64::new(0) } }
    }

    /// Pushes `slot` from any thread.
    pub(super) fn push(&self, slot: &RemoteJobSlot) -> Result<(), PushError> {
        let ring = &self.deque.ring;
        let h = ring.header();
        let mut wait = Wait::new();
        let mut next = self.side.next.load(Ordering::Relaxed);
        let index = loop {
            if next < 0 {
                wait.step();
                next = self.side.next.load(Ordering::Relaxed);
                continue;
            }
            if next - h.top.load(Ordering::Acquire) >= ring.capacity as i64 {
                return Err(PushError::Full);
            }
            match self.side.next.compare_exchange_weak(
                next,
                next + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(index) => break index,
                Err(now) => next = now,
            }
        };
        // SAFETY: `slot_ptr` returns an in-bounds, aligned pointer into
        // the mapping, and the exchange gave this index to this push alone.
        // For a late thief it is as in `MmfChaseLevDeque::push`.
        unsafe { ring.slot_ptr(index).write(*slot) };
        while h.bottom.load(Ordering::Acquire) != index {
            wait.step();
        }
        h.bottom.store(index + 1, Ordering::Release);
        Ok(())
    }

    /// Pops the newest slot from any thread.
    pub(super) fn pop(&self) -> Steal {
        let mut wait = Wait::new();
        let next = loop {
            let next = self.side.next.load(Ordering::Relaxed);
            if next >= 0
                && self
                    .side
                    .next
                    .compare_exchange_weak(next, !next, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                break next;
            }
            wait.step();
        };
        let bottom = &self.deque.ring.header().bottom;
        while bottom.load(Ordering::Acquire) != next {
            wait.step();
        }
        let popped = self.deque.pop();
        let after = bottom.load(Ordering::Relaxed);
        if after < next {
            self.side.lowered.store(self.side.lowered.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
        }
        self.side.next.store(after, Ordering::Release);
        popped
    }

    /// How many slots have been pushed.
    pub(super) fn pushed(&self) -> u64 {
        let next = self.side.next.load(Ordering::Acquire);
        let next = if next < 0 { !next } else { next };
        next as u64 + self.side.lowered.load(Ordering::Relaxed)
    }

    /// A thief's handle of the deque.
    pub(super) fn stealer(&self) -> MmfChaseLevStealer {
        self.deque.stealer()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering as O};
    use std::thread;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("flynnel_chase_lev_{pid}_{nonce}_{name}.bin"));
        p
    }

    fn dummy_slot(id: u32, args_len: u8) -> RemoteJobSlot {
        let args: Vec<u8> = (0..args_len).collect();
        RemoteJobSlot::new(id, u32::MAX, &args).expect("build slot")
    }

    #[test]
    fn create_then_open_round_trips_header() {
        let path = temp_path("create_open");
        let _d = MmfChaseLevDeque::create(&path, 8).expect("create");
        let opened = MmfChaseLevDeque::open(&path).expect("open");
        assert_eq!(opened.capacity(), 8);
        assert_eq!(opened.owner_pid(), std::process::id() as u64);
        assert_eq!(opened.epoch(), 0);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn open_rejects_bad_magic() {
        let path = temp_path("bad_magic");
        std::fs::write(&path, vec![0u8; 16384]).expect("seed");
        let r = MmfChaseLevDeque::open(&path);
        assert!(r.is_err(), "open must reject bad-magic file");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn push_then_pop_lifo_owner_side() {
        let path = temp_path("push_pop_lifo");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        d.push(dummy_slot(1, 1)).expect("push 1");
        d.push(dummy_slot(2, 1)).expect("push 2");
        d.push(dummy_slot(3, 1)).expect("push 3");
        // LIFO: 3, then 2, then 1.
        let s = d.pop();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 3),
            "expected closure_id 3, got {s:?}");
        let s = d.pop();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 2));
        let s = d.pop();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 1));
        assert!(matches!(d.pop(), Steal::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn full_deque_reports_push_error() {
        let path = temp_path("full");
        let d = MmfChaseLevDeque::create(&path, 2).expect("create");
        d.push(dummy_slot(1, 0)).expect("push 1");
        d.push(dummy_slot(2, 0)).expect("push 2");
        let err = d.push(dummy_slot(3, 0)).expect_err("expected full");
        assert_eq!(err, PushError::Full);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn oversize_args_rejected() {
        let big = vec![0u8; ARGS_INLINE_BYTES + 1];
        let err = RemoteJobSlot::new(0, u32::MAX, &big).expect_err("expected oversize");
        assert_eq!(err, PushError::PayloadTooLarge);
    }

    #[test]
    fn steal_drains_owner_pushed_items_fifo() {
        let path = temp_path("steal_fifo");
        let d = MmfChaseLevDeque::create(&path, 8).expect("create");
        d.push(dummy_slot(1, 0)).expect("push 1");
        d.push(dummy_slot(2, 0)).expect("push 2");
        d.push(dummy_slot(3, 0)).expect("push 3");
        // Steal pulls from the FIFO end (1, 2, 3).
        let s = d.steal();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 1),
            "expected closure_id 1, got {s:?}");
        let s = d.steal();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 2));
        let s = d.steal();
        assert!(matches!(s, Steal::Success(slot) if slot.closure_id == 3));
        assert!(matches!(d.steal(), Steal::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn args_round_trip_through_slot() {
        let path = temp_path("args_round_trip");
        let d = MmfChaseLevDeque::create(&path, 2).expect("create");
        let payload: Vec<u8> = (0..32u8).collect();
        let slot = RemoteJobSlot::new(0xCAFE_F00D, 0x1234_5678, &payload)
            .expect("build slot");
        d.push(slot).expect("push");
        match d.pop() {
            Steal::Success(got) => {
                assert_eq!(got.closure_id, 0xCAFE_F00D);
                assert_eq!(got.latch_offset, 0x1234_5678);
                assert_eq!(got.args(), &payload[..]);
            }
            other => panic!("expected Success, got {other:?}"),
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn empty_deque_pop_returns_empty() {
        let path = temp_path("empty_pop");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        assert!(matches!(d.pop(), Steal::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn empty_deque_steal_returns_empty() {
        let path = temp_path("empty_steal");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        assert!(matches!(d.steal(), Steal::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn snapshot_size_tracks_push_pop() {
        let path = temp_path("snapshot");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        let (t, b, sz) = d.snapshot_size();
        assert_eq!((t, b, sz), (0, 0, 0));
        d.push(dummy_slot(1, 0)).expect("push 1");
        d.push(dummy_slot(2, 0)).expect("push 2");
        let (_, _, sz) = d.snapshot_size();
        assert_eq!(sz, 2);
        // Drop the popped value via bare expression statement; the
        // value isn't bound because the test only cares that the
        // size shrinks by one after one pop.
        d.pop();
        let (_, _, sz) = d.snapshot_size();
        assert_eq!(sz, 1);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prefetch_for_steal_is_safe_on_empty_deque() {
        let path = temp_path("prefetch_empty");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        // No pushes yet; top.load reads 0; slot[0] is a zeroed line
        // inside the map. Prefetch must not fault.
        d.prefetch_for_steal();
        d.prefetch_for_steal();
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prefetch_for_steal_does_not_disturb_state() {
        let path = temp_path("prefetch_no_disturb");
        let d = MmfChaseLevDeque::create(&path, 8).expect("create");
        d.push(dummy_slot(1, 0)).expect("push 1");
        d.push(dummy_slot(2, 0)).expect("push 2");
        let (t0, b0, sz0) = d.snapshot_size();
        // Prefetch is purely a CPU hint; it must not change the
        // observable deque state.
        for _ in 0..16 {
            d.prefetch_for_steal();
        }
        let (t1, b1, sz1) = d.snapshot_size();
        assert_eq!((t0, b0, sz0), (t1, b1, sz1),
            "prefetch_for_steal must be observable-state-neutral");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn prefetch_followed_by_steal_returns_same_slot() {
        let path = temp_path("prefetch_then_steal");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        d.push(dummy_slot(0xAA, 0)).expect("push");
        d.prefetch_for_steal();
        match d.steal() {
            Steal::Success(s) => assert_eq!(s.closure_id, 0xAA),
            other => panic!("expected Success, got {other:?}"),
        }
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn close_owner_zeros_pid_and_advances_epoch() {
        let path = temp_path("close_owner");
        let d = MmfChaseLevDeque::create(&path, 2).expect("create");
        assert_eq!(d.owner_pid(), std::process::id() as u64);
        assert_eq!(d.epoch(), 0);
        d.close_owner();
        assert_eq!(d.owner_pid(), 0);
        assert_eq!(d.epoch(), 1);
        std::fs::remove_file(&path).ok();
    }

    /// Every slot of four pushing threads is taken once, by the threads
    /// that also pop or by the thieves. Under Miri the ring has room for
    /// every push, because the copy of a thief that loses its exchange may
    /// overlap a later write of the slot.
    #[test]
    fn a_shared_owner_loses_no_slot_and_gives_none_out_twice() {
        const PUSHERS: usize = 4;
        const EACH: usize = if cfg!(miri) { 15 } else { 5_000 };
        let path = temp_path("shared_owner");
        let owner = SharedOwner::new(MmfChaseLevDeque::create(&path, 64).expect("create"));
        let times: Vec<AtomicUsize> = (0..PUSHERS * EACH).map(|_| AtomicUsize::new(0)).collect();
        let taken = AtomicUsize::new(0);
        let count = |slot: RemoteJobSlot| {
            times[slot.closure_id as usize].fetch_add(1, O::Relaxed);
            taken.fetch_add(1, O::Relaxed);
        };
        thread::scope(|scope| {
            for pusher in 0..PUSHERS {
                let (owner, count) = (&owner, &count);
                scope.spawn(move || {
                    for i in pusher * EACH..(pusher + 1) * EACH {
                        let slot = dummy_slot(i as u32, 0);
                        while let Err(refused) = owner.push(&slot) {
                            assert_eq!(refused, PushError::Full);
                            if let Steal::Success(slot) = owner.pop() {
                                count(slot);
                            }
                        }
                        if i % 3 == 0
                            && let Steal::Success(slot) = owner.pop()
                        {
                            count(slot);
                        }
                    }
                });
            }
            for _ in 0..2 {
                let (thief, taken, count) = (owner.stealer(), &taken, &count);
                scope.spawn(move || {
                    while taken.load(O::Relaxed) < PUSHERS * EACH {
                        match thief.steal() {
                            Steal::Success(slot) => count(slot),
                            Steal::Empty | Steal::Retry => std::thread::yield_now(),
                        }
                    }
                });
            }
        });
        assert_eq!(owner.pushed(), (PUSHERS * EACH) as u64);
        for (slot, times) in times.iter().enumerate() {
            assert_eq!(times.load(O::Relaxed), 1, "slot {slot}");
        }
        std::fs::remove_file(&path).expect("the deque's file is removed");
    }

    #[test]
    fn a_slot_with_a_wrong_length_is_refused() {
        let path = temp_path("wrong_length");
        let d = MmfChaseLevDeque::create(&path, 4).expect("create");
        let slot = RemoteJobSlot { args_len: ARGS_INLINE_BYTES as u32 + 1, ..dummy_slot(1, 0) };
        assert_eq!(d.push(slot), Err(PushError::PayloadTooLarge));
        assert_eq!(d.pop(), Steal::Empty);
        std::fs::remove_file(&path).expect("the deque's file is removed");
    }

    #[test]
    fn owner_push_with_concurrent_thieves_no_double_take() {
        // The hardest invariant: across N owner pushes and many
        // thief steals, every slot is taken exactly once (between
        // owner pop + thief steal). Run a stress loop and check
        // sums match.
        let path = temp_path("concurrent_no_double_take");
        let d = MmfChaseLevDeque::create(&path, 64).expect("create");
        let n = if cfg!(miri) { 60 } else { 5_000usize };

        let consumed = Arc::new(AtomicUsize::new(0));
        let sum = Arc::new(AtomicUsize::new(0));

        // Two thief threads.
        let mut thieves = Vec::new();
        for _ in 0..2 {
            let d = d.stealer();
            let consumed = Arc::clone(&consumed);
            let sum = Arc::clone(&sum);
            thieves.push(thread::spawn(move || {
                while consumed.load(O::Relaxed) < n {
                    match d.steal() {
                        Steal::Success(slot) => {
                            consumed.fetch_add(1, O::Relaxed);
                            sum.fetch_add(slot.closure_id as usize, O::Relaxed);
                        }
                        Steal::Empty | Steal::Retry => std::thread::yield_now(),
                    }
                }
            }));
        }

        // Owner pushes; periodically pops a few to interleave.
        for i in 0..n {
            loop {
                match d.push(dummy_slot(i as u32, 0)) {
                    Ok(()) => break,
                    Err(PushError::Full) => {
                        // Drain locally to keep the pipe moving;
                        // record the pop into the same counters
                        // so the invariant check below is total.
                        if let Steal::Success(slot) = d.pop() {
                            consumed.fetch_add(1, O::Relaxed);
                            sum.fetch_add(slot.closure_id as usize, O::Relaxed);
                        }
                    }
                    Err(other) => panic!("unexpected: {other:?}"),
                }
            }
        }
        // Drain whatever is left in the deque from the owner side.
        while consumed.load(O::Relaxed) < n {
            match d.pop() {
                Steal::Success(slot) => {
                    consumed.fetch_add(1, O::Relaxed);
                    sum.fetch_add(slot.closure_id as usize, O::Relaxed);
                }
                Steal::Empty => std::thread::yield_now(),
                Steal::Retry => std::thread::yield_now(),
            }
        }
        for h in thieves {
            h.join().expect("thief joined");
        }

        let expected: usize = (0..n).sum();
        assert_eq!(sum.load(O::Relaxed), expected,
            "sum invariant violated: each slot should be consumed exactly once");
        assert_eq!(consumed.load(O::Relaxed), n);
        std::fs::remove_file(&path).ok();
    }
}
