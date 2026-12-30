//! Bump-allocated arena of fixed-size latch cells, backed by a
//! memory-mapped file.
//!
//! Each `LatchCell` is one 64-byte cache line: one `AtomicU8` state
//! byte plus a small result-bytes inline buffer. The arena's bump
//! pointer is itself in MMF so cross-process producers can allocate
//! latch cells without coordinating out-of-band.
//!
//! ## Role
//!
//! Provides the result-publication leg of the cross-process dispatch
//! shape paired with the MMF Chase-Lev deque
//! ([`super::chase_lev_mmf`]). The originator allocates a cell,
//! stamps its offset into a deque slot, then polls the cell's
//! `state` byte until the peer publishes the result inline; the
//! peer Release-stores `SET` after copying its reply bytes into the
//! cell, and the originator's `Acquire` load + read sees them.
//!
//! ## Layout
//!
//! ```text
//! +-----------------------------+
//! | LatchArenaHeader (64B)      |  magic, capacity, next_free
//! +-----------------------------+
//! | LatchCell[0]   (64B)        |  state + result_bytes[56]
//! | LatchCell[1]                |
//! | ...                         |
//! | LatchCell[capacity - 1]     |
//! +-----------------------------+
//! ```
//!
//! ## Protocol
//!
//! 1. **Originator** calls [`MmfLatchArena::alloc`] - looks for a free
//!    cell from `next_free` on, takes it with a compare-exchange on its
//!    `owner`, and returns its offset. The cell is `UNSET`.
//! 2. **Originator** writes the cell offset into the Chase-Lev
//!    deque slot's `latch_offset` field, then pushes the slot.
//! 3. **Thief** drains the slot, executes the handler, then calls
//!    [`MmfLatchArena::publish`] - copies the result bytes into the
//!    cell and Release-stores `state = SET`.
//! 4. **Originator** spins on [`MmfLatchArena::is_set`] (Acquire);
//!    once set, reads the result bytes with [`MmfLatchArena::read_result`].
//! 5. **Originator** calls [`MmfLatchArena::reset`], which gives the
//!    cell back. A cell that is not given back stays taken, so an
//!    arena needs a cell for every reply that is awaited or unread at
//!    the same time.
//!
//! Cells are 64 bytes wide so different requesters never share a
//! cache line; the per-cell `state` byte is in its own line and
//! the originator's polling load never invalidates a sibling cell.

#![allow(clippy::missing_errors_doc)]

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};

use super::map::{MmapMut, map_file};
use super::pass_registry::PassResult;
use super::words::{Words, load_words, store_words};

/// Magic byte sequence marking a valid latch arena file. Reads as
/// ASCII "FLLA" then a version byte. Distinct from the Chase-Lev
/// deque magic so a file confusion is rejected at open time.
pub const LATCH_ARENA_MAGIC: u64 = 0x464C_4C41_0000_0001;

/// Each latch cell is exactly one cache line so different requesters
/// poll on disjoint lines.
pub const LATCH_CELL_SIZE: usize = 64;

/// Result-bytes capacity per cell = [`LATCH_CELL_SIZE`] minus the
/// state byte and its alignment padding.
pub const RESULT_BYTES: usize = LATCH_CELL_SIZE - 8;

/// Cell state: not yet published.
pub const UNSET: u8 = 0;
/// Cell state: publisher has written `result_bytes` and Release-stored
/// this flag. Originator may Acquire-load and read the result.
pub const SET: u8 = 1;
/// Cell state: publisher reports an error condition. `result_bytes`
/// holds a UTF-8 diagnostic if `result_len > 0`.
pub const ERR: u8 = 2;

/// Header is at file offset 0; cache-line aligned so `next_free`
/// has its own coherence-traffic line away from the cells.
#[repr(C, align(64))]
pub struct LatchArenaHeader {
    /// Magic constant set to [`LATCH_ARENA_MAGIC`] on `create`.
    pub magic: u64,
    /// Number of cells in the arena.
    pub capacity: u64,
    /// Bump-allocator counter; cells [0..next_free.load()) have been
    /// given out at some point. Modulo `capacity` for wrap-around
    /// reuse.
    pub next_free: AtomicU64,
    /// Reserved for future per-arena policy bits.
    pub _reserved: [u8; 40],
}

/// One latch cell. Exactly 64 bytes; the layout is hand-packed to
/// keep the polled `state` byte at offset 0 (lowest cache-line byte)
/// so the load address is the cell's natural alignment.
#[repr(C, align(64))]
pub struct LatchCell {
    /// One of [`UNSET`], [`SET`], [`ERR`]. Originator polls with
    /// Acquire; publisher transitions with Release.
    pub state: AtomicU8,
    /// Length of the published result in `result_bytes`. Valid only
    /// when `state != UNSET`.
    pub result_len: u8,
    /// Padding so `owner` is aligned.
    pub _pad: [u8; 2],
    /// Odd while a call has the cell for its reply, and even while the cell
    /// is free. It grows by one when the cell is taken and when it is given
    /// back, so it also tells one call from a later one.
    pub owner: AtomicU32,
    /// Inline result payload. Read-after-Acquire is sound because
    /// the publisher Release-stored `state` after writing here.
    pub result_bytes: [u8; RESULT_BYTES],
}

/// Total file size for an arena with `capacity` cells, including
/// the header.
pub const fn arena_file_size(capacity: usize) -> usize {
    std::mem::size_of::<LatchArenaHeader>() + capacity * LATCH_CELL_SIZE
}

/// Errors from arena operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LatchError {
    /// Every cell is taken: as many calls as the arena has cells wait for
    /// a reply, or have one that nobody has read. A cell is free again when
    /// its reply is read, or after [`MmfLatchArena::reset`].
    NoFreeCell,
    /// `read_result` / `publish` called with an offset that is not
    /// 64-byte aligned within the arena.
    BadOffset(u32),
    /// `publish` payload larger than `RESULT_BYTES`.
    PayloadTooLarge,
    /// The reply of this handle was read before.
    ReplyTaken,
    /// The cell's state is none of [`UNSET`], [`SET`] and [`ERR`].
    BadState(u8),
    /// A call sent without a reply cell failed with this message.
    FailedWithoutReply(String),
}

/// The `latch_offset` of a call sent without a reply cell.
pub(super) const NO_REPLY: u32 = u32::MAX;

/// A cell that one call has taken for its reply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ReplyCell {
    /// The cell's byte offset in the file, for the `latch_offset` of a slot.
    pub(crate) offset: u32,
    /// The cell's `owner` as long as this call has it.
    owner: u32,
}

/// Cross-thread / cross-process bump-allocated latch arena.
pub struct MmfLatchArena {
    _file: File,
    mmap: MmapMut,
    capacity: usize,
}

/// The word that has `bytes`, at most seven, first in memory and zeros after
/// them. It reads the bytes in one or two pieces that can overlap.
#[inline]
fn padded_word(bytes: &[u8]) -> u64 {
    let n = bytes.len();
    let word = match (bytes.first_chunk::<4>(), bytes.last_chunk::<4>()) {
        (Some(first), Some(last)) => {
            u64::from(u32::from_le_bytes(*first)) | u64::from(u32::from_le_bytes(*last)) << (8 * (n - 4))
        }
        _ => bytes.iter().rev().fold(0, |word, byte| word << 8 | u64::from(*byte)),
    };
    word.to_le()
}

/// The parts of one [`LatchCell`] in the mapping.
struct CellParts<'a> {
    state: &'a AtomicU8,
    len: &'a AtomicU8,
    owner: &'a AtomicU32,
    bytes: *mut [u8; RESULT_BYTES],
}

// SAFETY: 56 bytes, no padding, any bit pattern.
unsafe impl Words for [u8; RESULT_BYTES] {}

// SAFETY: The underlying mmap handle is Send + Sync per memmap2, and
// every access to a cell is atomic: its state, its length, and its bytes
// in words. One publisher writes a cell between the `alloc()` that
// returns its offset and its `reset()`; a second one can mix the bytes of
// two replies.
unsafe impl Send for MmfLatchArena {}
// SAFETY: Same justification as the `Send` impl directly above.
unsafe impl Sync for MmfLatchArena {}

impl MmfLatchArena {
    /// Create a fresh arena file at `path` with `capacity` cells
    /// (rounded up to the next power of two; minimum 2). Truncates
    /// any existing file.
    pub fn create<P: AsRef<Path>>(path: P, capacity: usize) -> io::Result<Self> {
        let capacity = capacity.max(2).next_power_of_two();
        let size = arena_file_size(capacity);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())?;
        file.set_len(size as u64)?;

        // SAFETY: `map_mut` is unsafe because the kernel cannot
        // prevent another process from truncating or mutating the
        // backing file. This call site upholds the soundness contract
        // by writing only through the per-cell Acquire/Release
        // protocol on `state` (which every accessor follows); the
        // file size is fixed by `file.set_len` immediately above and
        // never shrunk for the lifetime of any mapping.
        let mut mmap = unsafe { map_file(&file, size)? };

        let header_ptr = mmap.as_mut_ptr() as *mut LatchArenaHeader;
        // SAFETY: `mmap.as_mut_ptr()` is page-aligned (well above the
        // 64-byte alignment LatchArenaHeader requires) and the map
        // covers `arena_file_size(capacity)` bytes by construction.
        unsafe {
            (*header_ptr).magic = LATCH_ARENA_MAGIC;
            (*header_ptr).capacity = capacity as u64;
            (*header_ptr).next_free = AtomicU64::new(0);
            std::ptr::write_bytes((*header_ptr)._reserved.as_mut_ptr(), 0, 40);
        }

        let cells_start = std::mem::size_of::<LatchArenaHeader>();
        for i in 0..capacity {
            let off = cells_start + i * LATCH_CELL_SIZE;
            // SAFETY: `off + LATCH_CELL_SIZE <= arena_file_size(capacity)`
            // by construction; cast to `*mut LatchCell` is sound
            // because `LatchCell` is `repr(C, align(64))` and `off`
            // is a multiple of 64.
            let cell_ptr = unsafe { mmap.as_mut_ptr().add(off) as *mut LatchCell };
            // SAFETY: `cell_ptr` is the in-bounds aligned pointer
            // computed immediately above; the cell payload bytes are
            // valid for any bit pattern.
            unsafe {
                (*cell_ptr).state = AtomicU8::new(UNSET);
                (*cell_ptr).result_len = 0;
                std::ptr::write_bytes((*cell_ptr)._pad.as_mut_ptr(), 0, 2);
                (*cell_ptr).owner = AtomicU32::new(0);
                std::ptr::write_bytes(
                    (*cell_ptr).result_bytes.as_mut_ptr(),
                    0,
                    RESULT_BYTES,
                );
            }
        }

        mmap.flush()?;

        Ok(Self {
            _file: file,
            mmap,
            capacity,
        })
    }

    /// Open an existing arena file at `path`. Validates magic +
    /// capacity headers.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = OpenOptions::new().read(true).write(true).open(path.as_ref())?;
        let size = file.metadata()?.len() as usize;
        if size < std::mem::size_of::<LatchArenaHeader>() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "latch arena file too small to contain header",
            ));
        }

        // SAFETY: Same justification as the `create` path above -
        // protocol-only access. Other processes may concurrently
        // mutate the cells through the per-cell Acquire/Release
        // protocol on `state`; we honor the same protocol here.
        let mmap = unsafe { map_file(&file, size)? };

        let header_ptr = mmap.as_ptr() as *const LatchArenaHeader;
        // SAFETY: map size verified to cover header; mmap alignment
        // exceeds header alignment.
        let (magic, capacity) = unsafe {
            ((*header_ptr).magic, (*header_ptr).capacity as usize)
        };
        if magic != LATCH_ARENA_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latch arena magic mismatch: got {magic:#x}, want {LATCH_ARENA_MAGIC:#x}"),
            ));
        }
        if !capacity.is_power_of_two() || capacity < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latch arena capacity {capacity} is not a power of two >= 2"),
            ));
        }
        if size < arena_file_size(capacity) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("latch arena file size {size} below expected {}", arena_file_size(capacity)),
            ));
        }

        Ok(Self {
            _file: file,
            mmap,
            capacity,
        })
    }

    /// Number of cells in this arena (always a power of two).
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    fn header(&self) -> &LatchArenaHeader {
        // SAFETY: map is sized to cover the header; alignment
        // satisfied by mmap's page alignment.
        unsafe { &*(self.mmap.as_ptr() as *const LatchArenaHeader) }
    }

    fn cell(&self, idx: usize) -> CellParts<'_> {
        debug_assert!(idx < self.capacity, "cell {idx} is past the arena");
        let off = std::mem::size_of::<LatchArenaHeader>() + idx * LATCH_CELL_SIZE;
        // SAFETY: the cell is inside the mapping, which lives as long as
        // `self`, and it is aligned. Every access to its first eight bytes
        // is atomic.
        unsafe {
            let cell = self.mmap.as_ptr().cast_mut().add(off).cast::<LatchCell>();
            CellParts {
                state: &(*cell).state,
                len: AtomicU8::from_ptr(&raw mut (*cell).result_len),
                owner: &(*cell).owner,
                bytes: &raw mut (*cell).result_bytes,
            }
        }
    }

    /// Writes `payload`, zeros after it and its length to a cell, then
    /// Release-stores `state`. `payload` is at most [`RESULT_BYTES`] long.
    #[inline]
    fn fill(&self, idx: usize, payload: &[u8], state: u8) {
        let (whole, rest) = payload.as_chunks::<8>();
        let mut words = [0u64; RESULT_BYTES / 8];
        for (word, bytes) in words.iter_mut().zip(whole) {
            *word = u64::from_ne_bytes(*bytes);
        }
        if let Some(word) = words.get_mut(whole.len()) {
            *word = padded_word(rest);
        }
        let cell = self.cell(idx);
        // SAFETY: the bytes are in the mapping, and they start 8 bytes into
        // a cell that is aligned to 64.
        unsafe { store_words(cell.bytes.cast(), &words) };
        cell.len.store(payload.len() as u8, Ordering::Relaxed);
        cell.state.store(state, Ordering::Release);
    }

    /// Takes a free cell and returns its byte offset within the file,
    /// for the `latch_offset` field of a slot. The cell has
    /// `state = UNSET` (Release-stored) and `result_len = 0`, and its
    /// `result_bytes` can still be those of an earlier reply.
    ///
    /// The cell stays taken until [`Self::reset`]. When every cell is
    /// taken, this returns [`LatchError::NoFreeCell`].
    pub fn alloc(&self) -> Result<u32, LatchError> {
        self.take_cell().map(|cell| cell.offset)
    }

    /// Takes a free cell for the reply of one call.
    pub(crate) fn take_cell(&self) -> Result<ReplyCell, LatchError> {
        // The counter says only where to look first, so it is loaded and
        // stored without a read-modify-write. Two callers that look at one
        // cell are told apart by the exchange below.
        let next_free = &self.header().next_free;
        let first = next_free.load(Ordering::Relaxed);
        for step in 0..self.capacity as u64 {
            let n = first.wrapping_add(step);
            let idx = (n & (self.capacity as u64 - 1)) as usize;
            let cell = self.cell(idx);
            let free = cell.owner.load(Ordering::Relaxed);
            let owner = free.wrapping_add(1);
            if free.is_multiple_of(2)
                && cell
                    .owner
                    .compare_exchange(free, owner, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                next_free.store(n.wrapping_add(1), Ordering::Relaxed);
                cell.len.store(0, Ordering::Relaxed);
                cell.state.store(UNSET, Ordering::Release);
                let offset = std::mem::size_of::<LatchArenaHeader>() + idx * LATCH_CELL_SIZE;
                return Ok(ReplyCell { offset: offset as u32, owner });
            }
        }
        Err(LatchError::NoFreeCell)
    }

    /// Takes `n` free cells, or none.
    pub(super) fn take_cells(&self, n: usize) -> Result<Vec<ReplyCell>, LatchError> {
        let mut cells = Vec::with_capacity(n);
        for _ in 0..n {
            match self.take_cell() {
                Ok(cell) => cells.push(cell),
                Err(error) => {
                    self.give_back(&cells);
                    return Err(error);
                }
            }
        }
        Ok(cells)
    }

    /// Frees the cells of calls that were not sent.
    pub(crate) fn give_back(&self, cells: &[ReplyCell]) {
        for cell in cells {
            let freed = self.free(cell).is_ok();
            debug_assert!(freed, "a call that was not sent has its cell");
        }
    }

    /// Frees the cell when `cell` still has it.
    fn free(&self, cell: &ReplyCell) -> Result<(), LatchError> {
        let owner = self.cell(self.offset_to_idx(cell.offset)?).owner;
        match owner.compare_exchange(
            cell.owner,
            cell.owner.wrapping_add(1),
            Ordering::Release,
            Ordering::Relaxed,
        ) {
            Ok(_) => Ok(()),
            Err(_later) => Err(LatchError::ReplyTaken),
        }
    }

    /// The reply in `cell`, or `None` while there is none: the bytes that a
    /// handler returned, or the text of its error. The cell is free
    /// afterwards, so a reply is returned once, and later calls with the
    /// same `cell` are an error.
    pub(super) fn take_reply(
        &self,
        reply: ReplyCell,
    ) -> Result<Option<Result<Vec<u8>, String>>, LatchError> {
        let cell = self.cell(self.offset_to_idx(reply.offset)?);
        // The Acquire load synchronizes-with the publisher's Release
        // store, so the length and the bytes are the publisher's.
        let state = cell.state.load(Ordering::Acquire);
        if state == UNSET {
            // Another call can have the cell by now, whose reply has not
            // come.
            return match cell.owner.load(Ordering::Relaxed) == reply.owner {
                true => Ok(None),
                false => Err(LatchError::ReplyTaken),
            };
        }
        // Another process can write any length.
        let len = (cell.len.load(Ordering::Relaxed) as usize).min(RESULT_BYTES);
        // SAFETY: as in `fill`.
        let bytes: [u8; RESULT_BYTES] = unsafe { load_words(cell.bytes) };
        // The bytes are this call's when it still has the cell now.
        self.free(&reply)?;
        match state {
            SET => Ok(Some(Ok(bytes[..len].to_vec()))),
            ERR => Ok(Some(Err(String::from_utf8_lossy(&bytes[..len]).into_owned()))),
            other => Err(LatchError::BadState(other)),
        }
    }

    /// Translate a byte offset back to a cell index. Returns
    /// [`LatchError::BadOffset`] if the offset is not 64-byte
    /// aligned or falls outside the arena.
    fn offset_to_idx(&self, offset: u32) -> Result<usize, LatchError> {
        let header_size = std::mem::size_of::<LatchArenaHeader>();
        if (offset as usize) < header_size {
            return Err(LatchError::BadOffset(offset));
        }
        let rel = offset as usize - header_size;
        if !rel.is_multiple_of(LATCH_CELL_SIZE) {
            return Err(LatchError::BadOffset(offset));
        }
        let idx = rel / LATCH_CELL_SIZE;
        if idx >= self.capacity {
            return Err(LatchError::BadOffset(offset));
        }
        Ok(idx)
    }

    /// Test whether the cell at `offset` has been published. Acquire
    /// ordered so a subsequent read of `result_bytes` sees the
    /// publisher's writes.
    pub fn is_set(&self, offset: u32) -> Result<bool, LatchError> {
        let idx = self.offset_to_idx(offset)?;
        let s = self.cell(idx).state.load(Ordering::Acquire);
        Ok(s != UNSET)
    }

    /// The address of the cell's polled `state` byte, the first byte of
    /// the cell's own cache line, for a waiter that arms the host's
    /// monitor on that line. The publisher's `Release` store to `state`
    /// lands on this line whichever process makes it. The pointer is
    /// into this arena's mapping and is valid for as long as the arena.
    pub(crate) fn state_line(&self, offset: u32) -> Result<*const u8, LatchError> {
        let idx = self.offset_to_idx(offset)?;
        Ok(self.cell(idx).state.as_ptr().cast_const())
    }

    /// Publisher path. Copies `payload` into the cell's
    /// `result_bytes` and Release-stores `state = SET`. Returns
    /// [`LatchError::PayloadTooLarge`] if the payload exceeds
    /// [`RESULT_BYTES`].
    pub fn publish(&self, offset: u32, payload: &[u8]) -> Result<(), LatchError> {
        if payload.len() > RESULT_BYTES {
            return Err(LatchError::PayloadTooLarge);
        }
        self.fill(self.offset_to_idx(offset)?, payload, SET);
        Ok(())
    }

    /// Publish an error condition into the cell. `state` transitions
    /// to [`ERR`]; the caller's `read_result` returns the diagnostic
    /// bytes. A diagnostic of more than [`RESULT_BYTES`] bytes is cut off
    /// after the last whole UTF-8 character that fits.
    pub fn publish_err(&self, offset: u32, diagnostic: &[u8]) -> Result<(), LatchError> {
        let mut diagnostic = &diagnostic[..diagnostic.len().min(RESULT_BYTES)];
        if let Err(error) = std::str::from_utf8(diagnostic)
            && error.error_len().is_none()
        {
            diagnostic = &diagnostic[..error.valid_up_to()];
        }
        self.fill(self.offset_to_idx(offset)?, diagnostic, ERR);
        Ok(())
    }

    /// Publishes what a registered handler returned: its reply, or its
    /// error as text. A reply of more than [`RESULT_BYTES`] bytes becomes an
    /// error that gives its length, so the process that waits for the cell
    /// always gets one of the two. When the call was sent without a reply
    /// cell, an error is returned here, because nobody else sees it.
    pub(super) fn publish_reply(&self, offset: u32, reply: &PassResult) -> Result<(), LatchError> {
        if offset == NO_REPLY {
            return match reply {
                Ok(_bytes) => Ok(()),
                Err(error) => Err(LatchError::FailedWithoutReply(error.to_string())),
            };
        }
        let text = match reply {
            Ok(bytes) if bytes.len() <= RESULT_BYTES => return self.publish(offset, bytes),
            Ok(bytes) => format!("the reply has {} bytes, and {RESULT_BYTES} fit", bytes.len()),
            Err(error) => error.to_string(),
        };
        self.publish_err(offset, text.as_bytes())
    }

    /// Read the published result bytes into `dst`. Returns the cell
    /// state (`SET` or `ERR`); call [`Self::is_set`] first to gate
    /// the read.
    pub fn read_result(&self, offset: u32, dst: &mut Vec<u8>) -> Result<u8, LatchError> {
        let idx = self.offset_to_idx(offset)?;
        let cell = self.cell(idx);
        // The Acquire load synchronizes-with the publisher's Release
        // store, so the length and the bytes are the publisher's.
        let state = cell.state.load(Ordering::Acquire);
        // Another process can write any length.
        let len = (cell.len.load(Ordering::Relaxed) as usize).min(RESULT_BYTES);
        // SAFETY: as in `fill`.
        let bytes: [u8; RESULT_BYTES] = unsafe { load_words(cell.bytes) };
        dst.clear();
        dst.extend_from_slice(&bytes[..len]);
        Ok(state)
    }

    /// Sets a cell to `UNSET` and gives it back, so [`Self::alloc`] can
    /// return it again. The originator calls this once it has read the
    /// result. A cell that is free stays free. Only the thread whose call has
    /// the cell calls this, and once per call.
    pub fn reset(&self, offset: u32) -> Result<(), LatchError> {
        let cell = self.cell(self.offset_to_idx(offset)?);
        let owner = cell.owner.load(Ordering::Relaxed);
        cell.state.store(UNSET, Ordering::Release);
        // A plain store, because only the caller that has the cell gives it
        // back.
        if !owner.is_multiple_of(2) {
            cell.owner.store(owner.wrapping_add(1), Ordering::Release);
        }
        Ok(())
    }

    /// Force any dirty pages to disk. Only meaningful for durable
    /// arenas; tmpfs / disposable arenas no-op.
    pub fn flush(&self) -> io::Result<()> {
        self.mmap.flush()
    }
}

/// The spin phase of a wait on one latch cell: `polls` calls of `poll`
/// with a `PAUSE` after each, returning the first that completes, or
/// `None` when the phase ends with the cell still unset, so the caller
/// goes on to whatever follows its spin.
///
/// With `monitor`, on a host with a monitor wait, the phase is instead a
/// timed floor of those polls and then bounded monitor waits on the
/// cell's own line for as long as the rest of the polls would have taken
/// on this host. Both arms leave the phase at the same moment and differ
/// only in what the thread did inside it: a poll issues into the
/// pipeline for the whole span, while a monitor wait issues nothing and
/// ends on the publisher's store as promptly as the next poll would have
/// seen it. On a WAITPKG host whose monitor does not arm, the rest of the
/// span sleeps in `TPAUSE` slices. It is the shape of
/// [`crate::sched::latch::LockLatch::wait_spin_then_monitor`],
/// for a store that comes from another process rather than another
/// thread.
///
/// `monitor` is set once, by the caller: the backends pass
/// [`crate::sched::levers::backend_spin_monitor`], and a test passes
/// either arm. `line_error` turns the one error only the monitor rung
/// can meet, a cell with no line, into the caller's own error type.
pub(crate) fn spin_phase<T, E>(
    arena: &MmfLatchArena,
    offset: u32,
    polls: u32,
    monitor: bool,
    line_error: impl FnOnce(LatchError) -> E,
    mut poll: impl FnMut() -> Result<Option<T>, E>,
) -> Result<Option<T>, E> {
    let polls = polls as usize;
    let monitor = if monitor {
        crate::sched::sleep::LineWait::begin()
    } else {
        None
    };
    let Some(mut monitor) = monitor else {
        for _ in 0..polls {
            if let Some(done) = poll()? {
                return Ok(Some(done));
            }
            std::hint::spin_loop();
        }
        return Ok(None);
    };

    // The floor covers a store already on its way, and its timing sizes
    // the rung: a poll costs a different number of cycles on every part,
    // so the only way to spend the wall time the other arm spends is to
    // measure this host's poll here, on polls that were going to run.
    let floor = polls.min(crate::sched::latch::MONITOR_SPIN_FLOOR);
    let floor_start = crate::sched::sleep::cycles_now();
    for _ in 0..floor {
        if let Some(done) = poll()? {
            return Ok(Some(done));
        }
        std::hint::spin_loop();
    }
    if floor == polls {
        return Ok(None);
    }
    let per_poll = crate::sched::sleep::cycles_now().saturating_sub(floor_start) / floor as u64;
    // A floor the scheduler interrupted measured the interruption, and a
    // rung sized from it would hold this thread far past the polls it
    // replaces, so that phase takes the rest of its polls instead.
    if per_poll == 0 || per_poll > crate::sched::latch::MAX_MEASURED_POLL_CYCLES {
        for _ in floor..polls {
            if let Some(done) = poll()? {
                return Ok(Some(done));
            }
            std::hint::spin_loop();
        }
        return Ok(None);
    }

    let span = ((polls - floor) as u64).saturating_mul(per_poll);
    let line = arena.state_line(offset).map_err(line_error)?;
    let state = line.cast::<AtomicU8>();
    // What the cell's poll reads, straight from the line the monitor is
    // armed on: `state_line` has already located the cell, so this read
    // has nothing left that can fail.
    let set_now = || {
        // SAFETY: `state` is this cell's `AtomicU8` state byte inside the
        // arena's mapping, which lives as long as `arena`.
        unsafe { &*state }.load(Ordering::Acquire) != UNSET
    };
    crate::sched::sleep::note_backend_monitor_wait();
    let start = crate::sched::sleep::cycles_now();
    let end = start.saturating_add(span);
    loop {
        if let Some(done) = poll()? {
            return Ok(Some(done));
        }
        // SAFETY: `line` points into this arena's own mapping, which
        // lives as long as `arena`.
        match unsafe { monitor.step(line, end, set_now) } {
            crate::sched::sleep::LineStep::Armed => {
                crate::sched::sleep::note_backend_monitor_arm();
            }
            crate::sched::sleep::LineStep::Paused => {}
            crate::sched::sleep::LineStep::Over => return Ok(None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    /// Removes a test's arena file, reporting it when it cannot.
    fn remove(path: &std::path::Path) {
        if let Err(e) = std::fs::remove_file(path) {
            eprintln!("could not remove {}: {e}", path.display());
        }
    }

    #[test]
    fn a_reply_of_every_length_comes_back_as_it_was() {
        let path = std::env::temp_dir()
            .join(format!("flynnel_latch_every_{}.bin", std::process::id()));
        let arena = MmfLatchArena::create(&path, 2).expect("create");
        let sent: Vec<u8> = (1..=RESULT_BYTES as u8).collect();
        let mut reply = Vec::new();
        for len in 0..=RESULT_BYTES {
            let offset = arena.alloc().expect("a free cell");
            arena.publish(offset, &sent[..len]).expect("the reply fits");
            assert_eq!(arena.read_result(offset, &mut reply), Ok(SET));
            assert_eq!(reply, sent[..len], "{len} bytes");
            let idx = arena.offset_to_idx(offset).expect("the offset is a cell's");
            // SAFETY: a cell of this arena, which nothing else uses.
            let bytes: [u8; RESULT_BYTES] = unsafe { load_words(arena.cell(idx).bytes) };
            assert!(bytes[len..].iter().all(|byte| *byte == 0), "zeros after {len} bytes");
            arena.reset(offset).expect("the cell is given back");
        }
        drop(arena);
        remove(&path);
    }

    #[test]
    fn a_length_that_another_process_wrote_is_cut_to_the_cell() {
        let path = std::env::temp_dir()
            .join(format!("flynnel_latch_len_{}.bin", std::process::id()));
        let arena = MmfLatchArena::create(&path, 2).expect("create");
        let first = arena.alloc().expect("a free cell");
        let last = arena.alloc().expect("a free cell");
        for offset in [first, last] {
            arena.publish(offset, &[7; RESULT_BYTES]).expect("the reply fits");
            let idx = arena.offset_to_idx(offset).expect("the offset is a cell's");
            arena.cell(idx).len.store(u8::MAX, Ordering::Relaxed);
            let mut reply = Vec::new();
            assert_eq!(arena.read_result(offset, &mut reply), Ok(SET));
            assert_eq!(reply, [7; RESULT_BYTES]);
        }
        drop(arena);
        remove(&path);
    }

    /// The result of the cell at `off` once it is set, read the way a
    /// backend's poll reads it. The tests publish only successes, so any
    /// other state is a failure of the test itself.
    fn poll_cell(arena: &MmfLatchArena, off: u32) -> Result<Option<Vec<u8>>, LatchError> {
        if !arena.is_set(off)? {
            return Ok(None);
        }
        let mut out = Vec::new();
        let state = arena.read_result(off, &mut out)?;
        assert_eq!(state, SET, "the tests publish only successes");
        Ok(Some(out))
    }

    #[test]
    fn the_spin_phase_catches_a_publish_on_both_arms() {
        for monitor in [false, true] {
            let path = temp_path(if monitor { "spin_monitor" } else { "spin_plain" });
            let arena = Arc::new(MmfLatchArena::create(&path, 4).expect("create"));
            let off = arena.alloc().expect("a free cell");
            let publisher = {
                let arena = Arc::clone(&arena);
                thread::spawn(move || {
                    thread::sleep(std::time::Duration::from_millis(5));
                    arena.publish(off, b"done").expect("publish");
                })
            };
            let got = spin_phase(&arena, off, u32::MAX, monitor, |e| e, || poll_cell(&arena, off))
                .expect("the cell reads");
            publisher.join().expect("publisher joined");
            assert_eq!(got.as_deref(), Some(&b"done"[..]), "monitor = {monitor}");
            remove(&path);
        }
    }

    #[test]
    fn the_spin_phase_ends_unset_when_nothing_publishes() {
        for monitor in [false, true] {
            let path = temp_path(if monitor { "spin_monitor_none" } else { "spin_plain_none" });
            let arena = MmfLatchArena::create(&path, 4).expect("create");
            let off = arena.alloc().expect("a free cell");
            let got = spin_phase(&arena, off, 4096, monitor, |e| e, || poll_cell(&arena, off))
                .expect("the cell reads");
            assert!(got.is_none(), "monitor = {monitor}: an unpublished cell ends the phase unset");
            remove(&path);
        }
    }

    #[test]
    fn the_spin_phase_reports_a_bad_offset_on_both_arms() {
        let path = temp_path("spin_bad_offset");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        for monitor in [false, true] {
            let r = spin_phase(&arena, 8, 4096, monitor, |e| e, || poll_cell(&arena, 8));
            assert!(matches!(r, Err(LatchError::BadOffset(8))), "monitor = {monitor}");
        }
        remove(&path);
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("flynnel_latch_arena_{pid}_{nonce}_{name}.bin"));
        p
    }

    #[test]
    fn create_then_open_validates_header() {
        let path = temp_path("create_open");
        let _arena = MmfLatchArena::create(&path, 16).expect("create");
        let reopen = MmfLatchArena::open(&path).expect("open");
        assert_eq!(reopen.capacity(), 16);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn open_rejects_bad_magic() {
        let path = temp_path("bad_magic");
        std::fs::write(&path, vec![0u8; 8192]).expect("seed");
        let r = MmfLatchArena::open(&path);
        assert!(r.is_err(), "open must reject bad-magic file");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn alloc_publish_read_round_trip() {
        let path = temp_path("alloc_publish_read");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        let off = arena.alloc().expect("a free cell");
        assert!(!arena.is_set(off).expect("is_set"));
        let payload = b"hello-latch";
        arena.publish(off, payload).expect("publish");
        assert!(arena.is_set(off).expect("is_set after publish"));
        let mut out = Vec::new();
        let s = arena.read_result(off, &mut out).expect("read");
        assert_eq!(s, SET);
        assert_eq!(&out[..], payload);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn publish_err_round_trips() {
        let path = temp_path("publish_err");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        let off = arena.alloc().expect("a free cell");
        arena.publish_err(off, b"oops").expect("publish_err");
        let mut out = Vec::new();
        let s = arena.read_result(off, &mut out).expect("read");
        assert_eq!(s, ERR);
        assert_eq!(&out[..], b"oops");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn reset_returns_cell_to_unset() {
        let path = temp_path("reset");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        let off = arena.alloc().expect("a free cell");
        arena.publish(off, b"x").expect("publish");
        arena.reset(off).expect("reset");
        assert!(!arena.is_set(off).expect("is_set after reset"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bad_offset_rejected() {
        let path = temp_path("bad_offset");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        // Offset inside the header is invalid.
        let r = arena.is_set(8);
        assert!(matches!(r, Err(LatchError::BadOffset(_))));
        // Misaligned offset is invalid.
        let r = arena.is_set((std::mem::size_of::<LatchArenaHeader>() + 1) as u32);
        assert!(matches!(r, Err(LatchError::BadOffset(_))));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn payload_too_large_rejected() {
        let path = temp_path("oversize");
        let arena = MmfLatchArena::create(&path, 2).expect("create");
        let off = arena.alloc().expect("a free cell");
        let big = vec![0u8; RESULT_BYTES + 1];
        let err = arena.publish(off, &big).expect_err("expected oversize");
        assert_eq!(err, LatchError::PayloadTooLarge);
        std::fs::remove_file(&path).ok();
    }

    /// Four cells go to four callers, and a fifth caller gets one only after
    /// a cell was given back.
    #[test]
    fn a_cell_has_one_call_until_it_is_given_back() {
        let path = temp_path("one_call");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        let mut taken: Vec<u32> = (0..4).map(|_| arena.alloc().expect("a free cell")).collect();
        assert_eq!(arena.alloc(), Err(LatchError::NoFreeCell));
        arena.publish(taken[2], b"reply").expect("publish");
        assert_eq!(arena.alloc(), Err(LatchError::NoFreeCell), "the reply is unread");
        arena.reset(taken[2]).expect("reset");
        assert_eq!(arena.alloc(), Ok(taken[2]), "the one cell that is free");
        assert_eq!(arena.alloc(), Err(LatchError::NoFreeCell));
        taken.sort_unstable();
        taken.dedup();
        assert_eq!(taken.len(), 4, "each caller has a cell of its own");
        std::fs::remove_file(&path).expect("the arena's file is removed");
    }

    /// The holder of a cell reads its reply once, and never the reply of a
    /// later holder of the same cell.
    #[test]
    fn a_reply_is_read_once_and_by_its_own_call() {
        let path = temp_path("read_once");
        let arena = MmfLatchArena::create(&path, 2).expect("create");
        let first = arena.take_cell().expect("a free cell");
        assert_eq!(arena.take_reply(first), Ok(None), "no reply yet");
        arena.publish(first.offset, b"first").expect("publish");
        assert_eq!(arena.take_reply(first), Ok(Some(Ok(b"first".to_vec()))));
        assert_eq!(arena.take_reply(first), Err(LatchError::ReplyTaken));

        let _other = arena.take_cell().expect("a free cell");
        let second = arena.take_cell().expect("the cell is free again");
        assert_eq!(second.offset, first.offset);
        assert_eq!(arena.take_reply(first), Err(LatchError::ReplyTaken), "it waits for ever otherwise");
        arena.publish_err(second.offset, b"second").expect("publish");
        assert_eq!(arena.take_reply(first), Err(LatchError::ReplyTaken));
        assert_eq!(arena.take_reply(second), Ok(Some(Err("second".to_string()))));
        std::fs::remove_file(&path).expect("the arena's file is removed");
    }

    /// Four threads take cells, publish into them and read them, with fewer
    /// cells than they would like. Nobody reads the bytes of another thread.
    #[test]
    fn threads_that_share_few_cells_read_their_own_replies() {
        const ROUNDS: u32 = if cfg!(miri) { 40 } else { 50_000 };
        let path = temp_path("few_cells");
        let arena = MmfLatchArena::create(&path, 4).expect("create");
        std::thread::scope(|scope| {
            for thread in 0..4u32 {
                let arena = &arena;
                scope.spawn(move || {
                    let mut waiting = Vec::new();
                    for round in 0..ROUNDS {
                        let own = [thread, round].map(u32::to_le_bytes).concat();
                        match arena.take_cell() {
                            Ok(cell) => {
                                arena.publish(cell.offset, &own).expect("publish");
                                waiting.push((cell, own));
                            }
                            Err(error) => assert_eq!(error, LatchError::NoFreeCell),
                        }
                        if waiting.len() == 2 || round % 3 == 0 {
                            for (cell, own) in waiting.drain(..) {
                                assert_eq!(arena.take_reply(cell), Ok(Some(Ok(own))));
                            }
                        }
                    }
                    for (cell, own) in waiting {
                        assert_eq!(arena.take_reply(cell), Ok(Some(Ok(own))));
                    }
                });
            }
        });
        assert!(arena.take_cells(4).is_ok(), "every cell is free at the end");
        std::fs::remove_file(&path).expect("the arena's file is removed");
    }

    /// The error of a call sent without a reply cell is not lost.
    #[test]
    fn an_error_without_a_cell_is_returned_to_the_publisher() {
        let path = temp_path("no_reply");
        let arena = MmfLatchArena::create(&path, 2).expect("create");
        assert_eq!(arena.publish_reply(NO_REPLY, &Ok(vec![1])), Ok(()));
        let failed = arena.publish_reply(NO_REPLY, &Err(super::super::pass_registry::PassError::UnknownClosureId(7)));
        assert_eq!(failed, Err(LatchError::FailedWithoutReply("no handler for closure id 7".to_string())));
        std::fs::remove_file(&path).expect("the arena's file is removed");
    }

    #[test]
    fn two_threads_publish_and_observe() {
        let path = temp_path("two_threads");
        // Capacity must exceed `n` so the bump allocator does not
        // wrap and reuse cells before the publisher finishes -
        // wrap-around reuse would clobber in-flight values. Use
        // `n.next_power_of_two() * 2` for headroom.
        let n = if cfg!(miri) { 20 } else { 200usize };
        let capacity = (n * 2).next_power_of_two();
        let arena = Arc::new(MmfLatchArena::create(&path, capacity).expect("create"));

        // Originator side allocs cells, passes offsets to the publisher.
        let mut offsets = Vec::with_capacity(n);
        for _ in 0..n {
            offsets.push(arena.alloc().expect("a free cell"));
        }

        let pub_arena = Arc::clone(&arena);
        let pub_offsets = offsets.clone();
        let pub_handle = thread::spawn(move || {
            for (i, off) in pub_offsets.iter().enumerate() {
                let bytes = (i as u32).to_le_bytes();
                pub_arena.publish(*off, &bytes).expect("publish");
            }
        });

        let mut buf = Vec::new();
        for (i, off) in offsets.iter().enumerate() {
            // Spin until publisher has set the cell.
            loop {
                if arena.is_set(*off).expect("is_set") {
                    break;
                }
                std::thread::yield_now();
            }
            let s = arena.read_result(*off, &mut buf).expect("read");
            assert_eq!(s, SET);
            let mut arr = [0u8; 4];
            arr.copy_from_slice(&buf[..4]);
            assert_eq!(u32::from_le_bytes(arr) as usize, i, "value mismatch at i={i}");
        }
        pub_handle.join().expect("publisher joined");
        std::fs::remove_file(&path).ok();
    }
}
