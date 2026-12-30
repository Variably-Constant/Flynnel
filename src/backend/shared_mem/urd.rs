//! URD: UMWAIT Rendezvous Deque, MMF-backed.
//!
//! Per-thief mailbox cache lines instead of a shared deque. Each
//! mailbox is one 64-byte line with state (8 B) + `MAILBOX_ITEMS
//! = 3` line items (48 B) + 8 B trailing padding. The owner targets a
//! mailbox by round-robin (or by an explicit thief target) and
//! writes the items in; the addressed thief observes the
//! cache-line transition and reads its items. There is **no
//! shared head/tail counter on the steal path** - each thief has
//! its own state byte and never CASes a contended atomic.
//!
//! ## Wait strategy: a spin floor, then whatever monitor the host has
//!
//! Thieves idle on their mailbox's state byte. Every wait begins with
//! [`SPIN_BEFORE_WAIT`] polls, so a publish already in flight is
//! caught at spin latency and gets to no monitor at all. What follows
//! the floor is set at runtime from CPUID:
//!
//! - **WAITPKG available** (Intel Tremont/Tiger Lake+, AMD Zen 5+):
//!   `UMONITOR` + `UMWAIT` halt until the cache line transitions or a
//!   TSC deadline fires. Power-efficient; the thief doesn't burn
//!   pipeline slots polling.
//! - **MONITORX available** (AMD 2015+, everything before Zen 5):
//!   `MONITORX` + `MWAITX` on the same terms.
//! - **Neither**: [`std::hint::spin_loop`] (PAUSE on x86) in a tight
//!   Acquire-load loop on the state byte.
//!
//! All three end the wait when `state` has the ready bit for the
//! expected epoch.
//!
//! What the second stage buys is a core it stops occupying, and that
//! is measured by the co-runner group in `benches/urd_thief_wait.rs`,
//! which times the thief's neighbors rather than the thief. Until
//! that group has run on a host, the strategy above is based on the
//! instruction being present and not on it being cheaper there:
//! [`crate::sched::sleep::WaitController`] found the same monitor
//! wait four to fourteen times better on one part and twenty times
//! worse on another. Nothing here calls [`UrdDeque::wait_and_drain`]
//! yet except that bench.
//!
//! ## Why this shape vs Chase-Lev / LOH / KHPD
//!
//! Chase-Lev / LOH / KHPD are *pull-based*: thieves CAS the deque
//! to discover work. URD is *push-based*: the owner targets a
//! thief by writing its mailbox. Two architectural
//! consequences:
//!
//! 1. **No CAS contention at the steal site.** N thieves on a
//!    shared deque CAS the same head; under contention each push
//!    racing N thieves can take O(N) failed CASes. URD's per-thief
//!    mailbox has zero contention because the owner is the only
//!    writer and the thief is the only reader.
//! 2. **Owner-controlled distribution.** Round-robin / locality-
//!    aware / variance-driven targeting is set by the owner, not by
//!    a thief's victim draw. The orchestrator controls which thief
//!    does what.
//!
//! Trade-offs: the thief is bound to one mailbox (no work-stealing
//! between mailboxes), the owner pays one mailbox-spin per publish
//! if the previous batch hasn't been consumed yet, and the
//! per-mailbox slot count is fixed.

#![allow(clippy::missing_errors_doc)]

use std::cell::Cell;
use std::fs::{File, OpenOptions};
use std::io;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use super::khpd::LineItem;
use super::map::{MmapMut, map_file};
use super::words::{Claim, Wait};
use crate::cpu_info::{has_monitorx, waitpkg_runs};
use crate::sched::sleep::{LineStep, LineWait, Monitor};

/// Magic byte sequence marking a valid URD file. ASCII "FURD".
pub const URD_MAGIC: u64 = 0x4655_5244_0000_0001;

/// Cache line size; one mailbox per cache line.
pub const URD_MAILBOX_SIZE: usize = 64;

/// Items per mailbox: state (8 B) + 3 * 16 = 56 B; 8 B trailing pad.
pub const MAILBOX_ITEMS: usize = 3;

/// Wait strategy set at runtime per CPUID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitStrategy {
    /// `std::hint::spin_loop` (PAUSE on x86). Universally available
    /// fallback.
    PauseSpin,
    /// `UMONITOR` + `UMWAIT`, with `TPAUSE` where the monitor does not
    /// hold. Available where [`crate::cpu_info::waitpkg_runs`]: CPUID
    /// leaf 7 ECX bit 5, and a guarded trial of the instructions.
    Waitpkg,
    /// `MONITORX` + `MWAITX`. Available on AMD from Excavator onward
    /// unless a hypervisor masks it; detected via CPUID Fn8000_0001
    /// ECX bit 29.
    Monitorx,
}

/// Polls a thief spins before it gives the core back.
///
/// The first stage of [`UrdDeque::wait_and_drain`]. A publish already
/// in flight lands inside this for a few hundred nanoseconds of
/// spinning; a wait that outlasts it was going to be expensive
/// whatever the thief did, and is better spent not holding a logical
/// CPU. Same order as the parker's spin floor.
pub const SPIN_BEFORE_WAIT: u32 = 512;

impl WaitStrategy {
    /// What a thief waits on after its spin floor: the best monitor
    /// wait this host has, or more spinning where it has none.
    ///
    /// # This does not compete with the spin
    ///
    /// The spin runs first and always, and is what makes a short wait
    /// fast. This is the second stage and its job is to stop a long
    /// wait holding a core. They are stages rather than alternatives,
    /// so a measurement that ranks one against the other addresses
    /// a question neither of them poses.
    ///
    /// Measured on a 7900X with no floor, so the monitor wait was
    /// doing the spin's job as well as its own, publish to drained,
    /// best median of three:
    ///
    /// ```text
    ///                PAUSE-spin   MONITORX
    ///   idle   50us     1.54 us    2.00 us
    ///   idle  500us     1.69 us    1.60 us
    ///   load   50us     1.66 us    1.92 us
    ///   load  500us     1.63 us    1.85 us
    /// ```
    ///
    /// Slower in three cells of four, which is what a monitor wait
    /// costs when it has to catch wakes the spin would have caught.
    /// With the floor in front of it those never get to it.
    ///
    /// # What it gives back is narrower than a core
    ///
    /// A `PAUSE`-spin issues into the pipeline the whole time it
    /// waits, so it takes both the physical core's execution
    /// resources and a logical CPU the operating system could have
    /// given to something else. `MWAITX` halts the logical processor,
    /// which gives the physical core's issue width to its SMT
    /// sibling. It does not deschedule the thread: the kernel still
    /// counts it as occupying that logical CPU, so a runnable thread
    /// elsewhere on the machine does not get one from it.
    ///
    /// Those are different gifts. The first is real for a sibling
    /// sharing the core; the second is what a pool with more
    /// runnable work than CPUs actually wants, and the monitor wait
    /// does not supply it. Which one a host needs depends on the
    /// workload rather than on the instruction.
    ///
    /// The co-runner group in `benches/urd_thief_wait.rs` is what
    /// measures this, not the rows above, which time the thief
    /// rather than its neighbors. It oversubscribes deliberately,
    /// one neighbor per logical CPU, because that is the
    /// arrangement in which the difference has somewhere to show.
    /// It has not run on any host.
    pub fn pick() -> Self {
        if waitpkg_runs() {
            Self::Waitpkg
        } else if has_monitorx() {
            Self::Monitorx
        } else {
            Self::PauseSpin
        }
    }
}

/// State word packed-bit layout: top 32 bits = epoch, bits 16..32 =
/// n_items, bits 0..16 = claim (0 = EMPTY, 1 = READY).
const STATE_EMPTY: u64 = 0;
const CLAIM_READY: u64 = 1;

/// Header is at file offset 0.
#[repr(C, align(64))]
pub struct UrdHeader {
    /// Magic constant.
    pub magic: u64,
    /// Number of mailboxes (one per thief).
    pub n_mailboxes: u64,
    /// Pid of the owner process; informational. Cleared on
    /// `close_owner()`.
    pub owner_pid: AtomicU64,
    /// Shutdown epoch counter.
    pub epoch: AtomicU64,
    /// Padding to push `rr_cursor` to its own cache line.
    pub _pad_meta: [u8; 24],
    /// Round-robin cursor for the owner's next target mailbox when
    /// no explicit target is supplied.
    pub rr_cursor: AtomicU64,
    /// Padding to round to two cache lines.
    pub _pad_rr: [u8; 56],
}

/// One per-thief mailbox cache line.
#[repr(C, align(64))]
pub struct Mailbox {
    /// State word: `(epoch:32) << 32 | (n_items:16) << 16 | claim:16`.
    pub state: AtomicU64,
    /// Inline items.
    pub items: [LineItem; MAILBOX_ITEMS],
    /// Trailing padding.
    pub _pad: [u8; 8],
}

/// Total file size for a URD with `n_mailboxes` mailboxes.
pub const fn urd_file_size(n_mailboxes: usize) -> usize {
    std::mem::size_of::<UrdHeader>() + n_mailboxes * URD_MAILBOX_SIZE
}

/// Outcome of [`UrdDeque::publish_to`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PublishError {
    /// Caller-supplied target mailbox index is out of range.
    BadTarget(usize),
    /// More items than [`MAILBOX_ITEMS`] passed in one publish call.
    TooManyItems,
    /// Args payload exceeded [`super::khpd::KHPD_ARGS_INLINE_BYTES`].
    PayloadTooLarge,
}

/// Outcome of [`UrdDeque::drain_mailbox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Drain {
    /// Got items.
    Success(DrainResult),
    /// Mailbox empty (no published items past this thief's last
    /// consume).
    Empty,
}

/// Items pulled from a mailbox.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrainResult {
    /// How many of the `items` slots are filled.
    pub n_items: usize,
    /// The items.
    pub items: [LineItem; MAILBOX_ITEMS],
}

/// A handle of an MMF-backed URD. The owner publishes through the one that
/// [`Self::create`] returns, and each thief opens its own with
/// [`Self::open`] and drains its own mailbox. A handle is `Send` and not
/// `Sync`, so one thread at a time uses it.
pub struct UrdDeque {
    _file: File,
    mmap: MmapMut,
    n_mailboxes: usize,
    wait_strategy: WaitStrategy,
    /// Keeps the handle from being `Sync`.
    _one_thread: PhantomData<Cell<()>>,
}

impl UrdDeque {
    /// Create a fresh URD file with `n_mailboxes` mailboxes (one
    /// per intended thief). Minimum 1. The round-robin cursor
    /// reduces modulo `n_mailboxes` (no pow2 requirement so a
    /// single-thief bench can use n=1).
    pub fn create<P: AsRef<Path>>(path: P, n_mailboxes: usize) -> io::Result<Self> {
        let n_mailboxes = n_mailboxes.max(1);
        let size = urd_file_size(n_mailboxes);

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path.as_ref())?;
        file.set_len(size as u64)?;

        // SAFETY: `map_mut` is unsafe because the kernel cannot
        // prevent another process from truncating the file. This
        // call site upholds the soundness contract by writing only
        // through the per-mailbox state-atomic protocol.
        let mut mmap = unsafe { map_file(&file, size)? };

        let header_ptr = mmap.as_mut_ptr() as *mut UrdHeader;
        // SAFETY: mmap is page-aligned (>= 64-byte alignment); the
        // map covers `urd_file_size(n_mailboxes)` bytes by
        // construction.
        unsafe {
            (*header_ptr).magic = URD_MAGIC;
            (*header_ptr).n_mailboxes = n_mailboxes as u64;
            (*header_ptr).owner_pid = AtomicU64::new(std::process::id() as u64);
            (*header_ptr).epoch = AtomicU64::new(0);
            std::ptr::write_bytes((*header_ptr)._pad_meta.as_mut_ptr(), 0, 24);
            (*header_ptr).rr_cursor = AtomicU64::new(0);
            std::ptr::write_bytes((*header_ptr)._pad_rr.as_mut_ptr(), 0, 56);
        }

        // Zero all mailboxes (state == STATE_EMPTY).
        let mailboxes_start = std::mem::size_of::<UrdHeader>();
        // SAFETY: write_bytes covers the unwritten tail of the map.
        unsafe {
            std::ptr::write_bytes(
                mmap.as_mut_ptr().add(mailboxes_start),
                0,
                n_mailboxes * URD_MAILBOX_SIZE,
            );
        }

        mmap.flush()?;
        let wait_strategy = WaitStrategy::pick();
        Ok(Self {
            _file: file,
            mmap,
            n_mailboxes,
            wait_strategy,
            _one_thread: PhantomData,
        })
    }

    /// Open an existing URD file.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path.as_ref())?;
        let size = file.metadata()?.len() as usize;
        if size < std::mem::size_of::<UrdHeader>() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "urd file too small",
            ));
        }
        // SAFETY: same protocol-only-access justification as `create`.
        let mmap = unsafe { map_file(&file, size)? };
        let header_ptr = mmap.as_ptr() as *const UrdHeader;
        // SAFETY: map size verified to cover header.
        let (magic, n_mailboxes) =
            unsafe { ((*header_ptr).magic, (*header_ptr).n_mailboxes as usize) };
        if magic != URD_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("urd magic mismatch {magic:#x}"),
            ));
        }
        if n_mailboxes == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "urd n_mailboxes must be >= 1",
            ));
        }
        if size < urd_file_size(n_mailboxes) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "urd file size below header expected",
            ));
        }
        let wait_strategy = WaitStrategy::pick();
        Ok(Self {
            _file: file,
            mmap,
            n_mailboxes,
            wait_strategy,
            _one_thread: PhantomData,
        })
    }

    /// Number of configured mailboxes.
    pub fn n_mailboxes(&self) -> usize {
        self.n_mailboxes
    }

    /// Wait strategy this URD instance uses (set per CPUID).
    pub fn wait_strategy(&self) -> WaitStrategy {
        self.wait_strategy
    }

    /// Override the wait strategy for benches and tests that need to
    /// A/B against the one set from CPUID.
    ///
    /// The thief's wait strategy is the one worth measuring rather than
    /// assuming: a `PAUSE`-spin is already the fastest wake there is,
    /// because it never stopped looking, so replacing it with a
    /// monitor wait trades some of that latency for a core it stops
    /// occupying. Which way that comes out is a property of the host
    /// and cannot be read off the instruction set.
    ///
    /// # Panics
    ///
    /// Panics on a strategy this host cannot execute, since the
    /// alternative is a `#UD` inside the steal path with nothing to
    /// say which caller requested it.
    pub fn set_wait_strategy(&mut self, strategy: WaitStrategy) {
        match strategy {
            WaitStrategy::Waitpkg => assert!(
                waitpkg_runs(),
                "WAITPKG does not run on this host, so UMONITOR would fault"
            ),
            WaitStrategy::Monitorx => assert!(
                has_monitorx(),
                "this host has no MONITORX, so MONITORX would be an illegal instruction"
            ),
            WaitStrategy::PauseSpin => {}
        }
        self.wait_strategy = strategy;
    }

    /// Owner pid at create time, or 0 after `close_owner()`.
    pub fn owner_pid(&self) -> u64 {
        self.header().owner_pid.load(Ordering::Acquire)
    }

    /// Owner shutdown: zero pid + advance epoch.
    pub fn close_owner(&self) {
        self.header().owner_pid.store(0, Ordering::Release);
        self.header().epoch.fetch_add(1, Ordering::Release);
    }

    fn header(&self) -> &UrdHeader {
        // SAFETY: header is at the start of the map.
        unsafe { &*(self.mmap.as_ptr() as *const UrdHeader) }
    }

    fn mailbox_ptr(&self, idx: usize) -> *mut Mailbox {
        let off = std::mem::size_of::<UrdHeader>() + idx * URD_MAILBOX_SIZE;
        // SAFETY: idx < n_mailboxes by caller contract; `off` is
        // in-bounds + 64-byte aligned.
        unsafe { self.mmap.as_ptr().add(off) as *mut Mailbox }
    }

    /// The state word of mailbox `idx`.
    fn state(&self, idx: usize) -> &AtomicU64 {
        // SAFETY: same as mailbox_ptr. The items are not part of the
        // reference, because another process writes them.
        unsafe { &(*self.mailbox_ptr(idx)).state }
    }

    /// The items of mailbox `idx`.
    fn items(&self, idx: usize) -> *mut [LineItem; MAILBOX_ITEMS] {
        // SAFETY: same as mailbox_ptr.
        unsafe { &raw mut (*self.mailbox_ptr(idx)).items }
    }

    /// Owner-side: publish `items` to mailbox `target`. Spins until
    /// the mailbox is EMPTY (the previous batch has been consumed),
    /// writes items, Release-stores state to READY. Returns the
    /// number of items published.
    pub fn publish_to(
        &self,
        target: usize,
        items: &[LineItem],
    ) -> Result<usize, PublishError> {
        if target >= self.n_mailboxes {
            return Err(PublishError::BadTarget(target));
        }
        if items.len() > MAILBOX_ITEMS {
            return Err(PublishError::TooManyItems);
        }
        if items.is_empty() {
            return Ok(0);
        }
        let state = self.state(target);
        // Spin-wait for the mailbox to be EMPTY (previous batch
        // consumed). The owner is on the write side so a brief
        // PAUSE-spin is the right primitive here regardless of the
        // thief's WAITPKG availability.
        loop {
            let s = state.load(Ordering::Acquire);
            if s == STATE_EMPTY {
                break;
            }
            std::hint::spin_loop();
        }
        let to = self.items(target);
        for (i, item) in items.iter().enumerate() {
            // The array index tells the compiler that there are at most three
            // items, so it copies them in place and calls no `memcpy`.
            //
            // SAFETY: the array is in the mapping and aligned. The thief
            // reads it only after the store below, and a mailbox has one
            // publisher.
            unsafe { (*to)[i] = *item };
        }
        let epoch = self.header().epoch.load(Ordering::Relaxed);
        let new_state = (epoch << 32) | ((items.len() as u64) << 16) | CLAIM_READY;
        state.store(new_state, Ordering::Release);
        Ok(items.len())
    }

    /// Owner-side: publish `items` to the next round-robin mailbox.
    /// Returns `(target, n_published)`.
    pub fn publish_round_robin(
        &self,
        items: &[LineItem],
    ) -> Result<(usize, usize), PublishError> {
        let target = self.next_target();
        let n = self.publish_to(target, items)?;
        Ok((target, n))
    }

    /// The next round-robin mailbox.
    fn next_target(&self) -> usize {
        let cursor = self.header().rr_cursor.fetch_add(1, Ordering::Relaxed) as usize;
        // Use modulo (not bit-mask) so non-pow2 mailbox counts work;
        // common case is `n_mailboxes` being a small constant the
        // compiler reduces to a strength-reduced multiply.
        cursor % self.n_mailboxes
    }

    /// Thief-side: drain own mailbox if it has READY items.
    /// `mailbox_idx` is the thief's pre-assigned mailbox. Returns
    /// [`Drain::Empty`] when the state byte is EMPTY (no work
    /// published yet).
    pub fn drain_mailbox(&self, mailbox_idx: usize) -> Drain {
        if mailbox_idx >= self.n_mailboxes {
            return Drain::Empty;
        }
        let state = self.state(mailbox_idx);
        let s = state.load(Ordering::Acquire);
        if s & 0xFFFF != CLAIM_READY {
            return Drain::Empty;
        }
        let n_items = ((s >> 16) & 0xFFFF) as usize;
        let n_items = n_items.min(MAILBOX_ITEMS);
        // The publisher's Release-store synchronizes-with our
        // Acquire-load above, so the item bytes are visible.
        //
        // SAFETY: the items are in the mapping and aligned. The publisher
        // writes them again only after the store below, and a mailbox has
        // one thief.
        let result = DrainResult { n_items, items: unsafe { self.items(mailbox_idx).read() } };
        // Release the mailbox: state -> EMPTY. The owner's next
        // publish_to(target) spin sees EMPTY and writes.
        state.store(STATE_EMPTY, Ordering::Release);
        Drain::Success(result)
    }

    /// Thief-side: block until the mailbox transitions to READY,
    /// then drain it.
    ///
    /// # A spin floor, then a wait that gives the core back
    ///
    /// The two are not alternatives; the wait uses both. A `PAUSE`-spin is the fastest wake there is, because
    /// it never stopped looking, and it is also the most expensive
    /// way to be idle, because it holds a logical CPU and issues into
    /// the pipeline for as long as it waits. Which matters depends
    /// entirely on how long this particular wait turns out to be, and
    /// that is not knowable when it starts.
    ///
    /// So the thief spins for [`SPIN_BEFORE_WAIT`] polls, which
    /// covers a publish already in flight at the cost of a few
    /// hundred nanoseconds, and then gives the core back through
    /// whatever monitor wait the host has. A wait that ends quickly
    /// never gets to the second stage; one that does not was going to
    /// be expensive either way and now costs a core less. This is the
    /// shape [`crate::sched::sleep::Parker`] already uses, where the
    /// spin floor precedes the park.
    ///
    /// Measured against the unbounded spin on a 7900X, publish to
    /// drained, the monitor wait alone was slower in three cells of
    /// four (1.54 against 2.00 us idle at a 50 us inter-arrival).
    /// That measured the first stage's job and said nothing about the
    /// second's, which is the core a long wait returns; the spin
    /// floor covers the former and the monitor wait supplies the
    /// latter.
    ///
    /// `deadline_tsc` bounds the monitor waits, not the call: past it
    /// the thief spins, and `u64::MAX` means no bound. The loop
    /// re-checks the state byte after every wait however it ended. On a
    /// WAITPKG host whose monitor does not arm, the rest of the call
    /// sleeps in `TPAUSE` slices.
    pub fn wait_and_drain(&self, mailbox_idx: usize, deadline_tsc: u64) -> Drain {
        if mailbox_idx >= self.n_mailboxes {
            return Drain::Empty;
        }
        let state = self.state(mailbox_idx);
        let state_addr = core::ptr::from_ref(state).cast::<u8>();
        let ready = || state.load(Ordering::Acquire) & 0xFFFF == CLAIM_READY;
        let mut spins = 0u32;
        let mut wait: Option<LineWait> = None;
        loop {
            if ready() {
                break;
            }
            // The floor: a publish already on its way lands here and
            // the thief never gets to a monitor wait at all.
            if spins < SPIN_BEFORE_WAIT {
                spins += 1;
                std::hint::spin_loop();
                continue;
            }

            let pair = match self.wait_strategy {
                WaitStrategy::PauseSpin => {
                    std::hint::spin_loop();
                    continue;
                }
                WaitStrategy::Waitpkg => Monitor::Waitpkg,
                WaitStrategy::Monitorx => Monitor::Monitorx,
            };
            let monitor = wait.get_or_insert_with(|| LineWait::on(pair));
            // SAFETY: `state_addr` points into the mapping, which lives
            // as long as `self`, and the strategy was checked against
            // this host when it was detected or set.
            if unsafe { monitor.step(state_addr, deadline_tsc, ready) } == LineStep::Over {
                std::hint::spin_loop();
            }
        }
        self.drain_mailbox(mailbox_idx)
    }

    /// Force any dirty pages to disk.
    pub fn flush_to_disk(&self) -> io::Result<()> {
        self.mmap.flush()
    }
}

/// A URD for every thread of a process. Each mailbox has a claim for the
/// thread that fills it and one for the thread that drains it.
pub(super) struct SharedUrd {
    deque: UrdDeque,
    filling: Box<[Claim]>,
    draining: Box<[Claim]>,
}

// SAFETY: every access to the mapping is atomic, and the methods here use a
// mailbox only with its claim.
unsafe impl Sync for SharedUrd {}

impl SharedUrd {
    pub(super) fn new(deque: UrdDeque) -> Self {
        let claims = || (0..deque.n_mailboxes).map(|_| Claim::new()).collect();
        Self { filling: claims(), draining: claims(), deque }
    }

    pub(super) fn n_mailboxes(&self) -> usize {
        self.deque.n_mailboxes
    }

    /// [`UrdDeque::publish_round_robin`] from any thread.
    pub(super) fn publish_round_robin(&self, items: &[LineItem]) -> Result<usize, PublishError> {
        let target = self.deque.next_target();
        let mut wait = Wait::new();
        let _claimed = loop {
            match self.filling[target].take() {
                Some(claimed) => break claimed,
                None => wait.step(),
            }
        };
        self.deque.publish_to(target, items)
    }

    /// [`UrdDeque::drain_mailbox`] from any thread. A mailbox that another
    /// thread drains at this moment is empty for this one.
    pub(super) fn drain_mailbox(&self, mailbox_idx: usize) -> Drain {
        match self.draining.get(mailbox_idx).and_then(Claim::take) {
            Some(_claimed) => self.deque.drain_mailbox(mailbox_idx),
            None => Drain::Empty,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::Ordering as O;
    use std::thread;

    fn temp_path(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        p.push(format!("flynnel_urd_{pid}_{nonce}_{name}.bin"));
        p
    }

    /// Delete a test's backing file, reporting a failure rather than
    /// discarding it. A leaked mapping shows up here first, and a
    /// silent drop would leave the next run to find the file instead.
    fn remove_temp(path: &std::path::Path) {
        if let Err(e) = std::fs::remove_file(path) {
            eprintln!("urd test: could not remove {}: {e}", path.display());
        }
    }

    fn item(id: u32) -> LineItem {
        LineItem::new(id, u32::MAX, &id.to_le_bytes()).expect("item")
    }

    #[test]
    fn create_open_round_trips_header() {
        let path = temp_path("create_open");
        let _u = UrdDeque::create(&path, 4).expect("create");
        let o = UrdDeque::open(&path).expect("open");
        assert_eq!(o.n_mailboxes(), 4);
        assert_eq!(o.owner_pid(), std::process::id() as u64);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn wait_strategy_matches_host() {
        let path = temp_path("strategy");
        let u = UrdDeque::create(&path, 2).expect("create");
        let s = u.wait_strategy();
        // The order is the assertion: WAITPKG, then MONITORX, then
        // the spin, which is what remains on a host with neither.
        // This names the stage after the spin floor, so the spin
        // appearing here means the host has no monitor wait at all.
        if waitpkg_runs() {
            assert_eq!(s, WaitStrategy::Waitpkg);
        } else if has_monitorx() {
            assert_eq!(s, WaitStrategy::Monitorx);
        } else {
            assert_eq!(s, WaitStrategy::PauseSpin);
        }
        remove_temp(&path);
    }

    #[test]
    fn the_second_stage_is_the_best_monitor_wait_the_host_has() {
        // pick() names what follows the spin floor, not what competes
        // with it, so on a host with a monitor wait it is that wait.
        // The floor is why this is not the regression the
        // latency-only comparison suggested: wakes the spin would
        // have caught never get here.
        let want = if waitpkg_runs() {
            WaitStrategy::Waitpkg
        } else if has_monitorx() {
            WaitStrategy::Monitorx
        } else {
            WaitStrategy::PauseSpin
        };
        assert_eq!(WaitStrategy::pick(), want);
    }

    #[test]
    fn the_spin_floor_is_long_enough_to_be_worth_having() {
        // A floor of nothing makes the second stage catch every wake,
        // which is the configuration measured slower in three cells
        // of four. Pinned so it cannot be tuned to zero without the
        // reason being revisited.
        //
        // In a const block, so the pin is checked at compile time rather
        // than needing this test to run. A value that breaks
        // it stops the build instead of failing a run somebody has
        // to make.
        const { assert!(SPIN_BEFORE_WAIT >= 64) };
    }

    #[test]
    fn the_thief_never_uses_a_wait_its_host_cannot_execute() {
        // The strategy names an instruction, so using one the CPUID
        // probe did not confirm is a `#UD` on the steal path rather
        // than a wrong result. Read from the strategy toward the
        // probe, which is the direction that catches a `pick` whose
        // arms have been reordered out from under the detections.
        //
        // The spin has no precondition of its own, so its arm
        // asserts only that neither monitor wait was available.
        let path = temp_path("strategy_executable");
        let u = UrdDeque::create(&path, 2).expect("create");
        match u.wait_strategy() {
            WaitStrategy::Waitpkg => assert!(waitpkg_runs()),
            WaitStrategy::Monitorx => assert!(has_monitorx()),
            WaitStrategy::PauseSpin => {}
        }
        remove_temp(&path);
    }

    #[test]
    fn publish_then_drain_round_trips() {
        let path = temp_path("publish_drain");
        let u = UrdDeque::create(&path, 2).expect("create");
        let items = [item(1), item(2), item(3)];
        let n = u.publish_to(0, &items).expect("publish");
        assert_eq!(n, 3);
        match u.drain_mailbox(0) {
            Drain::Success(r) => {
                assert_eq!(r.n_items, 3);
                assert_eq!(r.items[0].closure_id, 1);
                assert_eq!(r.items[1].closure_id, 2);
                assert_eq!(r.items[2].closure_id, 3);
            }
            Drain::Empty => panic!("expected ready mailbox"),
        }
        // After drain, mailbox is EMPTY.
        assert!(matches!(u.drain_mailbox(0), Drain::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn publish_round_robin_cycles_targets() {
        let path = temp_path("rr");
        let u = UrdDeque::create(&path, 4).expect("create");
        let items = [item(1)];
        let (t0, _) = u.publish_round_robin(&items).expect("rr 0");
        // Consume so the next publish doesn't spin on a busy mb;
        // bare statements discard the Drain return value (it's a
        // Copy enum, so `drop` would be a no-op clippy warning).
        u.drain_mailbox(t0);
        let (t1, _) = u.publish_round_robin(&items).expect("rr 1");
        u.drain_mailbox(t1);
        let (t2, _) = u.publish_round_robin(&items).expect("rr 2");
        u.drain_mailbox(t2);
        let (t3, _) = u.publish_round_robin(&items).expect("rr 3");
        // The four targets must cover all mailboxes (mod n_mailboxes).
        let mut targets = [t0, t1, t2, t3];
        targets.sort();
        assert_eq!(targets, [0, 1, 2, 3]);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn too_many_items_rejected() {
        let path = temp_path("too_many");
        let u = UrdDeque::create(&path, 2).expect("create");
        let items: Vec<LineItem> = (0..(MAILBOX_ITEMS + 1) as u32).map(item).collect();
        let err = u.publish_to(0, &items).expect_err("too many");
        assert_eq!(err, PublishError::TooManyItems);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn bad_target_rejected() {
        let path = temp_path("bad_target");
        let u = UrdDeque::create(&path, 2).expect("create");
        let err = u.publish_to(99, &[item(1)]).expect_err("bad target");
        assert_eq!(err, PublishError::BadTarget(99));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn empty_publish_is_noop() {
        let path = temp_path("empty");
        let u = UrdDeque::create(&path, 2).expect("create");
        assert_eq!(u.publish_to(0, &[]).expect("publish"), 0);
        assert!(matches!(u.drain_mailbox(0), Drain::Empty));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn close_owner_zeros_pid_and_advances_epoch() {
        let path = temp_path("close");
        let u = UrdDeque::create(&path, 2).expect("create");
        let before = u.header().epoch.load(O::Acquire);
        u.close_owner();
        assert_eq!(u.owner_pid(), 0);
        assert_eq!(u.header().epoch.load(O::Acquire), before + 1);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn four_thieves_no_double_take() {
        // Stress: owner publishes round-robin to 4 mailboxes; 4
        // thieves each drain their own mailbox. Sum invariant.
        //
        // Shrunk to n=400 (from a larger N) so the test stays under
        // the cargo-test 60s starvation timeout when many other
        // stress tests are running in parallel. The thieves use
        // `yield_now` instead of `spin_loop` so they release CPU to
        // the publisher and to other concurrent test threads under
        // CPU saturation. A 30-second wall-clock deadline on the
        // thief loops surfaces a clear panic if the URD primitive
        // ever stalls under contention instead of silently hanging.
        use std::sync::atomic::AtomicUsize;
        use std::time::{Duration, Instant};
        let path = temp_path("stress");
        let u = UrdDeque::create(&path, 4).expect("create");
        let n = if cfg!(miri) { 60 } else { 400usize };
        let consumed = Arc::new(AtomicUsize::new(0));
        let sum = Arc::new(AtomicUsize::new(0));

        let mut thieves = Vec::new();
        for tid in 0..4 {
            let u = UrdDeque::open(&path).expect("open");
            let consumed = Arc::clone(&consumed);
            let sum = Arc::clone(&sum);
            thieves.push(thread::spawn(move || {
                let deadline = Instant::now() + Duration::from_secs(30);
                while consumed.load(O::Relaxed) < n {
                    assert!(
                        Instant::now() < deadline,
                        "URD stress: thief {tid} starved past 30s deadline",
                    );
                    match u.drain_mailbox(tid) {
                        Drain::Success(r) => {
                            for i in 0..r.n_items {
                                consumed.fetch_add(1, O::Relaxed);
                                sum.fetch_add(
                                    r.items[i].closure_id as usize,
                                    O::Relaxed,
                                );
                            }
                        }
                        Drain::Empty => std::thread::yield_now(),
                    }
                }
            }));
        }

        // Publisher: round-robin batches of MAILBOX_ITEMS items.
        let mut pushed = 0usize;
        while pushed < n {
            let want = MAILBOX_ITEMS.min(n - pushed);
            let mut batch = [item(0); MAILBOX_ITEMS];
            for slot in batch.iter_mut().take(want) {
                *slot = item(pushed as u32);
                pushed += 1;
            }
            u.publish_round_robin(&batch[..want]).expect("rr publish");
        }

        for t in thieves {
            t.join().expect("thief");
        }
        let expected: usize = (0..n).sum();
        assert_eq!(
            sum.load(O::Relaxed),
            expected,
            "URD stress sum invariant (every item consumed exactly once)"
        );
        std::fs::remove_file(&path).ok();
    }
}
