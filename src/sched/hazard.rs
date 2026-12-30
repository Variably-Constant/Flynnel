//! Hazard-pointer reclamation: free a pointer a writer has replaced,
//! once no reader can still be about to dereference it.
//!
//! # The problem this exists for
//!
//! A lock-free slot gives a reader a raw pointer, and the reader then
//! dereferences it. A writer that replaces the slot cannot free what
//! it removed, because a reader may have loaded that pointer one
//! instruction earlier and be about to follow it. Leaking instead is
//! the usual solution and is correct, but it only works where the
//! population is bounded: a registry whose ids churn retires a pointer
//! per call and would grow without end.
//!
//! # The protocol
//!
//! A reader publishes the pointer it intends to follow into a slot of
//! its own, then re-reads the source and starts again if the source
//! has moved on. A writer unlinks first and retires second. A sweep
//! frees a retired pointer only when no published slot holds it.
//!
//! The ordering argument is the whole of the correctness, so it is
//! written out rather than asserted. A reader only dereferences a
//! pointer whose re-read confirmed it was still in the source. A
//! writer only retires a pointer it has already removed from the
//! source. So a reader that publishes a retired pointer must fail its
//! re-read, because the source no longer holds it, and it returns
//! without following it. A published-but-doomed pointer therefore
//! delays a free rather than permitting a use after free, and the
//! sweep that skips it is being conservative, not correct by luck.
//!
//! The reader publishes then re-reads the source; the writer unlinks
//! the source then reads what is published. This is the store-buffer
//! shape, where both threads read after writing, and each side needs a
//! full barrier between its write and its read or both can miss the
//! other. The two protocols differ only in where the barrier is paid:
//!
//! - Asymmetric, on a host that gives a process-wide memory barrier
//!   (`FlushProcessWriteBuffers` on Windows, `membarrier` with
//!   `MEMBARRIER_CMD_PRIVATE_EXPEDITED` on Linux for x86-64 and
//!   aarch64 and on FreeBSD 14.1 and later): the reader's publish is a
//!   relaxed store behind a compiler fence, and every sweep first runs
//!   the process-wide barrier, which makes each other thread execute a
//!   full barrier. A
//!   reader whose publish came before that point is seen by the sweep's
//!   scan; one whose publish came after it re-reads the source after the
//!   writer's unlink was already visible, fails its check, and follows
//!   nothing. Lookups pay no barrier; a sweep pays the process-wide one.
//! - Symmetric, everywhere else: all four operations are `SeqCst`, and
//!   only a total order rules out both sides missing each other.
//!
//! The protocol is set once per process, before any reader takes
//! the relaxed path, and never changes; [`asymmetric`] says which.
//!
//! The reader's two operations are in this module, and so is the
//! writer's read of the published slots. The writer's unlink is not.
//! It belongs to whoever owns the source, so the contract on
//! [`HazardDomain::retire`] states it, and a caller that unlinks with
//! `AcqRel` breaks the protocol without touching this file.
//!
//! # What this is not
//!
//! It is not epoch reclamation. Epochs free in batches behind a global
//! counter and need every participant to pin and unpin; hazards cost a
//! store and a re-read per read and free one pointer at a time. For a
//! handful of live pointers read far more often than they are
//! replaced, which is what a handler registry is, the hazard is the
//! cheaper and much smaller mechanism. It is also bounded by
//! construction, which an epoch scheme is not: a reader that never
//! unpins stalls an epoch domain forever, where here it stalls only
//! the one pointer it published.
//!
//! A reader slot is held either by one thread for as long as that
//! thread lives, through a [`ReaderLease`] the caller stores in a
//! thread-local, or by one guard for as long as the guard lives,
//! through [`HazardDomain::protect_any`]. Either way it goes back, so a
//! domain serves at most `READERS` readers at once rather than
//! `READERS` threads over the life of the process.
//!
//! A thread that reads on a hot path also has a [`ReaderSlot`], a
//! constant-initialized thread-local with no destructor that caches the
//! address of the word its lease publishes in and the protocol.
//! [`HazardDomain::protect_local`] then costs one thread-local load
//! before the publish; the lease is claimed on the thread's first read.

use core::cell::Cell;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, AtomicU64, Ordering, compiler_fence, fence};
use std::sync::Arc;
use std::thread::LocalKey;

/// The protocol not set yet.
const UNDECIDED: u8 = 0;
/// Every operation `SeqCst`.
const SYMMETRIC: u8 = 1;
/// Relaxed reader publish; a process-wide barrier before every sweep.
const ASYMMETRIC: u8 = 2;

/// The process's protocol, set once from `UNDECIDED`.
static PROTOCOL: AtomicU8 = AtomicU8::new(UNDECIDED);

/// Process-wide barriers run by sweeps, over every domain.
static BARRIERS_RUN: AtomicU64 = AtomicU64::new(0);

/// Process-wide barriers that failed; a sweep that meets one frees
/// nothing.
static BARRIER_FAILURES: AtomicU64 = AtomicU64::new(0);

/// Whether this process runs the asymmetric protocol: readers publish
/// with a relaxed store and every sweep pays a process-wide barrier.
pub fn asymmetric() -> bool {
    protocol() == ASYMMETRIC
}

/// Process-wide barriers sweeps have run in this process.
pub fn barriers_run() -> u64 {
    BARRIERS_RUN.load(Ordering::Relaxed)
}

/// Process-wide barriers that failed in this process. Each one left a
/// sweep's retired pointers retired.
pub fn barrier_failures() -> u64 {
    BARRIER_FAILURES.load(Ordering::Relaxed)
}

/// The reader's half of a store-buffer pair whose writer half is an
/// unlink followed by [`HazardDomain::sweep`]: a full fence in the
/// symmetric protocol, a compiler fence in the asymmetric one, where the
/// sweep's process-wide barrier serves both sides.
pub fn reader_fence() {
    if protocol() == ASYMMETRIC {
        compiler_fence(Ordering::SeqCst);
    } else {
        fence(Ordering::SeqCst);
    }
}

fn protocol() -> u8 {
    match PROTOCOL.load(Ordering::Acquire) {
        UNDECIDED => decide(),
        settled => settled,
    }
}

#[cold]
fn decide() -> u8 {
    let chosen = match barrier::register() {
        Ok(()) => ASYMMETRIC,
        Err(reason) => {
            notice!("flynnel hazard: no process-wide barrier ({reason}); readers publish with SeqCst");
            SYMMETRIC
        }
    };
    match PROTOCOL.compare_exchange(UNDECIDED, chosen, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => chosen,
        Err(settled) => settled,
    }
}

/// The process-wide memory barrier the asymmetric protocol's writer runs.
mod barrier {
    /// Miri runs no process-wide barrier, so it checks the symmetric
    /// protocol.
    #[cfg(miri)]
    pub(super) fn register() -> Result<(), String> {
        Err("Miri has none".to_string())
    }

    #[cfg(miri)]
    pub(super) fn run() -> Result<(), String> {
        Err("Miri has none".to_string())
    }

    #[cfg(all(windows, not(miri)))]
    pub(super) fn register() -> Result<(), String> {
        Ok(())
    }

    #[cfg(all(windows, not(miri)))]
    pub(super) fn run() -> Result<(), String> {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn FlushProcessWriteBuffers();
        }
        // SAFETY: takes no arguments and returns nothing; it interrupts
        // every processor running a thread of this process.
        unsafe { FlushProcessWriteBuffers() };
        Ok(())
    }

    #[cfg(all(target_os = "linux", not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
    mod linux {
        use core::ffi::{c_int, c_long};

        #[cfg(target_arch = "x86_64")]
        const SYS_MEMBARRIER: c_long = 324;
        #[cfg(target_arch = "aarch64")]
        const SYS_MEMBARRIER: c_long = 283;
        const MEMBARRIER_CMD_PRIVATE_EXPEDITED: c_int = 1 << 3;
        const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: c_int = 1 << 4;

        #[link(name = "c")]
        unsafe extern "C" {
            fn syscall(number: c_long, ...) -> c_long;
        }

        fn membarrier(cmd: c_int) -> Result<(), String> {
            // SAFETY: membarrier takes a command, flags and a CPU id, all
            // plain integers, and touches no memory of the caller's.
            let rc = unsafe { syscall(SYS_MEMBARRIER, cmd, 0 as c_int, 0 as c_int) };
            if rc == 0 {
                Ok(())
            } else {
                Err(format!("membarrier command {cmd}: {}", std::io::Error::last_os_error()))
            }
        }

        pub(in super::super) fn register() -> Result<(), String> {
            membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED)
        }

        pub(in super::super) fn run() -> Result<(), String> {
            membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)
        }
    }

    #[cfg(all(target_os = "linux", not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(super) use linux::{register, run};

    #[cfg(all(target_os = "freebsd", not(miri)))]
    mod freebsd {
        use core::ffi::{c_int, c_uint};

        /// The same number on every FreeBSD architecture.
        const SYS_MEMBARRIER: c_int = 584;
        const MEMBARRIER_CMD_PRIVATE_EXPEDITED: c_int = 1 << 3;
        const MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED: c_int = 1 << 4;

        #[link(name = "c")]
        unsafe extern "C" {
            fn syscall(number: c_int, ...) -> c_int;
        }

        /// Through `syscall` rather than libc's `membarrier`, which only
        /// FreeBSD 14.1 and later export: an older kernel returns ENOSYS
        /// where a missing symbol would stop the program loading.
        fn membarrier(cmd: c_int) -> Result<(), String> {
            // SAFETY: membarrier takes a command, flags and a CPU id, all
            // plain integers, and touches no memory of the caller's.
            let rc = unsafe { syscall(SYS_MEMBARRIER, cmd, 0 as c_uint, 0 as c_int) };
            if rc == 0 {
                Ok(())
            } else {
                Err(format!("membarrier command {cmd}: {}", std::io::Error::last_os_error()))
            }
        }

        pub(in super::super) fn register() -> Result<(), String> {
            membarrier(MEMBARRIER_CMD_REGISTER_PRIVATE_EXPEDITED)
        }

        pub(in super::super) fn run() -> Result<(), String> {
            membarrier(MEMBARRIER_CMD_PRIVATE_EXPEDITED)
        }
    }

    #[cfg(all(target_os = "freebsd", not(miri)))]
    pub(super) use freebsd::{register, run};

    #[cfg(not(any(
        miri,
        windows,
        target_os = "freebsd",
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))
    )))]
    pub(super) fn register() -> Result<(), String> {
        Err("this host has no process-wide barrier the protocol uses".to_string())
    }

    #[cfg(not(any(
        miri,
        windows,
        target_os = "freebsd",
        all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))
    )))]
    pub(super) fn run() -> Result<(), String> {
        Err("this host has no process-wide barrier the protocol uses".to_string())
    }
}

/// One reader's published pointer, alone in a 128-byte block: the L1
/// prefetcher fetches lines in pairs, so a reader's publish and clear
/// touch no line another reader writes, and readers on different cores
/// never pass a line between them.
#[repr(align(128))]
struct Published<T>(AtomicPtr<T>);

/// A [`ReaderSlot`] before its thread's first read.
const UNCLAIMED: usize = 0;
/// A [`ReaderSlot`] whose thread's lease has gone, at thread exit.
const GONE: usize = 2;
/// Set in a [`ReaderSlot`]'s cached word address when the protocol is
/// symmetric; clear when it is asymmetric. A word's address has it clear.
const SYMMETRIC_TAG: usize = 1;

/// Where the calling thread publishes in one domain, stored in a
/// constant-initialized thread-local with no destructor so a read finds
/// it with one thread-local load: the address of the word the thread's
/// [`ReaderLease`] publishes in, tagged with the protocol, once
/// [`HazardDomain::protect_local`] has claimed the lease; nothing before
/// that or after the lease has gone.
pub struct ReaderSlot<T> {
    cached: Cell<usize>,
    _of: PhantomData<*mut T>,
}

impl<T> ReaderSlot<T> {
    /// A slot with nothing cached.
    pub const fn new() -> Self {
        Self {
            cached: Cell::new(UNCLAIMED),
            _of: PhantomData,
        }
    }

    fn cached(&self) -> usize {
        self.cached.get()
    }
}

impl<T> Default for ReaderSlot<T> {
    fn default() -> Self {
        Self::new()
    }
}

/// Publishes what `source` holds in `word`, and returns it once a second
/// read finds it there still: a release store behind a compiler fence in the
/// asymmetric protocol, a `SeqCst` store and read in the symmetric one.
///
/// It returns what the second read found. The first pointer may be one that
/// was freed before it was published, at an address that a newer value has
/// now.
///
/// Every store to `word` is a release, so a sweep that reads any later value
/// of it comes after this reader's use of an earlier one.
#[inline]
fn publish<T>(word: &AtomicPtr<T>, source: &AtomicPtr<T>, asymmetric: bool) -> *mut T {
    loop {
        let seen = source.load(Ordering::Acquire);
        let still = if asymmetric {
            word.store(seen, Ordering::Release);
            compiler_fence(Ordering::SeqCst);
            source.load(Ordering::Acquire)
        } else {
            word.store(seen, Ordering::SeqCst);
            source.load(Ordering::SeqCst)
        };
        if still == seen {
            return still;
        }
    }
}

/// Orders every unlink that this thread has seen before its next reads of
/// the published words. In the asymmetric protocol this runs the
/// process-wide barrier, and it returns false when that fails.
fn order_unlinks() -> bool {
    if protocol() == SYMMETRIC {
        return true;
    }
    match barrier::run() {
        Ok(()) => {
            BARRIERS_RUN.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(reason) => {
            BARRIER_FAILURES.fetch_add(1, Ordering::Relaxed);
            notice!("flynnel hazard: the process-wide barrier failed ({reason}); this sweep freed nothing");
            false
        }
    }
}

/// No sweep examines the place.
const UNCLAIMED_PLACE: u8 = 0;
/// One sweep examines the place, and only that sweep may empty it.
const EXAMINED: u8 = 1;
/// Another sweep came by during the examination, so the examining sweep
/// makes one more pass.
const LOOK_AGAIN: u8 = 2;

/// A place for one retired pointer.
///
/// A sweep claims the place before it examines the pointer. The pointer then
/// stays retired during the examination, so its memory is not freed and no
/// newer value has its address.
struct Place<T> {
    /// The pointer, or null while the place is free.
    ptr: AtomicPtr<T>,
    claim: AtomicU8,
}

impl<T> Place<T> {
    const fn new() -> Self {
        Self {
            ptr: AtomicPtr::new(core::ptr::null_mut()),
            claim: AtomicU8::new(UNCLAIMED_PLACE),
        }
    }

    /// Claims the place for one sweep. When another sweep has it, that sweep
    /// is told to look again, and this returns false.
    fn claim(&self) -> bool {
        let mut now = self.claim.load(Ordering::Relaxed);
        loop {
            let next = if now == UNCLAIMED_PLACE { EXAMINED } else { LOOK_AGAIN };
            match self.claim.compare_exchange_weak(now, next, Ordering::AcqRel, Ordering::Relaxed) {
                Ok(_) => return next == EXAMINED,
                Err(changed) => now = changed,
            }
        }
    }

    /// Gives a claimed place back, and returns whether another sweep came by
    /// meanwhile.
    fn unclaim(&self) -> bool {
        self.claim.swap(UNCLAIMED_PLACE, Ordering::AcqRel) == LOOK_AGAIN
    }
}

/// What one pass over the retired pointers met.
struct Pass {
    /// Another sweep came by a place that this pass had claimed.
    look_again: bool,
    /// Another sweep had claimed a place that this pass came by.
    others_sweep: bool,
}

/// A set of pointers of one type, the readers currently following
/// them, and the ones waiting to be freed.
///
/// # Sources
///
/// A source of a domain is an `AtomicPtr<T>` that its guards read. It holds
/// null or a pointer from [`Box::into_raw`]. A pointer that has been in a
/// source is freed only through [`Self::retire`] on the same domain, or when
/// no guard of the domain is left. The functions that read a source are
/// `unsafe`, because the domain cannot check any of this.
pub struct HazardDomain<T, const READERS: usize, const RETIRED: usize> {
    /// What each reader thread has published. Null when that reader is
    /// not inside a read.
    published: [Published<T>; READERS],
    /// Unlinked pointers that a reader may still use.
    retired: [Place<T>; RETIRED],
    /// Whether each reader slot is held, by a thread's lease or by one
    /// guard from [`Self::protect_any`].
    held: [AtomicBool; READERS],
    /// Pointers the retire array had no room for. Non-zero means the
    /// domain is leaking and `RETIRED` is too small for the churn.
    spilled: AtomicU64,
    /// Reads through [`Self::protect_local`] that found the thread's
    /// lease gone, at thread exit.
    late: AtomicU64,
    /// Readers on several threads get a `&T`, and a sweep on any thread
    /// drops a `T`, so the domain is `Send` and `Sync` as an `Arc<T>` is.
    _shares: PhantomData<Arc<T>>,
}

impl<T, const READERS: usize, const RETIRED: usize> HazardDomain<T, READERS, RETIRED> {
    /// An empty domain, with no reader slots held and nothing retired.
    /// Const so a domain can be a `static` beside the table it
    /// protects.
    pub const fn new() -> Self {
        Self {
            published: [const { Published(AtomicPtr::new(core::ptr::null_mut())) }; READERS],
            retired: [const { Place::new() }; RETIRED],
            held: [const { AtomicBool::new(false) }; READERS],
            spilled: AtomicU64::new(0),
            late: AtomicU64::new(0),
            _shares: PhantomData,
        }
    }

    /// Claim a free reader slot until [`Self::release_reader`] releases
    /// it. A thread that reads often holds one through a
    /// [`ReaderLease`] in a thread-local rather than calling this
    /// itself.
    ///
    /// # Panics
    ///
    /// When all `READERS` slots are held at once. Growing silently is
    /// not available: an unclaimed reader would publish nothing and a
    /// sweep would then free a pointer it is following.
    pub fn claim_reader(&self) -> usize {
        self.try_claim_reader().unwrap_or_else(|| {
            panic!("hazard domain sized for {READERS} readers, and all of them are held")
        })
    }

    fn try_claim_reader(&self) -> Option<usize> {
        self.held.iter().position(|slot| {
            !slot.load(Ordering::Relaxed)
                && slot
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
        })
    }

    /// Gives back a slot from [`Self::claim_reader`].
    ///
    /// # Safety
    ///
    /// The caller claimed `reader` and has no guard on it.
    pub unsafe fn release_reader(&self, reader: usize) {
        // Release is enough, as in the drop of a guard.
        self.published[reader].0.store(core::ptr::null_mut(), Ordering::Release);
        self.held[reader].store(false, Ordering::Release);
    }

    /// A slot held by the calling thread until the lease drops. Stored in
    /// a thread-local, the lease drops when the thread exits and the
    /// slot goes back.
    pub fn lease(&'static self) -> ReaderLease<T, READERS, RETIRED> {
        ReaderLease {
            domain: self,
            reader: self.claim_reader(),
            slot: None,
        }
    }

    /// [`Self::lease`] for a thread that reads through
    /// [`Self::protect_local`] with `slot`, which the lease marks gone
    /// before it releases its slot.
    pub fn lease_with(&'static self, slot: &'static LocalKey<ReaderSlot<T>>) -> ReaderLease<T, READERS, RETIRED> {
        ReaderLease {
            domain: self,
            reader: self.claim_reader(),
            slot: Some(slot),
        }
    }

    /// Publishes what `source` holds in the word of `reader`, confirms that
    /// it is still there, and keeps it published until the guard drops.
    ///
    /// # Safety
    ///
    /// `source` is a source of this domain, as the type's documentation says.
    /// The caller claimed `reader`, and as long as the guard lives it makes
    /// no other guard with `reader` and does not release it.
    pub unsafe fn protect<'d>(
        &'d self,
        reader: usize,
        source: &AtomicPtr<T>,
    ) -> HazardGuard<'d, T, READERS, RETIRED> {
        let word = &self.published[reader].0;
        HazardGuard {
            domain: self,
            word,
            ptr: publish(word, source, protocol() == ASYMMETRIC),
            own: None,
        }
    }

    /// [`Self::protect`] through the calling thread's lease, found
    /// through `slot`: the thread's first call claims `lease` and caches
    /// where it publishes, and every later call reads that from `slot`.
    /// A thread can have several guards at once: the first uses the word of
    /// the lease, and each further one takes a slot of its own, as
    /// [`Self::protect_any`] does. So does a read after the lease has gone
    /// at thread exit.
    ///
    /// # Panics
    ///
    /// When `lease` was not built by [`Self::lease_with`] naming `slot`,
    /// or `slot` already caches a word of another domain: a slot serves
    /// one domain, through one lease.
    ///
    /// # Safety
    ///
    /// `source` is a source of this domain, as the type's documentation says.
    /// The guard drops before the thread's lease does, so it is not kept in
    /// a thread-local.
    #[inline]
    pub unsafe fn protect_local(
        &'static self,
        slot: &'static LocalKey<ReaderSlot<T>>,
        lease: &'static LocalKey<ReaderLease<T, READERS, RETIRED>>,
        source: &AtomicPtr<T>,
    ) -> HazardGuard<'static, T, READERS, RETIRED> {
        let cached = slot.with(ReaderSlot::cached);
        // Only this thread writes its word, so a word that is not null has
        // the pointer of another guard of this thread.
        if let Some(word) = self.word_at(cached & !SYMMETRIC_TAG)
            && word.load(Ordering::Relaxed).is_null()
        {
            return HazardGuard {
                domain: self,
                word,
                ptr: publish(word, source, cached & SYMMETRIC_TAG == 0),
                own: None,
            };
        }
        // SAFETY: the caller's promise.
        unsafe { self.protect_first(slot, lease, source) }
    }

    /// Runs `f` on what `source` held, which is protected as
    /// [`Self::protect_local`] protects it for as long as `f` runs. A
    /// pointer that was unlinked while `f` ran is swept when `f` returns or
    /// panics.
    ///
    /// # Safety
    ///
    /// `source` is a source of this domain, as the type's documentation says.
    pub unsafe fn with_local<R>(
        &'static self,
        slot: &'static LocalKey<ReaderSlot<T>>,
        lease: &'static LocalKey<ReaderLease<T, READERS, RETIRED>>,
        source: &AtomicPtr<T>,
        f: impl FnOnce(Option<&T>) -> R,
    ) -> R {
        // Released in a drop on both ways, so `f` writes its result where
        // the caller wants it, and no copy of the result follows.
        let cached = slot.with(ReaderSlot::cached);
        // As in `protect_local`.
        if let Some(word) = self.word_at(cached & !SYMMETRIC_TAG)
            && word.load(Ordering::Relaxed).is_null()
        {
            let asymmetric = cached & SYMMETRIC_TAG == 0;
            let ptr = publish(word, source, asymmetric);
            if ptr.is_null() {
                return f(None);
            }
            let _read = ThreadRead { domain: self, word, ptr, source, asymmetric };
            // SAFETY: as in `HazardGuard::get`, for as long as `_read`
            // lives.
            return f(Some(unsafe { &*ptr }));
        }
        // SAFETY: the caller's promise, and the guard drops in this call.
        let guard = unsafe { self.protect_first(slot, lease, source) };
        let borrow = Borrow { guard: Some(guard), source };
        f(borrow.guard.as_ref().and_then(HazardGuard::get))
    }

    /// The published word starting at `address`, when it is one of this
    /// domain's.
    #[inline]
    fn word_at(&self, address: usize) -> Option<&AtomicPtr<T>> {
        let base = self.published.as_ptr();
        let offset = address.wrapping_sub(base as usize);
        if offset < core::mem::size_of_val(&self.published) {
            // SAFETY: the offset is inside the published array, and the
            // only addresses a ReaderSlot caches are those of its words,
            // written by protect_first, so this is the start of one.
            Some(unsafe { &(*base.byte_add(offset)).0 })
        } else {
            None
        }
    }

    /// A read through `slot` that cannot use a cached word: the thread's
    /// first, which claims `lease` and caches its word, one while another
    /// guard of the thread has the word, or one after the lease has gone.
    ///
    /// # Safety
    ///
    /// As for [`Self::protect_local`].
    #[cold]
    #[inline(never)]
    unsafe fn protect_first(
        &'static self,
        slot: &'static LocalKey<ReaderSlot<T>>,
        lease: &'static LocalKey<ReaderLease<T, READERS, RETIRED>>,
        source: &AtomicPtr<T>,
    ) -> HazardGuard<'static, T, READERS, RETIRED> {
        match slot.with(ReaderSlot::cached) {
            UNCLAIMED => {}
            GONE => {
                self.late.fetch_add(1, Ordering::Relaxed);
                // SAFETY: the caller's promise.
                return unsafe { self.protect_any(source) };
            }
            word if self.word_at(word & !SYMMETRIC_TAG).is_some() => {
                // SAFETY: the caller's promise.
                return unsafe { self.protect_any(source) };
            }
            _ => panic!("a hazard ReaderSlot is caching another domain's word; a slot serves one domain"),
        }
        // `thread_local!` keys are constants, so two references to one key
        // need not share an address; the thread's value behind them does.
        let here = slot.with(|s| s as *const ReaderSlot<T>);
        let claimed = lease.try_with(|lease| {
            let paired = core::ptr::eq(lease.domain, self)
                && lease.slot.is_some_and(|marked| marked.with(|s| core::ptr::eq(s, here)));
            assert!(paired, "protect_local's lease must be this domain's lease_with(slot)");
            lease.reader
        });
        let reader = match claimed {
            Ok(reader) => reader,
            // The thread is exiting and its lease is gone or cannot be
            // made, so this read takes a slot of its own.
            Err(_torn_down) => {
                self.late.fetch_add(1, Ordering::Relaxed);
                // SAFETY: the caller's promise.
                return unsafe { self.protect_any(source) };
            }
        };
        let word = &self.published[reader].0;
        let asymmetric = protocol() == ASYMMETRIC;
        let tag = if asymmetric { 0 } else { SYMMETRIC_TAG };
        slot.with(|s| s.cached.set(word as *const AtomicPtr<T> as usize | tag));
        HazardGuard {
            domain: self,
            word,
            ptr: publish(word, source, asymmetric),
            own: None,
        }
    }

    /// [`Self::protect`] through a slot of the guard's own, claimed now
    /// and released when the guard drops, for a caller that holds no
    /// lease: a thread reading once, a table generic over its value, or
    /// a thread-local already torn down at thread exit.
    ///
    /// When every slot is held this yields and tries again rather than
    /// failing: a guard of this kind is held for one read, so a slot
    /// comes free as soon as one of those reads ends.
    ///
    /// # Safety
    ///
    /// `source` is a source of this domain, as the type's documentation says.
    pub unsafe fn protect_any<'d>(&'d self, source: &AtomicPtr<T>) -> HazardGuard<'d, T, READERS, RETIRED> {
        let reader = loop {
            match self.try_claim_reader() {
                Some(reader) => break reader,
                None => std::thread::yield_now(),
            }
        };
        let word = &self.published[reader].0;
        HazardGuard {
            domain: self,
            word,
            ptr: publish(word, source, protocol() == ASYMMETRIC),
            own: Some(reader),
        }
    }

    /// Pass `ptr` on to be freed once no reader holds it.
    ///
    /// The caller must have removed `ptr` from every source a reader
    /// can read before calling this. Retiring something still
    /// referenced is what the protocol above rules out.
    ///
    /// The unlink has to be `SeqCst`, and that requirement is at the
    /// call site rather than in this module, which is the reason it is
    /// spelled out here. In the symmetric protocol it is one of a
    /// Dekker pair's four operations, which all have to be in the one
    /// total order:
    ///
    ///   reader   store(published, p, SeqCst) then load(source, SeqCst)
    ///   writer   unlink(source, SeqCst)      then load(published, SeqCst)
    ///
    /// Three of those are in this module. The fourth is the caller's
    /// swap or compare-exchange, and an `AcqRel` there is not in the
    /// total order, which makes this legal:
    ///
    ///   writer   unlinks, not yet visible
    ///   writer   sweeps, reads the slot as empty
    ///   reader   publishes p
    ///   reader   re-reads the source, sees p still linked, so its
    ///            check passes
    ///   writer   frees p, and the reader follows it
    ///
    /// A use after free, caused without either side doing anything
    /// wrong locally. x86 hides it because a locked read-modify-write
    /// drains the store buffer; aarch64 does not. In the asymmetric
    /// protocol the sweep's process-wide barrier orders the unlink before
    /// the scan on its own, and the `SeqCst` unlink costs nothing more.
    ///
    /// # Safety
    ///
    /// `ptr` came from `Box::into_raw`, was unlinked with `SeqCst`,
    /// and is retired exactly once.
    pub unsafe fn retire(&self, ptr: *mut T) {
        if ptr.is_null() {
            return;
        }
        while !self.place(ptr) {
            let others_sweep = self.sweep_places();
            if self.place(ptr) {
                break;
            }
            if !others_sweep {
                // A reader holds the pointer in every place. This one is
                // never freed, and `spilled` counts it.
                self.spilled.fetch_add(1, Ordering::Relaxed);
                return;
            }
            // Another sweep may be about to empty a place.
            std::thread::yield_now();
        }
        self.sweep_places();
    }

    /// Puts `ptr` in a free place, if there is one.
    ///
    /// The exchange is `SeqCst`, so that of a sweep that finds `ptr`
    /// published and the reader that clears it and sweeps, one sees the
    /// other.
    fn place(&self, ptr: *mut T) -> bool {
        self.retired.iter().any(|place| {
            place
                .ptr
                .compare_exchange(core::ptr::null_mut(), ptr, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
        })
    }

    /// Frees every retired pointer that no reader has published. In the
    /// asymmetric protocol a sweep with anything retired first runs the
    /// process-wide barrier. When that fails, the sweep frees nothing, counts
    /// the failure and prints a notice.
    ///
    /// Several threads can sweep at once. A pointer that another sweep is
    /// examining is left to that sweep, which then looks at it once more.
    pub fn sweep(&self) {
        self.sweep_places();
    }

    /// [`Self::sweep`] for a reader whose source changed while it read.
    #[cold]
    #[inline(never)]
    fn sweep_after_a_read(&self) {
        self.sweep_places();
    }

    /// [`Self::sweep`], and whether another sweep had claimed a place that
    /// this one came by.
    fn sweep_places(&self) -> bool {
        loop {
            let pass = self.pass();
            if !pass.look_again {
                return pass.others_sweep;
            }
        }
    }

    /// Examines every retired pointer once.
    fn pass(&self) -> Pass {
        let mut pass = Pass { look_again: false, others_sweep: false };
        let mut claimed = [core::ptr::null_mut::<T>(); RETIRED];
        for (place, claimed) in self.retired.iter().zip(&mut claimed) {
            if place.ptr.load(Ordering::Acquire).is_null() {
                continue;
            }
            if !place.claim() {
                pass.others_sweep = true;
                continue;
            }
            *claimed = place.ptr.load(Ordering::Acquire);
            if claimed.is_null() {
                // The sweep that had the place before emptied it.
                pass.look_again |= place.unclaim();
            }
        }
        if claimed.iter().all(|ptr| ptr.is_null()) {
            return pass;
        }
        // The barrier comes after the loads above, because it orders the
        // unlink of each claimed pointer before the reads below.
        let ordered = order_unlinks();
        // Dropped after every place is given back, because a value's `Drop`
        // can come back to this domain, and it can panic.
        let mut unread: [Option<Box<T>>; RETIRED] = [const { None }; RETIRED];
        for ((place, ptr), unread) in self.retired.iter().zip(claimed).zip(&mut unread) {
            if ptr.is_null() {
                continue;
            }
            if ordered && !self.is_published(ptr) {
                // SAFETY: `retire`'s caller promised that this is a box that
                // was removed from its source and is retired once. This pass
                // has claimed its place, so no other sweep frees it. No
                // reader has it published, so by the argument in the module
                // header no reader follows it.
                *unread = Some(unsafe { Box::from_raw(ptr) });
                place.ptr.store(core::ptr::null_mut(), Ordering::Release);
            }
            pass.look_again |= place.unclaim();
        }
        drop(unread);
        pass
    }

    fn is_published(&self, ptr: *mut T) -> bool {
        self.published
            .iter()
            .any(|p| p.0.load(Ordering::SeqCst) == ptr)
    }

    /// Pointers this domain could not take and did not free. Non-zero
    /// means `RETIRED` is too small for the churn it is seeing.
    pub fn spilled(&self) -> u64 {
        self.spilled.load(Ordering::Relaxed)
    }

    /// Reads through [`Self::protect_local`] that found the thread's
    /// lease gone, at thread exit, and took a slot claimed for their
    /// guard alone.
    pub fn late_reads(&self) -> u64 {
        self.late.load(Ordering::Relaxed)
    }
}

impl<T, const READERS: usize, const RETIRED: usize> Default
    for HazardDomain<T, READERS, RETIRED>
{
    fn default() -> Self {
        Self::new()
    }
}

/// A pointer that stays published for as long as this guard lives.
pub struct HazardGuard<'d, T, const READERS: usize, const RETIRED: usize> {
    domain: &'d HazardDomain<T, READERS, RETIRED>,
    /// The word `ptr` is published in.
    word: &'d AtomicPtr<T>,
    ptr: *mut T,
    /// The slot claimed for this guard alone, released when it drops;
    /// `None` when the slot is a lease's.
    own: Option<usize>,
}

impl<T, const READERS: usize, const RETIRED: usize> HazardGuard<'_, T, READERS, RETIRED> {
    /// What the source held, or `None` when it held nothing.
    pub fn get(&self) -> Option<&T> {
        if self.ptr.is_null() {
            return None;
        }
        // SAFETY: the pointer was confirmed present in the source
        // after being published, so no sweep can have freed it and
        // none can free it while this guard keeps it published.
        Some(unsafe { &*self.ptr })
    }

    /// Drops the guard, and sweeps when `source`, which this guard read, no
    /// longer holds the same pointer. A pointer that was retired while this
    /// guard had it published was kept by the sweep of its retire, so this
    /// reader frees it. With a plain drop it waits for the domain's next
    /// sweep.
    ///
    /// The reader fence pairs the clear with that unlink and sweep: either
    /// the load sees the unlink, or the sweep saw the clear.
    #[inline]
    pub fn release_from(self, source: &AtomicPtr<T>) {
        let (domain, held) = (self.domain, self.ptr);
        drop(self);
        if held.is_null() {
            return;
        }
        reader_fence();
        if source.load(Ordering::SeqCst) != held {
            domain.sweep();
        }
    }
}

impl<T, const READERS: usize, const RETIRED: usize> Drop for HazardGuard<'_, T, READERS, RETIRED> {
    fn drop(&mut self) {
        match self.own {
            // SAFETY: `protect_any` claimed the slot for this guard alone.
            Some(reader) => unsafe { self.domain.release_reader(reader) },
            // This guard published nothing, and a later guard of the same
            // thread may use the word now.
            None if self.ptr.is_null() => {}
            // Release is enough: the clear is not one of the pair's
            // operations. A sweep that reads it null acquires every
            // access this reader made through the pointer, so the free
            // it then makes comes after them; one that reads the pointer
            // still published keeps it.
            None => self.word.store(core::ptr::null_mut(), Ordering::Release),
        }
    }
}

/// The pointer that one [`HazardDomain::with_local`] published in its
/// thread's cached word. Dropping it does what [`HazardGuard::release_from`]
/// does.
struct ThreadRead<'d, T, const READERS: usize, const RETIRED: usize> {
    domain: &'d HazardDomain<T, READERS, RETIRED>,
    word: &'d AtomicPtr<T>,
    /// Not null.
    ptr: *mut T,
    source: &'d AtomicPtr<T>,
    asymmetric: bool,
}

impl<T, const READERS: usize, const RETIRED: usize> Drop for ThreadRead<'_, T, READERS, RETIRED> {
    #[inline]
    fn drop(&mut self) {
        // The orderings are those of a guard's drop and of `reader_fence`.
        self.word.store(core::ptr::null_mut(), Ordering::Release);
        if self.asymmetric {
            compiler_fence(Ordering::SeqCst);
        } else {
            fence(Ordering::SeqCst);
        }
        if self.source.load(Ordering::SeqCst) != self.ptr {
            self.domain.sweep_after_a_read();
        }
    }
}

/// The guard of one [`HazardDomain::with_local`] that has no cached word to
/// use, and the source it read, from which it is released at the end.
struct Borrow<'d, T, const READERS: usize, const RETIRED: usize> {
    guard: Option<HazardGuard<'d, T, READERS, RETIRED>>,
    source: &'d AtomicPtr<T>,
}

impl<T, const READERS: usize, const RETIRED: usize> Drop for Borrow<'_, T, READERS, RETIRED> {
    #[inline]
    fn drop(&mut self) {
        if let Some(guard) = self.guard.take() {
            guard.release_from(self.source);
        }
    }
}

/// A reader slot one thread holds until this drops. Kept in a
/// thread-local by a thread that reads a domain repeatedly, so its slot
/// goes back when the thread exits.
pub struct ReaderLease<T: 'static, const READERS: usize, const RETIRED: usize> {
    domain: &'static HazardDomain<T, READERS, RETIRED>,
    reader: usize,
    /// The thread's [`ReaderSlot`] that may cache this lease's word,
    /// marked gone before the slot is released.
    slot: Option<&'static LocalKey<ReaderSlot<T>>>,
}

impl<T, const READERS: usize, const RETIRED: usize> ReaderLease<T, READERS, RETIRED> {
    /// The slot, for [`HazardDomain::protect`].
    pub fn reader(&self) -> usize {
        self.reader
    }
}

impl<T, const READERS: usize, const RETIRED: usize> Drop for ReaderLease<T, READERS, RETIRED> {
    fn drop(&mut self) {
        if let Some(slot) = self.slot {
            // A constant-initialized thread-local with no destructor stays
            // referenced while the thread's destructors run; one that is
            // not referenced cannot be read by a later read on this thread
            // either, so the slot is released in both cases.
            let _unreachable = slot.try_with(|s| s.cached.set(GONE));
        }
        // SAFETY: the lease claimed the slot, and whoever made a guard with
        // it promised that the guard drops first.
        unsafe { self.domain.release_reader(self.reader) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    type Domain = HazardDomain<u64, 8, 16>;

    /// The reads of a domain, for the sources in these tests. Each one holds
    /// null or a box, a box leaves it only to go to `retire`, and no guard is
    /// kept in a thread-local or on a slot that another guard uses.
    impl<T, const READERS: usize, const RETIRED: usize> HazardDomain<T, READERS, RETIRED> {
        fn read(&self, source: &AtomicPtr<T>) -> HazardGuard<'_, T, READERS, RETIRED> {
            // SAFETY: as written above.
            unsafe { self.protect_any(source) }
        }

        fn read_as(
            &self,
            reader: usize,
            source: &AtomicPtr<T>,
        ) -> HazardGuard<'_, T, READERS, RETIRED> {
            // SAFETY: as written above.
            unsafe { self.protect(reader, source) }
        }

        fn read_local(
            &'static self,
            slot: &'static LocalKey<ReaderSlot<T>>,
            lease: &'static LocalKey<ReaderLease<T, READERS, RETIRED>>,
            source: &AtomicPtr<T>,
        ) -> HazardGuard<'static, T, READERS, RETIRED> {
            // SAFETY: as written above.
            unsafe { self.protect_local(slot, lease, source) }
        }

        fn read_with<R>(
            &'static self,
            slot: &'static LocalKey<ReaderSlot<T>>,
            lease: &'static LocalKey<ReaderLease<T, READERS, RETIRED>>,
            source: &AtomicPtr<T>,
            f: impl FnOnce(Option<&T>) -> R,
        ) -> R {
            // SAFETY: as written above.
            unsafe { self.with_local(slot, lease, source, f) }
        }

        fn give_back(&self, reader: usize) {
            // SAFETY: the tests give back what they claimed, without a guard.
            unsafe { self.release_reader(reader) }
        }

        /// How many places have a pointer.
        fn waiting(&self) -> usize {
            self.retired.iter().filter(|place| !place.ptr.load(Ordering::Acquire).is_null()).count()
        }
    }

    #[test]
    fn the_protocol_is_asymmetric_where_the_host_has_a_process_barrier() {
        let expected = cfg!(all(
            not(miri),
            any(
                windows,
                target_os = "freebsd",
                all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))
            )
        ));
        assert_eq!(asymmetric(), expected);
    }

    /// A value that a freed box no longer has.
    struct Whole(AtomicU64);

    impl Whole {
        const MARK: u64 = 0x5748_4F4C_455F_4F4B;

        fn boxed() -> *mut Self {
            Box::into_raw(Box::new(Self(AtomicU64::new(Self::MARK))))
        }

        fn assert_whole(&self) {
            assert_eq!(self.0.load(Ordering::Relaxed), Self::MARK, "a reader's value was freed");
        }
    }

    impl Drop for Whole {
        fn drop(&mut self) {
            assert_eq!(self.0.swap(0, Ordering::Relaxed), Self::MARK, "a value was freed twice");
        }
    }

    /// Two writers replace two sources and sweep at the same time, so one
    /// writer's sweep meets what the other retires and frees.
    #[test]
    fn two_writers_that_sweep_at_once_free_nothing_a_reader_holds() {
        let rounds = if cfg!(miri) { 25 } else { 40_000 };
        let domain: HazardDomain<Whole, 4, 4> = HazardDomain::new();
        let sources = [AtomicPtr::new(Whole::boxed()), AtomicPtr::new(Whole::boxed())];
        let writing = AtomicU64::new(2);
        std::thread::scope(|scope| {
            for source in &sources {
                let (domain, writing) = (&domain, &writing);
                scope.spawn(move || {
                    for _ in 0..rounds {
                        let replaced = source.swap(Whole::boxed(), Ordering::SeqCst);
                        // SAFETY: the swap removed it from its only source,
                        // and it is retired once.
                        unsafe { domain.retire(replaced) };
                    }
                    writing.fetch_sub(1, Ordering::Release);
                });
            }
            for _ in 0..2 {
                let (domain, writing, sources) = (&domain, &writing, &sources);
                scope.spawn(move || {
                    while writing.load(Ordering::Acquire) > 0 {
                        for source in sources {
                            let guard = domain.read(source);
                            let value = guard.get().expect("a source is never empty");
                            value.assert_whole();
                            std::hint::spin_loop();
                            value.assert_whole();
                        }
                    }
                });
            }
        });
        for source in &sources {
            // SAFETY: the threads have ended, so nothing else uses it.
            unsafe { domain.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        }
        domain.sweep();
        assert_eq!(domain.spilled(), 0, "two readers hold at most two of the four places");
    }

    #[test]
    fn a_retire_under_the_asymmetric_protocol_runs_the_barrier() {
        let domain = Domain::new();
        let source = AtomicPtr::new(Box::into_raw(Box::new(3u64)));
        let before = barriers_run();
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { domain.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        if asymmetric() {
            assert!(barriers_run() > before, "a sweep with something retired runs the barrier");
            assert_eq!(barrier_failures(), 0);
        } else {
            assert_eq!(barriers_run(), before, "the symmetric protocol runs none");
        }
        assert_eq!(domain.spilled(), 0);
    }

    #[test]
    fn a_guard_reads_what_the_source_holds() {
        let domain = Domain::new();
        let reader = domain.claim_reader();
        let source = AtomicPtr::new(Box::into_raw(Box::new(7u64)));
        let guard = domain.read_as(reader, &source);
        assert_eq!(guard.get().copied(), Some(7));
        drop(guard);
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { domain.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
    }

    #[test]
    fn an_empty_source_reads_as_nothing() {
        let domain = Domain::new();
        let reader = domain.claim_reader();
        let source: AtomicPtr<u64> = AtomicPtr::new(core::ptr::null_mut());
        let guard = domain.read_as(reader, &source);
        assert!(guard.get().is_none());
    }

    #[test]
    fn a_retired_pointer_is_held_while_a_reader_publishes_it() {
        let domain = Domain::new();
        let reader = domain.claim_reader();
        let source = AtomicPtr::new(Box::into_raw(Box::new(11u64)));
        let guard = domain.read_as(reader, &source);
        let removed = source.swap(core::ptr::null_mut(), Ordering::SeqCst);
        // SAFETY: removed from the source above, retired once.
        unsafe { domain.retire(removed) };
        // The sweep inside retire must have skipped it, so the guard
        // still reads it. Freeing here is exactly the defect the
        // module prevents, and reading a freed value would be
        // undefined rather than merely wrong, so this asserts the
        // value is intact.
        assert_eq!(guard.get().copied(), Some(11));
        drop(guard);
        domain.sweep();
        assert_eq!(domain.spilled(), 0, "the retire array had room");
    }

    #[test]
    fn replacing_under_readers_frees_every_generation() {
        // Each round retires the previous pointer while readers are
        // following the slot, so a sweep that freed too early would
        // give a reader a dangling pointer and one that never freed
        // would spill.
        let domain: Arc<HazardDomain<u64, 8, 16>> = Arc::new(HazardDomain::new());
        let source = Arc::new(AtomicPtr::new(Box::into_raw(Box::new(0u64))));
        let stop = Arc::new(AtomicBool::new(false));

        let mut readers = Vec::new();
        for _ in 0..4 {
            let domain = Arc::clone(&domain);
            let source = Arc::clone(&source);
            let stop = Arc::clone(&stop);
            readers.push(std::thread::spawn(move || {
                let slot = domain.claim_reader();
                let mut seen = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let guard = domain.read_as(slot, &source);
                    if let Some(v) = guard.get() {
                        // Reading it at all is the test: a freed
                        // generation would be undefined here.
                        seen = seen.wrapping_add(*v);
                    }
                }
                seen
            }));
        }

        for round in 1..=200u64 {
            let fresh = Box::into_raw(Box::new(round));
            // SeqCst, because a test that unlinks more weakly than the
            // contract requires is not exercising the contract.
            let previous = source.swap(fresh, Ordering::SeqCst);
            // SAFETY: swapped out of the source above, retired once.
            unsafe { domain.retire(previous) };
        }
        stop.store(true, Ordering::Relaxed);
        for r in readers {
            r.join().expect("reader thread panicked");
        }

        let last = source.swap(core::ptr::null_mut(), Ordering::SeqCst);
        // SAFETY: swapped out above, retired once.
        unsafe { domain.retire(last) };
        domain.sweep();
        assert_eq!(
            domain.spilled(),
            0,
            "16 retire slots served 4 readers over 200 replacements"
        );
    }

    #[test]
    fn a_domain_refuses_more_readers_than_it_is_sized_for() {
        let domain: HazardDomain<u64, 2, 4> = HazardDomain::new();
        assert_eq!(domain.claim_reader(), 0);
        assert_eq!(domain.claim_reader(), 1);
        let over = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            domain.claim_reader();
        }));
        assert!(over.is_err(), "a third reader must not get a silent slot");
    }

    #[test]
    fn a_released_slot_is_claimed_again() {
        let domain: HazardDomain<u64, 2, 4> = HazardDomain::new();
        let first = domain.claim_reader();
        let second = domain.claim_reader();
        domain.give_back(first);
        assert_eq!(domain.claim_reader(), first);
        domain.give_back(second);
        assert_eq!(domain.claim_reader(), second);
    }

    #[test]
    fn a_guard_with_a_slot_of_its_own_hands_it_back() {
        // One reader slot, so a guard that kept its slot would make the
        // second call panic.
        let domain: HazardDomain<u64, 1, 4> = HazardDomain::new();
        let source = AtomicPtr::new(Box::into_raw(Box::new(5u64)));
        for _ in 0..3 {
            let guard = domain.read(&source);
            assert_eq!(guard.get().copied(), Some(5));
        }
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { domain.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        domain.sweep();
        assert_eq!(domain.spilled(), 0);
    }

    #[test]
    fn a_lease_hands_its_slot_back_when_its_thread_exits() {
        static DOMAIN: HazardDomain<u64, 1, 4> = HazardDomain::new();
        thread_local! {
            static LEASE: ReaderLease<u64, 1, 4> = DOMAIN.lease();
        }
        let source = Arc::new(AtomicPtr::new(Box::into_raw(Box::new(9u64))));
        for _ in 0..3 {
            let source = Arc::clone(&source);
            // Each thread takes the domain's only slot through its lease,
            // so a lease that did not release it at thread exit would
            // panic the second thread's claim.
            std::thread::spawn(move || {
                let seen = LEASE.with(|lease| {
                    DOMAIN.read_as(lease.reader(), &source).get().copied()
                });
                assert_eq!(seen, Some(9));
            })
            .join()
            .expect("a reader thread panicked");
        }
        let held = DOMAIN.claim_reader();
        DOMAIN.give_back(held);
        // SAFETY: nothing else uses this pointer in this test.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        DOMAIN.sweep();
    }

    #[test]
    fn local_reads_hold_one_lease_and_hand_it_back_at_thread_exit() {
        static DOMAIN: HazardDomain<u64, 2, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<u64> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<u64, 2, 4> = DOMAIN.lease_with(&SLOT);
        }
        let source = AtomicPtr::new(Box::into_raw(Box::new(13u64)));
        for _ in 0..2 {
            // Joined explicitly: the join waits for the thread to exit,
            // thread-local destructors included, where the scope's own
            // wait ends when the closure returns, before the lease drops.
            std::thread::scope(|s| {
                s.spawn(|| {
                    for _ in 0..3 {
                        let guard = DOMAIN.read_local(&SLOT, &LEASE, &source);
                        assert_eq!(guard.get().copied(), Some(13));
                    }
                    let cached = SLOT.with(ReaderSlot::cached);
                    assert!(DOMAIN.word_at(cached & !SYMMETRIC_TAG).is_some(), "the first read cached its word");
                    assert_eq!(cached & SYMMETRIC_TAG == 0, asymmetric());
                    // The three reads held one of the two slots between
                    // them, through the lease, so exactly one is free.
                    let other = DOMAIN.claim_reader();
                    assert!(DOMAIN.try_claim_reader().is_none());
                    DOMAIN.give_back(other);
                })
                .join()
                .expect("a reader thread panicked");
            });
        }
        assert_eq!(DOMAIN.late_reads(), 0, "every read went through a lease");
        // Each thread's lease went back when the thread exited, so both
        // slots are free.
        let first = DOMAIN.claim_reader();
        let second = DOMAIN.claim_reader();
        DOMAIN.give_back(first);
        DOMAIN.give_back(second);
        // SAFETY: nothing else uses this pointer in this test.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        DOMAIN.sweep();
        assert_eq!(DOMAIN.spilled(), 0);
    }

    /// Three guards of one thread at once, dropped in the order they were
    /// made. Each keeps its own value from being freed.
    #[test]
    fn every_guard_of_a_thread_protects_its_own_value() {
        static DOMAIN: HazardDomain<Whole, 3, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<Whole> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<Whole, 3, 4> = DOMAIN.lease_with(&SLOT);
        }
        let sources: [AtomicPtr<Whole>; 3] = core::array::from_fn(|_| AtomicPtr::new(Whole::boxed()));
        let guards = sources.each_ref().map(|source| DOMAIN.read_local(&SLOT, &LEASE, source));
        for source in &sources {
            // SAFETY: the swap unlinks it with SeqCst, and it is retired once.
            unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        }
        for (dropped, guard) in guards.into_iter().enumerate() {
            guard.get().expect("the source had a value").assert_whole();
            assert_eq!(DOMAIN.waiting(), 3 - dropped, "a value goes when its guard has gone");
            drop(guard);
            DOMAIN.sweep();
        }
        assert_eq!(DOMAIN.waiting(), 0);
        assert_eq!(DOMAIN.late_reads(), 0);
    }

    /// The guard of an empty source has nothing published, so its drop
    /// leaves the word to the guard that uses it now.
    #[test]
    fn the_guard_of_an_empty_source_leaves_the_word_alone() {
        static DOMAIN: HazardDomain<Whole, 1, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<Whole> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<Whole, 1, 4> = DOMAIN.lease_with(&SLOT);
        }
        let empty = AtomicPtr::new(core::ptr::null_mut());
        let source = AtomicPtr::new(Whole::boxed());
        let nothing = DOMAIN.read_local(&SLOT, &LEASE, &empty);
        let guard = DOMAIN.read_local(&SLOT, &LEASE, &source);
        assert!(nothing.get().is_none());
        drop(nothing);
        // SAFETY: the swap unlinks it with SeqCst, and it is retired once.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        guard.get().expect("the source had a value").assert_whole();
        drop(guard);
        DOMAIN.sweep();
        assert_eq!(DOMAIN.waiting(), 0);
    }

    #[test]
    fn a_pointer_unlinked_during_a_borrow_is_freed_when_the_borrow_ends() {
        static DOMAIN: HazardDomain<u64, 2, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<u64> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<u64, 2, 4> = DOMAIN.lease_with(&SLOT);
        }
        let source = AtomicPtr::new(Box::into_raw(Box::new(17u64)));
        let seen = DOMAIN.read_with(&SLOT, &LEASE, &source, |held| {
            // SAFETY: the swap unlinks it with SeqCst, and it is retired once.
            unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
            assert_eq!(DOMAIN.waiting(), 1, "the retire keeps what this thread has published");
            held.copied()
        });
        assert_eq!(seen, Some(17), "the value stays readable after its unlink");
        assert_eq!(DOMAIN.waiting(), 0, "the end of the borrow freed it");
        assert_eq!(DOMAIN.spilled(), 0);
    }

    /// A value whose drop retires another value, and sweeps, in the same
    /// domain.
    #[test]
    fn a_drop_can_come_back_to_the_domain() {
        static DOMAIN: HazardDomain<Chain, 1, 1> = HazardDomain::new();
        static DROPPED: AtomicU64 = AtomicU64::new(0);
        struct Chain(u64);
        impl Drop for Chain {
            fn drop(&mut self) {
                DROPPED.fetch_add(1, Ordering::Relaxed);
                if self.0 > 0 {
                    // SAFETY: a new box that was in no source.
                    unsafe { DOMAIN.retire(Box::into_raw(Box::new(Chain(self.0 - 1)))) };
                }
            }
        }
        // SAFETY: a new box that was in no source.
        unsafe { DOMAIN.retire(Box::into_raw(Box::new(Chain(5)))) };
        assert_eq!(DROPPED.load(Ordering::Relaxed), 6);
        assert_eq!(DOMAIN.waiting(), 0);
        assert_eq!(DOMAIN.spilled(), 0);
    }

    #[test]
    fn a_read_after_the_lease_has_gone_takes_a_slot_of_its_own() {
        static DOMAIN: HazardDomain<u64, 1, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<u64> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<u64, 1, 4> = DOMAIN.lease_with(&SLOT);
        }
        let source = AtomicPtr::new(Box::into_raw(Box::new(17u64)));
        std::thread::scope(|s| {
            s.spawn(|| {
                // A lease dropped here acts as the thread-local's own lease
                // at thread exit: it marks the slot gone and releases its
                // reader.
                drop(DOMAIN.lease_with(&SLOT));
                assert_eq!(SLOT.with(ReaderSlot::cached), GONE);
                // The domain's one reader is free, and each read takes it
                // for its guard alone and releases it.
                for _ in 0..2 {
                    let guard = DOMAIN.read_local(&SLOT, &LEASE, &source);
                    assert_eq!(guard.get().copied(), Some(17));
                }
                let held = DOMAIN.claim_reader();
                DOMAIN.give_back(held);
                assert_eq!(SLOT.with(ReaderSlot::cached), GONE);
            });
        });
        assert_eq!(DOMAIN.late_reads(), 2, "each read after the lease had gone is counted");
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        DOMAIN.sweep();
    }

    #[test]
    fn a_lease_that_marks_another_slot_is_refused() {
        static DOMAIN: HazardDomain<u64, 2, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<u64> = const { ReaderSlot::new() };
            static OTHER: ReaderSlot<u64> = const { ReaderSlot::new() };
            static LEASE: ReaderLease<u64, 2, 4> = DOMAIN.lease_with(&OTHER);
        }
        let source = AtomicPtr::new(Box::into_raw(Box::new(19u64)));
        let refused = std::thread::scope(|s| {
            s.spawn(|| DOMAIN.read_local(&SLOT, &LEASE, &source).get().copied())
                .join()
        });
        assert!(refused.is_err(), "a lease that would not mark the slot gone must not be cached in it");
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        DOMAIN.sweep();
    }

    #[test]
    fn a_slot_serves_one_domain() {
        static FIRST: HazardDomain<u64, 2, 4> = HazardDomain::new();
        static SECOND: HazardDomain<u64, 2, 4> = HazardDomain::new();
        thread_local! {
            static SLOT: ReaderSlot<u64> = const { ReaderSlot::new() };
            static FIRST_LEASE: ReaderLease<u64, 2, 4> = FIRST.lease_with(&SLOT);
            static SECOND_LEASE: ReaderLease<u64, 2, 4> = SECOND.lease_with(&SLOT);
        }
        let source = AtomicPtr::new(Box::into_raw(Box::new(23u64)));
        let shared = std::thread::scope(|s| {
            s.spawn(|| {
                let first = FIRST.read_local(&SLOT, &FIRST_LEASE, &source).get().copied();
                assert_eq!(first, Some(23));
                SECOND.read_local(&SLOT, &SECOND_LEASE, &source).get().copied()
            })
            .join()
        });
        assert!(shared.is_err(), "a slot caching the first domain's word must not serve the second");
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { FIRST.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        FIRST.sweep();
    }

    #[test]
    fn a_reader_that_lets_go_after_an_unlink_frees_what_it_held() {
        static DOMAIN: HazardDomain<Arc<()>, 2, 4> = HazardDomain::new();
        let watch = Arc::new(());
        let source = AtomicPtr::new(Box::into_raw(Box::new(Arc::clone(&watch))));
        let reader = DOMAIN.read(&source);
        assert!(reader.get().is_some(), "the reader holds the pointer published");
        // SAFETY: swapped out of the only source a reader reads, and
        // retired once.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        assert_eq!(Arc::strong_count(&watch), 2, "the unlink's sweep found it published and kept it");
        reader.release_from(&source);
        assert_eq!(
            Arc::strong_count(&watch),
            1,
            "the reader was its last holder, so it went as the reader let go"
        );
    }

    #[test]
    fn a_reader_that_lets_go_of_a_pointer_still_linked_frees_nothing() {
        static DOMAIN: HazardDomain<Arc<()>, 2, 4> = HazardDomain::new();
        let watch = Arc::new(());
        let source = AtomicPtr::new(Box::into_raw(Box::new(Arc::clone(&watch))));
        DOMAIN.read(&source).release_from(&source);
        assert_eq!(Arc::strong_count(&watch), 2, "a pointer still in its source is not retired");
        // SAFETY: nothing else gets to this pointer in this test.
        unsafe { DOMAIN.retire(source.swap(core::ptr::null_mut(), Ordering::SeqCst)) };
        DOMAIN.sweep();
        assert_eq!(Arc::strong_count(&watch), 1);
    }
}
