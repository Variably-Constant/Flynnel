//! 4-state core latch + `Latch` trait with self-invalidation discipline.
//!
//! Direct adaptation of rayon-core 1.13's `latch.rs` shape, reshaped
//! for Flynnel. The state machine and the `Latch::set(*const Self)`
//! contract are borrowed verbatim because the design has been
//! battle-hardened in rayon across a decade of edge cases.
//!
//! ## State machine
//!
//! ```text
//!   UNSET ----get_sleepy()---> SLEEPY ----fall_asleep()---> SLEEPING
//!     |                          |                              |
//!     |                          |                              |
//!     v                          v                              v
//!    SET (Latch::set called; publisher observed prior state)
//! ```
//!
//! Transitions are all CAS with SeqCst on success, Relaxed on failure.
//! `Latch::set` is a `swap(SET, AcqRel)` that returns the prior state;
//! the publisher uses the return value to check whether to wake a
//! parked worker (only needed when prior was `SLEEPING`).
//!
//! ## The self-invalidation contract
//!
//! `Latch::set` takes `*const Self` rather than `&self` because the
//! publishing CAS may wake a thread that immediately deallocates the
//! latch (e.g., when a `StackJob` finishes and its parent frame
//! returns). Implementations must read every field they need before
//! the publishing store; `SpinLatch::set` does this by copying
//! `target_worker_index` to a local first, and `CountLatch` /
//! `LockLatch` follow the same discipline.
//!

use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Latch not set; owning thread is awake.
const UNSET: u8 = 0;
/// Latch not set; owning thread is preparing to sleep but has not
/// committed yet. The publisher can still observe this state and
/// abort the park.
const SLEEPY: u8 = 1;
/// Latch not set; owning thread is parked on a condvar elsewhere
/// (the latch only owns the lifecycle marker). The publisher must
/// wake the parked thread after setting.
const SLEEPING: u8 = 2;
/// Latch is set. Terminal state.
const SET: u8 = 3;

/// One-time signaling primitive. Starts at [`UNSET`]; transitions
/// monotonically to [`SET`].
///
/// See module-level docs for the state machine and the
/// `set(*const Self)` self-invalidation contract.
#[derive(Debug)]
pub struct CoreLatch {
    state: AtomicU8,
}

impl Default for CoreLatch {
    fn default() -> Self {
        Self::new()
    }
}

impl CoreLatch {
    /// Construct a fresh latch in the `UNSET` state.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: AtomicU8::new(UNSET),
        }
    }

    /// The address of the state byte, for a monitor wait to watch the
    /// cache line it is in. Every store that sets this latch, or
    /// moves it through the sleepy handshake, lands on that line.
    #[inline]
    pub(crate) fn line(&self) -> *const u8 {
        (&raw const self.state).cast::<u8>()
    }

    /// First phase of the sleep handshake. The owning thread calls
    /// this to declare intent to park. Returns `true` if the
    /// transition `UNSET -> SLEEPY` succeeded and the caller may
    /// proceed to [`Self::fall_asleep`]; returns `false` if the latch
    /// was already set in the meantime (caller should not park).
    #[inline]
    pub fn get_sleepy(&self) -> bool {
        self.state
            .compare_exchange(UNSET, SLEEPY, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    }

    /// Second phase of the sleep handshake. The owning thread calls
    /// this immediately before parking on its condvar. Returns `true`
    /// if the transition `SLEEPY -> SLEEPING` succeeded (caller may
    /// park); returns `false` if the latch was set after
    /// `get_sleepy` (caller must not park).
    #[inline]
    pub fn fall_asleep(&self) -> bool {
        self.state
            .compare_exchange(SLEEPY, SLEEPING, Ordering::SeqCst, Ordering::Relaxed)
            .is_ok()
    }

    /// Called by the owning thread after a wakeup that did not
    /// observe `SET` (e.g., a spurious condvar wake or the JEC-
    /// observed-injected-job path). Reverts `SLEEPING -> UNSET` so
    /// the thread can re-enter the work-search loop. No-op if the
    /// latch is already `SET`.
    #[inline]
    pub fn wake_up(&self) {
        if !self.is_set() {
            let _ = self.state.compare_exchange(
                SLEEPING,
                UNSET,
                Ordering::SeqCst,
                Ordering::Relaxed,
            );
        }
    }

    /// Test whether the latch has been set. Acquire-ordered so any
    /// effects published before [`Latch::set`] are visible.
    #[inline]
    pub fn is_set(&self) -> bool {
        self.state.load(Ordering::Acquire) == SET
    }

    /// Direct setter used by [`Latch::set`] impls. Returns `true` if
    /// the previous state was `SLEEPING` (publisher must wake the
    /// parked thread); `false` otherwise.
    ///
    /// # Safety
    ///
    /// Caller must ensure `this` points to a valid `CoreLatch` for
    /// the duration of the swap. After the swap returns, callers
    /// must not touch any field of `*this` except those captured by
    /// value before this call: a parked thread may wake and
    /// deallocate the latch as soon as it observes `SET`.
    #[inline]
    pub(crate) unsafe fn set(this: *const Self) -> bool {
        // SAFETY: the `# Safety` clause on this function shifts
        // the validity-of-`this` precondition onto the caller;
        // here we may deref it once for the publishing atomic
        // swap. We must not touch `*this` after the swap because
        // a parked thread observing SLEEPING -> SET is free to
        // deallocate the latch.
        let old = unsafe { (*this).state.swap(SET, Ordering::AcqRel) };
        old == SLEEPING
    }
}

/// Latches share the contract that exactly one [`Latch::set`] call
/// transitions the latch from "not set" to "set", at which point
/// every [`CoreLatch::is_set`] returns `true` (with happens-before
/// ordering of all effects sequenced before the set).
///
/// `set` takes `*const Self` rather than `&self` to allow the
/// pointed-to memory to become invalidated during the call (a
/// parked thread may wake and free the latch). See the module
/// docs for the discipline this imposes on implementations.
pub trait Latch {
    /// Set the latch. Implementations must read every field of
    /// `*this` they need before the publishing store; after that
    /// store, `*this` may be invalidated.
    ///
    /// # Safety
    ///
    /// The caller asserts that `this` points to a valid `Self`
    /// upon entry and that no other code path will invalidate it
    /// during this call except for actions triggered by `set`
    /// itself (i.e., a parked thread waking and deallocating).
    unsafe fn set(this: *const Self);
}

impl Latch for CoreLatch {
    #[inline]
    unsafe fn set(this: *const Self) {
        // Discard the "was sleeping" bit because plain CoreLatch has
        // no integrated wakeup mechanism. Wrappers (SpinLatch /
        // CountLatch / LockLatch) override `Latch::set` to wake
        // their associated worker.
        //
        // SAFETY: the trait method's `# Safety` clause forwards
        // the validity-of-`this` precondition to the caller;
        // inner `CoreLatch::set` honors the same contract.
        // @hook-allow:no-let-underscore
        let _ = unsafe { CoreLatch::set(this) };
    }
}

/// Wake-capable latch wrapper: holds a `CoreLatch` plus an
/// `Arc<Parker>` for the worker that is waiting on this latch. When
/// `Latch::set` fires and the prior state was `SLEEPING`, the
/// publisher unparks the parker, releasing the parked worker.
///
/// This is the missing piece that lets the join wait loop in
/// `arena::join_in_worker` actually sleep on the latch instead of
/// hot-spinning on `yield_now()`. Without a wake-capable latch, the
/// wait-loop worker burns CPU continuously while the thief executes
/// its stolen right-half, starving productive CPU from peers and
/// the main thread.
///
/// Lifetime + invalidation: per the `Latch::set` `# Safety` clause,
/// `set` reads every field before the publishing CoreLatch store so
/// the latch may be deallocated by the awakened thread the moment
/// `is_set` returns true. The `parker.clone()` bumps the parker's
/// Arc refcount via a heap-allocated control block whose lifetime
/// is independent of the latch's stack frame.
pub struct SpinLatch {
    /// State machine underlying this wake-capable wrapper. Exposed
    /// so callers can route the existing `Latch::set` /
    /// `is_set` API through the inner core without duplicating
    /// every method.
    pub core: CoreLatch,
    /// Parker for the worker that is sleeping (or is about to
    /// sleep) on this latch. `Latch::set` clones this Arc before
    /// the publishing CoreLatch store so the parker remains valid
    /// even after the awakened worker deallocates the latch's
    /// stack frame.
    pub parker: std::sync::Arc<crate::sched::sleep::Parker>,
}

impl SpinLatch {
    /// Construct a fresh wake-capable latch attached to `parker`.
    #[inline]
    pub fn new(parker: std::sync::Arc<crate::sched::sleep::Parker>) -> Self {
        Self {
            core: CoreLatch::new(),
            parker,
        }
    }

    /// Forwarded test for is_set on the underlying CoreLatch.
    #[inline]
    pub fn is_set(&self) -> bool {
        self.core.is_set()
    }

    /// Forwarded sleep handshake: first transition (`UNSET ->
    /// SLEEPY`).
    #[inline]
    pub fn get_sleepy(&self) -> bool {
        self.core.get_sleepy()
    }

    /// Forwarded sleep handshake: second transition (`SLEEPY ->
    /// SLEEPING`).
    #[inline]
    pub fn fall_asleep(&self) -> bool {
        self.core.fall_asleep()
    }

    /// Forwarded post-wake reset (`SLEEPING -> UNSET`).
    #[inline]
    pub fn wake_up(&self) {
        self.core.wake_up();
    }
}

impl Latch for SpinLatch {
    #[inline]
    unsafe fn set(this: *const Self) {
        // SAFETY: read the parker Arc before the publishing
        // CoreLatch::set store. The parker Arc is in a heap-
        // allocated control block whose lifetime is independent
        // of the latch's owning stack frame, so the cloned Arc
        // remains valid even after the parked worker observes
        // `SET` and deallocates `*this`.
        let parker = unsafe { (*this).parker.clone() };
        // SAFETY: trait method's `# Safety` clause forwards the
        // validity-of-`this` precondition; inner CoreLatch::set
        // honors the publish-then-invalidate contract.
        let was_sleeping = unsafe { CoreLatch::set(&(*this).core) };
        if was_sleeping {
            // Worker was parked on its Parker waiting for this
            // latch; wake it so the wait loop's predicate observes
            // `is_set == true` and returns from the join.
            parker.unpark();
        }
    }
}

/// The latch of a join's right half: the [`CoreLatch`] states and the
/// address of the forking worker's join parker in one word, so the thief
/// that sets it can wake that worker when it parked to wait.
///
/// A [`crate::sched::sleep::Parker`] is 64-byte aligned, so its address
/// leaves the low two bits free for the state. The latch is one pointer
/// wide, and a set is one swap, as a [`CoreLatch`]'s is.
///
/// The parker is referenced by address, not by `Arc`. It is the waiting
/// worker's own and is in that worker's context for the worker's
/// whole life, which outlasts every join the worker is inside.
pub struct JoinLatch {
    /// The parker's address with the latch state in the low two bits.
    word: AtomicUsize,
}

/// The bits of [`JoinLatch`]'s word that hold the state.
const STATE_BITS: usize = 0b11;

impl JoinLatch {
    /// A fresh latch whose set wakes `parker` when its owner parked on it.
    /// `parker` must outlive every set of this latch.
    #[inline]
    pub fn new(parker: &crate::sched::sleep::Parker) -> Self {
        let address = core::ptr::from_ref(parker) as usize;
        debug_assert_eq!(address & STATE_BITS, 0, "a Parker is 64-byte aligned");
        Self {
            word: AtomicUsize::new(address | usize::from(UNSET)),
        }
    }

    /// The parker's address, which no transition changes.
    #[inline]
    fn address(&self) -> usize {
        self.word.load(Ordering::Relaxed) & !STATE_BITS
    }

    /// Moves the state from `from` to `to`, as [`CoreLatch`]'s handshake
    /// transitions do.
    #[inline]
    fn transition(&self, from: u8, to: u8) -> bool {
        let address = self.address();
        self.word
            .compare_exchange(
                address | usize::from(from),
                address | usize::from(to),
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    /// Whether the latch has been set, Acquire-ordered as
    /// [`CoreLatch::is_set`] is.
    #[inline]
    pub fn is_set(&self) -> bool {
        self.word.load(Ordering::Acquire) & STATE_BITS == usize::from(SET)
    }

    /// First phase of the sleep handshake, as [`CoreLatch::get_sleepy`].
    #[inline]
    pub fn get_sleepy(&self) -> bool {
        self.transition(UNSET, SLEEPY)
    }

    /// Second phase of the sleep handshake, as [`CoreLatch::fall_asleep`].
    #[inline]
    pub fn fall_asleep(&self) -> bool {
        self.transition(SLEEPY, SLEEPING)
    }

    /// Reverts a wake that did not observe the set, as
    /// [`CoreLatch::wake_up`].
    #[inline]
    pub fn wake_up(&self) {
        if !self.is_set() {
            self.transition(SLEEPING, UNSET);
        }
    }

    /// The parker this latch wakes.
    #[inline]
    pub fn parker(&self) -> &crate::sched::sleep::Parker {
        // SAFETY: the constructor's contract keeps the parker alive for
        // as long as the latch is in use, and no transition changes the
        // address bits.
        unsafe { &*(self.address() as *const crate::sched::sleep::Parker) }
    }
}

impl Latch for JoinLatch {
    #[inline]
    unsafe fn set(this: *const Self) {
        // SAFETY: the trait method's `# Safety` clause forwards the
        // validity-of-`this` precondition. The address is read before the
        // publishing swap and nothing of `*this` is touched after it.
        let address = unsafe { (*this).address() };
        // SAFETY: as above.
        let old = unsafe {
            (*this)
                .word
                .swap(address | usize::from(SET), Ordering::AcqRel)
        };
        if old & STATE_BITS == usize::from(SLEEPING) {
            // SAFETY: the parker outlives the latch.
            unsafe { &*(address as *const crate::sched::sleep::Parker) }.unpark();
        }
    }
}

/// N-participant wake-capable latch. The inner `CoreLatch` only
/// transitions to `SET` when a counter gets to zero; each
/// `Latch::set` call decrements the counter. The publisher whose
/// decrement gets to zero (and only that publisher) is responsible
/// for unparking the parked waiter.
///
/// Designed for the SIMC `cooperative_join_n` cooperative-vector
/// dispatch: N participating workers each call `Latch::set` when
/// they complete their slice; the owner that submitted the
/// cooperative dispatch is the parked waiter. Without an integrated
/// count, callers would track the N-completion gate manually with
/// an external AtomicUsize and a separate condvar pair, which the
/// existing cooperative.rs path does. This struct centralizes the
/// pattern so the existing sites can adopt it.
///
/// Lifetime + invalidation: the parker Arc is cloned before the
/// CoreLatch publishing store on the final decrement, same
/// discipline as SpinLatch.
pub struct CountLatch {
    /// Outstanding count of `Latch::set` calls remaining before
    /// the inner CoreLatch transitions to SET. Decremented by each
    /// publisher; the decrementer that observes the new value 0
    /// performs the CoreLatch swap + unpark.
    count: std::sync::atomic::AtomicUsize,
    /// State machine underlying this counted wrapper.
    core: CoreLatch,
    /// Parker for the worker awaiting the all-set transition.
    /// Cloned before publish, same as SpinLatch.
    parker: std::sync::Arc<crate::sched::sleep::Parker>,
}

impl CountLatch {
    /// Construct a fresh count latch for `n` participants.
    /// Panics if `n == 0` (a latch that's already-set from
    /// construction has no callers).
    #[inline]
    pub fn new(n: usize, parker: std::sync::Arc<crate::sched::sleep::Parker>) -> Self {
        assert!(n > 0, "CountLatch requires at least 1 participant");
        Self {
            count: std::sync::atomic::AtomicUsize::new(n),
            core: CoreLatch::new(),
            parker,
        }
    }

    /// Test whether the latch has transitioned to SET (all N
    /// participants have called Latch::set).
    #[inline]
    pub fn is_set(&self) -> bool {
        self.core.is_set()
    }

    /// Sleep handshake first transition (UNSET -> SLEEPY).
    /// Mirrors SpinLatch; forwarded to the inner CoreLatch.
    #[inline]
    pub fn get_sleepy(&self) -> bool {
        self.core.get_sleepy()
    }

    /// Sleep handshake second transition (SLEEPY -> SLEEPING).
    /// Mirrors SpinLatch; forwarded to the inner CoreLatch.
    #[inline]
    pub fn fall_asleep(&self) -> bool {
        self.core.fall_asleep()
    }

    /// Post-wake reset (SLEEPING -> UNSET). Mirrors SpinLatch;
    /// forwarded to the inner CoreLatch.
    #[inline]
    pub fn wake_up(&self) {
        self.core.wake_up();
    }

    /// Read the outstanding count (debug / observability).
    #[inline]
    pub fn outstanding(&self) -> usize {
        self.count.load(std::sync::atomic::Ordering::Acquire)
    }
}

impl Latch for CountLatch {
    #[inline]
    unsafe fn set(this: *const Self) {
        // SAFETY: read both the count cell and the parker before
        // the final-decrement publishing CoreLatch store. After
        // that store, *this is allowed to be deallocated by the
        // awakened waiter.
        let prior = unsafe {
            (*this).count.fetch_sub(1, std::sync::atomic::Ordering::AcqRel)
        };
        debug_assert!(prior > 0, "CountLatch::set called more times than the construction count");
        if prior > 1 {
            // Not the last decrementer; nothing more to publish.
            return;
        }
        // We are the final decrementer. Clone the parker before
        // the CoreLatch swap so we still have a valid reference
        // even after the awakened waiter deallocates *this.
        let parker = unsafe { (*this).parker.clone() };
        // SAFETY: forwarded by the trait method's contract; inner
        // CoreLatch::set honors the publish-then-invalidate
        // discipline.
        let was_sleeping = unsafe { CoreLatch::set(&(*this).core) };
        if was_sleeping {
            parker.unpark();
        }
    }
}

/// Cross-thread mutex-free wake-capable latch. Used when the
/// waiter is outside the worker pool (the main thread calling
/// `arena::join` from outside, or a foreign-language caller that
/// doesn't own a Parker). The waiter calls `wait()` which uses
/// `thread::park` to block on the kernel-native futex without
/// going through Mutex+Condvar; the setter calls `unpark` on the
/// stored Thread handle after it sets the state, and only when the
/// waiter has announced that it is going to park.
///
/// The latch wakes one waiting thread at once. A second thread that
/// waits at the same time looks at the state once a millisecond.
pub struct LockLatch {
    /// `UNSET`, `SLEEPING` or `SET`. The waiter exchanges `UNSET` for
    /// `SLEEPING` before it parks and the setter exchanges `UNSET` for
    /// `SET`, so one of the two fails: a failed waiter sees the latch set
    /// and does not park, and a failed setter sees a waiter to unpark.
    state: AtomicU8,
    /// Handle of the waiting thread, stored before `state` reads
    /// `SLEEPING`. The setter clones it before it stores `SET`, after
    /// which the woken waiter may free the latch.
    waiter: crate::sched::set_once::SetOnce<std::thread::Thread>,
}

/// How long a second thread that waits on one [`LockLatch`] sleeps between
/// two looks at it.
const SECOND_WAITER_LOOK: std::time::Duration = std::time::Duration::from_millis(1);

impl Default for LockLatch {
    fn default() -> Self {
        Self::new()
    }
}

impl LockLatch {
    /// Construct a fresh cross-thread latch in the UNSET state.
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(UNSET),
            waiter: crate::sched::set_once::SetOnce::new(),
        }
    }

    /// Block the calling thread until `Latch::set` is called.
    /// Idempotent and re-entrant: returns immediately if already
    /// set when called.
    pub fn wait(&self) {
        if locklatch_diagnose_enabled() {
            notice!("[locklatch] wait enter tid={:?}", std::thread::current().id());
        }
        // Fast path: if the latch is already set, return without
        // touching the waiter cell or any park syscalls.
        if self.is_set() {
            if locklatch_diagnose_enabled() {
                notice!("[locklatch] wait exit (fast)  tid={:?}", std::thread::current().id());
            }
            return;
        }
        if self.waiter.set(std::thread::current()).is_err() {
            // The setter unparks the one thread whose handle the latch
            // holds, so a second waiter looks by itself.
            while !self.is_set() {
                std::thread::park_timeout(SECOND_WAITER_LOOK);
            }
            return;
        }
        // The exchange fails only when the latch is set, and a setter that
        // found `UNSET` unparks nobody.
        if self
            .state
            .compare_exchange(UNSET, SLEEPING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            if locklatch_diagnose_enabled() {
                notice!("[locklatch] wait exit (race)  tid={:?}", std::thread::current().id());
            }
            return;
        }
        // A park also returns without an unpark, so the state is read
        // after each one. An unpark that comes before the park makes the
        // park return at once.
        while !self.is_set() {
            std::thread::park();
        }
        if locklatch_diagnose_enabled() {
            notice!("[locklatch] wait exit  tid={:?}", std::thread::current().id());
        }
    }

    /// Test whether the latch is SET without blocking. Single
    /// Acquire load. Callers spinning on `is_set` before falling
    /// through to `wait` pay no syscall per spin iteration.
    #[inline]
    pub fn is_set(&self) -> bool {
        self.state.load(Ordering::Acquire) == SET
    }

    /// Wait for the latch through the ladder a foreign caller wants:
    /// `spin_cycles` of `PAUSE` first, then [`Self::wait`].
    ///
    /// With [`crate::sched::levers::latch_monitor`] on and a host that
    /// has a monitor wait, the ladder gains a middle rung: a short
    /// spin floor, then bounded waits on the flag's own cache line,
    /// then the park. The three rungs are one mechanism rather than
    /// three options. A `PAUSE` spin is the fastest wake there is,
    /// because it never stopped looking, and the most expensive way to
    /// be idle, because it issues into the pipeline the whole time; a
    /// monitor wait ends on the same store and issues nothing, so the
    /// hardware thread's sibling gets the core's pipelines; the park
    /// gives the logical processor back and costs a syscall to wake.
    /// Which rung a wait ends on depends on how long it turns out
    /// to be, which is not knowable when it starts.
    ///
    /// Returns without waiting once the flag reads set, on any rung.
    pub fn wait_spin_then_monitor(&self, spin_cycles: usize) {
        // Picked once, before either ladder starts, and the lever is
        // read first. A host with no monitor wait, or no published
        // dispatch cost, takes the spin the caller requested and the
        // park after it, which is what it would take with the lever off;
        // setting this per round instead would cut that spin to the
        // floor and make the lever two changes rather than one.
        let monitor = if crate::sched::levers::latch_monitor()
            && crate::sched::par_iter::installed_dispatch_cost_ns()
                .saturating_mul(crate::sched::par_iter::tsc_per_ns_16())
                / 16
                > 0
        {
            crate::sched::sleep::LineWait::begin()
        } else {
            None
        };

        let Some(mut monitor) = monitor else {
            for _ in 0..spin_cycles {
                if self.is_set() {
                    return;
                }
                std::hint::spin_loop();
            }
            self.wait();
            return;
        };

        // The floor, sized as the mailbox thief's is: long enough that
        // a set already in flight lands here, short enough not to
        // stall the pipeline on a wait that was never going to be
        // short. It is also timed, and that timing is what sizes the
        // rung below it: a PAUSE costs a different number of cycles on
        // every part, so the only way to spend the same wall time the
        // other arm spends is to measure this host's PAUSE here, on
        // polls that were going to run anyway.
        let floor_start = crate::sched::sleep::cycles_now();
        for _ in 0..MONITOR_SPIN_FLOOR {
            if self.is_set() {
                return;
            }
            std::hint::spin_loop();
        }
        let per_poll = crate::sched::sleep::cycles_now().saturating_sub(floor_start)
            / MONITOR_SPIN_FLOOR as u64;
        // A floor the scheduler interrupted measures the interruption
        // rather than a PAUSE, and sizing the rung from it would keep
        // this thread waiting far longer than the spin it replaces. A
        // poll costs 20 to 140 cycles on the parts here, so a reading
        // past this ceiling is not one, and the wait takes the spin the
        // other arm takes instead of a rung it cannot size.
        if per_poll == 0 || per_poll > MAX_MEASURED_POLL_CYCLES {
            for _ in MONITOR_SPIN_FLOOR..spin_cycles {
                if self.is_set() {
                    return;
                }
                std::hint::spin_loop();
            }
            self.wait();
            return;
        }
        // The middle rung ends when the spin it replaces would have
        // ended, so both arms park at the same moment and differ only
        // in what this thread did while waiting.
        //
        // Each wait is bounded by what remains of the rung, which makes
        // the common case one arming. A store to the line ends a long
        // wait exactly as fast as a short one: the monitor is armed
        // before the flag is read, and a store landing between the
        // arming and the wait leaves the monitor triggered, so the wait
        // returns at once and no wake is lost. A bound shorter than the
        // rung therefore buys no promptness, and costs an arming for
        // every width of it the wait turns out to span. The rung still
        // bounds each wait, so a monitor cleared without a store costs
        // at most the rest of a span this thread was spending on the
        // flag anyway.
        let ladder_cycles =
            (spin_cycles.saturating_sub(MONITOR_SPIN_FLOOR) as u64).saturating_mul(per_poll);
        let line = (&raw const self.state).cast::<u8>();
        crate::sched::sleep::note_latch_monitor_wait(false);
        let ladder_end = crate::sched::sleep::cycles_now().saturating_add(ladder_cycles);
        loop {
            // The flag first, because it is a load and the clock is
            // not, and this is the exit every wait that ends well
            // takes.
            if self.is_set() {
                return;
            }
            // SAFETY: `line` points at this latch's own state, which
            // lives as long as `self`.
            let step = unsafe { monitor.step(line, ladder_end, || self.is_set()) };
            match step {
                crate::sched::sleep::LineStep::Armed => {
                    crate::sched::sleep::note_latch_monitor_arm();
                }
                crate::sched::sleep::LineStep::Paused => {}
                crate::sched::sleep::LineStep::Over => break,
            }
        }
        self.wait();
    }
}

/// `PAUSE` polls a monitor-waiting latch spins before its first
/// monitor wait. 512, as the mailbox thief's floor is, because both
/// are covering the same thing: a store already on its way. A
/// shared-memory backend's result wait takes the same floor.
pub(crate) const MONITOR_SPIN_FLOOR: usize = 512;

/// Cycles per poll above which the floor's timing is read as an
/// interruption rather than as this host's `PAUSE`. A poll costs 20 to
/// 140 cycles on the parts this runs on, so anything past four times
/// the widest of those is something else.
pub(crate) const MAX_MEASURED_POLL_CYCLES: u64 = 512;

/// Diagnostic gate for LockLatch.wait() entry/exit logging. Reads
/// the env var once into a set-once flag so the hot wait path pays
/// one load per call. Set FLYNNEL_LOCKLATCH_DIAGNOSE=1 to enable;
/// default off.
fn locklatch_diagnose_enabled() -> bool {
    static CACHE: crate::sched::set_once::FlagOnce = crate::sched::set_once::FlagOnce::new();
    CACHE.get_or_find(|| {
        std::env::var("FLYNNEL_LOCKLATCH_DIAGNOSE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    })
}

impl Latch for LockLatch {
    #[inline]
    unsafe fn set(this: *const Self) {
        // SAFETY: the trait method's contract keeps `*this` valid up to
        // the exchange that sets it. Nothing of it is touched after one
        // that succeeds.
        let found = unsafe {
            (*this)
                .state
                .compare_exchange(UNSET, SET, Ordering::AcqRel, Ordering::Acquire)
        };
        if found == Err(SLEEPING) {
            // SAFETY: a waiter that announced itself frees the latch only
            // after it reads `SET`, which is stored below. It stored its
            // handle before `SLEEPING`, which this thread has read.
            let handle = unsafe { (*this).waiter.get() }
                .expect("a sleeping waiter has stored its handle")
                .clone();
            // SAFETY: as above. The clone keeps the thread's handle alive
            // when the waiter frees the latch after this store.
            unsafe { (*this).state.store(SET, Ordering::Release) };
            handle.unpark();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::{Duration, Instant};

    #[test]
    fn new_latch_is_unset() {
        let l = CoreLatch::new();
        assert!(!l.is_set());
    }

    #[test]
    fn set_marks_set() {
        let l = CoreLatch::new();
        unsafe { Latch::set(&l) };
        assert!(l.is_set());
    }

    #[test]
    fn spin_latch_wakes_parked_thread() {
        // E2E test of the SpinLatch wake-capable wrapper. The Parker
        // is constructed on the waiter thread (captures
        // thread::current() at construction), then passed to the
        // setter thread via a channel along with the latch. This
        // mirrors the real flynnel usage where each worker's parker
        // is owned by that worker, and a thief on a different
        // thread calls Latch::set.
        //
        // Without the parker.unpark() in SpinLatch::set, the parked
        // waiter would hang until a spurious wake or shutdown.
        use std::sync::mpsc;
        let (tx, rx) = mpsc::channel::<Arc<SpinLatch>>();

        let waiter = thread::spawn(move || {
            // Waiter owns the Parker; capture its own thread handle
            // so SpinLatch::set's unpark targets the waiting thread.
            let parker = Arc::new(crate::sched::sleep::Parker::new(0));
            let latch = Arc::new(SpinLatch::new(parker));
            // Pass a clone of the latch to the setter thread.
            tx.send(latch.clone()).unwrap();
            // Sleep handshake on this thread (the parker's owner).
            assert!(latch.get_sleepy(), "fresh latch must accept get_sleepy");
            assert!(!latch.is_set(), "no setter has run yet");
            assert!(
                latch.fall_asleep(),
                "no setter raced us between get_sleepy and fall_asleep"
            );
            // Park until latch set; predicate re-checks on wake.
            let _unparked: bool = latch.parker.park_until(|| latch.is_set());
            latch.wake_up();
            assert!(latch.is_set(), "must observe SET after wake");
        });

        // Setter on the test main thread: receive the latch and
        // publish SET after a delay long enough for the waiter to
        // get to the actual park syscall.
        let latch = rx.recv().expect("waiter must send latch");
        thread::sleep(Duration::from_millis(50));
        unsafe { Latch::set(&*latch) };

        // Waiter must complete within a generous bound; if it hangs
        // here the unpark from Latch::set never got to the waiter.
        let t0 = Instant::now();
        loop {
            if waiter.is_finished() {
                waiter.join().unwrap();
                break;
            }
            if t0.elapsed() > Duration::from_secs(5) {
                panic!("waiter did not wake within 5s after Latch::set");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn join_latch_wakes_its_parked_owner() {
        // The owner builds its parker and the latch on its own thread
        // and parks through the handshake; the set, from another thread,
        // must end the park. The parker is leaked, as a worker's join
        // parker outlives every latch that names it. A wake that is not
        // the set parks again, so only the set's unpark can let the
        // owner finish inside the bound.
        use std::sync::mpsc;
        let (tx, rx) = mpsc::channel::<Arc<JoinLatch>>();

        let waiter = thread::spawn(move || {
            let parker: &'static crate::sched::sleep::Parker =
                Box::leak(Box::new(crate::sched::sleep::Parker::with_strategy(
                    0,
                    crate::sched::sleep::WaitStrategy::StdPark,
                )));
            let latch = Arc::new(JoinLatch::new(parker));
            tx.send(latch.clone()).unwrap();
            while !latch.is_set() {
                if latch.get_sleepy() && latch.fall_asleep() {
                    let _unparked: bool = latch.parker().park_until(|| latch.is_set());
                }
                latch.wake_up();
            }
        });

        let latch = rx.recv().expect("waiter must send latch");
        thread::sleep(Duration::from_millis(50));
        unsafe { Latch::set(&*latch) };

        let t0 = Instant::now();
        loop {
            if waiter.is_finished() {
                waiter.join().unwrap();
                break;
            }
            if t0.elapsed() > Duration::from_secs(5) {
                panic!("owner did not wake within 5s after the JoinLatch was set");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    #[test]
    fn join_latch_set_before_any_park_refuses_the_handshake() {
        let parker = crate::sched::sleep::Parker::with_strategy(
            0,
            crate::sched::sleep::WaitStrategy::StdPark,
        );
        let latch = JoinLatch::new(&parker);
        unsafe { Latch::set(&latch) };
        assert!(latch.is_set());
        assert!(
            !latch.get_sleepy(),
            "a set latch must not let its owner park"
        );
    }

    #[test]
    fn count_latch_only_sets_on_final_decrement() {
        // Build a 3-participant count latch on a dummy parker.
        // First two decrements must leave the inner state unset;
        // third decrement transitions to SET.
        let parker = Arc::new(crate::sched::sleep::Parker::new(0));
        let latch = CountLatch::new(3, parker);
        assert_eq!(latch.outstanding(), 3);
        assert!(!latch.is_set());
        unsafe { Latch::set(&latch) };
        assert_eq!(latch.outstanding(), 2);
        assert!(!latch.is_set(), "must not set until final decrement");
        unsafe { Latch::set(&latch) };
        assert_eq!(latch.outstanding(), 1);
        assert!(!latch.is_set(), "must not set until final decrement");
        unsafe { Latch::set(&latch) };
        assert_eq!(latch.outstanding(), 0);
        assert!(latch.is_set(), "final decrement must transition to SET");
    }

    #[test]
    fn count_latch_wakes_parked_thread_on_final_set() {
        // E2E: N setters across multiple threads + one waiter on
        // its own Parker. Only the final decrement unparks.
        use std::sync::mpsc;
        let (tx, rx) = mpsc::channel::<Arc<CountLatch>>();
        let n = 4usize;

        let waiter = thread::spawn(move || {
            let parker = Arc::new(crate::sched::sleep::Parker::new(0));
            let latch = Arc::new(CountLatch::new(n, parker));
            tx.send(latch.clone()).unwrap();
            assert!(latch.get_sleepy());
            assert!(latch.fall_asleep());
            let _unparked: bool = latch.parker.park_until(|| latch.is_set());
            latch.wake_up();
            assert!(latch.is_set(), "must observe SET after final decrement");
        });

        let latch = rx.recv().expect("waiter sent latch");
        thread::sleep(Duration::from_millis(20));
        let mut setters = Vec::new();
        for _ in 0..n {
            let l2 = latch.clone();
            setters.push(thread::spawn(move || unsafe { Latch::set(&*l2) }));
        }
        for s in setters {
            s.join().unwrap();
        }

        let t0 = Instant::now();
        loop {
            if waiter.is_finished() {
                waiter.join().unwrap();
                break;
            }
            if t0.elapsed() > Duration::from_secs(5) {
                panic!("waiter did not wake within 5s after N decrements");
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    /// A set that lands while the waiter is on its way to its park, over
    /// and over, each round a little later than the last. A lost wake
    /// leaves the waiter parked, which the deadline turns into a failure.
    #[test]
    fn a_set_that_meets_the_wait_on_its_way_to_the_park_wakes_it() {
        const ROUNDS: usize = if cfg!(miri) { 40 } else { 200_000 };
        let latches: Arc<Vec<LockLatch>> = Arc::new((0..ROUNDS).map(|_| LockLatch::new()).collect());
        let entered = Arc::new(AtomicUsize::new(0));
        let left = Arc::new(AtomicUsize::new(0));
        let waiter = {
            let (latches, entered, left) =
                (Arc::clone(&latches), Arc::clone(&entered), Arc::clone(&left));
            thread::spawn(move || {
                for (round, latch) in latches.iter().enumerate() {
                    entered.store(round + 1, Ordering::Release);
                    latch.wait();
                    left.store(round + 1, Ordering::Release);
                }
            })
        };
        for (round, latch) in latches.iter().enumerate() {
            while entered.load(Ordering::Acquire) <= round {
                std::hint::spin_loop();
            }
            for _ in 0..round % 256 {
                std::hint::spin_loop();
            }
            // SAFETY: the latch lives in the shared vector.
            unsafe { Latch::set(latch) };
            let sent = Instant::now();
            while left.load(Ordering::Acquire) <= round {
                assert!(
                    sent.elapsed() < Duration::from_secs(20),
                    "the waiter of round {round} sleeps on a latch that is set"
                );
                thread::yield_now();
            }
        }
        waiter.join().expect("the waiting thread");
    }

    #[test]
    fn a_second_thread_that_waits_on_a_lock_latch_returns_too() {
        let latch = Arc::new(LockLatch::new());
        let waiters: Vec<_> = (0..3)
            .map(|_| {
                let latch = Arc::clone(&latch);
                thread::spawn(move || latch.wait())
            })
            .collect();
        thread::sleep(Duration::from_millis(20));
        // SAFETY: the latch lives in the `Arc`.
        unsafe { Latch::set(&*latch) };
        for waiter in waiters {
            waiter.join().expect("a waiting thread");
        }
    }

    #[test]
    fn lock_latch_wakes_cross_thread_waiter() {
        // External-thread pattern: main thread waits via wait();
        // worker thread calls Latch::set; main thread unblocks.
        let latch = Arc::new(LockLatch::new());
        assert!(!latch.is_set());

        let l2 = latch.clone();
        let setter = thread::spawn(move || {
            thread::sleep(Duration::from_millis(30));
            unsafe { Latch::set(&*l2) };
        });

        let t0 = Instant::now();
        latch.wait();
        let elapsed = t0.elapsed();
        assert!(latch.is_set());
        assert!(
            elapsed >= Duration::from_millis(20),
            "wait must have actually blocked (got {elapsed:?})"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "wait must wake within 5s (got {elapsed:?})"
        );
        setter.join().unwrap();
    }

    #[test]
    fn lock_latch_wait_returns_immediately_when_already_set() {
        // Idempotency: a wait() on an already-set LockLatch
        // returns without blocking.
        let latch = LockLatch::new();
        unsafe { Latch::set(&latch) };
        let t0 = Instant::now();
        latch.wait();
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "wait on already-set latch must return immediately"
        );
        assert!(latch.is_set());
    }

    #[test]
    fn spin_latch_already_set_does_not_park() {
        // Edge case: latch is already SET when waiter attempts the
        // handshake. get_sleepy must fail because the state is SET,
        // not unset. The waiter must not park.
        let parker = Arc::new(crate::sched::sleep::Parker::new(0));
        let latch = SpinLatch::new(parker);
        unsafe { Latch::set(&latch) };
        assert!(latch.is_set());
        // get_sleepy CAS UNSET->SLEEPY fails when state is SET.
        assert!(!latch.get_sleepy(), "get_sleepy must fail on already-set latch");
    }

    #[test]
    fn get_sleepy_succeeds_then_fails_after_set() {
        let l = CoreLatch::new();
        assert!(l.get_sleepy(), "UNSET -> SLEEPY should succeed");
        // Second call returns false because state is no longer UNSET.
        assert!(!l.get_sleepy(), "SLEEPY -> SLEEPY should fail");
        unsafe { Latch::set(&l) };
        // Now the state is SET, so get_sleepy should still fail.
        assert!(!l.get_sleepy(), "SET -> SLEEPY should fail");
    }

    #[test]
    fn fall_asleep_requires_sleepy_first() {
        let l = CoreLatch::new();
        // `UNSET` -> `SLEEPING` is not a valid direct transition.
        assert!(!l.fall_asleep(), "UNSET -> SLEEPING must fail");
        assert!(l.get_sleepy());
        assert!(l.fall_asleep(), "SLEEPY -> SLEEPING should succeed");
        // Second fall_asleep no-ops because state is no longer SLEEPY.
        assert!(!l.fall_asleep());
    }

    #[test]
    fn set_returns_true_when_prior_was_sleeping() {
        let l = CoreLatch::new();
        assert!(l.get_sleepy());
        assert!(l.fall_asleep());
        // Direct call to the unsafe setter so we can observe the
        // return value (the Latch::set trait impl discards it).
        let was_sleeping = unsafe { CoreLatch::set(&l) };
        assert!(was_sleeping, "set must return true when prior was SLEEPING");
    }

    #[test]
    fn set_returns_false_when_prior_was_unset() {
        let l = CoreLatch::new();
        let was_sleeping = unsafe { CoreLatch::set(&l) };
        assert!(!was_sleeping, "set must return false when prior was UNSET");
    }

    #[test]
    fn set_returns_false_when_prior_was_sleepy() {
        let l = CoreLatch::new();
        assert!(l.get_sleepy());
        let was_sleeping = unsafe { CoreLatch::set(&l) };
        assert!(!was_sleeping, "set must return false when prior was SLEEPY");
        // Publisher dodged the park: caller never got to fall_asleep.
    }

    #[test]
    fn wake_up_reverts_sleeping_to_unset() {
        let l = CoreLatch::new();
        assert!(l.get_sleepy());
        assert!(l.fall_asleep());
        // Simulate a spurious wakeup: thread observed work without
        // the latch being set. wake_up reverts SLEEPING -> UNSET so
        // it can re-enter the work search.
        l.wake_up();
        assert!(!l.is_set());
        // We can now get_sleepy again because state is UNSET.
        assert!(l.get_sleepy());
    }

    #[test]
    fn wake_up_after_set_is_noop() {
        let l = CoreLatch::new();
        assert!(l.get_sleepy());
        assert!(l.fall_asleep());
        unsafe { Latch::set(&l) };
        // wake_up sees is_set() == true and exits early.
        l.wake_up();
        assert!(l.is_set(), "set state must not be reverted by wake_up");
    }

    #[test]
    fn concurrent_get_sleepy_serializes_to_one_winner() {
        // Two threads racing on get_sleepy: exactly one should win.
        let l = Arc::new(CoreLatch::new());
        let wins = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..8 {
            let l = Arc::clone(&l);
            let wins = Arc::clone(&wins);
            handles.push(thread::spawn(move || {
                if l.get_sleepy() {
                    wins.fetch_add(1, Ordering::SeqCst);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(wins.load(Ordering::SeqCst), 1,
            "exactly one thread should win the UNSET -> SLEEPY CAS");
    }

    #[test]
    fn set_synchronizes_publisher_and_observer() {
        // Acquire-Release sanity check: data written by the
        // publisher before set must be visible to the observer
        // after is_set returns true.
        let l = Arc::new(CoreLatch::new());
        let payload: Arc<AtomicUsize> = Arc::new(AtomicUsize::new(0));

        let l_pub = Arc::clone(&l);
        let payload_pub = Arc::clone(&payload);
        let pub_handle = thread::spawn(move || {
            payload_pub.store(0xDEAD_BEEF, Ordering::Relaxed);
            unsafe { Latch::set(&*l_pub) };
        });

        let l_obs = Arc::clone(&l);
        let payload_obs = Arc::clone(&payload);
        let obs_handle = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(2);
            while !l_obs.is_set() {
                if Instant::now() > deadline {
                    panic!("observer never saw set within 2s");
                }
                std::thread::yield_now();
            }
            // After is_set returns true, the payload store must be
            // visible. Acquire ordering on is_set + Relaxed store on
            // the publisher works because the AcqRel swap in set
            // provides the release fence.
            payload_obs.load(Ordering::Relaxed)
        });

        pub_handle.join().unwrap();
        let observed = obs_handle.join().unwrap();
        assert_eq!(observed, 0xDEAD_BEEF,
            "observer must see publisher's writes after is_set");
    }
}
