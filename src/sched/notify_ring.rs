//! Blocking notify-wrapper over the flynnel ring primitives.
//!
//! Couples a non-blocking [`FlynnelRing`] with one [`Parker`]
//! per registered consumer to give the standard channel surface
//! (`send` / `recv` / `close`) using flynnel primitives only.
//! No external channel crate; no `std::sync::Mutex` on the hot
//! path.
//!
//! ## Surface
//!
//! - [`NotifyHub::new`] - construct with `capacity` (ring slots,
//!   rounded up to pow2) and `n_consumers` (max registered
//!   consumers; sets the parker slot vector length).
//! - [`NotifyHub::sender`] - clone a producer handle.
//! - [`NotifyHub::register_consumer`] - call from the consumer
//!   thread to claim the next parker slot.
//! - [`NotifyReceiver::recv`] - blocking pop.
//! - [`NotifyHub::shutdown`] / [`NotifySender::shutdown`] -
//!   signal every consumer to exit.
//!
//! ## Hot-path design
//!
//! - **Push**: `FlynnelRing::push` (CAS-loop on slot sequence)
//!   then `wake_one`. With one consumer the wake unparks it
//!   whatever it is doing, through a `SetOnce::get` (an
//!   `AtomicPtr::load(Acquire)`). With several, a `SeqCst` fence and
//!   one load of the waiter counts settle it: a consumer looking at the
//!   ring will take the item, so nothing is woken; with none looking
//!   and one parked, a scan from the round-robin cursor lowers a
//!   parked consumer's flag and unparks it. No `Mutex`, no spinlock.
//!   On a full ring the sender polls the ring for the spin budget,
//!   then pushes an entry for itself onto a stack of parked senders,
//!   fences, polls once more and parks. Its park ends after 10 ms at the
//!   latest, and it then looks at the ring again.
//! - **Recv**: `FlynnelRing::pop` first; after a pop that takes an item,
//!   one load shows whether senders are parked, and then the receiver
//!   takes their stack and unparks each one. There is no fence between
//!   the pop and this load, because the sender's second poll and its
//!   limited park make up for a load that comes too early. On `Empty`, a
//!   consumer looks at the ring before it parks: between up to eight
//!   timed yields while the process is not oversubscribed, or, once a
//!   yield in the process has come back late, by polling for the spin
//!   budget. A consumer of a hub with one then parks. A consumer of a
//!   hub with several counts itself as looking during this time. While
//!   it polls, each look is a pop, so losing an item to another consumer
//!   leaves it counted. Then it counts itself parked, raises its flag,
//!   fences, looks once more and parks. A consumer that pops an item
//!   after looking and still sees one in the ring wakes a parked
//!   consumer when none is looking.
//!
//! ## Why every item has a consumer
//!
//! Any consumer takes any item, so a wake addressed by position alone
//! can land on a consumer busy running the item it took, while another
//! item waits in the ring and an idle consumer sleeps with nothing to
//! wake it: on a pool of long-running tasks, a worker short for as long
//! as they run. Here a send that wakes nobody saw a consumer looking,
//! and that consumer takes an item. If more items came than consumers
//! were looking, the consumer that pops one sees the rest in the ring
//! and wakes a parked consumer before it runs its own. A consumer
//! moving from looking to parked changes its count, fences and looks
//! at the ring once more; a send pushes, fences and reads the counts;
//! so either the send sees the consumer parked or the consumer sees
//! the item.
//!
//! A wake that finds a consumer still looking costs one load. A wake
//! that has to unpark a parked consumer costs the kernel's wake, which
//! is the only kind a send pays.
//!
//! ## Cross-platform discipline
//!
//! All state behind `AtomicU64` / `AtomicBool` / `AtomicUsize` /
//! `AtomicPtr` with Acquire / Release / Relaxed ordering and the
//! `SeqCst` fences named above. A consumer, and a sender with a full
//! ring, parks in `std::thread::park` on every host, never in a monitor
//! wait: an idle thread has to give its processor back, and a monitor
//! wait occupies it. Before it parks, a consumer looks between timed
//! yields while the process is not oversubscribed, and polls with
//! `spin_loop` without yielding once a yield has come back late, since
//! among more runnable threads than cores a yield can give the core away
//! for the rest of another thread's time slice. A sender with a full
//! ring polls with `spin_loop` until it has spun for the host's measured
//! collapse threshold, not counting time it was off its processor, and
//! never yields.

#![allow(clippy::missing_errors_doc)]

use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::Arc;
use std::time::Duration;

use crate::sched::oversubscription::{self, TimedYields};
use crate::sched::par_iter::read_tsc;
use crate::sched::set_once::SetOnce;

use crate::sched::flynnel_ring::{FlynnelRing, PopResult, PushResult};
use crate::sched::sleep::{Parker, WaitStrategy};
use crate::sched::take_all::linked;

/// How long a sender with a full ring, or a receiver of an
/// oversubscribed process, polls the ring before it parks: this host's
/// measured collapse threshold, the time a short dispatched call
/// completes in, which is also how long the pool's own waiters poll.
/// `None` while the threshold has not been measured. A sender then parks
/// after one look, and a receiver looks between yields.
#[inline]
fn wait_spin_budget_ns() -> Option<u64> {
    crate::sched::par_iter::measured_collapse_threshold_ns()
}

/// Polls `ready` with `spin_loop` until it returns true or the thread has
/// spun for `budget_ns`, and returns whether it did; with no budget it
/// looks once. Only time spent spinning counts: a gap of a quarter of the
/// budget or more between two looks, time the thread was off its
/// processor, extends the deadline by the gap, so a host that deschedules
/// a virtual processor for a moment does not end the poll while items
/// keep arriving. A gap of [`LONG_YIELD`] or more ends the poll at once:
/// the thread lost a whole time slice, so more threads want to run than
/// there are processors, and the caller parks. The thread never yields:
/// among more runnable threads than cores, a yield gives the core away
/// for the rest of another thread's time slice, and the thread then sees
/// its item milliseconds late.
///
/// [`LONG_YIELD`]: crate::sched::oversubscription::LONG_YIELD
#[inline]
fn spin_until(budget_ns: Option<u64>, mut ready: impl FnMut() -> bool) -> bool {
    if ready() {
        return true;
    }
    let Some(budget_ns) = budget_ns else {
        return false;
    };
    // Ticks of the counter, because a clock reading is a system call on
    // some virtual machines and would take most of the budget there.
    let budget = oversubscription::in_ticks(Duration::from_nanos(budget_ns));
    let off_processor = budget / 4;
    let lost_slice = oversubscription::in_ticks(oversubscription::LONG_YIELD);
    let start = read_tsc();
    let mut deadline = budget;
    let mut last = 0u64;
    loop {
        core::hint::spin_loop();
        if ready() {
            return true;
        }
        let elapsed = read_tsc().saturating_sub(start);
        let gap = elapsed.saturating_sub(last);
        last = elapsed;
        if gap >= lost_slice {
            return false;
        }
        if gap >= off_processor {
            deadline += gap;
        }
        if elapsed >= deadline {
            return false;
        }
    }
}

/// The longest time that a sender on a full ring sleeps before it looks at
/// the ring again. A receiver's pop wakes it earlier. The limit matters only
/// when a pop misses the sender's entry, the sender's poll misses the room
/// of that pop, and no other pop follows ([`NotifyInner::wake_senders`]).
const SENDER_SLEEP: Duration = Duration::from_millis(10);

/// The longest time that a receiver past the hub's slot count sleeps before
/// it looks at the ring and at the shutdown flag again. No send wakes it.
const SLOTLESS_LOOK: Duration = Duration::from_millis(10);

/// Yields a receiver spends looking at an empty ring before it parks,
/// while the process is not oversubscribed.
const RECV_YIELD_ROUNDS: u32 = 8;

/// Whether a receiver polls an empty ring for `budget_ns` before it parks
/// and does not yield. It does when a yield in the process has lately come
/// back late ([`oversubscription::recently`]), since a yield then gives the
/// core away for the rest of another thread's time slice. Without a
/// budget, on a host that has not been measured yet, there is no time to
/// poll for.
fn polls(budget_ns: Option<u64>) -> bool {
    budget_ns.is_some() && oversubscription::recently()
}

/// Looks for an item with `ready` before a receiver parks, and returns
/// whether a look found one. It looks between up to [`RECV_YIELD_ROUNDS`]
/// yields, each timed: with nothing else ready a yield returns at once,
/// and a count of looks, unlike a clock, does not run out while the thread
/// is off its processor. A yield that takes [`LONG_YIELD`] or more marks
/// the process and ends the look, so the receiver parks.
///
/// Without a budget the yields are not timed: a process that never starts
/// the pool has no rate for the tick counter, and measuring the rate would
/// delay its first look.
///
/// [`LONG_YIELD`]: oversubscription::LONG_YIELD
fn look_between_yields(budget_ns: Option<u64>, ready: impl Fn() -> bool) -> bool {
    let measured = budget_ns.is_some();
    let mut yields = None;
    for _ in 0..RECV_YIELD_ROUNDS {
        if ready() {
            return true;
        }
        if !measured {
            std::thread::yield_now();
        } else if yields.get_or_insert_with(TimedYields::start).next_is_long() {
            return false;
        }
    }
    false
}

/// A sender parked on a full ring, an entry on
/// [`NotifyInner::send_waiters`].
struct SendWaiter {
    /// The parked sender's thread, which a receiver unparks.
    thread: std::thread::Thread,
    /// Raised by the receiver that takes this entry off the stack, so the
    /// sender can tell that wake from a spurious return of its park.
    woken: AtomicBool,
    /// The entry pushed before this one. Only its address counts, as in
    /// [`crate::sched::take_all`].
    next: AtomicPtr<SendWaiter>,
}

/// One consumer looking, in [`NotifyInner::waiters`].
const LOOKING_ONE: u64 = 1;

/// One consumer parked, in [`NotifyInner::waiters`].
const PARKED_ONE: u64 = 1 << 32;

/// Consumers looking, out of a [`NotifyInner::waiters`] word.
#[inline]
fn looking(waiters: u64) -> u64 {
    waiters & 0xFFFF_FFFF
}

/// Consumers parked, out of a [`NotifyInner::waiters`] word.
#[inline]
fn parked(waiters: u64) -> u64 {
    waiters >> 32
}

/// Outcome of [`NotifySender::send`].
#[derive(Debug, PartialEq, Eq)]
pub enum NotifySendResult<T> {
    /// Item enqueued + one consumer woken (round-robin).
    Ok,
    /// Hub is shut down; caller may not send any more items.
    Closed(T),
}

impl<T> NotifySendResult<T> {
    /// Returns true on a successful send.
    #[inline]
    pub fn is_ok(&self) -> bool {
        matches!(self, NotifySendResult::Ok)
    }

    /// Collapse to `Option<T>` of the rejected item.
    #[inline]
    pub fn err(self) -> Option<T> {
        match self {
            NotifySendResult::Ok => None,
            NotifySendResult::Closed(t) => Some(t),
        }
    }
}

/// Outcome of [`NotifySender::try_send`]. Distinguishes Full
/// (transient) from Closed (terminal).
#[derive(Debug, PartialEq, Eq)]
pub enum NotifyTrySendResult<T> {
    /// Item enqueued + one consumer woken.
    Ok,
    /// Ring at capacity; caller may retry later.
    Full(T),
    /// Hub is shut down; caller may not send any more items.
    Closed(T),
}

/// Shared backing for a notify hub. Holds the ring, the
/// registered consumer parkers, and the shutdown flag.
struct NotifyInner<T: Send> {
    ring: FlynnelRing<T>,
    /// Pre-allocated parker slots, each set once by a consumer's
    /// `register_consumer` call. Fixed length = `n_consumers` at hub
    /// construction so the wake path can index directly with no Mutex.
    parker_slots: Box<[SetOnce<Arc<Parker>>]>,
    /// One flag per parker slot, raised by that slot's consumer when it
    /// stops looking at the ring and parks, and lowered by whichever
    /// comes first of a producer claiming it for a wake and the
    /// consumer's park returning. Only a hub with more than one slot
    /// uses them.
    parked: Box<[AtomicBool]>,
    /// Consumers looking at the ring in the low 32 bits, consumers
    /// counted parked in the high 32. Only a hub with more than one
    /// slot uses it.
    waiters: AtomicU64,
    /// Atomic claim cursor for `register_consumer`: each call
    /// increments and uses the previous value as its slot index
    /// modulo `parker_slots.len()`.
    register_next: AtomicUsize,
    /// Where a send starts its scan for a raised flag. Relaxed
    /// because the read-modify-write only needs to spread the wakes.
    next_wake: AtomicUsize,
    /// Shutdown latch. Producers stop sending; consumers drain
    /// the ring then exit.
    shutdown: AtomicBool,
    /// Senders parked on a full ring, newest first. Each sender pushes
    /// its own entry; a receiver that pops an item takes the whole stack
    /// and unparks every sender on it.
    /// Every pop reads this word, and only a sender on a full ring and the
    /// pop that wakes it write it.
    send_waiters: OwnLine<AtomicPtr<SendWaiter>>,
}

/// A value on cache lines of its own, so that a thread reads it from its
/// own cache while other threads write the fields beside it.
#[repr(align(128))]
struct OwnLine<T>(T);

impl<T> core::ops::Deref for OwnLine<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

/// Multi-producer multi-consumer notify hub. Construct one via
/// [`NotifyHub::new`]; senders + receivers share the inner Arc.
pub struct NotifyHub<T: Send> {
    inner: Arc<NotifyInner<T>>,
}

impl<T: Send> NotifyHub<T> {
    /// Construct a hub with `capacity` ring slots (rounded up to
    /// next power of two, minimum 2) and pre-allocated for up to
    /// `n_consumers` registered consumers.
    pub fn new(capacity: usize, n_consumers: usize) -> Self {
        let n = n_consumers.max(1);
        let slots: Vec<SetOnce<Arc<Parker>>> =
            (0..n).map(|_| SetOnce::new()).collect();
        let parked: Vec<AtomicBool> = (0..n).map(|_| AtomicBool::new(false)).collect();
        Self {
            inner: Arc::new(NotifyInner {
                ring: FlynnelRing::new(capacity),
                parker_slots: slots.into_boxed_slice(),
                parked: parked.into_boxed_slice(),
                waiters: AtomicU64::new(0),
                register_next: AtomicUsize::new(0),
                next_wake: AtomicUsize::new(0),
                shutdown: AtomicBool::new(false),
                send_waiters: OwnLine(AtomicPtr::new(core::ptr::null_mut())),
            }),
        }
    }

    /// Clone a producer handle. Cheap (Arc clone).
    pub fn sender(&self) -> NotifySender<T> {
        NotifySender { inner: Arc::clone(&self.inner) }
    }

    /// Register a consumer on the calling thread. Allocates a
    /// `Parker` capturing `thread::current()`, claims the next
    /// parker slot, and returns a [`NotifyReceiver`] bound to
    /// that parker.
    ///
    /// The parker is pinned to the kernel park, so an idle consumer
    /// leaves its processor whatever wait the controller has settled
    /// on for latches.
    pub fn register_consumer(&self) -> NotifyReceiver<T> {
        let n = self.inner.parker_slots.len();
        // Every receiver looks at the ring itself before it parks, so its
        // parker only parks.
        let parker = Arc::new(Parker::with_strategy(0, WaitStrategy::StdPark));
        let raw = self.inner.register_next.fetch_add(1, Ordering::Relaxed);
        let idx = raw % n;
        // A slot keeps the parker set first. A caller that registers
        // more consumers than the hub has slots gets a receiver that no
        // send wakes. It holds no slot, never announces itself, and looks
        // at the ring once per `SLOTLESS_LOOK`.
        let slot = self.inner.parker_slots[idx]
            .set(Arc::clone(&parker))
            .is_ok()
            .then_some(idx);
        // Pairs with the fences in `wake_one` and `wake_all`: either they
        // find this parker, or this receiver's next look finds the item or
        // the shutdown they were called for.
        fence(Ordering::SeqCst);
        NotifyReceiver {
            inner: Arc::clone(&self.inner),
            parker,
            slot,
        }
    }

    /// Signal shutdown. All consumers wake; they drain any
    /// remaining items then their `recv` returns `None`.
    pub fn shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::Release);
        wake_all(&self.inner);
    }

    /// Approximate pending-item count. Hint only.
    pub fn len(&self) -> usize {
        self.inner.ring.len()
    }

    /// Approximate is-empty. Hint only.
    pub fn is_empty(&self) -> bool {
        self.inner.ring.is_empty()
    }
}

impl<T: Send> Clone for NotifyHub<T> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

/// RAII guard that calls [`NotifyHub::shutdown`] when dropped.
/// Use inside a stage closure to guarantee the hub is shut down
/// even if the stage body panics - crossbeam channels close on
/// the last Sender drop; this primitive doesn't because the hub
/// is shared via Arc, so a guard provides equivalent
/// panic-safety. Construct via [`NotifyHub::shutdown_on_drop`].
pub struct NotifyShutdownOnDrop<T: Send> {
    hub: NotifyHub<T>,
}

impl<T: Send> Drop for NotifyShutdownOnDrop<T> {
    fn drop(&mut self) {
        self.hub.inner.shutdown.store(true, Ordering::Release);
        wake_all(&self.hub.inner);
    }
}

impl<T: Send> NotifyHub<T> {
    /// Wrap this hub in a guard that calls [`Self::shutdown`] on
    /// drop. Idiomatic placement: hold the guard for the lifetime
    /// of a stage thread's closure so panic-unwind triggers
    /// shutdown automatically.
    ///
    /// ```
    /// use flynnel::sched::notify_ring::NotifyHub;
    ///
    /// let hub = NotifyHub::<u32>::new(4, 1);
    /// let rx = hub.register_consumer();
    ///
    /// // The stage that owns the hub passes it to the guard, so the
    /// // shutdown fires however that stage ends.
    /// std::thread::scope(|scope| {
    ///     scope.spawn(move || {
    ///         let _shutdown = hub.shutdown_on_drop();
    ///     });
    /// });
    ///
    /// assert!(rx.recv().is_none(), "a shut-down hub releases its consumers");
    /// ```
    pub fn shutdown_on_drop(self) -> NotifyShutdownOnDrop<T> {
        NotifyShutdownOnDrop { hub: self }
    }
}

/// Producer handle. Cheaply cloneable; any thread may hold one.
pub struct NotifySender<T: Send> {
    inner: Arc<NotifyInner<T>>,
}

impl<T: Send> Clone for NotifySender<T> {
    fn clone(&self) -> Self {
        Self { inner: Arc::clone(&self.inner) }
    }
}

impl<T: Send> NotifySender<T> {
    /// Push an item and wake one consumer. When the ring is full (the
    /// back-pressure) the sender polls it for the host's spin budget,
    /// then parks until a receiver pops an item, which wakes every parked
    /// sender. Returns `Closed(item)` if the hub is shut down, including
    /// while the sender waits for room.
    #[inline]
    pub fn send(&self, mut item: T) -> NotifySendResult<T> {
        let mut polled = false;
        loop {
            if self.inner.shutdown.load(Ordering::Acquire) {
                return NotifySendResult::Closed(item);
            }
            match self.inner.ring.push(item) {
                PushResult::Ok => {
                    wake_one(&self.inner);
                    return NotifySendResult::Ok;
                }
                PushResult::Full(t) => item = t,
            }
            self.inner.wait_for_room(polled);
            polled = true;
        }
    }

    /// Try to send without spinning. Returns `Full(item)` if the
    /// ring is at capacity; `Closed(item)` if shut down; `Ok`
    /// otherwise.
    #[inline]
    pub fn try_send(&self, item: T) -> NotifyTrySendResult<T> {
        if self.inner.shutdown.load(Ordering::Acquire) {
            return NotifyTrySendResult::Closed(item);
        }
        match self.inner.ring.push(item) {
            PushResult::Ok => {
                wake_one(&self.inner);
                NotifyTrySendResult::Ok
            }
            PushResult::Full(t) => NotifyTrySendResult::Full(t),
        }
    }

    /// Signal shutdown via this sender handle.
    pub fn shutdown(&self) {
        self.inner.shutdown.store(true, Ordering::Release);
        wake_all(&self.inner);
    }

    /// Approximate is-empty hint.
    pub fn is_empty(&self) -> bool {
        self.inner.ring.is_empty()
    }
}

/// Single-owner consumer handle. Returned by
/// [`NotifyHub::register_consumer`]; bound to the thread that
/// registered it via the captured `Parker::thread`.
pub struct NotifyReceiver<T: Send> {
    inner: Arc<NotifyInner<T>>,
    parker: Arc<Parker>,
    /// The parker slot this receiver's parker holds, which is the
    /// flag it raises before parking; `None` for a receiver
    /// registered past the hub's slot count.
    slot: Option<usize>,
}

impl<T: Send> NotifyReceiver<T> {
    /// Blocking receive. Returns `Some(t)` on a successful pop;
    /// `None` when the hub is shut down and the ring is drained.
    pub fn recv(&self) -> Option<T> {
        // A consumer of a hub with several is counted while it looks at
        // the ring and while it is parked, which is what a send reads to
        // tell whether to wake anyone. A hub with one wakes its
        // consumer on every send.
        let inner = &self.inner;
        let Some(slot) = self.slot.filter(|_| inner.parked.len() > 1) else {
            return self.recv_alone();
        };
        // Whether this call has been counted looking. A send skips its
        // wake only on a consumer counted looking, so only a pop after a
        // look can owe the items behind it a wake; a pop straight off a
        // busy ring owes the other consumers no wake.
        let mut looked = false;
        loop {
            if let Some(t) = inner.take() {
                if looked {
                    inner.hand_on();
                }
                return Some(t);
            }
            if inner.shutdown.load(Ordering::Acquire) {
                return inner.take();
            }
            let ready = || !inner.ring.is_empty() || inner.shutdown.load(Ordering::Acquire);
            let budget_ns = wait_spin_budget_ns();
            inner.begin_looking();
            looked = true;
            let mut popped = None;
            let seen = if polls(budget_ns) {
                // Consumers that poll all see an item at once. Each look is a
                // pop made while counted looking, so a consumer that loses an
                // item to another stays counted and looks again.
                spin_until(budget_ns, || {
                    popped = inner.take();
                    popped.is_some() || inner.shutdown.load(Ordering::Acquire)
                })
            } else {
                look_between_yields(budget_ns, ready)
            };
            if seen {
                inner.end_looking();
                if let Some(t) = popped {
                    inner.hand_on();
                    return Some(t);
                }
                continue;
            }
            inner.looking_to_parked(slot);
            if !ready() {
                let _unparked = self.parker.park_until(ready);
            }
            inner.withdraw_parked(slot);
        }
    }

    /// Blocking receive for a hub with one consumer, or a receiver past
    /// the hub's slot count: it looks at the ring as [`Self::recv`] does
    /// and then parks, and a send unparks the one slot's consumer whatever
    /// it is doing.
    fn recv_alone(&self) -> Option<T> {
        let inner = &self.inner;
        loop {
            if let Some(t) = inner.take() {
                return Some(t);
            }
            if inner.shutdown.load(Ordering::Acquire) {
                // One last drain attempt in case a push raced the
                // shutdown store.
                return inner.take();
            }
            let ready = || !inner.ring.is_empty() || inner.shutdown.load(Ordering::Acquire);
            let budget_ns = wait_spin_budget_ns();
            let seen = if polls(budget_ns) {
                spin_until(budget_ns, ready)
            } else {
                look_between_yields(budget_ns, ready)
            };
            if seen {
                continue;
            }
            if self.slot.is_none() {
                std::thread::park_timeout(SLOTLESS_LOOK);
                continue;
            }
            if !self.parker.park_until(ready) {
                return inner.take();
            }
        }
    }

    /// Non-blocking try-receive. Returns `Some(t)` on a
    /// successful pop; `None` if the ring is empty.
    #[inline]
    pub fn try_recv(&self) -> Option<T> {
        self.inner.take()
    }
}

impl<T: Send> NotifyInner<T> {
    /// One pop from the ring. A pop that takes an item made room, so it
    /// wakes the senders parked on a full ring.
    #[inline]
    fn take(&self) -> Option<T> {
        match self.ring.pop() {
            PopResult::Ok(t) => {
                self.wake_senders();
                Some(t)
            }
            PopResult::Empty => None,
        }
    }

    /// After a pop, wakes every sender parked on a full ring. A fence
    /// between the pop and this load would cost something for every item,
    /// so there is none. The load can then miss an entry that goes up at
    /// the same moment, while its sender does not see the room yet. The
    /// sender polls the ring after its entry is up and sleeps for at most
    /// [`SENDER_SLEEP`], so it finds that room itself.
    #[inline]
    fn wake_senders(&self) {
        if !self.send_waiters.load(Ordering::Acquire).is_null() {
            self.unpark_senders();
        }
    }

    /// Takes every entry off the stack of parked senders, marks each one
    /// woken and unparks its thread.
    fn unpark_senders(&self) {
        let mut next = self.send_waiters.swap(core::ptr::null_mut(), Ordering::AcqRel);
        while !next.is_null() {
            // SAFETY: every entry on the stack came from `Arc::into_raw`
            // in `add_send_waiter`, which exposes its address, and the
            // swap gave this call the only pointer to each entry it took,
            // so each becomes its `Arc` again exactly once.
            let waiter = unsafe { Arc::from_raw(linked(next)) };
            next = waiter.next.load(Ordering::Relaxed);
            waiter.woken.store(true, Ordering::Release);
            waiter.thread.unpark();
        }
    }

    /// Waits until the full ring has had room, or until the hub is shut
    /// down. A sender that has not polled in this send polls for the budget
    /// first, so a receiver that takes an item within it costs no park.
    #[cold]
    fn wait_for_room(&self, polled: bool) {
        let room =
            || self.ring.len() < self.ring.capacity() || self.shutdown.load(Ordering::Acquire);
        if !polled && spin_until(wait_spin_budget_ns(), room) {
            return;
        }
        // The second poll runs with the entry up. A pop that missed the
        // entry made its room visible long before this poll ends, and a
        // later pop finds the entry.
        let waiter = self.add_send_waiter();
        if spin_until(wait_spin_budget_ns(), room) {
            return;
        }
        while !waiter.woken.load(Ordering::Acquire) && !room() {
            std::thread::park_timeout(SENDER_SLEEP);
        }
    }

    /// Puts an entry for the calling thread on the stack of parked
    /// senders, then fences, and returns the entry, whose `woken` the
    /// receiver that takes it raises.
    fn add_send_waiter(&self) -> Arc<SendWaiter> {
        let waiter = Arc::new(SendWaiter {
            thread: std::thread::current(),
            woken: AtomicBool::new(false),
            next: AtomicPtr::new(core::ptr::null_mut()),
        });
        let entry = Arc::into_raw(Arc::clone(&waiter)).cast_mut();
        entry.expose_provenance();
        let mut head = self.send_waiters.load(Ordering::Relaxed);
        loop {
            waiter.next.store(head, Ordering::Relaxed);
            match self.send_waiters.compare_exchange_weak(
                head,
                entry,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => head = current,
            }
        }
        fence(Ordering::SeqCst);
        waiter
    }

    /// Count the caller as looking at the ring. No fence: the caller
    /// keeps looking, and its move to parked is where the pairing with a
    /// send happens.
    #[inline]
    fn begin_looking(&self) {
        self.waiters.fetch_add(LOOKING_ONE, Ordering::AcqRel);
    }

    /// Stop counting the caller as looking, then fence, so either a send
    /// that read the caller as looking pushed before the caller's next
    /// look at the ring, or the send sees the caller gone and wakes a
    /// parked consumer itself.
    #[inline]
    fn end_looking(&self) {
        self.waiters.fetch_sub(LOOKING_ONE, Ordering::AcqRel);
        fence(Ordering::SeqCst);
    }

    /// Move the caller from looking to parked and raise `slot`'s flag,
    /// then fence, so either a send that pushes after this sees the
    /// caller parked or the caller's next look at the ring sees the push.
    /// The flag goes up before the count moves, so a send that reads the
    /// caller parked finds its flag raised.
    #[inline]
    fn looking_to_parked(&self, slot: usize) {
        self.parked[slot].store(true, Ordering::Release);
        self.waiters
            .fetch_add(PARKED_ONE - LOOKING_ONE, Ordering::AcqRel);
        fence(Ordering::SeqCst);
    }

    /// Lower `slot`'s flag and stop counting the caller parked, unless a
    /// send already has.
    #[inline]
    fn withdraw_parked(&self, slot: usize) {
        if self.parked[slot].swap(false, Ordering::AcqRel) {
            self.waiters.fetch_sub(PARKED_ONE, Ordering::AcqRel);
        }
    }

    /// After a pop that followed a look: when an item is still in the ring
    /// and no consumer is looking, wake a parked one, so items that came
    /// faster than consumers were looking each get one. The caller's last
    /// change to its own count was followed by a fence, which is what
    /// pairs this look at the ring with a send that read the caller as
    /// looking.
    #[inline]
    fn hand_on(&self) {
        if self.ring.is_empty() {
            return;
        }
        let w = self.waiters.load(Ordering::Acquire);
        if looking(w) == 0 && parked(w) > 0 {
            self.wake_parked();
        }
    }

    /// Lower one raised flag, scanning from the round-robin cursor, and
    /// unpark that consumer. Finds none when every parked consumer has
    /// already woken, which leaves each of them about to pop.
    fn wake_parked(&self) {
        let n = self.parked.len();
        let start = self.next_wake.fetch_add(1, Ordering::Relaxed) % n;
        for offset in 0..n {
            let idx = (start + offset) % n;
            let flag = &self.parked[idx];
            if flag.load(Ordering::Relaxed) && flag.swap(false, Ordering::AcqRel) {
                self.waiters.fetch_sub(PARKED_ONE, Ordering::AcqRel);
                if let Some(p) = self.parker_slots[idx].get() {
                    p.unpark();
                }
                return;
            }
        }
    }
}

/// Wake one consumer after a push. A hub with one slot unparks that
/// slot's consumer whatever it is doing, which its park's permit turns
/// into a prompt return. A hub with several wakes nobody while a
/// consumer is looking at the ring, since that consumer takes the item,
/// and nobody when none is parked, since every consumer is then busy and
/// pops when it returns; otherwise it wakes one parked consumer.
#[inline]
fn wake_one<T: Send>(inner: &Arc<NotifyInner<T>>) {
    let n = inner.parker_slots.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        let slot = &inner.parker_slots[0];
        let parker = slot.get().or_else(|| {
            // Pairs with the fence in `register_consumer`.
            fence(Ordering::SeqCst);
            slot.get()
        });
        if let Some(p) = parker {
            p.unpark();
        }
        return;
    }
    // Pairs with the fences in `end_looking` and `looking_to_parked`.
    fence(Ordering::SeqCst);
    let w = inner.waiters.load(Ordering::Acquire);
    if looking(w) > 0 || parked(w) == 0 {
        return;
    }
    inner.wake_parked();
}

/// Wake every registered consumer and every sender parked on a full
/// ring. Used by shutdown.
#[inline]
fn wake_all<T: Send>(inner: &Arc<NotifyInner<T>>) {
    // Between the caller's store to `shutdown` and the reads of the slots.
    // Pairs with the fence in `register_consumer`.
    fence(Ordering::SeqCst);
    for slot in inner.parker_slots.iter() {
        if let Some(p) = slot.get() {
            p.unpark();
        }
    }
    inner.unpark_senders();
}

impl<T: Send> Drop for NotifyInner<T> {
    /// Releases the entries still on the stack of parked senders. A
    /// sender holds the hub while it waits, so no sender is parked on an
    /// entry released here.
    fn drop(&mut self) {
        let mut next = *self.send_waiters.0.get_mut();
        while !next.is_null() {
            // SAFETY: as in `unpark_senders`, each entry came from
            // `Arc::into_raw`, and while the hub drops nothing else
            // gets to the stack.
            let waiter = unsafe { Arc::from_raw(linked(next)) };
            next = waiter.next.load(Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering as O};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn single_send_single_recv_round_trip() {
        let hub = NotifyHub::<u32>::new(8, 1);
        let tx = hub.sender();
        let hub2 = hub.clone();
        let cons = thread::spawn(move || {
            let rx = hub2.register_consumer();
            rx.recv()
        });
        thread::sleep(Duration::from_millis(20));
        assert!(tx.send(42).is_ok());
        assert_eq!(cons.join().expect("consumer"), Some(42));
    }

    #[test]
    fn shutdown_returns_none_after_drain() {
        let hub = NotifyHub::<u32>::new(8, 1);
        let tx = hub.sender();
        let hub2 = hub.clone();
        let cons = thread::spawn(move || {
            let rx = hub2.register_consumer();
            let a = rx.recv();
            let b = rx.recv();
            let c = rx.recv();
            (a, b, c)
        });
        thread::sleep(Duration::from_millis(20));
        assert!(tx.send(1).is_ok());
        assert!(tx.send(2).is_ok());
        hub.shutdown();
        let (a, b, c) = cons.join().expect("consumer");
        assert_eq!(a, Some(1));
        assert_eq!(b, Some(2));
        assert_eq!(c, None, "third recv after shutdown returns None");
    }

    #[test]
    fn mpmc_round_trip_4p_4c() {
        let hub = NotifyHub::<u32>::new(64, 4);
        let total = 4000usize;
        let n_producers = 4;
        let n_consumers = 4;
        let per_producer = (total / n_producers) as u32;

        let consumed = Arc::new(AtomicUsize::new(0));
        let sum = Arc::new(AtomicUsize::new(0));

        let mut cons_handles = Vec::new();
        for _ in 0..n_consumers {
            let hub2 = hub.clone();
            let consumed = Arc::clone(&consumed);
            let sum = Arc::clone(&sum);
            cons_handles.push(thread::spawn(move || {
                let rx = hub2.register_consumer();
                while let Some(v) = rx.recv() {
                    consumed.fetch_add(1, O::Relaxed);
                    sum.fetch_add(v as usize, O::Relaxed);
                }
            }));
        }
        thread::sleep(Duration::from_millis(20));

        let mut prod_handles = Vec::new();
        for p in 0..n_producers {
            let tx = hub.sender();
            prod_handles.push(thread::spawn(move || {
                for i in 0..per_producer {
                    let v = (p as u32) * per_producer + i;
                    while !tx.send(v).is_ok() {}
                }
            }));
        }
        for h in prod_handles {
            h.join().expect("p");
        }
        for _ in 0..200 {
            if consumed.load(O::Relaxed) >= total {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        hub.shutdown();
        for h in cons_handles {
            h.join().expect("c");
        }
        let expected: usize = (0..total).map(|i| i as u32 as usize).sum();
        assert_eq!(consumed.load(O::Relaxed), total);
        assert_eq!(sum.load(O::Relaxed), expected,
            "sum invariant: every pushed value consumed exactly once");
    }

    /// Waits up to five seconds for a sender's entry on the stack of
    /// parked senders.
    fn wait_for_a_parked_sender<T: Send>(hub: &NotifyHub<T>) {
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while hub.inner.send_waiters.load(O::Acquire).is_null() {
            assert!(
                std::time::Instant::now() < deadline,
                "the sender never put an entry on the stack of parked senders"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn a_sender_on_a_full_ring_waits_on_the_stack_until_a_pop_makes_room() {
        let hub = NotifyHub::<u32>::new(2, 1);
        let rx = hub.register_consumer();
        let tx = hub.sender();
        assert!(tx.send(1).is_ok());
        assert!(tx.send(2).is_ok());
        let sent = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let sender = {
            let tx = hub.sender();
            let sent = Arc::clone(&sent);
            thread::spawn(move || {
                let ok = tx.send(3).is_ok();
                sent.store(true, O::SeqCst);
                ok
            })
        };
        wait_for_a_parked_sender(&hub);
        assert!(!sent.load(O::SeqCst), "the sender returned while the ring was full");
        assert_eq!(rx.recv(), Some(1));
        assert!(sender.join().expect("the sender thread"), "the send was refused");
        assert_eq!(rx.recv(), Some(2));
        assert_eq!(rx.recv(), Some(3));
    }

    #[test]
    fn a_sender_waiting_on_a_full_ring_gets_its_item_back_at_shutdown() {
        let hub = NotifyHub::<u32>::new(2, 1);
        let rx = hub.register_consumer();
        let tx = hub.sender();
        assert!(tx.send(1).is_ok());
        assert!(tx.send(2).is_ok());
        let sender = {
            let tx = hub.sender();
            thread::spawn(move || tx.send(3))
        };
        wait_for_a_parked_sender(&hub);
        hub.shutdown();
        assert_eq!(sender.join().expect("the sender thread"), NotifySendResult::Closed(3));
        assert_eq!(rx.recv(), Some(1));
        assert_eq!(rx.recv(), Some(2));
        assert_eq!(rx.recv(), None, "the refused item got into the ring");
    }

    /// Waits for `thread` and fails when it has not ended after 20 seconds.
    fn join_in_time<R>(thread: thread::JoinHandle<R>, what: &str) -> R {
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !thread.is_finished() {
            assert!(std::time::Instant::now() < deadline, "{what} never returned");
            thread::yield_now();
        }
        match thread.join() {
            Ok(value) => value,
            Err(panicked) => std::panic::resume_unwind(panicked),
        }
    }

    #[test]
    fn a_receiver_past_the_slot_count_gets_an_item_and_the_shutdown() {
        let hub = NotifyHub::<u32>::new(4, 1);
        let _slotted = hub.register_consumer();
        let got = Arc::new(AtomicUsize::new(0));
        let past = {
            let (hub, got) = (hub.clone(), Arc::clone(&got));
            thread::spawn(move || {
                let rx = hub.register_consumer();
                while let Some(item) = rx.recv() {
                    got.store(item as usize, O::Release);
                }
            })
        };
        thread::sleep(Duration::from_millis(30));
        assert!(hub.sender().send(7).is_ok(), "the hub is open");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while got.load(O::Acquire) != 7 {
            assert!(std::time::Instant::now() < deadline, "the item was never received");
            thread::yield_now();
        }
        hub.shutdown();
        join_in_time(past, "the receiver past the slot count");
    }

    /// Receivers that register while the hub sends its one item, and shuts
    /// down, each return.
    #[test]
    fn a_receiver_that_registers_during_a_send_or_a_shutdown_is_woken() {
        const ROUNDS: usize = if cfg!(miri) { 6 } else { 400 };
        for round in 0..ROUNDS {
            let slots = 1 + round % 2;
            let hub = NotifyHub::<u32>::new(4, slots);
            let receivers: Vec<_> = (0..slots)
                .map(|_| {
                    let hub = hub.clone();
                    thread::spawn(move || {
                        let rx = hub.register_consumer();
                        core::iter::from_fn(|| rx.recv()).count()
                    })
                })
                .collect();
            for _ in 0..round * 8 {
                std::hint::spin_loop();
            }
            assert!(hub.sender().send(1).is_ok(), "the hub is open");
            hub.shutdown();
            let received: usize = receivers
                .into_iter()
                .map(|receiver| join_in_time(receiver, "a receiver"))
                .sum();
            assert_eq!(received, 1, "round {round}: the item is received once");
        }
    }

    /// Many items through a ring of two slots, the receiver pausing every
    /// 64 items so the sender meets a full ring and parks over and over.
    /// Every item arrives once and in order, so no wake was lost; a lost
    /// one leaves a thread parked, which the deadline turns into a
    /// failure instead of a hang.
    #[test]
    fn a_two_slot_ring_loses_no_wake_between_a_parked_sender_and_its_receiver() {
        const ITEMS: u32 = if cfg!(miri) { 300 } else { 20_000 };
        let hub = NotifyHub::<u32>::new(2, 1);
        let finished = Arc::new(AtomicUsize::new(0));
        let received = Arc::new(AtomicUsize::new(0));
        let consumer = {
            let hub = hub.clone();
            let (finished, received) = (Arc::clone(&finished), Arc::clone(&received));
            thread::spawn(move || {
                let rx = hub.register_consumer();
                let mut expected = 0u32;
                while let Some(v) = rx.recv() {
                    assert_eq!(v, expected, "an item arrived out of order");
                    expected += 1;
                    received.store(expected as usize, O::Release);
                    if v % 64 == 0 {
                        let until = std::time::Instant::now() + Duration::from_micros(200);
                        while std::time::Instant::now() < until {
                            std::hint::spin_loop();
                        }
                    }
                }
                finished.fetch_add(1, O::AcqRel);
            })
        };
        let sender = {
            let hub = hub.clone();
            let finished = Arc::clone(&finished);
            thread::spawn(move || {
                let tx = hub.sender();
                for v in 0..ITEMS {
                    assert!(tx.send(v).is_ok(), "the hub closed before every item was sent");
                }
                hub.shutdown();
                finished.fetch_add(1, O::AcqRel);
            })
        };
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while finished.load(O::Acquire) < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "stalled with {} of {ITEMS} items received",
                received.load(O::Acquire)
            );
            thread::sleep(Duration::from_millis(5));
        }
        sender.join().expect("the sender thread");
        consumer.join().expect("the consumer thread");
        assert_eq!(received.load(O::Acquire), ITEMS as usize);
    }

    /// A consumer pops an item no wake was addressed to, as one in its
    /// spin floor does, and then stays busy, while the consumer that wake
    /// went to finds the ring empty and parks again. The next send's wake
    /// goes to the busy consumer's slot, and the item it is for has to
    /// get to the parked consumer anyway. The busy consumer acts as a
    /// spinning one by polling `try_recv`; an attempt in which the woken
    /// consumer wins the first item instead is repeated:
    /// `cargo test --profile release-test --lib sched::notify_ring::tests::a_wake_on_a_busy_consumer_still_gets_to_a_parked_one -- --ignored --nocapture`
    #[test]
    #[ignore = "stages a stranded item; run by hand"]
    fn a_wake_on_a_busy_consumer_still_gets_to_a_parked_one() {
        use std::sync::atomic::AtomicBool;
        use std::time::Instant;
        const ATTEMPTS: usize = 20;
        let bound = Duration::from_secs(2);
        for attempt in 1..=ATTEMPTS {
            let hub = NotifyHub::<u32>::new(8, 2);
            let tx = hub.sender();
            let a_got = Arc::new(AtomicUsize::new(0));
            let b_got = Arc::new(AtomicUsize::new(0));
            let registered = Arc::new(AtomicUsize::new(0));
            let release = Arc::new(AtomicBool::new(false));
            // A claims slot 0 before B starts, so the first wake is A's.
            let a = {
                let hub = hub.clone();
                let (got, registered) = (Arc::clone(&a_got), Arc::clone(&registered));
                thread::spawn(move || {
                    let rx = hub.register_consumer();
                    registered.fetch_add(1, O::SeqCst);
                    if let Some(v) = rx.recv() {
                        got.store(v as usize, O::SeqCst);
                    }
                })
            };
            while registered.load(O::SeqCst) < 1 {
                thread::yield_now();
            }
            let b = {
                let hub = hub.clone();
                let (got, registered, release) = (
                    Arc::clone(&b_got),
                    Arc::clone(&registered),
                    Arc::clone(&release),
                );
                thread::spawn(move || {
                    let rx = hub.register_consumer();
                    registered.fetch_add(1, O::SeqCst);
                    loop {
                        if let Some(v) = rx.try_recv() {
                            got.store(v as usize, O::SeqCst);
                            break;
                        }
                        if release.load(O::SeqCst) {
                            return;
                        }
                        std::hint::spin_loop();
                    }
                    while !release.load(O::SeqCst) {
                        thread::sleep(Duration::from_millis(1));
                    }
                })
            };
            while registered.load(O::SeqCst) < 2 {
                thread::yield_now();
            }
            thread::sleep(Duration::from_millis(100));
            assert!(tx.send(1).is_ok());
            let start = Instant::now();
            while a_got.load(O::SeqCst) == 0
                && b_got.load(O::SeqCst) == 0
                && start.elapsed() < bound
            {
                thread::yield_now();
            }
            let staged = b_got.load(O::SeqCst) == 1 && a_got.load(O::SeqCst) == 0;
            if staged {
                // A woke to an empty ring; this gives it time to park again.
                thread::sleep(Duration::from_millis(100));
                assert!(tx.send(2).is_ok());
                let start = Instant::now();
                while a_got.load(O::SeqCst) == 0 && start.elapsed() < bound {
                    thread::sleep(Duration::from_millis(1));
                }
            }
            let reached = a_got.load(O::SeqCst) == 2;
            release.store(true, O::SeqCst);
            hub.shutdown();
            a.join().expect("consumer a");
            b.join().expect("consumer b");
            if staged {
                println!(
                    "STRAND hub attempt={attempt} second_item_got_to_parked_consumer={reached} bound_ms={}",
                    bound.as_millis()
                );
                assert!(
                    reached,
                    "the second item stayed queued while consumer A slept, its wake spent on busy consumer B"
                );
                return;
            }
        }
        panic!(
            "in {ATTEMPTS} attempts the woken consumer always won the first item, so the interleaving was never staged"
        );
    }
}
