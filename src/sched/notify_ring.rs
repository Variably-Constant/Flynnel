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
//!   one load of the waiter counts decide: a consumer looking at the
//!   ring will take the item, so nothing is woken; with none looking
//!   and one parked, a scan from the round-robin cursor lowers a
//!   parked consumer's flag and unparks it. No `Mutex`, no spinlock.
//! - **Recv**: `FlynnelRing::pop` first; on `Empty`, a consumer of
//!   a hub with several counts itself as looking and polls the ring
//!   for a few yields, then counts itself parked, raises its flag,
//!   fences, looks once more and parks. A consumer that pops an item
//!   and still sees one in the ring wakes a parked consumer when
//!   none is looking.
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
//! All state behind `AtomicU64` / `AtomicBool` / `AtomicUsize`
//! with Acquire / Release / Relaxed ordering. A consumer parks in
//! `std::thread::park` on every host, never in a monitor wait: an
//! idle consumer has to give its processor back, and a monitor wait
//! keeps it.

#![allow(clippy::missing_errors_doc)]

use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::Arc;

use crate::sched::set_once::SetOnce;

use crate::sched::flynnel_ring::{FlynnelRing, PopResult, PushResult};
use crate::sched::sleep::{Parker, WaitStrategy};

/// Yields a consumer spends looking at an empty ring before it parks.
const RECV_SPIN_ROUNDS: u32 = 8;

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
        // A consumer of a hub with several does its own looking, so it
        // can be counted while it does; its parker only parks.
        let spin_rounds = if n > 1 { 0 } else { RECV_SPIN_ROUNDS };
        let parker = Arc::new(Parker::with_strategy(spin_rounds, WaitStrategy::StdPark));
        let raw = self.inner.register_next.fetch_add(1, Ordering::Relaxed);
        let idx = raw % n;
        // A slot keeps the parker set first. A caller that registers
        // more consumers than the hub has slots gets a receiver whose
        // parker no producer wakes, so that receiver holds no slot and
        // never announces itself.
        let slot = self.inner.parker_slots[idx]
            .set(Arc::clone(&parker))
            .is_ok()
            .then_some(idx);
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
    /// // The stage that owns the hub hands it to the guard, so the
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
    /// Push an item + wake one consumer (round-robin). Spins
    /// via `spin_loop` if the ring is at capacity (back-pressure).
    /// Returns `Closed(item)` if the hub is shut down.
    #[inline]
    pub fn send(&self, mut item: T) -> NotifySendResult<T> {
        if self.inner.shutdown.load(Ordering::Acquire) {
            return NotifySendResult::Closed(item);
        }
        loop {
            match self.inner.ring.push(item) {
                PushResult::Ok => {
                    wake_one(&self.inner);
                    return NotifySendResult::Ok;
                }
                PushResult::Full(t) => {
                    if self.inner.shutdown.load(Ordering::Acquire) {
                        return NotifySendResult::Closed(t);
                    }
                    item = t;
                    core::hint::spin_loop();
                }
            }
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
        // decide whether to wake anyone. A hub with one wakes its
        // consumer on every send.
        let inner = &self.inner;
        let Some(slot) = self.slot.filter(|_| inner.parked.len() > 1) else {
            return self.recv_alone();
        };
        // Whether this call has been counted looking. A send skips its
        // wake only on a consumer counted looking, so only a pop after a
        // look can owe the items behind it a wake; a pop straight off a
        // busy ring owes nothing and pays nothing.
        let mut looked = false;
        loop {
            if let PopResult::Ok(t) = inner.ring.pop() {
                if looked {
                    inner.hand_on();
                }
                return Some(t);
            }
            if inner.shutdown.load(Ordering::Acquire) {
                return match inner.ring.pop() {
                    PopResult::Ok(t) => Some(t),
                    PopResult::Empty => None,
                };
            }
            let ready = || !inner.ring.is_empty() || inner.shutdown.load(Ordering::Acquire);
            inner.begin_looking();
            looked = true;
            let mut seen = false;
            for _ in 0..RECV_SPIN_ROUNDS {
                if ready() {
                    seen = true;
                    break;
                }
                std::thread::yield_now();
            }
            if seen {
                inner.end_looking();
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
    /// the hub's slot count: its parker spins its own floor, and a send
    /// unparks the one slot's consumer whatever it is doing.
    fn recv_alone(&self) -> Option<T> {
        let inner = &self.inner;
        loop {
            if let PopResult::Ok(t) = inner.ring.pop() {
                return Some(t);
            }
            if inner.shutdown.load(Ordering::Acquire) {
                // One last drain attempt in case a push raced the
                // shutdown store.
                return match inner.ring.pop() {
                    PopResult::Ok(t) => Some(t),
                    PopResult::Empty => None,
                };
            }
            let ready = self
                .parker
                .park_until(|| !inner.ring.is_empty() || inner.shutdown.load(Ordering::Acquire));
            if !ready {
                return match inner.ring.pop() {
                    PopResult::Ok(t) => Some(t),
                    PopResult::Empty => None,
                };
            }
        }
    }

    /// Non-blocking try-receive. Returns `Some(t)` on a
    /// successful pop; `None` if the ring is empty.
    #[inline]
    pub fn try_recv(&self) -> Option<T> {
        match self.inner.ring.pop() {
            PopResult::Ok(t) => Some(t),
            PopResult::Empty => None,
        }
    }
}

impl<T: Send> NotifyInner<T> {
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
        if let Some(p) = inner.parker_slots[0].get() {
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

/// Wake every registered consumer. Used by shutdown.
#[inline]
fn wake_all<T: Send>(inner: &Arc<NotifyInner<T>>) {
    for slot in inner.parker_slots.iter() {
        if let Some(p) = slot.get() {
            p.unpark();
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

    /// A consumer pops an item no wake was addressed to, as one in its
    /// spin floor does, and then stays busy, while the consumer that wake
    /// went to finds the ring empty and parks again. The next send's wake
    /// goes to the busy consumer's slot, and the item it carries has to
    /// reach the parked consumer anyway. The busy consumer stands in for a
    /// spinning one by polling `try_recv`; an attempt in which the woken
    /// consumer wins the first item instead is repeated:
    /// `cargo test --profile release-test --lib sched::notify_ring::tests::a_wake_on_a_busy_consumer_still_reaches_a_parked_one -- --ignored --nocapture`
    #[test]
    #[ignore = "stages a stranded item; run by hand"]
    fn a_wake_on_a_busy_consumer_still_reaches_a_parked_one() {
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
                    "STRAND hub attempt={attempt} second_item_reached_parked_consumer={reached} bound_ms={}",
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
