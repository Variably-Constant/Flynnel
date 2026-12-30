//! One value used by one thread at a time, with no thread waiting to
//! acquire it: a free value is taken by compare-exchange and called on
//! the caller's thread; a held one queues the call for the value's own
//! thread, and the caller waits only for its reply. A release checks the
//! queue after letting go, so no queued call is stranded.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicPtr, AtomicU8, Ordering, fence};
use std::panic::{self, AssertUnwindSafe};
use std::thread::{self, Thread};
use std::time::Duration;

use flynnel::sched::injector::{Injector, InjectorSteal};

/// No thread holds the value.
const FREE: u8 = 0;
/// A caller holds the value for its own call.
const CALLER: u8 = 1;
/// The owning thread holds the value and is running the queue.
const OWNER: u8 = 2;

/// How many calls the queue takes before a queuing caller waits for room.
const QUEUE_CAPACITY: usize = 256;

/// How long a queued caller sleeps between two looks while the value has no
/// owning thread to run its call.
const OWNERLESS_LOOK: Duration = Duration::from_millis(1);

/// A value, its owning thread and the calls queued for it.
pub(crate) struct Delegated<T: Send + 'static> {
    /// [`FREE`], [`CALLER`] or [`OWNER`]: the one thread that may use
    /// `value`.
    state: AtomicU8,
    value: UnsafeCell<T>,
    /// Calls for the owning thread, in arrival order: null until the
    /// first queued call builds it. Racing builders each make one, the
    /// first published is the one used and the others free theirs.
    queue: AtomicPtr<Injector<Queued<T>>>,
    /// The owning thread's handle: null until the call that claimed its
    /// start has spawned it.
    owner: AtomicPtr<Thread>,
    /// Whether a call has claimed the owning thread's start.
    owner_claimed: AtomicBool,
    /// Name the owning thread runs under.
    name: &'static str,
    /// Calls made on the calling thread and calls the owning thread ran,
    /// for the tests that check which way a call went.
    #[cfg(test)]
    direct: core::sync::atomic::AtomicU64,
    #[cfg(test)]
    queued: core::sync::atomic::AtomicU64,
}

// SAFETY: `value` is used only by the thread `state` names. A thread
// takes the value with a compare-exchange that acquires and gives it back
// with a store that releases, so no two threads touch it at once and each
// sees what the previous holder wrote. A value used from several
// threads in turn needs only that it can move between them.
unsafe impl<T: Send + 'static> Sync for Delegated<T> {}

/// One queued call: the caller's job, on the caller's stack, and the
/// function that runs it against the value.
struct Queued<T> {
    job: *const (),
    run: unsafe fn(*const (), &mut T),
}

// SAFETY: the job pointer is followed only by the owning thread, while
// the caller that owns the job waits on it, and the closure and result it
// points to are `Send` by the bounds on `Delegated::with`.
unsafe impl<T> Send for Queued<T> {}

/// A call waiting for the owning thread, and the slot its outcome goes to.
struct Job<F, R> {
    call: UnsafeCell<Option<F>>,
    outcome: UnsafeCell<Option<thread::Result<R>>>,
    done: AtomicBool,
    waiter: Thread,
}

/// Run a queued job against `value` and wake its caller.
///
/// # Safety
///
/// `job` points to a `Job<F, R>` whose caller waits on `done` and does not
/// leave the frame holding it until `done` is set, and this runs once.
unsafe fn run_job<T, F, R>(job: *const (), value: &mut T)
where
    F: FnOnce(&mut T) -> R,
{
    // SAFETY: as the function's contract states.
    let job = unsafe { &*(job as *const Job<F, R>) };
    // SAFETY: the job is used by this thread alone until `done` is set.
    let call = unsafe { (*job.call.get()).take() };
    let outcome = match call {
        Some(call) => panic::catch_unwind(AssertUnwindSafe(|| call(value))),
        None => Err(Box::new("a queued call was run twice") as Box<dyn std::any::Any + Send>),
    };
    // SAFETY: as above; the caller reads it only after `done`.
    unsafe { *job.outcome.get() = Some(outcome) };
    // Cloned before `done` is set, because the caller's frame may be gone
    // the moment it is.
    let waiter = job.waiter.clone();
    job.done.store(true, Ordering::Release);
    waiter.unpark();
}

/// Opens a claimed start again when dropped, which happens only when the
/// start unwinds.
struct Reopen<'a>(&'a AtomicBool);

impl Drop for Reopen<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

impl<T: Send + 'static> Drop for Delegated<T> {
    fn drop(&mut self) {
        let queue = *self.queue.get_mut();
        if !queue.is_null() {
            // SAFETY: published from `Box::into_raw`, and `&mut self` means
            // no reference to it remains.
            drop(unsafe { Box::from_raw(queue) });
        }
        let owner = *self.owner.get_mut();
        if !owner.is_null() {
            // SAFETY: as for the queue.
            drop(unsafe { Box::from_raw(owner) });
        }
    }
}

/// The value, held by a caller until this drops, including by an unwind.
struct Held<T: Send + 'static>(&'static Delegated<T>);

impl<T: Send + 'static> Drop for Held<T> {
    fn drop(&mut self) {
        self.0.release();
    }
}

impl<T: Send + 'static> Delegated<T> {
    /// `value`, held by nobody, with its owning thread named `name` once
    /// it starts.
    pub(crate) const fn new(value: T, name: &'static str) -> Self {
        Self {
            state: AtomicU8::new(FREE),
            value: UnsafeCell::new(value),
            queue: AtomicPtr::new(core::ptr::null_mut()),
            owner: AtomicPtr::new(core::ptr::null_mut()),
            owner_claimed: AtomicBool::new(false),
            name,
            #[cfg(test)]
            direct: core::sync::atomic::AtomicU64::new(0),
            #[cfg(test)]
            queued: core::sync::atomic::AtomicU64::new(0),
        }
    }

    /// Run `call` against the value: on this thread when it is free, or on
    /// the owning thread, in arrival order, when another call holds it. A
    /// panic in `call` gets to this caller either way, and the value is
    /// let go as the panic left it.
    pub(crate) fn with<R, F>(&'static self, call: F) -> R
    where
        F: FnOnce(&mut T) -> R + Send,
        R: Send,
    {
        // Read before the compare-exchange, so a caller that finds the
        // value held writes no line every waiting caller shares.
        if self.state.load(Ordering::Relaxed) == FREE
            && self
                .state
                .compare_exchange(FREE, CALLER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            let held = Held(self);
            #[cfg(test)]
            self.direct.fetch_add(1, Ordering::Relaxed);
            // SAFETY: CALLER gives this thread the value alone until
            // `held` releases it.
            let out = call(unsafe { &mut *self.value.get() });
            drop(held);
            return out;
        }
        let job = Job {
            call: UnsafeCell::new(Some(call)),
            outcome: UnsafeCell::new(None),
            done: AtomicBool::new(false),
            waiter: thread::current(),
        };
        let owner = self.owner();
        self.queue().push(Queued {
            job: &job as *const Job<F, R> as *const (),
            run: run_job::<T, F, R>,
        });
        // Against the fence in `release`: either this thread finds the
        // value free and hands it over, or the holder's release finds this
        // call queued and does. A handle still unpublished after the fence
        // belongs to a start another call holds, which can fail, so until
        // there is an owning thread this thread runs the queue itself
        // whenever it finds the value free.
        fence(Ordering::SeqCst);
        if let Some(owner) = owner.or_else(|| self.published_owner()) {
            self.hand_over(owner);
        }
        while !job.done.load(Ordering::Acquire) {
            if self.published_owner().is_some() {
                thread::park();
            } else {
                self.run_queue_if_free();
                thread::park_timeout(OWNERLESS_LOOK);
            }
        }
        // SAFETY: `done` was stored after the one write, and only this
        // thread reads.
        match unsafe { (*job.outcome.get()).take() } {
            Some(Ok(out)) => out,
            Some(Err(payload)) => panic::resume_unwind(payload),
            None => panic!("a queued call was marked done with no outcome"),
        }
    }

    /// Runs the queued calls, in arrival order, on this thread when the
    /// value is free; does nothing when another thread holds it.
    fn run_queue_if_free(&'static self) {
        if self
            .state
            .compare_exchange(FREE, CALLER, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let held = Held(self);
        // SAFETY: CALLER gives this thread the value alone until `held`
        // releases it.
        let value = unsafe { &mut *self.value.get() };
        while let InjectorSteal::Success(queued) = self.queue().steal() {
            // SAFETY: the job's caller waits on it until this sets `done`,
            // and a queued call is stolen once.
            unsafe { (queued.run)(queued.job, value) };
        }
        drop(held);
    }

    /// The published queue, if any call has built it.
    fn published_queue(&self) -> Option<&Injector<Queued<T>>> {
        // SAFETY: a published queue is freed only by `drop`, which no
        // shared reference outlives.
        unsafe { self.queue.load(Ordering::Acquire).as_ref() }
    }

    fn queue(&self) -> &Injector<Queued<T>> {
        if let Some(queue) = self.published_queue() {
            return queue;
        }
        let fresh = Box::into_raw(Box::new(Injector::with_capacity(QUEUE_CAPACITY)));
        match self
            .queue
            .compare_exchange(core::ptr::null_mut(), fresh, Ordering::AcqRel, Ordering::Acquire)
        {
            // SAFETY: the exchange published `fresh`, freed only by `drop`.
            Ok(_) => unsafe { &*fresh },
            Err(first) => {
                // SAFETY: the exchange failed, so `fresh` was never published
                // and this call alone holds it; `first` was published as
                // `fresh` would have been.
                drop(unsafe { Box::from_raw(fresh) });
                unsafe { &*first }
            }
        }
    }

    /// The owning thread's handle, once the call that started it has
    /// published it.
    fn published_owner(&self) -> Option<&Thread> {
        // SAFETY: a published handle is freed only by `drop`, which no
        // shared reference outlives.
        unsafe { self.owner.load(Ordering::Acquire).as_ref() }
    }

    /// The owning thread, started by the call that claims its start.
    /// `None` while another call holds the start and has not published
    /// the handle; a start that panics opens the claim again.
    fn owner(&'static self) -> Option<&'static Thread> {
        if let Some(owner) = self.published_owner() {
            return Some(owner);
        }
        if self.owner_claimed.swap(true, Ordering::AcqRel) {
            return self.published_owner();
        }
        let reopen = Reopen(&self.owner_claimed);
        let handle = thread::Builder::new()
            .name(self.name.to_string())
            .spawn(move || self.serve())
            .unwrap_or_else(|e| panic!("{} could not start: {e}", self.name))
            .thread()
            .clone();
        core::mem::forget(reopen);
        let fresh = Box::into_raw(Box::new(handle));
        self.owner.store(fresh, Ordering::Release);
        // SAFETY: just published, freed only by `drop`.
        Some(unsafe { &*fresh })
    }

    /// Let the value go, and pass it to the owning thread when a call is
    /// queued.
    fn release(&'static self) {
        self.state.store(FREE, Ordering::Release);
        fence(Ordering::SeqCst);
        if let Some(queue) = self.published_queue()
            && !queue.is_empty()
            && let Some(owner) = self.owner()
        {
            self.hand_over(owner);
        }
    }

    /// Give a free value to the owning thread and wake it; a value already
    /// held is left to its holder, whose release looks at the queue.
    fn hand_over(&self, owner: &Thread) {
        if self.state.load(Ordering::Relaxed) == FREE
            && self
                .state
                .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            owner.unpark();
        }
    }

    /// The owning thread: parked until it receives the value, then
    /// running queued calls in arrival order, and letting the value go
    /// once the queue is empty; a call queued meanwhile takes the value
    /// straight back.
    fn serve(&'static self) {
        loop {
            while self.state.load(Ordering::Acquire) != OWNER {
                thread::park();
            }
            loop {
                {
                    // SAFETY: OWNER gives this thread the value alone
                    // until it stores FREE below.
                    let value = unsafe { &mut *self.value.get() };
                    while let InjectorSteal::Success(queued) = self.queue().steal() {
                        #[cfg(test)]
                        self.queued.fetch_add(1, Ordering::Relaxed);
                        // SAFETY: the job's caller waits on it until this
                        // sets `done`, and a queued call is stolen once.
                        unsafe { (queued.run)(queued.job, value) };
                    }
                }
                self.state.store(FREE, Ordering::Release);
                fence(Ordering::SeqCst);
                if self.queue().is_empty()
                    || self
                        .state
                        .compare_exchange(FREE, OWNER, Ordering::Acquire, Ordering::Relaxed)
                        .is_err()
                {
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Delegated;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    #[test]
    fn every_increment_from_every_thread_lands() {
        static CELL: Delegated<u64> = Delegated::new(0, "delegated-test-increments");
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..10_000 {
                        CELL.with(|v| *v += 1);
                    }
                });
            }
        });
        assert_eq!(CELL.with(|v| *v), 80_000);
    }

    #[test]
    fn a_call_made_while_the_value_is_held_runs_on_the_owning_thread() {
        static CELL: Delegated<Vec<u32>> = Delegated::new(Vec::new(), "delegated-test-queued");
        let entered = Arc::new(AtomicBool::new(false));
        let let_go = Arc::new(AtomicBool::new(false));
        let holder = {
            let entered = Arc::clone(&entered);
            let let_go = Arc::clone(&let_go);
            std::thread::spawn(move || {
                CELL.with(|v| {
                    entered.store(true, Ordering::Release);
                    while !let_go.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    v.push(1);
                    std::thread::current().id()
                })
            })
        };
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let waiter = std::thread::spawn(|| CELL.with(|v| {
            v.push(2);
            std::thread::current().id()
        }));
        // The waiter has queued once the owning thread exists; give it the
        // moment it needs to push, then let the holder finish.
        while CELL.published_owner().is_none() {
            std::thread::yield_now();
        }
        let_go.store(true, Ordering::Release);
        let held_on = holder.join().expect("the holder");
        let ran_on = waiter.join().expect("the waiter");
        assert_ne!(held_on, ran_on, "the queued call ran on another thread than the holder's");
        assert_eq!(
            Some(ran_on),
            CELL.published_owner().map(std::thread::Thread::id),
            "and that thread is the owning one"
        );
        assert_eq!(CELL.with(|v| v.clone()), vec![1, 2], "the queued call ran after the holder's");
        assert!(CELL.queued.load(Ordering::Relaxed) >= 1, "a call went through the queue");
        assert!(CELL.direct.load(Ordering::Relaxed) >= 1, "and the holder's went direct");
    }

    /// The claim is taken here and never followed by a start, as when the
    /// start of the owning thread fails in another call.
    #[test]
    fn a_queued_call_returns_when_the_owning_thread_never_starts() {
        static CELL: Delegated<u32> = Delegated::new(0, "delegated-test-ownerless");
        CELL.owner_claimed.store(true, Ordering::Release);
        let (entered, let_go) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let holder = {
            let (entered, let_go) = (Arc::clone(&entered), Arc::clone(&let_go));
            std::thread::spawn(move || {
                CELL.with(|v| {
                    entered.store(true, Ordering::Release);
                    while !let_go.load(Ordering::Acquire) {
                        std::thread::sleep(Duration::from_millis(1));
                    }
                    *v += 1;
                });
            })
        };
        while !entered.load(Ordering::Acquire) {
            std::thread::yield_now();
        }
        let waiter = std::thread::spawn(|| {
            CELL.with(|v| {
                *v += 1;
                *v
            })
        });
        while CELL.published_queue().is_none_or(|queue| queue.is_empty()) {
            std::thread::yield_now();
        }
        let_go.store(true, Ordering::Release);
        holder.join().expect("the holder");
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        while !waiter.is_finished() {
            assert!(std::time::Instant::now() < deadline, "the queued call never returned");
            std::thread::yield_now();
        }
        assert_eq!(waiter.join().expect("the waiter"), 2);
    }

    #[test]
    fn a_panic_in_a_call_gets_to_its_caller_and_leaves_the_value_usable() {
        static CELL: Delegated<u32> = Delegated::new(1, "delegated-test-panic");
        let outcome = std::thread::spawn(|| {
            CELL.with(|v| {
                *v = 2;
                panic!("a call that panics");
            })
        })
        .join();
        assert!(outcome.is_err(), "the panic got to the caller");
        assert_eq!(CELL.with(|v| *v), 2, "the value was let go as the panic left it");
    }
}
