//! Threads for closures that must start at once, kept between calls.
//!
//! [`run`] runs one closure on a thread of its own and returns without
//! waiting for it. A thread whose closure has ended waits [`KEEP`] for the
//! next one, so a program that gives a device one closure per call wakes a
//! waiting thread at each call. When no thread is waiting, [`run`] starts
//! one, so a closure may block until a later closure has run.
//!
//! Each kept thread has a [`Seat`], and [`SpareThreads`] has one slot for
//! each processor that the process may use. A thread without work puts its
//! seat in an empty slot, and ends when every slot is taken. A caller swaps
//! a seat out of its slot, stores its closure in the seat and wakes the
//! thread. A thread whose time is up takes its own seat out of the slot with
//! a compare-and-swap. The one that took the seat out of the slot is
//! therefore the only one that uses it until the thread puts it back.

use core::cell::UnsafeCell;
use core::ptr;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use crate::sched::host_width::allowed_parallelism;
use crate::sched::set_once::SetOnce;

#[cfg(any(
    feature = "cuda-reference",
    feature = "tpu-jax-reference",
    feature = "wgpu-reference"
))]
mod each_index;

#[cfg(any(
    feature = "cuda-reference",
    feature = "tpu-jax-reference",
    feature = "wgpu-reference"
))]
pub(crate) use each_index::for_each_index;

/// A closure to run once on another thread.
pub(crate) type Work = Box<dyn FnOnce() + Send>;

/// How long a thread without work waits for the next closure before it ends.
const KEEP: Duration = Duration::from_secs(10);

static SPARE: SpareThreads = SpareThreads::new(KEEP);

/// Runs `work` on a thread of its own and returns without waiting for it.
/// The thread may have run other closures before. A panic ends `work` and
/// nothing else.
///
/// When the operating system starts no more threads, `work` has run on the
/// calling thread by the time this returns.
pub(crate) fn run(work: Work) {
    SPARE.run(work);
}

/// One kept thread, as a caller finds it in a slot.
struct Seat {
    /// The closure to run next.
    work: UnsafeCell<Option<Work>>,
    /// True from the moment `work` is stored until the thread has taken it.
    full: AtomicBool,
    /// The thread itself, set before the seat is in a slot.
    thread: SetOnce<Thread>,
}

// SAFETY: `work` is the one field that is not `Sync` by itself. The caller
// that took the seat out of its slot writes it, and the seat's thread reads
// it after `full` has read true, so two threads never use it at once. A
// `Work` is `Send`.
unsafe impl Sync for Seat {}

impl Seat {
    /// A seat that holds the first closure of a thread not yet started.
    fn holding(work: Work) -> Self {
        Self {
            work: UnsafeCell::new(Some(work)),
            full: AtomicBool::new(true),
            thread: SetOnce::new(),
        }
    }

    /// Stores `work` and wakes the thread. Called once by the caller that
    /// took the seat out of its slot.
    fn fill(&self, work: Work) {
        // SAFETY: the seat is out of its slot and `full` is false, so this
        // call alone uses the cell.
        unsafe { *self.work.get() = Some(work) };
        self.full.store(true, Ordering::Release);
        self.thread
            .get()
            .expect("a seat in a slot has its thread set")
            .unpark();
    }

    /// Takes the closure out. Called when `full` has read true, by the
    /// seat's thread, or by the caller that failed to start that thread.
    fn empty(&self) -> Work {
        // SAFETY: `full` is true, so the closure is stored, and the next
        // write follows only after this thread has put the seat in a slot.
        let work = unsafe { (*self.work.get()).take() };
        self.full.store(false, Ordering::Relaxed);
        work.expect("a full seat holds a closure")
    }
}

/// Runs `work` to its end. The panic hook has printed the message of a panic
/// by the time this returns.
fn run_to_its_end(work: Work) {
    drop(panic::catch_unwind(AssertUnwindSafe(work)));
}

/// The kept threads of one table of slots.
struct SpareThreads {
    keep: Duration,
    /// One seat of a waiting thread each, or null. A pointer in a slot owns
    /// one count of its `Arc`.
    slots: SetOnce<Box<[AtomicPtr<Seat>]>>,
}

impl SpareThreads {
    const fn new(keep: Duration) -> Self {
        Self {
            keep,
            slots: SetOnce::new(),
        }
    }

    fn slots(&self) -> &[AtomicPtr<Seat>] {
        self.slots.get_or_build(|| {
            (0..allowed_parallelism())
                .map(|_| AtomicPtr::new(ptr::null_mut()))
                .collect()
        })
    }

    fn run(&'static self, work: Work) {
        match self.take_waiting() {
            Some(seat) => seat.fill(work),
            None => self.start(work),
        }
    }

    /// Takes the first waiting thread's seat out of its slot.
    fn take_waiting(&self) -> Option<Arc<Seat>> {
        self.slots().iter().find_map(|slot| {
            if slot.load(Ordering::Relaxed).is_null() {
                return None;
            }
            let seat = slot.swap(ptr::null_mut(), Ordering::Acquire);
            // SAFETY: a pointer in a slot came from `Arc::into_raw` in
            // `offer`, and the swap has moved its count to this call.
            (!seat.is_null()).then(|| unsafe { Arc::from_raw(seat) })
        })
    }

    /// Starts a thread whose first closure is `work`.
    fn start(&'static self, work: Work) {
        let seat = Arc::new(Seat::holding(work));
        let of_thread = Arc::clone(&seat);
        let started = thread::Builder::new()
            .name("flynnel-spare".into())
            .spawn(move || self.serve(&of_thread));
        if let Err(error) = started {
            notice!(
                "[flynnel] the system started no thread for a closure, so the calling thread runs it: {error}"
            );
            run_to_its_end(seat.empty());
        }
    }

    /// The body of a kept thread: runs the closure in `seat`, then waits for
    /// the next one, until none comes within `keep`.
    fn serve(&self, seat: &Arc<Seat>) {
        seat.thread.get_or_build(thread::current);
        loop {
            run_to_its_end(seat.empty());
            match self.offer(seat) {
                Some(slot) if self.wait(seat, slot) => {}
                _ => return,
            }
        }
    }

    /// Puts `seat` in the first empty slot and returns that slot, or `None`
    /// when every slot is taken.
    fn offer(&self, seat: &Arc<Seat>) -> Option<&AtomicPtr<Seat>> {
        let mine = Arc::into_raw(Arc::clone(seat)).cast_mut();
        let taken = self.slots().iter().find(|slot| {
            slot.load(Ordering::Relaxed).is_null()
                && slot
                    .compare_exchange(
                        ptr::null_mut(),
                        mine,
                        Ordering::Release,
                        Ordering::Relaxed,
                    )
                    .is_ok()
        });
        if taken.is_none() {
            // SAFETY: no slot holds `mine`, so its count is still this
            // call's.
            drop(unsafe { Arc::from_raw(mine) });
        }
        taken
    }

    /// Waits until a caller has stored a closure in `seat`, which is in
    /// `slot`. Returns false when none came within `keep`; the seat is then
    /// out of the slot.
    fn wait(&self, seat: &Arc<Seat>, slot: &AtomicPtr<Seat>) -> bool {
        let began = Instant::now();
        while !seat.full.load(Ordering::Acquire) {
            let left = self.keep.saturating_sub(began.elapsed());
            if !left.is_zero() {
                thread::park_timeout(left);
                continue;
            }
            let mine = Arc::as_ptr(seat).cast_mut();
            if slot
                .compare_exchange(mine, ptr::null_mut(), Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                // SAFETY: `slot` held the count that `offer` put in it, and
                // the exchange has moved it to this call.
                drop(unsafe { Arc::from_raw(mine) });
                return false;
            }
            // A caller has taken the seat and is about to fill it.
            while !seat.full.load(Ordering::Acquire) {
                thread::park();
            }
        }
        true
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicU32;
    use std::cell::Cell;
    use std::sync::mpsc;
    use std::thread::ThreadId;

    const PATIENCE: Duration = Duration::from_secs(20);

    impl SpareThreads {
        fn waiting(&self) -> usize {
            self.slots()
                .iter()
                .filter(|slot| !slot.load(Ordering::Relaxed).is_null())
                .count()
        }

        /// Waits until `n` threads are in a slot.
        fn settle(&self, n: usize) {
            let began = Instant::now();
            while self.waiting() != n {
                assert!(
                    began.elapsed() < PATIENCE,
                    "{} threads wait, not {n}",
                    self.waiting()
                );
                thread::yield_now();
            }
        }

        /// The thread that runs one closure.
        fn runner(&'static self) -> ThreadId {
            let (tx, rx) = mpsc::channel();
            self.run(Box::new(move || {
                tx.send(thread::current().id()).expect("the test waits for the id");
            }));
            rx.recv_timeout(PATIENCE).expect("the closure ran")
        }
    }

    #[test]
    fn one_thread_runs_closures_that_follow_each_other() {
        static THREADS: SpareThreads = SpareThreads::new(PATIENCE);
        let first = THREADS.runner();
        assert_ne!(first, thread::current().id());
        for _ in 0..20 {
            THREADS.settle(1);
            assert_eq!(THREADS.runner(), first);
        }
    }

    #[test]
    fn a_closure_may_wait_for_a_later_one() {
        static THREADS: SpareThreads = SpareThreads::new(PATIENCE);
        let (early_tx, early_rx) = mpsc::channel();
        let (late_tx, late_rx) = mpsc::channel();
        THREADS.run(Box::new(move || {
            let from_later: u32 = late_rx.recv_timeout(PATIENCE).expect("the later closure ran");
            early_tx.send(from_later + 1).expect("the test waits for the sum");
        }));
        THREADS.run(Box::new(move || {
            late_tx.send(41).expect("the earlier closure waits");
        }));
        assert_eq!(early_rx.recv_timeout(PATIENCE), Ok(42));
    }

    #[test]
    fn a_thread_ends_when_no_closure_comes_in_time() {
        static THREADS: SpareThreads = SpareThreads::new(Duration::from_millis(1));
        thread_local! {
            /// Dropped when the thread ends, which closes the channel.
            static UNTIL_THE_END: Cell<Option<mpsc::Sender<()>>> = const { Cell::new(None) };
        }
        let (tx, rx) = mpsc::channel();
        THREADS.run(Box::new(move || UNTIL_THE_END.set(Some(tx))));
        assert_eq!(
            rx.recv_timeout(PATIENCE),
            Err(mpsc::RecvTimeoutError::Disconnected)
        );
        assert_eq!(THREADS.waiting(), 0);
    }

    #[test]
    fn no_closure_is_lost_when_threads_end_as_callers_take_them() {
        static THREADS: SpareThreads = SpareThreads::new(Duration::from_micros(50));
        static RAN: AtomicU32 = AtomicU32::new(0);
        const CALLERS: u32 = 4;
        const EACH: u32 = 500;
        thread::scope(|scope| {
            for _ in 0..CALLERS {
                scope.spawn(|| {
                    for at in 0..EACH {
                        THREADS.run(Box::new(|| {
                            RAN.fetch_add(1, Ordering::Relaxed);
                        }));
                        if at % 8 == 0 {
                            thread::sleep(Duration::from_micros(50));
                        }
                    }
                });
            }
        });
        let began = Instant::now();
        while RAN.load(Ordering::Relaxed) != CALLERS * EACH {
            assert!(began.elapsed() < PATIENCE, "{} ran", RAN.load(Ordering::Relaxed));
            thread::yield_now();
        }
        THREADS.settle(0);
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn a_panic_ends_its_closure_and_not_the_thread() {
        static THREADS: SpareThreads = SpareThreads::new(PATIENCE);
        let first = THREADS.runner();
        THREADS.settle(1);
        THREADS.run(Box::new(|| panic!("a closure that panics")));
        THREADS.settle(1);
        assert_eq!(THREADS.runner(), first);
    }
}
