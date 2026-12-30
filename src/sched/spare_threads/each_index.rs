//! A parallel loop on kept threads, for the backends whose loops do not run
//! on the pool.

use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::panic::{self, AssertUnwindSafe};
use std::sync::Arc;
use std::thread::{self, Thread};

use super::{SPARE, SpareThreads};
use crate::sched::host_width::allowed_parallelism;

/// The body of [`for_each_index`], which may borrow from the caller.
type Body<'a> = dyn Fn(u32) + Send + Sync + 'a;

/// Calls `body(i)` once for each `i` in `0..count` and returns when every
/// call has returned. The indexes are divided evenly among as many threads
/// as the process has processors, one of them the calling thread, and all
/// the threads start at once.
///
/// # Panics
///
/// Panics when `body` has panicked, after every thread has ended its part.
pub(crate) fn for_each_index(count: u32, body: &Body<'_>) {
    SPARE.for_each_index(count, body);
}

impl SpareThreads {
    fn for_each_index(&'static self, count: u32, body: &Body<'_>) {
        if count == 0 {
            return;
        }
        let threads = u32::try_from(allowed_parallelism())
            .map_or(count, |allowed| allowed.clamp(1, count));
        let part = count.div_ceil(threads);
        let others = count.div_ceil(part) - 1;
        let run_part = move |body: &Body<'_>, at: u32| {
            let start = at * part;
            (start..start.saturating_add(part).min(count)).for_each(body);
        };

        let parts = Arc::new(Parts {
            left: AtomicU32::new(others),
            panicked: AtomicBool::new(false),
            caller: thread::current(),
        });
        // SAFETY: only the lifetime changes, and only of a raw pointer.
        let body_address = unsafe {
            core::mem::transmute::<*const Body<'_>, *const Body<'static>>(core::ptr::from_ref(body))
        };
        for at in 1..=others {
            let parts = Arc::clone(&parts);
            let body = BodyAddress(body_address);
            self.run(Box::new(move || {
                // SAFETY: the reference ends with `run_part`, before this
                // closure takes itself off `left`, and the call that owns
                // the body neither returns nor unwinds before `left` has
                // read zero.
                let run = AssertUnwindSafe(|| run_part(unsafe { body.get() }, at));
                parts.end(panic::catch_unwind(run));
            }));
        }
        let mine = panic::catch_unwind(AssertUnwindSafe(|| run_part(body, 0)));
        while parts.left.load(Ordering::Acquire) != 0 {
            thread::park();
        }
        if let Err(payload) = mine {
            panic::resume_unwind(payload);
        }
        assert!(
            !parts.panicked.load(Ordering::Relaxed),
            "the body of a parallel loop panicked on another thread"
        );
    }
}

/// The address of a loop's body, for a closure that still runs when it has
/// told the caller that its part is done. A reference in such a closure would
/// have to stay valid until the closure returns, and the caller may free the
/// body before that.
struct BodyAddress(*const Body<'static>);

// SAFETY: a `Body` is `Sync`, so any thread may use it.
unsafe impl Send for BodyAddress {}

impl BodyAddress {
    /// # Safety
    ///
    /// The body lives as long as the reference is used.
    unsafe fn get(&self) -> &Body<'static> {
        // SAFETY: this function's contract.
        unsafe { &*self.0 }
    }
}

/// One call of [`for_each_index`], as the parts on other threads see it.
struct Parts {
    /// The parts that have not ended.
    left: AtomicU32,
    panicked: AtomicBool,
    caller: Thread,
}

impl Parts {
    /// Takes one part off `left`, and wakes the caller after the last one.
    fn end(&self, outcome: thread::Result<()>) {
        if outcome.is_err() {
            self.panicked.store(true, Ordering::Relaxed);
        }
        if self.left.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.caller.unpark();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const PATIENCE: Duration = Duration::from_secs(20);

    #[test]
    fn every_index_runs_once_for_any_count() {
        static THREADS: SpareThreads = SpareThreads::new(PATIENCE);
        for count in (0..70).chain([1_000, 4_097]) {
            let ran: Vec<AtomicU32> = (0..count).map(|_| AtomicU32::new(0)).collect();
            THREADS.for_each_index(count, &|i| {
                ran[i as usize].fetch_add(1, Ordering::Relaxed);
            });
            assert!(ran.iter().all(|n| n.load(Ordering::Relaxed) == 1), "count {count}");
        }
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn a_panic_in_any_part_is_raised_after_all_parts_have_ended() {
        static THREADS: SpareThreads = SpareThreads::new(PATIENCE);
        let count = 64;
        for bad in [0, count - 1] {
            let ran = AtomicU32::new(0);
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| {
                THREADS.for_each_index(count, &|i| {
                    assert_ne!(i, bad, "the body panics here");
                    thread::sleep(Duration::from_micros(200));
                    ran.fetch_add(1, Ordering::Relaxed);
                });
            }));
            assert!(outcome.is_err(), "the panic at {bad} was not raised");
            let after = ran.load(Ordering::Relaxed);
            thread::sleep(Duration::from_millis(5));
            assert_eq!(ran.load(Ordering::Relaxed), after, "a part ran on after the call");
        }
    }
}
