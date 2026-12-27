//! Times that a thread measures with the counter of its processor.
//!
//! On some virtual machines the counters of the processors differ. A thread
//! can move to another processor at any time, and a time that began on one
//! processor and ended on another is then wrong. It can even be below zero.
//!
//! A thread moves mostly when it wakes up. So [`ticks_since`] is for a time
//! in which the thread works, and [`Moment`] is for one in which it can sleep.

use core::sync::atomic::{AtomicBool, Ordering::Relaxed};

use super::read_tsc;
use crate::sched::numa_alloc::current_thread_cpu;

/// What this process has seen of the counters.
static COUNTERS: Counters = Counters::new();

struct Counters {
    /// Whether a thread has read a lower value than it read before.
    differ: AtomicBool,
}

impl Counters {
    const fn new() -> Self {
        Self { differ: AtomicBool::new(false) }
    }

    /// [`ticks_between`], for these counters.
    #[inline(always)]
    fn between(&self, began: u64, now: u64) -> Option<u64> {
        if now < began {
            self.went_back();
            return None;
        }
        Some(now - began)
    }

    #[cold]
    #[inline(never)]
    fn went_back(&self) {
        self.differ.store(true, Relaxed);
    }
}

/// The ticks from `began` to `now`, which one thread read in this order.
/// `None` when they are below zero.
#[inline(always)]
pub(super) fn ticks_between(began: u64, now: u64) -> Option<u64> {
    COUNTERS.between(began, now)
}

/// The ticks since `began`, an earlier reading by the same thread. Zero when
/// they are below zero.
#[inline(always)]
pub(crate) fn ticks_since(began: u64) -> u64 {
    let now = read_tsc();
    if now < began {
        COUNTERS.went_back();
        return 0;
    }
    now - began
}

/// The start of a time in which the thread can sleep.
#[derive(Clone, Copy)]
pub(super) struct Moment {
    ticks: u64,
    /// The processor of the thread, once the counters are known to differ.
    processor: Option<usize>,
}

impl Moment {
    pub(super) fn now() -> Self {
        Self::read(&COUNTERS, current_thread_cpu, read_tsc)
    }

    /// The ticks since this moment, or `None` when they are not known, because
    /// the thread has moved and the counters differ.
    pub(super) fn elapsed(self) -> Option<u64> {
        self.until(&COUNTERS, current_thread_cpu, read_tsc())
    }

    fn read(
        counters: &Counters,
        processor: impl FnOnce() -> usize,
        counter: impl FnOnce() -> u64,
    ) -> Self {
        let processor = counters.differ.load(Relaxed).then(processor);
        Self { ticks: counter(), processor }
    }

    fn until(
        self,
        counters: &Counters,
        processor: impl FnOnce() -> usize,
        now: u64,
    ) -> Option<u64> {
        let ticks = counters.between(self.ticks, now)?;
        let differ = counters.differ.load(Relaxed);
        (!differ || self.processor == Some(processor())).then_some(ticks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_time_below_zero_shows_that_the_counters_differ() {
        let counters = Counters::new();
        assert_eq!(counters.between(100, 150), Some(50));
        assert!(!counters.differ.load(Relaxed));
        assert_eq!(counters.between(100, 99), None);
        assert!(counters.differ.load(Relaxed));
    }

    #[test]
    fn the_processor_is_not_read_while_the_counters_agree() {
        let counters = Counters::new();
        let processor = || unreachable!("the counters agree");
        let moment = Moment::read(&counters, processor, || 100);
        assert_eq!(moment.until(&counters, processor, 150), Some(50));
    }

    #[test]
    fn a_time_on_two_processors_is_unknown_when_the_counters_differ() {
        let counters = Counters::new();
        let before = Moment::read(&counters, || 3, || 100);
        assert_eq!(before.until(&counters, || 5, 40), None, "the first time below zero");
        assert_eq!(before.until(&counters, || 3, 150), None, "it began on an unknown processor");
        let after = Moment::read(&counters, || 3, || 100);
        assert_eq!(after.until(&counters, || 5, 150), None, "the thread moved");
        assert_eq!(after.until(&counters, || 3, 150), Some(50), "the thread stayed");
    }

    #[test]
    fn a_time_of_this_thread_is_never_huge() {
        assert!(ticks_since(read_tsc()) < u64::MAX / 2);
        assert_eq!(ticks_since(u64::MAX), 0);
    }
}
