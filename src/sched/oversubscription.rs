//! Whether this process has lately had more runnable threads than
//! cores, read from how long a `yield_now` took to come back.
//!
//! A yield with nothing else ready returns in about a microsecond. A
//! yield that gives the core to a ready thread returns when that
//! thread's time slice ends, milliseconds later. So a long yield is a
//! direct reading that another thread wanted this core, and it needs no
//! count of threads or cores, which a process cannot see for the host
//! it shares. How long counts as long is [`LONG_YIELD`], and it is set
//! from measured lengths rather than from that argument alone, because
//! on a guest a yield is also stretched by its vCPU being descheduled.
//!
//! The pool's idle rounds take the reading. They yield with no latch
//! pending, so a yield that runs long there costs a worker nothing it
//! was waiting for. A join waiter yielding to take the same reading
//! would pay the stall this exists to avoid: the latch it waits on is
//! set while it is away.
//!
//! [`crate::sched::levers::join_park_oversubscribed`] reads `recently`
//! to set whether a join waiter whose spin budget is spent parks in
//! the kernel or yields. A quiet process then never parks a join
//! waiter. That matters on a virtual machine, where a parked thread
//! halts its vCPU and the wake that follows goes through the
//! hypervisor: in a 16-processor virtual machine on a Ryzen 7 5700G an
//! unconditional join park raised a
//! quiet dispatch's median from 1.3 to 3.1 ms, while on bare metal the
//! same park woke in 2 to 7 us and cost nothing measurable.
//!
//! The join waiters read it only while that switch is on. The notify
//! hub's receivers read it always: they yield between looks at an empty
//! ring while it is false, through [`TimedYields`], which takes the same
//! reading, and poll without yielding while it is true. Both read the tick
//! counter and not the clock, because a clock reading is a system call on
//! some virtual machines.

use crate::sched::par_iter::{read_tsc, tsc_per_ns_16};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// A yield that took at least this long lost its core to another thread
/// for a time slice.
///
/// Set from the lengths yields take, every one timed, in the
/// oversubscribed caller on Ubuntu 24.04 in a 16-processor virtual
/// machine on a Ryzen 7 5700G. Two processes with no
/// spinners saw 13 and 37 of about 7.9 million yields last 2 ms; two
/// with 12 spinners beside their 16 workers saw 10,106 of 7.4 million
/// and 27,393 of 7.2 million.
/// Lower lines do not separate the two: the quiet processes also had
/// about 1,500 yields between 0.5 and 2 ms, and at 100 us they read about
/// 1,970 long yields each and parked 15,400 to 21,300 times, which cost
/// the quiet median about 6 percent there. A guest's vCPU is descheduled
/// mid-yield often enough to look like a lost core; a lost time slice is
/// longer.
pub const LONG_YIELD: Duration = Duration::from_millis(2);

/// How long after a long yield the process still counts as
/// oversubscribed.
///
/// Short, because idle rounds under load take a new reading every time
/// a worker goes idle, and a stale reading keeps parking join waiters in
/// a process that has gone quiet. A virtual machine pays for each of
/// those parks.
pub const WINDOW: Duration = Duration::from_millis(10);

/// The tick counter at the end of the last long yield, or zero for none
/// yet.
static LAST_LONG_YIELD: AtomicU64 = AtomicU64::new(0);

/// Long yields seen, process-wide.
static LONG_YIELDS: AtomicU64 = AtomicU64::new(0);

/// How many buckets [`yield_histogram`] returns.
pub const YIELD_BUCKETS: usize = 16;

/// Every timed yield, by length: bucket 0 is under a microsecond, bucket
/// `i` from 2^(i-1) up to 2^i microseconds, and the last bucket takes
/// everything from 2^14 microseconds up.
static YIELD_HISTOGRAM: [AtomicU64; YIELD_BUCKETS] = [const { AtomicU64::new(0) }; YIELD_BUCKETS];

fn bucket_of(took: Duration) -> usize {
    let us = took.as_micros();
    let bits = (u128::BITS - us.leading_zeros()) as usize;
    bits.min(YIELD_BUCKETS - 1)
}

/// `time` in ticks of the counter that [`read_tsc`] reads.
pub(crate) fn in_ticks(time: Duration) -> u64 {
    (time.as_nanos() as u64).saturating_mul(tsc_per_ns_16()) / 16
}

/// Yields the core and returns how long the yield took, recording one
/// that took [`LONG_YIELD`] or more.
pub(crate) fn timed_yield() -> Duration {
    let started = Instant::now();
    std::thread::yield_now();
    let took = started.elapsed();
    YIELD_HISTOGRAM[bucket_of(took)].fetch_add(1, Relaxed);
    if took >= LONG_YIELD {
        LONG_YIELDS.fetch_add(1, Relaxed);
        LAST_LONG_YIELD.store(read_tsc().max(1), Relaxed);
    }
    took
}

/// Yields that follow each other with little work between them, each timed
/// with one read of the tick counter: the end of one yield is the start of
/// the next. The notify hub's receivers yield through this. Unlike
/// [`timed_yield`] it counts nothing, so [`total_long_yields`] and
/// [`yield_histogram`] stay the join waiters' readings and an ordinary
/// yield writes no shared word.
pub(crate) struct TimedYields {
    last: u64,
    long: u64,
}

impl TimedYields {
    /// Starts the time of the first yield.
    pub(crate) fn start() -> Self {
        Self { last: read_tsc(), long: in_ticks(LONG_YIELD) }
    }

    /// Yields the core, and returns whether [`LONG_YIELD`] or more passed
    /// since the yield before it, or since the start. Such a yield marks the
    /// process oversubscribed, as [`recently`] reads it.
    pub(crate) fn next_is_long(&mut self) -> bool {
        std::thread::yield_now();
        let now = read_tsc();
        let long = now.saturating_sub(self.last) >= self.long;
        self.last = now;
        if long {
            LAST_LONG_YIELD.store(now.max(1), Relaxed);
        }
        long
    }
}

/// Whether a long yield that ended at `last` ended less than `window`
/// before `now`, all in ticks. Zero for `last` is none.
///
/// Split out from [`recently`] so the window can be checked as
/// arithmetic: the reading it takes is process-wide, and every long yield
/// in the process writes it.
fn within_window(last: u64, now: u64, window: u64) -> bool {
    last != 0 && now.saturating_sub(last) < window
}

/// Whether a yield anywhere in the process gave its core away within
/// the last [`WINDOW`]. One load when none ever did.
pub(crate) fn recently() -> bool {
    let last = LAST_LONG_YIELD.load(Relaxed);
    last != 0 && within_window(last, read_tsc(), in_ticks(WINDOW))
}

/// How many yields have given their core away since the process started,
/// counted only while `FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED` is on,
/// since only then are yields timed. A run that sets the switch under
/// load and reads zero here never saw the process oversubscribed.
pub fn total_long_yields() -> u64 {
    LONG_YIELDS.load(Relaxed)
}

/// Every timed yield since the process started, counted by length in
/// log2 buckets of microseconds: bucket 0 is under a microsecond, bucket
/// `i` from 2^(i-1) up to 2^i, the last from 2^14 up. Filled only while
/// `FLYNNEL_LEVER_JOIN_PARK_OVERSUBSCRIBED` is on. What separates a yield
/// that lost its core from one that did not is read here rather than
/// assumed, and [`LONG_YIELD`] is set from it.
pub fn yield_histogram() -> [u64; YIELD_BUCKETS] {
    std::array::from_fn(|i| YIELD_HISTOGRAM[i].load(Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_long_yield_is_never_recent() {
        assert!(!within_window(0, 1, 100));
        assert!(!within_window(0, u64::MAX, 100));
    }

    #[test]
    fn a_long_yield_counts_for_the_window_and_then_stops() {
        let window = in_ticks(WINDOW);
        let at = 5_000_000_000u64;
        assert!(within_window(at, at, window));
        assert!(within_window(at, at + window - 1, window));
        assert!(!within_window(at, at + window, window));
        assert!(!within_window(at, at + 10 * window, window));
    }

    #[test]
    fn a_time_in_ticks_is_as_long_as_the_clock_shows() {
        let started = (Instant::now(), read_tsc());
        while started.0.elapsed() < Duration::from_millis(20) {
            std::hint::spin_loop();
        }
        // Read after the ticks, so the clock's time is the longer one.
        let ticks = read_tsc().saturating_sub(started.1);
        let clock = in_ticks(started.0.elapsed());
        assert!(ticks > clock / 2 && ticks < clock * 2, "{ticks} ticks in a time of {clock} ticks");
    }

    #[test]
    fn a_yield_lands_in_the_bucket_of_its_length() {
        assert_eq!(bucket_of(Duration::from_nanos(900)), 0);
        assert_eq!(bucket_of(Duration::from_micros(1)), 1);
        assert_eq!(bucket_of(Duration::from_micros(3)), 2);
        assert_eq!(bucket_of(Duration::from_micros(4)), 3);
        assert_eq!(bucket_of(Duration::from_micros(100)), 7);
        assert_eq!(bucket_of(Duration::from_millis(8)), 13);
        assert_eq!(bucket_of(Duration::from_millis(16)), 14);
        assert_eq!(bucket_of(Duration::from_millis(17)), YIELD_BUCKETS - 1);
        assert_eq!(bucket_of(Duration::from_secs(10)), YIELD_BUCKETS - 1);
    }

    #[test]
    fn a_reading_from_before_the_last_one_still_counts() {
        // Two workers store their readings in either order, so a reader
        // can see a last yield stamped after its own read of the counter.
        let at = 5_000_000_000u64;
        assert!(within_window(at, at - 1, 100));
    }

    #[test]
    fn a_timed_yield_comes_back_and_says_how_long_it_took() {
        // Whether this yield counts as long depends on what else the
        // host is running, so the reading it leaves is not asserted.
        let took = timed_yield();
        assert!(took < Duration::from_secs(1), "a single yield took {took:?}");
    }
}
