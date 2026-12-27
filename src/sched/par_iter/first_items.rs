//! The first items of a call whose plan states no time for an item. The
//! calling thread runs and measures them.
//!
//! Such a plan does not say whether the pool makes the call shorter. So the
//! calling thread runs the first items itself, in parts, and reads the
//! counter after each part. It runs every item when the other threads would
//! take less work off it than what pays for a dispatch. Otherwise it stops
//! as soon as the time of an item is clear, and the pool runs the rest with
//! that time in its plan.
//!
//! The times that a site has measured in earlier calls let a call need
//! fewer parts. When the items of a site usually take long, the pool gets
//! the whole call, because every other item would wait for the first. It
//! also gets a whole call of many items that usually take long together.
//! When a call is usually short, the calling thread still measures its
//! items, because they can take longer than those of the calls before it.

use core::ops::Range;

use super::counter::ticks_between;
use super::pool_times::{PoolPart, Turn, lost_lately};
use super::{
    LOCAL_LEAF_BUFFER, LocalLeafBuffer, MIN_LEAF_ITEMS, per_item_square, read_tsc,
    routing_dispatch_profile, tsc_per_ns_16,
};
use crate::sched::call_site::SiteRef;
use crate::sched::set_once::WordOnce;
use crate::sched::trace::{TraceEvent, emit};

/// No part has more items than the call's items divided by this. So when the
/// first items of a call are short and the others are long, at most this
/// share of the call runs on the calling thread alone.
const LARGEST_SHARE: usize = 4;

/// A measured time agrees with the time known before it when it is at most
/// this many times as long.
const AGREES_UP_TO: f64 = 4.0;

/// The time of a part is clear when it is at least this many times as long
/// as one reading of the counter.
const CLEAR_READINGS: f64 = 10.0;

/// The time of a part shows that the pool saves enough only when it is at
/// least this share of the time that the pool has to save. A shorter part
/// can be long by chance.
const LEAST_LOOK: f64 = 1.0 / 32.0;

/// Work of this many times what pays for a dispatch also pays for a slow
/// dispatch. The threshold is measured while the workers are awake and the
/// cores are free. A dispatch takes longer when the workers have to wake up
/// first, or while other programs use the cores.
const SURELY: f64 = 4.0;

/// The nanoseconds of work that also pay for a slow dispatch.
pub(super) fn surely_pays_ns() -> u64 {
    routing_dispatch_profile().collapse_threshold_ns * SURELY as u64
}

/// A call whose first items the calling thread runs.
#[derive(Clone, Copy)]
pub(super) struct Call {
    pub(super) site: Option<SiteRef>,
    /// The number of items.
    pub(super) n: usize,
    /// The items of the smallest part. Each part but the last has a whole
    /// number of units.
    pub(super) unit: usize,
    /// The workers that would share the rest.
    pub(super) workers: usize,
    /// Whether the pool gets the rest only when that pays for a slow
    /// dispatch too. At a site without a time it always does.
    pub(super) surely: bool,
    /// Whether the pool can get the whole call at once, when the items of the
    /// site usually take long.
    pub(super) at_once: bool,
}

/// What the calling thread leaves of a call.
pub(super) enum Start {
    /// Nothing. Every item has run, or the call was stopped.
    Done,
    /// The whole call. It has at least [`MIN_LEAF_ITEMS`] items, and the pool
    /// runs them as it runs a call that is not measured. The caller keeps
    /// `part` until they have run.
    Whole { part: PoolPart },
    /// The items from `from` on, which is 0 when none ran here. One of them
    /// takes about `item_ns` nanoseconds, rounded up: the time of the first
    /// items or the usual time at the site, whichever is longer. Leaves that
    /// are too small cost less than leaves that are too large. The caller
    /// keeps `part` until the pool has run them.
    Rest { from: usize, item_ns: u32, part: PoolPart },
}

/// Runs the first items of `call` on the calling thread, in parts, and
/// measures them. `run` runs the items of a range and returns whether the
/// call goes on; it returns false without running them when it does not.
/// None run here when the call usually belongs on the pool, by the times of
/// its site.
///
/// The items that ran are recorded at the site as one leaf.
pub(super) fn run_first_items(call: Call, run: &mut dyn FnMut(Range<usize>) -> bool) -> Start {
    let ticks_per_ns = tsc_per_ns_16() as f64 / 16.0;
    let pays = routing_dispatch_profile().collapse_threshold_ns as f64 * ticks_per_ns;
    let usual = call.site.and_then(|site| site.get().mean_item_ns()).map(|ns| ns * ticks_per_ns);
    let turn = call.site.map_or(Turn::Usual, |site| site.get().pool_times().turn(read_tsc));
    let item_ns = |item: f64| {
        let longer = usual.map_or(item, |usual| usual.max(item));
        (longer / ticks_per_ns).ceil().clamp(1.0, f64::from(u32::MAX)) as u32
    };
    let mut times = Times::new(&call, pays, one_reading(), usual, turn, lost_lately());
    if let Some(item) = times.usually_long(call.n) {
        let part = PoolPart::of_a_whole_call(call.site, item, call.n, call.workers);
        if call.n >= MIN_LEAF_ITEMS {
            return Start::Whole { part };
        }
        return Start::Rest { from: 0, item_ns: item_ns(item), part };
    }
    emit(TraceEvent::LeafStart, 0);
    let ended = run_parts(&mut times, call.n, read_tsc, run);
    emit(TraceEvent::LeafEnd, 0);
    record(call.site, ended.ticks, ended.done);
    if let Some(site) = call.site {
        ended.keep_times(site, &call, turn);
    }
    match ended.item {
        Some(item) => {
            let shorter = usual.map_or(item, |usual| usual.min(item));
            let alone = shorter * (call.n - ended.done) as f64;
            let part = PoolPart::starts(call.site, alone, call.workers);
            Start::Rest { from: ended.done, item_ns: item_ns(item), part }
        }
        None => Start::Done,
    }
}

/// How far the parts of a call went.
struct Ended {
    /// The items that have run.
    done: usize,
    /// The time they took together.
    ticks: u64,
    /// The time of one item when the rest is for the pool.
    item: Option<f64>,
}

impl Ended {
    /// Keeps at `site` the time of one item on the calling thread, and how
    /// the call ended if it was a test.
    fn keep_times(&self, site: SiteRef, call: &Call, turn: Turn) {
        if self.done == 0 {
            return;
        }
        let times = site.get().pool_times();
        times.set_item(self.item.unwrap_or(self.ticks as f64 / self.done as f64));
        if let Turn::Alone { test: true, .. } = turn {
            if self.item.is_some() {
                times.test_ended_on_the_pool(self.ticks);
            } else if self.done == call.n {
                times.test_ended_alone(self.ticks, call.workers);
            }
        }
    }
}

/// Runs parts until every item has run, `run` stops the call, or the rest
/// is for the pool. `counter` reads the time in ticks.
fn run_parts(
    times: &mut Times,
    n: usize,
    mut counter: impl FnMut() -> u64,
    run: &mut dyn FnMut(Range<usize>) -> bool,
) -> Ended {
    let mut now = counter();
    let mut ticks = 0;
    let mut done = 0;
    let mut part = times.unit;
    loop {
        // The last part also takes the items that do not fill a unit.
        let to = if n - done < part.saturating_add(times.unit) { n } else { done + part };
        let goes_on = run(done..to);
        let before = core::mem::replace(&mut now, counter());
        let ran = if goes_on { to - done } else { 0 };
        done += ran;
        let took = ticks_between(before, now);
        if let Some(took) = took {
            ticks += took;
        }
        if done == n || !goes_on {
            return Ended { done, ticks, item: None };
        }
        // After a part whose time is unknown, one more of its size runs.
        let Some(took) = took else {
            continue;
        };
        match times.next(took as f64, ran, done, n - done) {
            Next::Part(items) => part = items,
            Next::Pool(item) => return Ended { done, ticks, item: Some(item) },
        }
        if done == ran && times.usual.is_none() {
            // The first run of the code above can take longer than an item,
            // because the processor loads it from memory.
            now = counter();
        }
    }
}

/// What follows a part.
enum Next {
    /// Another part, of this many items.
    Part(usize),
    /// The pool, with this time for an item.
    Pool(f64),
}

/// The times that set what follows each part of one call, in ticks of the
/// counter.
struct Times {
    /// The work that pays for a dispatch, by the measured threshold.
    pays: f64,
    /// The work that the pool has to take off the calling thread.
    saving: f64,
    /// One reading of the counter.
    reading: f64,
    /// One item, by the earlier calls of the site.
    usual: Option<f64>,
    /// One item, by the part before this one, or by the site before the
    /// first part.
    known: Option<f64>,
    /// The items of the smallest part.
    unit: usize,
    /// The items of the largest part, a whole number of units.
    largest: usize,
    workers: usize,
    /// Whether the pool can get the whole call at once.
    at_once: bool,
    /// Whether the calling thread has to measure its time for an item again.
    measures: bool,
}

impl Times {
    /// `lately` is what the pool's parts have lost at other sites.
    fn new(
        call: &Call,
        pays: f64,
        reading: f64,
        usual: Option<f64>,
        turn: Turn,
        lately: f64,
    ) -> Self {
        let unit = call.unit.max(1);
        let largest = (call.n / LARGEST_SHARE / unit).max(1) * unit;
        let saving = match turn {
            Turn::Alone { lost, .. } => lost.max(pays),
            // Before the first call of a site, the workers have often had no
            // work for a while, and then they sleep.
            Turn::Usual if usual.is_none() => lately.max(SURELY * pays),
            Turn::Usual if call.surely => SURELY * pays,
            Turn::Usual => pays,
        };
        let workers = call.workers.max(1);
        let pool_times = call.site.map(|site| site.get().pool_times());
        let unknown = pool_times.is_some_and(|times| times.is_unknown());
        let at_once = call.at_once && turn == Turn::Usual && !unknown;
        let measures = pool_times.is_some_and(|times| times.starts_here());
        Self {
            pays,
            saving,
            reading,
            usual,
            known: usual,
            unit,
            largest,
            workers,
            at_once,
            measures,
        }
    }

    /// The work that the other threads take off the calling thread when the
    /// pool runs `left` items of `item` ticks each. The calling thread runs
    /// its share, which is one unit at least.
    fn taken_off(&self, item: f64, left: usize) -> f64 {
        let share = left.div_ceil(self.workers).max(self.unit);
        item * left.saturating_sub(share) as f64
    }

    /// The usual time of an item, when a call of `n` items usually belongs on
    /// the pool: one unit pays for a dispatch by itself and the pool surely
    /// saves time, or there are at least [`MIN_LEAF_ITEMS`] items and the
    /// pool saves twice what pays for a dispatch. Items as short as these can
    /// wait while the calling thread measures one.
    fn usually_long(&self, n: usize) -> Option<f64> {
        let long = |&item: &f64| {
            let saved = self.taken_off(item, n);
            let long_units = item * self.unit as f64 >= self.pays && saved >= SURELY * self.pays;
            let many = n >= MIN_LEAF_ITEMS && saved >= 2.0 * self.pays;
            long_units || (many && !self.measures)
        };
        self.usual.filter(|item| self.at_once && self.pays > 0.0 && long(item))
    }

    /// What follows a part of `ran` items that took `took`, once `done`
    /// items have run and `left` items have not.
    fn next(&mut self, took: f64, ran: usize, done: usize, left: usize) -> Next {
        let item = took / ran as f64;
        let agrees = self
            .known
            .is_some_and(|known| took <= AGREES_UP_TO * known * ran as f64 + self.reading);
        self.known = Some(item);
        // One unit has nothing to divide.
        if left <= self.unit {
            return Next::Part(self.unit);
        }
        if self.taken_off(item, left) >= self.saving {
            // A reading can be too long, when the code of the call was not
            // in memory yet or the thread lost its core. A second reading
            // shows that, and it costs less than a dispatch that does not
            // pay, as long as the part is shorter than what pays for one.
            let clear = (CLEAR_READINGS * self.reading).max(LEAST_LOOK * self.saving);
            let is_clear = took >= clear || ran >= self.largest;
            if is_clear && (agrees || took >= self.pays) {
                return Next::Pool(item);
            }
            let longest = self.usual.map_or(item, |usual| usual.max(item));
            let enough = 2.0 * clear / longest;
            let units = (enough / self.unit as f64) as usize;
            return Next::Part(units.max(1).saturating_mul(self.unit).min(self.largest));
        }
        let usually_short = self.usual.is_none_or(|usual| self.taken_off(usual, left) < self.saving);
        if !agrees || !usually_short {
            return Next::Part(done.min(self.largest));
        }
        // After a quarter of the items, the rest runs without another reading
        // when a part of its length has only just a clear time.
        let last = done >= self.largest && item * left as f64 <= 2.0 * CLEAR_READINGS * self.reading;
        Next::Part(if last { left } else { self.largest })
    }
}

/// The time that one reading of the counter takes on this computer, in
/// ticks, measured once in a process.
fn one_reading() -> f64 {
    const RUNS: usize = 8;
    const READINGS: u64 = 32;
    static TICKS: WordOnce = WordOnce::new();
    let ticks = TICKS.get_or_find(|| {
        let mean_of_a_run = |_run| {
            let began = read_tsc();
            for _reading in 0..READINGS {
                std::hint::black_box(read_tsc());
            }
            read_tsc().wrapping_sub(began) / READINGS
        };
        // An interruption only makes a run longer, so the least one counts.
        (0..RUNS).map(mean_of_a_run).fold(u64::MAX, u64::min).max(1)
    });
    ticks as f64
}

/// Records what the calling thread ran of a call as one leaf, at the site
/// and in the counters of the process.
///
/// It leaves out the reading of the thread's own clock that a worker's
/// leaves have, which can take longer than a short call.
pub(super) fn record(site: Option<SiteRef>, ticks: u64, items: usize) {
    // A leaf that a stop cut short counts items that did not run.
    let cut = LOCAL_LEAF_BUFFER.with(|cell| core::mem::take(&mut cell.borrow_mut().cut));
    if cut || items == 0 {
        return;
    }
    let items = items as u64;
    let (ns, _) = LocalLeafBuffer::as_nanos(ticks, 0);
    let scaled = ns >> 8;
    let squared = scaled.saturating_mul(scaled);
    let squared_by_item = per_item_square(ns, items);
    match site {
        Some(site) => site.get().record_batch(ns, squared, 1, items, squared_by_item),
        None => {
            crate::sched::split_observer::record_leaf_batch(ns, squared, 1, items, squared_by_item);
        }
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::sched::call_site::CallSiteState;

    /// The ticks that pay for a dispatch in these tests, and one reading.
    const PAYS: u64 = 15_000;
    const READING: u64 = 30;

    /// The times of a call of `n` items on 24 workers.
    fn times_of(n: usize, unit: usize, pays: f64, usual: Option<f64>) -> Times {
        let call = Call { site: None, n, unit, workers: 24, surely: false, at_once: true };
        Times::new(&call, pays, READING as f64, usual, Turn::Usual, 0.0)
    }

    /// The sizes of the parts that the calling thread runs of a call whose
    /// item `i` takes `cost(i)` ticks, and the first item for the pool, if
    /// the pool gets any. The site has measured `usual` ticks for an item.
    fn parts_of(
        n: usize,
        unit: usize,
        usual: Option<f64>,
        cost: impl Fn(usize) -> u64,
    ) -> (Vec<usize>, Option<usize>) {
        parts_by(times_of(n, unit, PAYS as f64, usual), n, cost)
    }

    /// [`parts_of`] for a call with the given `times`.
    fn parts_by(
        mut times: Times,
        n: usize,
        cost: impl Fn(usize) -> u64,
    ) -> (Vec<usize>, Option<usize>) {
        let now = Cell::new(0u64);
        let mut parts = Vec::new();
        let counter = || {
            now.set(now.get() + READING);
            now.get()
        };
        let ended = run_parts(&mut times, n, counter, &mut |part| {
            parts.push(part.len());
            now.set(now.get() + part.map(&cost).sum::<u64>());
            true
        });
        assert_eq!(parts.iter().sum::<usize>(), ended.done, "each part follows the one before it");
        (parts, ended.item.map(|_item| ended.done))
    }

    #[test]
    fn a_short_call_runs_one_item_and_then_quarters() {
        let parts = |n, usual| parts_of(n, 1, usual, |_| 5);
        assert_eq!(parts(400, Some(5.0)), (vec![1, 100, 100, 100, 99], None));
        let at_a_new_site = parts(400, None);
        assert_eq!(at_a_new_site, (vec![1, 1, 100, 100, 100, 98], None), "two readings agree");
        assert_eq!(parts(100, Some(5.0)), (vec![1, 25, 74], None), "370 ticks need one reading");
    }

    #[test]
    fn items_that_pay_for_a_dispatch_go_to_the_pool_after_the_first() {
        for usual in [None, Some(5.0), Some(500_000.0)] {
            assert_eq!(parts_of(100, 1, usual, |_| 500_000), (vec![1], Some(1)), "{usual:?}");
        }
    }

    #[test]
    fn shorter_items_need_a_second_reading_at_a_new_site_only() {
        assert_eq!(parts_of(100, 1, None, |_| 3_000), (vec![1, 1], Some(2)));
        assert_eq!(parts_of(100, 1, Some(3_000.0), |_| 3_000), (vec![1], Some(1)));
        assert_eq!(parts_of(100, 1, Some(5.0), |_| 3_000), (vec![1, 1], Some(2)));
    }

    #[test]
    fn cheap_items_are_measured_in_a_part_that_makes_their_time_clear() {
        let (parts, pool) = parts_of(100_000, 1, Some(5.0), |_| 5);
        let ran: usize = parts.iter().sum();
        assert_eq!(pool, Some(ran), "500,000 ticks of work pay for a dispatch");
        assert!(ran < 1_000, "{ran} items on the calling thread, in parts of {parts:?}");
    }

    #[test]
    fn the_first_run_of_the_code_between_two_parts_is_not_a_time_of_the_items() {
        let mut times = times_of(100_000, 1, PAYS as f64, None);
        let (now, readings) = (Cell::new(0u64), Cell::new(0u32));
        let counter = || {
            readings.set(readings.get() + 1);
            // That code runs after the second reading.
            let between = if readings.get() == 3 { 1_000 } else { 0 };
            now.set(now.get() + between + READING);
            now.get()
        };
        let ended = run_parts(&mut times, 100_000, counter, &mut |part| {
            let first = if part.start == 0 { 1_000 } else { 0 };
            now.set(now.get() + first + 5 * part.len() as u64);
            true
        });
        let item = ended.item.expect("the pool gets the rest");
        assert!(item < 10.0, "an item of 5 ticks was measured at {item}");
    }

    #[test]
    fn a_slow_first_item_does_not_send_a_short_call_to_the_pool() {
        let cold = |i| if i == 0 { 9_000 } else { 5 };
        for usual in [None, Some(5.0)] {
            let (parts, pool) = parts_of(1_000, 1, usual, cold);
            assert_eq!(pool, None, "{usual:?}: {parts:?}");
        }
    }

    #[test]
    fn long_items_after_short_ones_are_noticed_within_a_quarter() {
        let long_later = |i| if i == 0 { 5 } else { 500_000 };
        assert_eq!(parts_of(100, 1, Some(5.0), long_later), (vec![1, 25], Some(26)));
    }

    #[test]
    fn a_site_whose_items_are_usually_long_grows_its_parts_slowly() {
        let long_later = |i| if i < 10 { 5 } else { 50_000 };
        let (parts, pool) = parts_of(100, 1, Some(1_000.0), long_later);
        assert_eq!((parts, pool), (vec![1, 1, 2, 4, 8], Some(16)));
    }

    #[test]
    fn a_site_whose_units_usually_pay_for_a_dispatch_runs_none_here() {
        let usually_long = |n, unit, pays, usual| times_of(n, unit, pays, usual).usually_long(n);
        let pays = PAYS as f64;
        assert_eq!(usually_long(100, 1, pays, Some(pays)), Some(pays));
        assert_eq!(usually_long(100, 64, pays, Some(pays / 8.0)), Some(pays / 8.0));
        assert_eq!(usually_long(2, 1, pays, Some(4.0 * pays)), Some(4.0 * pays));
        assert_eq!(usually_long(2, 1, pays, Some(pays)), None, "the pool takes one item off");
        assert_eq!(usually_long(100, 1, pays, Some(pays / 8.0)), None, "shorter items");
        assert_eq!(usually_long(65, 64, pays, Some(pays / 8.0)), None, "a second unit of one item");
        assert_eq!(usually_long(64, 64, pays, Some(pays)), None, "one unit has nothing to divide");
        assert_eq!(usually_long(100, 1, pays, None), None, "a new site");
        assert_eq!(usually_long(100, 1, 0.0, Some(pays)), None, "no measured threshold yet");
    }

    #[test]
    fn a_call_that_cannot_go_at_once_is_measured_at_a_site_of_long_items() {
        let call =
            Call { site: None, n: 64, unit: 1, workers: 24, surely: false, at_once: false };
        let usual = Some(200_000.0);
        let times =
            || Times::new(&call, PAYS as f64, READING as f64, usual, Turn::Usual, 0.0);
        assert_eq!(times().usually_long(64), None);
        assert_eq!(parts_by(times(), 64, |_| 5), (vec![1, 1, 2, 4, 8, 16, 16, 16], None));
        assert_eq!(parts_by(times(), 64, |_| 200_000), (vec![1], Some(1)));
    }

    #[test]
    fn many_items_that_usually_take_long_together_run_none_here() {
        let usually_long = |n, usual| times_of(n, 1, PAYS as f64, Some(usual)).usually_long(n);
        assert_eq!(usually_long(1_000, 50.0), Some(50.0), "47,900 ticks for the pool");
        assert_eq!(usually_long(1_000, 20.0), None, "19,160 ticks, less than twice what pays");
        assert_eq!(usually_long(255, 1_000.0), None, "too few items for their number to count");
    }

    #[test]
    fn the_pool_gets_the_rest_when_it_takes_enough_work_off_the_calling_thread() {
        // Two items are left after the first, and the pool saves one of them.
        assert_eq!(parts_of(3, 1, Some(14_000.0), |_| 14_000), (vec![1, 1, 1], None));
        assert_eq!(parts_of(3, 1, Some(16_000.0), |_| 16_000), (vec![1], Some(1)));
        assert_eq!(parts_of(3, 1, None, |_| 59_000), (vec![1, 1, 1], None), "a new site");
        assert_eq!(parts_of(3, 1, None, |_| 61_000), (vec![1], Some(1)), "a new site");
        // The pool takes 94 of the last 99 items off, 47,000 ticks of work.
        let pool_of = |surely| {
            let call = Call { site: None, n: 100, unit: 1, workers: 24, surely, at_once: true };
            let times =
                Times::new(&call, PAYS as f64, READING as f64, Some(500.0), Turn::Usual, 0.0);
            parts_by(times, 100, |_| 500).1
        };
        assert_eq!(pool_of(false), Some(1));
        assert_eq!(pool_of(true), None, "a slow dispatch needs more than 60,000");
    }

    #[test]
    fn one_worker_never_gets_the_rest() {
        let call = Call { site: None, n: 100, unit: 1, workers: 1, surely: false, at_once: true };
        let usual = Some(500_000.0);
        let times = || Times::new(&call, PAYS as f64, READING as f64, usual, Turn::Usual, 0.0);
        assert_eq!(times().usually_long(100), None);
        assert_eq!(parts_by(times(), 100, |_| 500_000).1, None);
    }

    #[test]
    fn a_site_that_runs_alone_leaves_the_pool_what_saves_more_than_it_lost() {
        let call = Call { site: None, n: 100, unit: 1, workers: 24, surely: false, at_once: true };
        let turn = Turn::Alone { lost: 1_000_000.0, test: false };
        let usual = Some(500_000.0);
        let times = || Times::new(&call, PAYS as f64, READING as f64, usual, turn, 0.0);
        assert_eq!(times().usually_long(100), None, "the first items are measured");
        assert_eq!(parts_by(times(), 100, |_| 5_000).1, None, "470,000 ticks for the pool");
        assert_eq!(parts_by(times(), 100, |_| 50_000).1, Some(1), "4,700,000 ticks");
        let long_later = |i| if i < 10 { 5_000 } else { 50_000 };
        assert_eq!(parts_by(times(), 100, long_later).1, Some(16), "in the part from 8 to 16");
    }

    #[test]
    fn a_new_site_expects_what_other_sites_have_lost() {
        let call = Call { site: None, n: 100, unit: 1, workers: 24, surely: false, at_once: true };
        let pool_of = |lately| {
            let times = Times::new(&call, PAYS as f64, READING as f64, None, Turn::Usual, lately);
            parts_by(times, 100, |_| 5_000).1
        };
        assert_eq!(pool_of(0.0), Some(2), "470,000 ticks for the pool");
        assert_eq!(pool_of(1_000_000.0), None);
    }

    #[test]
    fn parts_have_whole_units_and_the_last_takes_the_remainder() {
        let (parts, pool) = parts_of(1_000, 64, Some(5.0), |_| 5);
        assert_eq!((parts, pool), (vec![64, 192, 192, 192, 192, 168], None));
        let (parts, pool) = parts_of(1_000, 64, None, |_| 50_000);
        assert_eq!((parts, pool), (vec![64], Some(64)));
    }

    #[test]
    fn a_last_unit_runs_on_the_calling_thread() {
        assert_eq!(parts_of(2, 1, None, |_| 500_000), (vec![1, 1], None));
        assert_eq!(parts_of(100, 64, None, |_| 500_000), (vec![100], None), "less than two units");
    }

    #[test]
    fn before_the_threshold_is_measured_every_clear_reading_goes_to_the_pool() {
        let mut times = times_of(1_000, 1, 0.0, None);
        assert!(matches!(times.next(3_000.0, 1, 1, 999), Next::Pool(_)));
    }

    #[test]
    fn a_part_that_ends_before_it_began_is_measured_again() {
        let mut times = times_of(100, 1, PAYS as f64, Some(5.0));
        // The second reading is on a processor whose counter is behind.
        let mut readings = [1_000_000, 10_000, 70_000].into_iter();
        let mut parts = Vec::new();
        let counter = || readings.next().expect("three readings");
        let ended = run_parts(&mut times, 100, counter, &mut |part| {
            parts.push(part.len());
            true
        });
        assert_eq!((parts, ended.done), (vec![1, 1], 2));
        assert_eq!((ended.ticks, ended.item), (60_000, Some(60_000.0)));
    }

    #[test]
    fn a_stopped_call_ends_with_the_items_that_ran() {
        let mut times = times_of(100, 1, PAYS as f64, None);
        let mut calls = 0;
        let ended = run_parts(&mut times, 100, || 0, &mut |_part| {
            calls += 1;
            calls < 3
        });
        assert_eq!((ended.done, ended.item), (2, None), "the third part did not run");
    }

    #[test]
    fn the_items_that_ran_are_one_leaf_of_the_site() {
        static SITE: CallSiteState = CallSiteState::new();
        let mut ran = 0;
        let site = Some(SiteRef::new(&SITE));
        let call = Call { site, n: 40, unit: 1, workers: 24, surely: false, at_once: true };
        let start = run_first_items(call, &mut |part| {
            ran += part.len();
            true
        });
        assert_eq!(SITE.leaf_count(), 1);
        match start {
            Start::Done => assert_eq!(ran, 40),
            Start::Whole { .. } => unreachable!("40 items at a new site"),
            Start::Rest { from, item_ns, .. } => {
                assert_eq!(ran, from);
                assert!(item_ns >= 1);
            }
        }
    }
}
