//! Whether the pool's part of a site's calls takes longer than the calling
//! thread needs for the same items.
//!
//! A dispatch can take much longer than the calibrated threshold. The
//! workers have to wake up, the memory of the items moves to other
//! processors, or other programs use the cores. So the part of a measured
//! call that the pool gets is timed, and compared with the time that the
//! calling thread needs by its own measurement of the first items.
//!
//! When the pool's parts lose time over several calls, the next call is a
//! test: it runs on the calling thread. The test is needed because the first
//! items can be shorter than the others. When the calling thread was faster,
//! the site's calls run on it for as long as the pool's parts had lost, and
//! then the pool gets its part again. While the tests end alike, that time
//! doubles.
//!
//! In a test and after it, the pool still gets the rest of a call when it
//! takes more work off the calling thread than its parts have lost.
//!
//! The calling thread can sleep until the pool's part ends. A part whose time
//! is not known then ([`Moment::elapsed`]) is not compared.

use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

use super::counter::Moment;
use super::{read_tsc, tsc_per_ns_16};
use crate::sched::call_site::{SiteRef, WarmMark, warm_mark};
use crate::sched::oversubscription::LONG_YIELD;

/// The balance counts in this many parts of the time that the calling thread
/// needs for a call. A loss smaller than one part counts as none.
const PARTS: f64 = 8.0;

/// One call adds at most this much to the balance, so one interrupted call
/// does not outweigh the others.
const MOST_OF_ONE: u32 = 4 * PARTS as u32;

/// A test is due when the pool's parts have lost this much.
const LIMIT: u32 = 3 * MOST_OF_ONE;

/// A state after a test lasts as long as the time that was lost before the
/// test. Each test that ends as the one before it doubles that, up to this
/// many times the lost time.
const LONGEST: f64 = 32.0;

/// Doubling also goes on until a state lasts this many nanoseconds.
const LONGEST_NS: f64 = 250e6;

/// One part adds at most this many nanoseconds to the lost time, or as many
/// times what the calling thread needs as it can add to the balance, whichever
/// is more. A part takes hours when the computer sleeps in the middle of it,
/// and that says nothing about the next one.
const MOST_LOST_NS: f64 = 250e6;

/// Of the calls that the pool can get at once, the calling thread starts one
/// in this many, to measure its own time for an item again.
const CALLS_A_MEASURE: u32 = 64;

/// The ticks of a part that can have lost a time slice. When the calling
/// thread has not measured an item of its site yet, such a part cannot be
/// compared, so the next call measures one.
fn a_slice() -> f64 {
    in_ticks(LONG_YIELD.as_nanos() as f64)
}

fn in_ticks(ns: f64) -> f64 {
    ns * tsc_per_ns_16() as f64 / 16.0
}

/// How the next call of a site starts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    /// As the times of the site say. `balance` is what the pool's parts have
    /// lost, in eighths of a call's own time, less what they have saved. It
    /// covers `calls` calls, in which they took `over` ticks longer than the
    /// calling thread needs.
    Open { balance: u32, calls: u32, over: f32 },
    /// On the calling thread, as a test. The pool's part of a call loses
    /// `lost` ticks.
    Test { lost: f32 },
    /// On the calling thread, which was faster in the last test.
    Alone { lost: f32 },
    /// As the times of the site say. The pool was faster in the last test,
    /// so its parts are not compared.
    Proven,
}

/// What a site keeps besides the end of its state.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Record {
    state: State,
    /// The tests before the last one that ended as it did.
    alike: u32,
    /// Whether the last test was finished by the calling thread, once there
    /// was one.
    last_alone: Option<bool>,
}

impl Record {
    const NEW: Self =
        Self { state: State::Open { balance: 0, calls: 0, over: 0.0 }, alike: 0, last_alone: None };

    /// The record in one word. [`Self::NEW`] is zero.
    fn pack(self) -> u64 {
        let (kind, balance, calls, ticks) = match self.state {
            State::Open { balance, calls, over } => (0, balance, calls, over),
            State::Test { lost } => (1, 0, 0, lost),
            State::Alone { lost } => (2, 0, 0, lost),
            State::Proven => (3, 0, 0, 0.0),
        };
        let last = self.last_alone.map_or(0, |alone| 1 + u64::from(alone));
        kind | u64::from(self.alike) << 2
            | last << 6
            | u64::from(calls) << 8
            | u64::from(balance) << 16
            | u64::from(ticks.to_bits()) << 32
    }

    fn unpack(word: u64) -> Self {
        let ticks = f32::from_bits((word >> 32) as u32);
        let state = match word & 3 {
            0 => State::Open {
                balance: (word >> 16) as u32 & 0xFFFF,
                calls: (word >> 8) as u32 & 0xFF,
                over: ticks,
            },
            1 => State::Test { lost: ticks },
            2 => State::Alone { lost: ticks },
            _ => State::Proven,
        };
        let last_alone = match (word >> 6) & 3 {
            0 => None,
            last => Some(last == 2),
        };
        Self { state, alike: (word >> 2) as u32 & 15, last_alone }
    }

    /// The record after the pool took `took` ticks for a part that takes the
    /// calling thread `alone` ticks. When a test is due, also the ticks that
    /// were lost before it.
    fn after_a_part(self, took: f64, alone: f64, workers: usize) -> (Self, Option<f64>) {
        let State::Open { balance, calls, over } = self.state else {
            return (self, None);
        };
        let own = ((took - alone) / alone * PARTS).min(f64::from(MOST_OF_ONE)).trunc();
        let balance = f64::from(balance) + own;
        if balance <= 0.0 {
            return (Self::NEW, None);
        }
        let balance = balance as u32;
        let calls = (calls + 1).min(0xFF);
        let over = f64::from(over) + took - alone;
        if balance < LIMIT {
            let state = State::Open { balance, calls, over: over as f32 };
            return (Self { state, ..self }, None);
        }
        let taken_off = alone * (1.0 - 1.0 / workers.max(1) as f64);
        let lost = over.max(0.0) / f64::from(calls) + taken_off;
        (Self { state: State::Test { lost: lost as f32 }, ..self }, Some(over.max(alone)))
    }

    /// The record after a test that the calling thread finished in `ticks`.
    fn after_a_test(self, ticks: f64, workers: usize) -> Self {
        let State::Test { lost } = self.state else {
            return self;
        };
        let taken_off = ticks * (1.0 - 1.0 / workers.max(1) as f64);
        self.ended(if f64::from(lost) > taken_off { State::Alone { lost } } else { State::Proven })
    }

    /// The record after a test that ended in `state`.
    fn ended(self, state: State) -> Self {
        let alone = matches!(state, State::Alone { .. });
        let alike = if self.last_alone == Some(alone) { (self.alike + 1).min(15) } else { 0 };
        Self { state, alike, last_alone: Some(alone) }
    }

    /// The record when the time of its state is over. After calls on the
    /// calling thread, one bad call of the pool is enough for the next test.
    fn opened(self) -> Self {
        let balance = match self.state {
            State::Alone { .. } => LIMIT - MOST_OF_ONE,
            State::Open { .. } | State::Test { .. } | State::Proven => 0,
        };
        Self { state: State::Open { balance, calls: 0, over: 0.0 }, ..self }
    }

    /// The ticks that the state after a test lasts, when `lost` ticks were
    /// lost before the test or in it. `longest` is [`LONGEST_NS`] in ticks.
    fn lasts(self, lost: f64, longest: f64) -> f64 {
        (lost * f64::from(1u32 << self.alike)).min(longest.max(LONGEST * lost))
    }
}

/// How the calling thread starts a call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Turn {
    /// As the times of the site say.
    Usual,
    /// Alone, unless the pool takes more than `lost` ticks of work off it.
    Alone { lost: f64, test: bool },
}

/// What one site keeps about the pool's part of its calls.
pub(crate) struct PoolTimes {
    /// A [`Record`], packed.
    word: AtomicU64,
    /// The counter at the end of [`State::Alone`] and [`State::Proven`]. In
    /// [`State::Test`], the ticks that were lost before it.
    until: AtomicU64,
    /// The ticks of one item on the calling thread in the last two calls that
    /// measured it, as the bits of an `f32`. Zero for a call that has not
    /// been made.
    items: [AtomicU32; 2],
    /// The calls that the pool can still get at once.
    at_once: AtomicU32,
    /// Set by a long part of the pool that could not be compared.
    unknown: AtomicBool,
}

impl PoolTimes {
    pub(crate) const fn new() -> Self {
        Self {
            word: AtomicU64::new(0),
            until: AtomicU64::new(0),
            items: [const { AtomicU32::new(0) }; 2],
            at_once: AtomicU32::new(0),
            unknown: AtomicBool::new(false),
        }
    }

    /// Returns the site to the state of [`Self::new`].
    pub(crate) fn reset(&self) {
        self.word.store(0, Relaxed);
        self.until.store(0, Relaxed);
        self.items.iter().for_each(|item| item.store(0, Relaxed));
        self.at_once.store(0, Relaxed);
        self.unknown.store(false, Relaxed);
    }

    fn record(&self) -> Record {
        Record::unpack(self.word.load(Relaxed))
    }

    /// Whether the calling thread starts the next call, also when the pool
    /// would get it at once by the times of the site. It does in a test and
    /// after one that it won, and to measure its time for an item.
    pub(super) fn starts_here(&self) -> bool {
        self.at_once.load(Relaxed) == 0 || self.is_alone()
    }

    /// [`Self::starts_here`] for a call whose items usually all start at
    /// once. The first item delays the others, so only a test, a time after
    /// one that the calling thread won, and an unknown time are reasons.
    pub(super) fn has_to_start_here(&self) -> bool {
        self.is_unknown() || self.is_alone()
    }

    fn is_alone(&self) -> bool {
        matches!(self.record().state, State::Test { .. } | State::Alone { .. })
    }

    /// Whether the pool's last parts can have lost time that cannot be known
    /// before the calling thread measures an item.
    pub(super) fn is_unknown(&self) -> bool {
        self.unknown.load(Relaxed)
    }

    /// How a call that starts now runs. `now` reads the counter.
    pub(super) fn turn(&self, now: impl Fn() -> u64) -> Turn {
        let word = self.word.load(Relaxed);
        if word == 0 {
            return Turn::Usual;
        }
        let record = Record::unpack(word);
        let lasts = || now() < self.until.load(Relaxed);
        match record.state {
            State::Test { lost } => return Turn::Alone { lost: f64::from(lost), test: true },
            State::Alone { lost } if lasts() => {
                return Turn::Alone { lost: f64::from(lost), test: false };
            }
            State::Proven if lasts() => {}
            State::Alone { .. } | State::Proven => {
                self.word.store(record.opened().pack(), Relaxed);
            }
            State::Open { .. } => {}
        }
        Turn::Usual
    }

    /// Records that the calling thread finished a test in `ticks`.
    pub(super) fn test_ended_alone(&self, ticks: u64, workers: usize) {
        let before = self.record();
        if !matches!(before.state, State::Test { .. }) {
            return;
        }
        let after = before.after_a_test(ticks as f64, workers);
        if let State::Alone { lost } = after.state {
            LOST_LATELY.store(lost.to_bits(), Relaxed);
            self.enters(after, self.until.load(Relaxed) as f64);
        } else {
            self.enters(after, ticks as f64);
        }
    }

    /// Records that a test left its rest to the pool after `ticks`.
    pub(super) fn test_ended_on_the_pool(&self, ticks: u64) {
        let before = self.record();
        if matches!(before.state, State::Test { .. }) {
            self.enters(before.ended(State::Proven), ticks as f64);
        }
    }

    /// Stores `record`, whose state lasts by the ticks that were `lost`.
    fn enters(&self, record: Record, lost: f64) {
        let until = read_tsc().saturating_add(record.lasts(lost, in_ticks(LONGEST_NS)) as u64);
        self.until.store(until, Relaxed);
        self.word.store(record.pack(), Relaxed);
    }

    /// Records the ticks of one item on the calling thread.
    ///
    /// The first call of a site can take much longer than the others, because
    /// its code and its items are not in the caches yet. So the second call
    /// measures too.
    pub(super) fn set_item(&self, ticks: f64) {
        let [last, before] = &self.items;
        let known = last.load(Relaxed);
        before.store(known, Relaxed);
        last.store((ticks as f32).to_bits(), Relaxed);
        self.at_once.store(if known == 0 { 0 } else { CALLS_A_MEASURE - 1 }, Relaxed);
        self.unknown.store(false, Relaxed);
    }

    /// The ticks of one item on the calling thread, once a call has measured
    /// it. The shorter of two times counts, because an interruption only
    /// makes a time longer.
    fn item(&self) -> Option<f64> {
        let ticks = self.items.each_ref().map(|item| f32::from_bits(item.load(Relaxed)));
        ticks.into_iter().filter(|&ticks| ticks > 0.0).reduce(f32::min).map(f64::from)
    }

    /// Counts a call that the pool gets at once.
    fn goes_at_once(&self) {
        self.at_once.store(self.at_once.load(Relaxed).saturating_sub(1), Relaxed);
        // A state whose time is over ends here.
        self.turn(read_tsc);
    }

    /// Takes the time of a pool's part. It is not compared when the ticks
    /// that the calling thread needs for it are unknown, which is zero.
    fn part_ended(&self, took: f64, alone: f64, workers: usize) {
        if alone < 1.0 {
            if took >= a_slice() {
                self.unknown.store(true, Relaxed);
            }
            return;
        }
        let most = in_ticks(MOST_LOST_NS).max(alone * f64::from(MOST_OF_ONE) / PARTS);
        let took = took.min(alone + most);
        let word = self.word.load(Relaxed);
        let (after, lost) = Record::unpack(word).after_a_part(took, alone, workers);
        if let Some(lost) = lost {
            self.until.store(lost as u64, Relaxed);
        }
        if after.pack() != word {
            self.word.store(after.pack(), Relaxed);
        }
        if took <= alone {
            let known = LOST_LATELY.load(Relaxed);
            let this = (took - alone / workers.max(1) as f64).max(0.0) as f32;
            if this < f32::from_bits(known) {
                LOST_LATELY.store(this.to_bits(), Relaxed);
            }
        }
    }
}

/// The ticks that the pool's part of a call lost at the site whose test was
/// the last one that the calling thread won, or fewer when a later part of
/// some site lost fewer. The bits of an `f32`.
static LOST_LATELY: AtomicU32 = AtomicU32::new(0);

/// The ticks that a pool's part loses on this computer by the last tests of
/// any site, for a site that has no times yet. Zero before any.
pub(super) fn lost_lately() -> f64 {
    f64::from(f32::from_bits(LOST_LATELY.load(Relaxed)))
}

/// The pool's part of a call. It is timed until the value drops, and
/// compared with the time that the calling thread needs for it.
pub(super) struct PoolPart {
    /// Set when the part is compared.
    of: Option<Compared>,
}

struct Compared {
    site: SiteRef,
    mark: WarmMark,
    began: Moment,
    alone: f64,
    workers: usize,
}

impl PoolPart {
    /// A part that starts now. It takes the calling thread `alone` ticks, or
    /// an unknown time when that is zero.
    pub(super) fn starts(site: Option<SiteRef>, alone: f64, workers: usize) -> Self {
        let of = site.map(|site| {
            let mark = warm_mark();
            Compared { site, mark, began: Moment::now(), alone, workers }
        });
        Self { of }
    }

    /// A whole call of `n` items that starts on the pool now. An item takes
    /// `usual` ticks by the times of the site.
    pub(super) fn of_a_whole_call(
        site: Option<SiteRef>,
        usual: f64,
        n: usize,
        workers: usize,
    ) -> Self {
        let measured = site.and_then(|site| {
            site.get().pool_times().goes_at_once();
            site.get().pool_times().item()
        });
        let alone = measured.map_or(0.0, |item| item.min(usual) * n as f64);
        Self::starts(site, alone, workers)
    }
}

impl Drop for PoolPart {
    fn drop(&mut self) {
        let Some(part) = &self.of else {
            return;
        };
        let Some(took) = part.began.elapsed() else {
            return;
        };
        // A panic, the start of the pool or a calibration ends the part late
        // for a reason that the next call does not have.
        if !std::thread::panicking() && part.mark.still_warm() {
            part.site.get().pool_times().part_ended(took as f64, part.alone, part.workers);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WORKERS: usize = 16;

    /// The record after parts that took these ticks each, where the calling
    /// thread needs 1,000, and the ticks lost before the test that the last
    /// one led to.
    fn after_parts(took: &[f64]) -> (Record, Option<f64>) {
        took.iter().fold((Record::NEW, None), |(record, _), &took| {
            record.after_a_part(took, 1_000.0, WORKERS)
        })
    }

    fn balance(record: Record) -> u32 {
        let State::Open { balance, .. } = record.state else {
            panic!("not open: {record:?}");
        };
        balance
    }

    #[test]
    fn a_new_record_is_zero_and_every_record_keeps_its_fields() {
        assert_eq!(Record::NEW.pack(), 0);
        let open = State::Open { balance: 65_535, calls: 255, over: -1.5e9 };
        for state in [open, State::Test { lost: 3.0 }, State::Alone { lost: 0.25 }, State::Proven] {
            for last_alone in [None, Some(false), Some(true)] {
                let record = Record { state, alike: 15, last_alone };
                assert_eq!(Record::unpack(record.pack()), record);
            }
        }
    }

    #[test]
    fn a_test_is_due_when_the_parts_have_lost_twelve_times_a_call() {
        assert_eq!(after_parts(&[900.0, 500.0]), (Record::NEW, None));
        assert_eq!(balance(after_parts(&[5_000.0; 2]).0), 2 * 32);
        let (three, lost) = after_parts(&[5_000.0; 3]);
        // The pool takes 937.5 ticks of work off the calling thread.
        assert_eq!(three.state, State::Test { lost: 4_937.5 });
        assert_eq!(lost, Some(12_000.0));
        assert_eq!(balance(after_parts(&[2_000.0; 11]).0), 11 * 8);
        assert_eq!(after_parts(&[2_000.0; 12]).0.state, State::Test { lost: 1_937.5 });
    }

    #[test]
    fn a_few_interrupted_calls_do_not_outweigh_the_others() {
        let ten = |interrupted: usize| {
            let calls = (0..10).map(|i| if i < interrupted { 1e6 } else { 200.0 });
            calls.collect::<Vec<f64>>().repeat(20)
        };
        assert_eq!(after_parts(&ten(1)), (Record::NEW, None), "one in ten");
        let state = after_parts(&ten(3)).0.state;
        assert!(matches!(state, State::Test { .. }), "three in ten: {state:?}");
    }

    #[test]
    fn a_test_that_the_calling_thread_wins_keeps_the_calls_on_it() {
        let after = after_parts(&[5_000.0; 3]).0.after_a_test(1_000.0, WORKERS);
        assert_eq!(after.state, State::Alone { lost: 4_937.5 });
        let next = after.after_a_part(9_000.0, 1_000.0, WORKERS);
        assert_eq!(next, (after, None), "its parts do not count");
        let opened = after.opened();
        assert_eq!(balance(opened), 64);
        let (bad, lost) = opened.after_a_part(9_000.0, 1_000.0, WORKERS);
        assert_eq!((bad.state, lost), (State::Test { lost: 8_937.5 }, Some(8_000.0)));
        let good = |record: Record, _| record.after_a_part(200.0, 1_000.0, WORKERS).0;
        assert_eq!((0..11).fold(opened, good), Record::NEW, "eleven good calls");
    }

    #[test]
    fn a_test_that_takes_as_long_as_the_pool_proves_the_pool() {
        let after = after_parts(&[5_000.0; 3]).0.after_a_test(8_000.0, WORKERS);
        assert_eq!(after.state, State::Proven);
        let next = after.after_a_part(9_000.0, 1_000.0, WORKERS);
        assert_eq!(next, (after, None), "its parts do not count");
        assert_eq!(balance(after.opened()), 0);
    }

    #[test]
    fn a_state_lasts_as_long_as_the_loss_and_longer_when_tests_end_alike() {
        let mut record = Record::NEW;
        let (mut short, mut long) = (Vec::new(), Vec::new());
        for _test in 0..7 {
            record = record.ended(State::Proven);
            short.push(record.lasts(10.0, 500.0));
            long.push(record.lasts(100.0, 500.0));
        }
        assert_eq!(short, [10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 500.0]);
        let doubled = [100.0, 200.0, 400.0, 800.0, 1_600.0, 3_200.0, 3_200.0];
        assert_eq!(long, doubled, "at most 32 times the loss");
        let other = record.ended(State::Alone { lost: 1.0 });
        assert_eq!(other.lasts(10.0, 500.0), 10.0, "the first test that ends the other way");
    }

    #[test]
    fn a_state_ends_with_its_time() {
        let times = PoolTimes::new();
        assert_eq!(times.turn(|| unreachable!("a new site reads no counter")), Turn::Usual);
        for _part in 0..3 {
            times.part_ended(5_000.0, 1_000.0, WORKERS);
        }
        assert!(times.starts_here());
        let test = times.turn(|| unreachable!("a test starts at any time"));
        assert_eq!(test, Turn::Alone { lost: 4_937.5, test: true });
        let began = read_tsc();
        times.test_ended_alone(1_000, WORKERS);
        let until = times.until.load(Relaxed);
        assert!(until - began >= 12_000, "12,000 ticks were lost before the test");
        assert_eq!(times.turn(|| until - 1), Turn::Alone { lost: 4_937.5, test: false });
        assert_eq!(times.turn(|| until), Turn::Usual);
        assert_eq!(times.turn(|| unreachable!("the state has ended")), Turn::Usual);
        times.reset();
        assert_eq!(times.word.load(Relaxed), 0);
    }

    #[test]
    fn a_part_in_which_the_computer_slept_does_not_keep_a_site_alone() {
        let hours = in_ticks(1e13);
        for alone in [1_000.0, in_ticks(1e9)] {
            let times = PoolTimes::new();
            for took in [hours, 5.0 * alone, 5.0 * alone] {
                times.part_ended(took, alone, WORKERS);
            }
            let State::Test { lost } = times.record().state else {
                panic!("no test is due: {:?}", times.record());
            };
            let most = in_ticks(MOST_LOST_NS).max(4.0 * alone);
            assert!(f64::from(lost) <= most + alone, "{lost} ticks lost by a part");
            assert!((times.until.load(Relaxed) as f64) < 4.0 * most, "the time after the test");
        }
    }

    #[test]
    fn the_first_two_calls_measure_an_item_and_then_one_in_sixty_four() {
        let times = PoolTimes::new();
        assert!(times.starts_here());
        assert_eq!(times.item(), None);
        times.set_item(200.0);
        assert!(times.starts_here(), "the first call can be slow");
        assert_eq!(times.item(), Some(200.0));
        times.set_item(4.0);
        assert_eq!(times.item(), Some(4.0));
        let mut at_once = 0;
        while !times.starts_here() {
            times.goes_at_once();
            at_once += 1;
        }
        assert_eq!(at_once, CALLS_A_MEASURE - 1);
        times.set_item(9_000.0);
        assert_eq!(times.item(), Some(4.0), "an interrupted call");
        times.set_item(8_000.0);
        assert_eq!(times.item(), Some(8_000.0), "the items take longer now");
        for _part in 0..3 {
            times.part_ended(5_000.0, 1_000.0, WORKERS);
        }
        assert!(times.starts_here(), "a test is due");
    }

    #[test]
    fn a_long_part_of_an_unmeasured_site_leads_to_a_measurement() {
        let times = PoolTimes::new();
        times.part_ended(a_slice() / 2.0, 0.0, WORKERS);
        assert!(!times.has_to_start_here(), "half as long as a lost slice");
        times.part_ended(a_slice(), 0.0, WORKERS);
        assert!(times.has_to_start_here());
        assert_eq!(times.record(), Record::NEW, "nothing was compared");
        times.set_item(1_000.0);
        assert!(!times.has_to_start_here());
        for _part in 0..3 {
            times.part_ended(5_000.0, 1_000.0, WORKERS);
        }
        assert!(times.has_to_start_here(), "a test is due");
    }

    #[test]
    fn a_test_that_needs_the_pool_proves_it_for_a_while() {
        let times = PoolTimes::new();
        times.test_ended_on_the_pool(1_000);
        times.test_ended_alone(1_000, WORKERS);
        assert_eq!(times.word.load(Relaxed), 0, "no test was running");
        for _part in 0..3 {
            times.part_ended(5_000.0, 1_000.0, WORKERS);
        }
        times.test_ended_on_the_pool(1_000);
        for _part in 0..9 {
            times.part_ended(5_000.0, 1_000.0, WORKERS);
        }
        assert_eq!(times.record().state, State::Proven);
        let until = times.until.load(Relaxed);
        assert_eq!(times.turn(|| until), Turn::Usual);
        times.part_ended(5_000.0, 1_000.0, WORKERS);
        assert_eq!(balance(times.record()), 32);
        assert_eq!(times.record().last_alone, Some(false), "the next test knows this one's end");
    }
}
