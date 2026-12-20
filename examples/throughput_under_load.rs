//! Dispatch throughput with foreign load running, and with none.
//!
//! The acceptance criterion for every adaptive mechanism in the
//! scheduler: it must NEVER be slower than the same code without it,
//! and it must be FASTER when the host is contended. Decision quality -
//! a steadier class, a spread a neighbor cannot move, an SMT answer
//! that tracks the work - is the means. This is the end, and nothing
//! ships on the means alone.
//!
//! # What is different from the other harnesses here
//!
//! `class_loop_cost` and `smt_recovery` time a quiet window, apply load
//! between windows, and time another quiet window. That shape answers
//! what a load did to a DECISION after it passed. It cannot answer what
//! throughput was while the load was on, because no window overlaps it.
//!
//! Here the burners run DURING the measured window. The figure is
//! dispatches completed per second while that much of the machine
//! belongs to someone else.
//!
//! # Why it uses only common API
//!
//! One file, copied into both trees, so the two arms differ in the
//! library and in nothing else. A harness that reads accessors only one
//! side carries cannot span the comparison it exists to make.
//!
//! # The engagement line
//!
//! A mechanism that never ran produces the same clean uniform rows as
//! one that ran and did not help. The last line of a run reports what
//! each switch had to work with: how many leaves reached the sampled
//! on-core path, whether the on-core spread differs from the wall
//! spread, whether a window has been classified, what the SMT answer
//! came out as, how the resolved width compares to the width the
//! process is allowed, where the spin window ended up, and how often
//! this process's latch waits armed and took the monitor rung. A switch
//! whose figures are identical across its own on and off arms did not
//! engage, and its throughput row says nothing about the mechanism.
//!
//! # Why the per-item cost has to be large
//!
//! `classify_observed` returns on the mean alone below `port_heavy_ns`
//! and never reads the variance. So a workload cheaper than that per
//! item cannot show ANY spread-driven mechanism doing anything,
//! however irregular it is: the branch that would read the spread is
//! not taken. The run says so after its warm window rather than
//! producing rows that read as a mechanism with no effect.
//!
//! # Why the load can alternate
//!
//! `duty_ms` makes the burners spin and sleep in phase rather than burn
//! throughout. Steady contention gives every batch about the same
//! on-core share, and a statistic that weighs batches by that share
//! divides a weighted total by a weighted count, so a share common to
//! every batch cancels and the figure does not move. Alternating puts
//! contended and quiet batches in one window, which is the condition
//! such a weighting exists for.
//!
//! Each trial measures twice in this process: a control window with the
//! burners off and a loaded window with them on. It prints a
//! `throughput` row for the loaded window, a `control` row for the quiet
//! one, and a `retained` row giving loaded dispatches as a share of
//! quiet ones. A trial therefore takes twice `window_s` plus the
//! burners' settling time.
//!
//! `retained` is the figure a change has to hold or improve, and it is a
//! ratio taken inside one process, so pool startup, the calibration draw
//! and the machine's state at that moment are common to both arms
//! instead of dividing one process by another.
//!
//! The eighth argument picks the dispatch entry: `plain` (the default),
//! `indexed`, `triple`, `heartbeat` or `bucket`. They do not share a
//! leaf recorder, so a figure taken through one says nothing about the
//! others. `plain` reaches `record_leaf_sampled`; `indexed` and `triple`
//! reach `record_leaf_bracket_sampled`, which is the only path where the
//! on-core bracket's cost can be weighed. `heartbeat` and `bucket`
//! collect through `collect_indexed_heartbeat` and
//! `collect_indexed_token_bucket`, whose fillers record serial spans
//! against the site rather than leaves.
//!
//! ```sh
//! throughput_under_load <window_s> <load_threads> <trials> [smt_prior] \
//!     [duty_ms] [reps] [irregular] [entry] [block_items]
//! ```

use std::env;
use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use flynnel::sched::par_iter::{
    collect_indexed_heartbeat, collect_indexed_token_bucket, for_each_chunk_indexed_min_leaf,
    for_each_chunk_min_leaf, for_each_chunk_triple_min_leaf,
};
use flynnel::{CallSiteState, JobPlan, SiteRef};

static SITE: CallSiteState = CallSiteState::new();

const ITEMS: usize = 1 << 16;
const MIN_LEAF: usize = 256;

/// Items a dispatch covers through the two collect entries.
///
/// Both collects hand the work to their filler only at an item count the
/// library keeps private, 100,000 in every tree this harness has been
/// run against, and send a smaller batch to the plain indexed collect.
/// This sits above it. The engagement line's arm figures report whether
/// the heartbeat filler then ran, since its routing also reads the
/// site's spread.
const COLLECT_ITEMS: usize = 1 << 17;

fn arg<T>(n: usize, default: T) -> T
where
    T: std::str::FromStr,
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    match env::args().nth(n) {
        None => default,
        Some(text) => match text.parse() {
            Ok(value) => value,
            Err(err) => {
                eprintln!("argument {n} is not a valid value: {text:?} ({err})");
                std::process::exit(2);
            }
        },
    }
}

/// The plan every dispatch here runs under.
///
/// `smt_prior` asks for the SMT prior that `effective_use_smt` needs
/// before it consults anything: with the prior false the method returns
/// on its first line and the variance switch is never read. The shape
/// `(0, 1 << 16)` classifies as `Streaming`, whose profile parks
/// siblings, so the prior is false unless a caller sets it.
fn plan(smt_prior: bool) -> JobPlan {
    let plan = JobPlan::new(0, ITEMS as u32).with_site(SiteRef::new(&SITE));
    if smt_prior { plan.with_smt() } else { plan }
}

/// One item: how many rounds it costs, and what it accumulates.
///
/// The cost travels alongside the item rather than being derived from
/// its index, so the leaf body needs no index and any of the three
/// entries can carry the same work. Which one a run picks decides how
/// its leaves are recorded, and so which counters the engagement line
/// can report: see [`Entry`] for what each reaches.
///
/// Deriving it from the accumulator instead would drift: every
/// dispatch rewrites the buffer, so two arms that completed different
/// numbers of dispatches would be running different work.
#[derive(Clone, Copy)]
struct Item {
    reps: u32,
    acc: u64,
}

/// How much work the item at `index` costs.
///
/// Mode 0 gives every item `reps` rounds. Mode 1 varies them
/// deterministically with the index, in `1 ..= 2 * reps - 1`, so the
/// mean is `reps` and the shapes are comparable in total work while
/// differing in spread. Mode 2 draws the same way but once per block of
/// [`BLOCK_ITEMS`], so every item in a block costs alike.
///
/// The classifier reads leaf times over a tick's window, and both scales
/// average. A leaf averages its items, so mode 1's per-item cv^2 near
/// 333 per mille reaches the window as about nothing: measured
/// cv2_window 0 at reps 8192. A block larger than the window averages
/// the other way, since a window holding one block sees uniform work:
/// measured cv2_window 3 at a 2048-item block, against a wall cv^2 of
/// 351. The block has to sit between the two.
#[inline]
fn reps_at(index: usize, reps: u32, irregular: u8, block_items: usize) -> u32 {
    if irregular == 0 || reps < 2 {
        return reps;
    }
    // Floored at one, so a block size of zero groups nothing rather
    // than dividing by it.
    let key = if irregular >= 2 { index / block_items.max(1) } else { index };
    let h = (key as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    // Saturating, so a reps above half of u32 yields a narrower span
    // rather than wrapping to a small one in release.
    let span = reps.saturating_mul(2).saturating_sub(1).max(1);
    1 + (h >> 33) as u32 % span
}

/// Default items sharing one draw in mode 2, overridable as the ninth
/// argument.
///
/// The figure that clears the classifier's uniform edge is a property
/// of the host, because the block only matters relative to a leaf and
/// leaf size differs between hosts. On a 24-thread Windows host at reps
/// 8192, reading cv2_window off the engagement line: 256 items gives
/// 40, 512 gives 51, 2048 gives 3. On Ubuntu in a 16-processor virtual
/// machine on a Ryzen 7 5700G 512 gives
/// 17, and the edge is 50 on both.
///
/// So this default is one host's answer and a run on another host
/// sweeps the argument rather than trusting it.
const BLOCK_ITEMS: usize = 512;

/// Which dispatch entry a run measures.
///
/// The entries do not share a leaf recorder, so a figure taken through
/// one says nothing about the others. `Plain` reaches
/// `record_leaf_sampled`; `Indexed` and `Triple` reach
/// `record_leaf_bracket_sampled`, which times every leaf and brackets
/// one in the stride. A run that means to weigh the bracket has to ask
/// for an entry that can reach it.
///
/// `Heartbeat` and `Bucket` collect into a new vector and copy it back,
/// so a dispatch does the in-place entries' per-item work over
/// [`COLLECT_ITEMS`] items, plus the allocation and the copy. Their
/// fillers record serial spans, the heartbeat's between promotions and
/// the bucket's before its one promotion, and neither brackets a leaf.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Entry {
    Plain,
    Indexed,
    Triple,
    Heartbeat,
    Bucket,
}

impl Entry {
    fn parse(name: &str) -> Option<Self> {
        match name {
            "plain" => Some(Self::Plain),
            "indexed" => Some(Self::Indexed),
            "triple" => Some(Self::Triple),
            "heartbeat" => Some(Self::Heartbeat),
            "bucket" => Some(Self::Bucket),
            _ => None,
        }
    }

    /// Items one dispatch covers.
    fn items(self) -> usize {
        match self {
            Self::Plain | Self::Indexed | Self::Triple => ITEMS,
            Self::Heartbeat | Self::Bucket => COLLECT_ITEMS,
        }
    }

    /// Whether any leaf this entry records can carry an on-core reading.
    fn brackets(self) -> bool {
        match self {
            Self::Plain | Self::Indexed | Self::Triple => true,
            Self::Heartbeat | Self::Bucket => false,
        }
    }
}

#[inline]
fn grind(slot: &mut Item) {
    let mut acc = slot.acc;
    for _ in 0..slot.reps {
        acc = acc.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    }
    slot.acc = black_box(acc);
}

/// Dispatches completed in `measured`, with whatever else is running.
///
/// Every entry runs the same per-item body over the same buffer, so a
/// difference between two entries is the dispatch path and not the work.
fn window(
    buf: &mut [Item],
    aux: &mut [Item],
    measured: Duration,
    smt_prior: bool,
    entry: Entry,
) -> u64 {
    let start = Instant::now();
    let mut dispatches = 0u64;
    while start.elapsed() < measured {
        let plan = plan(smt_prior);
        match entry {
            Entry::Plain => {
                for_each_chunk_min_leaf(&plan, buf, MIN_LEAF, |chunk| {
                    for slot in chunk.iter_mut() {
                        grind(slot);
                    }
                });
            }
            Entry::Indexed => {
                for_each_chunk_indexed_min_leaf(&plan, buf, MIN_LEAF, |_start, chunk| {
                    for slot in chunk.iter_mut() {
                        grind(slot);
                    }
                });
            }
            Entry::Triple => {
                // The triple entry writes `out` from two reads, so the
                // body differs in shape from the others by necessity.
                // The rounds per item are the same, which is what the
                // per-item cost is made of.
                for_each_chunk_triple_min_leaf(
                    &plan,
                    aux,
                    buf,
                    buf,
                    MIN_LEAF,
                    |out, a, _b| {
                        for i in 0..out.len() {
                            out[i].reps = a[i].reps;
                            out[i].acc = a[i].acc;
                            grind(&mut out[i]);
                        }
                    },
                );
            }
            Entry::Heartbeat => {
                let src: &[Item] = buf;
                let out = collect_indexed_heartbeat(&plan, src.len(), |i| {
                    let mut slot = src[i];
                    grind(&mut slot);
                    slot
                });
                buf.copy_from_slice(&out);
            }
            Entry::Bucket => {
                // One token a round, the item's own cost in the unit the
                // body spends it in.
                let src: &[Item] = buf;
                let out = collect_indexed_token_bucket(
                    &plan,
                    src.len(),
                    |i| src[i].reps,
                    |i| {
                        let mut slot = src[i];
                        grind(&mut slot);
                        slot
                    },
                );
                buf.copy_from_slice(&out);
            }
        }
        dispatches += 1;
    }
    dispatches
}

/// Burners held for the lifetime of the returned guard.
struct Load {
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl Load {
    /// `duty_ms` of zero burns for the whole window. Any other value
    /// alternates: every burner spins for that many milliseconds and
    /// sleeps for the same, all of them off one shared origin so they
    /// stay in phase. Staggered burners would sum to a steady load,
    /// which is the one shape the batch weighting cannot read.
    fn start(n: usize, duty_ms: u64) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let origin = Instant::now();
        // The period as a type that cannot be zero, so the burner loop
        // divides without a guard beside it.
        let period = std::num::NonZeroU64::new(duty_ms);
        let mut threads = Vec::with_capacity(n);
        for _ in 0..n {
            let stop = Arc::clone(&stop);
            threads.push(std::thread::spawn(move || {
                let mut acc = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    if let Some(period) = period {
                        let phase = origin.elapsed().as_millis() as u64 / period.get();
                        if phase % 2 == 1 {
                            std::thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                    }
                    for _ in 0..4_096 {
                        acc = acc.wrapping_mul(2_862_933_555_777_941_757).wrapping_add(3);
                    }
                    black_box(acc);
                }
            }));
        }
        Self { stop, threads }
    }

    /// Stop the burners and report any that panicked, rather than
    /// dropping the join result: a burner that died early means the
    /// window was less loaded than the row claims.
    fn stop(self) {
        self.stop.store(true, Ordering::Relaxed);
        for (t, handle) in self.threads.into_iter().enumerate() {
            if let Err(panic) = handle.join() {
                eprintln!("load thread {t} panicked, so the window carried less load than stated: {panic:?}");
            }
        }
    }
}

/// A figure that may not have been measured, printed so the two cases
/// are distinguishable. A dash is no reading; zero is a reading of
/// zero, which for a spread means perfectly uniform work.
fn reading(value: Option<u64>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "-".to_string(),
    }
}

/// What each switch had to work with by the end of the run.
///
/// Read against the same line from the arm the switch was off in. Two
/// arms whose engagement figures match ran the same code whatever the
/// throughput rows did.
fn engagement(smt_prior: bool, duty_ms: u64, reps: u32, irregular: u8, block_items: usize) {
    let plan = plan(smt_prior);
    let site = &SITE;
    println!(
        "engagement duty_ms={duty_ms} reps={reps} irregular={irregular} \
         block_items={block_items} \
         leaves={} oncore_items={} per_item_ns={} cv2_wall={} \
         cv2_oncore={} cv2_window={} cv2_window_min={} cv2_window_max={} \
         window_ticks={} class={:?} workers={} allowed={} smt={} \
         smt_declined={} smt_allowed={} \
         spin_adaptive={} spin_window={} spin_adapts={} idle_yields={} \
         join_park={} join_parks={} slot_park_now={} join_park_oversubscribed={} long_yields={} \
         latch_monitor={} latch_monitor_arms={} latch_monitor_waits={} \
         arm_ewma_default_ns={} arm_ewma_alternative_ns={}",
        site.leaf_count(),
        site.oncore_items(),
        reading(site.per_item_ns()),
        reading(site.per_item_cv2_per_mille()),
        reading(site.per_item_oncore_cv2_per_mille()),
        reading(site.window_cv2_per_mille()),
        reading(site.window_cv2_range_per_mille().map(|(lo, _)| lo)),
        reading(site.window_cv2_range_per_mille().map(|(_, hi)| hi)),
        site.window_ticks(),
        site.learned_class(),
        plan.resolved_workers(),
        flynnel::sched::host_width::allowed_parallelism(),
        plan.effective_use_smt(),
        flynnel::sched::plan::smt_window_decisions().0,
        flynnel::sched::plan::smt_window_decisions().1,
        flynnel::sched::spin_adaptive(),
        flynnel::sched::spin_window(),
        flynnel::sched::spin_adapt_decisions(),
        flynnel::sched::total_idle_yields(),
        flynnel::sched::levers::join_park(),
        flynnel::total_join_parks(),
        flynnel::sched::levers::slot_park_now(),
        flynnel::sched::levers::join_park_oversubscribed(),
        flynnel::total_long_yields(),
        flynnel::sched::levers::latch_monitor(),
        flynnel::sched::total_latch_monitor_arms(),
        flynnel::sched::total_latch_monitor_waits(),
        reading(Some(site.arm_ewmas().0).filter(|ns| *ns > 0)),
        reading(Some(site.arm_ewmas().1).filter(|ns| *ns > 0)),
    );
}

fn main() {
    let window_s: u64 = arg(1, 5);
    let load_threads: usize = arg(2, 12);
    let trials: usize = arg(3, 5);
    let smt_prior: bool = arg::<u8>(4, 0) != 0;
    let duty_ms: u64 = arg(5, 0);
    let reps: u32 = arg(6, 16);
    let irregular: u8 = arg::<u8>(7, 0);
    let entry_name: String = arg(8, "plain".to_string());
    let block_items: usize = arg(9, BLOCK_ITEMS);
    let Some(entry) = Entry::parse(&entry_name) else {
        eprintln!(
            "entry must be plain, indexed, triple, heartbeat or bucket, and was {entry_name:?}"
        );
        std::process::exit(2);
    };

    if reps == 0 {
        eprintln!("reps must be at least one, or the leaf body does nothing");
        std::process::exit(2);
    }

    // Which arm this process is. Printed rather than assumed, because a
    // switch that failed to engage produces rows indistinguishable from
    // the other arm's, and the driver's label would be the only record
    // of an intent that did not take effect.
    eprintln!("levers: {}", flynnel::sched::levers::describe());
    // The entries do not share a leaf recorder, so a row means nothing
    // without knowing which one produced it. Printed on both streams
    // because the rows go to stdout and the switches to stderr, and a
    // reader may have only one of them.
    eprintln!("entry {entry_name}");
    println!("entry {entry_name}");

    // The SMT switch is read inside `effective_use_smt`, past a return
    // that fires when the plan's prior is false. Asking for the prior
    // and not getting it leaves a run that cannot reach the switch,
    // and whose rows would look exactly like a switch that did not
    // help.
    if smt_prior && !plan(true).use_smt {
        eprintln!(
            "the SMT prior was asked for and the plan does not carry it, so \
             effective_use_smt short-circuits and no arm here can reach the \
             window switch; nothing is measured"
        );
        std::process::exit(2);
    }

    let measured = Duration::from_secs(window_s);
    // The per-item cost is fixed here, once, so every dispatch of every
    // arm runs the same work whatever order the buffer reaches.
    let mut buf: Vec<Item> = (0..entry.items())
        .map(|i| Item { reps: reps_at(i, reps, irregular, block_items), acc: i as u64 })
        .collect();
    // The triple entry needs somewhere to write. Allocated for every
    // entry, so the three in-place entries hold the same memory whichever
    // one runs and a comparison among them is not also a comparison
    // between allocations. The collect entries hold a larger buffer and
    // allocate on every dispatch, so they compare only with themselves.
    let mut aux: Vec<Item> = vec![Item { reps: 1, acc: 0 }; ITEMS];

    // One warm window, discarded: the first dispatches of a process pay
    // pool startup and the site's first classifier ticks, which belong
    // to no arm.
    let warm = window(&mut buf, &mut aux, Duration::from_secs(1), smt_prior, entry);
    if warm == 0 {
        eprintln!("the warm window ran no dispatches; raise the window length");
        std::process::exit(2);
    }

    // classify_observed returns on the mean alone below port_heavy_ns
    // and never reads the variance. Every switch here that acts on a
    // spread is therefore unreachable at a per-item cost under that
    // threshold, whatever the spread is, and a run below it produces
    // rows that look exactly like a mechanism that did not help.
    let heavy = flynnel::sched::adaptive_profile::class_thresholds()
        .port_heavy_ns
        .load(std::sync::atomic::Ordering::Relaxed);
    match SITE.per_item_ns() {
        Some(ns) if ns < heavy => eprintln!(
            "this workload costs {ns} ns an item and classify_observed reads the \
             variance only at {heavy} and above, so no spread-driven switch can \
             change a class here; raise reps"
        ),
        Some(_) => {}
        None => eprintln!(
            "the site reported no per-item cost after the warm window, so whether \
             the variance branch is reachable is unknown"
        ),
    }

    // Each trial measures both arms in this process: a control window
    // with the burners off and a loaded window with them on. Two
    // processes would carry their own pool startup, their own
    // calibration draw and their own place in the machine's day, and a
    // ratio between them would divide by all of it.
    //
    // The arms alternate by trial so neither always runs first. A window
    // is worth a few percent more in one position than the other, and
    // an order held fixed would put that difference in the ratio.
    for t in 1..=trials {
        let control_first = t % 2 == 1;

        let mut control = 0u64;
        let mut loaded = 0u64;

        for half in 0..2 {
            let run_control = (half == 0) == control_first;
            if run_control {
                control = window(&mut buf, &mut aux, measured, smt_prior, entry);
            } else {
                let load = (load_threads > 0).then(|| Load::start(load_threads, duty_ms));
                // Let the burners reach the cores before timing, or the
                // early part of the window carries less load than the
                // row claims.
                if load.is_some() {
                    std::thread::sleep(Duration::from_millis(250));
                }
                loaded = window(&mut buf, &mut aux, measured, smt_prior, entry);
                if let Some(load) = load {
                    load.stop();
                }
            }
        }

        let control_per_s = control as f64 / window_s as f64;
        let loaded_per_s = loaded as f64 / window_s as f64;
        // Dispatches under load as a share of dispatches quiet. This is
        // what a change has to hold or improve, and it is a ratio within
        // one process rather than across two.
        let retained = if control > 0 { loaded as f64 / control as f64 } else { 0.0 };

        println!("throughput {load_threads} {t} {loaded} {loaded_per_s:.2}");
        println!("control {load_threads} {t} {control} {control_per_s:.2}");
        println!(
            "retained {load_threads} {t} {retained:.4} control_first={control_first}"
        );
    }

    engagement(smt_prior, duty_ms, reps, irregular, block_items);

    // The on-core switch is read inside record_leaf_sampled, and only
    // the plain steal-driven bisect calls that. A dispatch entry that
    // records every leaf through record_leaf takes no bracket, so the
    // switch is on and nothing happens - and the rows look exactly like
    // a mechanism that did not help. An arm that asked for it and took
    // no reading says so rather than being read as a result. The collect
    // entries record spans and unbracketed leaves by design, so for them
    // the absence is the expected reading.
    if entry.brackets() && flynnel::sched::levers::oncore_spread() && SITE.oncore_items() == 0 {
        eprintln!(
            "the on-core switch is on and no leaf carried an on-core reading, so the \
             {entry_name} entry never reached a recorder that brackets and the switch \
             did nothing here"
        );
        std::process::exit(4);
    }
}
