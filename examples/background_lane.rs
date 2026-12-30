//! What a foreground dispatch waits for when it arrives while a
//! background dispatch occupies every worker, with the background lane
//! (`JobPlan::in_background`) and without it.
//!
//! Each round runs seven arms, in an order that turns by one each round,
//! all in this process:
//!
//! - `solo`: the foreground dispatch on an idle pool.
//! - `none`: the foreground arriving during a plain dispatch whose body
//!   checks nothing.
//! - `flag`: the same, with the body checking a flag the foreground's
//!   caller sets before it dispatches, which is how a caller with no lane
//!   stops its own work.
//! - `lane`: the background plan, whose body checks nothing.
//! - `lane_item`: the background plan, whose body reads
//!   `flynnel::sched::foreground_waiting` before each item.
//! - `scope`: the background work as plain plans over several dispatches
//!   inside `par_iter::in_background_scope`, whose body checks nothing.
//! - `scope_until`: the same inside `par_iter::in_background_scope_until`,
//!   whose stop condition reads the flag of `flag`.
//!
//! Both dispatches go through one call line, as a resident whose idle
//! rounds time its requests' own dispatch would, and the foreground starts
//! once the background has run its entry probe and every worker has
//! taken an item. Each row reports, from the foreground's call, when its
//! first item started (`first_us`), when it returned (`wall_us`) and when
//! the background dispatch returned (`bg_us`), with the background items
//! that ran and whether the dispatch said it stopped.
//!
//! The rounds start once the process's host calibration has ended, since
//! its draw is a foreground dispatch on the pool and a background dispatch
//! stops for it.
//!
//! The run fails if a foreground item ran other than once, a background
//! item ran twice, a `lane` dispatch's or a scope's stop report disagrees
//! with whether all its items ran, or a background dispatch returned before the
//! foreground started.
//!
//! ```sh
//! cargo run --release --example background_lane -- 16 2000 200
//! ```

use std::env;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use flynnel::sched::par_iter::{
    for_each_chunk_indexed_min_leaf, in_background_scope, in_background_scope_until, last_background_stopped,
};
use flynnel::{JobPlan, LeafShape};

/// Items the background's entry probe runs on its caller before the
/// dispatch fans out, waited past before the foreground starts.
const PROBE_ITEMS: usize = 16;

/// How many dispatches the scope arms' background runs as, as a caller
/// with many dispatch sites does.
const SCOPE_DISPATCHES: usize = 8;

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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    Solo,
    None,
    Flag,
    Lane,
    LaneItem,
    Scope,
    ScopeUntil,
}

impl Arm {
    const ALL: [Arm; 7] =
        [Arm::Solo, Arm::None, Arm::Flag, Arm::Lane, Arm::LaneItem, Arm::Scope, Arm::ScopeUntil];

    fn label(self) -> &'static str {
        match self {
            Arm::Solo => "solo",
            Arm::None => "none",
            Arm::Flag => "flag",
            Arm::Lane => "lane",
            Arm::LaneItem => "lane_item",
            Arm::Scope => "scope",
            Arm::ScopeUntil => "scope_until",
        }
    }

    fn in_scope(self) -> bool {
        matches!(self, Arm::Scope | Arm::ScopeUntil)
    }

    fn in_background(self) -> bool {
        matches!(self, Arm::Lane | Arm::LaneItem)
    }
}

/// One arm's reading in one round, in microseconds from the
/// foreground's call.
#[derive(Clone, Copy, Default)]
struct Reading {
    first_us: u64,
    wall_us: u64,
    bg_us: Option<u64>,
    bg_ran: usize,
    stopped: bool,
    failures: u32,
}

/// The plan a grep resident gives both its requests and its idle rounds.
fn plan(items: usize) -> JobPlan {
    JobPlan::new(0, items as u32).with_leaf_shape(LeafShape::PortCompute)
}

/// Every dispatch here goes through this one line, so the foreground and
/// the background record their measurements at one call site.
#[inline(never)]
fn across(plan: &JobPlan, items: &mut [u8], body: impl Fn(&mut u8) -> bool + Sync) {
    for_each_chunk_indexed_min_leaf(plan, items, 1, |_, part| {
        for item in part.iter_mut() {
            if !body(item) {
                return;
            }
        }
    });
}

fn spin_for(us: u64) {
    let until = Instant::now() + Duration::from_micros(us);
    while Instant::now() < until {
        std::hint::spin_loop();
    }
}

fn run(arm: Arm, workers: usize, bg_items: usize, bg_item_us: u64, fg_items: usize, fg_item_us: u64) -> Reading {
    let flag = AtomicBool::new(false);
    let bg_done = AtomicUsize::new(0);
    let fg_first_ns = AtomicU64::new(u64::MAX);
    let mut bg = vec![0u8; bg_items];
    let mut fg = vec![0u8; fg_items];
    let mut reading = Reading::default();
    std::thread::scope(|scope| {
        let background = (arm != Arm::Solo).then(|| {
            let (flag, bg_done, bg) = (&flag, &bg_done, &mut bg);
            scope.spawn(move || {
                let body = |item: &mut u8| {
                    let stop = match arm {
                        Arm::Flag => flag.load(Ordering::Acquire),
                        Arm::LaneItem => flynnel::sched::foreground_waiting(),
                        Arm::Solo | Arm::None | Arm::Lane | Arm::Scope | Arm::ScopeUntil => false,
                    };
                    if stop {
                        return false;
                    }
                    spin_for(bg_item_us);
                    *item += 1;
                    bg_done.fetch_add(1, Ordering::Relaxed);
                    true
                };
                if arm.in_scope() {
                    // Plain plans, one dispatch each: the scope makes them
                    // background work, and a stop ends every one left.
                    let width = bg.len().div_ceil(SCOPE_DISPATCHES);
                    let parts = || {
                        for part in bg.chunks_mut(width) {
                            across(&plan(part.len()), part, body);
                        }
                    };
                    let answer = if arm == Arm::ScopeUntil {
                        in_background_scope_until(|| flag.load(Ordering::Acquire), parts)
                    } else {
                        in_background_scope(parts)
                    };
                    return (Instant::now(), answer.is_err());
                }
                let plan = if arm.in_background() { plan(bg_items).in_background() } else { plan(bg_items) };
                across(&plan, bg, body);
                (Instant::now(), arm.in_background() && last_background_stopped())
            })
        });
        if let Some(handle) = &background {
            let started = PROBE_ITEMS + 2 * workers;
            while bg_done.load(Ordering::Relaxed) < started && !handle.is_finished() {
                std::thread::sleep(Duration::from_micros(200));
            }
            let ran = bg_done.load(Ordering::Relaxed);
            if ran < started {
                eprintln!(
                    "FAIL {}: the background dispatch returned after {ran} items, before the foreground started",
                    arm.label()
                );
                reading.failures += 1;
            }
        }
        flag.store(true, Ordering::Release);
        let called = Instant::now();
        across(&plan(fg_items), &mut fg, |item| {
            fg_first_ns.fetch_min(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
            spin_for(fg_item_us);
            *item += 1;
            true
        });
        reading.wall_us = called.elapsed().as_micros() as u64;
        reading.first_us = fg_first_ns.load(Ordering::Relaxed) / 1_000;
        if let Some(handle) = background {
            let (returned, stopped) = match handle.join() {
                Ok(answer) => answer,
                Err(panic) => std::panic::resume_unwind(panic),
            };
            reading.bg_us = Some(returned.saturating_duration_since(called).as_micros() as u64);
            reading.stopped = stopped;
        }
    });
    reading.bg_ran = bg.iter().filter(|&&runs| runs == 1).count();
    if fg.iter().any(|&runs| runs != 1) {
        eprintln!("FAIL {}: a foreground item ran other than once", arm.label());
        reading.failures += 1;
    }
    if bg.iter().any(|&runs| runs > 1) {
        eprintln!("FAIL {}: a background item ran twice", arm.label());
        reading.failures += 1;
    }
    if (arm == Arm::Lane || arm.in_scope()) && reading.stopped != (reading.bg_ran < bg_items) {
        eprintln!(
            "FAIL {}: stopped={} with {} of {bg_items} items run",
            arm.label(),
            reading.stopped,
            reading.bg_ran
        );
        reading.failures += 1;
    }
    reading
}

fn median(mut values: Vec<u64>) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    Some(values[values.len() / 2])
}

fn shown(value: Option<u64>) -> String {
    match value {
        Some(v) => v.to_string(),
        None => "-".to_string(),
    }
}

fn main() {
    let rounds: usize = arg(1, 16);
    let bg_item_us: u64 = arg(2, 2_000);
    let fg_item_us: u64 = arg(3, 200);
    let workers = flynnel::sched::arena::global_local_arena().total_workers();
    let bg_items = workers * 64;
    let fg_items = workers * 8;
    let profile = flynnel::sched::par_iter::host_dispatch_profile();
    println!(
        "HOST workers={workers} bg_items={bg_items} bg_item_us={bg_item_us} \
         fg_items={fg_items} fg_item_us={fg_item_us} rounds={rounds} \
         dispatch_cost_ns={}",
        profile.dispatch_cost_ns
    );
    let mut rows: Vec<(Arm, Reading)> = Vec::with_capacity(rounds * Arm::ALL.len());
    let mut failures = 0u32;
    for round in 0..rounds {
        for k in 0..Arm::ALL.len() {
            let arm = Arm::ALL[(round + k) % Arm::ALL.len()];
            let r = run(arm, workers, bg_items, bg_item_us, fg_items, fg_item_us);
            println!(
                "ROW round={round} arm={} first_us={} wall_us={} bg_us={} bg_ran={} stopped={}",
                arm.label(),
                r.first_us,
                r.wall_us,
                shown(r.bg_us),
                r.bg_ran,
                r.stopped
            );
            failures += r.failures;
            rows.push((arm, r));
        }
    }
    let of = |arm: Arm, field: fn(&Reading) -> Option<u64>| {
        median(rows.iter().filter(|(a, _)| *a == arm).filter_map(|(_, r)| field(r)).collect())
    };
    let solo_wall = of(Arm::Solo, |r| Some(r.wall_us));
    for arm in Arm::ALL {
        let wall = of(arm, |r| Some(r.wall_us));
        let over_solo = wall.zip(solo_wall).map(|(w, s)| w.saturating_sub(s));
        let stopped = rows.iter().filter(|(a, r)| *a == arm && r.stopped).count();
        println!(
            "MEDIAN arm={} first_us={} wall_us={} wall_over_solo_us={} bg_us={} bg_ran={} stopped={stopped}/{rounds}",
            arm.label(),
            shown(of(arm, |r| Some(r.first_us))),
            shown(wall),
            shown(over_solo),
            shown(of(arm, |r| r.bg_us)),
            shown(of(arm, |r| Some(r.bg_ran as u64))),
        );
    }
    println!("BACKGROUND_LANE_DONE failures={failures}");
    if failures > 0 {
        std::process::exit(1);
    }
}
