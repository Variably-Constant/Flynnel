//! What a race of arms that return at once costs, for each race that
//! forks on a pinned plan, under three plans: one the tier step runs
//! inline, one the indexed walker probes, and one already on the pool
//! with SMT on. `explore_select` beside them takes its plan as given in
//! both builds, so it is the cell the change does not affect.
//!
//! Each cell runs quiet and beside threads spinning on every logical
//! processor, and each race and plan pair has a call site of its own, as
//! a race called from one place in a program has. Built from two trees,
//! the same cells compare two builds: run the base build, the tip build
//! and the base again from a second file as the copy, one process a run,
//! and read each cell's tip against the base beside the copy's.
//!
//!   cargo bench --bench race_dispatch

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};

use flynnel::sched::call_site::{CallSiteState, SiteRef};
use flynnel::{
    Anytime, JobPlan, explore_select, race_any, race_deadline, race_quorum, race_refute,
    race_variants,
};

/// Threads spinning until dropped.
struct Spinners {
    stop: Arc<AtomicBool>,
    threads: Vec<std::thread::JoinHandle<u64>>,
}

impl Spinners {
    fn start(count: usize) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let threads = (0..count)
            .map(|_| {
                let stop = Arc::clone(&stop);
                std::thread::spawn(move || {
                    let mut spins = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        spins = black_box(spins.wrapping_add(1));
                    }
                    spins
                })
            })
            .collect();
        Self { stop, threads }
    }
}

impl Drop for Spinners {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for thread in self.threads.drain(..) {
            if let Err(panicked) = thread.join() {
                panic!("a spinner panicked: {panicked:?}");
            }
        }
    }
}

/// The races timed, in the order their call sites are laid out.
const RACES: [&str; 6] = [
    "race_any",
    "race_quorum",
    "race_variants",
    "race_refute",
    "race_deadline",
    "explore_select",
];

/// The plans each race runs under: routed inline by the tier step,
/// probed by the indexed walker, and on the pool with SMT on.
const PLANS: [&str; 3] = ["inline", "probed", "smt"];

/// One call site per race and plan.
static SITES: [CallSiteState; RACES.len() * PLANS.len()] =
    [const { CallSiteState::new() }; RACES.len() * PLANS.len()];

/// Runs race `which` once on `plan`, its arms returning at once.
fn race_once(which: usize, plan: &JobPlan) {
    match which {
        0 => {
            black_box(race_any(plan, 2, |i, _token| i));
        }
        1 => {
            black_box(race_quorum(plan, 4, 1, |i, _token| i));
        }
        2 => {
            black_box(race_variants(plan, |_| Some(1u32), |_| Some(2u32), |_| 3u32));
        }
        3 => {
            black_box(race_refute::<u32, u32, _, _>(plan, |_| Some(1), |_| None));
        }
        4 => {
            black_box(race_deadline(plan, Duration::ZERO, 2, |i, any: &Anytime<usize>| {
                any.submit(i as f64, i);
            }));
        }
        _ => {
            black_box(explore_select(plan, 2, |i| i, |a, b| a < b));
        }
    }
}

fn bench_all(c: &mut Criterion) {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .expect("logical processor count");
    eprintln!("race_dispatch logical_processors={logical}");

    let plans = [JobPlan::new(4, 100), JobPlan::new(6, 1024), JobPlan::new(6, 8)];

    for (label, spinners) in [("quiet", 0), ("all", logical)] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("race_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        for (p, plan) in plans.iter().enumerate() {
            for (which, race) in RACES.iter().enumerate() {
                let sited = plan.with_site(SiteRef::new(&SITES[p * RACES.len() + which]));
                group.bench_function(format!("{race}_{}", PLANS[p]), |b| {
                    b.iter(|| race_once(which, black_box(&sited)))
                });
            }
        }
        group.finish();
        drop(load);
    }
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
