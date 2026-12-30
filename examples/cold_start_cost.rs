//! What a process pays before its first parallel job returns.
//!
//! A command-line consumer runs one process per call, so the pool's
//! start and its first dispatch are in every run it makes. One process,
//! one line: the pool's start, then the first and second dispatch of
//! one small job. The second dispatch is the control for the first:
//! the same job in the same process, with nothing left to do once.
//!
//! A fixed serial body, which touches no pool and no allocator, runs on
//! this thread before the start and after the second dispatch. It is the
//! same-process control for contention: a figure over it stays valid where the
//! absolute figure moves with what else the box is running.
//!
//! One start per process, so a spread needs the process run repeatedly.
//! Point every run at a calibration directory an earlier run settled:
//! a run with no stored record measures its dispatch profile, and that
//! reads as a dearer start or first dispatch.
//!
//! ```sh
//! FLYNNEL_CALIBRATION_DIR=/settled/dir cold_start_cost
//! ```

use std::hint::black_box;
use std::time::Instant;

use flynnel::sched::JobPlan;
use flynnel::sched::arena::global_local_arena;
use flynnel::sched::par_iter::for_each_chunk_indexed_min_leaf;

/// Items in the job each dispatch runs.
const ITEMS: usize = 1000;

/// Square roots in the serial control.
const CONTROL_ROOTS: u32 = 100_000;

/// The serial control, in microseconds.
fn control_us() -> f64 {
    let started = Instant::now();
    let mut value = black_box(2.0f64);
    for _ in 0..CONTROL_ROOTS {
        value = (value + 1.0).sqrt();
    }
    black_box(value);
    started.elapsed().as_secs_f64() * 1e6
}

/// One dispatch of the job, in microseconds.
fn dispatch_us(items: &mut [u64]) -> f64 {
    let plan = JobPlan::new(6, ITEMS as u32);
    let started = Instant::now();
    for_each_chunk_indexed_min_leaf(&plan, items, 1, |start, chunk| {
        for (offset, item) in chunk.iter_mut().enumerate() {
            *item = item.wrapping_add((start + offset) as u64);
        }
    });
    started.elapsed().as_secs_f64() * 1e6
}

fn main() {
    let mut items = vec![0u64; ITEMS];
    let control_before_us = control_us();
    let started = Instant::now();
    let workers = global_local_arena().total_workers();
    let start_us = started.elapsed().as_secs_f64() * 1e6;
    let first_us = dispatch_us(&mut items);
    let second_us = dispatch_us(&mut items);
    let control_after_us = control_us();
    let sum: u64 = items.iter().fold(0, |sum, item| sum.wrapping_add(*item));
    println!(
        "start_us {start_us:.1} first_us {first_us:.1} second_us {second_us:.1} \
         workers {workers} sum {sum} control_before_us {control_before_us:.1} \
         control_after_us {control_after_us:.1}"
    );
}
