//! What a process that makes one call pays to leave its race behind.
//!
//! A command-line consumer scanning one file makes one call a process,
//! so whether its race reaches the next process decides whether it races
//! on every run. One process, one line: the placement its first choice
//! gave a bucket, and how long recording that call took on this thread,
//! which is where a stored race writes the site file.
//!
//! Run it several times in a row against one directory that starts empty
//! and read the lines in order. A stored race shows as a dearer record,
//! and a bucket warmed across runs shows as a first choice of `Cpu`, the
//! cheaper side, with nothing raced.
//!
//! ```sh
//! FLYNNEL_CALIBRATION_DIR=/fresh/dir site_race_cost
//! ```

use std::time::Instant;

use flynnel::Placement;
use flynnel::sched::call_site::site_for_key;

/// The site every run of this example reaches.
const KEY: u64 = 0x0224_C01D_0000_0001;

/// The bucket's batch size.
const BATCH: u32 = 1 << 14;

/// What each side of a race reads, with the CPU the cheaper.
const CPU_NS: u64 = 400_000;
const BACKEND_NS: u64 = 950_000;

fn main() {
    let site = site_for_key(KEY).get();
    let choice = site.choose_placement(BATCH);
    let (cpu_ns, backend_ns) = match choice {
        Placement::Race => (Some(CPU_NS), Some(BACKEND_NS)),
        _ => (Some(CPU_NS), None),
    };
    let started = Instant::now();
    site.record_placement(BATCH, cpu_ns, backend_ns);
    let record_us = started.elapsed().as_secs_f64() * 1e6;
    println!("choice {choice:?} record_us {record_us:.1}");
}
