//! A draw of the host dispatch profile made on a pool worker whose peers
//! have parked. The dispatch cost it ends up with must be a dispatch: a
//! job passed to another thread and a latch waited on, not the worker's
//! own inline pass, which pops the half it just pushed.
//!
//! The pool's start draws the profile on a thread of its own, so a
//! worker gets to the draw by calling `calibrate_host_dispatch`, as a
//! job on the pool may; the join here makes that call on a worker, once
//! the start's draw has been installed.
//!
//! A test binary of its own, because the profile and the calibration
//! directory are per process, and another test's queries would race the
//! draws this one makes.
//!
//! Its assertion compares two timings, so it is valid only in an optimized
//! build: in a debug build a worker's inline pass costs about what a
//! dispatch does, and the two cannot be told apart. The gate runs it
//! under the release-test profile.

use std::hint::black_box;
use std::time::{Duration, Instant};

use flynnel::sched::par_iter::{
    calibrate_host_dispatch, host_dispatch_profile, measured_collapse_threshold_ns,
};
use flynnel::{JobPlan, LeafShape};

#[test]
fn a_profile_first_requested_on_a_worker_whose_peers_parked_is_a_dispatch() {
    // A calibration directory of this test's own, so no stored record
    // serves and the query below has to measure.
    let dir = std::env::temp_dir().join(format!("flynnel-cal-first-on-worker-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("this test's calibration directory can be made");
    // SAFETY: set before this process's first dispatch and first
    // profile query, while no other thread of the test runs.
    unsafe {
        std::env::set_var("FLYNNEL_CALIBRATION_DIR", &dir);
        std::env::remove_var("FLYNNEL_HOST_PROFILE_NS");
    }

    let workers = flynnel::sched::arena::global_local_arena().local_worker_count();
    // The start's draw, waited for: an outside caller querying while it is
    // in flight waits for it to be installed.
    host_dispatch_profile();
    let before = measured_collapse_threshold_ns();
    // Long past any spin window, so every worker has parked, as they have
    // in a process whose pool was idle before its first dispatch.
    std::thread::sleep(Duration::from_millis(500));

    // The chunk runner's outer plan: an explicit leaf shape with a batch
    // of eight, which the pool always takes. An outside caller runs none
    // of its join's work, so the draw runs on a worker. The start's draw
    // is the only record in this test's directory and one draw alone is
    // stored provisional and not served, so this one measures.
    let onto_a_worker = JobPlan::new(0, 8).with_leaf_shape(LeafShape::PortCompute);
    let (on_worker, ()) = flynnel::join(&onto_a_worker, calibrate_host_dispatch, || ());
    // Drawn again from outside the pool, which is what the figure
    // describes. This measures rather than reading back: the first draw
    // is the only record in this test's directory, and one draw alone is
    // stored provisional and not served.
    let from_outside = calibrate_host_dispatch();

    // The inline pass itself, measured as the control: once the peers
    // have parked again, a join a worker makes on the plan the profile's
    // own samples use pops back the half it pushed.
    std::thread::sleep(Duration::from_millis(500));
    let (inline_ns, ()) = flynnel::join(&onto_a_worker, inline_pass_ns, || ());
    println!(
        "FIRST_ON_PARKED_WORKER workers={workers} measured_before={before:?} dispatch={} \
         collapse={} wake={} outside_dispatch={} outside_collapse={} outside_wake={} \
         inline={inline_ns}",
        on_worker.dispatch_cost_ns,
        on_worker.collapse_threshold_ns,
        on_worker.jec_wake_threshold_ns,
        from_outside.dispatch_cost_ns,
        from_outside.collapse_threshold_ns,
        from_outside.jec_wake_threshold_ns
    );

    assert!(before.is_some(), "the pool's start drew the profile on a thread of its own");
    if workers < 2 {
        println!("FIRST_ON_PARKED_WORKER_UNREACHED the pool has {workers} worker, so no join is passed to another");
        return;
    }
    // A worker that timed its own inline pass would draw the control's
    // figure, rounded to its clock's tick: about 100 ns on a 24-thread
    // Windows host, whose clock ticks every 100 ns, and 170 to 181 ns on
    // Ubuntu 24.04 in a 16-processor virtual machine on a Ryzen 7 5700G. A
    // dispatch drawn on a worker read 800 to 1,600
    // ns over eight gates on the Windows host. More than twice the control
    // tells the two apart with room either side, whichever way the tick
    // rounds the inline figure, and both come from this process, so a
    // load that slows one slows the other.
    assert!(
        on_worker.dispatch_cost_ns > inline_ns.saturating_mul(2),
        "the first query, on a worker, drew a dispatch cost of {} ns against an inline pass of \
         {inline_ns} ns timed on a worker in this process, so the worker timed its own inline pass",
        on_worker.dispatch_cost_ns
    );
}

/// Joins in one sample of the inline control.
const INLINE_BATCH: u32 = 16;

/// Samples of the inline control; the fastest is kept.
const INLINE_SAMPLES: u32 = 64;

/// One join's cost when the calling worker pops back the half it pushed,
/// in nanoseconds: the fastest of `INLINE_SAMPLES` batches of
/// `INLINE_BATCH` joins on the plan the host profile's own samples use,
/// per join. A join a woken peer took raises its batch and so cannot
/// lower the figure, and a batch resolves a join shorter than the clock's
/// tick.
fn inline_pass_ns() -> u64 {
    let plan = JobPlan::new(0, 2);
    (0..INLINE_SAMPLES)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..INLINE_BATCH {
                black_box(flynnel::join(&plan, || black_box(1u32), || black_box(2u32)));
            }
            start.elapsed().as_nanos() as u64 / u64::from(INLINE_BATCH)
        })
        .min()
        .expect("INLINE_SAMPLES is not zero")
}
