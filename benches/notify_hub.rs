//! The notify hub's hand-offs, and the IO pool and the hybrid pipeline built
//! on it: quiet, beside threads spinning on all but two logical processors,
//! and beside half again as many spinning threads as there are logical
//! processors, so more threads want to run than there are cores.
//!
//! - `hub_round_trip_1`: one item through a one-consumer hub and back
//!   through a second, the single-consumer wake on both legs.
//! - `hub_drain_4`: a burst of 256 items through a hub with four consumer
//!   threads, timed until every item is taken, the consumers going idle
//!   between bursts.
//! - `hybrid_pipeline_1`, `hybrid_pipeline_400`: one input, and 400, each
//!   8192 values wide, through the hybrid pipeline's three stage threads
//!   and the one-consumer hubs between them.
//! - `io_pool_start_n`: n tasks submitted to a pool of n workers built just
//!   before, timed until all n have started. Each task works for 20 ms and
//!   returns, so a task left queued starts when a worker frees and the
//!   round reads that wait.
//! - `io_pool_drain_n`: 1000 short tasks through a pool of n workers, timed
//!   until all have run.
//! - `io_pool_idle_n`, quiet only: the processor time a pool of n idle
//!   workers spends in 50 ms of wall time. On Windows the figure is the
//!   process's cycle count, read in nanosecond units, so only its ratio
//!   between builds means anything. It follows the wait the process-wide
//!   controller has settled on by then: a worker in a monitor wait stays
//!   on its processor and counts as running, one in a kernel park does
//!   not. The controller's report is printed to stderr before and after
//!   the cell so each run shows which wait it read.
//!
//! With NOTIFY_HUB_PROFILE=installed the host's dispatch profile is
//! installed first, which sets how long the hub's waiters poll before they
//! park; unset, it is not, as in a process that never uses the pool.
//!
//! n is the logical processor count. Built from two trees, the same cells
//! compare two builds of the hub: run the base build, the tip build and the
//! base again from a second file as the copy, one process a run, and read
//! each cell's tip against the base beside the copy's.
//!
//!   cargo bench --bench notify_hub

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};

use flynnel::sched::IoPool;
use flynnel::{JobPlan, hybrid_pipeline};
use flynnel::sched::notify_ring::NotifyHub;
use flynnel::sched::sleep::wait_controller;

const BURST: usize = 256;
const POOL_TASKS: usize = 1000;
const TASK_WORK: Duration = Duration::from_millis(20);
const IDLE_WINDOW: Duration = Duration::from_millis(50);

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

/// The processor time this process has used, in nanoseconds; on Windows its
/// cycle count instead.
#[cfg(windows)]
fn process_cpu() -> u64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn QueryProcessCycleTime(process: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut cycles = 0u64;
    // SAFETY: the pointer is to a live local, and the handle
    // GetCurrentProcess returns needs no closing.
    let ok = unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut cycles) };
    assert!(
        ok != 0,
        "QueryProcessCycleTime failed: {}",
        std::io::Error::last_os_error()
    );
    cycles
}

#[cfg(unix)]
fn process_cpu() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: the pointer is to a live local timespec.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut ts) };
    assert_eq!(
        rc,
        0,
        "clock_gettime failed: {}",
        std::io::Error::last_os_error()
    );
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

fn bench_all(c: &mut Criterion) {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .expect("logical processor count");
    eprintln!("notify_hub logical_processors={logical}");

    // NOTIFY_HUB_PROFILE=installed installs the host's dispatch profile
    // before any cell runs, which sets the spin budget the hub's waiters
    // read; FLYNNEL_HOST_PROFILE_NS then pins it to one value for every
    // build. Unset, nothing installs it, as in a process that never
    // dispatches into the pool.
    match std::env::var("NOTIFY_HUB_PROFILE").as_deref() {
        Ok("installed") => eprintln!(
            "notify_hub profile installed: dispatch cost {} ns, collapse threshold {:?} ns",
            flynnel::sched::par_iter::pool_dispatch_cost_ns(),
            flynnel::sched::par_iter::measured_collapse_threshold_ns()
        ),
        Ok(other) => panic!("NOTIFY_HUB_PROFILE takes only `installed`, not {other:?}"),
        Err(std::env::VarError::NotPresent) => eprintln!("notify_hub profile not installed"),
        Err(e) => panic!("NOTIFY_HUB_PROFILE cannot be read: {e}"),
    }

    // The "all" load leaves two logical processors to the threads it
    // measures, so a cell reads the hand-off under contention rather than
    // how long the operating system keeps those threads off every
    // processor. The "over" load is half again as many spinning threads
    // as logical processors, so every thread a cell starts or wakes waits
    // for a processor.
    for (label, spinners) in [
        ("quiet", 0),
        ("all", logical.saturating_sub(2)),
        ("over", logical + logical / 2),
    ] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("notify_hub_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        // Under the "over" load one call of a cell can take seconds, so
        // its cells take Criterion's fewest samples and every cell ends.
        let samples = if label == "over" { 10 } else { 100 };
        group.sample_size(samples);

        // One item there and back, each leg a one-consumer hub.
        {
            let ping = NotifyHub::<u64>::new(64, 1);
            let pong = NotifyHub::<u64>::new(64, 1);
            let pong_rx = pong.register_consumer();
            let responder = {
                let ping = ping.clone();
                let pong_tx = pong.sender();
                std::thread::spawn(move || {
                    let rx = ping.register_consumer();
                    while let Some(v) = rx.recv() {
                        assert!(pong_tx.send(v).is_ok(), "the reply hub is open");
                    }
                })
            };
            let ping_tx = ping.sender();
            group.bench_function("hub_round_trip_1", |b| {
                let mut next = 0u64;
                b.iter(|| {
                    next += 1;
                    assert!(ping_tx.send(next).is_ok(), "the request hub is open");
                    black_box(pong_rx.recv().expect("a reply"))
                })
            });
            ping.shutdown();
            responder.join().expect("the responder thread");
        }

        // A burst taken by four consumers that go idle between bursts.
        {
            let hub = NotifyHub::<u64>::new(1024, 4);
            let taken = Arc::new(AtomicUsize::new(0));
            let consumers: Vec<_> = (0..4)
                .map(|_| {
                    let hub = hub.clone();
                    let taken = Arc::clone(&taken);
                    std::thread::spawn(move || {
                        let rx = hub.register_consumer();
                        while let Some(v) = rx.recv() {
                            black_box(v);
                            taken.fetch_add(1, Ordering::Release);
                        }
                    })
                })
                .collect();
            let tx = hub.sender();
            group.bench_function("hub_drain_4", |b| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let target = taken.load(Ordering::Acquire) + BURST;
                        let start = Instant::now();
                        for i in 0..BURST {
                            assert!(tx.send(i as u64).is_ok(), "the hub is open");
                        }
                        while taken.load(Ordering::Acquire) < target {
                            std::hint::spin_loop();
                        }
                        total += start.elapsed();
                    }
                    total
                })
            });
            hub.shutdown();
            for consumer in consumers {
                consumer.join().expect("a consumer thread");
            }
        }

        // One input, and 400, through the hybrid pipeline.
        for inputs in [1usize, 400] {
            let plan = JobPlan::bare(0, inputs as u32);
            group.bench_function(format!("hybrid_pipeline_{inputs}"), |b| {
                b.iter(|| {
                    let results: Vec<f64> = hybrid_pipeline(
                        &plan,
                        0..inputs,
                        |seed: usize| -> Vec<f64> {
                            (0..8192)
                                .map(|i| 1.0 + ((seed + i) % 64) as f64 * 0.125)
                                .collect()
                        },
                        |values: Vec<f64>| -> f64 { values.iter().sum() },
                        |sum: f64| -> f64 { sum },
                    );
                    black_box(results)
                })
            });
        }

        // n tasks on a fresh pool of n workers, until all have started.
        group.sample_size(10);
        group.bench_function("io_pool_start_n", |b| {
            b.iter_custom(|iters| {
                let mut total = Duration::ZERO;
                for _ in 0..iters {
                    let pool = IoPool::new(logical);
                    let started = Arc::new(AtomicUsize::new(0));
                    let start = Instant::now();
                    for _ in 0..logical {
                        let started = Arc::clone(&started);
                        pool.submit(move || {
                            started.fetch_add(1, Ordering::Release);
                            std::thread::sleep(TASK_WORK);
                        });
                    }
                    while started.load(Ordering::Acquire) < logical {
                        std::thread::yield_now();
                    }
                    total += start.elapsed();
                    drop(pool);
                }
                total
            })
        });
        group.sample_size(samples);

        // Short tasks through one long-lived pool.
        {
            let pool = IoPool::new(logical);
            let done = Arc::new(AtomicUsize::new(0));
            group.bench_function("io_pool_drain_n", |b| {
                b.iter_custom(|iters| {
                    let mut total = Duration::ZERO;
                    for _ in 0..iters {
                        let target = done.load(Ordering::Acquire) + POOL_TASKS;
                        let start = Instant::now();
                        for _ in 0..POOL_TASKS {
                            let done = Arc::clone(&done);
                            pool.submit(move || {
                                done.fetch_add(1, Ordering::Release);
                            });
                        }
                        while done.load(Ordering::Acquire) < target {
                            std::hint::spin_loop();
                        }
                        total += start.elapsed();
                    }
                    total
                })
            });
            drop(pool);
        }

        // The processor time an idle pool spends; only meaningful with no
        // spinners in the process.
        if spinners == 0 {
            let pool = IoPool::new(logical);
            std::thread::sleep(Duration::from_millis(100));
            eprintln!(
                "notify_hub idle_wait before {:?}",
                wait_controller().report()
            );
            group.sample_size(20);
            group.bench_function("io_pool_idle_n", |b| {
                b.iter_custom(|iters| {
                    let mut total = 0u64;
                    for _ in 0..iters {
                        let before = process_cpu();
                        std::thread::sleep(IDLE_WINDOW);
                        total += process_cpu() - before;
                    }
                    Duration::from_nanos(total)
                })
            });
            eprintln!(
                "notify_hub idle_wait after {:?}",
                wait_controller().report()
            );
            group.sample_size(samples);
            drop(pool);
        }

        group.finish();
        drop(load);
    }
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
