//! An idle `IoPool` leaves its processors whatever wait the process-wide
//! controller has settled on: a pool or hub park is a kernel park.
//!
//! On a host whose controller can race a monitor wait, MONITORX or WAITPKG,
//! the test first brings the controller to it with park and unpark round
//! trips on parkers that follow it, so the pool is built while a monitor wait
//! is the verdict. A worker that used the controller's strategy for its idle
//! park would then stay on its processor, and the process would spend about
//! one processor per worker for the whole window.
//!
//! One test in this binary, so the process time it reads is the pool's.

#![cfg(target_arch = "x86_64")]

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use flynnel::cpu_info::{has_monitorx, has_waitpkg, waitpkg_runs};
use flynnel::sched::IoPool;
use flynnel::sched::sleep::{Parker, WaitStrategy, wait_controller};

/// Most round trips spent bringing the controller to a monitor wait.
const ROUND_TRIPS: u64 = 50_000;

/// Wall time the idle pool is read over.
const WINDOW: Duration = Duration::from_millis(200);

/// Time for every worker to get to its park after the pool is built.
const SETTLE: Duration = Duration::from_millis(100);

/// Park and unpark one thread until the controller's verdict is a monitor
/// wait or the round trips run out. Returns whether it got there.
fn drive_controller_to_a_monitor_wait() -> bool {
    let target = Arc::new(AtomicU64::new(0));
    let acked = Arc::new(AtomicU64::new(0));
    let (tx, rx) = std::sync::mpsc::channel::<Arc<Parker>>();
    let waiter = {
        let target = Arc::clone(&target);
        let acked = Arc::clone(&acked);
        std::thread::spawn(move || {
            let parker = Arc::new(Parker::new(0));
            tx.send(Arc::clone(&parker)).expect("send the parker over");
            loop {
                let want = acked.load(Ordering::Relaxed) + 1;
                if !parker.park_until(|| target.load(Ordering::Acquire) >= want) {
                    return;
                }
                if target.load(Ordering::Acquire) >= want {
                    acked.store(want, Ordering::Release);
                }
            }
        })
    };
    let parker = rx.recv().expect("the waiter's parker");
    let mut reached = false;
    for i in 1..=ROUND_TRIPS {
        target.store(i, Ordering::Release);
        parker.unpark();
        while acked.load(Ordering::Acquire) < i {
            std::hint::spin_loop();
        }
        if wait_controller().report().in_use != WaitStrategy::StdPark {
            reached = true;
            break;
        }
    }
    parker.shutdown();
    waiter.join().expect("the waiter thread");
    reached
}

/// Processor time this process spends over `window` of wall time, and the
/// window itself, in one unit: cycles on Windows, nanoseconds elsewhere.
#[cfg(windows)]
fn idle_reading(window: Duration) -> (u64, u64) {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn QueryProcessCycleTime(process: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let process_cycles = || {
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
    };
    // SAFETY: `_rdtsc` reads the time-stamp counter and has no other effect.
    let tsc = || unsafe { core::arch::x86_64::_rdtsc() };
    let (cpu0, tsc0) = (process_cycles(), tsc());
    std::thread::sleep(window);
    let (cpu1, tsc1) = (process_cycles(), tsc());
    (cpu1 - cpu0, tsc1 - tsc0)
}

#[cfg(unix)]
fn idle_reading(window: Duration) -> (u64, u64) {
    let process_ns = || {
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
    };
    let (cpu0, start) = (process_ns(), std::time::Instant::now());
    std::thread::sleep(window);
    let (cpu1, elapsed) = (process_ns(), start.elapsed());
    (cpu1 - cpu0, elapsed.as_nanos() as u64)
}

#[test]
fn an_idle_io_pool_leaves_its_processors_whatever_the_wait_verdict() {
    let monitor_challenger = has_monitorx() || waitpkg_runs();
    let reached = monitor_challenger && drive_controller_to_a_monitor_wait();
    let verdict = wait_controller().report();
    eprintln!(
        "pool_park monitorx={} waitpkg={} waitpkg_runs={} reached_monitor_wait={reached} \
         verdict={verdict:?}",
        has_monitorx(),
        has_waitpkg(),
        waitpkg_runs()
    );

    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .expect("logical processor count");
    let pool = IoPool::new(workers);
    std::thread::sleep(SETTLE);
    let (cpu, window) = idle_reading(WINDOW);
    drop(pool);

    eprintln!(
        "pool_park workers={workers} idle_cpu={cpu} window={window} ratio={:.4}",
        cpu as f64 / window as f64
    );
    assert!(
        cpu < window / 4,
        "{workers} idle workers spent {cpu} against a window of {window}, \
         {:.2} processors' worth; an idle park stayed on its processor \
         (controller: {verdict:?})",
        cpu as f64 / window as f64
    );
}
