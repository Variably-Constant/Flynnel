//! What finding a registered thing costs on the dispatch path: a backend
//! by id, a plan's backend with no hint, an accelerator op dispatched to
//! its CPU side, and a shared-memory pass handler run by id.
//!
//! Each cell runs on the calling thread, quiet and beside threads
//! spinning on every logical processor, and the lookups also run from
//! several threads at once, because a lookup that claims a per-thread
//! slot or publishes a hazard pays for it where threads meet. A threaded
//! cell's calls are made by a team kept for the whole group, timed from
//! the start signal to the last member finishing, so no spawn is inside
//! the clock and every sample is made by the same threads; it reads as
//! the time of one call while that many threads make the same call.
//!
//! Built from two trees, the same cells compare two builds of the
//! registries: run the base build, the tip build and the base again from
//! a second file as the copy, one process a run, and read each cell's tip
//! against the base beside the copy's.
//!
//! The `registry_borrow` groups run last, with a stub backend registered
//! and an op bound to it: one call through the CPU backend, which a tree
//! without `with_backend_by_id` makes through `backend_by_id`, and a
//! dispatch of the bound op.
//!
//!   cargo bench --bench registry_lookup

use std::hint::black_box;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use criterion::{Criterion, criterion_group, criterion_main};

use flynnel::backend::shared_mem::pass_registry::execute;
use flynnel::backend::shared_mem::{Pass, hash_name, register, unregister};
use flynnel::backend::{
    Backend, BackendCapabilities, BackendError, DispatchBackend, KernelArg, KernelHandle,
    backend_by_id, register_backend, with_backend_by_id,
};
use flynnel::{JobPlan, bind_accel_kernel_handle, dispatch_accel, register_accel_op};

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

/// Threads kept for a group's cells. Each round, every member runs body
/// `which` `iters` times; a member whose body panics counts itself done
/// and marks the round failed, so a round always ends.
struct Team<'a> {
    bodies: &'a [&'a (dyn Fn() + Sync)],
    members: usize,
    which: AtomicUsize,
    iters: AtomicU64,
    done: AtomicUsize,
    round: AtomicU64,
    stop: AtomicBool,
    failed: AtomicBool,
}

impl<'a> Team<'a> {
    fn new(members: usize, bodies: &'a [&'a (dyn Fn() + Sync)]) -> Self {
        Self {
            bodies,
            members,
            which: AtomicUsize::new(0),
            iters: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            round: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
        }
    }

    /// A member's life: wait for a round or the stop, run the round's
    /// body, count itself done.
    fn work(&self) {
        let mut seen = 0u64;
        loop {
            let round = loop {
                let round = self.round.load(Ordering::Acquire);
                if round != seen {
                    break round;
                }
                std::thread::yield_now();
            };
            seen = round;
            if self.stop.load(Ordering::Acquire) {
                return;
            }
            let body = self.bodies[self.which.load(Ordering::Relaxed)];
            let iters = self.iters.load(Ordering::Relaxed);
            let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for _ in 0..iters {
                    body();
                }
            }));
            if ran.is_err() {
                self.failed.store(true, Ordering::Release);
            }
            self.done.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// One round of body `which`, `iters` calls on every member,
    /// answering the time from the start signal to the last member
    /// finishing.
    fn run(&self, which: usize, iters: u64) -> Duration {
        self.which.store(which, Ordering::Relaxed);
        self.iters.store(iters, Ordering::Relaxed);
        self.done.store(0, Ordering::Relaxed);
        let t0 = Instant::now();
        self.round.fetch_add(1, Ordering::AcqRel);
        while self.done.load(Ordering::Acquire) < self.members {
            std::hint::spin_loop();
        }
        let elapsed = t0.elapsed();
        assert!(
            !self.failed.load(Ordering::Acquire),
            "a team member's body panicked"
        );
        elapsed
    }

    /// Ends every member's loop.
    fn finish(&self) {
        self.stop.store(true, Ordering::Release);
        self.round.fetch_add(1, Ordering::AcqRel);
    }
}

/// Finishes the team when dropped, so a panic anywhere in the group
/// still lets the scope's join return.
struct Finish<'t, 'a>(&'t Team<'a>);

impl Drop for Finish<'_, '_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

/// A group of threaded cells: `names[i]` times `bodies[i]`, made by a
/// team of each size in `counts`.
fn team_group(
    c: &mut Criterion,
    group_name: &str,
    counts: &[usize],
    bodies: &[&(dyn Fn() + Sync)],
    names: &[&str],
) {
    let mut group = c.benchmark_group(group_name);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));
    for &members in counts {
        let team = Team::new(members, bodies);
        std::thread::scope(|s| {
            for _ in 0..members {
                s.spawn(|| team.work());
            }
            let _finish = Finish(&team);
            for (which, name) in names.iter().enumerate() {
                group.bench_function(format!("{name}_t{members}"), |b| {
                    b.iter_custom(|iters| team.run(which, iters))
                });
            }
        });
    }
    group.finish();
}

/// The stub's id, which no other cell looks up.
const STUB: Backend = Backend::Custom(0x5EED_0002);

/// A backend whose kernel returns at once, so a dispatch bound to it
/// times the routing around the kernel.
struct Stub;

impl DispatchBackend for Stub {
    fn id(&self) -> Backend {
        STUB
    }
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            simt_width: 1,
            max_threads_in_flight: 1,
            launch_latency_ns: 0,
            h2d_bw_bytes_per_sec: 0,
        }
    }
    fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}
    fn dispatch_one(&self, _work: Box<dyn FnOnce() + Send>) {}
    fn dispatch_kernel(
        &self,
        _handle: KernelHandle,
        count: u32,
        _args: &[KernelArg<'_>],
    ) -> Result<(), BackendError> {
        black_box(count);
        Ok(())
    }
}

/// One call through the CPU backend, found by its id for the call.
fn call_cpu_backend() -> Option<Backend> {
    with_backend_by_id(black_box(&Backend::Cpu), |b| b.id())
}

fn bench_all(c: &mut Criterion) {
    let logical = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .expect("logical processor count");
    eprintln!("registry_lookup logical_processors={logical}");

    let plan = JobPlan::new(8, 1024);
    let op = register_accel_op("flynnel.bench.registry_lookup.noop", 8, |count, _args| {
        black_box(count);
    });
    let pass_id = hash_name("flynnel.bench.registry_lookup.pass");
    assert!(
        register(pass_id, |_args| Ok(Vec::new())).is_none(),
        "the bench's pass id names no other handler"
    );
    let pass = Pass {
        closure_id: pass_id,
        args: vec![0u8; 8],
    };
    let absent = Backend::Custom(0x5EED_0001);

    for (label, spinners) in [("quiet", 0), ("all", logical)] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("registry_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("backend_by_id_cpu", |b| {
            b.iter(|| black_box(backend_by_id(black_box(&Backend::Cpu))))
        });
        group.bench_function("backend_by_id_absent", |b| {
            b.iter(|| black_box(backend_by_id(black_box(&absent))))
        });
        group.bench_function("pick_backend_no_hint", |b| {
            b.iter(|| black_box(black_box(&plan).pick_backend()))
        });
        group.bench_function("accel_dispatch_cpu", |b| {
            b.iter(|| black_box(dispatch_accel(black_box(&plan), op, 1, &[], &[])))
        });
        group.bench_function("pass_execute", |b| {
            b.iter(|| black_box(execute(black_box(&pass))))
        });
        group.finish();
        drop(load);
    }

    // Four threads, and half the logical processors where that differs.
    let half = (logical / 2).max(2);
    let mut counts = vec![4];
    if half != 4 {
        counts.push(half);
    }
    let by_id = || {
        black_box(backend_by_id(black_box(&Backend::Cpu)));
    };
    let accel = || {
        black_box(dispatch_accel(black_box(&plan), op, 1, &[], &[]));
    };
    let pass_run = || {
        black_box(execute(black_box(&pass))).expect("the handler answers");
    };
    let bodies: [&(dyn Fn() + Sync); 3] = [&by_id, &accel, &pass_run];
    let names = ["backend_by_id_cpu", "accel_dispatch_cpu", "pass_execute"];
    team_group(c, "registry_threads", &counts, &bodies, &names);

    register_backend(Arc::new(Stub));
    let bound = register_accel_op("flynnel.bench.registry_lookup.bound", 8, |count, _args| {
        black_box(count);
    });
    bind_accel_kernel_handle(bound, STUB, KernelHandle(0));
    for (label, spinners) in [("quiet", 0), ("all", logical)] {
        let load = Spinners::start(spinners);
        let mut group = c.benchmark_group(format!("registry_borrow_{label}"));
        group.warm_up_time(Duration::from_millis(500));
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("call_cpu_backend", |b| b.iter(|| black_box(call_cpu_backend())));
        group.bench_function("accel_dispatch_bound", |b| {
            b.iter(|| black_box(dispatch_accel(black_box(&plan), bound, 1, &[], &[])))
        });
        group.finish();
        drop(load);
    }
    let call = || {
        black_box(call_cpu_backend()).expect("the CPU backend is registered");
    };
    let bound_accel = || {
        black_box(dispatch_accel(black_box(&plan), bound, 1, &[], &[]));
    };
    let bodies: [&(dyn Fn() + Sync); 2] = [&call, &bound_accel];
    let names = ["call_cpu_backend", "accel_dispatch_bound"];
    team_group(c, "registry_borrow_threads", &counts, &bodies, &names);

    assert!(unregister(pass_id).is_some(), "the bench's handler was registered");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
