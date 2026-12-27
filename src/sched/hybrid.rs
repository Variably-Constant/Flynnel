//! Hybrid CPU+backend dispatch: the MIMT (Multiple Instruction,
//! Multiple Threads) entry point.
//!
//! [`join_hybrid`] runs two closures concurrently - the CPU half on
//! the calling thread (or work-stealing arena) and the GPU / TPU
//! half on whatever [`crate::backend::DispatchBackend`] the
//! [`JobPlan`] hint selects. Results return as a `(cpu_result,
//! gpu_result)` tuple, mirroring [`crate::sched::arena::join`]'s
//! shape so consumers see a familiar surface.
//!
//! ## Breakeven consideration
//!
//! The hybrid path is worth it only when the GPU half's per-call
//! work dominates the backend's launch latency. `join_hybrid`
//! does not gate this internally: it always resolves the backend
//! from the plan (falling through to the CPU backend when no
//! hint is set or the hinted backend is not registered) and
//! dispatches the second closure via
//! [`crate::backend::DispatchBackend::dispatch_one`]. Callers
//! that want a breakeven gate should compare
//! [`JobPlan::estimated_total_ns`] against
//! [`crate::backend::BackendCapabilities::launch_latency_ns`]
//! themselves and call [`crate::sched::arena::join`] instead
//! when the ratio is unfavorable. A rule-of-thumb ratio is
//! `estimated_total_ns >= backend.launch_latency_ns * 4`;
//! empirical breakeven varies by backend and workload.
//!
//! ## Execution model
//!
//! - The GPU half runs on a host thread outside the pool, through
//!   [`crate::backend::DispatchBackend::dispatch_one`]. For real
//!   GPU backends that thread typically issues a kernel launch and
//!   waits for completion via the backend's synchronization
//!   primitives. The thread waits between calls, so a call wakes a
//!   thread and does not start one.
//! - The CPU half runs on the calling thread (so the caller can
//!   inline it through any in-flight closure context).
//! - A bounded notify ring carries the GPU result back to
//!   the calling thread, where it pairs with the CPU result.
//!
//! ## Panic propagation
//!
//! Either half panicking propagates through [`join_hybrid`] - the
//! GPU half's panic is captured on its thread and re-raised on
//! the calling thread after the CPU half completes.

use crate::sched::call_site::Placement;
use crate::sched::notify_ring::{NotifyHub, NotifyReceiver, NotifySendResult, NotifyShutdownOnDrop};
use crate::sched::plan::JobPlan;
use crate::sched::spare_threads;

/// Run `cpu_work` and `gpu_work` concurrently. `cpu_work` runs on
/// the calling thread; `gpu_work` runs on whichever backend
/// [`JobPlan::pick_backend`] selects (the CPU backend if no hint
/// is set or the hinted backend isn't registered).
///
/// Returns `(cpu_result, gpu_result)` in caller-supplied order.
///
/// # What this reads from the plan
///
/// The backend hint, through [`JobPlan::pick_backend`], and nothing
/// else. There is no fan-out here: the CPU half is one closure on the
/// calling thread and the GPU half is one dispatch to the backend. So
/// the plan's leaf shape, `use_smt`, oversubscription factor, worker
/// cap, mailbox routing and deque tier hint are all unread, and setting
/// them on a plan built for this call changes nothing. A cap of one
/// ([`JobPlan::with_workers`]`(1)`) does not bring the second half onto
/// the calling thread: this call exists to run the two halves at once,
/// and the second goes to the backend even when that is the CPU
/// backend.
///
/// Those knobs belong on the plan of whatever the CPU half dispatches
/// internally, which is a separate call with a plan of its own. A shape
/// set here reads as a routing decision and reaches nothing.
///
/// # Panics
///
/// Resumes a panic from either half. A panic from the GPU half is
/// re-raised on the calling thread after the CPU half completes.
///
/// # Example
///
/// ```no_run
/// use flynnel::sched::{JobPlan, hybrid::join_hybrid};
/// use flynnel::Backend;
///
/// let plan = JobPlan::new(8, 1024).with_backend(Backend::Cuda { device_id: 0 });
/// let (cpu_sum, gpu_sum) = join_hybrid(
///     &plan,
///     || (0..512).sum::<u64>(),
///     || (512..1024).sum::<u64>(),
/// );
/// assert_eq!(cpu_sum + gpu_sum, (0..1024).sum::<u64>());
/// ```
pub fn join_hybrid<RA, RB, A, B>(plan: &JobPlan, cpu_work: A, gpu_work: B) -> (RA, RB)
where
    A: FnOnce() -> RA,
    B: FnOnce() -> RB + Send + 'static,
    RA: 'static,
    RB: Send + 'static,
{
    let backend = plan.pick_backend();
    // SPSC channel: 2-slot capacity (only one item ever sent),
    // 1 consumer (the calling thread). Built on FlynnelRing +
    // Parker via NotifyHub.
    let hub = NotifyHub::<std::thread::Result<RB>>::new(2, 1);
    let tx_for_backend = hub.sender();
    let rx = hub.register_consumer();
    backend.dispatch_one(Box::new(move || {
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(gpu_work));
        // Disregard send errors: the receiver may have already
        // dropped if the calling thread panicked itself.
        drop(tx_for_backend.send(result));
    }));
    // Run the CPU half on the calling thread. Wrap in
    // catch_unwind so we can propagate the GPU panic (if any)
    // after.
    let cpu_outcome =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(cpu_work));
    let gpu_outcome = rx.recv().expect("GPU half disconnected before sending");
    match (cpu_outcome, gpu_outcome) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(p), _) => std::panic::resume_unwind(p),
        (_, Err(p)) => std::panic::resume_unwind(p),
    }
}

/// Run one closure on the plan's backend via
/// [`crate::backend::DispatchBackend::dispatch_one`], blocking the
/// calling thread until the result arrives. Returns the result plus
/// the end-to-end wall time in nanoseconds (queueing + execution +
/// hand-back: the cost a placement decision actually pays).
fn run_on_backend<R, G>(plan: &JobPlan, work: G) -> (R, u64)
where
    R: Send + 'static,
    G: FnOnce() -> R + Send + 'static,
{
    let backend = plan.pick_backend();
    let hub = NotifyHub::<std::thread::Result<R>>::new(2, 1);
    let tx = hub.sender();
    let rx = hub.register_consumer();
    let t0 = std::time::Instant::now();
    backend.dispatch_one(Box::new(move || {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        drop(tx.send(result));
    }));
    let outcome = rx.recv().expect("backend half disconnected before sending");
    let wall_ns = t0.elapsed().as_nanos() as u64;
    match outcome {
        Ok(r) => (r, wall_ns),
        Err(p) => std::panic::resume_unwind(p),
    }
}

/// Learned-placement hybrid dispatch: run one of two equivalent
/// implementations of the same computation, choosing the side this
/// call site has measured to be faster at this batch size.
///
/// `cpu_impl` and `gpu_impl` MUST compute the same result; which one
/// executes is a performance decision, not a semantic one. The
/// model:
///
/// - **Cold size bucket** (either side measured fewer than twice for
///   `log2(plan.batch_size)`): run both concurrently in the
///   [`join_hybrid`] shape and time each. Racing IS the
///   calibration: a bucket's first two calls pay double work instead
///   of an offline calibration pass, and each side's first estimate
///   is the cheaper of its two, so one cold run does not set the
///   crossover. A race timed across the pool's start or a calibration
///   draw is not learned, and the bucket races again. The CPU side's
///   result is returned (deterministic winner selection; both results
///   are equal by contract). A bucket this site warmed on this host in
///   an earlier process, on the same device, is stored and seeds from
///   that at its first call here, so it starts warm and does not race.
/// - **Warm bucket**: run only the side with the lower end-to-end
///   EWMA, timing it to keep the model fresh.
/// - **Re-probe**: re-race both sides so the model tracks drift
///   (thermal limits, contention, clock changes), on every 32nd call
///   times the slower side's estimate over the faster side's, rounded
///   up. A race waits for the slower side, so it costs about 1/32 of
///   the bucket's own time whatever the ratio, and two equal sides race
///   every 32nd call.
///
/// The EWMAs live on a per-call-site
/// [`crate::sched::call_site::CallSiteState`] (or the caller's own
/// via [`JobPlan::with_site`]), keyed by log2 size bucket, and
/// measure end-to-end wall time: whatever transfer work the closure
/// performs is inside its own measurement, so no separate transfer
/// model or data-residency tracking exists or is needed. The
/// corresponding boundary: dispatches whose transfer cost depends
/// on buffer reuse ACROSS calls (DAG-style residency) are outside
/// this model's vocabulary; placement there stays a caller decision
/// via [`join_hybrid`] and [`JobPlan::backend_hint`].
///
/// Returns the result plus the [`Placement`] that was executed,
/// so callers can log the learned routing.
///
/// # Panics
///
/// Propagates a panic from whichever implementation ran (both, in
/// race mode, with the CPU side's panic taking precedence).
#[track_caller]
pub fn hybrid_auto<R, C, G>(plan: &JobPlan, cpu_impl: C, gpu_impl: G) -> (R, Placement)
where
    R: Send + 'static,
    C: FnOnce() -> R,
    G: FnOnce() -> R + Send + 'static,
{
    let plan_owned = plan.with_site_if_none(crate::sched::call_site::caller_site());
    let plan = &plan_owned;
    let site = plan
        .site
        .expect("with_site_if_none attached a site above")
        .get();
    let batch = plan.batch_size;
    let mark = crate::sched::call_site::warm_mark();
    let device = || crate::sched::call_site::device_key(plan.pick_backend().id());
    match site.choose_placement_on(batch, device) {
        Placement::Cpu => {
            let t0 = std::time::Instant::now();
            let r = cpu_impl();
            site.record_placement_warm(mark, batch, Some(t0.elapsed().as_nanos() as u64), None);
            (r, Placement::Cpu)
        }
        Placement::Backend => {
            let (r, wall_ns) = run_on_backend(plan, gpu_impl);
            site.record_placement_warm(mark, batch, None, Some(wall_ns));
            (r, Placement::Backend)
        }
        Placement::Race => {
            let ((cpu_r, cpu_ns), (_gpu_r, gpu_ns)) = join_hybrid(
                plan,
                || {
                    let t0 = std::time::Instant::now();
                    let r = cpu_impl();
                    (r, t0.elapsed().as_nanos() as u64)
                },
                move || {
                    let t0 = std::time::Instant::now();
                    let r = gpu_impl();
                    (r, t0.elapsed().as_nanos() as u64)
                },
            );
            site.record_placement_warm_on(mark, batch, Some(cpu_ns), Some(gpu_ns), device);
            (cpu_r, Placement::Race)
        }
    }
}

/// Measured outcome of one [`hybrid_auto_split`] dispatch.
#[derive(Debug, Clone, Copy)]
pub struct SplitReport {
    /// Items the CPU side processed.
    pub cpu_items: usize,
    /// Items the backend side processed.
    pub backend_items: usize,
    /// CPU-side wall time in nanoseconds.
    pub cpu_ns: u64,
    /// Backend-side end-to-end wall time in nanoseconds.
    pub backend_ns: u64,
    /// The CPU share (parts-per-1000) this dispatch used.
    pub cpu_share_per_mille: u32,
}

/// Measured-ratio hybrid split over one divisible slice: the CPU
/// side and the backend side each process a contiguous sub-slice.
/// Their lengths follow the time per item that this call site has
/// measured on each side for batches of this size, and the split is
/// even until both sides have a measurement. Both halves run
/// concurrently in the [`join_hybrid`] shape. The measured times
/// update the site's split model for the next call, bucketed by
/// `log2(items.len())`.
///
/// `cpu_fn` and `gpu_fn` MUST apply the same per-item
/// transformation; the split boundary is a performance decision.
///
/// # Panics
///
/// Propagates a panic from either side.
#[track_caller]
pub fn hybrid_auto_split<T, CF, GF>(
    plan: &JobPlan,
    items: &mut [T],
    cpu_fn: CF,
    gpu_fn: GF,
) -> SplitReport
where
    T: Send + 'static,
    CF: FnOnce(&mut [T]),
    GF: FnOnce(&mut [T]) + Send + 'static,
{
    let plan_owned = plan.with_site_if_none(crate::sched::call_site::caller_site());
    let plan = &plan_owned;
    let site = plan
        .site
        .expect("with_site_if_none attached a site above")
        .get();

    let n = items.len();
    let n_key = n.min(u32::MAX as usize) as u32;
    let share = site.split_cpu_share_per_mille_for(n_key);
    let mid = ((n as u64 * share as u64) / 1000) as usize;
    let mid = mid.clamp(usize::from(n > 1), n.saturating_sub(usize::from(n > 1)));
    let (cpu_part, backend_part) = items.split_at_mut(mid);
    let cpu_items = cpu_part.len();
    let backend_items = backend_part.len();

    // Transport the backend sub-slice as (address, len): the boxed
    // closure dispatch_one consumes must be 'static, and a borrowed
    // slice is not. Same lifetime-laundering pattern as
    // `par_iter::reduce_chunks_flat`, with the same argument: this
    // function blocks on the backend result before returning, so
    // the borrow outlives every access made through the raw parts.
    let backend_addr = backend_part.as_mut_ptr() as usize;
    let backend_len = backend_part.len();

    let (cpu_ns_out, backend_ns_out) = join_hybrid(
        plan,
        || {
            let t0 = std::time::Instant::now();
            if !cpu_part.is_empty() {
                cpu_fn(cpu_part);
            }
            t0.elapsed().as_nanos() as u64
        },
        move || {
            let t0 = std::time::Instant::now();
            if backend_len > 0 {
                // SAFETY: address + length name the live
                // `backend_part` sub-slice split off above; the
                // caller frame blocks inside join_hybrid until this
                // closure completes, so the reconstruction never
                // outlives the borrow. The two sub-slices are
                // disjoint by construction of split_at_mut.
                let slice: &mut [T] = unsafe {
                    std::slice::from_raw_parts_mut(backend_addr as *mut T, backend_len)
                };
                gpu_fn(slice);
            }
            t0.elapsed().as_nanos() as u64
        },
    );

    site.record_split_for(n_key, cpu_items, cpu_ns_out, backend_items, backend_ns_out);
    SplitReport {
        cpu_items,
        backend_items,
        cpu_ns: cpu_ns_out,
        backend_ns: backend_ns_out,
        cpu_share_per_mille: share,
    }
}

/// Learned-ratio split of `n` divisible items into two index ranges:
/// `cpu_fn` gets `0..mid` and `gpu_fn` gets `mid..n`, with `mid` set
/// by the per-item throughputs this call site has measured for
/// batches of this size (even split until both sides have data,
/// then the faster side takes the larger share). Neither side is
/// handed a slice, so the backend side may operate on data resident
/// on the device and addressed by index, and the CPU side on host
/// data the caller owns. Both halves run concurrently in the
/// [`join_hybrid`] shape and the measured per-item costs update the
/// site's model for the next call, bucketed by `log2(n)`.
///
/// `cpu_fn` and `gpu_fn` MUST apply the same per-item
/// transformation; the split boundary is a performance decision.
///
/// # Panics
///
/// Propagates a panic from either side.
#[track_caller]
pub fn hybrid_auto_split_ranges<CF, GF>(
    plan: &JobPlan,
    n: usize,
    cpu_fn: CF,
    gpu_fn: GF,
) -> SplitReport
where
    CF: FnOnce(std::ops::Range<usize>),
    GF: FnOnce(std::ops::Range<usize>) + Send + 'static,
{
    let plan_owned = plan.with_site_if_none(crate::sched::call_site::caller_site());
    let plan = &plan_owned;
    let site = plan
        .site
        .expect("with_site_if_none attached a site above")
        .get();

    let n_key = n.min(u32::MAX as usize) as u32;
    let share = site.split_cpu_share_per_mille_for(n_key);
    let mid = ((n as u64 * share as u64) / 1000) as usize;
    let mid = mid.clamp(usize::from(n > 1), n.saturating_sub(usize::from(n > 1)));
    let cpu_items = mid;
    let backend_items = n - mid;

    let (cpu_ns_out, backend_ns_out) = join_hybrid(
        plan,
        || {
            let t0 = std::time::Instant::now();
            if cpu_items > 0 {
                cpu_fn(0..mid);
            }
            t0.elapsed().as_nanos() as u64
        },
        move || {
            let t0 = std::time::Instant::now();
            if backend_items > 0 {
                gpu_fn(mid..n);
            }
            t0.elapsed().as_nanos() as u64
        },
    );

    site.record_split_for(n_key, cpu_items, cpu_ns_out, backend_items, backend_ns_out);
    SplitReport {
        cpu_items,
        backend_items,
        cpu_ns: cpu_ns_out,
        backend_ns: backend_ns_out,
        cpu_share_per_mille: share,
    }
}

/// Three-stage CPU-GPU-CPU pipeline. Each input flows through
/// `pre_cpu` → `gpu` → `post_cpu`. Each stage runs on a thread of its
/// own outside the pool, and that thread waits between calls. Bounded
/// channels of depth 2 connect the stages, so stage\[N+1\] of an
/// earlier pipeline position overlaps stage\[N\] of a later one. After
/// pipeline-fill the steady-state throughput is
/// `1 / max(t_pre_cpu, t_gpu, t_post_cpu)` per input, so the smaller
/// stages add nothing to the time of the largest.
///
/// The coupled MIMT shape (CPU propose -> GPU likelihood -> CPU
/// accept, and the like); [`join_hybrid`] handles one (cpu, gpu)
/// pair without pipelining across iterations.
///
/// Inter-stage channels are bounded at depth 2: pipeline-fill
/// costs one stage time, steady state is bounded by the slowest
/// stage. `_plan.backend_hint` is informational only; the `gpu`
/// closure decides which backend it invokes (move an
/// `Arc<YourBackend>` into it).
///
/// # Panics
///
/// Raises a stage's panic again on the calling thread, after all
/// three stages have ended. The stages before the one that panicked
/// stop at their next result, and the stages after it finish the items
/// they have received.
///
/// # Example
///
/// ```no_run
/// use flynnel::sched::{JobPlan, hybrid::hybrid_pipeline};
///
/// let plan = JobPlan::new(8, 1024);
/// // 10 iterations of a synthetic MCMC-shaped pipeline.
/// let results: Vec<f32> = hybrid_pipeline(
///     &plan,
///     0..10,
///     |seed: i32| -> Vec<f32> {
///         // CPU propose: branchy adaptive step
///         (0..256).map(|i| (seed as f32) + (i as f32) * 0.01).collect()
///     },
///     |proposal: Vec<f32>| -> f32 {
///         // GPU likelihood: launch a kernel; synthetic sum here
///         proposal.iter().sum()
///     },
///     |loglik: f32| -> f32 {
///         // CPU accept/reject
///         if loglik > 0.0 { loglik } else { 0.0 }
///     },
/// );
/// assert_eq!(results.len(), 10);
/// ```
pub fn hybrid_pipeline<I, F1, F2, F3, A, B, R>(
    _plan: &JobPlan,
    inputs: I,
    pre_cpu: F1,
    gpu: F2,
    post_cpu: F3,
) -> Vec<R>
where
    I: IntoIterator + Send + 'static,
    I::Item: Send + 'static,
    F1: FnMut(I::Item) -> A + Send + 'static,
    F2: FnMut(A) -> B + Send + 'static,
    F3: FnMut(B) -> R + Send + 'static,
    A: Send + 'static,
    B: Send + 'static,
    R: Send + 'static,
{
    // Each hub has two slots, so a stage works on one item while the next
    // one waits.
    let to_gpu = NotifyHub::<A>::new(2, 1);
    let to_post = NotifyHub::<B>::new(2, 1);
    let to_caller = NotifyHub::<R>::new(2, 1);
    let stages = [
        start_stage(inputs, pre_cpu, to_gpu.clone()),
        start_stage(Received(to_gpu), gpu, to_post.clone()),
        start_stage(Received(to_post), post_cpu, to_caller.clone()),
    ];
    let results = Received(to_caller).into_iter().collect();
    for outcome in stages {
        if let Err(payload) = outcome.recv().expect("a stage sends its outcome") {
            std::panic::resume_unwind(payload);
        }
    }
    results
}

/// Runs one stage of [`hybrid_pipeline`] on a thread outside the pool: each
/// input goes through `work`, and the result goes to `out`. The stage closes
/// `out` when it ends, whether it returns or panics.
///
/// Returns the receiver of the stage's outcome, which is an error with the
/// panic's payload when the stage panicked.
fn start_stage<I, Y, F>(
    inputs: I,
    mut work: F,
    out: NotifyHub<Y>,
) -> NotifyReceiver<std::thread::Result<()>>
where
    I: IntoIterator + Send + 'static,
    Y: Send + 'static,
    F: FnMut(I::Item) -> Y + Send + 'static,
{
    let outcomes = NotifyHub::new(2, 1);
    let outcome_tx = outcomes.sender();
    let outcome_rx = outcomes.register_consumer();
    let stage = move || {
        let tx = out.sender();
        let _closes_out = out.shutdown_on_drop();
        for input in inputs {
            if let NotifySendResult::Closed(_) = tx.send(work(input)) {
                // The next stage has panicked, so no more results are needed.
                break;
            }
        }
    };
    spare_threads::run(Box::new(move || {
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(stage));
        assert!(
            outcome_tx.send(outcome).is_ok(),
            "the hub of a stage's outcome is never closed"
        );
    }));
    outcome_rx
}

/// What one stage of [`hybrid_pipeline`] sends, as the inputs of the next
/// stage or of the caller. Dropping the iterator closes the hub, so a stage
/// whose receiver has ended stops at its next send.
struct Received<T: Send>(NotifyHub<T>);

impl<T: Send> IntoIterator for Received<T> {
    type Item = T;
    type IntoIter = ReceivedIter<T>;

    fn into_iter(self) -> ReceivedIter<T> {
        ReceivedIter {
            rx: self.0.register_consumer(),
            _closes_hub: self.0.shutdown_on_drop(),
        }
    }
}

/// The iterator of [`Received`], made on the thread that receives.
struct ReceivedIter<T: Send> {
    rx: NotifyReceiver<T>,
    _closes_hub: NotifyShutdownOnDrop<T>,
}

impl<T: Send> Iterator for ReceivedIter<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        self.rx.recv()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{
        Backend, BackendCapabilities, DispatchBackend, register_backend,
    };
    use crate::sched::call_site::{CallSiteState, SiteRef};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Stub backend whose `dispatch_one` runs the closure on a
    /// dedicated thread. Lets us observe MIMT timing without a
    /// real GPU.
    struct ThreadStub;
    impl DispatchBackend for ThreadStub {
        fn id(&self) -> Backend {
            Backend::Custom(424242)
        }
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                simt_width: 64,
                max_threads_in_flight: 8192,
                launch_latency_ns: 5000,
                h2d_bw_bytes_per_sec: 10_000_000_000,
            }
        }
        fn dispatch_parallel_for(&self, _count: u32, _work: &(dyn Fn(u32) + Send + Sync)) {}
        fn dispatch_one(&self, work: Box<dyn FnOnce() + Send>) {
            std::thread::spawn(work);
        }
    }

    fn install_stub() {
        register_backend(Arc::new(ThreadStub));
    }

    #[test]
    fn hybrid_returns_both_results_in_caller_order() {
        install_stub();
        let plan = JobPlan::new(8, 64).with_backend(Backend::Custom(424242));
        let (a, b) = join_hybrid(&plan, || 7u32, || 11u32);
        assert_eq!(a, 7);
        assert_eq!(b, 11);
    }

    #[test]
    fn hybrid_runs_both_halves_to_completion() {
        install_stub();
        let plan = JobPlan::new(8, 64).with_backend(Backend::Custom(424242));
        let cpu_seen = Arc::new(AtomicU32::new(0));
        let gpu_seen = Arc::new(AtomicU32::new(0));
        let c = Arc::clone(&cpu_seen);
        let g = Arc::clone(&gpu_seen);
        let (cr, gr) = join_hybrid(
            &plan,
            move || {
                c.store(1, Ordering::SeqCst);
                100u32
            },
            move || {
                g.store(1, Ordering::SeqCst);
                200u32
            },
        );
        assert_eq!(cr, 100);
        assert_eq!(gr, 200);
        assert_eq!(cpu_seen.load(Ordering::SeqCst), 1);
        assert_eq!(gpu_seen.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn hybrid_with_no_hint_falls_back_to_cpu_backend() {
        // No backend_hint: routing picks the CPU backend. The
        // closures still run; correctness is the same as the
        // hinted case.
        let plan = JobPlan::new(8, 64);
        let (a, b) = join_hybrid(&plan, || 1u32 + 2, || 3u32 + 4);
        assert_eq!(a, 3);
        assert_eq!(b, 7);
    }

    #[test]
    fn hybrid_with_unregistered_hint_falls_back_to_cpu() {
        // Hint a backend id we never register. pick_backend
        // returns the CPU backend, and the hybrid call still
        // completes.
        let plan = JobPlan::new(8, 64).with_backend(Backend::Custom(987_654_321));
        let (a, b) = join_hybrid(&plan, || "left", || "right");
        assert_eq!(a, "left");
        assert_eq!(b, "right");
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn hybrid_propagates_cpu_panic() {
        install_stub();
        let plan = JobPlan::new(8, 64).with_backend(Backend::Custom(424242));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            join_hybrid::<u32, u32, _, _>(
                &plan,
                || panic!("cpu side"),
                || 42u32,
            );
        }));
        assert!(result.is_err());
    }

    // ---- hybrid_auto_split tests -------------------------------

    /// A site whose CPU side is the faster one for a large batch and
    /// the slower one for a small batch.
    fn site_measured_at_two_sizes(site: &CallSiteState) {
        site.record_split_for(1_000_000, 1_000, 10_000, 1_000, 30_000);
        site.record_split_for(1_000, 1_000, 30_000, 1_000, 10_000);
    }

    #[test]
    fn both_splits_use_the_share_measured_for_the_size_of_the_batch() {
        static SLICE: CallSiteState = CallSiteState::new();
        static RANGES: CallSiteState = CallSiteState::new();
        site_measured_at_two_sizes(&SLICE);
        site_measured_at_two_sizes(&RANGES);

        let plan = JobPlan::new(8, 1_000).with_site(SiteRef::new(&SLICE));
        let mut items = vec![1u32; 1_000];
        let report = hybrid_auto_split(
            &plan,
            &mut items,
            |part| part.iter_mut().for_each(|x| *x += 1),
            |part| part.iter_mut().for_each(|x| *x += 1),
        );
        assert_eq!(report.cpu_share_per_mille, 250);
        assert_eq!((report.cpu_items, report.backend_items), (250, 750));
        assert!(items.iter().all(|&x| x == 2));

        let plan = JobPlan::new(8, 1_000).with_site(SiteRef::new(&RANGES));
        let report = hybrid_auto_split_ranges(&plan, 1_000, |_| {}, |_| {});
        assert_eq!(report.cpu_share_per_mille, 250);
        assert_eq!((report.cpu_items, report.backend_items), (250, 750));
    }

    // ---- hybrid_pipeline tests ---------------------------------

    #[test]
    fn pipeline_emits_results_in_order() {
        let plan = JobPlan::new(8, 64);
        let out = hybrid_pipeline(
            &plan,
            0..8i32,
            |seed| seed * 2,
            |a| a + 100,
            |b| b - 50,
        );
        // Expected: ((i*2) + 100) - 50 = i*2 + 50  for i in 0..8
        let expected: Vec<i32> = (0..8).map(|i| i * 2 + 50).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn pipeline_handles_empty_input() {
        let plan = JobPlan::new(8, 64);
        let out: Vec<u32> = hybrid_pipeline(
            &plan,
            std::iter::empty::<u32>(),
            |x| x,
            |x| x,
            |x| x,
        );
        assert!(out.is_empty());
    }

    #[test]
    fn pipeline_actually_overlaps_stages() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{Duration, Instant};
        const N: usize = 8;
        const STAGES: usize = 3;
        const STAGE: Duration = Duration::from_millis(30);

        // Start and end of every (stage, item), nanoseconds after t0.
        // Overlap is read from these rather than from the wall time, so
        // a host that keeps the stage threads waiting for a processor
        // still answers whether two stages ran at once.
        let spans: Arc<Vec<AtomicU64>> =
            Arc::new((0..STAGES * N * 2).map(|_| AtomicU64::new(0)).collect());
        let t0 = Instant::now();
        let stage = |s: usize| {
            let spans = Arc::clone(&spans);
            move |x: usize| {
                let at = (s * N + x) * 2;
                spans[at].store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                std::thread::sleep(STAGE);
                spans[at + 1].store(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                x
            }
        };
        let plan = JobPlan::new(8, 64);
        let out = hybrid_pipeline(
            &plan,
            (0..N).collect::<Vec<usize>>(),
            stage(0),
            stage(1),
            stage(2),
        );
        let elapsed = t0.elapsed();
        assert_eq!(out, (0..N).collect::<Vec<usize>>());

        let span = |s: usize, x: usize| {
            let at = (s * N + x) * 2;
            (
                spans[at].load(Ordering::Relaxed),
                spans[at + 1].load(Ordering::Relaxed),
            )
        };
        let mut overlapping = 0usize;
        for a in 0..STAGES {
            for b in a + 1..STAGES {
                for i in 0..N {
                    for j in 0..N {
                        let ((sa, ea), (sb, eb)) = (span(a, i), span(b, j));
                        if sa < eb && sb < ea {
                            overlapping += 1;
                        }
                    }
                }
            }
        }
        eprintln!(
            "pipeline wall_ms={} overlapping_stage_pairs={overlapping}",
            elapsed.as_millis()
        );
        assert!(
            overlapping > 0,
            "no two stages ran at once: every stage span of every item was \
             disjoint from every other stage's, over {} ms",
            elapsed.as_millis()
        );
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn a_panic_in_any_stage_ends_a_pipeline_that_has_inputs_left() {
        for bad in 0..3 {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let stage = |at: usize| {
                    move |x: i32| {
                        assert!(at != bad || x != 5, "stage {at} panics here");
                        x
                    }
                };
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    hybrid_pipeline(&JobPlan::new(8, 64), 0..100, stage(0), stage(1), stage(2))
                }));
                tx.send(outcome.is_err()).expect("the test waits for the outcome");
            });
            assert_eq!(
                rx.recv_timeout(std::time::Duration::from_secs(20)),
                Ok(true),
                "the panic of stage {bad} did not end the pipeline"
            );
        }
    }
}
