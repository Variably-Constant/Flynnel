//! Parallel-iterator primitives: `for_each_chunk`, plus a thin
//! reduction helper.
//!
//! For fine-grain workloads (`FpN<N>` at K = 5..7, ~100 ns - 1 us
//! per op) submitting per-item jobs through `sched::join` would
//! pay scheduler overhead larger than the actual work. The right
//! pattern is to recursively bisect the input until chunks are at
//! a saturating "leaf size", then run a serial loop inside each
//! leaf so SIMD has a continuous run to operate on.
//!
//! Recursive bisection through [`crate::sched::join`] gives us:
//! - log2(n / leaf_size) recursion depth
//! - One `sched::join` per internal split
//! - Cooperative work-stealing during waits (free from the Local
//!   tier dispatch)
//! - Linear speedup up to `worker_count()` cores
//!
//! # Calls that state no time for an item
//!
//! The calling thread runs and measures the first items of such a call,
//! unless its source line usually has long items. A call that is too short
//! for the pool ends there. The pool runs the rest of any other call, in
//! leaves that fit the measured time. `first_items` has the rules.
//!
//! # Items that wait
//!
//! No item may wait for another item of the same call. One thread can run
//! both, one after the other, and then the call never ends.
//!
//! # The stack of an item
//!
//! An item runs on a worker, whose stack has 8 MiB, or on the calling
//! thread, whose stack can be smaller: 1 MiB for the main thread of a Rust
//! program on Windows. [`JobPlan::with_caller_runs`]`(false)` keeps every
//! item on the workers.
//!
//! # Sweeping input sizes
//!
//! The seeded leaf count is a power of two, so a throughput curve
//! measured across many sizes has small steps in it at the sizes where
//! that count doubles. Per element the larger size is the faster one
//! across a step, which reads as the kernel speeding up as `n` grows.
//! The steps belong to the fan-out, not to the caller's kernel; see
//! `adaptive_seed_depth` for where they fall and how large they are.

use crate::sched::arena::{global_local_arena, join_context, run_here_or_on_a_worker};
use crate::sched::plan::JobPlan;

mod counter;
mod first_items;
pub(crate) mod pool_times;

pub(crate) use counter::ticks_since;
use first_items::{Call, Start, run_first_items, surely_pays_ns};
use pool_times::PoolPart;

/// The heartbeat quantum: how long a serial fill runs before it passes
/// its tail to the pool, and the estimated total below which an entry
/// gate skips the pool altogether. Below the 67µs canonical heartbeat
/// value: the hybrid design passes the tail to SLAW on the first
/// tick (no further heartbeat recursion), so faster ticks mean an
/// earlier handover and more of the work runs in parallel.
///
/// At 20µs:
/// - matmul 16x16 (~25µs total serial) just barely fires one
///   heartbeat - fans the tiny tail through SLAW.
/// - matmul 32x32 (~1ms serial) fans out at iter ~20 of 1024;
///   97% of work runs through SLAW's parallel bisect.
/// - matmul 64x64 (~13ms serial) fans out at iter ~20 of 4096;
///   99% parallel.
const HEARTBEAT_NS: u64 = 20_000;

/// The quantum in timestamp-counter ticks while the counter's rate is
/// unmeasured, which is [`HEARTBEAT_NS`] at 3 GHz. [`heartbeat_ticks`]
/// takes the host's own rate once anything in the process has measured
/// it.
#[cfg(target_arch = "x86_64")]
const HEARTBEAT_CYCLES: u64 = 60_000;

/// The heartbeat quantum in [`read_tsc`] ticks on this host.
///
/// On x86_64 the counter's rate is read as [`tsc_per_ns_16`] stored it
/// and never measured from here, because a measurement can spin and a
/// fill must not pay that. Until a pool's start or a first read has
/// installed it, the quantum is `HEARTBEAT_CYCLES`. Off x86_64 the
/// counter is a nanosecond clock and the quantum is [`HEARTBEAT_NS`]
/// exactly.
#[inline(always)]
fn heartbeat_ticks() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        match TSC_PER_NS_16.load(std::sync::atomic::Ordering::Relaxed) {
            0 => HEARTBEAT_CYCLES,
            rate_16 => HEARTBEAT_NS.saturating_mul(rate_16) >> 4,
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        HEARTBEAT_NS
    }
}

/// How often to check the heartbeat timer. `iter_count & POLL_MASK
/// == 0` triggers an rdtsc read. 0x1F = every 32 iterations,
/// tight enough that the first tick lands soon after the
/// heartbeat quantum. rdtsc cost is
/// ~20-30 cycles on Zen3; checking every 32 iters of 1us work is
/// 0.05% overhead, well below the bench noise floor.
const POLL_MASK: usize = 0x1F;

/// Helper: RAII guard that emits a `DispatchExit` trace event when
/// dropped, regardless of which return path `for_each_chunk` takes.
fn scopeguard_dispatch_exit(n: usize) -> DispatchExitGuard {
    DispatchExitGuard { n: n as u32 }
}

struct DispatchExitGuard {
    n: u32,
}

impl Drop for DispatchExitGuard {
    fn drop(&mut self) {
        crate::sched::trace::emit(
            crate::sched::trace::TraceEvent::DispatchExit,
            self.n,
        );
    }
}

/// The timestamp counter on x86_64, and nanoseconds since a first use
/// elsewhere. [`tsc_per_ns_16`] is its rate.
#[inline(always)]
pub(crate) fn read_tsc() -> u64 {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: `_rdtsc` is part of the base x86_64 ISA (Pentium
    // and newer). The intrinsic has no CPU-feature preconditions
    // and no architectural preconditions on operand state.
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
    // Miri has no timestamp counter.
    #[cfg(any(not(target_arch = "x86_64"), miri))]
    {
        // Nanoseconds since a point fixed at first use, so two reads
        // differ by the time between them. Timing an Instant created in
        // the same expression measures the call itself, which is a few
        // nanoseconds of noise around zero however long the leaf took.
        static ORIGIN: crate::sched::set_once::SetOnce<std::time::Instant> =
            crate::sched::set_once::SetOnce::new();
        ORIGIN
            .get_or_build(std::time::Instant::now)
            .elapsed()
            .as_nanos() as u64
    }
}

/// Timestamp-counter ticks per nanosecond on this host, in
/// sixteenths, or zero until a pool's start or a first read installs
/// it.
///
/// Sixteenths rather than a float so the conversion at a flush is an
/// integer multiply and shift, and so the stored value is exact for
/// the tick rates this runs on: a 3.6 GHz counter is 57.6 sixteenths.
static TSC_PER_NS_16: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Ticks per nanosecond in sixteenths, installed once per process.
///
/// [`read_tsc`] returns raw counter ticks on x86_64, and every
/// consumer of a leaf time works in nanoseconds, so the two flushes in
/// [`LocalLeafBuffer`] convert with this. The counter advances at a
/// fixed rate independent of the core's current frequency, so one
/// reading describes the process's whole life.
///
/// A pool's start installs the rate, so a dispatch and its workers only
/// load it. A first read with no pool behind it spins for the shortest
/// span a rate is read over.
///
/// Off x86_64 the counter is already a nanosecond clock, so this is
/// one sixteenth-per-nanosecond times sixteen and the conversion is
/// the identity.
pub(crate) fn tsc_per_ns_16() -> u64 {
    let installed = TSC_PER_NS_16.load(std::sync::atomic::Ordering::Relaxed);
    if installed != 0 {
        return installed;
    }
    install_tsc_rate(measure_tsc_per_ns_16())
}

/// Stores `rate` unless a rate is already stored, and returns the stored one.
fn install_tsc_rate(rate: u64) -> u64 {
    use std::sync::atomic::Ordering;
    match TSC_PER_NS_16.compare_exchange(0, rate, Ordering::Relaxed, Ordering::Relaxed) {
        Ok(_) => rate,
        Err(standing) => standing,
    }
}

/// The counter's rate, read here and now.
fn measure_tsc_per_ns_16() -> u64 {
    #[cfg(not(target_arch = "x86_64"))]
    {
        // The fallback in `read_tsc` already returns nanoseconds.
        16
    }
    #[cfg(target_arch = "x86_64")]
    {
        tsc_rate_since(ClockStamp::now())
    }
}

/// The shortest span a rate is read over. Two reads of a 100 ns clock
/// are off by at most 0.2 percent of it, under the 1.7 percent one
/// sixteenth is at 3.6 GHz.
#[cfg(target_arch = "x86_64")]
const RATE_SPAN: std::time::Duration = std::time::Duration::from_micros(100);

/// The longest span a stamp serves for. A longer one could include a
/// suspend, which the two clocks need not count alike.
#[cfg(target_arch = "x86_64")]
const RATE_SPAN_LONGEST: std::time::Duration = std::time::Duration::from_secs(1);

/// One moment read on both clocks.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct ClockStamp {
    ticks: u64,
    at: std::time::Instant,
}

#[cfg(target_arch = "x86_64")]
impl ClockStamp {
    /// The narrowest of three reads of the monotonic clock bracketed by
    /// the counter, with the counter taken at the bracket's middle. A
    /// read interrupted inside its bracket is the wider one and drops
    /// out.
    fn now() -> Self {
        let bracketed = || {
            let before = read_tsc();
            let at = std::time::Instant::now();
            let width = read_tsc().wrapping_sub(before);
            (width, Self { ticks: before.wrapping_add(width >> 1), at })
        };
        let mut narrowest = bracketed();
        for _ in 0..2 {
            let next = bracketed();
            if next.0 < narrowest.0 {
                narrowest = next;
            }
        }
        narrowest.1
    }
}

/// The counter's rate since `from`, on this thread's reads of both
/// clocks.
///
/// Both clocks run through whatever the thread does between the two
/// stamps, so only the stamps matter. A span under [`RATE_SPAN`] is
/// spun out, and a stamp older than [`RATE_SPAN_LONGEST`] is replaced
/// by a fresh one.
///
/// A reading outside 1 to 16 ticks per nanosecond is refused and the
/// nanosecond clock's own rate is installed instead: no counter this
/// runs on is below 1 GHz or above 16 GHz, and a rate that wrong would
/// move every classifier boundary.
#[cfg(target_arch = "x86_64")]
fn tsc_rate_since(from: ClockStamp) -> u64 {
    let from = if from.at.elapsed() > RATE_SPAN_LONGEST { ClockStamp::now() } else { from };
    let mut here = ClockStamp::now();
    while here.at.duration_since(from.at) < RATE_SPAN {
        std::hint::spin_loop();
        here = ClockStamp::now();
    }
    let ticks = here.ticks.wrapping_sub(from.ticks);
    let nanos = here.at.duration_since(from.at).as_nanos() as u64;
    let rate = ticks.saturating_mul(16) / nanos;
    if !(16..=256).contains(&rate) {
        notice!(
            "flynnel: the timestamp counter measured {} ticks per nanosecond in sixteenths, \
             which is outside 1 to 16 per nanosecond; leaf times are read as nanoseconds \
             instead",
            rate
        );
        return 16;
    }
    rate
}

/// The span of a pool's start, which the starting thread reads the
/// counter's rate over, so no worker reads it inside a first dispatch.
pub(crate) struct ClockSpan {
    #[cfg(target_arch = "x86_64")]
    from: ClockStamp,
}

impl ClockSpan {
    /// Opens the span here.
    pub(crate) fn begin() -> Self {
        Self {
            #[cfg(target_arch = "x86_64")]
            from: ClockStamp::now(),
        }
    }

    /// Installs the rate over the span unless a rate is already stored.
    pub(crate) fn install_rate(self) {
        #[cfg(target_arch = "x86_64")]
        if TSC_PER_NS_16.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            install_tsc_rate(tsc_rate_since(self.from));
        }
    }
}

/// Bracket a leaf-body invocation with timestamp-counter reads and
/// record the delta. Every bisect-leaf emit site uses this, and the
/// two flushes in [`LocalLeafBuffer`] convert the ticks to nanoseconds
/// with [`tsc_per_ns_16`], so [`crate::sched::split_observer`] and the
/// site classifier receive the unit their thresholds are stated in.
/// Samples batch in a thread-local buffer, [`LocalLeafBuffer`], because all
/// workers write the counters that a flush adds to.
/// `items` is how many items the leaf covered, which is what makes the
/// classifier's reading a property of the work rather than of the split
/// that produced it: a job cut into leaves of different sizes has leaf
/// times that differ by the sizes alone.
#[inline(always)]
fn record_leaf<F: FnOnce() -> R, R>(
    site: Option<crate::sched::call_site::SiteRef>,
    items: usize,
    body: F,
) -> R {
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafStart, 0);
    let t0 = read_tsc();
    let out = body();
    let dt = ticks_since(t0);
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafEnd, 0);
    LOCAL_LEAF_BUFFER.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.add(site, dt, items as u64, None);
    });
    out
}

/// [`record_leaf`] with the thread's own clock read either side as
/// well, so the leaf records its on-core time beside its wall time.
///
/// The two differ by whatever the leaf spent off a core, and that
/// difference is the whole reason a busy host changes the scheduler's
/// settings rather than only its speed: preemption lands on some leaves
/// and not others, so it enters a wall-time spread as variance that
/// cannot be told from the work's own irregularity.
///
/// Only the sampled path calls this, and only while
/// [`crate::sched::levers::oncore_spread`] is on. Two clock pairs are
/// added to the two counter reads the leaf already pays; on Linux and
/// FreeBSD the thread-clock half of a pair is a syscall, since the vDSO
/// serves the monotonic clocks and refuses the per-thread CPU clock.
/// `examples/clock_cost.rs` reports what a pair costs on a host and
/// what the bracket amortizes to at the sample stride. A leaf recorded
/// off this path has a wall time and no on-core reading, and the
/// site divides each figure by the items that figure covers.
///
/// A platform with no thread clock records the wall time alone, which
/// is what it has always recorded.
#[inline(always)]
fn record_leaf_on_core<F: FnOnce() -> R, R>(
    site: Option<crate::sched::call_site::SiteRef>,
    items: usize,
    body: F,
) -> R {
    let (thread_before, _) = crate::sched::occupancy::clock_pair();
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafStart, 0);
    let t0 = read_tsc();
    let out = body();
    let dt = ticks_since(t0);
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafEnd, 0);
    let (thread_after, _) = crate::sched::occupancy::clock_pair();
    // Both ends must have had a count for the difference to describe
    // an interval. One end without one leaves it unknowable, and a zero
    // here would be the reading of a leaf that never got to a core.
    let on_core = match (thread_before.ticks(), thread_after.ticks()) {
        (Some(before), Some(after)) => Some(after.saturating_sub(before)),
        _ => None,
    };
    LOCAL_LEAF_BUFFER.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.add(site, dt, items as u64, on_core);
    });
    out
}

/// A leaf's per-item squared time: its squared time over its item
/// count. Summed across leaves it gives an unbiased estimate of the
/// per-item variance whatever sizes the leaves came out at, because a
/// leaf of n items averages n of them. A leaf of no items contributes
/// time to the leaf statistics and nothing to the per-item ones, which
/// is what it can honestly say.
///
/// Taken from the raw nanoseconds in 128 bits and scaled once, rather
/// than from the scaled square: scaling first costs the low 8 bits of
/// every leaf, which is nothing on a millisecond leaf and 40 percent on
/// a one-item leaf of a microsecond. That error arrives as spread,
/// which is the one thing this figure exists to measure.
#[inline(always)]
fn per_item_square(nanos: u64, items: u64) -> u64 {
    (nanos as u128)
        .saturating_mul(nanos as u128)
        .checked_div((items as u128) << 16)
        .unwrap_or(0) as u64
}

/// Record a pre-measured serial-span duration against `site`
/// without bracketing a body. The heartbeat and token-bucket fillers
/// record the serial spans between their promotions, and the
/// whole-input serial passes record the pass, in place of closure
/// invocations.
///
/// A span records the items it covered and enters the site's
/// statistics as a leaf of that many items does. The site's per-item
/// mean is its summed time over its summed items, so a span's time
/// counted without its items would be spread over items other leaves
/// covered.
///
/// Spans feed the site's statistics only, never the process-global
/// counters: a span is a whole serial stretch, and mixing it into the
/// global classifier's per-item-ns boundaries would migrate the
/// process profile off unrelated workloads. With no site attached the
/// sample is dropped.
///
/// `nanos` is nanoseconds and goes to the site unconverted: this path
/// bypasses [`LocalLeafBuffer`], where counter ticks are turned into
/// nanoseconds. A span timed on the counter comes through
/// [`record_leaf_span_ticks`].
#[inline(always)]
pub(crate) fn record_leaf_span_ns(
    site: Option<crate::sched::call_site::SiteRef>,
    nanos: u64,
    items: u64,
) {
    if let Some(site) = site {
        let scaled = nanos >> 8;
        site.get().record_batch_site_only(
            nanos,
            scaled.saturating_mul(scaled),
            1,
            items,
            per_item_square(nanos, items),
        );
    }
}

/// [`record_leaf_span_ns`] for a span timed with [`read_tsc`]: the
/// delta is counter ticks, turned into nanoseconds by the conversion
/// [`LocalLeafBuffer`] applies to leaves.
///
/// The site is checked before the rate is read, because on x86_64 a first
/// read with no pool behind it spins for [`RATE_SPAN`] to measure the
/// rate, and a span with no site is dropped anyway.
#[inline(always)]
fn record_leaf_span_ticks(site: Option<crate::sched::call_site::SiteRef>, ticks: u64, items: u64) {
    if site.is_some() {
        let (nanos, _) = LocalLeafBuffer::as_nanos(ticks, 0);
        record_leaf_span_ns(site, nanos, items);
    }
}

/// Per-thread accumulator that batches leaf-time samples before
/// flushing them onward. All workers write the shared counters, so a
/// flush takes several microseconds on some computers. A batch therefore
/// has at least [`Self::FLUSH_THRESHOLD`] leaves, and they take many times
/// as long as the last flush did. Two independent accumulations run side
/// by side:
///
/// - The **global half** feeds the process-wide observer counters
///   via [`crate::sched::split_observer::record_leaf_batch`],
///   regardless of which sites the samples belong to, so interleaved
///   sites do not make its batches smaller.
/// - The **site half** feeds the per-call-site statistics via
///   [`crate::sched::call_site::CallSiteState::record_batch_site_only`].
///   It also flushes whenever a sample arrives for a different site, so
///   site batches never mix sites.
///
/// Each half also records the items its leaves covered and the summed
/// per-item squared time, which are what a dispersion of per-item cost
/// is computed from. Leaf time alone cannot distinguish a workload whose
/// items differ from one the scheduler cut into leaves that differ.
struct LocalLeafBuffer {
    global_sum_ns: u64,
    global_sumsq_scaled: u64,
    global_count: u64,
    global_items: u64,
    global_sumsq_per_item: u64,
    site_sum_ns: u64,
    site_sumsq_scaled: u64,
    site_count: u64,
    site_items: u64,
    site_sumsq_per_item: u64,
    /// This worker's on-core and elapsed counts when the first leaf of the
    /// site's batch arrived.
    ///
    /// The on-core count records whether it was measured at all, so a
    /// platform without the clock contributes nothing to the site's
    /// occupancy.
    site_thread_at_start: crate::sched::occupancy::ThreadTicks,
    site_wall_at_start: u64,
    /// How far both counts advanced over the first
    /// [`Self::FLUSH_THRESHOLD`] leaves of the batch. They are read again
    /// after the last of those leaves and not when the batch ends, because
    /// the leaves of a long batch can be from several calls, and the time
    /// between two calls is no contention.
    site_interval: Option<(u64, u64)>,
    /// The ticks that the second reading took.
    site_clocks: u64,
    /// The same leaves timed on the thread's own clock, in raw ticks,
    /// for the leaves that had a reading. Their own item count,
    /// because a site gets to the sampled path for some leaves and not
    /// others and each figure divides by the items it covers.
    site_oncore_sum: u64,
    site_oncore_sumsq_per_item: u64,
    site_oncore_items: u64,
    /// The ticks that the leaves of a batch take together before the global
    /// half, and the site half, add it to the shared counters.
    global_due: u64,
    site_due: u64,
    /// Call site the buffered site-half samples belong to; null
    /// when the recent samples had no site. Site changes are
    /// rare within one worker (only when it steals across
    /// concurrently-running dispatches), so the batching
    /// amortization survives keying.
    site: *const crate::sched::call_site::CallSiteState,
    /// Set by a background leaf that a stop cut short, so that leaf's
    /// record, the next one this thread adds, is dropped: its time covers
    /// fewer items than it counts.
    cut: bool,
}

impl LocalLeafBuffer {
    /// The fewest leaves of a batch. With so few, the classifiers soon see
    /// the leaves of a call that has one long chunk for each worker.
    const FLUSH_THRESHOLD: u64 = 4;

    const fn new() -> Self {
        Self {
            global_sum_ns: 0,
            global_sumsq_scaled: 0,
            global_count: 0,
            global_items: 0,
            global_sumsq_per_item: 0,
            site_sum_ns: 0,
            site_sumsq_scaled: 0,
            site_count: 0,
            site_items: 0,
            site_sumsq_per_item: 0,
            site_thread_at_start: crate::sched::occupancy::ThreadTicks::Absent(
                crate::sched::occupancy::NoReading::NoClock,
            ),
            site_wall_at_start: 0,
            site_interval: None,
            site_clocks: 0,
            site_oncore_sum: 0,
            site_oncore_sumsq_per_item: 0,
            site_oncore_items: 0,
            global_due: 0,
            site_due: 0,
            site: core::ptr::null(),
            cut: false,
        }
    }

    #[inline(always)]
    fn add(
        &mut self,
        site: Option<crate::sched::call_site::SiteRef>,
        nanos: u64,
        items: u64,
        oncore: Option<u64>,
    ) {
        if self.cut {
            self.cut = false;
            return;
        }
        let scaled = nanos >> 8;
        let sq = scaled.saturating_mul(scaled);
        let per_item_sq = per_item_square(nanos, items);

        self.global_sum_ns = self.global_sum_ns.saturating_add(nanos);
        self.global_sumsq_scaled = self.global_sumsq_scaled.saturating_add(sq);
        self.global_items = self.global_items.saturating_add(items);
        self.global_sumsq_per_item = self.global_sumsq_per_item.saturating_add(per_item_sq);
        self.global_count += 1;
        if self.global_count >= Self::FLUSH_THRESHOLD && self.global_sum_ns >= self.global_due {
            let began = read_tsc();
            self.flush_global();
            self.global_due = Self::due_after(ticks_since(began));
        }

        if let Some(s) = site {
            let site_ptr: *const crate::sched::call_site::CallSiteState = s.get();
            if !core::ptr::eq(site_ptr, self.site) {
                self.flush_site();
                self.site = site_ptr;
            }
            if self.site_count == 0 {
                let (thread, wall) = crate::sched::occupancy::clock_pair();
                self.site_thread_at_start = thread;
                self.site_wall_at_start = wall;
            }
            self.site_sum_ns = self.site_sum_ns.saturating_add(nanos);
            self.site_sumsq_scaled = self.site_sumsq_scaled.saturating_add(sq);
            self.site_items = self.site_items.saturating_add(items);
            self.site_sumsq_per_item = self.site_sumsq_per_item.saturating_add(per_item_sq);
            // The on-core reading, where this leaf had one. Stored in
            // raw ticks and summed the same shape as the wall side, so
            // the two spreads are computed by the same arithmetic over
            // different clocks. A leaf without one contributes to the
            // wall figures and to nothing here, which is why the item
            // count is separate: the on-core spread is divided by the
            // items that actually had a reading.
            if let Some(ticks) = oncore {
                let per_item_oncore = (ticks as u128)
                    .saturating_mul(ticks as u128)
                    .checked_div((items as u128) << 16)
                    .unwrap_or(0) as u64;
                self.site_oncore_sum = self.site_oncore_sum.saturating_add(ticks);
                self.site_oncore_sumsq_per_item =
                    self.site_oncore_sumsq_per_item.saturating_add(per_item_oncore);
                self.site_oncore_items = self.site_oncore_items.saturating_add(items);
            }
            self.site_count += 1;
            if self.site_count == Self::FLUSH_THRESHOLD {
                let began = read_tsc();
                self.site_interval = self.interval_since_start();
                self.site_clocks = ticks_since(began);
            }
            if self.site_count >= Self::FLUSH_THRESHOLD && self.site_sum_ns >= self.site_due {
                let began = read_tsc();
                self.flush_site();
                let took = ticks_since(began);
                self.site_due = Self::due_after(took.saturating_add(2 * self.site_clocks));
            }
        }
    }

    /// The ticks that the leaves of the next batch take together before it is
    /// added to the shared counters, when adding a batch costs `cost` ticks.
    /// The cost is then about 1/32 of the time of the leaves. An interrupted
    /// flush can take very long, so a batch waits for a millisecond of leaves
    /// at most.
    fn due_after(cost: u64) -> u64 {
        const TIMES_AS_LONG: u64 = 32;
        const AT_MOST_NS: u64 = 1_000_000;
        cost.saturating_mul(TIMES_AS_LONG).min(AT_MOST_NS * tsc_per_ns_16() / 16)
    }

    /// The on-core and elapsed counts since the first leaf of the site's
    /// batch arrived. `None` when one of the two readings has no on-core
    /// count, because an elapsed count alone would read as contention.
    fn interval_since_start(&self) -> Option<(u64, u64)> {
        let (thread, wall) = crate::sched::occupancy::clock_pair();
        let on_core = thread.ticks()?.saturating_sub(self.site_thread_at_start.ticks()?);
        Some((on_core, wall.saturating_sub(self.site_wall_at_start)))
    }

    /// A batch of counter ticks as nanoseconds: the summed ticks, and
    /// the summed squares of `ticks >> 8`, which include the rate
    /// squared.
    ///
    /// Both conversions are integer and lose at most the divisor, and
    /// the squared sum is scaled by the rate before the division so a
    /// rate below sixteen sixteenths cannot floor it to zero.
    fn as_nanos(sum_ticks: u64, sumsq_scaled: u64) -> (u64, u64) {
        let per_ns_16 = tsc_per_ns_16();
        if per_ns_16 == 0 {
            return (sum_ticks, sumsq_scaled);
        }
        let sum_ns = sum_ticks.saturating_mul(16) / per_ns_16;
        let sumsq_ns = sumsq_scaled
            .saturating_mul(256)
            / per_ns_16.saturating_mul(per_ns_16).max(1);
        (sum_ns, sumsq_ns)
    }

    fn flush_global(&mut self) {
        if self.global_count == 0 {
            return;
        }
        let (sum_ns, sumsq_scaled) =
            Self::as_nanos(self.global_sum_ns, self.global_sumsq_scaled);
        let (_, sumsq_per_item) = Self::as_nanos(0, self.global_sumsq_per_item);
        crate::sched::split_observer::record_leaf_batch(
            sum_ns,
            sumsq_scaled,
            self.global_count,
            self.global_items,
            sumsq_per_item,
        );
        self.global_sum_ns = 0;
        self.global_sumsq_scaled = 0;
        self.global_count = 0;
        self.global_items = 0;
        self.global_sumsq_per_item = 0;
    }

    fn flush_site(&mut self) {
        if self.site_count == 0 || self.site.is_null() {
            self.site_count = 0;
            self.site_sum_ns = 0;
            self.site_sumsq_scaled = 0;
            return;
        }
        // SAFETY: `site` was captured from a `SiteRef`, which only
        // wraps `&'static CallSiteState`, so the pointee lives for
        // the program's lifetime.
        let site: &'static crate::sched::call_site::CallSiteState =
            unsafe { &*self.site };
        let interval = if self.site_count < Self::FLUSH_THRESHOLD {
            self.interval_since_start()
        } else {
            self.site_interval
        };
        // The same interval gives the batch its weight, so a batch recorded
        // while its worker was off its core counts for the share of the
        // interval it actually ran. A batch without an interval weighs a
        // whole one: no reading is not evidence of contention. The pool ticks
        // are recorded with the switch on and off, so the occupancy a site
        // reports does not depend on it.
        let weight = interval.and_then(|(on_core, elapsed)| {
            site.add_pool_ticks(on_core, elapsed);
            crate::sched::levers::batch_weight()
                .then(|| crate::sched::call_site::batch_weight_per_mille(on_core, elapsed))
                .flatten()
        });
        let (sum_ns, sumsq_scaled) =
            Self::as_nanos(self.site_sum_ns, self.site_sumsq_scaled);
        let (_, sumsq_per_item) = Self::as_nanos(0, self.site_sumsq_per_item);
        site.record_batch_weighted(
            sum_ns,
            sumsq_scaled,
            self.site_count,
            self.site_items,
            sumsq_per_item,
            weight,
        );
        // Unconverted, unlike the wall sums above: these are the thread
        // clock's own ticks and only a ratio is taken of them.
        site.record_oncore_batch(
            self.site_oncore_sum,
            self.site_oncore_sumsq_per_item,
            self.site_oncore_items,
        );
        self.site_oncore_sum = 0;
        self.site_oncore_sumsq_per_item = 0;
        self.site_oncore_items = 0;
        self.site_sum_ns = 0;
        self.site_sumsq_scaled = 0;
        self.site_count = 0;
        self.site_items = 0;
        self.site_sumsq_per_item = 0;
    }
}

impl Drop for LocalLeafBuffer {
    fn drop(&mut self) {
        // Flush any residual samples on thread exit so both stat
        // consumers stay current.
        self.flush_global();
        self.flush_site();
    }
}

thread_local! {
    static LOCAL_LEAF_BUFFER: std::cell::RefCell<LocalLeafBuffer>
        = const { std::cell::RefCell::new(LocalLeafBuffer::new()) };
}

/// Reports one dispatch's wall time against the routing arm it ran, so
/// the site's A/B has an outcome to weigh rather than a class to trust.
///
/// Held by the entry and dropped on every path out of it, including the
/// returns of a call that ran on the calling thread alone, because such a
/// dispatch is still one that the arm produced. A dispatch that runs no arm
/// does not read the clock.
struct RecordRoutingArm {
    site: Option<crate::sched::call_site::SiteRef>,
    ran: Option<(crate::sched::call_site::PolicyArm, std::time::Instant)>,
}

impl RecordRoutingArm {
    fn start(
        site: Option<crate::sched::call_site::SiteRef>,
        arm: Option<crate::sched::call_site::PolicyArm>,
    ) -> Self {
        Self { site, ran: arm.map(|arm| (arm, std::time::Instant::now())) }
    }

    /// Record nothing for this dispatch, which stopped before every leaf
    /// ran, so its wall time is not what its arm costs.
    fn discard(&mut self) {
        self.ran = None;
    }
}

impl Drop for RecordRoutingArm {
    fn drop(&mut self) {
        let (Some(site), Some((arm, started))) = (self.site, self.ran) else {
            return;
        };
        // A dispatch unwinding through here, for a stopped background scope
        // or a panic, did not run what its arm runs.
        if std::thread::panicking() {
            return;
        }
        site.get().record_routing_arm(arm, started.elapsed().as_nanos() as u64);
    }
}

/// Publishes the calling thread's buffered leaf samples on drop. An entry
/// holds one, so a dispatch with fewer than
/// [`LocalLeafBuffer::FLUSH_THRESHOLD`] leaves on the calling thread
/// reports them to the observer and the site before it returns, instead of
/// with a later dispatch.
struct FlushLeafStatsOnExit;

impl Drop for FlushLeafStatsOnExit {
    fn drop(&mut self) {
        LOCAL_LEAF_BUFFER.with(|cell| {
            let mut buf = cell.borrow_mut();
            buf.flush_global();
            buf.flush_site();
        });
    }
}

/// Lower bound on chunk size for the recursive bisect. Below this
/// the bisect emits a leaf and runs `op` serially on the chunk.
///
/// Tuning evidence (rayon-crossover bench): 256 is the stable
/// point, winning at n=1k-100k and losing ~6% at n=1M (acceptable
/// trade). 64 wins 7% at n=1M heavy but regresses 5.6x at n=10k
/// heavy because the adaptive cascade (replenish-to-max on
/// migrated) creates 256-512 leaves with steal-traffic-dominated
/// coordination. 32 leaves `log2(N/32)` recursion depth to
/// dominate wherever per-join overhead is high.
const MIN_LEAF_ITEMS: usize = 256;

/// Sample stride for [`record_leaf_sampled`] used by the default
/// lazy-steal bisect path. The TSC bracket + global stat update
/// fires for every Nth leaf; the other N-1 just run the body.
/// Reduces per-leaf instrumentation from ~30ns amortized to ~4ns,
/// at the cost of cv^2 sampling granularity that the observer can
/// still compute meaningfully.
const LEAF_SAMPLE_STRIDE: u32 = 8;

/// Target per-leaf wall-clock work used by [`adaptive_seed_depth`].
/// Smaller targets produce more leaves (better load balance, more
/// dispatch overhead). Tuned empirically across VM Zen3 16-thread
/// sweep + local Windows 4-thread:
///
/// 1ms target: VM Zen3 hinted scorecard 4W/5T/7L. Local Windows
/// showed 100us x 1024 splitting into 128 leaves of 8 items each
/// = 800us/leaf (mid-N regime), but VM data showed the cells
/// fluctuating in the noise floor between 1ms and 5ms targets.
/// 1ms keeps the same scorecard and matches the rayon default
/// chunk-size target more closely.
const TARGET_LEAF_WORK_NS: u64 = 1_000_000;

/// [`SEED_HYSTERESIS`] before the environment or a caller has set it.
const HYSTERESIS_UNSET: u8 = 2;

/// Seed-depth hysteresis: 1 on, 0 off, or [`HYSTERESIS_UNSET`] until the
/// first read takes `FLYNNEL_SEED_HYSTERESIS` or a caller sets it,
/// whichever comes first.
static SEED_HYSTERESIS: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(HYSTERESIS_UNSET);

/// What `FLYNNEL_SEED_HYSTERESIS` sets: on unless it is `0`.
fn hysteresis_from_env() -> u8 {
    let off = matches!(
        std::env::var_os("FLYNNEL_SEED_HYSTERESIS").as_deref(),
        Some(v) if v == "0"
    );
    u8::from(!off)
}

/// Whether a change of seed depth needs corroboration before it takes
/// effect.
///
/// Public so a reader does not have to go through
/// [`set_seed_hysteresis`] to find out. Setting the switch to the value
/// it already has returns the same thing, but it is two atomic
/// read-modify-writes on a line every dispatch reads, so a caller
/// polling it in a loop charges the scheduler rather than only itself.
pub fn seed_hysteresis() -> bool {
    match SEED_HYSTERESIS.load(std::sync::atomic::Ordering::Relaxed) {
        HYSTERESIS_UNSET => {
            let from_env = hysteresis_from_env();
            // A caller's set or another first read that lands first is the one used.
            match SEED_HYSTERESIS.compare_exchange(
                HYSTERESIS_UNSET,
                from_env,
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
            ) {
                Ok(_) => from_env == 1,
                Err(first) => first == 1,
            }
        }
        held => held == 1,
    }
}

/// Whether `FLYNNEL_SEED_DEPTH` reporting is on, read once.
///
/// Every dispatch gets to this, and `env::var_os` takes the process
/// environment lock and allocates a string on each read, so reading it
/// per call would charge the hot path for a switch that is off.
fn seed_depth_reporting() -> bool {
    static ON: crate::sched::set_once::FlagOnce = crate::sched::set_once::FlagOnce::new();
    ON.get_or_find(|| std::env::var_os("FLYNNEL_SEED_DEPTH").is_some())
}

/// Turn seed-depth hysteresis on or off, returning what it was.
///
/// Settable rather than read once so a bench can put both arms in one
/// process and measure them back to back. Arms compared across
/// processes include whatever else differed between those processes,
/// which for a setting driven by a measured estimate is the thing
/// being measured.
pub fn set_seed_hysteresis(on: bool) -> bool {
    match SEED_HYSTERESIS.swap(u8::from(on), std::sync::atomic::Ordering::Relaxed) {
        HYSTERESIS_UNSET => hysteresis_from_env() == 1,
        held => held == 1,
    }
}

/// Compute the eager seed-split depth for bisect_lazy_steal_driven.
/// Returns the number of initial split levels before lazy mode
/// (steal-pressure-driven) kicks in.
///
/// `leaf_count = max(workers, items * per_item / TARGET_LEAF_WORK_NS)`,
/// capped at `items`; `seed_depth = ceil(log2(leaf_count))`, never
/// below `log2(workers)`.
///
/// The light and heavy regimes are the two ends of that one
/// expression, not separate branches. Light items leave
/// `items * per_item` under the target, so the worker floor supplies
/// the whole count and the depth is `log2(workers)`: one leaf per core,
/// fewest dispatches. Heavy items drive the quotient past `items`,
/// where the cap binds and the depth is `log2(items)`: one leaf per
/// item, so a slow worker holds up one item's work before the rest can
/// be stolen.
///
/// The division is integer, so a quotient below one contributes
/// nothing and the floor sets the count alone.
///
/// Example workloads (workers=16):
///   100us * 32 items: max(16, 3) = 16 -> 4 levels -> 16 leaves
///   10ms * 128 items: max(16, 1280) = 1280, capped at 128
///                     -> 7 levels -> 128 leaves
///
/// Without a per-item hint the count is `workers`, the fewest
/// leaves; lazy-steal mode subdivides on demand after.
///
/// A caller who set an oversubscription factor with
/// [`crate::sched::plan::JobPlan::with_oversubscription_log2`] shifts
/// the resulting depth by that log2, capped at one leaf per item. A
/// factor that arrived from a profile or a measured class does not,
/// and neither does the process-global split multiplier: on this route
/// the only oversubscription applied is one the caller requested.
///
/// The count rounds up to a power of two, so it is a step function of
/// `items`: two sizes a percent apart can seed 32 leaves and 64, and
/// the same size always gets the same count. Per element the larger
/// size is the faster one across a boundary - 2.6 to 6.8 percent at
/// 655_000 against 665_000, 24 workers, 50 ns an item - because 32
/// leaves on 24 workers leaves eight workers with two and a tail
/// about twice one leaf, where 64 leaves is 2.67 each and averages the
/// imbalance out. The step is under the run-to-run spread on a quiet
/// host.
#[inline]
fn adaptive_seed_depth(plan: &JobPlan, items: usize, workers: usize) -> usize {
    let workers = workers.max(1);
    let items = items.max(1);
    let workers_log2 = (workers as u64).next_power_of_two().trailing_zeros() as usize;
    let estimate_ns = plan.estimated_per_item_ns;
    let target_leaf_count = match estimate_ns {
        Some(ns) if ns > 0 => {
            let total_work_ns = (ns as u64).saturating_mul(items as u64);
            let from_work = (total_work_ns / TARGET_LEAF_WORK_NS).max(workers as u64);
            (from_work as usize).min(items)
        }
        _ => workers,
    };
    let depth = (target_leaf_count as u64).next_power_of_two().trailing_zeros() as usize;
    let depth = depth.max(workers_log2);
    // A change of depth needs corroboration, so one estimate landing
    // the far side of a boundary cannot halve or double the leaf count
    // by itself.
    let depth = match plan.site {
        Some(site) if seed_hysteresis() => site.get().stabilize_seed_depth(depth),
        _ => depth,
    };
    // A factor the caller set is them describing their own workload,
    // which a profile-derived or measured one is not, so it shifts the
    // depth the cost model settled on. It is applied after the worker
    // floor and the stabilizer because both of those work in depth, and
    // capped at one leaf per item, which is the same ceiling the target
    // has.
    //
    // The process-global split multiplier is not consulted here at any
    // point. On this route the only oversubscription that applies is one
    // the caller requested.
    let depth = if plan.oversubscription_log2_explicit {
        let items_log2 = (items as u64).next_power_of_two().trailing_zeros() as usize;
        depth
            .saturating_add(plan.effective_oversubscription_log2() as usize)
            .min(items_log2)
    } else {
        depth
    };
    // Counted after both stabilizers, so it is the depth the dispatch
    // actually seeds with rather than the one the cost model proposed.
    if let Some(site) = plan.site {
        site.get().record_seed_depth(depth);
    }
    // The seeded leaf count is a power of two, so a target between two
    // of them is served by the next one up: a target of 33 seeds 64.
    // `FLYNNEL_SEED_DEPTH` reports the target beside what it rounded
    // to, which is the difference a caller pays for in dispatch.
    //
    // One line per distinct shape rather than per dispatch. The key is
    // the pair the result depends on, so a bench sweeping sizes prints
    // once per size and a caller repeating one shape prints once.
    if seed_depth_reporting() {
        static LAST_SHAPE: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(u64::MAX);
        let ns = plan.estimated_per_item_ns.unwrap_or(0);
        let key = ((items as u64) << 32) | ns as u64;
        if LAST_SHAPE.swap(key, core::sync::atomic::Ordering::Relaxed) != key {
            notice!(
                "seed depth: items {items} per_item_ns {:?} effective_ns {:?} \
                 workers {workers} target_leaves {target_leaf_count} \
                 seeded_leaves {} depth {depth}",
                plan.estimated_per_item_ns,
                estimate_ns,
                1usize << depth
            );
        }
    }
    depth
}

/// The recursion floor for a bisect: the smallest chunk it splits to,
/// never above `caller_floor`.
///
/// Which of three regimes applies turns on whether the plan's per-item
/// estimate is authoritative, not on how heavy the items are.
///
/// Without an authoritative estimate, a site that has measured its own
/// per-item cost supplies one: the floor is sized from it exactly as
/// from a caller's hint. That reading is a property of the work, so a
/// fine-grain site keeps its floor however its class routes, where
/// `use_smt` alone would drop the floor to 1 and give a 5 ns item its
/// own dispatch.
///
/// With neither, `use_smt` acts as the figure: it is the static
/// classifier's signal that items are heavy, and the floor drops to 1
/// so a batch narrower than `caller_floor` still splits instead of
/// running serially on the calling worker. Every other hintless plan
/// takes `caller_floor` unchanged, leaving fine-grain chunked work its
/// per-leaf amortization.
///
/// With an authoritative estimate a leaf has about one dispatch's
/// worth of work: the routed dispatch cost over `per_item_ns`, floored at
/// one item. The numerator is measured on the running host and cached,
/// so this floor is only as steady as that measurement was; it is a
/// figure this process measured, not a constant of the machine, and the
/// spread across processes on one host gets to a factor of two.
///
/// The result is capped at `caller_floor` in every regime, so a site
/// passing `min_leaf=1` gets one item per leaf whatever the plan says.
#[inline]
fn adaptive_min_leaf(plan: &JobPlan, caller_floor: usize) -> usize {
    match leaf_by_time(plan) {
        Some(items) => items.min(caller_floor),
        // The classifier takes these items for long ones, so each is a
        // leaf of its own. A floor above the batch would never split it.
        None if plan.use_smt && !plan.estimated_per_item_ns_explicit => 1,
        None => caller_floor,
    }
}

/// How many items take the time of one dispatch, at least one: by the time
/// that the plan states for an item, or else by the mean that its site has
/// measured. `None` while there is neither.
#[inline]
fn leaf_by_time(plan: &JobPlan) -> Option<usize> {
    let dispatch_ns = routing_dispatch_profile().dispatch_cost_ns as f64;
    usual_item_ns(plan).map(|item_ns| ((dispatch_ns / item_ns) as usize).max(1))
}

/// The nanoseconds that one item takes: the time that the plan states, or
/// else the mean that its site has measured. `None` while there is neither.
#[inline]
fn usual_item_ns(plan: &JobPlan) -> Option<f64> {
    let item_ns = if plan.estimated_per_item_ns_explicit {
        plan.estimated_per_item_ns.map(f64::from)
    } else {
        plan.site.and_then(|site| site.get().mean_item_ns())
    };
    item_ns.filter(|&ns| ns > 0.0)
}

/// Whether the calling thread measures the first items of a call of `n`
/// items before the pool gets the rest, for an entry whose leaves are sized
/// by time. `leaf` is the least leaf by what is known before the call.
///
/// It does not when the plan states a time for an item, unless the call
/// [checks that time](checks_the_stated_time). It does not either
/// when the plan has SMT siblings and each item is a leaf, since a few long
/// items all start at once then. Otherwise it does when leaves of
/// [`MIN_LEAF_ITEMS`] would be fewer than the workers, when the site has no
/// time yet, when the call is [`usually_short`], and when the calling thread
/// [starts the call](starts_here) for another reason. So a site whose earlier
/// items were short does not keep a call with long items on a few threads.
fn measures_first(plan: &JobPlan, n: usize, workers: usize, leaf: usize) -> bool {
    if checks_the_stated_time(plan, n) {
        return true;
    }
    if plan.estimated_per_item_ns_explicit || n < 2 || (plan.use_smt && leaf == 1) {
        return false;
    }
    has_few_items(n, workers)
        || leaf_by_time(plan).is_none()
        || usually_short(plan, n)
        || starts_here(plan)
}

/// Whether the calling thread starts the next call from the plan's site,
/// because it was faster than the pool, to test whether it is, or to measure
/// its time for an item.
fn starts_here(plan: &JobPlan) -> bool {
    plan.site.is_some_and(|site| site.get().pool_times().starts_here())
}

/// The pool's part of a call that it gets without a measured start. A stated
/// time sets how a call starts, so such a call is not compared.
fn whole_call(plan: &JobPlan, n: usize, workers: usize) -> PoolPart {
    let site = plan.site.filter(|_site| !plan.estimated_per_item_ns_explicit);
    let usual_ns = site.and_then(|site| site.get().mean_item_ns()).unwrap_or(f64::INFINITY);
    PoolPart::of_a_whole_call(site, usual_ns * tsc_per_ns_16() as f64 / 16.0, n, workers)
}

/// Whether a call of `n` items usually takes less than twice what pays for a
/// dispatch, by the time that the plan's site has measured for an item.
fn usually_short(plan: &JobPlan, n: usize) -> bool {
    let pays = routing_dispatch_profile().collapse_threshold_ns as f64;
    let item_ns = plan.site.and_then(|site| site.get().mean_item_ns());
    item_ns.is_some_and(|item_ns| item_ns * (n as f64) < 2.0 * pays)
}

/// The items of the least leaf, for an entry that sizes its leaves by time.
#[derive(Clone, Copy)]
enum LeafSize {
    /// As many as take the time of one dispatch, and at most this many.
    ByTime(usize),
    /// This many.
    Of(usize),
}

impl LeafSize {
    /// For the `left` items that a measured start leaves to the pool, each of
    /// `item_ns` nanoseconds. The leaves are made of groups of `group` items.
    ///
    /// Before the site of `plan` has a usual time for an item, the workers can
    /// still be asleep, so short groups are [gathered](Self::gathered).
    fn of_rest(
        plan: &JobPlan,
        left: usize,
        group: usize,
        item_ns: u32,
        workers: usize,
    ) -> Self {
        if leaf_by_time(plan).is_some() {
            return Self::ByTime(MIN_LEAF_ITEMS);
        }
        Self::gathered(f64::from(item_ns), group, Self::two_each(left, workers))
    }

    /// For a reduction, whose leaves each need a first value and a merge too.
    /// `most` is the largest leaf.
    fn of_a_reduction(plan: &JobPlan, most: usize) -> Self {
        match usual_item_ns(plan) {
            Some(item_ns) => Self::gathered(item_ns, 1, most),
            None => Self::ByTime(most),
        }
    }

    /// For items of `item_ns` nanoseconds in groups of `group` items, when a
    /// leaf costs more than its dispatch. Short groups are gathered until the
    /// leaf takes as long as what surely pays for a dispatch, or has `most`
    /// items. A group that takes a dispatch or longer is a leaf of its own, so
    /// long neighbors do not wait for each other.
    fn gathered(item_ns: f64, group: usize, most: usize) -> Self {
        let dispatch_ns = routing_dispatch_profile().dispatch_cost_ns as f64;
        // The first calibration on a computer is not finished yet.
        if dispatch_ns == 0.0 {
            return Self::Of(most);
        }
        if item_ns * group as f64 >= dispatch_ns {
            return Self::Of(1);
        }
        let by_time = (surely_pays_ns() as f64 / item_ns.max(1.0)) as usize;
        Self::Of(by_time.clamp(1, most))
    }

    /// The largest leaf of `left` items that still gives each worker two,
    /// because the items that are left can take longer than the first ones.
    fn two_each(left: usize, workers: usize) -> usize {
        (left / workers.max(1) / 2).clamp(1, MIN_LEAF_ITEMS)
    }

    /// For a call of `n` items that the pool gets at once by the usual times
    /// of its site. The items of this call can take much longer than usual,
    /// and then a leaf for each worker keeps them off a few threads.
    fn of_a_whole_call(n: usize, workers: usize) -> Self {
        Self::ByTime((n / workers.max(1)).clamp(1, MIN_LEAF_ITEMS))
    }

    /// The items under `plan`.
    fn items(self, plan: &JobPlan) -> usize {
        match self {
            Self::ByTime(most) => adaptive_min_leaf(plan, most),
            Self::Of(items) => items,
        }
    }
}

/// `plan` for the `left` items that a measured start leaves to the pool. One
/// of them takes `item_ns` nanoseconds.
fn plan_of_rest(plan: &JobPlan, left: usize, item_ns: u32) -> JobPlan {
    let mut rest = *plan;
    rest.batch_size = left.min(u32::MAX as usize) as u32;
    rest.estimated_per_item_ns = Some(item_ns);
    rest.estimated_per_item_ns_explicit = true;
    rest
}

/// Whether leaves of [`MIN_LEAF_ITEMS`] of a call of `n` items would be
/// fewer than the workers.
fn has_few_items(n: usize, workers: usize) -> bool {
    n < workers.saturating_mul(MIN_LEAF_ITEMS)
}

/// Whether the pool runs what a measured start leaves of a call of `n` items
/// under `plan` itself, as it runs a call that was not measured. The items
/// are then enough for the pool by their number, and one of them takes
/// `item_ns` nanoseconds, no longer than the plan expects.
fn keeps_its_plan(plan: &JobPlan, n: usize, workers: usize, item_ns: u32) -> bool {
    let expected = plan.estimated_per_item_ns;
    !has_few_items(n, workers) && expected.is_some_and(|expected| item_ns <= expected)
}

/// What one calibration pass measures on the running host's pool.
/// Every value is in nanoseconds and was measured, never assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostDispatchProfile {
    /// The pool's cost of one dispatch: the wall time of one join whose
    /// two halves are a single item each, median of `DIRECT_SAMPLES`.
    /// Observed, not a difference between two larger timings.
    pub dispatch_cost_ns: u64,
    /// Total work below which a body runs faster on the calling
    /// thread than dispatched: the serial time at the crossover of
    /// the doubling sweep, never below `dispatch_cost_ns`.
    pub collapse_threshold_ns: u64,
    /// Total work from which dispatching with the sleep-counter wake
    /// path finishes no later than dispatching with polling only:
    /// the crossover of the same sweep run under both scopes, or the
    /// polling-scope dispatch time at the largest count swept when the
    /// wake path never catches up.
    pub jec_wake_threshold_ns: u64,
}

/// The measured profile, installed by the calibration; zero until it
/// has run.
static HOST_DISPATCH_COST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOST_COLLAPSE_THRESHOLD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HOST_JEC_WAKE_THRESHOLD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
// The three are published rather than guarded. The collapse threshold
// is written last with Release and read first with Acquire, so a
// reader that sees it set is guaranteed the other two alongside it.
//
// That is a stronger guarantee than the exclusion it replaces: the
// reader below never took the lock, so two relaxed loads could see a
// freshly published threshold beside a dispatch cost still at zero,
// and excluding a second calibration never fixed that. Two racing
// calibrations each publish a whole triple and the later one wins; a
// reader sees one of them entire or neither.

/// The profile a dispatch routes on while a draw is in flight, zero
/// until the drawing thread publishes it: the stored record's figures
/// when the table holds one that does not serve. Published as the
/// measured profile is, the collapse threshold last.
static PROVISIONAL_DISPATCH_COST_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROVISIONAL_COLLAPSE_THRESHOLD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROVISIONAL_JEC_WAKE_THRESHOLD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The published dispatch cost in nanoseconds, or zero while nothing is
/// published. Never measures and never waits, so a pool worker can read
/// it from its idle loop; [`host_dispatch_profile`] is the query that
/// calibrates when nobody has.
pub(crate) fn installed_dispatch_cost_ns() -> u64 {
    use std::sync::atomic::Ordering;
    if HOST_COLLAPSE_THRESHOLD_NS.load(Ordering::Acquire) == 0 {
        return 0;
    }
    HOST_DISPATCH_COST_NS.load(Ordering::Relaxed)
}

/// This host's dispatch profile as measured, waiting for a calibration
/// in flight, and running on this thread one nobody has claimed or a
/// draw a reader left. Measured once per process unless
/// `FLYNNEL_HOST_PROFILE_NS` pins it, which a comparison against a
/// non-adaptive scheduler needs so both sides face the same dispatch
/// cost. A pool worker cannot wait for a draw, which dispatches into the
/// pool, so on a worker this returns [`routing_dispatch_profile`] until
/// the measured profile is published.
pub fn host_dispatch_profile() -> HostDispatchProfile {
    use std::sync::atomic::Ordering;
    let mut spins = 0u32;
    loop {
        if let Some(measured) = published_profile() {
            return measured;
        }
        if !crate::sched::arena_local::current_worker_ctx().is_null() {
            return routing_dispatch_profile();
        }
        match CALIBRATION.load(Ordering::Acquire) {
            // This caller waits for the measured figures in any case, so it
            // runs what nobody holds itself rather than wait for a thread
            // the OS may not schedule for a time slice.
            CAL_IDLE | CAL_DRAW_WANTED => {
                if claim_calibration() {
                    return run_calibration();
                }
            }
            CAL_FAILED => {
                // Measured here, so a calibration that panics again
                // gets to this caller.
                if CALIBRATION
                    .compare_exchange(CAL_FAILED, CAL_READING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return run_calibration();
                }
            }
            _ => back_off(&mut spins),
        }
    }
}

/// The profile a dispatch routes on now, never waiting for a draw: the
/// measured profile once it is published, and while a draw is in flight
/// the stored record's figures when the table holds one, zeros when it
/// does not. A calibration still reading the pin or the stored record is
/// waited for. One nobody has started is read here by a caller outside
/// the pool, which leaves any draw to a thread of its own, and is left to
/// that thread by a worker.
pub fn routing_dispatch_profile() -> HostDispatchProfile {
    use std::sync::atomic::Ordering;
    let mut spins = 0u32;
    loop {
        if let Some(measured) = published_profile() {
            return measured;
        }
        match CALIBRATION.load(Ordering::Acquire) {
            CAL_DRAWING | CAL_DRAW_WANTED | CAL_FAILED => return provisional_profile(),
            CAL_IDLE => {
                if crate::sched::arena_local::current_worker_ctx().is_null()
                    && CALIBRATION
                        .compare_exchange(
                            CAL_IDLE,
                            CAL_READING,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                {
                    return read_calibration();
                }
                calibrate_in_background();
                back_off(&mut spins);
            }
            _ => back_off(&mut spins),
        }
    }
}

/// The measured profile once published, `None` before. The collapse
/// threshold is read first, with Acquire, pairing with the Release that
/// publishes it last.
fn published_profile() -> Option<HostDispatchProfile> {
    use std::sync::atomic::Ordering;
    let collapse = HOST_COLLAPSE_THRESHOLD_NS.load(Ordering::Acquire);
    if collapse == 0 {
        return None;
    }
    Some(HostDispatchProfile {
        dispatch_cost_ns: HOST_DISPATCH_COST_NS.load(Ordering::Relaxed),
        collapse_threshold_ns: collapse,
        jec_wake_threshold_ns: HOST_JEC_WAKE_THRESHOLD_NS.load(Ordering::Relaxed),
    })
}

/// The provisional profile: all three figures, or zeros while none is
/// published.
fn provisional_profile() -> HostDispatchProfile {
    use std::sync::atomic::Ordering;
    let collapse = PROVISIONAL_COLLAPSE_THRESHOLD_NS.load(Ordering::Acquire);
    if collapse == 0 {
        return UNMEASURED_PROFILE;
    }
    HostDispatchProfile {
        dispatch_cost_ns: PROVISIONAL_DISPATCH_COST_NS.load(Ordering::Relaxed),
        collapse_threshold_ns: collapse,
        jec_wake_threshold_ns: PROVISIONAL_JEC_WAKE_THRESHOLD_NS.load(Ordering::Relaxed),
    }
}

/// All three figures zero: nothing collapses inline, every leaf sizes
/// from one item, and a dispatch takes the wake path.
const UNMEASURED_PROFILE: HostDispatchProfile = HostDispatchProfile {
    dispatch_cost_ns: 0,
    collapse_threshold_ns: 0,
    jec_wake_threshold_ns: 0,
};

/// One step of a wait on the calibration: spins first, then yields so a
/// preempted calibrator gets its core back.
fn back_off(spins: &mut u32) {
    if *spins < 1_000 {
        *spins += 1;
        std::hint::spin_loop();
    } else {
        std::thread::yield_now();
    }
}

/// Starts a thread for this process's dispatch calibration unless one has
/// been started or the profile is published, so no dispatch draws on its
/// own stack. The pool calls this as it starts. The thread claims the
/// calibration when it runs, so a caller that arrives first reads the pin
/// or stored record itself rather than wait for the thread to be
/// scheduled, and the thread draws when that reader leaves it the draw.
/// A thread that cannot be started leaves the calibration to this caller.
pub(crate) fn calibrate_in_background() {
    use std::sync::atomic::Ordering;
    if published_profile().is_some() || CAL_THREAD_SPAWNED.swap(true, Ordering::AcqRel) {
        return;
    }
    let spawned = std::thread::Builder::new()
        .name("flynnel-calibration-start".to_string())
        .spawn(|| {
            let mut spins = 0u32;
            loop {
                let state = CALIBRATION.load(Ordering::Acquire);
                if published_profile().is_some() {
                    return;
                }
                match state {
                    CAL_IDLE | CAL_DRAW_WANTED => {
                        if claim_calibration() {
                            run_calibration();
                            return;
                        }
                    }
                    // A caller is reading, and may leave the draw here.
                    CAL_READING => back_off(&mut spins),
                    _ => return,
                }
            }
        });
    if let Err(e) = spawned {
        notice!(
            "flynnel: could not start the calibration thread ({e}); this caller measures \
             the dispatch profile instead"
        );
        if claim_calibration() {
            run_calibration();
        }
    }
}

/// Claims the calibration for this thread: the read when nobody has
/// started one, or the draw a reader left. Returns whether it claimed.
fn claim_calibration() -> bool {
    use std::sync::atomic::Ordering;
    CALIBRATION
        .compare_exchange(CAL_IDLE, CAL_READING, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
        || CALIBRATION
            .compare_exchange(
                CAL_DRAW_WANTED,
                CAL_DRAWING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
}

/// Whether [`calibrate_in_background`] has started its thread, so a caller
/// waiting at idle does not start another.
static CAL_THREAD_SPAWNED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The calibration a [`CALIBRATION`] claim runs: installs the pinned or
/// stored profile, or publishes the provisional one and draws.
fn run_calibration() -> HostDispatchProfile {
    let _in_flight = CalibrationInFlight { leaves: CAL_IDLE };
    install_host_dispatch(|provisional| {
        begin_draw(provisional);
        true
    })
    .expect("a calibration that draws on its own thread installs what it draws")
}

/// The calibration a caller that must not wait for a draw runs once it
/// has claimed the read: installs the pinned or stored profile, or, when
/// neither serves, publishes the provisional one and leaves the draw to
/// the start thread, returning the provisional profile.
fn read_calibration() -> HostDispatchProfile {
    let mut in_flight = CalibrationInFlight { leaves: CAL_IDLE };
    match install_host_dispatch(|provisional| {
        publish_provisional(provisional);
        false
    }) {
        Some(installed) => installed,
        None => {
            in_flight.leaves = CAL_DRAW_WANTED;
            drop(in_flight);
            calibrate_in_background();
            provisional_profile()
        }
    }
}

/// The stage this process's calibration is in.
static CALIBRATION: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(CAL_IDLE);
/// [`CALIBRATION`]: none in flight.
const CAL_IDLE: u8 = 0;
/// [`CALIBRATION`]: reading the pin or the stored record.
const CAL_READING: u8 = 1;
/// [`CALIBRATION`]: measuring, with the provisional profile published.
const CAL_DRAWING: u8 = 2;
/// [`CALIBRATION`]: a calibration panicked before publishing.
const CAL_FAILED: u8 = 3;
/// [`CALIBRATION`]: a reader found no pin or stored record that serves,
/// published the provisional profile, and left the draw to whichever
/// thread claims it next.
const CAL_DRAW_WANTED: u8 = 4;

/// Publishes `provisional` for dispatches to route on while a draw runs.
/// The collapse threshold is stored last, with Release, pairing with the
/// Acquire that reads it first.
fn publish_provisional(provisional: HostDispatchProfile) {
    use std::sync::atomic::Ordering;
    PROVISIONAL_DISPATCH_COST_NS.store(provisional.dispatch_cost_ns, Ordering::Relaxed);
    PROVISIONAL_JEC_WAKE_THRESHOLD_NS.store(provisional.jec_wake_threshold_ns, Ordering::Relaxed);
    PROVISIONAL_COLLAPSE_THRESHOLD_NS.store(provisional.collapse_threshold_ns, Ordering::Release);
}

/// Publishes `provisional` for dispatches to route on, then marks the
/// calibration as drawing.
fn begin_draw(provisional: HostDispatchProfile) {
    use std::sync::atomic::Ordering;
    publish_provisional(provisional);
    CALIBRATION.store(CAL_DRAWING, Ordering::Release);
    #[cfg(test)]
    while HOLD_DRAW.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
}

/// Holds a draw once [`begin_draw`] has published the provisional profile,
/// until a test releases it, so the test routes while the draw is in
/// flight.
#[cfg(test)]
static HOLD_DRAW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Ends a [`CALIBRATION`] claim when the calibrating thread leaves by any
/// path: `leaves`, or [`CAL_FAILED`] when it leaves by a panic, so
/// dispatches go on routing on the provisional profile instead of
/// starting a calibration that panics again.
struct CalibrationInFlight {
    leaves: u8,
}

impl Drop for CalibrationInFlight {
    fn drop(&mut self) {
        let next = if std::thread::panicking() {
            CAL_FAILED
        } else {
            self.leaves
        };
        CALIBRATION.store(next, std::sync::atomic::Ordering::Release);
    }
}

/// Total work, in nanoseconds from the caller's explicit per-item
/// estimate, below which a data-parallel entry runs its body on the
/// calling thread instead of dispatching:
/// [`HostDispatchProfile::collapse_threshold_ns`]. Classifier
/// defaults never trigger the collapse; only
/// [`JobPlan::with_estimated_per_item_ns`] does.
///
/// Measured once per process on first use and cached for that
/// process's life, so it is a per-process value rather than a constant
/// of the machine: a figure read in one process does not describe
/// another. The `FLYNNEL_HOST_PROFILE_NS` environment variable pins
/// all three figures and skips the measurement, which is what an
/// experiment comparing arms across processes needs.
///
/// It prices this pool's dispatch and nothing else. A caller whose
/// parallel route has setup of its own - a prescan, a chunking pass, a
/// merge across chunk boundaries - is not described by this number,
/// and a serial-versus-parallel threshold derived from it alone will
/// be far below where that caller's own route starts winning. Declare
/// that cost with [`JobPlan::with_task_overhead_ns`], which is what
/// [`JobPlan::optimal_chunk_count`] divides the work against.
pub fn inline_collapse_threshold_ns() -> u64 {
    host_dispatch_profile().collapse_threshold_ns
}

/// The pool's measured cost of one dispatch in this process:
/// [`HostDispatchProfile::dispatch_cost_ns`]. A leaf is sized to
/// contain about this much work. Whether a call is dispatched at all
/// depends on [`inline_collapse_threshold_ns`].
///
/// Per process rather than per host: four processes on one Ryzen 9
/// 7900X read 900 to 1100 ns, twelve on a Ryzen 7 2700 read 2100 to
/// 5500 ns. A figure read in one process does not describe another,
/// and the first read in a loaded process fixes that load's cost for
/// the rest of that process.
pub fn pool_dispatch_cost_ns() -> u64 {
    host_dispatch_profile().dispatch_cost_ns
}

/// The measured collapse threshold when the calibration has run,
/// `None` before. For pool workers, which must not start the
/// calibration: it dispatches into the pool and waits for them.
pub fn measured_collapse_threshold_ns() -> Option<u64> {
    match HOST_COLLAPSE_THRESHOLD_NS.load(std::sync::atomic::Ordering::Relaxed) {
        0 => None,
        ns => Some(ns),
    }
}

/// Total work from which a dispatch takes the sleep-counter wake
/// path instead of polling: [`HostDispatchProfile::jec_wake_threshold_ns`].
pub fn jec_wake_threshold_ns() -> u64 {
    host_dispatch_profile().jec_wake_threshold_ns
}

/// Measure this host's dispatch profile now and install it.
///
/// The draw runs on the calling thread, or, when that thread is one of
/// the pool's workers, on a thread outside the pool while the worker
/// runs pool jobs. A worker's own joins pop back the half they pushed
/// before a parked peer can take it, so drawn there the figure would be
/// an inline pass rather than a dispatch.
///
/// A compute-bound body, eight dependent multiply-rotate steps per
/// item, is timed after sixteen discarded warm-up dispatches. Three
/// values come out.
///
/// The dispatch cost is the median of 1024 directly timed joins whose
/// two halves are one item each. The collapse threshold is the serial
/// time at which the dispatched body first finishes no later than
/// serial, found over doubling counts from four leaves and
/// interpolated between the last two, floored at the dispatch cost.
/// The wake threshold is the same sweep run under the polling scope
/// against the wake scope. Each threshold is the median of nine
/// sweeps, and each timed point inside a sweep is the fastest of nine
/// samples: interference only adds time to a measurement, so the
/// fastest run is the closest reading of a point's cost.
///
/// A sweep whose second side never catches up reports its first
/// side's time at the largest count it times: the serial time for the
/// collapse threshold, the polling-scope time for the wake threshold.
/// So a calibration taken on a loaded host collapses more work inline
/// and wakes later, never the reverse.
///
/// With `FLYNNEL_HOST_PROFILE_NS` set this installs the pinned figures
/// and measures nothing; otherwise it installs a stored record the
/// serve policy admits, and measures only when neither serves. What
/// it installs replaces what was installed.
///
/// # Installing is the side effect, not the return
///
/// All three figures are stored into the process globals before this
/// returns, so calling it arms them for every dispatch in the process
/// whether or not the caller keeps what comes back. A call site that
/// binds the result and only prints it has still changed how the whole
/// program routes.
///
/// [`pinned_host_profile`] is the way to pin them: with
/// `FLYNNEL_HOST_PROFILE_NS` set, this installs those values and
/// measures nothing, which is what a caller comparing arms wants - a
/// measured profile is a per-run variable, and one taken on a loaded
/// host differs from one taken on an idle host.
pub fn calibrate_host_dispatch() -> HostDispatchProfile {
    install_host_dispatch(|_| true)
        .expect("a calibration that draws on its own thread installs what it draws")
}

/// Installs the pinned profile, or the stored or measured one, passing
/// `on_draw` the provisional profile just before a draw starts. The draw
/// runs on this thread when `on_draw` returns true; otherwise nothing is
/// installed and this returns `None`.
fn install_host_dispatch(
    on_draw: impl FnOnce(HostDispatchProfile) -> bool,
) -> Option<HostDispatchProfile> {
    use std::sync::atomic::Ordering;
    let p = match pinned_host_profile() {
        Some(pinned) => pinned,
        None => stored_or_measured(on_draw)?,
    };
    HOST_DISPATCH_COST_NS.store(p.dispatch_cost_ns, Ordering::Relaxed);
    HOST_JEC_WAKE_THRESHOLD_NS.store(p.jec_wake_threshold_ns, Ordering::Relaxed);
    // Last, and Release: this is the one the reader tests, so it is
    // what makes the other two visible.
    HOST_COLLAPSE_THRESHOLD_NS.store(p.collapse_threshold_ns, Ordering::Release);
    Some(p)
}

/// The host's profile from the persisted table when one is there and
/// was measured on a quiet host, otherwise a fresh measurement, which
/// is published for the next process to read.
///
/// Every path that cannot get to the table still returns a profile,
/// because measuring is what the caller would have done with no table
/// at all. What it does not do is stay quiet about why: a table that is
/// unreadable and a host that has never been measured produce the same
/// numbers, and only the diagnostic tells them apart.
///
/// A stored record whose samples spread like a loaded host is passed
/// over and measured again. Persisting a measurement taken under load
/// would give every later process on the machine that load's numbers.
///
/// `None` when `on_draw` declines a draw, which then measures nothing.
#[cfg(feature = "persisted-calibration")]
fn stored_or_measured(
    on_draw: impl FnOnce(HostDispatchProfile) -> bool,
) -> Option<HostDispatchProfile> {
    use crate::sched::calibration_store::{
        CalibrationStore, CpuCalibration, HostStamp, StoreError, calibration_dir,
    };
    let Some(dir) = calibration_dir() else {
        // No cache location on this platform; nothing to report.
        if !on_draw(UNMEASURED_PROFILE) {
            return None;
        }
        return Some(draw_host_dispatch().profile);
    };
    let stamp = HostStamp::detect();
    let store = match CalibrationStore::open_or_create(&dir, &stamp) {
        Ok(s) => s,
        Err(e) => {
            notice!(
                "flynnel: the calibration table under {} is unusable ({e:?}); \
                 this process measures its own dispatch profile",
                dir.display()
            );
            if !on_draw(UNMEASURED_PROFILE) {
                return None;
            }
            return Some(draw_host_dispatch().profile);
        }
    };
    let stored = store.read();
    if let Some((cpu, _accel)) = &stored
        && stored_record_serves(cpu, configured_max_age_s(), now_unix_s())
    {
        // A read and a measurement produce the same three numbers and
        // nothing else distinguished them, so a stale record looked
        // exactly like a host that calibrates consistently. Said under
        // the same variable that reports a draw, because the question
        // a reader has is which of the two happened.
        if std::env::var_os("FLYNNEL_OCCUPANCY").is_some() {
            let age_s = now_unix_s().saturating_sub(cpu.measured_unix_s);
            let lasts = match configured_max_age_s() {
                Some(bound) if bound > 0 => format!("serves until it is {bound} s old"),
                _ => "serves until the layout version changes".to_string(),
            };
            notice!(
                "flynnel: host profile {},{},{} READ from the stored record, not \
                 measured; it was drawn {age_s} s ago at {} per mille occupancy with \
                 spread {} per mille and {lasts}",
                cpu.dispatch_cost_ns,
                cpu.collapse_threshold_ns,
                cpu.jec_wake_threshold_ns,
                cpu.occupancy().map_or_else(|| "an unrecorded".to_string(), |o| o.to_string()),
                cpu.spread_per_mille,
            );
        }
        return Some(HostDispatchProfile {
            dispatch_cost_ns: cpu.dispatch_cost_ns,
            collapse_threshold_ns: cpu.collapse_threshold_ns,
            jec_wake_threshold_ns: cpu.jec_wake_threshold_ns,
        });
    }
    // While this draw runs, dispatches route on the record it may replace.
    let draws_here = on_draw(match &stored {
        Some((cpu, _accel)) if cpu.samples > 0 => HostDispatchProfile {
            dispatch_cost_ns: cpu.dispatch_cost_ns,
            collapse_threshold_ns: cpu.collapse_threshold_ns,
            jec_wake_threshold_ns: cpu.jec_wake_threshold_ns,
        },
        _ => UNMEASURED_PROFILE,
    });
    if !draws_here {
        return None;
    }
    // Occupancy is reported beside the draw and gates nothing: what
    // figure marks a contended measurement is not known, and a threshold
    // picked ahead of the distribution describes whoever picked it. It is
    // sampled once, on the thread that measured, and both reported and
    // stored, so the figure a reader sees in the note is the one the
    // record has.
    let Draw { profile, spread, occupancy: drawn_at, publishable } = draw_host_dispatch();
    if std::env::var_os("FLYNNEL_OCCUPANCY").is_some() {
        // An unmeasured interval is reported as unmeasured. Printing a
        // number for it would tell a reader the calibration ran on a
        // quiet host when what happened is that nobody looked.
        // The three figures are printed in the form
        // FLYNNEL_HOST_PROFILE_NS takes, so a draw taken under known
        // conditions can be pinned into a later process and compared
        // against another draw. Without this the occupancy beside a
        // draw is readable and the draw itself is not, so two draws
        // cannot be told apart by anything except the line that says
        // what they ran under.
        notice!(
            "flynnel: host profile {},{},{}",
            profile.dispatch_cost_ns,
            profile.collapse_threshold_ns,
            profile.jec_wake_threshold_ns,
        );
        match drawn_at {
            Some(share) => notice!(
                "flynnel: host calibration ran at {share} per mille occupancy, \
                 spread {spread} per mille",
            ),
            None => notice!(
                "flynnel: host calibration measured no occupancy on this platform, \
                 spread {spread} per mille",
            ),
        }
    }
    if !publishable {
        notice!(
            "flynnel: this draw was taken on a pool worker, whose joins time its own inline \
             pass rather than a dispatch, so it routes this process and is not stored"
        );
        return Some(profile);
    }
    match store.try_acquire_writer() {
        Ok(writer) => {
            writer.beat();
            let outcome = writer.publish_if_better(
                &CpuCalibration::new(
                    profile.dispatch_cost_ns,
                    profile.collapse_threshold_ns,
                    profile.jec_wake_threshold_ns,
                    spread,
                    SAMPLES as u32,
                    drawn_at,
                )
                .with_gating(crate::sched::k_gating::KGating::Auto.resolved()),
            );
            // This process still runs on what it measured; only the
            // table keeps the older record. Said rather than passed
            // over, because a measurement that was taken and then
            // discarded is not the same event as one that was stored,
            // and the two are indistinguishable from the outside.
            use crate::sched::calibration_store::PublishOutcome;
            match outcome {
                PublishOutcome::KeptIncumbent { incumbent, offered, confirmations } => {
                    notice!(
                        "flynnel: this host's stored calibration dispatches in {incumbent} \
                         ns and this one in {offered}; the cheaper record is kept and this \
                         process uses what it measured. It has {confirmations} \
                         agreeing draw(s){}",
                        if confirmations == 0 {
                            ", so it stays provisional; it was drawn with at least as much \
                             core time, and this draw is kept beside it, so a later start \
                             that agrees with this draw replaces it"
                        } else {
                            " and serves the next start"
                        }
                    );
                }
                PublishOutcome::Reproduced { displaced, kept, confirmations } => notice!(
                    "flynnel: this draw agreed with the one this host's stored calibration \
                     last refused, so that pair replaces the record of {displaced} ns, which \
                     nothing had agreed with; {kept} ns is stored with {confirmations} \
                     agreeing draw(s) and serves the next start"
                ),
                PublishOutcome::Published { confirmations: 0 } => notice!(
                    "flynnel: this draw is stored and provisional; nothing has agreed \
                     with it yet, so the next start measures again and the two are \
                     compared"
                ),
                PublishOutcome::Published { confirmations } => notice!(
                    "flynnel: this draw is stored with {confirmations} agreeing draw(s) \
                     and serves the next start"
                ),
            }
        }
        // Another process on this host is measuring the same table. Its
        // record serves the next start; this process keeps the profile
        // it measured. Expected under a parallel test run, so it is not
        // worth a note.
        Err(StoreError::WriterActive) => {}
        Err(e) => notice!(
            "flynnel: measured this host but could not publish it ({e:?}); \
             the next process measures again"
        ),
    }
    Some(profile)
}

/// Whether a stored record is returned to the caller, or the host is
/// measured again.
///
/// The check alone, separate from the environment and the clock that
/// feed it, so it can be exercised with any record at any age. What matters
/// about it cannot be tested otherwise: a record this returns true for
/// is returned to the caller before the branch that would offer one to
/// `WriterGuard::publish_if_better`, so that guard's comparison never
/// sees a record in this state.
///
/// `max_age_s` of `None` is no age bound: a record that passes its
/// trust check is used until the layout version changes. The shipped
/// bound is [`DEFAULT_CALIBRATION_MAX_AGE_S`], which
/// `configured_max_age_s` returns unless `FLYNNEL_CALIBRATION_MAX_AGE_S`
/// says otherwise. A bound of zero is also read as no bound, since
/// re-measuring at every start is what the store exists to avoid and is
/// not something a caller requests by typing a number.
///
/// A record stamped in the future is a clock that moved rather than a
/// fresh draw, so saturating leaves it aged zero and it is used.
#[cfg(feature = "persisted-calibration")]
fn stored_record_serves(
    cpu: &crate::sched::calibration_store::CpuCalibration,
    max_age_s: Option<u64>,
    now_s: u64,
) -> bool {
    if !crate::sched::levers::serve_policy().admits(cpu) {
        return false;
    }
    match max_age_s {
        None | Some(0) => true,
        Some(max) => now_s.saturating_sub(cpu.measured_unix_s) <= max,
    }
}

/// How long a stored calibration serves before a fresh draw is taken.
///
/// One day. A record that clears the trust check is otherwise permanent
/// for its stamp, and that check passes more readily for a draw taken
/// under load, whose samples agree because they were all slowed
/// together. This bound is what limits how long such a draw can route.
///
/// The cost is one calibration sweep per process start whose record has
/// aged out, so a day is short enough to cap the exposure and long
/// enough that repeated starts read the stored record.
#[cfg(feature = "persisted-calibration")]
pub const DEFAULT_CALIBRATION_MAX_AGE_S: u64 = 86_400;

/// The age bound: `FLYNNEL_CALIBRATION_MAX_AGE_S` when it parses,
/// otherwise [`DEFAULT_CALIBRATION_MAX_AGE_S`]. Zero means no bound, and
/// a record is then used until [`crate::sched::calibration_store::LAYOUT_VERSION`]
/// rises.
///
/// Every way of failing to read it says which one happened and falls
/// back to the default rather than to no bound, so a mistyped value
/// costs at most one extra sweep a day instead of restoring the
/// permanence the bound exists to end.
#[cfg(feature = "persisted-calibration")]
fn configured_max_age_s() -> Option<u64> {
    let Some(raw) = std::env::var_os("FLYNNEL_CALIBRATION_MAX_AGE_S") else {
        return Some(DEFAULT_CALIBRATION_MAX_AGE_S);
    };
    let Some(text) = raw.to_str() else {
        notice!(
            "flynnel: FLYNNEL_CALIBRATION_MAX_AGE_S is not valid UTF-8; using the \
             default of {DEFAULT_CALIBRATION_MAX_AGE_S}s"
        );
        return Some(DEFAULT_CALIBRATION_MAX_AGE_S);
    };
    match text.trim().parse::<u64>() {
        Ok(v) => Some(v),
        Err(e) => {
            notice!(
                "flynnel: FLYNNEL_CALIBRATION_MAX_AGE_S wants a whole number of \
                 seconds and got {text:?} ({e}); using the default of \
                 {DEFAULT_CALIBRATION_MAX_AGE_S}s"
            );
            Some(DEFAULT_CALIBRATION_MAX_AGE_S)
        }
    }
}

/// Seconds since the epoch, or zero where the clock reads before it.
///
/// Zero ages every record to nothing, so a host whose clock is that
/// wrong keeps serving what it has rather than re-measuring at every
/// start off a figure that cannot be trusted.
#[cfg(feature = "persisted-calibration")]
fn now_unix_s() -> u64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs(),
        Err(e) => {
            notice!(
                "flynnel: this host's clock reads before the epoch ({e}), so a stored \
                 calibration's age cannot be measured and the record is used as it is"
            );
            0
        }
    }
}

/// The measured profile, with nothing persisted; `None` when `on_draw`
/// declines the draw.
#[cfg(not(feature = "persisted-calibration"))]
fn stored_or_measured(
    on_draw: impl FnOnce(HostDispatchProfile) -> bool,
) -> Option<HostDispatchProfile> {
    if !on_draw(UNMEASURED_PROFILE) {
        return None;
    }
    Some(draw_host_dispatch().profile)
}

/// One draw of this host's dispatch profile.
#[cfg_attr(
    not(feature = "persisted-calibration"),
    expect(dead_code, reason = "only the persisted path stores a draw, so only it reads these")
)]
struct Draw {
    profile: HostDispatchProfile,
    /// The spread of the samples behind it, in parts per thousand.
    spread: u32,
    /// The share of a core the measuring thread got while it drew, in
    /// parts per thousand, or `None` where the platform has no thread
    /// clock.
    occupancy: Option<u32>,
    /// Whether it timed an outside caller's dispatch, and so may be
    /// stored for other processes to read.
    publishable: bool,
}

/// Draw the profile as an outside caller's dispatch sees it, whichever
/// thread calls it.
///
/// On a pool worker the draw's joins would be the worker's own. It
/// pushes the right half to its own deque, runs the one-item left half
/// and pops the right half back before a parked peer can take it, so the
/// median times an inline pass: 100 ns on a 24-thread Windows host and
/// 170 to 181 ns on Ubuntu 24.04 in a 16-processor virtual machine on a
/// Ryzen 7 5700G, where an outside caller's
/// draw reads 1300 to 4800 and 1300 to 2200. So a worker passes the draw
/// to a thread outside the pool and runs pool jobs until it ends. That
/// is also what keeps a pool of one worker from waiting on itself: the
/// draw's dispatches land in queues this worker's search covers, its
/// own mailbox and the held outside-caller slots among them.
///
/// A worker that cannot start the thread draws on itself and reports it,
/// and that draw routes its own process but is not stored.
fn draw_host_dispatch() -> Draw {
    use std::sync::atomic::{AtomicBool, Ordering};
    let _cold = crate::sched::call_site::ColdEvent::begin();
    let ctx_ptr = crate::sched::arena_local::current_worker_ctx();
    if ctx_ptr.is_null() {
        return draw_on_this_thread(true);
    }
    // SAFETY: worker_loop set this pointer on this thread, and it stays
    // valid until worker_loop returns, which it cannot do while this
    // frame is on the worker's stack.
    let ctx = unsafe { &*ctx_ptr };
    let ended = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let spawned = std::thread::Builder::new()
            .name("flynnel-calibration".to_string())
            .spawn_scoped(scope, || {
                let _ended = SetOnDrop(&ended);
                draw_on_this_thread(true)
            });
        let helper = match spawned {
            Ok(helper) => helper,
            Err(e) => {
                notice!(
                    "flynnel: could not start a thread to calibrate outside the pool ({e}); \
                     this worker draws on itself, so its dispatch cost times its own inline \
                     pass, and the draw is not stored"
                );
                return draw_on_this_thread(false);
            }
        };
        // The same wait an outside caller of the profile takes while
        // another thread calibrates, spinning first and yielding after,
        // with the pool's work run in between.
        let mut idle_rounds = 0u32;
        while !ended.load(Ordering::Acquire) {
            match ctx.find_work() {
                Some(job) => {
                    // SAFETY: find_work returns each JobRef once, and
                    // this executes it exactly once.
                    unsafe { job.execute() };
                    idle_rounds = 0;
                }
                None if idle_rounds < 1_000 => {
                    idle_rounds += 1;
                    std::hint::spin_loop();
                }
                None => std::thread::yield_now(),
            }
        }
        match helper.join() {
            Ok(draw) => draw,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

/// Measure on the calling thread, with that thread's occupancy.
fn draw_on_this_thread(publishable: bool) -> Draw {
    let window = crate::sched::occupancy::OccupancyWindow::start();
    let (profile, spread) = measure_host_dispatch();
    Draw { profile, spread, occupancy: window.sample().per_mille(), publishable }
}

/// Sets its flag when dropped, which includes a panic unwinding past it.
struct SetOnDrop<'a>(&'a std::sync::atomic::AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// Place the crossover between the last two timed counts.
///
/// `prev` is the previous count's `first` time and the gap that count
/// showed; `a` and `diff` are the same for the count where the gap
/// got to zero. The crossover falls between them in proportion to how
/// much of the gap each closed.
///
/// Both orderings are required before interpolating, and neither is
/// incidental. `d_prev > diff` says the gap actually narrowed. `a >
/// a_prev` says the larger count cost more, which is what puts the
/// crossover between the two - a contended host can time the larger
/// count faster, and `a - a_prev` is over u64: it panics in debug and
/// wraps in release, where the wrapped span produces a threshold that
/// then governs every dispatch on that host. A pair that fails either
/// test has no crossover to place, so the measurement is reported
/// unchanged.
fn interpolate_crossover(prev: Option<(u64, i64)>, a: u64, diff: i64) -> u64 {
    match prev {
        Some((a_prev, d_prev)) if d_prev > diff && a > a_prev => {
            let span = (a - a_prev) as f64;
            let frac = d_prev as f64 / (d_prev - diff) as f64;
            a_prev + (span * frac) as u64
        }
        _ => a,
    }
}

/// [`calibrate_host_dispatch`], returning the collapse threshold.
pub fn calibrate_inline_collapse_threshold() -> u64 {
    calibrate_host_dispatch().collapse_threshold_ns
}

/// The profile pinned by `FLYNNEL_HOST_PROFILE_NS`, or `None` when
/// the variable is unset and the host is to be measured.
///
/// Reading a pinned profile skips the calibration entirely, so a
/// caller comparing this scheduler against one that never measures
/// its dispatch cost can make that cost equal on both sides. Without
/// it the two differ in whether they adapt as well as in how they
/// schedule, and the ratio mixes the two.
fn pinned_host_profile() -> Option<HostDispatchProfile> {
    let raw = std::env::var_os("FLYNNEL_HOST_PROFILE_NS")?;
    match raw.to_str() {
        Some(text) => parse_pinned_profile(text),
        None => {
            notice!(
                "flynnel: FLYNNEL_HOST_PROFILE_NS is not valid UTF-8; measuring this host instead"
            );
            None
        }
    }
}

/// `dispatch,collapse,wake` in nanoseconds, all three required.
///
/// All three because pinning some and measuring the rest yields a
/// profile that is neither pinned nor measured, which defeats the
/// comparison the pin exists to make. Zero is refused because the
/// installed collapse threshold doubles as the "not yet calibrated"
/// marker. A value that does not parse is reported and the caller
/// measures the host, so a mistyped pin is loud rather than silently
/// honored as something else.
fn parse_pinned_profile(text: &str) -> Option<HostDispatchProfile> {
    let mut fields = text.split(',');
    let mut take = |what: &str| -> Option<u64> {
        let Some(field) = fields.next() else {
            notice!(
                "flynnel: FLYNNEL_HOST_PROFILE_NS wants dispatch,collapse,wake in ns; the {what} field is missing, so measuring this host instead"
            );
            return None;
        };
        match field.trim().parse::<u64>() {
            Ok(0) => {
                notice!(
                    "flynnel: FLYNNEL_HOST_PROFILE_NS {what} is zero, which marks an uncalibrated profile; measuring this host instead"
                );
                None
            }
            Ok(ns) => Some(ns),
            Err(e) => {
                notice!(
                    "flynnel: FLYNNEL_HOST_PROFILE_NS {what} field {field:?} is not a nanosecond count ({e}); measuring this host instead"
                );
                None
            }
        }
    };
    let dispatch_cost_ns = take("dispatch")?;
    let collapse_threshold_ns = take("collapse")?;
    let jec_wake_threshold_ns = take("wake")?;
    if fields.next().is_some() {
        notice!(
            "flynnel: FLYNNEL_HOST_PROFILE_NS takes exactly dispatch,collapse,wake; measuring this host instead"
        );
        return None;
    }
    Some(HostDispatchProfile {
        dispatch_cost_ns,
        collapse_threshold_ns,
        jec_wake_threshold_ns,
    })
}

/// Reports a dispatch's occupancy to its call site as the dispatch
/// ends, however it ends.
///
/// It reports and routes nothing. What it is for is the reader: leaf
/// times gathered while the pool was off its cores include the time the
/// machine's other tenants used, and the figure the classifier derives
/// from those times is a variance, which preemption inflates by landing
/// on some leaves and not others. The occupancy says whether that
/// happened; no classifier refuses a window on it and no dispatch is
/// shaped by it.
///
/// A dispatch whose workers never had an on-core count contributes
/// no ticks at all, so the elapsed total stays zero and this reports
/// nothing rather than reporting a dispatch that never left its cores.
struct ReportOccupancy {
    thread_at_start: u64,
    wall_at_start: u64,
    site: crate::sched::call_site::SiteRef,
}

impl ReportOccupancy {
    fn start(site: crate::sched::call_site::SiteRef) -> Self {
        let (thread_at_start, wall_at_start) = site.get().pool_ticks();
        Self { thread_at_start, wall_at_start, site }
    }
}

impl Drop for ReportOccupancy {
    fn drop(&mut self) {
        let (thread, wall) = self.site.get().pool_ticks();
        let elapsed = wall.saturating_sub(self.wall_at_start);
        // No leaves got to the buffered path, so this dispatch says
        // nothing about the pool. Reporting zero would read as total
        // contention rather than as no reading.
        if elapsed == 0 {
            return;
        }
        let on_core = thread.saturating_sub(self.thread_at_start);
        let pct = on_core.saturating_mul(100) / elapsed;
        self.site.get().record_occupancy(pct.min(100) as u32);
    }
}

/// Samples per timed point, and sweeps per crossover.
///
/// A persisted record stores this count beside the spread those
/// samples showed, so a later reader can weigh how much the stored
/// median is worth.
const SAMPLES: usize = 9;

/// The measurements behind [`host_dispatch_profile`]. Dispatch goes
/// through a join bisect of its own with a fixed leaf and plans
/// without an explicit estimate, so nothing here consults the values
/// it produces.
fn measure_host_dispatch() -> (HostDispatchProfile, u32) {
    const LEAF: usize = 256;
    const MAX_ITEMS: usize = 1 << 17;

    /// Samples behind the dispatch cost. Larger than [`SAMPLES`]
    /// because one of these times a single join rather than a sweep
    /// over doubling sizes, so the whole set costs a few milliseconds.
    const DIRECT_SAMPLES: usize = 1024;

    /// The fastest of [`SAMPLES`] timings of `f`.
    ///
    /// The fastest of n samples estimates the left tail, not the
    /// central tendency, and the two sides of a sweep are not equally
    /// noisy: a serial timing repeats to within a percent while a
    /// dispatched one is right-skewed by steal timing and worker wake.
    /// So this reads a dispatch cost below what a dispatch typically
    /// costs, measured on a Ryzen 7 2700 at a dispatched point of 6200
    /// ns whose median over the same nine samples was 9600.
    ///
    /// The bias is accepted because the alternative is worse where it
    /// matters. A median of the same samples tracks the heavy tail
    /// upward, and a high draw raises the collapse threshold and keeps
    /// work on the calling thread that the pool should have had: on
    /// that host a median-estimator calibration drew a 38700 ns
    /// dispatch cost and the light 10k cell fell from 25.8 to 49.4 us
    /// against a 2.76x baseline. Under-estimating dispatch spends some
    /// overhead on work that did not need the pool; over-estimating it
    /// forfeits the parallelism outright.
    ///
    /// `FLYNNEL_PROFILE_SAMPLES=1` writes every sample of each timed
    /// point as a note, so the spread and this bias can be read off
    /// one calibration rather than inferred from repeated runs.
    fn fastest<F: FnMut()>(mut f: F) -> u64 {
        let mut samples = [0u64; SAMPLES];
        for slot in &mut samples {
            let t0 = std::time::Instant::now();
            f();
            *slot = t0.elapsed().as_nanos() as u64;
        }
        samples.sort_unstable();
        if std::env::var_os("FLYNNEL_PROFILE_SAMPLES").is_some() {
            notice!(
                "profile point: min {} median {} max {} samples {samples:?}",
                samples[0],
                samples[SAMPLES / 2],
                samples[SAMPLES - 1]
            );
        }
        samples[0]
    }
    // Eight dependent multiply-rotate steps per item: compute-bound
    // at about eight nanoseconds an item, so the dispatched version
    // scales with cores the way the work callers estimate does. A
    // streaming body would measure the memory system instead, and on
    // a 24-thread host the pool never beat a serial stream below the
    // largest count the sweep times, which would have collapsed
    // compute the pool runs eight times faster.
    fn body(items: &mut [u64]) {
        for x in items.iter_mut() {
            let mut v = *x;
            for _ in 0..8 {
                v = v.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(13);
            }
            *x = v;
        }
        std::hint::black_box(&*items);
    }
    fn dispatched(plan: &JobPlan, items: &mut [u64]) {
        if items.len() <= LEAF {
            body(items);
            return;
        }
        let mid = items.len() >> 1;
        let (lo, hi) = items.split_at_mut(mid);
        join_context(plan, |_| dispatched(plan, lo), |_| dispatched(plan, hi));
    }
    // One sweep: doubling counts from four leaves, timing `first`
    // against `second` at each; the crossover is the `first` time
    // where `second` minus `first` gets to zero, interpolated
    // linearly between the last two counts so the doubling steps do
    // not quantize it to a factor of two. A sweep whose second side
    // never catches up reports the `first` time at the largest count
    // it timed.
    fn sweep<A, B>(v: &mut [u64], mut first: A, mut second: B) -> u64
    where
        A: FnMut(&JobPlan, &mut [u64]),
        B: FnMut(&JobPlan, &mut [u64]),
    {
        let mut n = 4 * LEAF;
        let mut prev: Option<(u64, i64)> = None;
        loop {
            let plan = JobPlan::new(0, n as u32);
            let a = fastest(|| first(&plan, &mut v[..n]));
            let b = fastest(|| second(&plan, &mut v[..n]));
            let diff = b as i64 - a as i64;
            if diff <= 0 {
                return interpolate_crossover(prev, a, diff);
            }
            if n >= v.len() {
                return a;
            }
            prev = Some((a, diff));
            n <<= 1;
        }
    }
    /// The median of [`SAMPLES`] runs of `sweep_once`.
    ///
    /// A crossover is derived from two timings rather than being one,
    /// so the minimum of several runs is whichever run's cancellation
    /// noise happened to fall furthest in one direction. That is biased
    /// low and spreads wider than the median of the same runs. The
    /// timing points inside a sweep keep their own minimum, which is
    /// where suppressing that noise is the right move.
    /// Returns the median beside what the rest of the samples say about
    /// it: the spread is how far apart the extremes fell, and a host
    /// running other work spreads an order wider than an idle one.
    fn median_sweep<F: FnMut() -> u64>(mut sweep_once: F) -> (u64, u32) {
        let mut samples = [0u64; SAMPLES];
        for slot in &mut samples {
            *slot = sweep_once();
        }
        samples.sort_unstable();
        if std::env::var_os("FLYNNEL_PROFILE_SAMPLES").is_some() {
            // Both dispersion figures, so a set of draws taken across
            // known conditions can be compared on either without being
            // re-run. The spread is what the trust check reads today;
            // the IQR is the candidate it would be read against.
            notice!(
                "profile sweep: min {} median {} max {} spread {} iqr {} per mille samples {samples:?}",
                samples[0],
                samples[SAMPLES / 2],
                samples[SAMPLES - 1],
                sample_spread_per_mille(&samples),
                sample_iqr_per_mille(&samples),
            );
        }
        (samples[SAMPLES / 2], sample_spread_per_mille(&samples))
    }
    let mut v: Vec<u64> = (0..MAX_ITEMS as u64).collect();
    // The first dispatches wake a cold pool and fault the buffer in;
    // sixteen are discarded.
    let warm = JobPlan::new(0, (4 * LEAF) as u32);
    for _ in 0..16 {
        dispatched(&warm, &mut v[..4 * LEAF]);
    }
    body(&mut v);
    // The pool's own dispatch cost: one join whose two halves are a
    // single item each, so the time is the dispatch rather than a
    // difference between two larger numbers. Below this much work no
    // dispatch can pay, whatever the sweep read.
    //
    // Observed rather than differenced, and the median rather than the
    // fastest, for the same reason. The sweeps above subtract one
    // timing from another of comparable size, where the fastest of
    // each side suppresses cancellation noise; nothing is subtracted
    // here, so the median estimates the cost a dispatch actually pays.
    // On a Ryzen 7 2700 across ten processes this reads 1900 to 2700
    // ns where the subtraction read 1 to 2300, the 1 being a floor
    // engaging on a difference that had gone to zero.
    let plan_two = JobPlan::new(0, 2);
    let mut samples = [0u64; DIRECT_SAMPLES];
    for slot in &mut samples {
        let (lo, hi) = v[..2].split_at_mut(1);
        let t0 = std::time::Instant::now();
        join_context(&plan_two, |_| body(lo), |_| body(hi));
        *slot = t0.elapsed().as_nanos() as u64;
    }
    samples.sort_unstable();
    let dispatch_cost_ns = samples[DIRECT_SAMPLES / 2].max(1);
    let serial_vs_pool = |v: &mut [u64]| {
        sweep(v, |_, items| body(items), dispatched)
    };
    let (collapse_median, collapse_spread) = median_sweep(|| serial_vs_pool(&mut v));
    let collapse_threshold_ns = collapse_median.max(dispatch_cost_ns);
    // The wake path against polling: the same dispatched body under
    // the two dispatch scopes.
    let polling_vs_wake = |v: &mut [u64]| {
        sweep(
            v,
            |plan, items| {
                let _scope = crate::sched::arena_local::DispatchScope::new_if_change(false);
                dispatched(plan, items);
            },
            |plan, items| {
                let _scope = crate::sched::arena_local::DispatchScope::new_if_change(true);
                dispatched(plan, items);
            },
        )
    };
    let (jec_wake_threshold_ns, wake_spread) = median_sweep(|| polling_vs_wake(&mut v));
    (
        HostDispatchProfile { dispatch_cost_ns, collapse_threshold_ns, jec_wake_threshold_ns },
        collapse_spread.max(wake_spread),
    )
}

/// Spread of a sorted sample set in parts per thousand of its median.
///
/// A calibration keeps the median of its samples; this is what the rest
/// of them say about how far that median can be trusted. An idle host
/// lands in the tens, a host running other work in the hundreds.
pub fn sample_spread_per_mille(sorted: &[u64]) -> u32 {
    if sorted.len() < 2 {
        return 0;
    }
    let median = sorted[sorted.len() / 2].max(1);
    let span = sorted[sorted.len() - 1].saturating_sub(sorted[0]);
    (span.saturating_mul(1000) / median).min(u32::MAX as u64) as u32
}

/// Interquartile range of a sorted sample set, in parts per thousand of
/// its median.
///
/// Reported beside [`sample_spread_per_mille`] because the two describe
/// different things and the difference determines whether a record is
/// usable. The full range is defined by the extremes, so a single
/// scheduling hiccup in nine samples sets it; the median a calibration
/// keeps is chosen precisely because it survives that sample. Judging
/// the one by the other refuses records whose medians are reproducible.
///
/// Measured on a 99.9-percent idle virtual machine on a Ryzen 7 5700G:
/// five independent draws agreed
/// on their medians to within 8 percent while each reported a range of
/// 160 to 272 percent. Those cannot both describe the same dispersion.
///
/// This does not solve that, and neither can any figure taken over one
/// draw's samples. Across three load levels on two hosts it inverts
/// exactly as the range does: under saturation every sample is slowed
/// by about the same factor, so the samples agree with each other
/// while the medians independent draws produce scatter by thousands of
/// parts per thousand. On that virtual machine this read 128 quiet against 86
/// saturated while the medians went 83 to 432,299. The property a
/// bound wants is whether the median reproduces, and that is a
/// statement about two draws rather than about nine samples.
///
/// Reported beside the range because the two together are what show
/// the inversion belongs to within-draw dispersion rather than to the
/// range in particular. Nothing gates on either.
pub fn sample_iqr_per_mille(sorted: &[u64]) -> u32 {
    if sorted.len() < 4 {
        return 0;
    }
    let median = sorted[sorted.len() / 2].max(1);
    // Nearest-rank quartiles. Exact interpolation would be a choice
    // about a nine-sample set that the bound derivation should make, not
    // this function.
    let q1 = sorted[sorted.len() / 4];
    let q3 = sorted[(sorted.len() * 3) / 4];
    (q3.saturating_sub(q1).saturating_mul(1000) / median).min(u32::MAX as u64) as u32
}

/// True when the caller capped this dispatch to a single worker, which
/// [`JobPlan::with_workers`] documents as serial execution on the
/// calling thread. Read from the plan alone, so a capped call touches
/// neither the pool nor the host profile, at every data-parallel entry.
#[inline]
fn capped_to_caller(plan: &JobPlan) -> bool {
    plan.capped_to_caller()
}

/// True when this dispatch runs its body on the calling thread: the
/// caller capped it to a single worker, or the caller's own estimate
/// puts the total under the collapse threshold.
#[inline]
fn runs_on_caller(plan: &JobPlan, n: usize) -> bool {
    capped_to_caller(plan) || collapses_inline(plan, n)
}

/// True when the caller's explicit estimate puts `n` items under
/// [`inline_collapse_threshold_ns`], and this site has not already
/// run a collapsed body slower than that threshold.
///
/// An estimate low enough to admit work that then overruns costs the
/// difference between running inline and running on the pool, which
/// is unbounded in the size of the underestimate. So after one overrun
/// the site's calls [check the stated time](checks_the_stated_time) for the
/// rest of the process.
#[inline]
pub(crate) fn collapses_inline(plan: &JobPlan, n: usize) -> bool {
    states_a_short_call(plan, n) && !stated_time_failed(plan)
}

/// Whether the calling thread measures the first items of a call of `n` items
/// that is short by its stated time, as it does without a stated time. This
/// is the case at a site where a body has overrun. The overrun can come from
/// a wrong estimate, and then the pool gets the items after the first ones.
/// It can also come from an interruption, and then the call runs on the
/// calling thread.
fn checks_the_stated_time(plan: &JobPlan, n: usize) -> bool {
    n >= 2 && states_a_short_call(plan, n) && stated_time_failed(plan)
}

/// Whether `n` items take less than [`inline_collapse_threshold_ns`] by the
/// caller's explicit estimate.
#[inline]
fn states_a_short_call(plan: &JobPlan, n: usize) -> bool {
    plan.estimated_per_item_ns_explicit
        && plan.effective_ns_per_elem().is_some_and(|per| {
            (per as u64).saturating_mul(n as u64) < routing_dispatch_profile().collapse_threshold_ns
        })
}

/// Whether a collapsed body has overrun at the site of `plan`.
#[inline]
fn stated_time_failed(plan: &JobPlan) -> bool {
    plan.site.is_some_and(|site| site.get().collapse_overran())
}

/// Run `body` on the calling thread and record it as a leaf.
///
/// Called only where [`runs_on_caller`] returned true, so a call the
/// worker cap did not put here is one the caller's estimate admitted,
/// and a body of that kind which outruns the collapse threshold latches
/// the site against its estimate. A body the cap put here says nothing
/// about the estimate, so it leaves the latch alone and never reads the
/// host profile, whose first read measures by dispatching into the pool.
#[inline]
fn run_on_caller<R>(plan: &JobPlan, items: usize, body: impl FnOnce() -> R) -> R {
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafStart, 0);
    let t0 = read_tsc();
    let out = body();
    let ticks = ticks_since(t0);
    crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafEnd, 0);
    first_items::record(plan.site, ticks, items);
    if !capped_to_caller(plan)
        && let Some(site) = plan.site
    {
        let (ns, _) = LocalLeafBuffer::as_nanos(ticks, 0);
        site.get().note_collapsed_body(ns, routing_dispatch_profile().collapse_threshold_ns);
    }
    out
}

/// Apply `op` to every element of `items` in parallel by
/// recursively bisecting the slice. Each leaf chunk is processed
/// serially by `op`, which is the right granule for SIMD loops.
///
/// The leaf count is derived per dispatch and this entry does not
/// expose it. Which mechanism derives it depends on what the plan
/// contains.
///
/// With an authoritative per-item estimate the recursion seeds
/// `2^adaptive_seed_depth` leaves, where the target is
/// `max(workers, items * per_item_ns / TARGET_LEAF_WORK_NS)` capped
/// at `items.len()`, rounded up to a power of two, and floored at
/// `workers` rounded the same way. Past that seed
/// `bisect_lazy_steal_driven` splits further only on observed steal
/// pressure, down to the recursion floor. A factor the caller set with
/// `with_oversubscription_log2` shifts that depth; one from a profile
/// or a measured class does not.
///
/// Without one, the calling thread runs and measures the first items of
/// most calls. It runs the whole call when the other threads would take
/// less work off it than [`HostDispatchProfile::collapse_threshold_ns`],
/// and while it has been faster than the pool at this source line. A call
/// of at least 256 items goes to the pool at once when the earlier calls
/// from the line show that the other threads take twice that threshold off
/// the calling thread.
///
/// What the calling thread leaves runs under a split budget of
/// `workers * effective_leaves_per_worker()`, halved per level and
/// replenished to the full budget when a subtree is stolen. That multiplier belongs to the split observer, which
/// retunes it from the pool's steal rate within `[1, 8]` unless the
/// caller pinned one with `with_oversubscription_log2`, so the budget
/// is a figure this process has at that moment rather than a
/// constant. A pinned [`crate::sched::plan::BisectVariant`] takes the
/// same budget shape with a multiplier of one.
///
/// That variant is not pinned only by a caller. On a host whose vendor
/// resolves to [`crate::sched::adaptive_variant_routing::VariantRouting::ComputeBatchAdaptive`],
/// which is the CPUID default on AMD, a plan with
/// [`crate::dispatch_profile::DispatchProfile::PortBound`] is given one
/// at construction, set by the item count on either side of
/// [`crate::sched::adaptive_variant_routing::COMPUTE_BATCH_LARGE_N`].
/// Every other profile is left on the seed-depth route.
///
/// So on such a host PortBound takes a different bisect from the other
/// profiles, and a caller comparing profiles is comparing routes as
/// well. PortBound is also what an unclassified site collapses to, so
/// this is the common case rather than a corner of it.
///
/// So no route has a fixed ceiling of the form
/// `worker_count() * k`. The bound that applies on all of them is
/// `items.len() / floor`.
///
/// A caller cannot request a leaf count from these entries.
/// [`for_each_chunk_min_leaf`] sets the floor, which bounds the count
/// from above through that quotient rather than setting it.
///
/// `op` must be `Sync` because the same closure body is invoked
/// in parallel from multiple workers (each on its own chunk).
#[track_caller]
pub fn for_each_chunk<T, F>(plan: &JobPlan, items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    for_each_chunk_min_leaf(plan, items, MIN_LEAF_ITEMS, op)
}

/// Same as [`for_each_chunk`] but the recursion floor is
/// caller-supplied.
///
/// The floor is a ceiling on the leaf size `adaptive_min_leaf` may
/// return, so a smaller value lets the seed depth and steal pressure
/// set the count instead of the floor setting it. Heavy
/// per-element ops pass 1 and get a leaf per item, where the default
/// [`MIN_LEAF_ITEMS`] bounds the count at `n / MIN_LEAF_ITEMS` and
/// runs a small batch serially.
///
/// Passing a floor does not request a leaf count. It sets the point
/// the recursion stops, and the count that results depends on the
/// per-item estimate and on how much the pool steals.
///
/// `min_leaf` is the largest value that the floor can have here:
/// `adaptive_min_leaf` returns a size at or below it. In
/// [`for_each_chunk_indexed_min_leaf`] and
/// [`for_each_chunk_triple_min_leaf`] it is the floor itself, so
/// `items.len() / min_leaf` limits the number of leaves there.
#[track_caller]
pub fn for_each_chunk_min_leaf<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    min_leaf: usize,
    op: F,
)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    let n = items.len();
    crate::sched::trace::emit(
        crate::sched::trace::TraceEvent::DispatchEnter,
        n as u32,
    );
    let _trace_exit_guard = scopeguard_dispatch_exit(n);
    if n == 0 {
        return;
    }
    // Per-call-site identity from the caller's source location
    // (track_caller chain). An outer entry's attachment (or a
    // caller's explicit with_site) wins.
    let located = plan.with_site_if_none(crate::sched::call_site::caller_site());
    let (plan_owned, routing_arm) = located.apply_site_class_measured();
    let _routing = RecordRoutingArm::start(plan_owned.site, routing_arm);
    let plan = &plan_owned;
    // Declared before the flush guard so it drops after it: the pool
    // totals it differences are published by that flush, and a
    // dispatch's last batch of leaves is in it.
    let _occupancy = plan.site.map(ReportOccupancy::start);
    let _flush_on_exit = FlushLeafStatsOnExit;
    // Wake path against polling: at small total work the sleep
    // counter's CAS and condvar wake cost more than they save, and
    // workers find pushed work by spinning (`ROUNDS_UNTIL_SLEEPING`
    // keeps them spinning across typical inter-dispatch gaps); at
    // large total work the wake cascade wins. The switch point is
    // this host's measured crossover of the two.
    let estimated_total_ns: u64 = plan
        .effective_ns_per_elem()
        .map(|ns| (ns as u64).saturating_mul(n as u64))
        // Unknown cost: assume large workload, take JEC path
        // (safe default - JEC is correct for any size, just
        // higher overhead on small).
        .unwrap_or(u64::MAX);
    let use_jec_wake = estimated_total_ns >= routing_dispatch_profile().jec_wake_threshold_ns;
    let _jec_scope = crate::sched::arena_local::DispatchScope::new_if_change(use_jec_wake);
    run_here_or_on_a_worker(plan, || run_chunk_leaves(plan, items, min_leaf, &op));
}

/// Runs `op` over `items` for [`for_each_chunk_min_leaf`], on this thread
/// alone or on the pool too. `plan` has its site attached.
fn run_chunk_leaves<T, F>(plan: &JobPlan, items: &mut [T], min_leaf: usize, op: &F)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    let n = items.len();
    // Inline-collapse fast path: when the caller has supplied an
    // authoritative per-item cost (via with_estimated_per_item_ns or
    // with_cost_ns_per_elem) and total work is under this host's
    // measured collapse threshold, skip the pool entirely.
    //
    // Gating on plan.estimated_per_item_ns_explicit (not just
    // effective_ns_per_elem) is critical: JobPlan::new auto-populates
    // estimated_per_item_ns with the classifier default 12 / 50 /
    // 600 ns. For N=4 BigFloat-heavy items the classifier default
    // (12 * 4 = 48 ns, below the measured collapse threshold) would
    // falsely trigger inline-collapse
    // even though each item is 10ms of real compute. Such a call
    // measures its first items below instead.
    if runs_on_caller(plan, n) {
        run_on_caller(plan, items.len(), || op(items));
        return;
    }

    let workers = plan.effective_workers(global_local_arena().total_workers());

    // The recursion floor. A fine-grain op at around 10ns an element
    // wants a floor in the hundreds, because per-leaf dispatch
    // dominates below that; heavy per-element work wants a floor of
    // one, since four items at 10ms each saturate four cores as four
    // leaves where a 256-item floor runs them on the calling thread.
    //
    // With an authoritative per-item estimate `adaptive_min_leaf`
    // sizes a leaf to contain about one dispatch's worth of work,
    // the routed dispatch cost over `per_item_ns`, floored at one item;
    // without one it takes the floor passed in here. Either way the
    // result is capped at that floor, so a caller passing 1 gets 1.
    //
    // The numerator is measured once per process, so the floor is a
    // figure this process measured rather than a constant of the machine.
    let effective_min_leaf = adaptive_min_leaf(plan, min_leaf.max(1));

    // `FLYNNEL_SEED_DEPTH` reports the floor beside the seeded leaf
    // count that `adaptive_seed_depth` prints. They are two separate
    // settings, and without this line a floor that moves with a
    // per-process measurement would change the fan-out while every
    // printed figure stays still.
    //
    // Reads nothing that would start the calibration: a print that
    // measured the host would change what it reports on.
    //
    // One line per distinct shape, keyed on what the floor depends on,
    // so a sweep prints once per size rather than once per dispatch.
    if seed_depth_reporting() {
        static LAST_FLOOR_SHAPE: core::sync::atomic::AtomicU64 =
            core::sync::atomic::AtomicU64::new(u64::MAX);
        let ns = plan.estimated_per_item_ns.unwrap_or(0);
        let key = ((n as u64) << 32)
            ^ ((ns as u64) << 8)
            ^ effective_min_leaf as u64;
        if LAST_FLOOR_SHAPE.swap(key, core::sync::atomic::Ordering::Relaxed) != key {
            notice!(
                "leaf floor: items {n} per_item_ns {:?} explicit {} \
                 use_smt {} caller_floor {} effective_floor {effective_min_leaf}",
                plan.estimated_per_item_ns,
                plan.estimated_per_item_ns_explicit,
                plan.use_smt,
                min_leaf.max(1)
            );
        }
    }

    // A call without a stated time starts on the calling thread. The measured
    // time sets the least leaf of what it leaves, and in the plan it lets
    // `pick_tier` send a few long items to the pool. Few items run under the
    // split observer's budget, and many as a call that was not measured.
    let (mut plan, mut items, mut effective_min_leaf) = (*plan, items, effective_min_leaf);
    let _part;
    if !measures_first(&plan, n, workers, effective_min_leaf) {
        _part = whole_call(&plan, n, workers);
    } else {
        let at_once = !checks_the_stated_time(&plan, n);
        let call = Call { site: plan.site, n, unit: 1, workers, surely: false, at_once };
        let start = run_first_items(call, &mut |part| {
            op(&mut items[part]);
            true
        });
        match start {
            Start::Done => return,
            Start::Whole { part } => {
                _part = part;
                let by_time = LeafSize::of_a_whole_call(n, workers).items(&plan);
                effective_min_leaf = by_time.min(min_leaf.max(1));
            }
            Start::Rest { from, item_ns, part } => {
                _part = part;
                items = &mut items[from..];
                let timed = plan_of_rest(&plan, items.len(), item_ns);
                let size = LeafSize::of_rest(&plan, items.len(), 1, item_ns, workers);
                effective_min_leaf = size.items(&timed);
                if !keeps_its_plan(&plan, n, workers, item_ns) {
                    plan = timed;
                }
            }
        }
        if has_few_items(n, workers) {
            let budget = workers.saturating_mul(plan.effective_leaves_per_worker()).max(1);
            bisect(&plan, items, op, budget, budget, false, effective_min_leaf);
            return;
        }
    }
    let plan = &plan;

    // Default path: continuation-steal-lazy bisect. First level
    // always splits to seed initial fanout (workers eager leaves);
    // subsequent levels run serially inline unless the per-deque
    // steal counter on the dispatching worker has incremented since
    // the last check. Wins +12.7% Xeon Heavy/10k, +10.4% Xeon
    // Compute/100k, +5.1% Zen3 Compute/100k, never regresses across
    // the 12-cell (host x workload x size) bench matrix.
    if plan.bisect_variant.is_none() {
        let seed_depth = adaptive_seed_depth(plan, items.len(), workers);
        bisect_lazy_steal_driven(plan, items, op, seed_depth, 0, effective_min_leaf);
        return;
    }

    // The two pinned BisectVariants drive an alternative
    // (leaves_per_worker, use_rayon_replenish) resolution into the
    // baseline bisect / bisect_rayon_style helpers. Routed
    // automatically by `adaptive_variant_routing` on AMD Compute;
    // callers can also pin per-plan via `with_bisect_variant`.
    let (leaves_per_worker, use_rayon_replenish) = match plan.bisect_variant {
        // ProducerMaxLenWorkers: upfront leaves exactly match rayon's
        // LengthSplitter default initial count = workers * 1. Wins
        // +19.6% on Zen3 Compute/100k.
        Some(crate::sched::plan::BisectVariant::ProducerMaxLenWorkers) => {
            (1usize, false)
        }
        // RayonStyleReplenish: start with one leaf per worker; on
        // each observed steal, replenish to max(workers, splits/2)
        // instead of the upfront budget. Wins +37.6% on Zen3
        // Compute/10k.
        Some(crate::sched::plan::BisectVariant::RayonStyleReplenish) => {
            (1usize, true)
        }
        // None is handled by the lazy-steal early-return above.
        None => unreachable!("None branch handled above"),
    };
    let max_budget = workers.saturating_mul(leaves_per_worker).max(1);
    if use_rayon_replenish {
        bisect_rayon_style(plan, items, op, max_budget, workers, false, effective_min_leaf);
    } else {
        bisect(plan, items, op, max_budget, max_budget, false, effective_min_leaf);
    }
}

/// Apply `op` to each chunk of exactly `chunk_size` items, in
/// parallel. Only the last chunk is smaller, when `chunk_size` does not
/// divide the number of items. Useful when the caller knows the shape of
/// a chunk, such as one row of a table, or the 64 items that fill 16
/// ZMM registers of 4 lanes each.
///
/// Each chunk is one job. Chunks that take less time than a dispatch share
/// a job, once the time of an item is known: from the plan, from earlier
/// calls at the same source line, or from the first chunks, which the
/// calling thread runs and measures when the call can be too short for the
/// pool.
#[track_caller]
pub fn for_each_fixed_chunk<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    chunk_size: usize,
    op: F,
)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let chunk = chunk_size.max(1);
    if n <= chunk {
        // Whole-input serial pass: one span for the site's
        // statistics only. It is not a chunk leaf, so it stays out
        // of the process-global per-leaf counters.
        let site = plan.with_site_if_none(crate::sched::call_site::caller_site()).site;
        let t0 = std::time::Instant::now();
        run_here_or_on_a_worker(plan, || op(items));
        record_leaf_span_ns(site, t0.elapsed().as_nanos() as u64, n as u64);
        return;
    }
    let slots = SlotsApart { first: items.as_mut_ptr(), len: n };
    indexed_erased(plan, n, Walk::groups(chunk), &|first, len| {
        // SAFETY: as in `for_each_chunk_indexed_min_leaf`.
        unsafe { run_chunks(&op, &slots, chunk, first, len) }
    });
}

/// Runs `op` over the `len` items from `first` on, `chunk` of them at a
/// time. `first` is a multiple of `chunk`.
///
/// # Safety
///
/// No other leaf uses those items while this one runs.
unsafe fn run_chunks<T, F>(op: &F, slots: &SlotsApart<T>, chunk: usize, first: usize, len: usize)
where
    F: Fn(&mut [T]),
{
    // SAFETY: by this function's contract the range is this leaf's alone.
    for one in unsafe { slots.range(first, len) }.chunks_mut(chunk) {
        op(one);
    }
}

/// Recursive bisection driver for `for_each_chunk`. Cuts the
/// slice in half on each level, dispatching the halves via
/// `sched::join_context`.
///
/// # Adaptive splitter (SLAW-style)
///
/// `splits` is the remaining split budget; `max_budget` is the
/// full budget to replenish to when migrated. On each call:
///
/// - If `migrated == true`, we observed steal pressure (some
///   peer dequeued this side from another worker's deque). The
///   pool is hungrier than the original split estimate; reset
///   `splits` to `max_budget` so this subtree can split log2(N)
///   more levels and produce many more leaves for distribution.
/// - Otherwise, the budget halves per level until it hits zero.
///
/// Bottoms out when either `items.len() <= MIN_LEAF_ITEMS` (too
/// small to split further) or `splits == 0` and `!migrated` (no
/// pressure, no budget).
///
/// This is the SLAW ("Scalable Locality-aware Adaptive Work-
/// stealing", Guo-Zhao-Cavé-Sarkar, IPDPS 2010) adaptive work-
/// stealing pattern: more splits where there is observed
/// contention, fewer where workers are saturated.
fn bisect<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    op: &F,
    splits: usize,
    max_budget: usize,
    migrated: bool,
    min_leaf: usize,
)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    if items.len() <= min_leaf {
        record_leaf(plan.site, items.len(), || op(items));
        return;
    }
    // Replenish on stealing pressure.
    let cur_splits = if migrated { max_budget } else { splits };
    // Leaf when we're out of budget. The check uses `<= 1` rather
    // than `== 0`: a split with `cur_splits == 1` would emit two
    // children each with `splits = 0`, and each would
    // immediately leaf. That produces 2*max_budget leaves total
    // instead of the intended max_budget, doubling per-leaf
    // dispatch overhead at fine-grain rapid-fire workloads. The
    // `<= 1` form stops splitting at the level where the budget
    // is consumed, capping the leaf count at the intended
    // max_budget.
    if cur_splits <= 1 {
        record_leaf(plan.site, items.len(), || op(items));
        return;
    }
    let mid = items.len() / 2;
    let (left, right) = items.split_at_mut(mid);
    let half = cur_splits >> 1;
    join_context(
        plan,
        // `left_injected` propagates the migrated/injection signal
        // from the parent (left always runs inline, so it doesn't
        // observe its own steal flag - but if the parent itself
        // was stolen / injected, left should know).
        |left_injected| bisect(plan, left, op, half, max_budget, left_injected, min_leaf),
        // `right_stolen` is the freshly-observed stolen flag for
        // the right half. If a peer dequeued this job, we know
        // the pool is hungry, so this subtree splits more.
        |right_stolen| bisect(plan, right, op, half, max_budget, right_stolen, min_leaf),
    );
}

/// Rayon-style replenish variant of [`bisect`]. Differs from `bisect`
/// in the steal-replenish formula: on observed steal, the new
/// budget is `max(workers_floor, splits / 2)` instead of resetting
/// to the upfront `max_budget`. This mirrors rayon-1.12.0's
/// `Splitter::try_split` formula at
/// `src/iter/plumbing/mod.rs::258-283`:
///
/// ```text
/// if stolen { splits = max(thread_count, splits / 2) }
/// else if splits > 0 { splits /= 2 } else { return false }
/// ```
///
/// `workers_floor` plays the role of `current_num_threads()` in the
/// rayon formula. Used only when `for_each_chunk` is called with
/// [`crate::sched::plan::BisectVariant::RayonStyleReplenish`].
fn bisect_rayon_style<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    op: &F,
    splits: usize,
    workers_floor: usize,
    migrated: bool,
    min_leaf: usize,
)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    if items.len() <= min_leaf {
        record_leaf(plan.site, items.len(), || op(items));
        return;
    }
    // Rayon's replenish formula: max(workers, splits/2).
    let cur_splits = if migrated {
        workers_floor.max(splits / 2)
    } else {
        splits
    };
    if cur_splits <= 1 {
        record_leaf(plan.site, items.len(), || op(items));
        return;
    }
    let mid = items.len() / 2;
    let (left, right) = items.split_at_mut(mid);
    let half = cur_splits >> 1;
    join_context(
        plan,
        |left_injected| {
            bisect_rayon_style(plan, left, op, half, workers_floor, left_injected, min_leaf)
        },
        |right_stolen| {
            bisect_rayon_style(plan, right, op, half, workers_floor, right_stolen, min_leaf)
        },
    );
}

/// Sampled leaf recorder used by the default lazy-steal bisect
/// path. Only every Nth call goes through the full TSC bracket;
/// the other N-1 calls just run the body.
#[inline]
fn record_leaf_sampled<F: FnOnce() -> R, R>(
    site: Option<crate::sched::call_site::SiteRef>,
    items: usize,
    body: F,
) -> R {
    thread_local! {
        static STRIDE_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    let should_sample = STRIDE_TICK.with(|c| {
        let v = c.get().wrapping_add(1);
        c.set(if v >= LEAF_SAMPLE_STRIDE { 0 } else { v });
        v >= LEAF_SAMPLE_STRIDE
    });
    if should_sample {
        // The on-core bracket is two thread-clock reads on every sampled
        // leaf, which a dispatch pays once per sampled leaf and not once
        // per dispatch. Off by default until a measurement says the
        // spread it buys is worth that.
        if crate::sched::levers::oncore_spread() {
            record_leaf_on_core(site, items, body)
        } else {
            record_leaf(site, items, body)
        }
    } else {
        // Unsampled leaves still appear in the trace (one cached
        // load each when tracing is off) so a traced dispatch shows
        // every leaf and the thread it ran on.
        crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafStart, 0);
        let out = body();
        crate::sched::trace::emit(crate::sched::trace::TraceEvent::LeafEnd, 0);
        out
    }
}

/// Advance a stride counter and say whether this call is the one in
/// [`LEAF_SAMPLE_STRIDE`] that takes the bracket.
///
/// Separate from [`record_leaf_bracket_sampled`] because the cadence is
/// the whole of what that recorder adds, and the switch it also
/// consults is read once per process and cached. A test driving the
/// recorder could only ever observe whichever arm the process started
/// in, so the cadence would go unasserted while looking covered.
#[inline(always)]
fn advance_bracket_tick(prev: u32) -> (u32, bool) {
    let v = prev.wrapping_add(1);
    let take = v >= LEAF_SAMPLE_STRIDE;
    (if take { 0 } else { v }, take)
}

/// Leaf recorder for the entries that time every leaf: the wall
/// reading is taken on every call, the on-core bracket on one call in
/// [`LEAF_SAMPLE_STRIDE`].
///
/// Those entries decline to sample for a reason that is about the wall
/// cadence alone. The observer needs a reading from every leaf to
/// converge on a workload's shape within the first few iterations, and
/// a strided sample never accumulates enough flushes for
/// auto-migration to fire on small-N workloads. That argument says
/// nothing about how often a leaf is bracketed, so the two cadences
/// can differ, and without a recorder that lets them differ these
/// entries cannot get to the bracket at all.
///
/// [`record_leaf`] and [`record_leaf_on_core`] differ only by the
/// bracket, which is two thread-clock reads and enters the kernel on
/// Linux and FreeBSD. It is taken only while
/// [`crate::sched::levers::oncore_spread`] is on.
#[inline]
fn record_leaf_bracket_sampled<F: FnOnce() -> R, R>(
    site: Option<crate::sched::call_site::SiteRef>,
    items: usize,
    body: F,
) -> R {
    thread_local! {
        static BRACKET_TICK: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    }
    // The switch is read first and the counter only advances behind it.
    // Both orders give the same leaves, but the counter is a
    // thread-local read, modify and write on every leaf of these
    // entries, and with the switch off that is work the path did not
    // used to do. Reading the switch first leaves one cached bool on
    // the default path.
    if !crate::sched::levers::oncore_spread() {
        return record_leaf(site, items, body);
    }
    let bracket = BRACKET_TICK.with(|c| {
        let (next, take) = advance_bracket_tick(c.get());
        c.set(next);
        take
    });
    if bracket {
        record_leaf_on_core(site, items, body)
    } else {
        record_leaf(site, items, body)
    }
}

/// Direction B: continuation-steal lazy bisect.
///
/// Splits only when this worker observes that someone has stolen from
/// its own deque since the last check. Reads
/// `WorkerCtx::stats::times_stolen_from` as a Relaxed atomic - a
/// counter incremented by thieves at the steal site (see
/// `arena_local.rs::WorkerCtx::find_work` and the worker_loop steal
/// path).
///
/// The opening `seed_splits_remaining` calls always split to seed
/// initial fanout to ~`workers` leaves (so workers have something to
/// steal from before the lazy logic kicks in). Subsequent calls
/// consult the steal counter and only split if it advanced.
fn bisect_lazy_steal_driven<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    op: &F,
    seed_splits_remaining: usize,
    last_seen_steals: u64,
    min_leaf: usize,
)
where
    T: Send,
    F: Fn(&mut [T]) + Sync,
{
    if items.len() <= min_leaf {
        record_leaf_sampled(plan.site, items.len(), || op(items));
        return;
    }
    // Pick whether to split: always split during the seed phase
    // (so the deque fills with stealable work), then run lazy.
    let ctx_ptr = crate::sched::arena_local::current_worker_ctx();
    let (should_split, new_last_seen) = if seed_splits_remaining > 0 {
        (true, last_seen_steals)
    } else if ctx_ptr.is_null() {
        // External caller path: outside any worker, no ctx to read.
        // Split eagerly until execution lands inside a worker via
        // external_dispatch's wrapper job.
        (true, last_seen_steals)
    } else {
        // SAFETY: ctx_ptr set by worker_loop on this thread; valid
        // until worker_loop returns.
        let ctx = unsafe { &*ctx_ptr };
        let cur = ctx
            .stats
            .times_stolen_from
            .load(core::sync::atomic::Ordering::Relaxed);
        if cur != last_seen_steals {
            (true, cur)
        } else {
            (false, last_seen_steals)
        }
    };

    if !should_split {
        // No steal pressure observed, so the entire remaining slice
        // runs inline as one leaf rather than splitting further.
        record_leaf_sampled(plan.site, items.len(), || op(items));
        return;
    }
    let mid = items.len() / 2;
    let (left, right) = items.split_at_mut(mid);
    let next_seed = seed_splits_remaining.saturating_sub(1);
    join_context(
        plan,
        |_| bisect_lazy_steal_driven(plan, left, op, next_seed, new_last_seen, min_leaf),
        |_| bisect_lazy_steal_driven(plan, right, op, next_seed, new_last_seen, min_leaf),
    );
}

/// Apply `op` to every chunk-triple of `(out, a, b)` in parallel by
/// recursively bisecting the three slices in lockstep. Each leaf
/// chunk is processed serially by `op(out_c, a_c, b_c)`, which is
/// the right granule for SIMD slice kernels (mul_slice, add_slice,
/// sub_slice in the consumer crate's SIMD primitives).
///
/// All three slices must have the same length (asserted). Each leaf
/// gets the same range of the three.
///
/// The leaves are sized and the first items are measured as in
/// [`for_each_chunk_indexed`], which cuts the same way.
#[track_caller]
pub fn for_each_chunk_triple<T1, T2, T3, F>(
    plan: &JobPlan,
    out: &mut [T1],
    a: &[T2],
    b: &[T3],
    op: F,
)
where
    T1: Send,
    T2: Send + Sync,
    T3: Send + Sync,
    F: Fn(&mut [T1], &[T2], &[T3]) + Sync,
{
    triple_over(plan, out, a, b, Walk::by_time().over_three_slices(), op)
}

/// Leaf width from the Tiny-Tasks model over `n` items: `n` items in
/// `c` chunks, rounded up so `c` chunks still cover `n`.
///
/// `None` unless the plan has a `task_overhead_ns` and a per-item
/// cost that the caller stated or that the first items of the call were
/// measured at. A classifier default for the profile does not count as
/// stated.
///
/// Both hints are checked before the worker count is resolved, because
/// resolving it reads the variance-corrected SMT setting and starts the arena,
/// and a plan with neither hint must pay neither.
///
/// Divides by the workers that run rather than the pool's width: the
/// model's parallelism term is how many workers split the work at
/// once, and the SMT siblings are parked unless this plan wakes them.
fn model_leaf(plan: &JobPlan, n: usize) -> Option<usize> {
    if !plan.estimated_per_item_ns_explicit || plan.task_overhead_ns.is_none() {
        report_unreachable_model(plan, n);
        return None;
    }
    let chunks = plan.optimal_chunk_count_for(plan.resolved_workers(), n)? as usize;
    Some(n.div_ceil(chunks.max(1)))
}

/// Report a plan that declared a per-task overhead and still could not
/// get to the model, which means the overhead bought nothing.
///
/// A per-item cost without an overhead is not reported: that cost
/// sets the tier, the inline-collapse check, the leaf floor and the
/// seed depth on its own, so the plan is doing work the model does not
/// cover. Only the overhead is inert alone, and only the walk can
/// tell whether the first items supplied the missing half.
///
/// One line per distinct shape, so a sweep prints once per size rather
/// than once per dispatch.
fn report_unreachable_model(plan: &JobPlan, n: usize) {
    if plan.task_overhead_ns.is_none() || !model_reporting() {
        return;
    }
    static LAST_SHAPE: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(u64::MAX);
    let key = ((n as u64) << 32) ^ u64::from(plan.task_overhead_ns.unwrap_or(0));
    if LAST_SHAPE.swap(key, core::sync::atomic::Ordering::Relaxed) != key {
        notice!(
            "tiny-tasks model not consulted: items {n} task_overhead_ns {:?} \
             estimated_per_item_ns {:?} stated {}. The model needs a time for \
             an item that the plan states or that the first items were \
             measured at, so the overhead sized nothing and the split used \
             the caller's min_leaf.",
            plan.task_overhead_ns, plan.estimated_per_item_ns, plan.estimated_per_item_ns_explicit
        );
    }
}

/// Whether to report a plan whose Tiny-Tasks hints could not be used.
/// Off unless `FLYNNEL_MODEL_REPORT` is set, because a plan that never
/// requested the model is the common case and is not a defect.
fn model_reporting() -> bool {
    static ON: crate::sched::set_once::FlagOnce = crate::sched::set_once::FlagOnce::new();
    ON.get_or_find(|| std::env::var_os("FLYNNEL_MODEL_REPORT").is_some())
}

/// Same as [`for_each_chunk_triple`] but the recursion floor is
/// caller-supplied. At small N (say n=1k with the default
/// `MIN_LEAF_ITEMS=256`), the bisect floor caps the chunk count at
/// `n / MIN_LEAF_ITEMS = 4` leaves - only 4-way parallelism on a
/// 16-thread host. Slice ops can pass a smaller floor (e.g.,
/// `PAR_MIN_ELEMS = 64`) so the SLAW budget (`workers * multiplier`)
/// caps chunk count instead, matching rayon's per-chunk fanout at
/// small N.
///
/// `min_leaf` is a floor on leaf size, not a granularity leaves are
/// multiples of: the recursion stops at `min_leaf` items, so
/// `out.len() / min_leaf` caps how many leaves can exist at any worker
/// count.
///
/// With both `estimated_per_item_ns` and `task_overhead_ns` set, the
/// width comes from [`JobPlan::optimal_chunk_count_for`] and
/// `min_leaf` is the floor under it. With either unset, the floor alone
/// sets the width.
#[track_caller]
pub fn for_each_chunk_triple_min_leaf<T1, T2, T3, F>(
    plan: &JobPlan,
    out: &mut [T1],
    a: &[T2],
    b: &[T3],
    min_leaf: usize,
    op: F,
)
where
    T1: Send,
    T2: Send + Sync,
    T3: Send + Sync,
    F: Fn(&mut [T1], &[T2], &[T3]) + Sync,
{
    triple_over(plan, out, a, b, Walk::slices(min_leaf), op)
}

/// The three-slice entries, cut as `walk` says.
#[track_caller]
fn triple_over<T1, T2, T3, F>(
    plan: &JobPlan,
    out: &mut [T1],
    a: &[T2],
    b: &[T3],
    walk: Walk,
    op: F,
)
where
    T1: Send,
    T2: Send + Sync,
    T3: Send + Sync,
    F: Fn(&mut [T1], &[T2], &[T3]) + Sync,
{
    assert_eq!(out.len(), a.len(), "for_each_chunk_triple: out.len() != a.len()");
    assert_eq!(out.len(), b.len(), "for_each_chunk_triple: out.len() != b.len()");
    let n = out.len();
    if n == 0 {
        return;
    }
    let slots = SlotsApart { first: out.as_mut_ptr(), len: n };
    indexed_erased(plan, n, walk, &|first, len| {
        // SAFETY: as in `for_each_chunk_indexed_min_leaf`.
        unsafe { run_triple(&op, &slots, a, b, first, len) }
    });
}

/// Runs `op` over the `len` items from `first` on of the three slices.
///
/// # Safety
///
/// No other leaf uses those items of the first slice while this one runs.
unsafe fn run_triple<T1, T2, T3, F>(
    op: &F,
    out: &SlotsApart<T1>,
    a: &[T2],
    b: &[T3],
    first: usize,
    len: usize,
)
where
    F: Fn(&mut [T1], &[T2], &[T3]),
{
    let range = first..first + len;
    // SAFETY: by this function's contract the range is this leaf's alone.
    op(unsafe { out.range(first, len) }, &a[range.clone()], &b[range]);
}

/// Apply `op(start_index, chunk)` to every chunk of `items` in
/// parallel by recursively bisecting the slice. The closure receives
/// the global starting index of the chunk so per-element work that
/// needs the absolute index (matmul row/col decode, SpMV row id,
/// LU trailing-update row id) can compute it from
/// `start + i_in_chunk`.
///
/// The least leaf has as many items as take the time of one dispatch, and
/// at most 256, by the time of an item that the plan states or that the
/// calling thread measures on the first items.
#[track_caller]
pub fn for_each_chunk_indexed<T, F>(plan: &JobPlan, items: &mut [T], op: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    indexed_over(plan, items, Walk::by_time(), op)
}

/// How one entry of the indexed dispatch cuts its items, which calls start
/// on the calling thread, and whether foreground work stops them.
#[derive(Clone, Copy)]
pub(crate) struct Walk {
    least: Least,
    /// The items of the smallest part that the calling thread measures.
    unit: usize,
    measured: Measured,
    /// Whether a dispatch in the background stops at its boundaries. One
    /// that does not stop runs every item.
    stops: bool,
    /// Whether the calling thread can run every item of a call whose plan has
    /// SMT siblings, when it was faster than the pool. For the other entries,
    /// the items of such a call always start at once.
    alone: bool,
}

/// The least leaf of a dispatch.
#[derive(Clone, Copy)]
enum Least {
    /// This many items.
    Items(usize),
    /// As many items as take the time of one dispatch, and at most
    /// [`MIN_LEAF_ITEMS`].
    ByTime,
    /// One group of this many items, or as many whole groups as
    /// [`Least::ByTime`] once the time of an item is known. Every leaf
    /// starts with a group.
    Groups(usize),
}

/// Which calls the calling thread starts, to measure their first items. A
/// call whose plan states the time of an item is not one of them.
#[derive(Clone, Copy)]
enum Measured {
    /// Each call that has two units, unless its plan has SMT siblings. Then
    /// every item starts at once.
    Each,
    /// The calls that [`measures_first`] is true for.
    ByCount,
    /// A call too small for the pool by its number of items, a call whose
    /// items are short by what the site has measured, and a first call of a
    /// site with many units. Any other call goes to the pool at once.
    UnlessLong,
}

impl Walk {
    /// Leaves of `least` items or more, for an entry whose caller sets the
    /// least leaf.
    pub(crate) fn from_least(least: usize) -> Self {
        let unit = least.max(1);
        let (least, measured) = (Least::Items(unit), Measured::Each);
        Self { least, unit, measured, stops: true, alone: false }
    }

    /// Leaves sized by the time of an item.
    fn by_time() -> Self {
        let (least, measured) = (Least::ByTime, Measured::ByCount);
        Self { least, unit: 1, measured, stops: true, alone: false }
    }

    /// Leaves of `least` items or more over several slices. The calling
    /// thread measures single items.
    fn slices(least: usize) -> Self {
        let (least, measured) = (Least::Items(least.max(1)), Measured::UnlessLong);
        Self { least, unit: 1, measured, stops: false, alone: true }
    }

    /// Whole groups of `items` items, each a leaf of its own unless it is
    /// short.
    fn groups(items: usize) -> Self {
        let unit = items.max(1);
        let (least, measured) = (Least::Groups(unit), Measured::UnlessLong);
        Self { least, unit, measured, stops: false, alone: true }
    }

    /// This walk for the entry over three slices, which runs every item of a
    /// background dispatch.
    fn over_three_slices(self) -> Self {
        Self { stops: false, alone: true, ..self }
    }

    /// The items that every leaf starts at a multiple of.
    fn group(self) -> usize {
        match self.least {
            Least::Items(_) | Least::ByTime => 1,
            Least::Groups(items) => items,
        }
    }

    /// Whether the pool gets the rest of a call of `n` items only when that
    /// pays on a busy computer too. This is the case for a call too small for
    /// the pool by its number of items, unless each call measures.
    fn surely(self, n: usize) -> bool {
        n < MIN_LEAF_ITEMS && !matches!(self.measured, Measured::Each)
    }

    /// The least items between two boundaries of a background dispatch while
    /// the calling thread measures its first items.
    fn piece(self) -> usize {
        match self.least {
            Least::Items(items) | Least::Groups(items) => items,
            Least::ByTime => MIN_LEAF_ITEMS,
        }
    }

    /// The least leaf for `n` items under `plan` on `workers` workers. `size`
    /// is for one that is sized by time.
    fn least_leaf(self, plan: &JobPlan, n: usize, workers: usize, size: LeafSize) -> usize {
        // A plan with SMT siblings starts a few groups at once, so each is a
        // leaf of its own, unless the plan states the time of an item.
        let at_once = plan.use_smt && !plan.estimated_per_item_ns_explicit;
        let apart = |items| at_once && n.div_ceil(items) <= workers;
        let least = match self.least {
            Least::Items(items) => items,
            Least::ByTime => size.items(plan),
            Least::Groups(items) if apart(items) => items,
            Least::Groups(items) => {
                let by_time = match size {
                    LeafSize::ByTime(most) => {
                        let most = most.max(n / workers.max(1) / 4);
                        leaf_by_time(plan).map_or(1, |leaf| leaf.min(most))
                    }
                    LeafSize::Of(leaf) => leaf,
                };
                (by_time / items).max(1) * items
            }
        };
        // The entry's least leaf bounds the model's width from below.
        model_leaf(plan, n).map_or(least, |by_model| by_model.max(least)).next_multiple_of(self.group())
    }

    /// Whether the calling thread starts a call of `n` items.
    fn measures(self, plan: &JobPlan, n: usize, workers: usize) -> bool {
        if n > self.unit && checks_the_stated_time(plan, n) {
            return true;
        }
        if plan.estimated_per_item_ns_explicit || n <= self.unit {
            return false;
        }
        if self.alone && plan.site.is_some_and(|site| site.get().pool_times().has_to_start_here()) {
            return true;
        }
        match self.measured {
            Measured::Each => !plan.use_smt && n / 2 >= self.unit,
            Measured::ByCount => {
                measures_first(plan, n, workers, adaptive_min_leaf(plan, MIN_LEAF_ITEMS))
            }
            Measured::UnlessLong => {
                // `pick_tier` runs so few items on the calling thread.
                if n < MIN_LEAF_ITEMS && !plan.use_smt {
                    return true;
                }
                // A plan with SMT siblings starts a few units at once, which
                // units that wait for each other need.
                let units = n.div_ceil(self.unit);
                if plan.use_smt && units <= workers {
                    return false;
                }
                match leaf_by_time(plan) {
                    // Every other unit waits for the one that is measured. So
                    // that one is at most an eighth of what a worker runs.
                    None => !plan.use_smt && units / 8 >= workers,
                    Some(_items) if starts_here(plan) => true,
                    // Leaves of the usual time would be too few to keep the
                    // workers busy if the items are long this time.
                    Some(items) => {
                        let few = n / 4 < workers.saturating_mul(items.min(MIN_LEAF_ITEMS));
                        items > self.unit && (few || usually_short(plan, n))
                    }
                }
            }
        }
    }
}

/// What one of [`for_each_chunk_indexed_min_leaf`]'s leaves runs, and
/// whether its dispatch goes on past a leaf boundary.
trait LeafOp<T>: Sync {
    /// Whether the next leaf or split may go ahead.
    fn admits(&self) -> bool;
    /// Run the leaf over `items`, whose first is item `start`.
    fn run(&self, start: usize, items: &mut [T]);
    /// Set the least items between two boundaries inside a leaf.
    fn set_piece(&self, items: usize);
}

/// A foreground dispatch's leaf body. Every boundary admits it, so the
/// dispatch's code is the body's own.
#[repr(transparent)]
struct Ungated<F>(F);

impl<T, F: Fn(usize, &mut [T]) + Sync> LeafOp<T> for Ungated<F> {
    #[inline(always)]
    fn admits(&self) -> bool {
        true
    }

    #[inline(always)]
    fn run(&self, start: usize, items: &mut [T]) {
        (self.0)(start, items)
    }

    /// A foreground leaf has no boundary inside it.
    #[inline(always)]
    fn set_piece(&self, _items: usize) {}
}

/// A background dispatch's leaf body, behind its dispatch's gate. A leaf
/// runs in pieces of `piece` items, the dispatch's least leaf, with the
/// gate read between pieces, so a stop lands within one piece of any leaf.
struct Gated<'a, F> {
    op: &'a F,
    gate: &'a BackgroundGate<'a>,
    piece: std::sync::atomic::AtomicUsize,
}

impl<T, F: Fn(usize, &mut [T]) + Sync> LeafOp<T> for Gated<'_, F> {
    #[inline]
    fn admits(&self) -> bool {
        self.gate.admits()
    }

    /// Runs the leaf a piece at a time. The last piece takes the remainder,
    /// so no call has fewer than `piece` items, and a leaf the gate stops
    /// partway marks itself cut, so its record is dropped.
    #[inline]
    fn run(&self, start: usize, items: &mut [T]) {
        let piece = self.piece.load(std::sync::atomic::Ordering::Relaxed);
        let mut at = start;
        let mut rest = items;
        loop {
            let take = if rest.len() / 2 < piece { rest.len() } else { piece };
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
            (self.op)(at, head);
            if tail.is_empty() {
                return;
            }
            if !self.gate.admits() {
                LOCAL_LEAF_BUFFER.with(|cell| cell.borrow_mut().cut = true);
                return;
            }
            at += take;
            rest = tail;
        }
    }

    /// Called on the calling thread before the pool has a leaf of the
    /// dispatch, so every leaf reads the last value.
    fn set_piece(&self, items: usize) {
        self.piece.store(items, std::sync::atomic::Ordering::Relaxed);
    }
}

/// One background dispatch's stop: open until the first boundary that
/// finds a foreground dispatch on the pool, or finds the stop condition
/// of the scope the dispatch runs in true, and shut from then on, so no
/// leaf of the dispatch starts after that whatever either does next.
struct BackgroundGate<'a> {
    stopped: std::sync::atomic::AtomicBool,
    /// What a boundary checks: whether a foreground dispatch is running,
    /// which is [`crate::sched::foreground_waiting`] outside the tests.
    foreground: fn() -> bool,
    /// What a boundary checks after that: the stop condition of the
    /// [`in_background_scope_until`] the dispatch runs in, if any.
    until: Option<Until<'a>>,
}

impl<'a> BackgroundGate<'a> {
    fn new(foreground: fn() -> bool, until: Option<Until<'a>>) -> Self {
        Self { stopped: std::sync::atomic::AtomicBool::new(false), foreground, until }
    }

    /// Whether the dispatch goes on past this boundary.
    #[inline]
    fn admits(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.stopped.load(Relaxed) {
            return false;
        }
        if !(self.foreground)() && !self.until.is_some_and(|until| until()) {
            return true;
        }
        self.stopped.store(true, Relaxed);
        false
    }

    /// Whether a boundary stopped the dispatch. Read once the dispatch
    /// has returned, which every leaf's latch orders after its read.
    fn stopped(&self) -> bool {
        self.stopped.load(std::sync::atomic::Ordering::Relaxed)
    }
}

thread_local! {
    static LAST_BACKGROUND_STOPPED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether the most recent background dispatch
/// ([`JobPlan::in_background`]) this thread made through
/// [`for_each_chunk_indexed_min_leaf`] or an entry built on it stopped
/// before every leaf had run, because a foreground dispatch was running
/// on the pool ([`crate::sched::foreground_waiting`]). False until this
/// thread makes one; a dispatch whose plan is not in the background
/// leaves the value as it was.
///
/// A stopped dispatch ran some of its leaves and not others, so a caller
/// that keeps or times what it did discards that. A leaf body that
/// returned early on its own read of `foreground_waiting` is not a stop
/// here, since the dispatch ran that leaf; its skipped items are the
/// body's to account for.
pub fn last_background_stopped() -> bool {
    LAST_BACKGROUND_STOPPED.with(|cell| cell.get())
}

/// Why [`in_background_scope`] or [`in_background_scope_until`] returned no
/// value: a dispatch made in it stopped because a foreground dispatch was
/// running on the pool, or because the scope's stop condition was met.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct BackgroundStopped;

impl std::fmt::Display for BackgroundStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "a background dispatch stopped because a foreground dispatch was running on the pool, \
             or its scope's stop condition was met",
        )
    }
}

impl std::error::Error for BackgroundStopped {}

thread_local! {
    /// How many [`in_background_scope`] calls are open on this thread.
    static OPEN_BACKGROUND_SCOPES: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
    /// The stop condition the innermost open scope reads, as the address of
    /// an [`Until`] on the frame of the [`in_background_scope_until`] call
    /// that set it, or null when no open scope has one.
    static SCOPE_UNTIL: std::cell::Cell<*const ()> = const { std::cell::Cell::new(std::ptr::null()) };
}

/// A background scope's stop condition, read at every boundary of every
/// dispatch the scope covers, on whichever thread gets to the boundary.
type Until<'a> = &'a (dyn Fn() -> bool + Sync);

/// The stop condition of the scope open on this thread, if it has one. It
/// lives as long as that scope, which outlives every dispatch made in it, so
/// a caller holds it for no longer than one dispatch.
fn scope_until<'a>() -> Option<Until<'a>> {
    let at = SCOPE_UNTIL.with(std::cell::Cell::get);
    // SAFETY: a non-null address is that of an `Until` on the frame of an
    // `in_background_scope_until` call still running on this thread, which
    // restores the enclosing scope's address before that frame ends.
    unsafe { at.cast::<Until<'a>>().as_ref().copied() }
}

/// Whether a dispatch this thread makes now is background work because an
/// [`in_background_scope`] is open on it: one is open and the thread is not
/// running a pool job, since a dispatch from inside one belongs to that job.
#[inline]
pub(crate) fn background_scope_open() -> bool {
    OPEN_BACKGROUND_SCOPES.with(|open| open.get() != 0)
        && crate::sched::arena_local::current_worker_ctx().is_null()
}

/// The payload a stopped dispatch unwinds to its scope with.
#[cfg(panic = "unwind")]
struct ScopeStop;

/// An open [`in_background_scope`] on this thread, counted from `open` and
/// closed on drop, whether its work returned or unwound. Dropping it also
/// gives back the stop condition of the scope around it.
#[cfg(panic = "unwind")]
struct OpenScope {
    outer_until: *const (),
}

#[cfg(panic = "unwind")]
impl OpenScope {
    /// Opens a scope whose stop condition is the [`Until`] at `until`, or the
    /// enclosing scope's when `until` is null.
    fn open(until: *const ()) -> Self {
        OPEN_BACKGROUND_SCOPES.with(|open| open.set(open.get() + 1));
        let outer_until = SCOPE_UNTIL.with(std::cell::Cell::get);
        if !until.is_null() {
            SCOPE_UNTIL.with(|cell| cell.set(until));
        }
        OpenScope { outer_until }
    }
}

#[cfg(panic = "unwind")]
impl Drop for OpenScope {
    fn drop(&mut self) {
        SCOPE_UNTIL.with(|cell| cell.set(self.outer_until));
        OPEN_BACKGROUND_SCOPES.with(|open| open.set(open.get() - 1));
    }
}

/// Runs `work` with every dispatch this thread makes in it as background
/// work, as [`JobPlan::in_background`] makes one, and returns what `work`
/// returns, or [`BackgroundStopped`] when one of those dispatches stopped
/// because a foreground dispatch was running on the pool
/// ([`crate::sched::foreground_waiting`]).
///
/// A dispatch that stops does not return into `work`. Once the leaves it had
/// started have finished, it unwinds from the dispatch to this call with a
/// payload of this crate's, so the code of `work` after it does not run.
/// Every frame between this call and the dispatch must be safe to unwind
/// through: state the caller updates in steps between two dispatches is left
/// as its last completed step left it. A panic of any other kind passes
/// through this call unchanged, and a dispatch of this crate's that either
/// kind unwinds through records nothing at its call site.
///
/// The dispatches it covers are those this thread makes outside the pool
/// while `work` runs, at any depth. A dispatch made from a leaf running on a
/// pool worker, or on this thread as part of a pool job, belongs to that job
/// and runs as it would outside a scope, and so does every dispatch of a
/// scope opened there. [`for_each_chunk_indexed_min_leaf`] and the entries
/// built on it stop. Every other entry runs every leaf of its dispatch, which
/// still does not count as foreground work, so it does not stop another
/// thread's background dispatch. Scopes nest, and a stop ends the innermost.
///
/// A dispatch the crate makes that must run every item runs as foreground
/// work inside a scope, as it does outside one: the CPU backend's
/// [`crate::backend::DispatchBackend::dispatch_parallel_for`], and the CPU
/// runs of the tandem linear-algebra forms, which run beside device work in
/// flight.
///
/// Built only where panics unwind (`panic = "unwind"`), since the stop is an
/// unwind.
#[cfg(panic = "unwind")]
pub fn in_background_scope<R>(work: impl FnOnce() -> R) -> Result<R, BackgroundStopped> {
    run_scope(std::ptr::null(), work)
}

/// As [`in_background_scope`], with `stop` read beside
/// [`crate::sched::foreground_waiting`] at every boundary of every dispatch
/// the scope covers: each leaf, measured part and split. The first boundary at
/// which either returns true stops its dispatch, and the scope returns
/// [`BackgroundStopped`] as it does for a foreground dispatch.
///
/// It is for foreground work the pool cannot see, such as a caller's own
/// work on its own thread that makes no dispatch. `stop` runs on whichever
/// thread gets to a boundary, pool workers included, once per boundary, so
/// it suits a cheap read of state the caller sets, such as a flag raised
/// while that work runs. A scope opened inside this one reads `stop` as
/// well as its own condition, if it has one.
#[cfg(panic = "unwind")]
pub fn in_background_scope_until<R>(
    stop: impl Fn() -> bool + Sync,
    work: impl FnOnce() -> R,
) -> Result<R, BackgroundStopped> {
    let outer = scope_until();
    let either = move || stop() || outer.is_some_and(|outer| outer());
    let until: Until<'_> = &either;
    run_scope((&until as *const Until<'_>).cast(), work)
}

/// Opens a scope whose stop condition is the [`Until`] at `until`, or the
/// enclosing scope's when `until` is null, and runs `work` in it.
#[cfg(panic = "unwind")]
fn run_scope<R>(until: *const (), work: impl FnOnce() -> R) -> Result<R, BackgroundStopped> {
    let ran = {
        let _open = OpenScope::open(until);
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
    };
    match ran {
        Ok(value) => Ok(value),
        Err(payload) if payload.is::<ScopeStop>() => Err(BackgroundStopped),
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// Ends the innermost [`in_background_scope`] open on this thread, if one
/// is, for a dispatch that has stopped: unwinds to it with [`ScopeStop`].
#[cfg(panic = "unwind")]
#[cold]
#[inline(never)]
fn end_scope_at_stop() {
    if background_scope_open() {
        std::panic::resume_unwind(Box::new(ScopeStop));
    }
}

/// No scope opens where panics abort, so a stop has none to end.
#[cfg(not(panic = "unwind"))]
#[inline(always)]
fn end_scope_at_stop() {}

/// This thread's open background scopes, held shut while it lives, for a
/// dispatch of the crate's own that must run every item: a backend's
/// primitive, or CPU work beside device work in flight, which an unwind
/// from a stop would leave half-run. Inside it a dispatch is foreground
/// work, as it is outside a scope; dropping it opens the scopes again.
pub(crate) struct ScopesHeldShut {
    open: u32,
    until: *const (),
}

impl ScopesHeldShut {
    /// Holds this thread's scopes shut, with their stop condition, when one
    /// is open, the only case in which there is anything to hold.
    #[inline]
    pub(crate) fn if_open() -> Option<Self> {
        background_scope_open().then(|| Self {
            open: OPEN_BACKGROUND_SCOPES.with(|open| open.replace(0)),
            until: SCOPE_UNTIL.with(|cell| cell.replace(std::ptr::null())),
        })
    }
}

impl Drop for ScopesHeldShut {
    fn drop(&mut self) {
        SCOPE_UNTIL.with(|cell| cell.set(self.until));
        OPEN_BACKGROUND_SCOPES.with(|open| open.set(self.open));
    }
}

/// Same as [`for_each_chunk_indexed`] but the recursion floor is
/// supplied by the caller instead of [`MIN_LEAF_ITEMS`]. Use this
/// for coarse-grained workloads where each item has enough work
/// that bisecting all the way to single-element leaves is justified
/// (e.g., per-row dense-GEMM strips where one strip is a full
/// `gemm_via_schemes` call, and the total strip count is small
/// relative to MIN_LEAF_ITEMS).
///
/// `min_leaf >= 1`. Setting `min_leaf == 1` produces one job per
/// item - the right choice when the body is heavy and the total
/// item count equals the worker count.
///
/// `min_leaf` is a floor on leaf size, not a granularity leaves are
/// multiples of: the recursion stops at `min_leaf` items, so
/// `items.len() / min_leaf` caps how many leaves can exist at any
/// worker count. Tying it to a cache blocking width caps the
/// parallelism at `items.len() / width`.
///
/// With both `estimated_per_item_ns` and `task_overhead_ns` set, the
/// width comes from [`JobPlan::optimal_chunk_count_for`] and
/// `min_leaf` is the floor under it. A cost that the first items were
/// measured at counts too, so `task_overhead_ns` alone gets to the model
/// on a plan that measures. With neither, or with only the per-item
/// cost, the floor alone sets the width.
///
/// A plan that states no time for an item and has no SMT siblings makes
/// the calling thread run and measure the first items, `min_leaf` of them
/// or a multiple. It runs the whole call when the other threads would take
/// less work off it than [`HostDispatchProfile::collapse_threshold_ns`].
/// Where `min_leaf` items usually take that long, the pool gets a call of
/// five such parts or more at once. [`collect_indexed`] and the entries
/// built on this one do the same.
///
/// A plan [`JobPlan::in_background`] makes this a background dispatch,
/// which reads [`crate::sched::foreground_waiting`] before each leaf,
/// measured part and split, and between the pieces of `min_leaf` items each
/// leaf runs in (the last piece taking the remainder), starts nothing more
/// once it returns true, and leaves whether it stopped for
/// [`last_background_stopped`]. An
/// [`in_background_scope`] open on the calling thread makes any plan's
/// dispatch one, and a stop then also ends the scope.
///
/// The dispatch is compiled once for the whole program, not once for each
/// call site: this function passes each leaf's first item and count to the
/// caller's closure through one function that is not generic over the
/// item type or the closure.
#[track_caller]
pub fn for_each_chunk_indexed_min_leaf<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    min_leaf: usize,
    op: F,
)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    indexed_over(plan, items, Walk::from_least(min_leaf), op)
}

/// The entries over one slice whose body is given an index, cut as `walk`
/// says.
#[track_caller]
fn indexed_over<T, F>(plan: &JobPlan, items: &mut [T], walk: Walk, op: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if items.is_empty() {
        return;
    }
    let n = items.len();
    let slots = SlotsApart { first: items.as_mut_ptr(), len: n };
    indexed_erased(plan, n, walk, &|first, len| {
        // SAFETY: each leaf of the erased dispatch is given a range of its
        // own out of `n` units, so no two leaves' ranges meet, and each is
        // inside `items`, which stays borrowed by this call until the
        // dispatch returns.
        unsafe { run_leaf(&op, &slots, first, len) }
    });
}

/// Runs `op` over the `len` items from `first` on. Its address stands for
/// the code of `op` where the measured times of two loop bodies are kept
/// apart.
///
/// # Safety
///
/// No other leaf uses those items while this one runs.
unsafe fn run_leaf<T, F>(op: &F, slots: &SlotsApart<T>, first: usize, len: usize)
where
    F: Fn(usize, &mut [T]),
{
    // SAFETY: by this function's contract the range is this leaf's alone.
    op(first, unsafe { slots.range(first, len) });
}

/// The items of a dispatch through [`indexed_erased`], each leaf getting to
/// its own range of them.
struct SlotsApart<T> {
    first: *mut T,
    len: usize,
}

// SAFETY: a leaf uses only the items of its own range, and the ranges of
// one dispatch's leaves are parts of one slice the scheduler cut, so no item
// is used from two threads at once; an item moves between threads, which
// `T: Send` allows.
unsafe impl<T: Send> Sync for SlotsApart<T> {}

impl<T> SlotsApart<T> {
    /// The items `from..from + len`.
    ///
    /// # Safety
    ///
    /// No other leaf uses those items while the returned slice lives.
    #[allow(clippy::mut_from_ref)]
    unsafe fn range(&self, from: usize, len: usize) -> &mut [T] {
        assert!(from <= self.len && len <= self.len - from, "a leaf's range is inside the items");
        // SAFETY: the range is inside the items, and by this function's
        // contract nothing else gets to it while the slice lives.
        unsafe { core::slice::from_raw_parts_mut(self.first.add(from), len) }
    }
}

/// The dispatch of the entries over numbered items, `n` of them, compiled
/// once for every caller: each leaf gets to its work through `op`, given
/// its first item and its count.
#[track_caller]
#[inline(never)]
fn indexed_erased(plan: &JobPlan, n: usize, walk: Walk, op: &(dyn Fn(usize, usize) + Sync)) {
    // Per-call-site identity from the caller's source location
    // (track_caller chain); an outer attachment wins.
    let located = plan.with_site_if_none(crate::sched::call_site::caller_site());
    dispatch_indexed(&located, n, walk, op);
}

/// Runs `n` items as `plan` and `walk` say, each leaf through `op`, given
/// its first item and its count. The scheduler cuts a slice of as many
/// units, which takes no memory. `plan` has its site attached.
pub(crate) fn dispatch_indexed(
    plan: &JobPlan,
    n: usize,
    walk: Walk,
    op: &(dyn Fn(usize, usize) + Sync),
) {
    let mut units = vec![(); n];
    let items: &mut [()] = &mut units;
    let op = |first: usize, part: &mut [()]| op(first, part.len());
    let (plan_owned, routing_arm) = plan.apply_site_class_measured();
    let mut routing = RecordRoutingArm::start(plan_owned.site, routing_arm);
    let _flush_on_exit = FlushLeafStatsOnExit;
    if walk.stops && (plan_owned.background || background_scope_open()) {
        let foreground = crate::sched::arena::foreground_waiting;
        if run_in_background(&plan_owned, items, walk, &op, foreground) {
            routing.discard();
            end_scope_at_stop();
        }
        return;
    }
    run_indexed(&plan_owned, items, walk, &Ungated(op));
}

/// [`for_each_chunk_indexed_min_leaf`]'s dispatch of a plan in the
/// background, behind a gate of its own that calls `foreground` at each
/// boundary, and then the stop condition of the background scope open on
/// this thread, when it has one. Returns whether the gate stopped it, and
/// leaves the same value for [`last_background_stopped`].
#[cold]
#[inline(never)]
fn run_in_background<T, F>(
    plan: &JobPlan,
    items: &mut [T],
    walk: Walk,
    op: &F,
    foreground: fn() -> bool,
) -> bool
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let until = if background_scope_open() { scope_until() } else { None };
    let gate = BackgroundGate::new(foreground, until);
    let piece = std::sync::atomic::AtomicUsize::new(walk.piece());
    run_indexed(plan, items, walk, &Gated { op, gate: &gate, piece });
    let stopped = gate.stopped();
    LAST_BACKGROUND_STOPPED.with(|cell| cell.set(stopped));
    stopped
}

/// Runs `items` as `walk` says, past the site and the routing record of the
/// entry, over a leaf body that says at each boundary whether the dispatch
/// goes on. A foreground body always does.
#[inline(always)]
fn run_indexed<T, O>(plan: &JobPlan, items: &mut [T], walk: Walk, op: &O)
where
    T: Send,
    O: LeafOp<T>,
{
    run_here_or_on_a_worker(plan, || run_indexed_leaves(plan, items, walk, op));
}

/// [`run_indexed`] on this thread, alone or with the pool.
fn run_indexed_leaves<T, O>(plan: &JobPlan, items: &mut [T], walk: Walk, op: &O)
where
    T: Send,
    O: LeafOp<T>,
{
    let n = items.len();
    // Capped to one worker, or under the dispatch floor by the
    // caller's own estimate: the body runs here, as in
    // for_each_chunk.
    if runs_on_caller(plan, n) {
        if op.admits() {
            run_on_caller(plan, n, || op.run(0, items));
        }
        return;
    }
    let workers = plan.effective_workers(global_local_arena().total_workers());
    let unit = if walk.measures(plan, n, workers) {
        walk.unit
    } else {
        let leaf = walk.least_leaf(plan, n, workers, LeafSize::ByTime(MIN_LEAF_ITEMS));
        if n > leaf {
            let _part = whole_call(plan, n, workers);
            cut_indexed(plan, items, 0, walk, op, leaf, workers);
            return;
        }
        // A call of one leaf has nothing to divide. It runs as one part.
        n
    };
    let at_once = !checks_the_stated_time(plan, n);
    let call = Call { site: plan.site, n, unit, workers, surely: walk.surely(n), at_once };
    let start = run_first_items(call, &mut |part| {
        let goes_on = op.admits();
        if goes_on {
            op.run(part.start, &mut items[part]);
        }
        goes_on
    });
    match start {
        Start::Done => {}
        Start::Whole { part: _part } => {
            let size = LeafSize::of_a_whole_call(n, workers);
            let leaf = walk.least_leaf(plan, n, workers, size);
            cut_indexed(plan, items, 0, walk, op, leaf, workers);
        }
        Start::Rest { from, item_ns, part: _part } => {
            let rest = &mut items[from..];
            let size = LeafSize::of_rest(plan, rest.len(), walk.group(), item_ns, workers);
            let timed = plan_of_rest(plan, rest.len(), item_ns).with_estimated_per_item_ns(item_ns);
            let leaf = walk.least_leaf(&timed, rest.len(), workers, size);
            let plan = if keeps_its_plan(plan, n, workers, item_ns) { plan } else { &timed };
            cut_indexed(plan, rest, from, walk, op, leaf, workers);
        }
    }
}

/// Cuts `items`, the first of which is item `start` of the call, into
/// leaves of `leaf` items or more.
fn cut_indexed<T, O>(
    plan: &JobPlan,
    items: &mut [T],
    start: usize,
    walk: Walk,
    op: &O,
    leaf: usize,
    workers: usize,
)
where
    T: Send,
    O: LeafOp<T>,
{
    op.set_piece(leaf);
    let group = walk.group();
    // Groups that are leaves of their own are jobs of their own from the
    // start, so long ones do not wait for each other.
    if matches!(walk.least, Least::Groups(items) if items == leaf) {
        bisect_indexed(plan, items, start, op, leaf, group, usize::MAX, usize::MAX, false);
        return;
    }
    // Default: continuation-steal-lazy bisect with absolute-index
    // passthrough. Uses adaptive_seed_depth so heavy items get more
    // eager splits for load-balance headroom; light items get
    // log2(workers) to minimize dispatch overhead.
    if plan.bisect_variant.is_none() {
        let seed_depth = adaptive_seed_depth(plan, items.len(), workers);
        bisect_lazy_steal_driven_indexed(plan, items, start, op, leaf, group, seed_depth, 0);
        return;
    }
    // Pinned variant: a split budget for callers who explicitly opted
    // into a fixed split shape.
    let budget = workers.saturating_mul(plan.effective_leaves_per_worker()).max(1);
    bisect_indexed(plan, items, start, op, leaf, group, budget, budget, false);
}

/// Call `f(i)` for every `i` in `0..n` in parallel, each index
/// exactly once, with no slice to mutate: the read-only and
/// side-effect shapes (declare a cell per id through a shared
/// resolver, fault a page per index, fill a row of a buffer the
/// closure addresses itself). `min_leaf` is the bisect floor in
/// indices, as in [`for_each_chunk_indexed_min_leaf`], which this
/// runs over a zero-sized slice of length `n` so the measured first
/// items, the per-call-site statistics and the lazy-steal bisect all apply
/// unchanged. Nothing is allocated for the slice.
///
/// `min_leaf` is a floor on leaf size, so `n / min_leaf` caps the leaf
/// count, and the Tiny-Tasks sizing on
/// [`for_each_chunk_indexed_min_leaf`] applies here too.
///
/// For a per-chunk body over a read-only slice use
/// [`for_each_chunk_ref`].
#[track_caller]
pub fn for_each_indexed<F>(plan: &JobPlan, n: usize, min_leaf: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if n == 0 {
        return;
    }
    // A Vec of unit is length without storage: the bisect halves
    // lengths and gives out absolute starts, which is all the
    // indexed walk needs.
    let mut units: Vec<()> = vec![(); n];
    for_each_chunk_indexed_min_leaf(plan, &mut units, min_leaf, |start, chunk| {
        for i in start..start + chunk.len() {
            f(i);
        }
    });
}

/// Call `f(start, chunk)` over consecutive read-only chunks of
/// `items` in parallel: `chunk` is `items[start..start + len]` with
/// `len == min_leaf` except on the trailing chunk, and the chunks
/// tile the slice exactly once. The read-only counterpart of
/// [`for_each_chunk_indexed_min_leaf`] for a body that needs a fixed
/// batch width (a tile kernel, a resolver that takes a run of ids)
/// and never writes the input. Built on [`for_each_indexed`] over
/// the chunk count, one chunk per index.
///
/// `min_leaf` is the chunk width here, not a bisect bound as in the
/// sibling helpers: the leaf count is
/// `items.len().div_ceil(min_leaf)`.
#[track_caller]
pub fn for_each_chunk_ref<T, F>(plan: &JobPlan, items: &[T], min_leaf: usize, f: F)
where
    T: Sync,
    F: Fn(usize, &[T]) + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let width = min_leaf.max(1);
    let n_chunks = n.div_ceil(width);
    // The dispatch counts chunks, so the time that the plan states for an
    // item becomes the time for a chunk.
    let mut by_chunk = crate::sched::kernel_jobs::timed_by_block(*plan, width);
    if by_chunk.estimated_per_item_ns_explicit {
        by_chunk.batch_size = n_chunks.min(u32::MAX as usize) as u32;
    }
    for_each_indexed(&by_chunk, n_chunks, 1, |i| {
        let lo = i * width;
        let hi = (lo + width).min(n);
        f(lo, &items[lo..hi]);
    });
}

/// Continuation-steal-lazy bisect with absolute-index passthrough.
/// Mirrors [`bisect_lazy_steal_driven`] but threads the start
/// offset through so leaves know their absolute slot in the
/// original input. Used by [`for_each_chunk_indexed_min_leaf`] as
/// the default path; closes the per-dispatch overhead gap between
/// the indexed and non-indexed paths at fine-grain leaves. Each call
/// first checks with `op` whether its dispatch goes on, which a
/// foreground body always allows. It splits at multiples of `group`
/// items, and `min_leaf` is one of them.
#[allow(clippy::too_many_arguments)]
fn bisect_lazy_steal_driven_indexed<T, O>(
    plan: &JobPlan,
    items: &mut [T],
    start: usize,
    op: &O,
    min_leaf: usize,
    group: usize,
    seed_splits_remaining: usize,
    last_seen_steals: u64,
)
where
    T: Send,
    O: LeafOp<T>,
{
    if !op.admits() {
        return;
    }
    if items.len() <= min_leaf {
        // Every leaf is wall-timed here: the closing-loop auto-classifier
        // observer converges on the workload's shape (mean_ns + cv^2)
        // within the first few iterations only if it sees them all, and
        // on a small-N workload such as a 16-chunk grep a strided sample
        // never accumulates enough flushes for auto-migration to fire.
        // The on-core bracket rides a stride of its own inside the
        // recorder, which that requirement does not constrain.
        record_leaf_bracket_sampled(plan.site, items.len(), || op.run(start, items));
        return;
    }
    let ctx_ptr = crate::sched::arena_local::current_worker_ctx();
    let (should_split, new_last_seen) = if seed_splits_remaining > 0 {
        (true, last_seen_steals)
    } else if ctx_ptr.is_null() {
        // External caller path: outside any worker, no ctx to read.
        // Split eagerly until execution lands inside a worker via
        // external_dispatch's wrapper job.
        (true, last_seen_steals)
    } else {
        // SAFETY: ctx_ptr set by worker_loop on this thread; valid
        // until worker_loop returns.
        let ctx = unsafe { &*ctx_ptr };
        let cur = ctx
            .stats
            .times_stolen_from
            .load(core::sync::atomic::Ordering::Relaxed);
        if cur != last_seen_steals {
            (true, cur)
        } else {
            (false, last_seen_steals)
        }
    };

    if !should_split {
        // No steal pressure observed, so the entire remaining slice
        // runs inline as one leaf rather than splitting further. This is the rayon continuation-stealing
        // pattern: only fork further when somebody is starving.
        record_leaf_bracket_sampled(plan.site, items.len(), || op.run(start, items));
        return;
    }
    let mid = (items.len() / 2).next_multiple_of(group);
    let (left, right) = items.split_at_mut(mid);
    let right_start = start + mid;
    let seed = seed_splits_remaining.saturating_sub(1);
    let seen = new_last_seen;
    join_context(
        plan,
        |_| bisect_lazy_steal_driven_indexed(plan, left, start, op, min_leaf, group, seed, seen),
        |_| bisect_lazy_steal_driven_indexed(plan, right, right_start, op, min_leaf, group, seed, seen),
    );
}

/// The budgeted bisect behind [`for_each_chunk_indexed_min_leaf`]: the
/// split budget halves per level, and a stolen half gets the whole budget
/// again. A budget of `usize::MAX` splits down to `min_leaf`. Each call
/// first checks with `op` whether its dispatch goes on, and it splits at
/// multiples of `group` items, as the lazy bisect does.
#[allow(clippy::too_many_arguments)]
fn bisect_indexed<T, O>(
    plan: &JobPlan,
    items: &mut [T],
    start: usize,
    op: &O,
    min_leaf: usize,
    group: usize,
    splits: usize,
    max_budget: usize,
    migrated: bool,
)
where
    T: Send,
    O: LeafOp<T>,
{
    if !op.admits() {
        return;
    }
    if items.len() <= min_leaf {
        record_leaf_bracket_sampled(plan.site, items.len(), || op.run(start, items));
        return;
    }
    let cur_splits = if migrated { max_budget } else { splits };
    // Leaf at `<= 1` (see `bisect` for the doubling-bug rationale).
    if cur_splits <= 1 {
        record_leaf_bracket_sampled(plan.site, items.len(), || op.run(start, items));
        return;
    }
    let mid = (items.len() / 2).next_multiple_of(group);
    let (left, right) = items.split_at_mut(mid);
    let right_start = start + mid;
    let half = cur_splits >> 1;
    join_context(
        plan,
        |left_inj| {
            bisect_indexed(plan, left, start, op, min_leaf, group, half, max_budget, left_inj)
        },
        |right_stolen| {
            bisect_indexed(
                plan, right, right_start, op, min_leaf, group, half, max_budget, right_stolen,
            )
        },
    );
}

/// Parallel indexed collect: compute `f(idx)` for `idx in 0..n` in
/// parallel and return the result `Vec<R>`. Matches the cost profile
/// of `rayon`'s `(0..n).into_par_iter().map(f).collect()` by
/// allocating the result buffer without zero-init - uses
/// `MaybeUninit<R>` + ptr writes inside the SLAW bisect. This is the
/// right helper for indexed-collect ops (matmul, spmv, LU row update,
/// Jacobi rotation, eigenvalue rotation, FFT butterfly, block-sparse
/// GEMM tiles) where the pre-zero-init cost on the indexed slice
/// path dominated for small-to-mid N.
///
/// `min_leaf` controls the bisect floor:
/// - `1` for heavy-per-item work (matmul O(k), spmv O(nnz_per_row),
///   row updates) - the SLAW budget (`workers * multiplier`) is the
///   right cap, not the leaf floor.
/// - `MIN_LEAF_ITEMS` (~256) for fine-grain work where the floor
///   amortizes join overhead.
///
/// It is a floor on leaf size, not a granularity leaves are multiples
/// of: the recursion stops at `min_leaf` indices, so `n / min_leaf`
/// caps the leaf count at any worker count.
///
/// # Safety contract
///
/// `R` is dropped only on the success path. If `f` panics mid-bisect,
/// the partial result Vec leaks (no double-drop). This is sound for
/// `Copy` / POD result types (FpN, tuples of FpN, etc.); for
/// resource-holding `R` types, callers should ensure panics don't
/// occur or use a panic-safe wrapper.
#[track_caller]
pub fn collect_indexed<R, F>(plan: &JobPlan, n: usize, min_leaf: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    // Per-call-site identity from the caller's source location
    // (track_caller chain). An outer entry (heartbeat /
    // token-bucket / tiny-tasks) that already attached its own
    // site wins via with_site_if_none.
    let located = plan.with_site_if_none(crate::sched::call_site::caller_site());
    if capped_to_caller(&located) {
        let (plan, routing_arm) = located.apply_site_class_measured();
        let _routing = RecordRoutingArm::start(plan.site, routing_arm);
        let _flush_on_exit = FlushLeafStatsOnExit;
        return run_on_caller(&plan, n, || (0..n).map(&f).collect());
    }

    // Allocate buffer of `MaybeUninit<R>` with exact capacity, no
    // zero-init. `fill_buffer` writes every slot before the buffer becomes
    // a `Vec<R>`.
    let mut buf: Vec<std::mem::MaybeUninit<R>> = Vec::with_capacity(n);
    // SAFETY: `MaybeUninit<R>` does not require initialization.
    // `set_len` is valid for any value <= capacity.
    unsafe { buf.set_len(n); }

    run_here_or_on_a_worker(&located, || fill_buffer(&located, &mut buf, min_leaf, &f));

    let mut buf = std::mem::ManuallyDrop::new(buf);
    // SAFETY: every slot was written exactly once above.
    // `MaybeUninit<R>` has the same layout as `R`, so reconstructing
    // the Vec with the same allocation is sound.
    unsafe { Vec::from_raw_parts(buf.as_mut_ptr() as *mut R, n, buf.capacity()) }
}

/// Fills `buf` for [`collect_indexed`] as `plan` says: the slot at `i`
/// gets `f(i)`. `plan` has its site attached and no worker cap of one.
fn fill_buffer<R, F>(
    plan: &JobPlan,
    buf: &mut [std::mem::MaybeUninit<R>],
    min_leaf: usize,
    f: &F,
)
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let n = buf.len();
    let (plan_owned, routing_arm) = plan.apply_site_class_measured();
    let _routing = RecordRoutingArm::start(plan_owned.site, routing_arm);
    let plan = &plan_owned;
    let _flush_on_exit = FlushLeafStatsOnExit;

    if collapses_inline(plan, n) {
        run_on_caller(plan, n, || fill_slots(buf, 0, f));
        return;
    }
    let leaf = min_leaf.max(1);
    let workers = plan.effective_workers(global_local_arena().total_workers());
    let max_budget = workers.saturating_mul(plan.effective_leaves_per_worker()).max(1);

    // The start of [`for_each_chunk_indexed_min_leaf`]. A plan with SMT
    // siblings starts every item at once, which the races in race.rs need:
    // `JobPlan::for_race_arms` sets it on their arms' plan.
    if !Walk::from_least(leaf).measures(plan, n, workers) {
        let _part = whole_call(plan, n, workers);
        collect_inner(plan, buf, 0, f, leaf, max_budget, max_budget, false);
        return;
    }
    let at_once = !checks_the_stated_time(plan, n);
    let call = Call { site: plan.site, n, unit: leaf, workers, surely: false, at_once };
    let start = run_first_items(call, &mut |part| {
        let first = part.start;
        fill_slots(&mut buf[part], first, f);
        true
    });
    match start {
        Start::Done => {}
        Start::Whole { part: _part } => {
            collect_inner(plan, buf, 0, f, leaf, max_budget, max_budget, false);
        }
        Start::Rest { from, item_ns, part: _part } => {
            let rest = &mut buf[from..];
            let timed = plan_of_rest(plan, rest.len(), item_ns).with_estimated_per_item_ns(item_ns);
            let plan = if keeps_its_plan(plan, n, workers, item_ns) { plan } else { &timed };
            collect_inner(plan, rest, from, f, leaf, max_budget, max_budget, false);
        }
    }
}

/// Fills `slots` in order: the slot at `i` gets `f(start + i)`.
///
/// It writes through a raw pointer, as rayon's `CollectConsumer` does in
/// `consume_iter`, because `MaybeUninit::write` can keep LLVM from
/// vectorizing the loop.
#[inline(always)]
fn fill_slots<R, F>(slots: &mut [std::mem::MaybeUninit<R>], start: usize, f: &F)
where
    F: Fn(usize) -> R,
{
    let len = slots.len();
    let base = slots.as_mut_ptr() as *mut R;
    for i in 0..len {
        // SAFETY: `i < len`, so the slot is inside `slots`, and a
        // `MaybeUninit<R>` has the layout of an `R`.
        unsafe { base.add(i).write(f(start + i)); }
    }
}

#[allow(clippy::too_many_arguments)]
fn collect_inner<R, F>(
    plan: &JobPlan,
    items: &mut [std::mem::MaybeUninit<R>],
    start: usize,
    f: &F,
    min_leaf: usize,
    splits: usize,
    max_budget: usize,
    migrated: bool,
)
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if items.len() <= min_leaf {
        record_leaf(plan.site, items.len(), || fill_slots(items, start, f));
        return;
    }
    let cur_splits = if migrated { max_budget } else { splits };
    // Leaf at `<= 1` (see `bisect` for the doubling-bug rationale).
    if cur_splits <= 1 {
        record_leaf(plan.site, items.len(), || fill_slots(items, start, f));
        return;
    }
    let mid = items.len() >> 1;
    let (left, right) = items.split_at_mut(mid);
    let right_start = start + mid;
    let half = cur_splits >> 1;
    join_context(
        plan,
        |left_inj| {
            collect_inner(plan, left, start, f, min_leaf, half, max_budget, left_inj)
        },
        |right_stolen| {
            collect_inner(
                plan, right, right_start, f, min_leaf, half, max_budget, right_stolen,
            )
        },
    );
}

/// Heartbeat-gate threshold for sites with **no cv^2 evidence
/// yet**: below this item count a fresh site falls through to
/// plain SLAW [`collect_indexed`] with `min_leaf=1`; at or above
/// it, heartbeat runs. Once the site has variance evidence the
/// cv^2 routing in [`collect_indexed_heartbeat`] replaces this
/// gate entirely (uniform leaves force SLAW at any n; irregular
/// leaves A/B via policy arms from [`HEARTBEAT_MIN_ITEMS`]).
/// Uniform-per-iter workloads (matmul, slice ops) regress 3-4x
/// under heartbeat at small/mid N, so the cold default stays
/// conservative; heartbeat's value is **heterogeneous** work
/// where per-iter cost varies by 10x+ - the rdtsc-driven
/// promotion adapts to actual elapsed time without prior
/// knowledge of the cost distribution.
const HEARTBEAT_GATE_ITEMS: usize = 100_000;

/// Parallel indexed collect using **heartbeat scheduling** (Acar,
/// Charguéraud, Guatto, Rainey, Sieczkowski, "Heartbeat Scheduling:
/// Provable Efficiency for Nested Parallelism", PLDI 2018, §4
/// "Native support for parallel loops"). On each rdtsc tick that
/// crosses the quantum, [`HEARTBEAT_NS`] in this host's counter ticks
/// (see [`heartbeat_ticks`]), the current loop's remaining range
/// is split in half and the upper half is forked via
/// [`crate::sched::join_context`]. Each forked sub-range runs its
/// own polling counter so the promotion tree builds incrementally.
///
/// # When to use
///
/// Call this for workloads whose per-item cost is **clustered or
/// irregular** (front-loaded heavy items, depth-dependent
/// recursion, work-list iteration) when no accurate per-item
/// weight is available. Heartbeat or SLAW is then set per call from
/// the call site's measured statistics:
///
/// - Caller set [`JobPlan::estimated_per_item_ns`] explicitly:
///   set once at entry: fully serial when the estimated
///   total is below the ~20us heartbeat quantum, plain SLAW
///   [`collect_indexed`] otherwise. Profile defaults from the site's
///   measured class do not trip this gate; only the explicit flag does.
/// - Site cv^2 known and below the calibrated
///   `cv2_high_per_mille` threshold (uniform leaves): SLAW at any
///   `n` - heartbeat loses 3-4x on uniform-per-iter work.
/// - Site cv^2 known and high (irregular leaves): the site's
///   policy arms A/B heartbeat against SLAW from
///   `n >= HEARTBEAT_MIN_ITEMS` (`4_096`), adopt whichever EWMA
///   wins, and re-trial on a fixed cadence.
/// - Site cv^2 unreadable because its mean leaf is under the 256 ns
///   unit the spread is stored in: SLAW at any `n`, set from that
///   mean.
/// - Site cv^2 unknown (fresh site): legacy item-count gate -
///   SLAW below [`HEARTBEAT_GATE_ITEMS`] (`100_000`), heartbeat
///   at or above it.
///
/// # Alternatives for other shapes
///
/// - Uniform-per-iter workloads (matmul, slice ops, FFT butterfly
///   groups, LU trailing updates, HODLR tile compress): use
///   [`collect_indexed`] - SLAW's static budget is optimal. The
///   cv^2 route above converges to the same route after a few
///   calls; calling `collect_indexed` directly skips the measuring
///   window.
/// - Heterogeneous with known per-item weight (spmv with
///   `nnz_per_row`, etc.): use [`collect_indexed_token_bucket`]
///   which routes via the supplied weight instead of discovering
///   cost via rdtsc polling.
#[track_caller]
pub fn collect_indexed_heartbeat<R, F>(plan: &JobPlan, n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    // Per-call-site identity from the caller's source location
    // (track_caller chain): heartbeat's serial spans record into
    // this site, and the site's cv^2 + policy arms drive the
    // heartbeat or SLAW route below.
    let (plan_owned, routing_arm) = plan
        .with_site_if_none(crate::sched::call_site::caller_site())
        .apply_site_class_measured();
    let _routing = RecordRoutingArm::start(plan_owned.site, routing_arm);
    let plan = &plan_owned;
    run_here_or_on_a_worker(plan, || collect_with_heartbeat(plan, n, &f))
}

/// [`collect_indexed_heartbeat`] on this thread, alone or with the pool.
/// `plan` has its site attached.
fn collect_with_heartbeat<R, F>(plan: &JobPlan, n: usize, f: &F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if capped_to_caller(plan) {
        return run_on_caller(plan, n, || (0..n).map(f).collect());
    }

    // Plan-estimate gate (entry-only, no rdtsc-polling in hot loop).
    // When the caller supplied an authoritative per-item cost, the
    // dispatcher can compute total estimated cost and set the path
    // once at entry: serial when below the heartbeat quantum,
    // SLAW-parallel otherwise. Gated on the explicit flag because
    // profile defaults from the site's measured class also populate
    // `estimated_per_item_ns`; those are routing hints and must not
    // preempt the cv^2-driven policy below.
    if plan.estimated_per_item_ns_explicit
        && let Some(total_ns) = plan.estimated_total_ns()
    {
        if total_ns < HEARTBEAT_NS {
            // Run fully serial: no scheduler involvement at all.
            return serial_collect_indexed(n, f);
        }
        // Estimate says heartbeat would fire immediately - skip the
        // serial-prefix-then-handoff dance and go straight to SLAW.
        return collect_indexed(plan, n, 1, f);
    }

    let site = plan.site.expect("attached above");
    let cv2 = site.get().cv2_per_mille();
    let arm = heartbeat_arm(site.get(), cv2, n);

    if arm == crate::sched::call_site::PolicyArm::Default {
        let t0 = std::time::Instant::now();
        let out = collect_indexed(plan, n, 1, f);
        if cv2.is_some() {
            site.get().record_arm(arm, t0.elapsed().as_nanos() as u64);
        }
        return out;
    }

    let t0 = std::time::Instant::now();
    let mut buf: Vec<std::mem::MaybeUninit<R>> = Vec::with_capacity(n);
    // SAFETY: identical contract to `collect_indexed` - every slot
    // is written by `heartbeat_fill` before transmute.
    unsafe { buf.set_len(n); }

    heartbeat_fill(plan, &mut buf[..], 0, f);

    let mut buf = std::mem::ManuallyDrop::new(buf);
    if cv2.is_some() {
        site.get().record_arm(arm, t0.elapsed().as_nanos() as u64);
    }
    // SAFETY: `heartbeat_fill` writes every slot exactly once;
    // `MaybeUninit<R>` and `R` share layout, so reconstructing
    // the Vec from the raw parts is sound.
    unsafe { Vec::from_raw_parts(buf.as_mut_ptr() as *mut R, n, buf.capacity()) }
}

/// The arm [`collect_indexed_heartbeat`] runs `n` items on at `site`,
/// whose lifetime leaf spread is `cv2`.
///
/// Heartbeat wins on irregular per-item cost (the Acar model's target
/// shape) and loses 3-4x on uniform cost (matmul-shaped work), so the
/// site's observed cv^2 is the routing signal:
///
/// - cv^2 known and low (uniform leaves): SLAW at any n.
/// - cv^2 known and high (irregular leaves): the site's policy arms
///   A/B heartbeat (arm 1) against SLAW (arm 0) from
///   n >= HEARTBEAT_MIN_ITEMS, adopting whichever EWMA wins and
///   re-trialling on a fixed cadence.
/// - cv^2 unreadable because the site's leaves are shorter than the
///   256 ns unit it is stored in: SLAW, the route a low reading takes,
///   set from the mean leaf the site did measure.
/// - cv^2 unknown (fresh site): the legacy item-count gate.
fn heartbeat_arm(
    site: &crate::sched::call_site::CallSiteState,
    cv2: Option<u64>,
    n: usize,
) -> crate::sched::call_site::PolicyArm {
    use crate::sched::call_site::PolicyArm;
    let cv2_high = crate::sched::adaptive_profile::class_thresholds()
        .cv2_high_per_mille
        .load(std::sync::atomic::Ordering::Relaxed);
    match cv2 {
        Some(c) if c < cv2_high => PolicyArm::Default,
        Some(_) => site.choose_arm(n >= HEARTBEAT_MIN_ITEMS),
        None if site.leaves_under_spread_unit() => PolicyArm::Default,
        None if n < HEARTBEAT_GATE_ITEMS => PolicyArm::Default,
        None => PolicyArm::Alternative,
    }
}

/// Floor for the heartbeat policy arm once a site's cv^2 evidence
/// says the workload is irregular. Well below
/// [`HEARTBEAT_GATE_ITEMS`]: with variance evidence available, the
/// per-fork amortization is the only remaining constraint.
const HEARTBEAT_MIN_ITEMS: usize = 4096;

/// Fully-serial collect for small batches where dispatch overhead
/// would exceed total compute cost. Uses the same `MaybeUninit + ptr
/// write` pattern as `collect_indexed` so it shares the no-zero-init
/// path; just runs single-threaded on the calling thread.
fn serial_collect_indexed<R, F>(n: usize, f: &F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let mut buf: Vec<std::mem::MaybeUninit<R>> = Vec::with_capacity(n);
    // SAFETY: every slot is written by the loop below before transmute.
    unsafe { buf.set_len(n); }
    let base = buf.as_mut_ptr() as *mut R;
    for i in 0..n {
        // SAFETY: 0 <= i < n = capacity; writing into MaybeUninit<R>
        // via ptr.add(i) is the documented pattern.
        unsafe { base.add(i).write(f(i)); }
    }
    let mut buf = std::mem::ManuallyDrop::new(buf);
    // SAFETY: the loop above wrote every slot exactly once.
    // `MaybeUninit<R>` and `R` share layout, so reconstructing
    // the Vec from the raw parts is sound.
    unsafe { Vec::from_raw_parts(buf.as_mut_ptr() as *mut R, n, buf.capacity()) }
}

fn heartbeat_fill<R, F>(
    plan: &JobPlan,
    items: &mut [std::mem::MaybeUninit<R>],
    start: usize,
    f: &F,
)
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    // Per-fork overhead exceeds any promotion benefit below
    // MIN_LEAF_ITEMS; run fully serial in that regime. The fill is
    // one span for the site's statistics only (not a chunk leaf,
    // so it stays out of the process-global per-leaf counters).
    if n <= MIN_LEAF_ITEMS {
        let t0 = std::time::Instant::now();
        fill_serial(items, start, f);
        record_leaf_span_ns(plan.site, t0.elapsed().as_nanos() as u64, n as u64);
        return;
    }
    let base = items.as_mut_ptr() as *mut R;
    let quantum = heartbeat_ticks();
    let last_tick = read_tsc();
    // Serial-span start for the site classifier: everything filled
    // between here and a promotion (or loop completion) is one
    // leaf-equivalent span, timed on the counter and recorded in
    // nanoseconds.
    let span_t0 = last_tick;

    // Serial fill until rdtsc tick crosses the quantum; on tick
    // bisect the remaining tail in half and fork the far half via
    // sched::join_context. Both halves recurse through heartbeat_fill
    // so each forked sub-range maintains its own polling counter -
    // promotions form a binary tree over time matching Acar/Rainey
    // PLDI 2018 §4 "Native support for parallel loops".
    let mut i = 0;
    while i < n {
        // SAFETY: i < n, base+i is the i-th slot. Writing R into
        // MaybeUninit<R> via ptr is the documented pattern.
        unsafe { base.add(i).write(f(start + i)); }
        i += 1;

        // Heartbeat check: every POLL_MASK+1 iterations. Require
        // remaining tail >= 2 * MIN_LEAF_ITEMS so the bisect produces
        // halves at or above the serial-only threshold.
        if (i & POLL_MASK) == 0 && (n - i) >= 2 * MIN_LEAF_ITEMS {
            let now = read_tsc();
            if now.wrapping_sub(last_tick) >= quantum {
                record_leaf_span_ticks(plan.site, ticks_since(span_t0), i as u64);
                let (_filled, tail) = items.split_at_mut(i);
                let mid = tail.len() >> 1;
                let (near, far) = tail.split_at_mut(mid);
                let near_start = start + i;
                let far_start = start + i + mid;
                join_context(
                    plan,
                    |_left_inj| heartbeat_fill(plan, near, near_start, f),
                    |_right_stolen| heartbeat_fill(plan, far, far_start, f),
                );
                return;
            }
        }
    }
    // Loop completed without promoting: the whole run was one
    // serial span.
    record_leaf_span_ticks(plan.site, ticks_since(span_t0), n as u64);
}

/// Pure serial fill into a `MaybeUninit<R>` slice. Used by
/// `heartbeat_fill` when the remaining work is below the
/// per-fork-amortization threshold.
#[inline(always)]
fn fill_serial<R, F>(items: &mut [std::mem::MaybeUninit<R>], start: usize, f: &F)
where
    F: Fn(usize) -> R,
{
    let len = items.len();
    let base = items.as_mut_ptr() as *mut R;
    for i in 0..len {
        // SAFETY: 0 <= i < len = capacity; ptr.add(i).write is the
        // documented pattern.
        unsafe { base.add(i).write(f(start + i)); }
    }
}

/// Token-bucket heartbeat: an alternative to the rdtsc-tick
/// heartbeat that accumulates **work tokens** between checks. Each
/// item contributes a caller-supplied token count; promote-to-SLAW
/// fires when accumulated tokens cross [`TOKEN_BUCKET_PROMOTE`] or
/// when an rdtsc tick crosses the quantum ([`heartbeat_ticks`]). Use for
/// heterogeneous-per-iter workloads where the rdtsc-mask-based
/// `collect_indexed_heartbeat` polls too rarely (heavy items) or
/// too often (light items) for the actual cost distribution.
///
/// `tokens_fn(i)` returns the per-item token count for index `i`.
/// Tokens are an opaque unit: callers can use bytes-of-work, FpN
/// limbs accessed, or coarse 1/10/100 buckets. The threshold is
/// in the same unit; pick `TOKEN_BUCKET_PROMOTE` to match expected
/// "first promote moment" for the workload.
///
#[track_caller]
pub fn collect_indexed_token_bucket<R, F, W>(
    plan: &JobPlan,
    n: usize,
    work_per_item: W,
    f: F,
) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
    W: Fn(usize) -> u32 + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    // Per-call-site identity from the caller's source location
    // (track_caller chain); an outer attachment wins.
    let (plan_owned, routing_arm) = plan
        .with_site_if_none(crate::sched::call_site::caller_site())
        .apply_site_class_measured();
    let _routing = RecordRoutingArm::start(plan_owned.site, routing_arm);
    let plan = &plan_owned;
    run_here_or_on_a_worker(plan, || collect_with_tokens(plan, n, &work_per_item, &f))
}

/// [`collect_indexed_token_bucket`] on this thread, alone or with the pool.
/// `plan` has its site attached.
fn collect_with_tokens<R, F, W>(plan: &JobPlan, n: usize, work_per_item: &W, f: &F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
    W: Fn(usize) -> u32 + Sync,
{
    if capped_to_caller(plan) {
        return run_on_caller(plan, n, || (0..n).map(f).collect());
    }

    // Entry gate identical to `collect_indexed_heartbeat`: skip the
    // token-bucket machinery if the caller's authoritative estimate
    // says the whole batch fits in one heartbeat tick (explicit-only
    // for the same reason as the heartbeat entry: profile defaults
    // from the site's measured class also populate the estimate field).
    if plan.estimated_per_item_ns_explicit
        && let Some(total_ns) = plan.estimated_total_ns()
    {
        if total_ns < HEARTBEAT_NS {
            return serial_collect_indexed(n, f);
        }
        return collect_indexed(plan, n, 1, f);
    }

    if n < HEARTBEAT_GATE_ITEMS {
        return collect_indexed(plan, n, 1, f);
    }

    let mut buf: Vec<std::mem::MaybeUninit<R>> = Vec::with_capacity(n);
    // SAFETY: `MaybeUninit<R>` needs no initialization; `set_len`
    // up to capacity is sound. `token_bucket_fill` below writes
    // every slot before we transmute.
    unsafe { buf.set_len(n); }
    token_bucket_fill(plan, &mut buf[..], 0, f, work_per_item);
    let mut buf = std::mem::ManuallyDrop::new(buf);
    // SAFETY: `token_bucket_fill` wrote every slot exactly once.
    // `MaybeUninit<R>` and `R` share layout, so reconstructing
    // the Vec from the raw parts is sound.
    unsafe { Vec::from_raw_parts(buf.as_mut_ptr() as *mut R, n, buf.capacity()) }
}

/// Parallel indexed collect with **Tiny-Tasks model** chunk sizing.
/// Consults [`JobPlan::optimal_chunk_count`] to derive `min_leaf =
/// n / optimal_chunks` instead of using the caller-supplied floor.
/// Falls back to plain [`collect_indexed`] with `min_leaf=1` when
/// the plan lacks the required estimates (`estimated_per_item_ns`
/// and `task_overhead_ns`).
#[track_caller]
pub fn collect_indexed_tiny_tasks<R, F>(plan: &JobPlan, n: usize, f: F) -> Vec<R>
where
    R: Send,
    F: Fn(usize) -> R + Sync,
{
    if n == 0 {
        return Vec::new();
    }
    // Before the pool's width is read, since reading it starts the pool.
    if capped_to_caller(plan) {
        return collect_indexed(plan, n, 1, f);
    }
    let workers = plan.effective_workers(global_local_arena().total_workers());
    let chunks = plan.optimal_chunk_count(workers);
    let min_leaf = match chunks {
        Some(c) if c > 0 => (n / c as usize).max(1),
        _ => 1,
    };
    collect_indexed(plan, n, min_leaf, f)
}

// NOTE: no `collect_indexed_idempotent` wire helper exists; the
// idempotent collect is a documented negative result. Bench on
// Zen+ AVX2:
//   n=10k:   standard 30.5us, idempotent 87.5us (2.87x slower)
//   n=100k:  standard 97.7us, idempotent 267us  (2.74x slower)
//   n=1M:    standard 2.06ms, idempotent 2.40ms (1.17x slower)
// The Relaxed-bitmap CAS overhead per slot exceeds any saved
// Acquire-fence benefit on x86-64 (TSO host: Acquire is
// essentially free, so there is no fence to save). The
// IdempotentJob trait stays in src/sched/idempotent.rs as a
// semantically useful marker trait.

/// Token-bucket promotion threshold in caller-defined work units.
/// Default sized so that ~20µs of work at "1 token = 1ns" accumulates
/// before promotion. Tunable per workload; the caller's `tokens_fn`
/// sets this value's meaning through the unit it counts in.
const TOKEN_BUCKET_PROMOTE: u64 = 20_000;

fn token_bucket_fill<R, F, W>(
    plan: &JobPlan,
    items: &mut [std::mem::MaybeUninit<R>],
    start: usize,
    f: &F,
    tokens_fn: &W,
)
where
    R: Send,
    F: Fn(usize) -> R + Sync,
    W: Fn(usize) -> u32 + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let base = items.as_mut_ptr() as *mut R;
    let quantum = heartbeat_ticks();
    let mut last_tick = read_tsc();
    // Serial-prefix span start for the site classifier, timed on the
    // counter and recorded in nanoseconds.
    let span_t0 = last_tick;
    let mut tokens_since_check: u64 = 0;

    let workers = plan.effective_workers(global_local_arena().total_workers());
    let max_budget = workers.saturating_mul(plan.effective_leaves_per_worker()).max(1);

    let mut i = 0;
    while i < n {
        let idx = start + i;
        // SAFETY: i < n; base.add(i) is a valid slot.
        unsafe { base.add(i).write(f(idx)); }
        tokens_since_check =
            tokens_since_check.saturating_add(tokens_fn(idx) as u64);
        i += 1;

        // Token threshold or rdtsc tick: either signal triggers a
        // promote-to-SLAW. Token check is cheap (one branch); rdtsc
        // check fires only every POLL_MASK+1 items to keep cost
        // amortized even when each token is small. The tick counts from
        // the span's start, as the heartbeat filler's does, so a fill
        // whose tokens under-count its items still promotes once a
        // quantum has passed.
        let token_trip = tokens_since_check >= TOKEN_BUCKET_PROMOTE;
        let tick_trip = (i & POLL_MASK) == 0
            && read_tsc().wrapping_sub(last_tick) >= quantum;
        if (token_trip || tick_trip) && i + 1 < n {
            let remaining = n - i;
            if remaining >= 2 {
                record_leaf_span_ticks(plan.site, ticks_since(span_t0), i as u64);
                let (_filled, tail) = items.split_at_mut(i);
                collect_inner(
                    plan, tail, start + i, f, 1,
                    max_budget, max_budget, false,
                );
                return;
            }
            tokens_since_check = 0;
            last_tick = read_tsc();
        }
    }
    // Loop completed without promoting: one serial span.
    record_leaf_span_ticks(plan.site, ticks_since(span_t0), n as u64);
}

/// Parallel reduction: split `items` into chunks, fold each chunk
/// with `fold`, then combine pairs with `reduce` until one value
/// remains.
///
/// `init` is called once per chunk, and `fold` starts each chunk from that
/// value. So the value needs no `Copy`.
///
/// `reduce` must be associative. It need not be commutative: its left value
/// is always from items before those of the right one. The number of chunks
/// and the tree that joins them follow from the plan, from the workers that
/// are free and from the times that the source line has measured, so they
/// are not a property of the input. With an operator that is not
/// associative, two calls over the same input can return different values.
/// The addition of floating-point numbers is the usual case.
///
/// An item that takes a dispatch or longer can be a chunk of its own.
/// Shorter items share a chunk, because each chunk also needs a value of
/// `init` and a call of `reduce`. The smallest chunk then takes four times
/// [`HostDispatchProfile::collapse_threshold_ns`], or has [`MIN_LEAF_ITEMS`]
/// items. It is never too large for each worker to get one.
///
/// The calling thread folds and measures the first items of a call that
/// states no time, as in [`for_each_chunk`], and it folds the whole call
/// when the pool would not make that shorter. A plan capped at one worker
/// folds the whole input there in one chunk. In both cases
/// [`last_reduce_chunks_path`] returns [`ReduceChunksPath::Caller`].
///
/// # Dispatch shapes
///
/// - Recursive bisect (default): [`reduce_inner`] joins the values of two
///   halves on the worker that split them. It suits chunks whose times vary,
///   since a free worker steals a half, and a `reduce` that takes long, since
///   the joins run in parallel.
/// - Flat fan-out, only while `FLYNNEL_ENABLE_FLAT_FANOUT` is set: the input
///   is cut into `workers * effective_leaves_per_worker()` chunks, which
///   [`crate::sched::cooperative_join_n_flat`] dispatches in one burst. It
///   runs for an input of at least [`MIN_LEAF_ITEMS`] items for each chunk
///   whose `reduce` takes less than the calibrated ceiling of a trivial one.
///   While the variable is set, each of a source line's first 16 calls with
///   such an input times one `reduce`, and the average counts from the
///   fourth on. The average is in the line's
///   [`crate::sched::call_site::CallSiteState`], so two lines with different
///   operators do not share it.
#[track_caller]
pub fn reduce_chunks<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: I,
    fold: F,
    reduce: R,
) -> A
where
    T: Sync,
    A: Send + 'static,
    I: Fn() -> A + Sync,
    F: Fn(A, &[T]) -> A + Sync,
    R: Fn(A, A) -> A + Sync,
{
    // Per-call-site identity from the caller's source location
    // (track_caller chain): hosts the reduce-cost observer and
    // flows into the inner collect/for_each dispatches.
    let located = plan.with_site_if_none(crate::sched::call_site::caller_site());
    let (value, path) = run_here_or_on_a_worker(&located, || {
        reduce_as_planned(&located, items, &init, &fold, &reduce)
    });
    record_reduce_chunks_path(path);
    value
}

/// [`reduce_chunks`] as `plan` says, which has its site attached, on this
/// thread, alone or with the pool. Returns the value and the path it took.
fn reduce_as_planned<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: &I,
    fold: &F,
    reduce: &R,
) -> (A, ReduceChunksPath)
where
    T: Sync,
    A: Send + 'static,
    I: Fn() -> A + Sync,
    F: Fn(A, &[T]) -> A + Sync,
    R: Fn(A, A) -> A + Sync,
{
    let n = items.len();
    if runs_on_caller(plan, n) {
        let value = run_on_caller(plan, n, || fold(init(), items));
        return (value, ReduceChunksPath::Caller);
    }
    let workers = plan.effective_workers(global_local_arena().total_workers());
    // The leaves on the pool are not recorded, so a site with no time yet
    // measures its first items however long they are.
    if !measures_first(plan, n, workers, MIN_LEAF_ITEMS) {
        let leaf = LeafSize::of_a_reduction(plan, MIN_LEAF_ITEMS).items(plan);
        let _part = whole_call(plan, n, workers);
        return reduce_apart(plan, items, init, fold, reduce, workers, leaf);
    }
    let mut folded: Option<A> = None;
    let at_once = !checks_the_stated_time(plan, n);
    let call = Call { site: plan.site, n, unit: 1, workers, surely: n < MIN_LEAF_ITEMS, at_once };
    let start = run_first_items(call, &mut |part| {
        let value = fold(init(), &items[part]);
        folded = Some(match folded.take() {
            Some(before) => reduce(before, value),
            None => value,
        });
        true
    });
    let (from, item_ns, _part) = match start {
        Start::Done => {
            let value = folded.expect("the first part leaves its value");
            return (value, ReduceChunksPath::Caller);
        }
        Start::Whole { part: _part } => {
            let one_each = (n / workers).clamp(1, MIN_LEAF_ITEMS);
            let leaf = LeafSize::of_a_reduction(plan, one_each).items(plan);
            return reduce_apart(plan, items, init, fold, reduce, workers, leaf);
        }
        Start::Rest { from, item_ns, part } => (from, item_ns, part),
    };
    let rest = &items[from..];
    let timed = plan_of_rest(plan, rest.len(), item_ns);
    let two_each = LeafSize::two_each(rest.len(), workers);
    let leaf = LeafSize::of_a_reduction(&timed, two_each).items(&timed);
    let plan = if keeps_its_plan(plan, n, workers, item_ns) { plan } else { &timed };
    let (on_pool, path) = reduce_apart(plan, rest, init, fold, reduce, workers, leaf);
    let value = match folded {
        Some(first) => reduce(first, on_pool),
        None => on_pool,
    };
    (value, path)
}

/// Reduces `items` on the pool in leaves of `leaf` items or more, and
/// returns the value and the path it took. `plan` has its site attached.
fn reduce_apart<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: &I,
    fold: &F,
    reduce: &R,
    workers: usize,
    leaf: usize,
) -> (A, ReduceChunksPath)
where
    T: Sync,
    A: Send + 'static,
    I: Fn() -> A + Sync,
    F: Fn(A, &[T]) -> A + Sync,
    R: Fn(A, A) -> A + Sync,
{
    let multiplier = plan.effective_leaves_per_worker();
    // Default chunk-count budget: workers * multiplier (multiplier=2
    // by default -> 32 chunks on a 16-worker host).
    //
    // Audit hook: FLYNNEL_REDUCE_CHUNKS_CHUNKS=<N> overrides the
    // default so chunk-count-parity-with-rayon experiments can run
    // without touching the bench code. Production callers never set
    // this; it's strictly for in-source investigation. Reference
    // rayon chunk counts on 16M-byte inputs:
    //   histogram   par_chunks(1MB)   -> 16 chunks
    //   word_count  par_chunks(256KB) -> 64 chunks
    //   kmeans      par_chunks(8KB)   -> 98 chunks
    let max_budget = match std::env::var("FLYNNEL_REDUCE_CHUNKS_CHUNKS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    {
        Some(n) if n >= 1 => n,
        _ => workers.saturating_mul(multiplier).max(1),
    };

    // Adaptive fast path (gated): trivial reduce + large input
    // -> flat fan-out. Audit found this path consistently slower
    // than bisect for the three characterized reduce_chunks
    // workloads because cooperative_join_n_flat's external_dispatch
    // + LockLatch overhead per tree-reduce round (5+ rounds)
    // dominates the "all workers come online faster" benefit.
    // Bisect's in-worker join_context is cheaper.
    //
    // FLYNNEL_ENABLE_FLAT_FANOUT=1 re-enables the path for in-source
    // experiments (verifying the audit finding hasn't drifted, or
    // benching a future fan_out_in_worker-only refactor). Default
    // off: bisect-only.
    let flat_enabled = std::env::var_os("FLYNNEL_ENABLE_FLAT_FANOUT")
        .is_some_and(|v| v != "0" && v != "false" && !v.is_empty());
    if flat_enabled
        && items.len() >= max_budget.saturating_mul(MIN_LEAF_ITEMS)
        && reduces_quickly(plan, items, init, fold, reduce)
    {
        let value = reduce_chunks_flat(plan, items, init, fold, reduce, max_budget);
        return (value, ReduceChunksPath::Flat);
    }
    let value = reduce_inner(plan, items, init, fold, reduce, leaf, max_budget, max_budget, false);
    (value, ReduceChunksPath::Bisect)
}

/// Whether one `reduce` at this site takes less than the calibrated
/// ceiling of a trivial one, which the flat fan-out needs. False until the
/// site has the samples for an average.
///
/// Each of a site's first calls times one `reduce` here, on the calling
/// thread, until [`CallSiteState::reduce_cost_wants_sample`] is false. It
/// folds the first items twice for that, because a merge of two empty
/// accumulators, such as two maps, takes no time.
///
/// [`CallSiteState::reduce_cost_wants_sample`]: crate::sched::call_site::CallSiteState::reduce_cost_wants_sample
fn reduces_quickly<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: &I,
    fold: &F,
    reduce: &R,
) -> bool
where
    I: Fn() -> A,
    F: Fn(A, &[T]) -> A,
    R: Fn(A, A) -> A,
{
    let site = plan.site.expect("the entry attaches a site").get();
    if site.reduce_cost_wants_sample() {
        let sample = &items[..MIN_LEAF_ITEMS.min(items.len())];
        let (a, b) = (fold(init(), sample), fold(init(), sample));
        let t0 = read_tsc();
        let reduced = reduce(a, b);
        site.record_reduce_cost_sample(ticks_since(t0));
        drop(reduced);
    }
    // The ceiling is in this build's own cycles: it separates an
    // element-wise add of 256 bins from a merge of two maps.
    let trivial = crate::sched::adaptive_profile::class_thresholds()
        .trivial_reduce_cycles
        .load(std::sync::atomic::Ordering::Relaxed);
    site.reduce_cost_avg_cycles().is_some_and(|cycles| cycles < trivial)
}

/// Which dispatch path [`reduce_chunks`] last selected. Exposed
/// for the bench-audit test that verifies the observer-measured
/// router actually routes each consumer to the right path
/// (histogram -> Flat, word_count -> Bisect, etc.). Without this
/// surface, "the adaptive routing works" is an unfalsifiable
/// claim instead of a verified one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReduceChunksPath {
    /// `reduce_chunks_flat` (`cooperative_join_n_flat` + parallel
    /// tree-reduce). Picked when observer classifies reduce as
    /// trivial and input is large enough for clean chunks.
    Flat,
    /// `reduce_inner` (recursive bisect). Default; used when the
    /// observer hasn't converged yet or observed reduce is
    /// non-trivial or input is too small.
    Bisect,
    /// One thread folded the whole input in order, because the plan caps
    /// the call at one worker or because the pool would not make the call
    /// shorter. It is the calling thread, or one worker for a plan that
    /// turns off [`JobPlan::caller_runs`].
    Caller,
}

thread_local! {
    static LAST_REDUCE_CHUNKS_PATH: std::cell::Cell<Option<ReduceChunksPath>> =
        const { std::cell::Cell::new(None) };
}

#[inline(always)]
fn record_reduce_chunks_path(p: ReduceChunksPath) {
    LAST_REDUCE_CHUNKS_PATH.with(|c| c.set(Some(p)));
}

/// Read the dispatch path that [`reduce_chunks`] selected on its
/// most recent call on the calling thread. Returns `None` if
/// reduce_chunks has not been called on this thread yet.
///
/// Bench-audit hook: a test that calls reduce_chunks with a
/// known-trivial reducer (e.g., sum) and asserts this returns
/// `Some(Flat)` after the observer warm-up converges; and
/// symmetrically for known-heavy reducers (sleep-spinning) ->
/// `Some(Bisect)`. Without this surface, the adaptive router's
/// correctness is unverifiable.
pub fn last_reduce_chunks_path() -> Option<ReduceChunksPath> {
    LAST_REDUCE_CHUNKS_PATH.with(|c| c.get())
}

/// Flat fan-out reduce: split `items` into `n_chunks` contiguous
/// slices, dispatch each as one closure via
/// [`crate::sched::cooperative_join_n_flat`], then parallel-tree-
/// reduce the chunk results. Used by [`reduce_chunks`] when its
/// observer signal classifies the call site as trivial-reduce.
///
/// # Safety
///
/// Uses raw-pointer arithmetic + `slice::from_raw_parts` to
/// reconstruct each chunk inside the dispatched closure, and
/// raw-pointer lifetime-laundering of `&I` and `&F` to fit the
/// `'static` closure requirement of `cooperative_join_n_flat`
/// without forcing reduce_chunks callers to provide `'static`
/// reducer closures.
///
/// Lifetime argument: `cooperative_join_n_flat` blocks the calling
/// thread until every closure has completed before returning, so
/// the caller's `items`, `init`, and `fold` references remain
/// valid for the entire closure lifetime. Pointer transport via
/// `usize` sidesteps the 2021+ disjoint-field-capture interaction
/// with raw pointer types.
///
/// Trait-bound argument: `T: Sync` makes `&[T]: Send` so the
/// reconstructed chunk reference is sound on a peer worker;
/// `I: Sync` and `F: Sync` make `&I` and `&F` `Send` so the
/// address-transport via `usize` is sound.
fn reduce_chunks_flat<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: &I,
    fold: &F,
    reduce: &R,
    n_chunks: usize,
) -> A
where
    T: Sync,
    A: Send + 'static,
    I: Fn() -> A + Sync,
    F: Fn(A, &[T]) -> A + Sync,
    R: Fn(A, A) -> A + Sync,
{
    let len = items.len();
    debug_assert!(
        len >= n_chunks * MIN_LEAF_ITEMS,
        "reduce_chunks_flat called below chunk-size floor: len={len}, n_chunks={n_chunks}, MIN_LEAF_ITEMS={MIN_LEAF_ITEMS}",
    );
    let chunk_size = len.div_ceil(n_chunks);
    let n_real = len.div_ceil(chunk_size);
    let item_size = std::mem::size_of::<T>();
    let base_addr: usize = items.as_ptr() as usize;
    let fold_addr: usize = fold as *const F as usize;
    let init_addr: usize = init as *const I as usize;

    let closures: Vec<Box<dyn FnOnce() -> A + Send>> = (0..n_real)
        .map(|i| {
            let start = i * chunk_size;
            let chunk_len = chunk_size.min(len - start);
            let chunk_addr = base_addr + start * item_size;
            let boxed: Box<dyn FnOnce() -> A + Send> = Box::new(move || {
                // SAFETY: items, init, and fold are alive for the
                // entire cooperative_join_n_flat span (the call
                // blocks until every closure has completed).
                // start + chunk_len <= len by construction above.
                let chunk_ptr = chunk_addr as *const T;
                let chunk: &[T] = unsafe {
                    std::slice::from_raw_parts(chunk_ptr, chunk_len)
                };
                let fold_ref: &F = unsafe { &*(fold_addr as *const F) };
                let init_ref: &I = unsafe { &*(init_addr as *const I) };
                fold_ref(init_ref(), chunk)
            });
            boxed
        })
        .collect();

    let results = crate::sched::cooperative_join_n_flat(plan, closures);
    tree_reduce_in_parallel(plan, results, reduce)
}

/// Pair-merge `results` in parallel via [`crate::sched::
/// cooperative_join_n_flat`] until a single value remains. Used
/// by [`reduce_chunks_flat`] to combine its per-chunk results.
///
/// Matches the recursive bisect's natural tree-reduce shape: the
/// `reduce(la, ra)` call at each `join_context` level. Total work
/// = N-1 reduce calls (same as serial); wall-clock = ceil(log2(N))
/// * reduce_cost. For word_count's ~5ms HashMap merges over 16
///   results: 4 levels * 5ms = 20ms vs 15 * 5ms = 75ms serial.
fn tree_reduce_in_parallel<A, R>(plan: &JobPlan, mut results: Vec<A>, reduce: &R) -> A
where
    A: Send + 'static,
    R: Fn(A, A) -> A + Sync,
{
    while results.len() > 1 {
        let reduce_addr: usize = reduce as *const R as usize;
        // Pop an odd tail off so the remaining count is even.
        let odd_tail = if results.len() % 2 == 1 {
            results.pop()
        } else {
            None
        };
        let mut pairs: Vec<(A, A)> = Vec::with_capacity(results.len() / 2);
        let mut iter = results.into_iter();
        loop {
            let a = match iter.next() {
                Some(x) => x,
                None => break,
            };
            let b = iter
                .next()
                .expect("even results count after odd-tail pop");
            pairs.push((a, b));
        }
        let closures: Vec<Box<dyn FnOnce() -> A + Send>> = pairs
            .into_iter()
            .map(|(a, b)| {
                let boxed: Box<dyn FnOnce() -> A + Send> = Box::new(move || {
                    // SAFETY: reduce is alive for the entire
                    // tree_reduce_in_parallel call;
                    // cooperative_join_n_flat blocks until every
                    // closure completes. R: Sync means &R: Send.
                    let reduce_ref: &R = unsafe { &*(reduce_addr as *const R) };
                    reduce_ref(a, b)
                });
                boxed
            })
            .collect();
        let mut next_round = crate::sched::cooperative_join_n_flat(plan, closures);
        if let Some(extra) = odd_tail {
            next_round.push(extra);
        }
        results = next_round;
    }
    results.into_iter().next().expect("at least 1 result")
}

#[allow(clippy::too_many_arguments)]
fn reduce_inner<T, A, F, R, I>(
    plan: &JobPlan,
    items: &[T],
    init: &I,
    fold: &F,
    reduce: &R,
    leaf: usize,
    splits: usize,
    max_budget: usize,
    migrated: bool,
) -> A
where
    T: Sync,
    A: Send,
    I: Fn() -> A + Sync,
    F: Fn(A, &[T]) -> A + Sync,
    R: Fn(A, A) -> A + Sync,
{
    if items.len() <= leaf {
        return fold(init(), items);
    }
    let cur_splits = if migrated { max_budget } else { splits };
    // Leaf at `<= 1` (see `bisect` for the doubling-bug rationale).
    if cur_splits <= 1 {
        return fold(init(), items);
    }
    let mid = items.len() / 2;
    let (left, right) = items.split_at(mid);
    let half = cur_splits >> 1;
    let (la, ra) = join_context(
        plan,
        |left_inj| reduce_inner(plan, left, init, fold, reduce, leaf, half, max_budget, left_inj),
        |right_stolen| reduce_inner(plan, right, init, fold, reduce, leaf, half, max_budget, right_stolen),
    );
    reduce(la, ra)
}

/// Apply `op` to each element of `items` in parallel. Each element is one
/// job. Elements that take less time than a dispatch share a job, once the
/// time of an element is known, as chunks do in [`for_each_fixed_chunk`].
///
/// Use it for elements that take long, such as per-block high-precision
/// arithmetic, per-row matrix factorization, a per-particle PDE step, or a
/// per-image GPU dispatch. For small work on many elements use
/// [`for_each_chunk`], whose body gets a slice that a compiler can
/// vectorize over.
#[track_caller]
pub fn par_map_in_place<T, F>(plan: &JobPlan, items: &mut [T], op: F)
where
    T: Send,
    F: Fn(&mut T) + Sync,
{
    let n = items.len();
    if n == 0 {
        return;
    }
    let slots = SlotsApart { first: items.as_mut_ptr(), len: n };
    indexed_erased(plan, n, Walk::groups(1), &|first, len| {
        // SAFETY: as in `for_each_chunk_indexed_min_leaf`.
        unsafe { run_each(&op, &slots, first, len) }
    });
}

/// Runs `op` on each of the `len` items from `first` on.
///
/// # Safety
///
/// No other leaf uses those items while this one runs.
unsafe fn run_each<T, F>(op: &F, slots: &SlotsApart<T>, first: usize, len: usize)
where
    F: Fn(&mut T),
{
    // SAFETY: by this function's contract the range is this leaf's alone.
    for item in unsafe { slots.range(first, len) } {
        op(item);
    }
}

/// Parallel zip-apply: for each index `i`, call `op(&mut lhs[i],
/// &rhs[i])`. Mutates `lhs` in place; `rhs` is read-only. Panics
/// if `lhs.len() != rhs.len()`.
///
/// Each index is one job, and short ones share a job, as the elements do
/// in [`par_map_in_place`].
#[track_caller]
pub fn par_zip_apply<T, U, F>(plan: &JobPlan, lhs: &mut [T], rhs: &[U], op: F)
where
    T: Send,
    U: Sync,
    F: Fn(&mut T, &U) + Sync,
{
    assert_eq!(
        lhs.len(),
        rhs.len(),
        "par_zip_apply requires matching slice lengths"
    );
    let n = lhs.len();
    if n == 0 {
        return;
    }
    let slots = SlotsApart { first: lhs.as_mut_ptr(), len: n };
    indexed_erased(plan, n, Walk::groups(1), &|first, len| {
        // SAFETY: as in `for_each_chunk_indexed_min_leaf`.
        unsafe { run_pairs(&op, &slots, rhs, first, len) }
    });
}

/// Runs `op` on each of the `len` pairs of `lhs` and `rhs` from `first` on.
///
/// # Safety
///
/// No other leaf uses those items of `lhs` while this one runs.
unsafe fn run_pairs<T, U, F>(op: &F, lhs: &SlotsApart<T>, rhs: &[U], first: usize, len: usize)
where
    F: Fn(&mut T, &U),
{
    // SAFETY: by this function's contract the range is this leaf's alone.
    let lhs = unsafe { lhs.range(first, len) };
    for (left, right) in lhs.iter_mut().zip(&rhs[first..first + len]) {
        op(left, right);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::sched::plan::JobPlan;

    /// The crossover interpolation survives timings that arrive out of
    /// order, which a contended host produces.
    ///
    /// The sweep times a body at n and then at 2n and expects the
    /// larger count to cost more. Under load it does not always, and
    /// the span between them is a u64 subtraction: unguarded it panics
    /// in debug and wraps in release, and a wrapped span sets the
    /// collapse threshold that governs every dispatch on that host.
    /// This is called from `calibrate_inline_collapse_threshold`,
    /// which a consumer calls at startup.
    #[test]
    fn crossover_interpolation_survives_unordered_timings() {
        // Ordered pair: the crossover falls between the two counts.
        let placed = interpolate_crossover(Some((100, 40)), 200, -40);
        assert!(
            (100..=200).contains(&placed),
            "an ordered pair interpolates between its two costs, got {placed}"
        );

        // The larger count timed faster, which the model does not
        // describe. Reporting the measurement is correct; underflowing
        // is not.
        assert_eq!(
            interpolate_crossover(Some((200, 40)), 100, -40),
            100,
            "an unordered pair has no crossover to place and must report the \
             measurement rather than subtract past zero"
        );

        // Equal costs are equally unordered: span zero contributes nothing.
        assert_eq!(interpolate_crossover(Some((100, 40)), 100, -40), 100);

        // A gap that did not narrow is not a crossing either.
        assert_eq!(interpolate_crossover(Some((100, -40)), 200, -40), 200);

        // No previous count at all.
        assert_eq!(interpolate_crossover(None, 175, -1), 175);
    }

    #[test]
    fn for_each_chunk_zero_items_is_noop() {
        let mut v: Vec<u32> = Vec::new();
        let plan = JobPlan::new(6, 1);
        for_each_chunk(&plan, &mut v, |slice| {
            for x in slice {
                *x += 1;
            }
        });
        assert!(v.is_empty());
    }

    #[test]
    fn bisect_variants_all_produce_identical_result() {
        // The same input through the default (None, the lazy-steal path)
        // and through each variant gives the same output. The stated time
        // sends every call to the pool at once, so each one goes through
        // the bisect that it names.
        let n = 20_000usize;
        let template: Vec<u32> = (0..n as u32).collect();

        let run = |variant: Option<crate::sched::plan::BisectVariant>| -> Vec<u32> {
            let mut v = template.clone();
            let mut plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1_000);
            plan.bisect_variant = variant;
            for_each_chunk(&plan, &mut v, |slice| {
                for x in slice {
                    *x = x.wrapping_mul(3).wrapping_add(7);
                }
            });
            v
        };

        let baseline = run(None);
        assert_eq!(run(Some(crate::sched::plan::BisectVariant::ProducerMaxLenWorkers)), baseline);
        assert_eq!(run(Some(crate::sched::plan::BisectVariant::RayonStyleReplenish)), baseline);
    }

    #[test]
    fn for_each_chunk_touches_every_element_exactly_once() {
        let n = 10_000usize;
        let mut v: Vec<u32> = (0..n as u32).collect();
        let plan = JobPlan::new(6, n as u32);
        for_each_chunk(&plan, &mut v, |slice| {
            for x in slice {
                *x = x.wrapping_mul(2);
            }
        });
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(x, (i as u32).wrapping_mul(2),
                "element {i} = {x}, expected {}", (i as u32).wrapping_mul(2));
        }
    }

    #[test]
    fn for_each_chunk_small_input_runs_serial() {
        // An input with an authoritative per-item cost whose total
        // falls below this host's collapse threshold runs on the
        // calling thread without entering the pool.
        //
        // The estimate is explicit because that is what the collapse
        // gates on. With a measured cost the route follows a live
        // reading of the body, and a loaded host reads a one-add
        // item as expensive enough to dispatch, which is the routing
        // working rather than failing. An assertion over that path
        // states a fact about the host at the moment it runs;
        // `for_each_chunk_small_input_without_an_estimate` covers that
        // path with the invariant that is true there.
        //
        // Every call of op must come from the calling thread. That is
        // what separates inline-collapse from pool dispatch.
        use std::sync::atomic::{AtomicUsize, Ordering};
        crate::sched::adaptive_profile::migrate_dispatch_profile(
            crate::DispatchProfile::PortBound,
        );
        let n = MIN_LEAF_ITEMS / 4;
        let mut v: Vec<u32> = (0..n as u32).collect();
        // One nanosecond an item puts the total at tens of
        // nanoseconds, below any measured threshold, which is floored
        // at this host's dispatch cost. Until it is measured the
        // threshold reads as zero, and then nothing is under it.
        assert_ne!(host_dispatch_profile().collapse_threshold_ns, 0);
        let plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1);
        let snap = format!(
            "use_smt={} est_pi={:?} explicit={} oversub={:?} global={:?}",
            plan.use_smt,
            plan.estimated_per_item_ns,
            plan.estimated_per_item_ns_explicit,
            plan.oversubscription_log2,
            crate::sched::adaptive_profile::active_dispatch_profile(),
        );
        let calling_thread = std::thread::current().id();
        let total_processed = AtomicUsize::new(0);
        // Violations are collected and asserted after the dispatch
        // returns: a panic inside a pool-worker leaf is re-raised on
        // the test thread with its message swallowed by the pool's
        // propagation, which hides the diagnostic snapshot.
        let off_thread_calls = AtomicUsize::new(0);
        for_each_chunk(&plan, &mut v, |slice| {
            if std::thread::current().id() != calling_thread {
                off_thread_calls.fetch_add(1, Ordering::Relaxed);
            }
            total_processed.fetch_add(slice.len(), Ordering::Relaxed);
            for x in slice {
                *x += 1000;
            }
        });
        assert_eq!(
            off_thread_calls.load(Ordering::Relaxed),
            0,
            "an explicit estimate under the collapse threshold must not dispatch to the pool [{snap}]"
        );
        assert_eq!(
            total_processed.load(Ordering::Relaxed),
            n,
            "all items must be processed exactly once"
        );
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(x, i as u32 + 1000);
        }
    }

    #[test]
    fn for_each_chunk_small_input_without_an_estimate() {
        // The same small input with no authoritative cost. Here the call
        // measures its first items and routes on what it finds, so
        // whether the work lands on the calling thread or in the pool
        // depends on the host at that moment, and neither outcome is a
        // defect. What must be true either way is that the walk covers
        // the slice exactly once.
        use std::sync::atomic::{AtomicUsize, Ordering};
        crate::sched::adaptive_profile::migrate_dispatch_profile(
            crate::DispatchProfile::PortBound,
        );
        let n = MIN_LEAF_ITEMS / 4;
        let mut v: Vec<u32> = (0..n as u32).collect();
        let plan = JobPlan::new(6, n as u32);
        let total_processed = AtomicUsize::new(0);
        for_each_chunk(&plan, &mut v, |slice| {
            total_processed.fetch_add(slice.len(), Ordering::Relaxed);
            for x in slice {
                *x += 1000;
            }
        });
        assert_eq!(
            total_processed.load(Ordering::Relaxed),
            n,
            "every item is processed exactly once, on whichever thread"
        );
        for (i, &x) in v.iter().enumerate() {
            assert_eq!(x, i as u32 + 1000, "item {i} processed exactly once");
        }
    }

    #[test]
    fn one_outlier_moves_the_range_and_leaves_the_iqr_alone() {
        // Why the two are reported side by side. Eight samples that
        // agree and one that does not is the shape a scheduling hiccup
        // produces, and it is the shape that refuses records whose
        // medians are reproducible to a few percent.
        let tight: Vec<u64> = vec![100, 101, 102, 103, 104, 105, 106, 107, 108];
        assert!(
            sample_spread_per_mille(&tight) < 100,
            "samples that agree report a small range"
        );

        let mut hiccup = tight.clone();
        hiccup[8] = 900;
        assert!(
            sample_spread_per_mille(&hiccup) > 7_000,
            "one sample nine times the rest sets the whole range"
        );
        assert!(
            sample_iqr_per_mille(&hiccup) < 100,
            "the middle half is untouched by it, which is what the median keeps"
        );

        // And the case the range is right about: samples that genuinely
        // disagree move both figures.
        let scattered: Vec<u64> = vec![20, 50, 90, 140, 200, 260, 330, 410, 500];
        assert!(sample_spread_per_mille(&scattered) > 2_000);
        assert!(
            sample_iqr_per_mille(&scattered) > 1_000,
            "a spread that is real shows in the middle half too"
        );
    }

    #[cfg(feature = "persisted-calibration")]
    #[test]
    fn a_record_that_serves_is_one_the_refusal_will_never_be_offered() {
        use crate::sched::calibration_store::CpuCalibration;

        // The check the caller actually runs, which every other
        // test of this feature skips by building a store and calling
        // the guard directly. A record that serves is returned before
        // the branch that offers one for comparison, so the refusal on
        // the other side of that branch cannot act on it.
        let now = 1_000_000u64;
        let mut passes = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        passes.confirmations = 1;
        assert!(
            stored_record_serves(&passes, None, now),
            "with no age bound a trustworthy record is returned, so nothing offers it"
        );

        let provisional = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        assert!(
            !stored_record_serves(&provisional, None, now),
            "a record nothing has agreed with is measured over, and a record in that \
             state is the only kind the refusal is ever offered"
        );
    }

    #[cfg(feature = "persisted-calibration")]
    #[test]
    fn the_default_bound_is_a_day_and_the_comparison_includes_it() {
        use crate::sched::calibration_store::CpuCalibration;

        assert_eq!(
            DEFAULT_CALIBRATION_MAX_AGE_S,
            24 * 60 * 60,
            "this bound is how long a contended draw can keep routing, so a change \
             to it fails here rather than passing quietly"
        );

        let now = 2_000_000_000u64;
        let bound = Some(DEFAULT_CALIBRATION_MAX_AGE_S);

        let mut at_the_bound = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        at_the_bound.measured_unix_s = now - DEFAULT_CALIBRATION_MAX_AGE_S;
        at_the_bound.confirmations = 1;
        assert!(
            stored_record_serves(&at_the_bound, bound, now),
            "a record exactly the bound's age serves, so the comparison is inclusive"
        );

        let mut past_it = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        past_it.measured_unix_s = now - DEFAULT_CALIBRATION_MAX_AGE_S - 1;
        past_it.confirmations = 1;
        assert!(
            !stored_record_serves(&past_it, bound, now),
            "a second past it is drawn again"
        );
    }

    #[cfg(feature = "persisted-calibration")]
    #[test]
    fn an_age_bound_is_what_lets_a_trustworthy_record_be_drawn_again() {
        use crate::sched::calibration_store::CpuCalibration;

        // A record stamped an hour ago, read under three bounds.
        let drawn_at = 1_000_000u64;
        let now = drawn_at + 3_600;
        // Built and then stamped, rather than through a struct update:
        // the record has a private padding field, so a functional
        // update from outside its own module cannot name everything it
        // would have to.
        let mut aged = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        aged.measured_unix_s = drawn_at;
        aged.confirmations = 1;

        assert!(
            stored_record_serves(&aged, Some(7_200), now),
            "inside the bound it is used"
        );
        assert!(
            !stored_record_serves(&aged, Some(1_800), now),
            "past the bound it is drawn again, which is the only way a trustworthy \
             record is ever displaced short of a layout change"
        );
        assert!(
            stored_record_serves(&aged, Some(0), now),
            "zero is read as no bound rather than as re-measure always"
        );

        // A clock that moved backward, or a record stamped ahead of
        // this host, must not re-measure at every start until the
        // clock catches up.
        let mut future = CpuCalibration::new(1_000, 70_000, 40_000, 41, 9, Some(990));
        future.measured_unix_s = now + 10_000;
        future.confirmations = 1;
        assert!(
            stored_record_serves(&future, Some(60), now),
            "a record stamped in the future ages to nothing and is used"
        );
    }

    #[test]
    fn a_pinned_profile_parses_all_three_fields_or_none() {
        let p = parse_pinned_profile("1000,5000,20000").expect("three counts parse");
        assert_eq!(p.dispatch_cost_ns, 1000);
        assert_eq!(p.collapse_threshold_ns, 5000);
        assert_eq!(p.jec_wake_threshold_ns, 20000);
        assert_eq!(
            parse_pinned_profile(" 1000 , 5000 , 20000 ").expect("spacing is tolerated"),
            p,
            "a value spaced out for readability pins the same profile"
        );

        // Every rejection falls back to measuring rather than pinning
        // a value the caller did not mean.
        assert!(parse_pinned_profile("1000,5000").is_none(), "a missing field is refused");
        assert!(
            parse_pinned_profile("1000,5000,20000,7").is_none(),
            "a fourth field is refused rather than ignored"
        );
        assert!(
            parse_pinned_profile("0,5000,20000").is_none(),
            "zero marks an uncalibrated profile and cannot be pinned"
        );
        assert!(
            parse_pinned_profile("1000,0,20000").is_none(),
            "zero is refused in the collapse field too"
        );
        assert!(parse_pinned_profile("1000,fast,20000").is_none(), "a non-count is refused");
        assert!(parse_pinned_profile("").is_none(), "an empty value is refused");
    }

    #[test]
    fn the_sampled_path_gets_to_the_site_with_an_on_core_reading() {
        // The mechanism is worthless if it never populates, and a run
        // that measured nothing would report as a mechanism that did not
        // help. This asserts the whole chain the sampled path uses:
        // bracket, thread-local buffer, flush, site.
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);
        assert_eq!(SITE.oncore_items(), 0, "a fresh site has taken no reading");

        // Past FLUSH_THRESHOLD so the buffer gets to the site, with work
        // in each leaf the compiler cannot discard: a body optimized
        // away would leave a clock delta of zero, which is a reading a
        // starved thread can genuinely have.
        let mut sink = 0u64;
        for i in 0..(LocalLeafBuffer::FLUSH_THRESHOLD as usize * 4) {
            sink = sink.wrapping_add(record_leaf_on_core(Some(site), 64, || {
                let mut acc = 0u64;
                for k in 0..4_096u64 {
                    acc = acc.wrapping_add(std::hint::black_box(k ^ i as u64));
                }
                acc
            }));
        }
        std::hint::black_box(sink);

        // A platform without a thread clock takes no readings at all,
        // and that is a correct outcome rather than a failure: the
        // classifier falls back to wall time there. So the assertion is
        // conditional on the platform reporting one, and says which case
        // it took rather than passing silently in both.
        let (thread, _) = crate::sched::occupancy::clock_pair();
        if thread.ticks().is_some() {
            assert!(
                SITE.oncore_items() > 0,
                "this platform has a thread clock, so the sampled path must have \
                 passed a reading to the site"
            );
            assert!(
                SITE.per_item_oncore_cv2_per_mille().is_some(),
                "items were recorded, so a spread is computable from them"
            );
        } else {
            assert_eq!(
                SITE.oncore_items(),
                0,
                "with no thread clock the site must have no on-core items rather \
                 than a zero that reads as a measurement"
            );
            assert_eq!(SITE.per_item_oncore_cv2_per_mille(), None);
        }
    }

    #[test]
    fn one_call_in_the_stride_takes_the_bracket_and_the_rest_do_not() {
        // Both halves of "one in N" are asserted: how many calls take
        // the bracket, and how far apart they are. A counter that reset
        // on every call would take all of them; one that never reset
        // would take every call after the first N. The count alone
        // separates neither from a correct stride, because a run long
        // enough for the second to be wrong is also long enough for its
        // count to look plausible.
        let rounds = LEAF_SAMPLE_STRIDE as usize * 10;
        let mut tick = 0u32;
        let mut taken_at = Vec::new();
        for call in 0..rounds {
            let (next, take) = advance_bracket_tick(tick);
            tick = next;
            if take {
                taken_at.push(call);
            }
        }

        assert_eq!(
            taken_at.len(),
            10,
            "one call in {LEAF_SAMPLE_STRIDE} over {rounds} calls is 10 brackets, \
             got {} at {taken_at:?}",
            taken_at.len()
        );
        for pair in taken_at.windows(2) {
            assert_eq!(
                pair[1] - pair[0],
                LEAF_SAMPLE_STRIDE as usize,
                "brackets at {taken_at:?} are not one stride apart"
            );
        }
    }

    #[test]
    fn the_indexed_path_times_every_leaf_and_leaves_the_bracket_to_the_switch() {
        // The indexed entry records through `record_leaf_bracket_sampled`,
        // which times every leaf and takes the bracket at the stride only
        // while `levers::oncore_spread` is on. That switch is read once
        // per process, and a test binary runs with it off, so what is
        // assertable here is that the bracket stays behind it.
        //
        // Both halves are asserted. A dispatch that recorded no leaves
        // at all would satisfy the second on its own, and would be a
        // broken recorder rather than the arrangement this pins. The
        // cadence itself is asserted by
        // `one_call_in_the_stride_takes_the_bracket_and_the_rest_do_not`,
        // which can get to it without the switch.
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);

        // Past the buffer's flush threshold so the counts get to the
        // site, with work in each leaf the compiler cannot discard.
        //
        // The estimate keeps every dispatch on the pool. Without one
        // the calling thread measures the first items, and it runs a call
        // under the host's collapse threshold alone, as one leaf, through
        // a recorder that never brackets.
        // The bracket is taken one leaf in the stride on each thread and
        // a leaf gets to the site when its thread has batched four for
        // the site, so which dispatch first lands a bracketed leaf at
        // the site depends on how the leaves were spread over the
        // workers. The dispatches repeat until one has, up to a bound
        // far past what the cadence allows.
        let n = 4 * MIN_LEAF_ITEMS;
        let mut v: Vec<u64> = (0..n as u64).collect();
        let bound = LocalLeafBuffer::FLUSH_THRESHOLD as usize * 64;
        let mut dispatches = 0usize;
        while dispatches < bound && SITE.oncore_items() == 0 {
            let plan = JobPlan::new(0, n as u32)
                .with_site(site)
                .with_estimated_per_item_ns(5_000);
            for_each_chunk_indexed_min_leaf(&plan, &mut v, MIN_LEAF_ITEMS, |_start, chunk| {
                for slot in chunk.iter_mut() {
                    let mut acc = *slot;
                    for _ in 0..64 {
                        acc = acc.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    }
                    *slot = std::hint::black_box(acc);
                }
            });
            dispatches += 1;
        }

        assert!(
            SITE.leaf_count() > 0,
            "the indexed entry records every leaf, so the site must have counts"
        );
        assert!(
            SITE.oncore_items() > 0,
            "the indexed entry gets to the bracket, which `oncore_spread` leaves on by \
             default; no bracketed leaf got to the site in {dispatches} dispatches, so \
             the recorder never takes it"
        );
        // That the bracket is gated by the switch rather than taken
        // unconditionally is asserted by
        // `one_call_in_the_stride_takes_the_bracket_and_the_rest_do_not` over
        // `advance_bracket_tick`. The switch is read once per process, so a
        // test binary sees one arm of it and cannot drive both.
        assert!(SITE.per_item_oncore_cv2_per_mille().is_some());
    }

    #[test]
    fn the_triple_path_times_every_leaf_and_leaves_the_bracket_to_the_switch() {
        // The same arrangement as the indexed entry, asserted separately
        // so a failure names which of the two changed. The triple
        // bisect is what the slice ops route through, so this covers
        // the other half of the production call sites that get to the
        // on-core switch.
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);

        // The estimate keeps every dispatch on the pool, and the
        // dispatches repeat until a bracketed leaf has gotten to the site,
        // for the reasons the indexed test gives.
        let n = 4 * MIN_LEAF_ITEMS;
        let a: Vec<u64> = (0..n as u64).collect();
        let b: Vec<u64> = (0..n as u64).map(|x| x ^ 0x5DEE_CE66).collect();
        let mut out: Vec<u64> = vec![0; n];
        let bound = LocalLeafBuffer::FLUSH_THRESHOLD as usize * 64;
        let mut dispatches = 0usize;
        while dispatches < bound && SITE.oncore_items() == 0 {
            let plan = JobPlan::new(0, n as u32)
                .with_site(site)
                .with_estimated_per_item_ns(5_000);
            for_each_chunk_triple_min_leaf(
                &plan,
                &mut out,
                &a,
                &b,
                MIN_LEAF_ITEMS,
                |out, a, b| {
                    for i in 0..out.len() {
                        let mut acc = a[i] ^ b[i];
                        for _ in 0..64 {
                            acc = acc.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        }
                        out[i] = std::hint::black_box(acc);
                    }
                },
            );
            dispatches += 1;
        }

        assert!(
            SITE.leaf_count() > 0,
            "the triple entry records every leaf, so the site must have counts"
        );
        assert!(
            SITE.oncore_items() > 0,
            "the triple entry gets to the bracket, which `oncore_spread` leaves on by \
             default; no bracketed leaf got to the site in {dispatches} dispatches, so \
             the recorder never takes it"
        );
        assert!(SITE.per_item_oncore_cv2_per_mille().is_some());
    }

    #[test]
    fn host_dispatch_profile_is_measured_and_cached() {
        let t0 = std::time::Instant::now();
        let p = calibrate_host_dispatch();
        let cost = t0.elapsed();
        // Not merely positive: the max(1) floor is positive, and a
        // floored value is a measurement that produced nothing wearing
        // the shape of one that did. A dispatch pushes a job, arms a
        // latch and wakes a worker, so it cannot cost tens of
        // nanoseconds on any host this runs on.
        assert!(
            p.dispatch_cost_ns > 100,
            "a dispatch cost of {} ns is a failed measurement, not a fast pool",
            p.dispatch_cost_ns
        );
        assert!(p.collapse_threshold_ns >= p.dispatch_cost_ns, "the collapse threshold is floored at the dispatch cost");
        assert!(p.jec_wake_threshold_ns > 0, "a measured wake threshold is positive");
        assert_eq!(host_dispatch_profile(), p, "the query returns the installed profile");
        assert_eq!(inline_collapse_threshold_ns(), p.collapse_threshold_ns);
        eprintln!(
            "host dispatch profile: dispatch cost {} ns, collapse threshold {} ns, wake threshold {} ns (measured in {cost:?})",
            p.dispatch_cost_ns, p.collapse_threshold_ns, p.jec_wake_threshold_ns
        );
    }

    /// Set in the environment of the processes
    /// [`a_dispatch_during_a_draw_routes_on_the_stored_record_or_zeros`]
    /// starts: `first` against an empty calibration directory, `second`
    /// against the record the first left there.
    const DRAW_ROUTING_ROLE: &str = "FLYNNEL_DRAW_ROUTING_ROLE";

    /// The calibration is one per process, so each case runs in a child
    /// of this binary, both against one fresh calibration directory.
    #[test]
    fn a_dispatch_during_a_draw_routes_on_the_stored_record_or_zeros() {
        let dir = std::env::temp_dir().join(format!("flynnel-draw-routing-{}", std::process::id()));
        remove_test_dir(&dir);
        std::fs::create_dir_all(&dir).expect("this test's calibration directory can be made");
        for role in ["first", "second"] {
            let output = std::process::Command::new(std::env::current_exe().expect("this test binary's path"))
                .args([
                    "sched::par_iter::tests::a_dispatch_during_a_draw_routes_on_the_stored_record_or_zeros_child",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(DRAW_ROUTING_ROLE, role)
                .env("FLYNNEL_CALIBRATION_DIR", &dir)
                .env_remove("FLYNNEL_HOST_PROFILE_NS")
                .env_remove("FLYNNEL_SERVE_POLICY")
                .output()
                .expect("the child starts");
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(output.status.success(), "the {role} child failed:\n{stdout}\n{stderr}");
            assert!(stdout.contains("1 passed"), "the {role} child ran its one test:\n{stdout}");
        }
        remove_test_dir(&dir);
    }

    /// The body the test above runs in its children; anywhere else it
    /// returns at once. The draw is held once it has published the
    /// provisional profile, so every read below is made while it is in
    /// flight.
    #[test]
    fn a_dispatch_during_a_draw_routes_on_the_stored_record_or_zeros_child() {
        let Some(role) = std::env::var_os(DRAW_ROUTING_ROLE) else {
            return;
        };
        HOLD_DRAW.store(true, Ordering::Release);
        let expected = if role == "first" { UNMEASURED_PROFILE } else { stored_record_figures() };
        crate::sched::arena::global_local_arena();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while CALIBRATION.load(Ordering::Acquire) != CAL_DRAWING {
            assert!(std::time::Instant::now() < deadline, "the pool's start began no draw");
            std::thread::yield_now();
        }
        assert_eq!(
            routing_dispatch_profile(),
            expected,
            "a dispatch routes on the provisional profile while the draw is in flight"
        );
        let n = 4096usize;
        let mut v: Vec<u32> = (0..n as u32).collect();
        let counter = Arc::new(AtomicU64::new(0));
        for_each_chunk(&JobPlan::new(6, n as u32), &mut v, |slice| {
            counter.fetch_add(slice.iter().map(|&x| u64::from(x)).sum::<u64>(), Ordering::Relaxed);
        });
        assert_eq!(
            counter.load(Ordering::Relaxed),
            (0..n as u64).sum::<u64>(),
            "a dispatch made while the draw is in flight runs to its end"
        );
        let onto_a_worker = JobPlan::new(0, 8).with_leaf_shape(crate::LeafShape::PortCompute);
        let (on_worker, ()) = crate::join(&onto_a_worker, host_dispatch_profile, || ());
        assert_eq!(on_worker, expected, "a worker reading the profile mid-draw gets the provisional one");
        HOLD_DRAW.store(false, Ordering::Release);
        let measured = host_dispatch_profile();
        assert!(measured.collapse_threshold_ns > 0, "the draw publishes once released");
        println!("DRAW_ROUTING {role:?} routed {expected:?} measured {measured:?}");
    }

    /// Set in the environment of the process
    /// [`a_reader_that_finds_no_record_leaves_the_draw_to_the_start_thread`]
    /// starts against an empty calibration directory.
    const DRAW_HAND_OFF_ROLE: &str = "FLYNNEL_DRAW_HAND_OFF_ROLE";

    /// The calibration is one per process, so the case runs in a child of
    /// this binary against an empty calibration directory.
    #[test]
    fn a_reader_that_finds_no_record_leaves_the_draw_to_the_start_thread() {
        let dir =
            std::env::temp_dir().join(format!("flynnel-draw-hand-off-{}", std::process::id()));
        remove_test_dir(&dir);
        std::fs::create_dir_all(&dir).expect("this test's calibration directory can be made");
        let output = std::process::Command::new(std::env::current_exe().expect("this test binary's path"))
            .args([
                "sched::par_iter::tests::a_reader_that_finds_no_record_leaves_the_draw_to_the_start_thread_child",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(DRAW_HAND_OFF_ROLE, "reader")
            .env("FLYNNEL_CALIBRATION_DIR", &dir)
            .env_remove("FLYNNEL_HOST_PROFILE_NS")
            .env_remove("FLYNNEL_SERVE_POLICY")
            .output()
            .expect("the child starts");
        remove_test_dir(&dir);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "the child failed:\n{stdout}\n{stderr}"
        );
        assert!(
            stdout.contains("1 passed"),
            "the child ran its one test:\n{stdout}"
        );
    }

    /// The body the test above runs in its child; anywhere else it
    /// returns at once. Every draw is held once it has published the
    /// provisional profile, so a caller that drew on its own thread would
    /// not return.
    #[test]
    fn a_reader_that_finds_no_record_leaves_the_draw_to_the_start_thread_child() {
        if std::env::var_os(DRAW_HAND_OFF_ROLE).is_none() {
            return;
        }
        HOLD_DRAW.store(true, Ordering::Release);
        let (routed, reading) = std::sync::mpsc::channel();
        let reader = std::thread::spawn(move || {
            routed
                .send(routing_dispatch_profile())
                .expect("the test waits for what the reader routed on");
        });
        let first = reading
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("a caller that found no record routed without waiting for the draw");
        assert_eq!(
            first, UNMEASURED_PROFILE,
            "with no record the caller routes on zeros"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while CALIBRATION.load(Ordering::Acquire) != CAL_DRAWING {
            assert!(
                std::time::Instant::now() < deadline,
                "the start thread took no draw"
            );
            std::thread::yield_now();
        }
        reader.join().expect("the reader ended");
        HOLD_DRAW.store(false, Ordering::Release);
        let measured = host_dispatch_profile();
        assert!(
            measured.collapse_threshold_ns > 0,
            "the draw publishes once released"
        );
    }

    /// The figures of the record in this process's calibration table.
    #[cfg(feature = "persisted-calibration")]
    fn stored_record_figures() -> HostDispatchProfile {
        use crate::sched::calibration_store::{CalibrationStore, HostStamp, calibration_dir};
        let dir = calibration_dir().expect("the child's calibration directory");
        let store = CalibrationStore::open_or_create(&dir, &HostStamp::detect()).expect("the table opens");
        let (cpu, _accel) = store.read().expect("the first child left a record");
        HostDispatchProfile {
            dispatch_cost_ns: cpu.dispatch_cost_ns,
            collapse_threshold_ns: cpu.collapse_threshold_ns,
            jec_wake_threshold_ns: cpu.jec_wake_threshold_ns,
        }
    }

    /// Without a persisted table there is no record to route on.
    #[cfg(not(feature = "persisted-calibration"))]
    fn stored_record_figures() -> HostDispatchProfile {
        UNMEASURED_PROFILE
    }

    fn remove_test_dir(dir: &std::path::Path) {
        match std::fs::remove_dir_all(dir) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => eprintln!("the draw-routing test left {} behind: {e}", dir.display()),
        }
    }

    #[test]
    fn triple_min_leaf_small_explicit_estimate_runs_on_the_caller() {
        // 200 items at 1 ns each is 0.2 us of work, under any host's
        // measured dispatch cost: the body runs once, on the calling
        // thread. Until the threshold is measured it reads as zero, and
        // then nothing is under it.
        use std::sync::atomic::{AtomicUsize, Ordering};
        assert_ne!(host_dispatch_profile().collapse_threshold_ns, 0);
        let n = 200usize;
        let a: Vec<u32> = (0..n as u32).collect();
        let b: Vec<u32> = vec![1; n];
        let mut out = vec![0u32; n];
        let plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1);
        let caller = std::thread::current().id();
        let off_thread = AtomicUsize::new(0);
        let calls = AtomicUsize::new(0);
        for_each_chunk_triple_min_leaf(&plan, &mut out, &a, &b, 64, |o, x, y| {
            if std::thread::current().id() != caller {
                off_thread.fetch_add(1, Ordering::Relaxed);
            }
            calls.fetch_add(1, Ordering::Relaxed);
            for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
                *o = x + y;
            }
        });
        assert_eq!(off_thread.load(Ordering::Relaxed), 0, "must not dispatch to the pool");
        assert_eq!(calls.load(Ordering::Relaxed), 1, "one body call over the whole slice");
        assert!(out.iter().enumerate().all(|(i, &v)| v == i as u32 + 1));
    }

    #[test]
    fn indexed_min_leaf_small_explicit_estimate_runs_on_the_caller() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        assert_ne!(host_dispatch_profile().collapse_threshold_ns, 0);
        let n = 200usize;
        let mut v: Vec<u32> = vec![0; n];
        let plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1);
        let caller = std::thread::current().id();
        let off_thread = AtomicUsize::new(0);
        let calls = AtomicUsize::new(0);
        for_each_chunk_indexed_min_leaf(&plan, &mut v, 1, |start, chunk| {
            if std::thread::current().id() != caller {
                off_thread.fetch_add(1, Ordering::Relaxed);
            }
            calls.fetch_add(1, Ordering::Relaxed);
            for (i, x) in chunk.iter_mut().enumerate() {
                *x = (start + i) as u32;
            }
        });
        assert_eq!(off_thread.load(Ordering::Relaxed), 0, "must not dispatch to the pool");
        assert_eq!(calls.load(Ordering::Relaxed), 1, "one body call over the whole slice");
        assert!(v.iter().enumerate().all(|(i, &x)| x == i as u32));
    }

    #[test]
    fn for_each_fixed_chunk_respects_chunk_size() {
        let n = 1000usize;
        let chunk = 64;
        let mut v: Vec<u32> = vec![0; n];
        let plan = JobPlan::new(6, n as u32);
        use std::sync::atomic::AtomicUsize;
        // The assertion is over the largest chunk, so the largest is
        // what the leaves record. Collecting every size to look at the
        // maximum is a Vec and a lock for a number fetch_max already
        // holds.
        let widest = Arc::new(AtomicUsize::new(0));
        let widest_clone = Arc::clone(&widest);
        for_each_fixed_chunk(&plan, &mut v, chunk, |slice| {
            widest_clone.fetch_max(slice.len(), Ordering::Relaxed);
            for x in slice {
                *x = 7;
            }
        });
        let widest = widest.load(Ordering::Relaxed);
        assert!(
            widest <= chunk,
            "chunk size {widest} exceeded the {chunk}-item ceiling"
        );
        // Every element was touched.
        assert!(v.iter().all(|&x| x == 7));
    }

    #[test]
    fn for_each_chunk_parallel_sum_matches_serial() {
        // Use atomic counter to verify total work matches expected
        // count. for_each_chunk must produce the same total work
        // as a serial loop.
        let n = 50_000usize;
        let mut v: Vec<u32> = (0..n as u32).collect();
        let counter = Arc::new(AtomicU64::new(0));
        let plan = JobPlan::new(6, n as u32);
        for_each_chunk(&plan, &mut v, |slice| {
            let local: u64 = slice.iter().map(|&x| x as u64).sum();
            counter.fetch_add(local, Ordering::Relaxed);
        });
        let expected: u64 = (0..n as u64).sum();
        assert_eq!(counter.load(Ordering::Relaxed), expected,
            "parallel sum {} != serial sum {expected}",
            counter.load(Ordering::Relaxed));
    }

    #[test]
    fn reduce_chunks_sum_matches_serial() {
        let n = 100_000usize;
        let v: Vec<u64> = (0..n as u64).collect();
        let plan = JobPlan::new(6, n as u32);
        let parallel = reduce_chunks(
            &plan,
            &v,
            || 0u64,
            |acc, chunk| acc + chunk.iter().sum::<u64>(),
            |a, b| a + b,
        );
        let serial: u64 = v.iter().sum();
        assert_eq!(parallel, serial);
    }

    #[test]
    fn reduce_chunks_large_trivial_reduce_matches_serial() {
        // 64 KiB items: above workers*MIN_LEAF_ITEMS (~4096) so
        // flat-fanout path can activate after observer converges.
        // Smaller than the bench input so debug-profile stack
        // usage stays well under the 8 MiB worker ceiling.
        let n = 64 * 1024usize;
        let v: Vec<u32> = (0..n as u32).collect();
        let plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1);
        let mut last = [0u64; 256];
        for _ in 0..5 {
            last = reduce_chunks(
                &plan, &v,
                || [0u64; 256],
                |mut acc, chunk| {
                    for &x in chunk {
                        acc[(x & 0xFF) as usize] += 1;
                    }
                    acc
                },
                |mut a, b| {
                    for i in 0..256 {
                        a[i] += b[i];
                    }
                    a
                },
            );
        }
        let mut serial = [0u64; 256];
        for &x in &v {
            serial[(x & 0xFF) as usize] += 1;
        }
        assert_eq!(last, serial, "flat-fanout path output must match serial reference");
    }

    // Audit test infrastructure that was attempted here exposed
    // two real findings then deleted as unreliable methodology:
    //
    // 1. OOB calibration cycle reading is sensitive to whether
    //    the first sample catches worker-pool spawn-up. Histogram
    //    (trivial reducer) can read as heavy if its first
    //    calibration is the very first reduce_chunks call in the
    //    process. Subsequent runs of the same test see the
    //    cached-warm timing.
    //
    // 2. Debug-profile builds (cargo test default) measure
    //    significantly higher per-reduce cycles than release-
    //    profile builds (cargo bench default) for the same
    //    closure. A histogram-style 256-u64 element-wise add
    //    measures ~200 cycles in release (below the 30k-cycle
    //    threshold -> trivial) but ~30k+ cycles in debug (right
    //    at or above the threshold -> nondeterministic
    //    classification).
    //
    // The chunk-count investigation that produced these findings
    // moved to bench-driven validation (FLYNNEL_REDUCE_CHUNKS_CHUNKS=N
    // + multi-sample sweeps across the reduce_chunks call sites). The
    // [`ReduceChunksPath`] enum and [`last_reduce_chunks_path()`]
    // accessor are infrastructure for an audit
    // test that doesn't depend on calibration outcome (e.g., one
    // that directly drives the observer state via a test-only
    // setter).

    #[test]
    fn a_measured_fine_grain_site_keeps_its_floor_while_its_class_holds_smt_on() {
        use crate::sched::call_site::{CallSiteState, SiteRef};

        // A site that has measured 5 ns items, which is fine-grain: a
        // leaf of one such item is three orders of magnitude under one
        // dispatch, so the floor must stay where the caller put it.
        static FINE: CallSiteState = CallSiteState::new();
        const PER_ITEM_NS: u64 = 5;
        const ITEMS: u64 = 4_096;
        let leaf_ns = PER_ITEM_NS * ITEMS;
        let scaled = leaf_ns >> 8;
        let sq = scaled.saturating_mul(scaled);
        let per_item_sq = (leaf_ns as u128)
            .saturating_mul(leaf_ns as u128)
            .checked_div((ITEMS as u128) << 16)
            .unwrap_or(0) as u64;
        for _ in 0..4 {
            FINE.record_batch_site_only(leaf_ns * 8, sq * 8, 8, ITEMS * 8, per_item_sq * 8);
        }
        assert_eq!(
            FINE.per_item_ns(),
            Some(PER_ITEM_NS),
            "the site measured its own per-item cost"
        );

        // use_smt is what the floor used to read as "items are heavy".
        // It says nothing about this site's items, and the measurement
        // does.
        let caller_floor = MIN_LEAF_ITEMS;
        let plan = JobPlan::bare(6, 65_536)
            .with_smt()
            .with_site(SiteRef::new(&FINE));
        assert!(plan.use_smt, "the arrangement under test has SMT on");
        assert!(
            !plan.estimated_per_item_ns_explicit,
            "no caller hint, so the floor has only the site to read"
        );
        // The floor is capped by the caller and otherwise sized so one
        // leaf has about a dispatch of work. Both bounds come from
        // a dispatch cost measured per process, which reads 900 to
        // 1100 ns unloaded and 2100 to 5500 ns loaded, so the contract
        // is what is true on every host and an exact leaf count is not.
        let dispatch_ns = pool_dispatch_cost_ns();
        let measured_floor = adaptive_min_leaf(&plan, caller_floor);
        assert!(
            measured_floor > 1,
            "a site measuring {PER_ITEM_NS} ns an item must not collapse to one item per \
             leaf, which would give each of them a dispatch; got {measured_floor}"
        );
        assert!(
            measured_floor <= caller_floor,
            "the floor never rises above the caller's {caller_floor}; got {measured_floor}"
        );
        assert!(
            measured_floor == caller_floor
                || (measured_floor as u64 + 1) * PER_ITEM_NS > dispatch_ns,
            "a leaf has about one dispatch of work unless the caller's floor caps it \
             first, so one item fewer would not cover it: {measured_floor} items at \
             {PER_ITEM_NS} ns against a dispatch measured at {dispatch_ns} ns"
        );

        // A site with no measurement still gets the old signal, so the
        // heavy-item case that floor exists for is unchanged.
        static UNMEASURED: CallSiteState = CallSiteState::new();
        let bare = JobPlan::bare(6, 8).with_smt().with_site(SiteRef::new(&UNMEASURED));
        assert_eq!(
            adaptive_min_leaf(&bare, caller_floor),
            1,
            "with nothing measured, use_smt still acts as the per-item figure"
        );
    }

    /// Every test of a process would see the variable that opens the flat
    /// fan-out, so the check runs in a child of this binary.
    #[test]
    fn a_long_reduce_takes_the_bisect_while_the_flat_fan_out_is_open() {
        let child = "sched::par_iter::tests::\
                     a_long_reduce_takes_the_bisect_while_the_flat_fan_out_is_open_child";
        let this_binary = std::env::current_exe().expect("this test binary's path");
        let output = std::process::Command::new(this_binary)
            .args([child, "--exact", "--nocapture", "--test-threads=1"])
            .env("FLYNNEL_ENABLE_FLAT_FANOUT", "1")
            .output()
            .expect("the child starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "the child failed:\n{stdout}\n{stderr}");
        assert!(stdout.contains("1 passed"), "the child ran its one test:\n{stdout}");
    }

    /// The body that the test above runs in its child. It returns at once in
    /// a process without the variable. The `reduce` spins for about 50 us,
    /// far above the ceiling of a trivial one in any build. No test checks a
    /// trivial `reduce`, whose measured cycles vary with the build and with
    /// what else the computer runs.
    #[test]
    fn a_long_reduce_takes_the_bisect_while_the_flat_fan_out_is_open_child() {
        if std::env::var_os("FLYNNEL_ENABLE_FLAT_FANOUT").is_none() {
            return;
        }
        LAST_REDUCE_CHUNKS_PATH.with(|c| c.set(None));
        let n = 64 * 1024usize;
        let v: Vec<u32> = (0..n as u32).collect();
        // The stated split factor keeps the call on the pool. Without it
        // the calling thread, which reduces nothing, is measured to be
        // faster and runs the call.
        let plan = JobPlan::new(6, n as u32)
            .with_estimated_per_item_ns(1)
            .with_oversubscription_log2(1);
        let mut last_path = None;
        for _ in 0..8 {
            let _result = reduce_chunks(
                &plan, &v,
                || 0u64,
                |acc, chunk| acc + chunk.iter().map(|&x| x as u64).sum::<u64>(),
                |a, b| {
                    let t0 = read_tsc();
                    while read_tsc().wrapping_sub(t0) < 150_000 {
                        std::hint::spin_loop();
                    }
                    a.wrapping_add(b)
                },
            );
            last_path = last_reduce_chunks_path();
        }
        assert_eq!(
            last_path,
            Some(ReduceChunksPath::Bisect),
            "explicit-heavy reducer (>30k-cycle spin) must route to Bisect; got {last_path:?}"
        );
    }

    #[test]
    fn reduce_chunks_large_heavy_reduce_matches_serial() {
        // Same input-size reasoning as the trivial-reduce test.
        let n = 64 * 1024usize;
        let v: Vec<u32> = (0..n as u32).collect();
        let plan = JobPlan::new(6, n as u32).with_estimated_per_item_ns(1);
        let mut last_sum: u64 = 0;
        for _ in 0..3 {
            last_sum = reduce_chunks(
                &plan, &v,
                || 0u64,
                |acc, chunk| acc + chunk.iter().map(|&x| x as u64).sum::<u64>(),
                |a, b| {
                    // ~50 us simulated heavy reduce. Observer
                    // should classify above the trivial threshold and
                    // keep call site on bisect path.
                    let t0 = read_tsc();
                    while read_tsc().wrapping_sub(t0) < 150_000 {
                        std::hint::spin_loop();
                    }
                    a.wrapping_add(b)
                },
            );
        }
        let serial: u64 = v.iter().map(|&x| x as u64).sum();
        assert_eq!(last_sum, serial, "bisect path output must match serial reference");
    }

    #[test]
    fn for_each_chunk_records_leaf_time_stats() {
        // `record_leaf` brackets a leaf with the timestamp counter and
        // the flush converts the delta to nanoseconds. Every recorded
        // leaf lands in two places: the plan's site, which only this
        // test's dispatches feed, and the process-global counters,
        // which every dispatch in the suite feeds. The exact checks
        // read the site. The global counters are checked as floors,
        // because a neighbor's leaves can only add to them.
        //
        // One worker, so each dispatch is one leaf run on this thread
        // inside the wall time measured around the loop. The summed
        // leaf time then cannot exceed that wall time by more than the
        // recorder's own cost per leaf, and a total past twice the wall
        // time is the leaf clock and the wall clock not sharing a unit:
        // the timestamp counter runs at over two ticks a nanosecond on
        // every host this runs on, so a delta recorded in ticks lands
        // above the ceiling.
        use crate::sched::split_observer::snapshot_leaf_stats;

        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);
        let n = 8 * MIN_LEAF_ITEMS;
        let mut v: Vec<u32> = (0..n as u32).collect();
        let plan = JobPlan::new(6, n as u32).with_site(site).with_workers(1);
        // Past the buffer's flush threshold, so the counts get to the
        // site and the global counters before the reads below.
        let dispatches = LocalLeafBuffer::FLUSH_THRESHOLD as usize * 4;
        let before = snapshot_leaf_stats();
        let dispatch_start = std::time::Instant::now();
        for _ in 0..dispatches {
            for_each_chunk_indexed_min_leaf(&plan, &mut v, MIN_LEAF_ITEMS, |_start, slice| {
                // Work the compiler cannot discard, heavy enough that a
                // leaf's time is well above the resolution of a pair of
                // counter reads.
                for x in slice.iter_mut() {
                    let mut acc = *x as u64;
                    for _ in 0..64 {
                        acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
                    }
                    *x = std::hint::black_box(acc) as u32;
                }
            });
        }
        let dispatch_ns = dispatch_start.elapsed().as_nanos() as u64;
        let after = snapshot_leaf_stats();

        let count = SITE.leaf_count();
        assert!(
            count >= LocalLeafBuffer::FLUSH_THRESHOLD,
            "{dispatches} single-leaf dispatches should have flushed at least one batch to \
             the site, which has {count} leaves"
        );
        let sum_ns = SITE.leaf_sum_ns();
        assert!(
            sum_ns > 0,
            "expected a positive total leaf time in nanoseconds at the site"
        );
        let ceiling = dispatch_ns.saturating_mul(2).max(1);
        assert!(
            sum_ns <= ceiling,
            "{} ns of leaf time over {} leaves ({} ns each) on one thread inside {} ns of wall \
             time, ceiling {}: the leaf clock and the wall clock are not sharing a unit",
            sum_ns,
            count,
            sum_ns / count.max(1),
            dispatch_ns,
            ceiling
        );

        // The global half flushes on its own cadence from whatever
        // residue this thread brought in, so its rise can trail the
        // site's by one batch less a leaf, and neighbors' leaves can
        // only raise it.
        let global_count = after.count.wrapping_sub(before.count);
        assert!(
            global_count + LocalLeafBuffer::FLUSH_THRESHOLD > count,
            "the global counters rose by {global_count} leaves while the site recorded {count}"
        );
        assert!(
            after.sum_ns.wrapping_sub(before.sum_ns) > 0,
            "the global leaf time did not rise while the site recorded {sum_ns} ns"
        );
    }

    /// One item of the span tests' fills: heavy enough that a fill's
    /// span is far above the resolution of a pair of counter reads, and
    /// kept by `black_box` so the fill cannot be discarded.
    fn span_test_item(i: usize) -> u64 {
        let mut acc = i as u64;
        for _ in 0..256 {
            acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        }
        std::hint::black_box(acc)
    }

    /// One item of a fill of `n` that takes more than 5 ms together. The
    /// system clock of a virtual machine can stand still for a third of a
    /// millisecond, so a shorter fill can seem to take no time.
    fn long_span_test_item(i: usize, n: usize) -> u64 {
        (0..100_000 / n).fold(0, |acc, _| acc ^ span_test_item(i))
    }

    /// Check that the one span a fill recorded against `site` arrived in
    /// nanoseconds, given the wall time measured around the fill and the
    /// interval from its first item's start to its last item's end,
    /// which the span encloses.
    ///
    /// A span past twice the wall time is counter ticks, which run at
    /// over two a nanosecond on every host this runs on. A span under
    /// half the inner interval is the conversion applied twice. Losing
    /// the core inside the fill lengthens all three alike, and a stall
    /// outside it only widens the ceiling.
    fn assert_span_in_nanoseconds(
        site: &crate::sched::call_site::CallSiteState,
        rate_16: u64,
        wall_ns: u64,
        inner_ns: u64,
    ) {
        assert_eq!(
            site.leaf_count(),
            1,
            "a fill that cannot promote records one span"
        );
        let span_ns = site.leaf_sum_ns();
        assert!(
            span_ns <= wall_ns.saturating_mul(2),
            "a {span_ns} ns span inside {wall_ns} ns of wall time, with the counter at \
             {rate_16} sixteenths of a tick a nanosecond: the span is in counter ticks"
        );
        assert!(
            span_ns >= inner_ns / 2,
            "a {span_ns} ns span around {inner_ns} ns of items, with the counter at \
             {rate_16} sixteenths of a tick a nanosecond: the span was converted twice"
        );
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn a_rate_read_over_the_shortest_span_agrees_with_timed_spins() {
        // While other tests use every core, an interruption moves either
        // reading, so both are taken again until they agree.
        let limit = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            let read = tsc_rate_since(ClockStamp::now());
            let wall_start = std::time::Instant::now();
            let tsc_start = read_tsc();
            while wall_start.elapsed() < std::time::Duration::from_millis(1) {
                std::hint::spin_loop();
            }
            let ticks = read_tsc().wrapping_sub(tsc_start);
            let nanos = wall_start.elapsed().as_nanos() as u64;
            let timed = ticks.saturating_mul(16) / nanos;
            if read.abs_diff(timed) <= 2 {
                break;
            }
            assert!(
                std::time::Instant::now() < limit,
                "the stamps read {read} sixteenths and a timed spin {timed}, more than rounding apart"
            );
        }
    }

    #[test]
    fn a_pool_start_leaves_the_counters_rate_installed() {
        let arena = crate::sched::arena_local::LocalArena::new(1);
        let installed = TSC_PER_NS_16.load(std::sync::atomic::Ordering::Relaxed);
        assert_ne!(installed, 0, "a dispatch into this pool must find the rate stored");
        drop(arena);
    }

    #[test]
    fn the_first_rate_stored_is_kept() {
        let standing = tsc_per_ns_16();
        assert_eq!(install_tsc_rate(standing + 1), standing);
        assert_eq!(tsc_per_ns_16(), standing);
    }

    #[test]
    fn a_heartbeat_span_gets_to_its_site_in_nanoseconds() {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Twice MIN_LEAF_ITEMS, so fewer than that remain after the
        // first poll and the fill cannot promote: it records one span,
        // the whole fill, timed on the counter.
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);
        let plan = JobPlan::new(6, 1).with_site(site);
        // A first read of the rate can spin, which would otherwise land
        // inside the wall time below.
        let rate_16 = tsc_per_ns_16();
        let n = 2 * MIN_LEAF_ITEMS;
        let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
        buf.resize_with(n, std::mem::MaybeUninit::uninit);
        let base = std::time::Instant::now();
        let first_ns = AtomicU64::new(0);
        let last_ns = AtomicU64::new(0);
        let item = |i: usize| {
            if i == 0 {
                first_ns.store(base.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let out = long_span_test_item(i, n);
            if i == n - 1 {
                last_ns.store(base.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            out
        };
        let t0 = std::time::Instant::now();
        heartbeat_fill(&plan, &mut buf[..], 0, &item);
        let wall_ns = t0.elapsed().as_nanos() as u64;
        let inner_ns = last_ns.load(Ordering::Relaxed) - first_ns.load(Ordering::Relaxed);
        assert_span_in_nanoseconds(&SITE, rate_16, wall_ns, inner_ns);
    }

    #[test]
    fn a_heartbeat_site_of_unreadably_short_leaves_takes_slaw_at_any_size() {
        use crate::sched::call_site::{CallSiteState, PolicyArm};
        // Sixteen leaves of 200 ns: timed, and too short for a spread.
        static SHORT: CallSiteState = CallSiteState::new();
        SHORT.record_batch_site_only(16 * 200, 0, 16, 0, 0);
        assert_eq!(SHORT.cv2_per_mille(), None);
        let big = 4 * HEARTBEAT_GATE_ITEMS;
        assert_eq!(
            heartbeat_arm(&SHORT, SHORT.cv2_per_mille(), big),
            PolicyArm::Default
        );

        // A site with no leaves yet still takes the item-count gate.
        static FRESH: CallSiteState = CallSiteState::new();
        assert_eq!(heartbeat_arm(&FRESH, None, big), PolicyArm::Alternative);
        assert_eq!(
            heartbeat_arm(&FRESH, None, HEARTBEAT_GATE_ITEMS - 1),
            PolicyArm::Default
        );
    }

    #[test]
    fn a_token_bucket_span_gets_to_its_site_in_nanoseconds() {
        use std::sync::atomic::{AtomicU64, Ordering};
        // Fewer items than one poll interval and no tokens, so the fill
        // checks neither trip and cannot promote: it records one span,
        // the whole fill, timed on the counter.
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);
        let plan = JobPlan::new(6, 1).with_site(site);
        let rate_16 = tsc_per_ns_16();
        let n = POLL_MASK;
        let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
        buf.resize_with(n, std::mem::MaybeUninit::uninit);
        let base = std::time::Instant::now();
        let first_ns = AtomicU64::new(0);
        let last_ns = AtomicU64::new(0);
        let item = |i: usize| {
            if i == 0 {
                first_ns.store(base.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            let out = long_span_test_item(i, n);
            if i == n - 1 {
                last_ns.store(base.elapsed().as_nanos() as u64, Ordering::Relaxed);
            }
            out
        };
        let t0 = std::time::Instant::now();
        token_bucket_fill(&plan, &mut buf[..], 0, &item, &|_: usize| 0u32);
        let wall_ns = t0.elapsed().as_nanos() as u64;
        let inner_ns = last_ns.load(Ordering::Relaxed) - first_ns.load(Ordering::Relaxed);
        assert_span_in_nanoseconds(&SITE, rate_16, wall_ns, inner_ns);
    }

    /// Check that `site` has `spans` spans of `items` items each and
    /// nothing else, and that they got to it with their item counts:
    /// the site has a per-item mean, and it is the site's summed time
    /// over every item the spans covered. Spans recorded without their
    /// items leave a site with only spans with no item count, and no
    /// per-item mean at all.
    fn assert_spans_carry_items(
        site: &crate::sched::call_site::CallSiteState,
        spans: u64,
        items: u64,
    ) {
        assert_eq!(
            site.leaf_count(),
            spans,
            "each fill that cannot promote records one span"
        );
        let per_item = site
            .per_item_ns()
            .expect("spans that record their items give the site a per-item mean");
        let covered = spans * items;
        let sum_ns = site.leaf_sum_ns();
        assert!(
            per_item.abs_diff(sum_ns / covered) <= 1,
            "{per_item} ns an item from {sum_ns} ns over {covered} items: the spans' time is \
             not divided by the items they covered"
        );
    }

    #[test]
    fn a_span_records_the_items_it_covered() {
        use crate::sched::call_site::{CallSiteState, SiteRef};
        // Four fills or passes at each site, none able to promote or
        // split, so each site has four spans and nothing else.
        const SPANS: u64 = 4;

        // More than MIN_LEAF_ITEMS, so the fill polls, and fewer than
        // twice that remain after its first poll, so it cannot promote.
        static HEARTBEAT: CallSiteState = CallSiteState::new();
        let plan = JobPlan::new(6, 1).with_site(SiteRef::new(&HEARTBEAT));
        let n = 2 * MIN_LEAF_ITEMS;
        for _ in 0..SPANS {
            let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
            buf.resize_with(n, std::mem::MaybeUninit::uninit);
            heartbeat_fill(&plan, &mut buf[..], 0, &span_test_item);
        }
        assert_spans_carry_items(&HEARTBEAT, SPANS, n as u64);

        // At most MIN_LEAF_ITEMS, the fill's serial branch.
        static SERIAL: CallSiteState = CallSiteState::new();
        let plan = JobPlan::new(6, 1).with_site(SiteRef::new(&SERIAL));
        let n = MIN_LEAF_ITEMS;
        for _ in 0..SPANS {
            let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
            buf.resize_with(n, std::mem::MaybeUninit::uninit);
            heartbeat_fill(&plan, &mut buf[..], 0, &span_test_item);
        }
        assert_spans_carry_items(&SERIAL, SPANS, n as u64);

        // Fewer items than one poll interval and no tokens, so the
        // bucket's fill checks neither trip.
        static BUCKET: CallSiteState = CallSiteState::new();
        let plan = JobPlan::new(6, 1).with_site(SiteRef::new(&BUCKET));
        let n = POLL_MASK;
        for _ in 0..SPANS {
            let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
            buf.resize_with(n, std::mem::MaybeUninit::uninit);
            token_bucket_fill(&plan, &mut buf[..], 0, &span_test_item, &|_: usize| 0u32);
        }
        assert_spans_carry_items(&BUCKET, SPANS, n as u64);

        // An input no longer than the chunk, the whole-input pass.
        static FIXED: CallSiteState = CallSiteState::new();
        let plan = JobPlan::new(6, 1).with_site(SiteRef::new(&FIXED));
        let n = 64;
        for _ in 0..SPANS {
            let mut v: Vec<u64> = (0..n as u64).collect();
            for_each_fixed_chunk(&plan, &mut v, n, |slice| {
                for x in slice.iter_mut() {
                    *x = span_test_item(*x as usize);
                }
            });
        }
        assert_spans_carry_items(&FIXED, SPANS, n as u64);
    }

    #[test]
    fn a_token_bucket_fill_with_no_tokens_promotes_once_a_quantum_has_passed() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        // Items light enough that one poll window of POLL_MASK + 1 of
        // them takes a small part of a quantum, and enough of them that
        // the whole fill takes many quanta. With no tokens the time
        // trip is the only way out of the serial prefix.
        let item = |i: usize| {
            let mut acc = i as u64;
            for _ in 0..32 {
                acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
            }
            std::hint::black_box(acc)
        };
        let n = 1usize << 16;
        // The filler reads an item's tokens only while it fills
        // serially, so the count of reads is the serial prefix's length.
        let asked = AtomicUsize::new(0);
        let tokens = |_: usize| {
            asked.fetch_add(1, Ordering::Relaxed);
            0u32
        };
        let plan = JobPlan::new(6, 1);
        let mut buf: Vec<std::mem::MaybeUninit<u64>> = Vec::with_capacity(n);
        buf.resize_with(n, std::mem::MaybeUninit::uninit);
        token_bucket_fill(&plan, &mut buf[..], 0, &item, &tokens);
        let serial = asked.load(Ordering::Relaxed);
        assert!(
            serial < n,
            "a fill of {n} items with no tokens stayed serial throughout: the time trip never \
             fired, so it is not counting from the span's start"
        );
        for (i, slot) in buf.iter().enumerate() {
            // SAFETY: the fill writes every slot, the serial prefix
            // directly and the promoted tail through collect_inner.
            assert_eq!(unsafe { slot.assume_init_read() }, item(i));
        }
    }

    #[test]
    fn the_heartbeat_quantum_is_its_stated_nanoseconds_once_the_rate_is_known() {
        // Measures the counter's rate unless this process already has,
        // after which the quantum is taken from it.
        let rate_16 = tsc_per_ns_16();
        let ticks = heartbeat_ticks();
        let (nanos, _) = LocalLeafBuffer::as_nanos(ticks, 0);
        assert!(
            nanos.abs_diff(HEARTBEAT_NS) <= HEARTBEAT_NS / 100,
            "the quantum is {ticks} ticks, {nanos} ns through the leaf path's conversion at \
             {rate_16} sixteenths of a tick a nanosecond, where it is stated as {HEARTBEAT_NS} ns"
        );
    }

    #[test]
    fn for_each_chunk_propagates_panic() {
        let mut v: Vec<u32> = (0..1000).collect();
        let plan = JobPlan::new(6, 1000);
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            for_each_chunk(&plan, &mut v, |slice| {
                if slice.first() == Some(&0) {
                    panic!("intentional panic from first chunk");
                }
                for x in slice {
                    *x += 1;
                }
            });
        }));
        assert!(r.is_err(), "panic in any chunk must propagate to caller");
    }

    #[test]
    fn par_map_in_place_touches_every_element() {
        let mut items: Vec<u64> = (0..256).map(|i| i as u64).collect();
        let plan = JobPlan::new(8, 256);
        par_map_in_place(&plan, &mut items, |b| *b = b.wrapping_mul(3));
        for (i, &b) in items.iter().enumerate() {
            assert_eq!(b, (i as u64).wrapping_mul(3));
        }
    }

    #[test]
    fn par_zip_apply_pairs_lhs_and_rhs_by_index() {
        let mut lhs: Vec<u64> = (0..1024).collect();
        let rhs: Vec<u64> = (0..1024).map(|i| i * 7).collect();
        let plan = JobPlan::new(8, 1024);
        par_zip_apply(&plan, &mut lhs, &rhs, |a, b| *a = a.wrapping_add(*b));
        for (i, &value) in lhs.iter().enumerate().take(1024) {
            let expected = (i as u64).wrapping_add((i as u64) * 7);
            assert_eq!(value, expected, "index {i}");
        }
    }

    #[test]
    #[should_panic(expected = "matching slice lengths")]
    fn par_zip_apply_panics_on_mismatched_lengths() {
        let mut lhs: Vec<u64> = vec![0; 10];
        let rhs: Vec<u64> = vec![0; 20];
        let plan = JobPlan::new(8, 10);
        par_zip_apply(&plan, &mut lhs, &rhs, |_a, _b| {});
    }

    #[test]
    fn par_zip_apply_empty_is_noop() {
        let mut lhs: Vec<u64> = Vec::new();
        let rhs: Vec<u64> = Vec::new();
        let plan = JobPlan::new(8, 0);
        par_zip_apply(&plan, &mut lhs, &rhs, |_a, _b| panic!("must not run"));
        assert!(lhs.is_empty());
    }

    /// A site that no other test uses.
    fn fresh_site() -> crate::sched::call_site::SiteRef {
        use crate::sched::call_site::{CallSiteState, SiteRef};
        SiteRef::new(Box::leak(Box::new(CallSiteState::new())))
    }

    /// Runs an entry over `n` items with a body that calls `item` for each.
    type Entry = fn(&JobPlan, usize, &(dyn Fn() + Sync));

    /// Every entry that sets its own leaves, and whether foreground work
    /// stops its background dispatches.
    const ENTRIES: [(&str, bool, Entry); 16] = [
        ("for_each_chunk", false, |plan, n, item| {
            for_each_chunk(plan, &mut vec![0u8; n], |chunk| chunk.iter().for_each(|_| item()));
        }),
        ("for_each_chunk_min_leaf", false, |plan, n, item| {
            let each = |chunk: &mut [u8]| chunk.iter().for_each(|_| item());
            for_each_chunk_min_leaf(plan, &mut vec![0u8; n], 1, each);
        }),
        ("for_each_fixed_chunk", false, |plan, n, item| {
            let each = |chunk: &mut [u8]| chunk.iter().for_each(|_| item());
            for_each_fixed_chunk(plan, &mut vec![0u8; n], 1, each);
        }),
        ("for_each_chunk_triple", false, |plan, n, item| {
            let (a, b) = (vec![0u8; n], vec![0u8; n]);
            let each = |chunk: &mut [u8], _: &[u8], _: &[u8]| chunk.iter().for_each(|_| item());
            for_each_chunk_triple(plan, &mut vec![0u8; n], &a, &b, each);
        }),
        ("for_each_chunk_triple_min_leaf", false, |plan, n, item| {
            let (a, b) = (vec![0u8; n], vec![0u8; n]);
            let each = |chunk: &mut [u8], _: &[u8], _: &[u8]| chunk.iter().for_each(|_| item());
            for_each_chunk_triple_min_leaf(plan, &mut vec![0u8; n], &a, &b, 1, each);
        }),
        ("for_each_chunk_indexed", true, |plan, n, item| {
            let each = |_: usize, chunk: &mut [u8]| chunk.iter().for_each(|_| item());
            for_each_chunk_indexed(plan, &mut vec![0u8; n], each);
        }),
        ("for_each_chunk_indexed_min_leaf", true, |plan, n, item| {
            let each = |_: usize, chunk: &mut [u8]| chunk.iter().for_each(|_| item());
            for_each_chunk_indexed_min_leaf(plan, &mut vec![0u8; n], 1, each);
        }),
        ("for_each_indexed", true, |plan, n, item| for_each_indexed(plan, n, 1, |_| item())),
        ("for_each_chunk_ref", true, |plan, n, item| {
            for_each_chunk_ref(plan, &vec![0u8; n], 1, |_, _| item());
        }),
        ("collect_indexed", false, |plan, n, item| {
            assert_eq!(collect_indexed(plan, n, 1, |_| item()).len(), n);
        }),
        ("collect_indexed_heartbeat", false, |plan, n, item| {
            assert_eq!(collect_indexed_heartbeat(plan, n, |_| item()).len(), n);
        }),
        ("collect_indexed_token_bucket", false, |plan, n, item| {
            assert_eq!(collect_indexed_token_bucket(plan, n, |_| 1, |_| item()).len(), n);
        }),
        ("collect_indexed_tiny_tasks", false, |plan, n, item| {
            assert_eq!(collect_indexed_tiny_tasks(plan, n, |_| item()).len(), n);
        }),
        ("reduce_chunks", false, |plan, n, item| {
            let fold = |sum: usize, chunk: &[u8]| {
                chunk.iter().for_each(|_| item());
                sum + chunk.len()
            };
            assert_eq!(reduce_chunks(plan, &vec![0u8; n], || 0, fold, |a, b| a + b), n);
        }),
        ("par_map_in_place", false, |plan, n, item| {
            par_map_in_place(plan, &mut vec![0u8; n], |_| item());
        }),
        ("par_zip_apply", false, |plan, n, item| {
            par_zip_apply(plan, &mut vec![0u8; n], &vec![0u8; n], |_, _| item());
        }),
    ];

    /// Items that wait for each other.
    #[derive(Default)]
    struct Meeting {
        arrived: std::sync::atomic::AtomicUsize,
    }

    impl Meeting {
        /// One item. It ends once `together` items have started, or after
        /// `limit`.
        fn item(&self, together: usize, limit: std::time::Duration) {
            let began = std::time::Instant::now();
            self.arrived.fetch_add(1, Ordering::SeqCst);
            while !self.took_place(together) && began.elapsed() < limit {
                std::thread::yield_now();
            }
            if !self.took_place(together) {
                self.arrived.fetch_sub(1, Ordering::SeqCst);
            }
        }

        /// Whether `together` items were in flight at one time.
        fn took_place(&self, together: usize) -> bool {
            self.arrived.load(Ordering::SeqCst) >= together
        }
    }

    #[test]
    fn every_entry_runs_long_items_at_the_same_time() {
        if global_local_arena().total_workers() < 2 {
            return;
        }
        let limit = std::time::Duration::from_millis(20);
        let cases = [("a new line", 100, 0), ("many after short ones", 100, 200), ("few after short ones", 8, 200)];
        let mut one_by_one = Vec::new();
        for (name, _, run) in ENTRIES {
            for (case, n, short_calls) in cases {
                let plan = JobPlan::new(6, n as u32).with_site(fresh_site());
                for _call in 0..short_calls {
                    run(&plan, n, &|| {});
                }
                let meeting = Meeting::default();
                run(&plan, n, &|| meeting.item(2, limit));
                if !meeting.took_place(2) {
                    one_by_one.push(format!("{name}, {case}"));
                }
            }
        }
        assert!(one_by_one.is_empty(), "these ran one item after the other: {one_by_one:?}");
    }

    /// When a line's items usually take long, the calling thread does not run
    /// the first one before the pool gets the others.
    #[test]
    fn two_long_items_start_together_where_items_usually_take_long() {
        if global_local_arena().total_workers() < 2 {
            return;
        }
        let limit = std::time::Duration::from_secs(20);
        let long_ns = 100 * host_dispatch_profile().collapse_threshold_ns;
        let profile = crate::dispatch_profile::DispatchProfile::PortBound;
        for (name, _, run) in ENTRIES {
            let site = fresh_site();
            for _leaf in 0..4 {
                record_leaf_span_ns(Some(site), long_ns, 1);
            }
            let plan = JobPlan::set_profile(6, 2, profile).with_site(site);
            assert!(!plan.use_smt, "a plan whose items need not start at once");
            let meeting = Meeting::default();
            run(&plan, 2, &|| meeting.item(2, limit));
            assert!(meeting.took_place(2), "{name} ran one item after the other");
        }
    }

    /// Every test of a process would see the pinned dispatch cost, so the
    /// check runs in a child of this binary.
    #[test]
    fn long_items_have_a_leaf_for_each_worker_where_many_usually_take_long_together() {
        let child = "sched::par_iter::tests::\
                     long_items_have_a_leaf_for_each_worker_where_many_usually_take_long_together_child";
        let this_binary = std::env::current_exe().expect("this test binary's path");
        let output = std::process::Command::new(this_binary)
            .args([child, "--exact", "--nocapture", "--test-threads=1"])
            .env("FLYNNEL_HOST_PROFILE_NS", "3600,3600,3200")
            .output()
            .expect("the child starts");
        let stdout = String::from_utf8_lossy(&output.stdout);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "the child failed:\n{stdout}\n{stderr}");
        assert!(stdout.contains("1 passed"), "the child ran its one test:\n{stdout}");
    }

    /// The body that the test above runs in its child. It returns at once in
    /// a process without a pinned dispatch cost.
    ///
    /// The pool gets a whole call of many items that usually take long
    /// together. The items of one call can take much longer than usual, and
    /// then a leaf for each worker keeps them off a few threads.
    #[test]
    fn long_items_have_a_leaf_for_each_worker_where_many_usually_take_long_together_child() {
        let Some(pinned) = pinned_host_profile() else {
            return;
        };
        let workers = global_local_arena().total_workers();
        if !(2..=MIN_LEAF_ITEMS).contains(&workers) {
            return;
        }
        // The usual time of all items is three dispatches, so by that time
        // alone the call has four leaves or fewer.
        let together = workers.min(8);
        let limit = std::time::Duration::from_millis(20);
        let usual_ns = 3 * pinned.dispatch_cost_ns;
        for (name, _, run) in ENTRIES {
            let site = fresh_site();
            for _leaf in 0..4 {
                record_leaf_span_ns(Some(site), usual_ns, MIN_LEAF_ITEMS as u64);
            }
            let plan = JobPlan::new(6, MIN_LEAF_ITEMS as u32).with_site(site);
            let meeting = Meeting::default();
            run(&plan, MIN_LEAF_ITEMS, &|| meeting.item(together, limit));
            assert!(meeting.took_place(together), "{name} ran its items on a few threads");
        }
    }

    #[test]
    fn units_that_each_have_a_worker_start_together_where_items_are_usually_short() {
        const UNITS: usize = 4;
        if global_local_arena().total_workers() < UNITS {
            return;
        }
        assert!(host_dispatch_profile().dispatch_cost_ns > 0, "leaves are sized by the measured cost");
        let limit = std::time::Duration::from_secs(20);
        let profile = crate::dispatch_profile::DispatchProfile::LatencyBound;
        for (name, _, run) in ENTRIES {
            if !["for_each_fixed_chunk", "par_map_in_place", "par_zip_apply"].contains(&name) {
                continue;
            }
            let site = fresh_site();
            for _leaf in 0..4 {
                record_leaf_span_ns(Some(site), 1_000_000, 1_000_000);
            }
            let plan = JobPlan::set_profile(6, UNITS as u32, profile).with_site(site);
            let meeting = Meeting::default();
            run(&plan, UNITS, &|| meeting.item(UNITS, limit));
            assert!(meeting.took_place(UNITS), "{name} put two units into one job");
        }
    }

    #[test]
    fn foreground_work_stops_the_background_dispatches_of_the_indexed_entries_only() {
        use std::sync::atomic::AtomicUsize;
        let node = global_local_arena().node_arc(None);
        let _foreground = node.sleep.note_unslotted_foreground();
        for (name, stops, run) in ENTRIES {
            for (n, caller_runs) in [(100usize, true), (5_000, true), (100, false), (5_000, false)] {
                let ran = AtomicUsize::new(0);
                let plan = JobPlan::new(6, n as u32).in_background().with_site(fresh_site());
                run(&plan.with_caller_runs(caller_runs), n, &|| {
                    ran.fetch_add(1, Ordering::Relaxed);
                });
                let expected = if stops { 0 } else { n };
                let case = format!("{name} over {n} items, caller_runs {caller_runs}");
                assert_eq!(ran.load(Ordering::Relaxed), expected, "{case}");
                if stops {
                    assert!(last_background_stopped(), "{case}");
                }
            }
        }
    }

    /// Whether a test that repeats `n` items in many ways runs them here.
    /// Miri interprets every item, so it runs the short lists alone.
    fn fits_miri(n: usize) -> bool {
        !cfg!(miri) || n <= 300
    }

    #[test]
    fn a_plan_that_turns_off_caller_runs_keeps_every_item_off_the_calling_thread() {
        use std::sync::atomic::AtomicUsize;
        let caller = std::thread::current().id();
        let (ran, here) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let item = || {
            ran.fetch_add(1, Ordering::Relaxed);
            if std::thread::current().id() == caller {
                here.fetch_add(1, Ordering::Relaxed);
            }
        };
        for (name, _, run) in ENTRIES {
            for n in [1usize, 8, 100, 20_000, 120_000].into_iter().filter(|n| fits_miri(*n)) {
                for stated_ns in [None, Some(1), Some(10_000)] {
                    let mut plan = JobPlan::new(6, n as u32).with_site(fresh_site());
                    if let Some(ns) = stated_ns {
                        plan = plan.with_estimated_per_item_ns(ns);
                    }
                    run(&plan.with_caller_runs(false), n, &item);
                    let case = format!("{name} over {n} items, {stated_ns:?} ns stated");
                    assert_eq!(ran.swap(0, Ordering::Relaxed), n, "{case}");
                    assert_eq!(here.swap(0, Ordering::Relaxed), 0, "on the calling thread: {case}");
                }
            }
        }

        let short = JobPlan::new(0, 100).with_caller_runs(false);
        crate::sched::join(&short, item, item);
        crate::sched::k_join_with_plan::<2, _, _, _, _>(&short, item, item);
        assert_eq!(ran.swap(0, Ordering::Relaxed), 4);
        assert_eq!(here.load(Ordering::Relaxed), 0, "a join on the calling thread");

        let one: Vec<Box<dyn FnOnce() -> std::thread::ThreadId + Send>> =
            vec![Box::new(|| std::thread::current().id())];
        assert_ne!(crate::sched::cooperative_join_n(&short, one), [caller]);
    }

    #[test]
    fn fixed_chunks_have_the_given_size_and_start_at_its_multiples() {
        use std::sync::atomic::AtomicUsize;
        let sizes = [(10, 3), (64, 64), (65, 64), (200, 1), (1_000, 7), (5_000, 97), (20_000, 977), (30_000, 64)];
        for (n, chunk) in sizes.into_iter().filter(|(n, _)| fits_miri(*n)) {
            for stated_ns in [None, Some(1), Some(10_000)] {
                let mut plan = JobPlan::new(6, n as u32).with_site(fresh_site());
                if let Some(ns) = stated_ns {
                    plan = plan.with_estimated_per_item_ns(ns);
                }
                for call in 0..6 {
                    let case = format!("{n} items, {chunk} in a chunk, {stated_ns:?}, call {call}");
                    let mut items: Vec<(usize, u32)> = (0..n).map(|i| (i, 0)).collect();
                    let wrong = AtomicUsize::new(0);
                    for_each_fixed_chunk(&plan, &mut items, chunk, |part| {
                        let first = part[0].0;
                        let in_order = part.iter().enumerate().all(|(k, item)| item.0 == first + k);
                        if first % chunk != 0 || part.len() != chunk.min(n - first) || !in_order {
                            wrong.fetch_add(1, Ordering::Relaxed);
                        }
                        part.iter_mut().for_each(|item| item.1 += 1);
                    });
                    assert_eq!(wrong.load(Ordering::Relaxed), 0, "chunks of another shape: {case}");
                    assert!(items.iter().all(|item| item.1 == 1), "every item runs once: {case}");
                }
            }
        }
    }

    #[test]
    fn in_a_first_call_a_group_of_a_dispatch_or_longer_is_a_leaf_of_its_own() {
        let plan = JobPlan::new(4, 1_000_000).with_site(fresh_site());
        assert!(host_dispatch_profile().dispatch_cost_ns > 0, "the profile is measured");
        let leaf = |group: usize, item_ns: u32| {
            LeafSize::of_rest(&plan, 1_000_000, group, item_ns, 2).items(&plan)
        };
        assert_eq!(leaf(1, 1_000_000_000), 1, "items of a second");
        assert_eq!(leaf(1_000_000_000, 1), 1, "groups of a second");
        assert!(leaf(1, 1) > 1, "items of a nanosecond share a leaf");
    }

    #[test]
    fn a_reduction_gathers_short_items_and_keeps_long_ones_apart() {
        assert!(host_dispatch_profile().dispatch_cost_ns > 0, "the profile is measured");
        let leaf = |stated_ns: u32| {
            let plan = JobPlan::new(4, 100_000).with_estimated_per_item_ns(stated_ns);
            LeafSize::of_a_reduction(&plan, MIN_LEAF_ITEMS).items(&plan)
        };
        assert_eq!(leaf(1), MIN_LEAF_ITEMS, "items of a nanosecond");
        assert_eq!(leaf(1_000_000_000), 1, "items of a second");
    }

    #[test]
    fn a_first_call_measures_a_group_only_when_there_are_many() {
        let plan = JobPlan::new(4, 2_048).with_site(fresh_site());
        let walk = Walk::groups(64);
        assert!(!walk.measures(&plan, 5 * 64, 4), "four workers would wait for one of five groups");
        assert!(walk.measures(&plan, 32 * 64, 4));
    }

    #[test]
    fn a_reduction_folds_each_item_once_into_a_fresh_value_and_keeps_the_order() {
        for n in [1usize, 2, 40, 300, 20_000].into_iter().filter(|n| fits_miri(*n)) {
            let items: Vec<u32> = (0..n as u32).collect();
            for stated_ns in [None, Some(1), Some(50_000)] {
                let mut plan = JobPlan::new(6, n as u32).with_site(fresh_site());
                if let Some(ns) = stated_ns {
                    plan = plan.with_estimated_per_item_ns(ns);
                }
                for call in 0..6 {
                    let fold = |before: Vec<u32>, chunk: &[u32]| {
                        assert!(before.is_empty(), "each fold starts from a value of init");
                        chunk.to_vec()
                    };
                    let join = |mut left: Vec<u32>, right: Vec<u32>| {
                        left.extend(right);
                        left
                    };
                    let joined = reduce_chunks(&plan, &items, Vec::new, fold, join);
                    assert_eq!(joined, items, "{n} items, {stated_ns:?}, call {call}");
                }
            }
        }
    }

    #[test]
    fn a_stated_time_counts_for_every_item_of_a_read_only_chunk() {
        if global_local_arena().total_workers() < 2 {
            return;
        }
        // Four chunks of 10,000 items at 100 ns, which is 4 ms of work. Four
        // items at that time would be too short for the pool.
        let items = vec![0u8; 40_000];
        let plan = JobPlan::new(6, 40_000).with_estimated_per_item_ns(100).with_site(fresh_site());
        let meeting = Meeting::default();
        for_each_chunk_ref(&plan, &items, 10_000, |_, chunk| {
            assert_eq!(chunk.len(), 10_000);
            meeting.item(2, std::time::Duration::from_secs(20));
        });
        assert!(meeting.took_place(2), "the chunks ran one after the other");
    }

    #[test]
    fn for_each_indexed_visits_every_index_exactly_once() {
        let n = 10_000usize;
        let seen: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        let plan = JobPlan::new(6, n as u32);
        for_each_indexed(&plan, n, 1, |i| {
            seen[i].fetch_add(1, Ordering::Relaxed);
        });
        for (i, s) in seen.iter().enumerate() {
            assert_eq!(s.load(Ordering::Relaxed), 1, "index {i} visited {} times", s.load(Ordering::Relaxed));
        }
    }

    #[test]
    fn for_each_indexed_empty_is_noop() {
        let plan = JobPlan::new(6, 0);
        for_each_indexed(&plan, 0, 1, |_| panic!("must not run"));
    }

    #[test]
    fn for_each_chunk_ref_tiles_the_slice_once_at_the_requested_width() {
        let n = 4_099usize;
        let width = 64usize;
        let v: Vec<u32> = (0..n as u32).collect();
        let seen: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
        use std::sync::atomic::AtomicUsize;
        // One slot per tile, each written by the one chunk that covers
        // it, so nothing contends and nothing needs a lock. The length
        // is stored plus one, which leaves zero meaning never covered
        // and lets a tile claimed twice be caught where it happens
        // rather than inferred afterward from a list that still
        // sorts.
        let tiles = n.div_ceil(width);
        let lens: Vec<AtomicUsize> = (0..tiles).map(|_| AtomicUsize::new(0)).collect();
        let plan = JobPlan::new(6, n as u32);
        for_each_chunk_ref(&plan, &v, width, |start, chunk| {
            assert_eq!(start % width, 0, "chunk at {start} does not begin a tile");
            let prior = lens[start / width].swap(chunk.len() + 1, Ordering::Relaxed);
            assert_eq!(prior, 0, "tile {} was covered twice", start / width);
            for (k, &x) in chunk.iter().enumerate() {
                assert_eq!(x as usize, start + k, "chunk at {start} holds the wrong items");
                seen[start + k].fetch_add(1, Ordering::Relaxed);
            }
        });
        for (i, s) in seen.iter().enumerate() {
            assert_eq!(s.load(Ordering::Relaxed), 1, "item {i} covered {} times", s.load(Ordering::Relaxed));
        }
        for (k, slot) in lens.iter().enumerate() {
            let stored = slot.load(Ordering::Relaxed);
            assert_ne!(stored, 0, "tile {k} was never covered");
            let expected = if k + 1 == tiles { n - k * width } else { width };
            assert_eq!(stored - 1, expected, "chunk {k} has the wrong width");
        }
    }

    #[test]
    fn for_each_chunk_ref_empty_is_noop() {
        let v: Vec<u32> = Vec::new();
        let plan = JobPlan::new(6, 0);
        for_each_chunk_ref(&plan, &v, 16, |_, _| panic!("must not run"));
    }

    /// A worker cap of one runs the body on the calling thread at every
    /// data-parallel entry, each named here and each run under a plan
    /// that has its own per-item estimate and under one that does
    /// not, since several entries branch on the estimate first.
    #[test]
    fn a_worker_cap_of_one_keeps_every_entry_on_the_calling_thread() {
        use std::sync::atomic::AtomicUsize;
        let caller = std::thread::current().id();
        // Counters rather than the thread ids themselves: the assertion
        // is that no body ran anywhere but here, and a count shows it.
        let bodies = AtomicUsize::new(0);
        let elsewhere = AtomicUsize::new(0);
        let note = || {
            bodies.fetch_add(1, Ordering::Relaxed);
            if std::thread::current().id() != caller {
                elsewhere.fetch_add(1, Ordering::Relaxed);
            }
        };
        let n = 4096usize;
        let a: Vec<u32> = vec![1; n];
        let b: Vec<u32> = vec![2; n];
        let estimated = JobPlan::new(6, n as u32).with_workers(1).with_estimated_per_item_ns(5_000);
        let bare = JobPlan::new(6, n as u32).with_workers(1);

        let mut ran = 0usize;
        let mut idle: Vec<String> = Vec::new();
        let mut left: Vec<String> = Vec::new();
        for (label, plan) in [("estimated", &estimated), ("bare", &bare)] {
            let entries: [(&str, &dyn Fn()); 16] = [
                ("for_each_chunk", &|| {
                    let mut v = a.clone();
                    for_each_chunk(plan, &mut v, |c| {
                        note();
                        c.iter_mut().for_each(|x| *x += 1);
                    });
                }),
                ("for_each_chunk_min_leaf", &|| {
                    let mut v = a.clone();
                    for_each_chunk_min_leaf(plan, &mut v, 1, |c| {
                        note();
                        c.iter_mut().for_each(|x| *x += 1);
                    });
                }),
                ("for_each_fixed_chunk", &|| {
                    let mut v = a.clone();
                    for_each_fixed_chunk(plan, &mut v, 64, |c| {
                        note();
                        c.iter_mut().for_each(|x| *x += 1);
                    });
                }),
                ("for_each_chunk_triple", &|| {
                    let mut out = vec![0u32; n];
                    for_each_chunk_triple(plan, &mut out, &a, &b, |o, x, y| {
                        note();
                        for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
                            *o = x + y;
                        }
                    });
                    assert_eq!(out[n - 1], 3, "the triple entry still computed its output");
                }),
                ("for_each_chunk_triple_min_leaf", &|| {
                    let mut out = vec![0u32; n];
                    for_each_chunk_triple_min_leaf(plan, &mut out, &a, &b, 1, |o, x, y| {
                        note();
                        for ((o, x), y) in o.iter_mut().zip(x).zip(y) {
                            *o = x + y;
                        }
                    });
                    assert_eq!(out[0], 3, "the triple entry still computed its output");
                }),
                ("for_each_chunk_indexed", &|| {
                    let mut idx = vec![0u32; n];
                    for_each_chunk_indexed(plan, &mut idx, |start, chunk| {
                        note();
                        for (k, slot) in chunk.iter_mut().enumerate() {
                            *slot = (start + k) as u32;
                        }
                    });
                    assert_eq!(idx[n - 1], (n - 1) as u32, "the indexed entry filled its output");
                }),
                ("for_each_chunk_indexed_min_leaf", &|| {
                    let mut idx = vec![0u32; n];
                    for_each_chunk_indexed_min_leaf(plan, &mut idx, 1, |start, chunk| {
                        note();
                        for (k, slot) in chunk.iter_mut().enumerate() {
                            *slot = (start + k) as u32;
                        }
                    });
                    assert_eq!(idx[n - 1], (n - 1) as u32, "the indexed entry filled its output");
                }),
                ("for_each_indexed", &|| {
                    for_each_indexed(plan, n, 1, |_i| note());
                }),
                ("for_each_chunk_ref", &|| {
                    for_each_chunk_ref(plan, &a, 64, |_start, _chunk| note());
                }),
                ("collect_indexed", &|| {
                    let got: Vec<usize> = collect_indexed(plan, n, 1, |i| {
                        note();
                        i
                    });
                    assert_eq!(got[n - 1], n - 1, "collect_indexed kept its order");
                }),
                ("collect_indexed_heartbeat", &|| {
                    let got: Vec<usize> = collect_indexed_heartbeat(plan, n, |i| {
                        note();
                        i
                    });
                    assert_eq!(got[n - 1], n - 1, "the heartbeat collect kept its order");
                }),
                ("collect_indexed_token_bucket", &|| {
                    let got: Vec<usize> = collect_indexed_token_bucket(
                        plan,
                        n,
                        |_i| 1_000,
                        |i| {
                            note();
                            i
                        },
                    );
                    assert_eq!(got[n - 1], n - 1, "the token-bucket collect kept its order");
                }),
                ("collect_indexed_tiny_tasks", &|| {
                    let got: Vec<usize> = collect_indexed_tiny_tasks(plan, n, |i| {
                        note();
                        i
                    });
                    assert_eq!(got[n - 1], n - 1, "the tiny-tasks collect kept its order");
                }),
                ("reduce_chunks", &|| {
                    let sum = reduce_chunks(
                        plan,
                        &a,
                        || 0u64,
                        |acc, s| {
                            note();
                            acc + s.iter().map(|&x| u64::from(x)).sum::<u64>()
                        },
                        |x, y| x + y,
                    );
                    assert_eq!(sum, n as u64, "reduce_chunks folded every element");
                    assert_eq!(last_reduce_chunks_path(), Some(ReduceChunksPath::Caller));
                }),
                ("par_map_in_place", &|| {
                    let mut v = a.clone();
                    par_map_in_place(plan, &mut v, |x| {
                        note();
                        *x += 1;
                    });
                }),
                ("par_zip_apply", &|| {
                    let mut v = a.clone();
                    par_zip_apply(plan, &mut v, &b, |x, y| {
                        note();
                        *x += y;
                    });
                    assert_eq!(v[n - 1], 3, "par_zip_apply paired every index");
                }),
            ];
            for (name, run) in entries {
                let bodies_before = bodies.load(Ordering::Relaxed);
                let elsewhere_before = elsewhere.load(Ordering::Relaxed);
                run();
                ran += 1;
                if bodies.load(Ordering::Relaxed) == bodies_before {
                    idle.push(format!("{name} ({label})"));
                }
                if elsewhere.load(Ordering::Relaxed) != elsewhere_before {
                    left.push(format!("{name} ({label})"));
                }
            }
        }
        assert_eq!(ran, 32, "every entry ran under both plans");
        assert!(idle.is_empty(), "these entries never ran their body: {idle:?}");
        assert!(
            left.is_empty(),
            "a worker cap of one must not leave the caller, and these did: {left:?}"
        );
    }

    /// A body the worker cap put on the calling thread says nothing
    /// about the caller's estimate, so however long it runs it leaves
    /// the site's collapse latch alone. The estimate here would admit
    /// the collapse on its own, and the cap is what put it there.
    #[test]
    fn a_capped_body_past_the_collapse_threshold_leaves_the_latch_alone() {
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = crate::sched::call_site::SiteRef::new(&SITE);
        let limit = inline_collapse_threshold_ns();
        let n = 64usize;
        let mut v = vec![0u64; n];
        let plan = JobPlan::new(6, n as u32)
            .with_site(site)
            .with_workers(1)
            .with_estimated_per_item_ns(1);
        for_each_chunk_indexed_min_leaf(&plan, &mut v, 1, |start, chunk| {
            let t0 = std::time::Instant::now();
            while (t0.elapsed().as_nanos() as u64) <= limit {
                std::hint::spin_loop();
            }
            for (k, slot) in chunk.iter_mut().enumerate() {
                *slot = (start + k) as u64;
            }
        });
        assert_eq!(v[n - 1], (n - 1) as u64, "the capped body ran");
        assert!(
            !SITE.collapse_overran(),
            "a body the cap put on the caller ran past {limit} ns and latched the site"
        );
    }

    /// The caller's own oversubscription factor sets the split
    /// budget, in place of the process-global observer multiplier.
    /// The seed-depth route takes the caller's factor and nobody
    /// else's, so a plan with one seeds that many more leaves and a
    /// plan whose factor came from a profile seeds what the cost model
    /// set.
    #[test]
    fn an_explicit_oversubscription_factor_shifts_the_seed_depth() {
        const ITEMS: usize = 65_536;
        const ITEMS_LOG2: usize = 16;
        const WORKERS: usize = 24;

        // No site, so the hysteresis stabilizer is out of the way and
        // the depth is a function of the plan alone.
        let bare = JobPlan::new(6, ITEMS as u32).with_estimated_per_item_ns(500);
        assert!(!bare.oversubscription_log2_explicit);
        let plain = adaptive_seed_depth(&bare, ITEMS, WORKERS);

        for log2 in 0..=3u8 {
            let pinned = JobPlan::new(6, ITEMS as u32)
                .with_estimated_per_item_ns(500)
                .with_oversubscription_log2(log2);
            assert!(pinned.oversubscription_log2_explicit);
            assert_eq!(
                adaptive_seed_depth(&pinned, ITEMS, WORKERS),
                (plain + log2 as usize).min(ITEMS_LOG2),
                "a factor of {log2} shifts the depth by {log2}",
            );
        }

        // A profile has a factor as a routing default rather than as
        // the caller's opinion, so it leaves the depth where it was.
        let profiled = JobPlan::set_profile(
            6,
            ITEMS as u32,
            crate::dispatch_profile::DispatchProfile::LatencyBound,
        )
        .with_estimated_per_item_ns(500);
        assert!(profiled.oversubscription_log2.is_some());
        assert_eq!(adaptive_seed_depth(&profiled, ITEMS, WORKERS), plain);
    }

    #[test]
    fn an_explicit_oversubscription_factor_sets_the_split_budget() {
        let plan = JobPlan::new(6, 1024);
        assert!(!plan.oversubscription_log2_explicit, "a bare plan defers to the observer");
        let observer = crate::sched::split_observer::split_multiplier() as usize;
        assert_eq!(plan.effective_leaves_per_worker(), observer.max(1));

        for log2 in 0..=3u8 {
            let pinned = JobPlan::new(6, 1024).with_oversubscription_log2(log2);
            assert!(pinned.oversubscription_log2_explicit);
            assert_eq!(pinned.effective_leaves_per_worker(), 1usize << log2,
                "an explicit factor of {log2} means {} leaves per worker", 1usize << log2);
        }

        // A profile sets the factor as a routing default, which still
        // defers to the observer: only the caller's own value wins.
        let profiled = JobPlan::set_profile(
            6, 1024, crate::dispatch_profile::DispatchProfile::LatencyBound);
        assert!(profiled.oversubscription_log2.is_some(), "the profile has a default");
        assert!(!profiled.oversubscription_log2_explicit, "but the caller set nothing");
        assert_eq!(profiled.effective_leaves_per_worker(), observer.max(1));

        // A declared shape is the caller describing the workload, so
        // a factor the shape has counts as theirs. The plan's own
        // field cannot show this: `JobPlan::new` already fills it
        // from the classifier, so the shape's hints are what say
        // whether the shape contributed one.
        use crate::sched::workload_shape::WorkloadShape;
        for shape in [
            WorkloadShape::Streaming,
            WorkloadShape::ProducerFast { burst: 64 },
            WorkloadShape::WorkSteal { n_consumers: 8, batch_size: 1024 },
            WorkloadShape::Cooperative { n_cores: 8 },
            WorkloadShape::VariantRace { n_variants: 3 },
        ] {
            let shaped = JobPlan::new(6, 1024).with_workload_shape(shape);
            match shape.hints().oversubscription_log2 {
                Some(log2) => {
                    assert!(shaped.oversubscription_log2_explicit,
                        "{shape:?} has a factor, so it is the caller's");
                    assert_eq!(shaped.effective_leaves_per_worker(), 1usize << log2,
                        "{shape:?} sets the split budget");
                }
                None => assert!(!shaped.oversubscription_log2_explicit,
                    "{shape:?} has no factor, so the observer still sets it"),
            }
        }
    }

    /// The number of items that take less than the collapse threshold when
    /// each is stated to take a nanosecond, and that fill several leaves.
    fn items_of_a_short_call() -> usize {
        let threshold = host_dispatch_profile().collapse_threshold_ns as usize;
        assert!(threshold > 2 * MIN_LEAF_ITEMS, "a threshold of {threshold} ns");
        (4 * MIN_LEAF_ITEMS).min(threshold - 1)
    }

    #[test]
    fn short_calls_stay_on_the_calling_thread_after_an_overrun() {
        use crate::sched::call_site::{CallSiteState, SiteRef};
        use std::sync::atomic::{AtomicBool, Ordering};
        static SITE: CallSiteState = CallSiteState::new();
        SITE.note_collapsed_body(2, 1);
        let n = items_of_a_short_call();
        let plan = JobPlan::new(0, n as u32)
            .with_site(SiteRef::new(&SITE))
            .with_estimated_per_item_ns(1);
        assert!(!collapses_inline(&plan, n), "the site has overrun");
        let here = std::thread::current().id();
        let mut items = vec![0u8; n];
        let mut stays = || {
            let left = AtomicBool::new(false);
            for_each_chunk(&plan, &mut items, |chunk| {
                left.fetch_or(std::thread::current().id() != here, Ordering::Relaxed);
                chunk.iter_mut().for_each(|x| *x = x.wrapping_add(1));
            });
            !left.load(Ordering::Relaxed)
        };
        let stayed = (0..100).filter(|_call| stays()).count();
        assert!(stayed > 50, "{stayed} of 100 calls ran on the calling thread");
        assert!(items.iter().all(|&x| x == 100), "every call ran every item");
    }

    #[test]
    fn a_collect_with_a_short_stated_time_runs_on_the_calling_thread() {
        let n = items_of_a_short_call();
        let plan = JobPlan::new(0, n as u32).with_estimated_per_item_ns(1);
        let here = std::thread::current().id();
        let stays = || {
            let ran_here = collect_indexed(&plan, n, 1, |_i| std::thread::current().id() == here);
            ran_here.into_iter().all(|ran_here| ran_here)
        };
        let stayed = (0..100).filter(|_call| stays()).count();
        assert!(stayed > 50, "{stayed} of 100 calls ran on the calling thread");
    }

    /// A body admitted inline by an estimate that reads far too low
    /// latches its site, and later calls do not collapse there.
    #[test]
    fn a_collapsed_body_that_overruns_stops_its_site_collapsing() {
        use crate::sched::call_site::{CallSiteState, SiteRef};
        static SITE: CallSiteState = CallSiteState::new();
        let site = SiteRef::new(&SITE);
        let threshold = host_dispatch_profile().collapse_threshold_ns;
        assert!(threshold > 0, "measured by the query above");
        assert!(!SITE.collapse_overran(), "a fresh site has not overrun");

        // One nanosecond an item puts any size under the threshold,
        // while the body sleeps well past it.
        let n = 64usize;
        let mut items = vec![0u8; n];
        let plan = JobPlan::new(0, n as u32)
            .with_site(site)
            .with_estimated_per_item_ns(1);
        assert!(collapses_inline(&plan, n), "the estimate admits it inline");

        let over = std::time::Duration::from_nanos(threshold.saturating_mul(4));
        for_each_chunk(&plan, &mut items, |chunk| {
            std::thread::sleep(over);
            for x in chunk.iter_mut() {
                *x = x.wrapping_add(1);
            }
        });

        assert!(SITE.collapse_overran(), "the overrun latched the site");
        assert!(!collapses_inline(&plan, n),
            "the same plan no longer collapses at this site");
    }

    #[test]
    fn a_plan_without_both_hints_has_no_model_width_and_keeps_the_caller_floor() {
        let n = 4096usize;
        assert_eq!(model_leaf(&JobPlan::new(6, n as u32), n), None);
        assert_eq!(
            model_leaf(&JobPlan::new(6, n as u32).with_estimated_per_item_ns(50), n),
            None,
            "a per-item cost alone leaves the model without a fixed cost"
        );
        assert_eq!(
            model_leaf(&JobPlan::new(6, n as u32).with_task_overhead_ns(500), n),
            None,
            "an overhead alone leaves the model without work to spread"
        );
    }

    #[test]
    fn an_overhead_alone_is_inert_and_a_per_item_cost_alone_is_not() {
        let n = 4096usize;
        // Both get to no model width, but they are not the same case and
        // the reporting treats them differently.
        let overhead_only = JobPlan::new(6, n as u32).with_task_overhead_ns(500);
        assert_eq!(model_leaf(&overhead_only, n), None);
        assert!(
            !overhead_only.estimated_per_item_ns_explicit,
            "an overhead alone leaves the cost unstated, which is the reported case"
        );

        let cost_only = JobPlan::new(6, n as u32).with_estimated_per_item_ns(50);
        assert_eq!(model_leaf(&cost_only, n), None);
        assert!(
            cost_only.task_overhead_ns.is_none(),
            "a cost alone leaves no overhead, which is not reported: the cost \
             still sets the tier, the inline-collapse check and the leaf floor"
        );
        // The cost alone does set something, which is why it is not
        // reported as a dropped hint.
        assert!(cost_only.estimated_total_ns().is_some());
    }

    #[test]
    fn a_classifier_default_cost_is_not_a_stated_one_and_yields_no_model_width() {
        let n = 4096usize;
        // set_profile fills estimated_per_item_ns from the profile's
        // default without marking it stated, which is the case that
        // must not get to the model.
        let plan = JobPlan::set_profile(
            6,
            n as u32,
            crate::dispatch_profile::DispatchProfile::MemoryBound,
        )
        .with_task_overhead_ns(500);
        assert!(
            plan.estimated_per_item_ns.is_some(),
            "the profile supplies a default, which is what makes this the interesting case"
        );
        assert!(!plan.estimated_per_item_ns_explicit);
        assert_eq!(model_leaf(&plan, n), None);

        // The same plan with the cost stated does get to the model.
        assert!(model_leaf(&plan.with_estimated_per_item_ns(50), n).is_some());
    }

    #[test]
    fn the_model_width_grows_with_overhead_and_shrinks_with_per_item_cost() {
        let n = 4096usize;
        let width = |per_item: u32, overhead: u32| {
            model_leaf(
                &JobPlan::new(6, n as u32)
                    .with_estimated_per_item_ns(per_item)
                    .with_task_overhead_ns(overhead),
                n,
            )
            .expect("both hints are set")
        };

        // A dearer chunk is worth fewer of, so each has more items.
        assert!(width(50, 5_000) > width(50, 500));
        // A dearer item pays for a chunk sooner, so each has fewer.
        assert!(width(500, 500) < width(50, 500));
        // The span is the other half of a chunk's fixed cost and moves
        // the width the same way the overhead does.
        let with_span = model_leaf(
            &JobPlan::new(6, n as u32)
                .with_estimated_per_item_ns(50)
                .with_task_overhead_ns(500)
                .with_task_span_ns(4_500),
            n,
        )
        .expect("both hints are set");
        assert_eq!(with_span, width(50, 5_000));
    }

    #[test]
    fn a_fixed_cost_that_swamps_the_work_collapses_the_width_to_the_whole_run() {
        let n = 64usize;
        let one_chunk = model_leaf(
            &JobPlan::new(6, n as u32)
                .with_estimated_per_item_ns(100_000)
                .with_task_overhead_ns(u32::MAX),
            n,
        )
        .expect("both hints are set");
        assert_eq!(one_chunk, n, "one chunk over n items is n items wide");

        // And the opposite end: a negligible overhead against the same
        // items calls for a chunk per item.
        let per_item = model_leaf(
            &JobPlan::new(6, n as u32)
                .with_estimated_per_item_ns(100_000)
                .with_task_overhead_ns(1),
            n,
        )
        .expect("both hints are set");
        assert_eq!(per_item, 1);
    }

    #[test]
    fn a_background_dispatch_starts_nothing_while_a_foreground_dispatch_runs() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let node = global_local_arena().node_arc(None);
        let ran = AtomicUsize::new(0);
        let count = |_: usize, chunk: &mut [u32]| {
            ran.fetch_add(chunk.len(), Ordering::Relaxed);
        };
        let mut items = vec![0u32; 256];
        let _foreground = node.sleep.note_unslotted_foreground();
        for_each_chunk_indexed_min_leaf(&JobPlan::new(0, 256).in_background(), &mut items, 1, count);
        assert_eq!(ran.load(Ordering::Relaxed), 0, "no leaf starts while a foreground dispatch runs");
        assert!(last_background_stopped(), "the stop is reported to the caller");
        // A plan not in the background runs every leaf beside the same
        // count and leaves the background flag as it was.
        for_each_chunk_indexed_min_leaf(&JobPlan::new(0, 256), &mut items, 1, count);
        assert_eq!(ran.load(Ordering::Relaxed), 256, "a foreground dispatch runs every item");
        assert!(last_background_stopped(), "a foreground dispatch leaves the flag alone");
    }

    #[test]
    fn a_background_gate_once_shut_stays_shut() {
        let node = global_local_arena().node_arc(None);
        let gate = BackgroundGate::new(crate::sched::arena::foreground_waiting, None);
        {
            let _foreground = node.sleep.note_unslotted_foreground();
            assert!(!gate.admits(), "a boundary that sees a foreground dispatch stops the dispatch");
        }
        assert!(!gate.admits(), "a stopped dispatch starts nothing once the foreground has ended");
        assert!(gate.stopped());
    }

    /// Runs `n` items through a background dispatch whose boundaries call
    /// `foreground`, and returns whether it stopped with each item's run
    /// count.
    fn background_run(n: usize, foreground: fn() -> bool) -> (bool, Vec<u32>) {
        let mut items = vec![0u32; n];
        let plan = JobPlan::new(0, n as u32).in_background();
        let one_by_one = Walk::from_least(1);
        let stopped = run_in_background(&plan, &mut items, one_by_one, &|_, chunk: &mut [u32]| {
            for item in chunk {
                *item += 1;
            }
        }, foreground);
        (stopped, items)
    }

    #[test]
    fn a_background_dispatch_with_no_foreground_work_runs_every_item_once() {
        let (stopped, items) = background_run(1_000, || false);
        assert!(!stopped, "nothing stopped the dispatch");
        assert!(items.iter().all(|&runs| runs == 1), "every item ran once");
        assert!(!last_background_stopped(), "the caller is told it ran through");
    }

    #[test]
    fn a_background_dispatch_stops_at_the_first_boundary_that_sees_a_foreground() {
        static BOUNDARIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        // Two boundaries go ahead, and every one after them sees a
        // foreground dispatch.
        let after_two = || BOUNDARIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2;
        let (stopped, items) = background_run(1_000, after_two);
        assert!(stopped, "the boundary that saw the foreground stopped the dispatch");
        assert!(items.iter().all(|&runs| runs <= 1), "no item ran twice");
        let ran = items.iter().filter(|&&runs| runs == 1).count();
        assert!(ran < items.len(), "the stop left items unrun, {ran} of {} ran", items.len());
        assert!(last_background_stopped(), "the caller is told it stopped");
    }

    /// [`for_each_chunk_indexed_min_leaf`]'s background path over `n` items
    /// of a plain plan, with boundaries that call `foreground`, ending an open
    /// scope at a stop as the entry does. Returns how many items ran.
    fn scoped_background_run(n: usize, foreground: fn() -> bool) -> usize {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let ran = AtomicUsize::new(0);
        let mut items = vec![0u32; n];
        let count = |_: usize, chunk: &mut [u32]| {
            ran.fetch_add(chunk.len(), Ordering::Relaxed);
        };
        let one_by_one = Walk::from_least(1);
        if run_in_background(&JobPlan::new(0, n as u32), &mut items, one_by_one, &count, foreground) {
            end_scope_at_stop();
        }
        ran.load(Ordering::Relaxed)
    }

    #[test]
    fn a_scope_with_no_foreground_work_returns_what_its_work_returns() {
        let ran = in_background_scope(|| scoped_background_run(1_000, || false))
            .expect("the scope stopped with no foreground work waiting");
        assert_eq!(ran, 1_000, "every item ran and the scope returns the work's value");
        assert!(!background_scope_open(), "the scope is closed once it has returned");
    }

    #[test]
    fn a_stop_ends_the_scope_and_the_work_after_it_does_not_run() {
        static BOUNDARIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let after_two = || BOUNDARIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2;
        let mut reached = false;
        let answer = in_background_scope(|| {
            scoped_background_run(1_000, after_two);
            reached = true;
        });
        assert_eq!(answer, Err(BackgroundStopped), "the stop ends the scope");
        assert!(!reached, "the work after the stopped dispatch did not run");
        assert!(last_background_stopped(), "the stopped dispatch reported its stop");
        assert!(!background_scope_open(), "the scope is closed once it has returned");
    }

    #[test]
    fn a_plain_plan_in_a_scope_is_background_work_and_a_plan_after_it_is_not() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let node = global_local_arena().node_arc(None);
        let ran = AtomicUsize::new(0);
        let count = |_: usize, chunk: &mut [u32]| {
            ran.fetch_add(chunk.len(), Ordering::Relaxed);
        };
        let mut items = vec![0u32; 256];
        let _foreground = node.sleep.note_unslotted_foreground();
        let answer = in_background_scope(|| {
            for_each_chunk_indexed_min_leaf(&JobPlan::new(0, 256), &mut items, 1, count);
        });
        assert_eq!(answer, Err(BackgroundStopped), "the dispatch stopped and ended the scope");
        assert_eq!(ran.load(Ordering::Relaxed), 0, "no leaf starts while a foreground dispatch runs");
        for_each_chunk_indexed_min_leaf(&JobPlan::new(0, 256), &mut items, 1, count);
        assert_eq!(ran.load(Ordering::Relaxed), 256, "the pool runs a plain plan's every item after the stop");
    }

    #[test]
    fn a_panic_that_is_not_a_stop_passes_through_the_scope() {
        let caught = std::panic::catch_unwind(|| {
            in_background_scope(|| -> u32 { std::panic::resume_unwind(Box::new("not a stop")) })
        });
        let payload = caught.expect_err("the panic leaves the scope");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"not a stop"));
        assert!(!background_scope_open(), "the scope closed as the panic left it");
    }

    #[test]
    fn a_stop_ends_the_innermost_scope() {
        static BOUNDARIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let after_two = || BOUNDARIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2;
        let outer = in_background_scope(|| {
            let inner = in_background_scope(|| scoped_background_run(1_000, after_two));
            (inner, background_scope_open())
        });
        assert_eq!(outer, Ok((Err(BackgroundStopped), true)), "the outer scope runs on past the inner stop, still open");
    }

    #[test]
    fn a_dispatch_with_the_scopes_held_shut_runs_every_item_inside_a_scope() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let node = global_local_arena().node_arc(None);
        let ran = AtomicUsize::new(0);
        let count = |_: usize, chunk: &mut [u32]| {
            ran.fetch_add(chunk.len(), Ordering::Relaxed);
        };
        let mut items = vec![0u32; 256];
        let _foreground = node.sleep.note_unslotted_foreground();
        let answer = in_background_scope(|| {
            let held = ScopesHeldShut::if_open();
            assert!(held.is_some(), "an open scope is held shut");
            assert!(!background_scope_open(), "held shut, the scope runs no dispatch");
            for_each_chunk_indexed_min_leaf(&JobPlan::new(0, 256), &mut items, 1, count);
            drop(held);
            background_scope_open()
        });
        assert_eq!(answer, Ok(true), "the scope opens again once the hold is dropped, and nothing stopped");
        assert_eq!(ran.load(Ordering::Relaxed), 256, "the held dispatch ran every item beside a foreground");
        assert!(ScopesHeldShut::if_open().is_none(), "outside a scope there is nothing to hold");
    }

    #[test]
    fn a_scope_until_stops_its_dispatch_at_the_first_boundary_its_condition_is_true() {
        static BOUNDARIES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let mut ran = usize::MAX;
        let answer = in_background_scope_until(
            || BOUNDARIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 2,
            || {
                ran = scoped_background_run(1_000, || false);
            },
        );
        assert_eq!(answer, Err(BackgroundStopped), "the condition stopped the dispatch and ended the scope");
        assert_eq!(ran, usize::MAX, "the work after the stopped dispatch did not run");
        assert!(last_background_stopped(), "the stopped dispatch reported its stop");
        assert!(scope_until().is_none(), "the condition goes with its scope");
    }

    #[test]
    fn a_scope_until_whose_condition_is_never_true_returns_its_work() {
        let ran = in_background_scope_until(|| false, || scoped_background_run(1_000, || false))
            .expect("nothing stopped the dispatch");
        assert_eq!(ran, 1_000, "every item ran");
    }

    #[test]
    fn a_scope_inside_a_scope_until_reads_the_outer_condition() {
        let inner = in_background_scope_until(
            || true,
            || in_background_scope(|| scoped_background_run(1_000, || false)),
        )
        .expect("the inner scope caught its own stop");
        assert_eq!(inner, Err(BackgroundStopped), "the outer condition stopped the inner scope's dispatch");
    }

    #[test]
    fn scopes_held_shut_hide_their_condition() {
        let ran = in_background_scope_until(
            || true,
            || {
                let _held = ScopesHeldShut::if_open();
                assert!(scope_until().is_none(), "held shut, no condition is read");
                scoped_background_run(1_000, || false)
            },
        )
        .expect("a dispatch with the scopes held shut does not stop");
        assert_eq!(ran, 1_000, "every item ran with the scope held shut");
    }

    /// Runs one gated leaf of `n` items starting at item 10 in pieces of 3,
    /// behind a gate that calls `foreground`, and returns each call's start
    /// and length, in call order.
    fn pieces_of(n: usize, foreground: fn() -> bool) -> Vec<(usize, usize)> {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let calls = AtomicUsize::new(0);
        let starts: [AtomicUsize; 8] = std::array::from_fn(|_| AtomicUsize::new(0));
        let lens: [AtomicUsize; 8] = std::array::from_fn(|_| AtomicUsize::new(0));
        let op = |start: usize, chunk: &mut [u32]| {
            let call = calls.fetch_add(1, Ordering::Relaxed);
            starts[call].store(start, Ordering::Relaxed);
            lens[call].store(chunk.len(), Ordering::Relaxed);
        };
        let gate = BackgroundGate::new(foreground, None);
        let mut items = vec![0u32; n];
        Gated { op: &op, gate: &gate, piece: AtomicUsize::new(3) }.run(10, &mut items);
        (0..calls.load(Ordering::Relaxed))
            .map(|call| (starts[call].load(Ordering::Relaxed), lens[call].load(Ordering::Relaxed)))
            .collect()
    }

    #[test]
    fn a_background_leaf_runs_in_pieces_of_its_least_leaf_with_the_remainder_in_the_last() {
        assert_eq!(pieces_of(8, || false), vec![(10, 3), (13, 5)], "no call has fewer than the least leaf");
        assert_eq!(pieces_of(5, || false), vec![(10, 5)], "a leaf under two pieces runs whole");
        assert!(!LOCAL_LEAF_BUFFER.with(|cell| cell.borrow().cut), "a leaf run to its end is not cut");
    }

    #[test]
    fn a_stop_between_pieces_cuts_the_leaf_and_marks_it_cut() {
        assert_eq!(pieces_of(12, || true), vec![(10, 3)], "the stop lands after the first piece");
        let cut = LOCAL_LEAF_BUFFER.with(|cell| std::mem::replace(&mut cell.borrow_mut().cut, false));
        assert!(cut, "the cut leaf marks itself so its record is dropped");
    }

    #[test]
    fn the_buffer_drops_the_record_of_a_cut_leaf_and_only_that_one() {
        let mut buf = LocalLeafBuffer::new();
        buf.cut = true;
        buf.add(None, 1_000, 4, None);
        assert_eq!(buf.global_count, 0, "the cut leaf's record is dropped");
        assert!(!buf.cut, "the mark goes with the record it dropped");
        buf.add(None, 1_000, 4, None);
        assert_eq!(buf.global_count, 1, "the next leaf records as before");
    }

    #[test]
    fn a_batch_goes_to_its_site_with_four_leaves_that_took_long_enough() {
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = Some(crate::sched::call_site::SiteRef::new(&SITE));
        let mut buf = LocalLeafBuffer::new();
        buf.site_due = 1_000;
        (0..3).for_each(|_leaf| buf.add(site, 1_000, 2, None));
        assert_eq!(SITE.leaf_count(), 0, "three leaves are too few, however long they took");
        buf.add(site, 1_000, 2, None);
        assert_eq!(SITE.leaf_count(), 4);
        buf.site_due = 1_000;
        (0..9).for_each(|_leaf| buf.add(site, 100, 2, None));
        assert_eq!(SITE.leaf_count(), 4, "nine short leaves took 900 of 1,000 ticks");
        buf.add(site, 100, 2, None);
        assert_eq!(SITE.leaf_count(), 14);
    }

    #[test]
    fn the_next_batch_is_due_after_32_times_the_cost_of_one_or_a_millisecond() {
        let a_millisecond = 1_000_000 * tsc_per_ns_16() / 16;
        assert_eq!(LocalLeafBuffer::due_after(10), 320);
        assert_eq!(LocalLeafBuffer::due_after(a_millisecond), a_millisecond);
    }

    #[test]
    fn the_on_core_interval_of_a_batch_ends_with_its_fourth_leaf() {
        static SITE: crate::sched::call_site::CallSiteState =
            crate::sched::call_site::CallSiteState::new();
        let site = Some(crate::sched::call_site::SiteRef::new(&SITE));
        let mut buf = LocalLeafBuffer::new();
        buf.site_due = u64::MAX;
        (0..4).for_each(|_leaf| buf.add(site, 100, 1, None));
        let interval = buf.site_interval;
        let has_a_thread_clock = crate::sched::occupancy::clock_pair().0.ticks().is_some();
        assert_eq!(interval.is_some(), has_a_thread_clock);
        std::thread::sleep(std::time::Duration::from_millis(5));
        (0..4).for_each(|_leaf| buf.add(site, 100, 1, None));
        buf.flush_site();
        assert_eq!(SITE.leaf_count(), 8);
        if let Some(interval) = interval {
            assert_eq!(SITE.pool_ticks(), interval, "the pause after the fourth leaf is not in it");
        }
    }
}
