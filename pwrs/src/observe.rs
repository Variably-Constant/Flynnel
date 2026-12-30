//! What the scheduler saw: the dispatch trace, the leaf statistics,
//! occupancy, and which shape the last reduce took.
//!
//! Every item already crosses a Rust-owned boundary, so the counters
//! below cost the scheduler nothing extra to keep. A script has had no
//! way to read them.
//!
//! # Nothing here reports a zero it did not measure
//!
//! Every figure the crate can leave unmeasured is an `Option` there and
//! is written as null here. A thread clock the platform does not have,
//! a leaf spread with fewer than four samples, a reduce path on a
//! thread that has not run one: each is null with a reason beside it,
//! never a zero a reader would take for a measurement.
//!
//! # The trace counters are destructive at the source
//!
//! `dispatch_trace_snapshot` and `dispatch_trace_wait_snapshot` swap
//! their counters to zero as they read. Two callers would therefore
//! each see part of the truth and neither would see the total. This
//! module adds every snapshot into its own running totals, so
//! `Get-FlynnelTrace` reports both the delta it just took and the total
//! since the module loaded, and calling it twice is not a way to lose
//! counts.

use std::sync::atomic::{AtomicU64, Ordering};

use pwrs::prelude::*;

use flynnel::sched::occupancy::{NoReading, OccupancySample, OccupancyWindow, ThreadTicks};
use flynnel::sched::par_iter::{
    ReduceChunksPath, last_reduce_chunks_path, sample_iqr_per_mille, sample_spread_per_mille,
};
use flynnel::sched::split_observer;
use flynnel::sched::trace;
use flynnel::sched::{dispatch_trace_snapshot, dispatch_trace_wait_snapshot};

use crate::validate::window_seconds;

// ---------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------

/// Why a figure has no reading.
#[psenum(name = "Flynnel.NoReading")]
#[derive(Clone, Copy, Default)]
pub enum NoReadingReason {
    /// The platform has no per-thread CPU clock.
    #[default]
    NoClock,
    /// The platform has one and the call to it failed.
    Unreadable,
}

impl From<NoReading> for NoReadingReason {
    fn from(r: NoReading) -> Self {
        match r {
            NoReading::NoClock => NoReadingReason::NoClock,
            NoReading::Unreadable => NoReadingReason::Unreadable,
        }
    }
}

/// Which shape a reduce took.
#[psenum(name = "Flynnel.ReducePath")]
#[derive(Clone, Copy, Default)]
pub enum ReducePath {
    /// One flat pass over the chunks.
    #[default]
    Flat,
    /// A bisecting tree.
    Bisect,
    /// One fold on the calling thread, because the plan caps the call at
    /// one worker or because the pool would not make the call shorter.
    Caller,
}

impl From<ReduceChunksPath> for ReducePath {
    fn from(p: ReduceChunksPath) -> Self {
        match p {
            ReduceChunksPath::Flat => ReducePath::Flat,
            ReduceChunksPath::Bisect => ReducePath::Bisect,
            ReduceChunksPath::Caller => ReducePath::Caller,
        }
    }
}

// ---------------------------------------------------------------------
// The trace
// ---------------------------------------------------------------------

/// Running totals over every snapshot this process has taken, so a
/// destructive read at the source is not a destructive read here.
static TOTAL_CALLS: AtomicU64 = AtomicU64::new(0);
static TOTAL_BODY: AtomicU64 = AtomicU64::new(0);
static TOTAL_WAIT: AtomicU64 = AtomicU64::new(0);
static TOTAL_STEAL: AtomicU64 = AtomicU64::new(0);
static TOTAL_IDLE: AtomicU64 = AtomicU64::new(0);

/// Whether the trace is armed, and how it is armed.
#[psclass(name = "Flynnel.TraceState")]
#[derive(Clone, Default)]
pub struct TraceState {
    /// Whether the per-event ring is recording.
    pub is_enabled: bool,
    /// The variable that arms the per-event ring. It is read once, at
    /// the first call that checks it, and latched, so setting it after the
    /// process starts has no effect.
    pub enabled_by: String,
    /// Whether the dispatch counters are accumulating. A separate
    /// variable from the one above, so a process can have one without
    /// the other.
    pub dispatch_counters_armed: bool,
    /// The variable that arms the dispatch counters.
    pub counters_armed_by: String,
    /// How many worker flushes have completed.
    pub worker_flushes_done: u64,
}

/// The dispatch counters: what this read took, and the total since the
/// module loaded.
#[psclass(name = "Flynnel.TraceCounters")]
#[derive(Clone, Default)]
pub struct TraceCounters {
    /// Dispatches counted since the last read.
    pub calls: u64,
    /// Cycles inside dispatch bodies since the last read.
    pub body_cycles: u64,
    /// Cycles waiting since the last read.
    pub wait_cycles: u64,
    /// Cycles spent stealing since the last read.
    pub steal_cycles: u64,
    /// Cycles spent idle since the last read.
    pub idle_cycles: u64,
    /// Dispatches counted since the module loaded.
    pub total_calls: u64,
    /// Cycles inside dispatch bodies since the module loaded.
    pub total_body_cycles: u64,
    /// Cycles waiting since the module loaded.
    pub total_wait_cycles: u64,
    /// Cycles spent stealing since the module loaded.
    pub total_steal_cycles: u64,
    /// Cycles spent idle since the module loaded.
    pub total_idle_cycles: u64,
    /// Whether the counters were armed when this was read. False means
    /// every figure above is a zero the scheduler never counted, rather
    /// than a quiet run.
    pub armed: bool,
}

/// Set once Set-FlynnelTraceState has moved the flag in this process.
///
/// Without it EnabledBy would keep naming the environment variable
/// after a cmdlet had overridden it, which is a row asserting a
/// provenance that is no longer true.
static TRACE_SET_BY_CMDLET: AtomicU64 = AtomicU64::new(0);

/// The trace row, shared by the cmdlet that reads it and the one that
/// sets it, so the two cannot describe the state differently.
pub(crate) fn trace_state_row() -> TraceState {
    // The dispatch counters have no public predicate. Whether they
    // are armed is read from the variable that arms them, which is
    // the same thing the crate latches.
    let counters = matches!(
        std::env::var("FLYNNEL_TRACE_DISPATCH").as_deref(),
        Ok("1") | Ok("on") | Ok("true") | Ok("ON") | Ok("TRUE")
    );
    let by = if TRACE_SET_BY_CMDLET.load(Ordering::Relaxed) == 0 {
        "FLYNNEL_TRACE"
    } else {
        "Set-FlynnelTraceState"
    };
    TraceState {
        is_enabled: trace::is_enabled(),
        enabled_by: by.to_string(),
        dispatch_counters_armed: counters,
        counters_armed_by: "FLYNNEL_TRACE_DISPATCH".to_string(),
        worker_flushes_done: trace::worker_flushes_done(),
    }
}

/// Reads whether the dispatch trace is recording and how it was armed.
///
/// The ring is seeded from an environment variable read once, and
/// Set-FlynnelTraceState can move it afterward. EnabledBy says which
/// of those last set it.
///
/// The dispatch counters are a separate switch and are still latched
/// from their own variable, so CountersArmed false means every figure
/// on Get-FlynnelTrace is a zero the scheduler never counted.
///
/// # Examples
///
/// `Get-FlynnelTraceState`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelTraceState",
    alias = "Get-FlyTraceState",
    output = ["Flynnel.TraceState"]
)]
#[derive(Default)]
pub struct GetFlynnelTraceState {}

impl Cmdlet for GetFlynnelTraceState {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        ps.write(trace_state_row())
    }
}

/// Reads the dispatch counters.
///
/// The crate's snapshot swaps its counters to zero as it reads, so the
/// figures are a delta since the last read rather than a running total.
/// This cmdlet adds each delta into its own totals and reports both, so
/// reading twice does not lose counts and a script does not have to
/// keep them itself.
///
/// Armed false means the scheduler never counted: the zeros are an
/// unarmed instrument, not a quiet run.
///
/// # Examples
///
/// `Get-FlynnelTrace`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelTrace",
    alias = "Get-FlyTrace",
    output = ["Flynnel.TraceCounters"]
)]
#[derive(Default)]
pub struct GetFlynnelTrace {}

impl Cmdlet for GetFlynnelTrace {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (calls, body, wait) = dispatch_trace_snapshot();
        let (steal, idle) = dispatch_trace_wait_snapshot();
        let total_calls = TOTAL_CALLS.fetch_add(calls, Ordering::Relaxed) + calls;
        let total_body = TOTAL_BODY.fetch_add(body, Ordering::Relaxed) + body;
        let total_wait = TOTAL_WAIT.fetch_add(wait, Ordering::Relaxed) + wait;
        let total_steal = TOTAL_STEAL.fetch_add(steal, Ordering::Relaxed) + steal;
        let total_idle = TOTAL_IDLE.fetch_add(idle, Ordering::Relaxed) + idle;
        let armed = matches!(
            std::env::var("FLYNNEL_TRACE_DISPATCH").as_deref(),
            Ok("1") | Ok("on") | Ok("true") | Ok("ON") | Ok("TRUE")
        );
        if !armed {
            pwrs::warning!(
                ps,
                "the dispatch counters are not armed; every figure is a zero the scheduler \
                 never counted. Set FLYNNEL_TRACE_DISPATCH before the process starts."
            )?;
        }
        ps.write(TraceCounters {
            calls,
            body_cycles: body,
            wait_cycles: wait,
            steal_cycles: steal,
            idle_cycles: idle,
            total_calls,
            total_body_cycles: total_body,
            total_wait_cycles: total_wait,
            total_steal_cycles: total_steal,
            total_idle_cycles: total_idle,
            armed,
        })
    }
}

/// What a recorded trace event marks.
#[psenum(name = "Flynnel.TraceEventKind")]
#[derive(Clone, Copy, Default)]
pub enum TraceEventKind {
    /// A dispatch began. Payload is its item count.
    #[default]
    DispatchEnter,
    /// A dispatch returned. Payload is its item count.
    DispatchExit,
    /// A leaf body is about to run. Payload is zero.
    LeafStart,
    /// A leaf body finished. Payload is zero.
    LeafEnd,
    /// A join pushed its right half, payload zero, or a cooperative
    /// fan-out published its jobs, payload its closure count.
    JoinPush,
    /// A join began waiting for its right half, payload zero, or a
    /// cooperative fan-out began waiting on its siblings, payload its
    /// closure count.
    JoinWaitBegin,
    /// That wait ended. From a join, payload 1 when a thief had already
    /// run the right half and 0 when the joining thread ran it itself;
    /// from a cooperative fan-out, its closure count.
    JoinWaitEnd,
    /// A park the wait controller sampled ended in a wake. Payload is
    /// what the wake cost in nanoseconds, saturating at 4294967295.
    WorkerWake,
    /// A thief stole from a peer. No path in the scheduler records it.
    StealHit,
    /// An external caller pushed its dispatch to a slot and woke the
    /// primaries. Payload is zero.
    SlotPush,
    /// That caller's wait ended. Payload is 1 when it ended while
    /// spinning and 0 when it ended after parking.
    SlotWaitEnd,
    /// A primary began running an external caller's dispatch. Payload
    /// is zero.
    SlotJobStart,
    /// That dispatch returned on the primary. Payload is zero.
    SlotJobEnd,
    /// A parker is about to wait. Payload is the strategy it uses: 0 a
    /// kernel park, 1 WAITPKG, 2 MONITORX, plus 16 when the park is
    /// timed for the wait controller.
    ParkEnter,
    /// The wait controller moved the process to another strategy.
    /// Payload is the strategy now in use, coded as for ParkEnter.
    WaitSwitch,
    /// A pool worker committed to parking. Payload is its index.
    PoolPark,
    /// A producer claimed a parked pool worker to wake it. Payload is
    /// that worker's index.
    PoolWake,
    /// A pool worker began an idle episode waiting on the host's
    /// monitor. Payload is 1 for WAITPKG and 2 for MONITORX.
    SpinMonitor,
    /// A waiting caller took the host's monitor for part of its spin.
    /// Payload is 1 for WAITPKG and 2 for MONITORX, plus 32 when the
    /// wait was the slot path's.
    LatchMonitor,
    /// A thief is about to set the latch of a stolen job it ran.
    /// Payload is zero.
    LatchSet,
    /// A join's wait ended after at least one yield. Payload is the
    /// last yield's length in microseconds, saturating at 4294967295.
    JoinLastYield,
}

impl From<trace::TraceEvent> for TraceEventKind {
    fn from(e: trace::TraceEvent) -> Self {
        use trace::TraceEvent as E;
        match e {
            E::DispatchEnter => TraceEventKind::DispatchEnter,
            E::DispatchExit => TraceEventKind::DispatchExit,
            E::LeafStart => TraceEventKind::LeafStart,
            E::LeafEnd => TraceEventKind::LeafEnd,
            E::JoinPush => TraceEventKind::JoinPush,
            E::JoinWaitBegin => TraceEventKind::JoinWaitBegin,
            E::JoinWaitEnd => TraceEventKind::JoinWaitEnd,
            E::WorkerWake => TraceEventKind::WorkerWake,
            E::StealHit => TraceEventKind::StealHit,
            E::SlotPush => TraceEventKind::SlotPush,
            E::SlotWaitEnd => TraceEventKind::SlotWaitEnd,
            E::SlotJobStart => TraceEventKind::SlotJobStart,
            E::SlotJobEnd => TraceEventKind::SlotJobEnd,
            E::ParkEnter => TraceEventKind::ParkEnter,
            E::WaitSwitch => TraceEventKind::WaitSwitch,
            E::PoolPark => TraceEventKind::PoolPark,
            E::PoolWake => TraceEventKind::PoolWake,
            E::SpinMonitor => TraceEventKind::SpinMonitor,
            E::LatchMonitor => TraceEventKind::LatchMonitor,
            E::LatchSet => TraceEventKind::LatchSet,
            E::JoinLastYield => TraceEventKind::JoinLastYield,
        }
    }
}

/// One event the calling thread's trace ring recorded.
#[psclass(name = "Flynnel.TraceEvent")]
#[derive(Clone, Default)]
pub struct TraceEventRow {
    /// Its place in the ring, from zero for the oldest.
    pub index: u64,
    /// What it marks.
    pub event: TraceEventKind,
    /// The integer recorded with it. What it means depends on Event,
    /// whose help names it for each kind.
    pub payload: u32,
    /// The processor's time stamp counter when it was recorded. Null
    /// off x86-64, where the ring reads no counter and ElapsedNs has
    /// the time instead.
    pub tsc: Option<u64>,
    /// Nanoseconds since this process first read the trace clock, when
    /// it was recorded. Null on x86-64, where Tsc has the time.
    pub elapsed_ns: Option<u64>,
}

/// The calling thread's ring as rows, shared by the cmdlet that reads
/// it and the drive's `trace\events` leaf, so the two cannot describe
/// the ring differently.
pub(crate) fn trace_event_rows() -> Vec<TraceEventRow> {
    trace::snapshot_current_thread()
        .into_iter()
        .enumerate()
        .map(|(i, r)| TraceEventRow {
            index: i as u64,
            event: TraceEventKind::from(r.event),
            payload: r.payload,
            tsc: trace::TIMESTAMP_IS_CYCLES.then_some(r.tsc),
            elapsed_ns: (!trace::TIMESTAMP_IS_CYCLES).then_some(r.tsc),
        })
        .collect()
}

/// Reads the events in the calling thread's trace ring, oldest first.
///
/// The ring is per thread, and this reads the one belonging to the
/// thread running the command. A dispatch is entered on the thread
/// that runs it, so the ring contains the caller's side of the dispatches
/// that thread entered: each one's entry and exit, a slot push and the
/// wait after it, and any park that wait took. What the workers did is
/// in their own rings, which go to stderr through
/// Request-FlynnelTraceFlush and nowhere else.
///
/// The ring records only while the trace is on, and keeps what it
/// recorded after the trace is turned off, until Clear-FlynnelTrace
/// empties it. Reading it does not.
///
/// # Examples
///
/// `Set-FlynnelTraceState -On; Invoke-FlynnelMap -InputObject $data -Operation Square; Get-FlynnelTraceEvent`
///
/// `Get-FlynnelTraceEvent | Group-Object Event`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelTraceEvent",
    alias = "Get-FlyTraceEvent",
    supports_paging,
    output = ["Flynnel.TraceEvent"]
)]
#[derive(Default)]
pub struct GetFlynnelTraceEvent {}

impl Cmdlet for GetFlynnelTraceEvent {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let rows = trace_event_rows();
        if rows.is_empty() && !trace::is_enabled() {
            pwrs::warning!(
                ps,
                "the trace ring is off, so this thread recorded nothing. Set-FlynnelTraceState \
                 -On turns it on"
            )?;
        }
        crate::paging::write_paged(ps, rows)
    }
}

/// Clears the calling thread's trace ring and any pending worker-flush
/// request.
///
/// This is the pipeline thread's ring. A worker's ring is its own and
/// is not visible from here.
///
/// # Examples
///
/// `Clear-FlynnelTrace`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Clear",
    noun = "FlynnelTrace",
    alias = "Clear-FlyTrace",
    supports_should_process,
    confirm_impact = "Low"
)]
#[derive(Default)]
pub struct ClearFlynnelTrace {}

impl Cmdlet for ClearFlynnelTrace {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process(
            "this thread's trace ring",
            "clear its events and any pending worker-flush request",
        )? {
            return Ok(());
        }
        trace::reset_current_thread();
        trace::clear_worker_flush_request();
        Ok(())
    }
}

/// Requests that every worker flush its trace ring, and writes how many
/// flushes had completed at the moment of the request.
///
/// A worker flushes when it next gets to the top of its loop, so the
/// count rises after this returns. Read it again with
/// `Get-FlynnelTraceState` to see the request land.
///
/// # Examples
///
/// `Request-FlynnelTraceFlush`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Request",
    noun = "FlynnelTraceFlush",
    alias = "Request-FlyTraceFlush",
    supports_should_process,
    confirm_impact = "Low",
    output = ["System.UInt64"]
)]
#[derive(Default)]
pub struct RequestFlynnelTraceFlush {}

impl Cmdlet for RequestFlynnelTraceFlush {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process(
            "every pool worker's trace ring",
            "request a flush from each worker",
        )? {
            return Ok(());
        }
        let before = trace::worker_flushes_done();
        trace::request_worker_flush();
        ps.write(before)
    }
}

// ---------------------------------------------------------------------
// Leaf statistics
// ---------------------------------------------------------------------

/// What the pool's leaves have cost, process-wide.
#[psclass(name = "Flynnel.LeafStats")]
#[derive(Clone, Default)]
pub struct LeafStatRow {
    /// How many leaves were timed.
    pub count: u64,
    /// Their total wall time in nanoseconds.
    pub sum_ns: u64,
    /// How many items those leaves covered.
    pub items: u64,
    /// The mean leaf in nanoseconds. Null below the sample floor the
    /// crate needs before a mean means anything.
    pub mean_leaf_ns: Option<u64>,
    /// The mean nanoseconds per item. Null on the same terms.
    pub per_item_ns: Option<u64>,
    /// The leaves' squared coefficient of variation in parts per
    /// thousand, which is the spread statistic the classifier reads.
    /// Null below the sample floor, and when the mean leaf is under the
    /// 256 ns unit the statistic squares in, since no spread among
    /// leaves that short can be read.
    pub leaf_cv2_per_mille: Option<u64>,
    /// The same statistic per item. Null below the sample floor, and
    /// when the mean item costs under 256 ns, on the same grounds.
    pub per_item_cv2_per_mille: Option<u64>,
}

/// Reads what the pool's leaves have cost since the statistics were
/// last reset.
///
/// These are process-wide rather than per call site. Flynnel records
/// per-site statistics too, but its registry has no public walk, so a
/// binding cannot enumerate the sites. The census records that.
///
/// A spread below the crate's sample floor is null rather than zero: a
/// spread computed from three leaves is not a spread.
///
/// # Examples
///
/// `Get-FlynnelLeafStat`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelLeafStat",
    alias = "Get-FlyLeafStat",
    output = ["Flynnel.LeafStats"]
)]
#[derive(Default)]
pub struct GetFlynnelLeafStat {}

impl Cmdlet for GetFlynnelLeafStat {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let stats = split_observer::snapshot_leaf_stats();
        ps.write(LeafStatRow {
            count: stats.count,
            sum_ns: stats.sum_ns,
            items: stats.items,
            mean_leaf_ns: split_observer::observed_mean_leaf_ns(),
            per_item_ns: split_observer::observed_per_item_ns(stats),
            leaf_cv2_per_mille: split_observer::leaf_cv_squared_per_mille(stats),
            per_item_cv2_per_mille: split_observer::per_item_cv_squared_per_mille(stats),
        })
    }
}

/// Discards the pool's accumulated leaf statistics, so the next
/// reading covers only what happens after it.
///
/// # Examples
///
/// `Reset-FlynnelLeafStat`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Reset",
    noun = "FlynnelLeafStat",
    alias = "Reset-FlyLeafStat",
    supports_should_process,
    confirm_impact = "Low"
)]
#[derive(Default)]
pub struct ResetFlynnelLeafStat {}

impl Cmdlet for ResetFlynnelLeafStat {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process(
            "the pool's leaf statistics",
            "discard what they have accumulated",
        )? {
            return Ok(());
        }
        split_observer::reset_leaf_stats();
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Occupancy
// ---------------------------------------------------------------------

/// The share of an interval a thread held a core.
#[psclass(name = "Flynnel.Occupancy")]
#[derive(Clone, Default)]
pub struct Occupancy {
    /// The share as a percentage, 0 to 100. Null where the platform
    /// could not read a thread clock, which is not the same as a thread
    /// that held no core.
    pub percent: Option<u32>,
    /// Ticks the thread was on a core. Null on the same terms as
    /// Percent.
    pub thread_ticks: Option<u64>,
    /// Ticks of wall time the window covered.
    pub wall_ticks: u64,
    /// Why there is no reading, where there is none.
    pub no_reading: Option<NoReadingReason>,
    /// What a thread tick counts on this platform. Windows counts CPU
    /// cycles and the others count nanoseconds, so the two are not
    /// comparable and only the ratio is.
    pub thread_tick_unit: String,
}

/// What this platform's thread ticks count.
fn tick_unit() -> String {
    if cfg!(windows) {
        "cycles".to_string()
    } else if cfg!(any(target_os = "linux", target_os = "freebsd")) {
        "nanoseconds".to_string()
    } else {
        "none".to_string()
    }
}

/// Turn a sample into the row, keeping an absent reading absent.
fn occupancy_of(sample: OccupancySample) -> Occupancy {
    match sample {
        OccupancySample::Measured {
            thread_ticks,
            wall_ticks,
        } => Occupancy {
            percent: sample.percent(),
            thread_ticks: Some(thread_ticks),
            wall_ticks,
            no_reading: None,
            thread_tick_unit: tick_unit(),
        },
        OccupancySample::Unmeasured { wall_ticks, reason } => Occupancy {
            percent: None,
            thread_ticks: None,
            wall_ticks,
            no_reading: Some(reason.into()),
            thread_tick_unit: tick_unit(),
        },
    }
}

/// Measures how much of a period of time a busy thread runs on a processor
/// core.
///
/// The command keeps one thread busy for the whole period: the pipeline's
/// thread, or the job's thread with -AsJob. On a quiet computer that thread
/// runs all the time and Percent is near 100. A lower Percent means that
/// other threads had the core for the rest of the period, and a time that
/// you measure then includes their work.
///
/// Flynnel measures its own calibration the same way. Percent is never
/// above 100.
///
/// # Examples
///
/// `Measure-FlynnelOccupancy -Seconds 1`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelOccupancy",
    alias = "Measure-FlyOccupancy",
    output = ["Flynnel.Occupancy"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelOccupancy {
    /// How long to keep the thread busy, in seconds: above zero and no more
    /// than 600. One when unset.
    #[param(position = 0, validate_with = window_seconds)]
    pub seconds: Option<f64>,
}

impl Cmdlet for MeasureFlynnelOccupancy {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelOccupancy {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelOccupancy {
    /// Keeps the calling thread busy for the window and writes the reading to
    /// `out`: the pipeline, or the command's job under -AsJob. Writes nothing
    /// once the command is stopped.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        /// Pauses between two reads of the clock: some microseconds.
        const PAUSES: u32 = 256;
        let _said = crate::notes::say(out)?;
        let seconds = self.seconds.unwrap_or(1.0);
        let length = std::time::Duration::from_secs_f64(seconds);
        let begun = std::time::Instant::now();
        let window = OccupancyWindow::start();
        while begun.elapsed() < length {
            if out.stopping() {
                return Ok(());
            }
            for _ in 0..PAUSES {
                std::hint::spin_loop();
            }
        }
        out.write(occupancy_of(window.sample()))
    }
}

/// Reads the calling thread's on-core tick counter.
///
/// One reading alone says nothing: the counter is meaningful only as a
/// difference across an interval, which is what Measure-FlynnelOccupancy
/// does. This is here so a caller can bracket their own interval.
///
/// Ticks is null where the platform has no per-thread clock or the call
/// to it failed, and NoReading says which.
///
/// # Examples
///
/// `Get-FlynnelThreadTick`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelThreadTick",
    alias = "Get-FlyThreadTick",
    output = ["Flynnel.Occupancy"]
)]
#[derive(Default)]
pub struct GetFlynnelThreadTick {}

impl Cmdlet for GetFlynnelThreadTick {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let row = match flynnel::sched::occupancy::thread_on_core_ticks() {
            ThreadTicks::Measured(ticks) => Occupancy {
                percent: None,
                thread_ticks: Some(ticks),
                wall_ticks: 0,
                no_reading: None,
                thread_tick_unit: tick_unit(),
            },
            ThreadTicks::Absent(reason) => Occupancy {
                percent: None,
                thread_ticks: None,
                wall_ticks: 0,
                no_reading: Some(reason.into()),
                thread_tick_unit: tick_unit(),
            },
        };
        ps.write(row)
    }
}

// ---------------------------------------------------------------------
// Paths and spreads
// ---------------------------------------------------------------------

/// Reads which shape the last `reduce_chunks` fold on this thread took.
///
/// The crate records this per thread, not per process. The declared
/// kernels run on blocks they cut themselves and do not call
/// `reduce_chunks`; Measure-FlynnelPrimitive with `-Primitive
/// ReduceChunks` does, from the pipeline thread, so its fold is visible
/// to this cmdlet. A fold started on a worker is not, and neither is one
/// Measure-FlynnelPrimitive ran under -AsJob, on the job's thread.
///
/// Null means no fold has run on this thread, which is not the same as
/// a fold that took neither path.
///
/// # Examples
///
/// `Measure-FlynnelPrimitive -InputObject $x -Primitive ReduceChunks; Get-FlynnelReducePath`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelReducePath",
    alias = "Get-FlyReducePath",
    output = ["Flynnel.ReducePath"]
)]
#[derive(Default)]
pub struct GetFlynnelReducePath {}

impl Cmdlet for GetFlynnelReducePath {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        // Nothing written where no reduce has run, rather than a
        // value acting as one. A caller distinguishes the two by
        // whether anything came back.
        match last_reduce_chunks_path() {
            Some(path) => ps.write(ReducePath::from(path)),
            None => {
                pwrs::verbose!(
                    ps,
                    "no reduce has run on this thread, so there is no path to report"
                )
            }
        }
    }
}

/// The spread of a set of samples in parts per thousand, by the same
/// statistic the scheduler's own classifier reads.
///
/// The crate's function requires its input already sorted. This sorts
/// for the caller, so the result does not silently depend on the order
/// the samples arrived in.
///
/// Fewer than two samples have no spread and give zero, which is what
/// the crate returns; the Count column is what distinguishes that from
/// a measured zero.
///
/// # Examples
///
/// `Get-FlynnelSpread -Sample 100,102,99,101`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelSpread",
    alias = "Get-FlySpread",
    output = ["Flynnel.Spread"]
)]
#[derive(Default)]
pub struct GetFlynnelSpread {
    /// The samples, in any order.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub sample: Vec<u64>,
}

/// A spread reading over a caller's own samples.
#[psclass(name = "Flynnel.Spread")]
#[derive(Clone, Default)]
pub struct Spread {
    /// How many samples it read.
    pub count: u64,
    /// The spread in parts per thousand.
    pub spread_per_mille: u32,
    /// The interquartile range, also in parts per thousand.
    ///
    /// Beside the spread rather than instead of it, because the two
    /// disagree exactly when it matters. The spread reads the extremes
    /// and a single stalled sample moves it; this reads the middle
    /// half and does not. A run whose spread is wide and whose
    /// interquartile range is narrow was steady with an interruption
    /// in it, and one where both are wide was not steady.
    pub iqr_per_mille: u32,
    /// The smallest sample. Null over no samples.
    pub minimum: Option<u64>,
    /// The median sample. Null over no samples.
    pub median: Option<u64>,
    /// The largest sample. Null over no samples.
    pub maximum: Option<u64>,
}

impl Cmdlet for GetFlynnelSpread {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let mut samples = std::mem::take(&mut self.sample);
        samples.sort_unstable();
        let n = samples.len();
        let (minimum, median, maximum) = if n == 0 {
            (None, None, None)
        } else {
            (
                Some(samples[0]),
                Some(samples[n / 2]),
                Some(samples[n - 1]),
            )
        };
        ps.write(Spread {
            count: n as u64,
            spread_per_mille: sample_spread_per_mille(&samples),
            iqr_per_mille: sample_iqr_per_mille(&samples),
            minimum,
            median,
            maximum,
        })
    }
}

/// Turns the dispatch trace ring on or off, and writes back the state
/// that is now in force.
///
/// Until this existed the ring could only be armed by setting
/// FLYNNEL_TRACE before the process started, which a module cannot do
/// from inside the process it is already running in.
///
/// Recording is per thread and a ring is drained by a worker flush,
/// so turning it on records from the next event on each thread and
/// says nothing about what happened before. Turning it off stops the
/// recording and leaves whatever each ring already contains.
///
/// On is a switch, so turning the ring off takes the colon form
/// PowerShell uses for a switch given a value.
///
/// This is process-wide.
///
/// # Examples
///
/// `Set-FlynnelTraceState -On`
///
/// `Set-FlynnelTraceState -On:$false`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelTraceState",
    alias = "Set-FlyTraceState",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.TraceState"]
)]
#[derive(Default)]
pub struct SetFlynnelTraceState {
    /// Record events from now on.
    #[param]
    pub on: bool,
}

impl Cmdlet for SetFlynnelTraceState {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let action = if self.on {
            "turn recording on"
        } else {
            "turn recording off"
        };
        if !ps.should_process("the process-wide trace ring", action)? {
            return Ok(());
        }
        let was = trace::set_enabled(self.on);
        TRACE_SET_BY_CMDLET.store(1, Ordering::Relaxed);
        if was == self.on {
            pwrs::warning!(
                ps,
                "the trace ring was already {}, so nothing changed",
                if was { "on" } else { "off" }
            )?;
        }
        ps.write(trace_state_row())
    }
}

// ---------------------------------------------------------------------
// Call sites
// ---------------------------------------------------------------------

/// What one dispatch call site has measured about the work that gets to
/// it.
///
/// The scheduler records this per source location, so two callers of the
/// same kernel with different workloads each get their own classifier
/// rather than averaging into one. Work another native library runs
/// through the chunk runner has no source location here, and records its
/// measurements at a site named by the key that library passed.
#[psclass(name = "Flynnel.CallSite")]
#[derive(Clone, Default)]
pub struct CallSite {
    /// The source file the site is in, null for a keyed site.
    pub file: Option<String>,
    /// Its line, null for a keyed site.
    pub line: Option<u32>,
    /// Its column, which is what tells two sites on one line apart; null
    /// for a keyed site.
    pub column: Option<u32>,
    /// The key another native library passed the chunk runner for this
    /// site's jobs, null for a site at a source location.
    pub key: Option<u64>,
    /// The class the site settled on, null before it has classified a
    /// window.
    pub learned_class: Option<crate::types::WorkloadClass>,
    /// Leaves the site has sampled. Sampled, not dispatched: the
    /// on-core pair below is filled on a strided path and this is the
    /// count that path produced.
    pub leaf_count: u64,
    /// What one item cost, in nanoseconds, null below the sample floor.
    pub per_item_ns: Option<u64>,
    /// Spread of the per-item cost over the site's whole life, in parts
    /// per thousand of the mean squared.
    ///
    /// Lifetime, not the window the class came from. A site that
    /// changed regime once includes both regimes in this figure forever,
    /// so read WindowCv2MinPerMille and WindowCv2MaxPerMille to see
    /// what the classifier actually acted on.
    ///
    /// Null below the sample floor, and where an item cost under a
    /// nanosecond, since no spread about a mean that rounded to nothing
    /// can be read.
    pub cv2_per_mille: Option<u64>,
    /// The same spread measured on the threads' own clocks rather than
    /// the wall, which advance only while a thread is on a core. Also
    /// lifetime; WindowOncoreCv2PerMille and its extremes are the same
    /// clock at the scope of the windows the classifier acted on.
    pub per_item_oncore_cv2_per_mille: Option<u64>,
    /// Items the on-core figures were measured over. Zero says the
    /// strided path never sampled here, which is why the spread beside
    /// it is null rather than a reading of nothing.
    pub oncore_items: u64,
    /// Mean leaf time of the delta window the latest tick classified.
    pub window_mean_ns: Option<u64>,
    /// Spread of that one window, on the on-core clock where the window
    /// had one and on the wall otherwise: the spread the classifier read
    /// to set the class.
    ///
    /// One classifier tick out of thousands. It spans the whole range
    /// within a single run, so a reading of it says almost nothing on
    /// its own; the two extremes below are the figure to judge a run
    /// by.
    ///
    /// The latest window whose spread could be read. A window of leaves
    /// under the 256 ns unit the spread is recorded in has a mean and no
    /// spread, and leaves this and its extremes as they were; null until
    /// a window with a spread has been classified.
    pub window_cv2_per_mille: Option<u64>,
    /// The lowest per-window spread across every window this site has
    /// classified with a spread.
    pub window_cv2_min_per_mille: Option<u64>,
    /// The highest, which with the lowest gives the range the
    /// classifier acted over.
    pub window_cv2_max_per_mille: Option<u64>,
    /// Windows the site has classified.
    pub window_ticks: u64,
    /// Windows whose spread could be read, out of WindowTicks: the ones
    /// WindowCv2PerMille and its extremes are taken over.
    pub window_spread_ticks: u64,
    /// The latest window's spread on wall time, whichever clock the
    /// classifier used for it, so it can be set beside the on-core
    /// figure of the same window. Null until a window's wall spread
    /// could be read.
    pub window_wall_cv2_per_mille: Option<u64>,
    /// The lowest wall spread across every window this site has
    /// classified with one.
    pub window_wall_cv2_min_per_mille: Option<u64>,
    /// The highest wall spread across those windows.
    pub window_wall_cv2_max_per_mille: Option<u64>,
    /// Windows whose wall spread could be read, out of WindowTicks.
    pub window_wall_ticks: u64,
    /// The latest spread the classifier took from the on-core clock.
    /// Null until a window has been classified on that clock, which is
    /// how a run that took no on-core timing reads, rather than as a
    /// spread of zero.
    pub window_oncore_cv2_per_mille: Option<u64>,
    /// The lowest on-core spread across the windows classified on that
    /// clock.
    pub window_oncore_cv2_min_per_mille: Option<u64>,
    /// The highest on-core spread across those windows.
    pub window_oncore_cv2_max_per_mille: Option<u64>,
    /// Windows the classifier took its spread from the on-core clock
    /// for, out of WindowTicks.
    pub window_oncore_ticks: u64,
    /// What fraction of its interval the most recent dispatch here
    /// spent on a core, in hundredths. Null before any dispatch has
    /// reported, which is a different state from a pool that held none
    /// of its cores.
    pub recent_occupancy_pct: Option<u32>,
    /// The seed depth in force, null before one is established.
    pub seeded_depth: Option<u32>,
    /// Dispatches that seeded a different leaf count from the dispatch
    /// before them. The figure the seed-depth stabilizers are measured
    /// against.
    ///
    /// Counts only dispatches that get to the adaptive depth, which a
    /// plan naming an explicit variant does not. Zero at a site whose
    /// callers all name one means the adaptive depth never ran, not
    /// that its result was steady.
    pub seed_depth_flips: u32,
    /// Whether a body that ran inline here overran the threshold that
    /// admitted it. While true, the calling thread measures the first
    /// items of a call that is short by the caller's estimate.
    pub collapse_overran: bool,
    /// Wall time of the execution-policy arms, in nanoseconds, as an
    /// exponential moving average. Zero means the arm has no samples.
    pub arm_ewma_default_ns: u64,
    /// The alternative execution-policy arm, on the same terms.
    pub arm_ewma_alternative_ns: u64,
    /// The routing arms, kept apart from the execution-policy pair
    /// because one EWMA over both would let neither consumer read its
    /// own effect.
    pub routing_ewma_default_ns: u64,
    /// The alternative routing arm.
    pub routing_ewma_alternative_ns: u64,
    /// The share of a split this site sends to the CPU, in parts per
    /// thousand.
    pub split_cpu_share_per_mille: u32,
    /// Average cost of one reduce merge here, in cycles. Calls time it only
    /// while the variable FLYNNEL_ENABLE_FLAT_FANOUT is set, so it is null
    /// without that variable.
    pub reduce_cost_avg_cycles: Option<u64>,
}

pub(crate) fn call_site_row(entry: &flynnel::RegisteredSite) -> CallSite {
    site_row(
        Some(entry.location.file().to_string()),
        Some(entry.location.line()),
        Some(entry.location.column()),
        None,
        entry.site,
    )
}

pub(crate) fn keyed_site_row(entry: &flynnel::RegisteredKeyedSite) -> CallSite {
    site_row(None, None, None, Some(entry.key), entry.site)
}

fn site_row(
    file: Option<String>,
    line: Option<u32>,
    column: Option<u32>,
    key: Option<u64>,
    site: flynnel::SiteRef,
) -> CallSite {
    let s = site.get();
    let (arm_default, arm_alternative) = s.arm_ewmas();
    let (route_default, route_alternative) = s.routing_ewmas();
    let (cv2_min, cv2_max) = match s.window_cv2_range_per_mille() {
        Some((lo, hi)) => (Some(lo), Some(hi)),
        None => (None, None),
    };
    let (wall_min, wall_max) = match s.window_wall_cv2_range_per_mille() {
        Some((lo, hi)) => (Some(lo), Some(hi)),
        None => (None, None),
    };
    let (oncore_min, oncore_max) = match s.window_oncore_cv2_range_per_mille() {
        Some((lo, hi)) => (Some(lo), Some(hi)),
        None => (None, None),
    };
    let mut row = CallSite {
        file,
        line,
        column,
        key,
        learned_class: s.learned_class().map(|c| c.into()),
        leaf_count: s.leaf_count(),
        per_item_ns: s.per_item_ns(),
        cv2_per_mille: s.per_item_cv2_per_mille(),
        per_item_oncore_cv2_per_mille: s.per_item_oncore_cv2_per_mille(),
        oncore_items: s.oncore_items(),
        window_mean_ns: s.window_mean_ns(),
        window_cv2_per_mille: s.window_cv2_per_mille(),
        window_cv2_min_per_mille: cv2_min,
        window_cv2_max_per_mille: cv2_max,
        window_spread_ticks: s.window_spread_ticks(),
        window_wall_cv2_per_mille: s.window_wall_cv2_per_mille(),
        window_wall_cv2_min_per_mille: wall_min,
        window_wall_cv2_max_per_mille: wall_max,
        window_wall_ticks: s.window_wall_ticks(),
        window_oncore_cv2_per_mille: s.window_oncore_cv2_per_mille(),
        window_oncore_cv2_min_per_mille: oncore_min,
        window_oncore_cv2_max_per_mille: oncore_max,
        window_oncore_ticks: s.window_oncore_ticks(),
        // Read after every window count it is the total of.
        window_ticks: s.window_ticks(),
        recent_occupancy_pct: s.recent_occupancy(),
        seeded_depth: s.seeded_depth(),
        seed_depth_flips: s.seed_depth_flips(),
        collapse_overran: s.collapse_overran(),
        arm_ewma_default_ns: arm_default,
        arm_ewma_alternative_ns: arm_alternative,
        routing_ewma_default_ns: route_default,
        routing_ewma_alternative_ns: route_alternative,
        split_cpu_share_per_mille: s.split_cpu_share_per_mille(),
        reduce_cost_avg_cycles: s.reduce_cost_avg_cycles(),
    };
    // Classifier ticks that overlap can each miss a window, in any count,
    // so a count out of the total is reported no higher than it.
    row.window_spread_ticks = row.window_spread_ticks.min(row.window_ticks);
    row.window_wall_ticks = row.window_wall_ticks.min(row.window_ticks);
    row.window_oncore_ticks = row.window_oncore_ticks.min(row.window_ticks);
    row
}

/// Reads every dispatch call site the scheduler has materialized in
/// this process, and what each has measured.
///
/// A site appears once a dispatch has gotten to that source location, so
/// in a process that has run no work through Flynnel this writes no
/// rows. The
/// locations are inside the scheduler and inside this module, because
/// those are the callers: a cmdlet's own line is not a call site. Work
/// another native library ran through the chunk runner follows them,
/// one row per key that library passed, with a Key and no File, Line or
/// Column.
///
/// Every site in one call. The registry is guarded by the lock a dispatch
/// meeting a new location has to take to write, so reading it a site at
/// a time would hold that lock repeatedly against the pool.
///
/// # Examples
///
/// `Get-FlynnelCallSite`
///
/// `Get-FlynnelCallSite | Sort-Object LeafCount -Descending`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelCallSite",
    alias = "Get-FlyCallSite",
    supports_paging,
    output = ["Flynnel.CallSite"]
)]
#[derive(Default)]
pub struct GetFlynnelCallSite {}

impl Cmdlet for GetFlynnelCallSite {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let sites = flynnel::registered_sites();
        let keyed = flynnel::registered_keyed_sites();
        if sites.is_empty() && keyed.is_empty() {
            pwrs::warning!(
                ps,
                "no dispatch has gotten to a call site in this process yet, so there is nothing \
                 to report; run a kernel first"
            )?;
            return Ok(());
        }
        let rows: Vec<CallSite> = sites
            .iter()
            .map(call_site_row)
            .chain(keyed.iter().map(keyed_site_row))
            .collect();
        crate::paging::write_paged(ps, rows)?;
        // A site past a table's capacity has no row, so the rows alone
        // would read as every site there is.
        let located_over = flynnel::sched::call_site::site_table_overflow();
        let keyed_over = flynnel::sched::call_site::keyed_site_table_overflow();
        if located_over > 0 || keyed_over > 0 {
            pwrs::warning!(
                ps,
                "{located_over} source location(s) and {keyed_over} key(s) arrived after their \
                 site table was full, so they recorded their measurements at sites no row \
                 above describes"
            )?;
        }
        Ok(())
    }
}

/// Returns every call site to the state it starts a process in, and
/// writes how many it reset.
///
/// For measuring two arms in one process. Site state is kept for the
/// life of the process, so without this the second arm inherits the
/// class, the per-arm averages and the seed depth the first arm left in
/// the classifier, and its numbers describe both. Running the arms in
/// separate processes instead brings in whatever else differed between
/// those processes, which for a setting based on a measured estimate
/// is the thing being measured.
///
/// This throws measurement away and cannot be undone, so it prompts for
/// confirmation.
/// Between arms, never during one: a dispatch running while the reset
/// lands sees some counters cleared and some not.
///
/// # Examples
///
/// `Reset-FlynnelCallSite -Confirm:$false`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Reset",
    noun = "FlynnelCallSite",
    alias = "Reset-FlyCallSite",
    supports_should_process,
    confirm_impact = "High",
    output = ["System.UInt64"]
)]
#[derive(Default)]
pub struct ResetFlynnelCallSite {}

impl Cmdlet for ResetFlynnelCallSite {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let held = flynnel::registered_sites().len() + flynnel::registered_keyed_sites().len();
        if !ps.should_process(
            &format!("{held} call site(s) in this process"),
            "discard everything they have measured",
        )? {
            return Ok(());
        }
        ps.write(flynnel::reset_all_sites() as u64)
    }
}
