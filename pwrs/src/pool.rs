//! The worker pool a plan dispatches into, and the dials that change
//! how it waits.
//!
//! Every dial here is process-wide. A script that changes one changes
//! it for everything in the session that dispatches through this
//! module's library, so each Set cmdlet reads the value back and
//! writes what is now in force rather than leaving a caller to assume
//! the write landed.

use pwrs::prelude::*;

/// The pool's current state.
#[psclass(name = "Flynnel.Pool")]
#[derive(Clone, Default)]
pub struct Pool {
    /// Per-node arenas. One on a host with a single node.
    pub node_count: u64,
    /// Whether there is only one, which is the shape most desktops
    /// have and the one with no cross-node steal at all.
    pub is_single_node: bool,
    /// Every worker thread, primaries and SMT extensions together.
    pub total_workers: u64,
    /// Primary workers, one per physical core.
    pub primary_workers: u64,
    /// SMT extension workers, which park until a dispatch requests
    /// them.
    pub smt_extension_workers: u64,
    /// Workers in the node the calling thread is on.
    pub local_workers: u64,
    /// How much of the pool's pushing went through the burst path
    /// rather than the auto-flush one, between zero and one. It is
    /// 0.5 when nothing has pushed yet, which is not a measurement of
    /// a half-burst workload.
    pub burst_ratio: f32,
    /// Whether anything has pushed at all, which is what tells a
    /// starting 0.5 from a measured one.
    pub has_pushed: bool,
    /// Whether a foreground dispatch is running on the pool at the
    /// read: one from a thread outside the pool, with a plan not in the
    /// background, that took the pool's workers. A dispatch whose plan
    /// is in the background starts no further leaf while this is true.
    pub foreground_waiting: bool,
}

pub(crate) fn pool_snapshot() -> Pool {
    let arena = flynnel::sched::arena::global_local_arena();
    let pushed: u64 = arena
        .iter_worker_stats()
        .map(|s| {
            s.single_pushes.load(std::sync::atomic::Ordering::Relaxed)
                + s.burst_pushes.load(std::sync::atomic::Ordering::Relaxed)
        })
        .sum();
    Pool {
        node_count: arena.node_count() as u64,
        is_single_node: arena.is_single_numa(),
        total_workers: arena.total_workers() as u64,
        primary_workers: arena.primary_workers() as u64,
        smt_extension_workers: arena.smt_extension_workers() as u64,
        local_workers: arena.local_worker_count() as u64,
        burst_ratio: arena.global_burst_ratio(),
        has_pushed: pushed > 0,
        foreground_waiting: flynnel::sched::foreground_waiting(),
    }
}

/// Starts the worker pool if it is not already running and writes what
/// it is: the per-node arenas, the primary workers and the SMT
/// extensions.
///
/// Safe to call twice. The pool is process-wide and starts on the
/// first dispatch anyway; this is how a script starts it deliberately,
/// before timing something, rather than paying for the start inside
/// the first measurement.
///
/// # Examples
///
/// `Start-FlynnelPool`
///
/// `(Start-FlynnelPool).PrimaryWorkers`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Start",
    noun = "FlynnelPool",
    alias = "Start-FlyPool",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.Pool"]
)]
#[derive(Default)]
pub struct StartFlynnelPool {}

impl Cmdlet for StartFlynnelPool {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process("the worker pool", "start it if it is not running")? {
            return Ok(());
        }
        ps.write(pool_snapshot())
    }
}

/// Reads the worker pool's current state.
///
/// Starts the pool if nothing has dispatched yet, because nothing honest
/// can be reported about a pool that does not exist; Start-FlynnelPool
/// is the same call under a name that shows it.
///
/// # Examples
///
/// `Get-FlynnelPool`
///
/// `Get-FlynnelPool | Format-List`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelPool",
    alias = "Get-FlyPool",
    output = ["Flynnel.Pool"]
)]
#[derive(Default)]
pub struct GetFlynnelPool {}

impl Cmdlet for GetFlynnelPool {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        ps.write(pool_snapshot())
    }
}

/// One worker's counters.
#[psclass(name = "Flynnel.WorkerStat")]
#[derive(Clone, Default)]
pub struct WorkerStat {
    /// Index of the row in the pool's statistics table.
    pub index: u64,
    /// Whether this row is a worker. The table runs past the pool's
    /// workers into the external slots a foreign thread pushes
    /// through, and those are not workers however idle they read.
    pub is_worker: bool,
    /// Jobs taken from its own deque.
    pub local_pops: u64,
    /// Jobs it stole from a peer.
    pub peer_steal_hits: u64,
    /// Probe rounds that found nothing to steal. High against the
    /// hits means the pool is idle, not contended.
    pub peer_steal_misses: u64,
    /// Times a peer stole from it, which is the pressure signal the
    /// lazy bisect reads.
    pub times_stolen_from: u64,
    /// Pushes through the auto-flush path, the join right-half shape.
    pub single_pushes: u64,
    /// Pushes through the burst path, the fan-out shape.
    pub burst_pushes: u64,
    /// Pushes a full deque refused, where the caller ran the job
    /// inline instead of waiting for a thief.
    pub push_refusals: u64,
    /// Burst against single for this worker, between zero and one,
    /// and 0.5 when it has pushed nothing.
    pub burst_ratio: f32,
}

/// Reads every worker's counters: what it popped, what it stole, what
/// was stolen from it, and how it pushed.
///
/// Every worker comes back in one call rather than one call per
/// worker, which on a 24-thread host is the difference between one
/// crossing and twenty-four.
///
/// # Examples
///
/// `Get-FlynnelWorker`
///
/// `Get-FlynnelWorker | Sort-Object TimesStolenFrom -Descending | Select-Object -First 5`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelWorker",
    alias = "Get-FlyWorker",
    supports_paging,
    output = ["Flynnel.WorkerStat"]
)]
#[derive(Default)]
pub struct GetFlynnelWorker {
    /// Also write the external slots a foreign thread pushes through.
    /// They come after the workers in the same table and are not
    /// workers; IsWorker tells them apart.
    #[param]
    pub include_external_slot: bool,
}

/// Every worker's counters, and optionally the external slots behind
/// them.
///
/// The stats table is longer than the pool: the entries past the
/// worker count belong to the external slots a foreign thread pushes
/// through. They are real rows and they are not workers, and emitting
/// them unmarked gives a caller a set of permanently idle workers that
/// do not exist. They are named rather than dropped, and left out
/// unless asked for.
///
/// Built here rather than inside the cmdlet so the Flynnel drive's
/// `pool\workers` level returns the same rows, and builds the whole
/// level in one pass rather than one call into Rust per child.
pub(crate) fn worker_rows(include_external_slot: bool) -> Vec<WorkerStat> {
    use std::sync::atomic::Ordering::Relaxed;
    let arena = flynnel::sched::arena::global_local_arena();
    let workers = arena.total_workers();
    let mut out = Vec::new();
    for (index, s) in arena.iter_worker_stats().enumerate() {
        let is_worker = index < workers;
        if !is_worker && !include_external_slot {
            continue;
        }
        out.push(WorkerStat {
            index: index as u64,
            is_worker,
            local_pops: s.local_pops.load(Relaxed),
            peer_steal_hits: s.peer_steal_hits.load(Relaxed),
            peer_steal_misses: s.peer_steal_misses.load(Relaxed),
            times_stolen_from: s.times_stolen_from.load(Relaxed),
            single_pushes: s.single_pushes.load(Relaxed),
            burst_pushes: s.burst_pushes.load(Relaxed),
            push_refusals: s.push_refusals.load(Relaxed),
            burst_ratio: s.burst_ratio(),
        });
    }
    out
}

impl Cmdlet for GetFlynnelWorker {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        crate::paging::write_paged(ps, worker_rows(self.include_external_slot))
    }
}

// ---------------------------------------------------------------------
// Spinning
// ---------------------------------------------------------------------

/// How a worker waits before it parks.
#[psclass(name = "Flynnel.SpinState")]
#[derive(Clone, Default)]
pub struct SpinState {
    /// Yield rounds a worker runs before parking on its condvar.
    pub window_rounds: u32,
    /// Yields the pool has made since the counter was last reset.
    pub total_idle_yields: u64,
    /// Whether the adaptive controller is setting the window. False
    /// means WindowRounds is pinned where someone set it.
    pub adaptive: bool,
    /// Times the controller has recomputed the spin window, counted from
    /// process start and never reset. Zero while Adaptive is true means the
    /// workload never parked often enough for the controller to run, which
    /// is a different state from a controller that recomputed the window
    /// and got the value it already had.
    pub adapt_decisions: u64,
    /// Join waits that parked in the kernel rather than yielding, under
    /// either join-park lever, counted from process start. Zero with
    /// both levers off.
    pub join_parks: u64,
    /// Timed yields that ran past the line at which a yield is taken to
    /// have lost its core, counted from process start. Yields are timed
    /// only while the join_park_oversubscribed lever is on, so this is
    /// zero otherwise, and zero with it on under load says the process
    /// was never seen oversubscribed.
    pub long_yields: u64,
    /// Every timed yield by length, in log2 buckets of microseconds:
    /// element 0 is under a microsecond, element i from 2^(i-1) up to
    /// 2^i, and the last from 2^14 up. Filled on the same terms as
    /// LongYields.
    pub yield_histogram: Vec<u64>,
    /// Workers that committed to a park, since process start or the last
    /// Reset-FlynnelSpinStats. With the adaptive controller on, each
    /// window it sets restarts this count as well, so a script reading it
    /// as a total runs with the controller off, which is the default.
    pub park_events: u64,
    /// Workers that found work inside the spin window after going sleepy,
    /// without parking, counted as ParkEvents is.
    pub rescue_events: u64,
    /// Times a worker that had published itself as sleeping found work or
    /// shutdown on its recheck and stayed awake, counted from process
    /// start.
    pub self_rescues: u64,
    /// Times a worker backed off instead of spinning, counted from process
    /// start. Zero unless workers are being denied a park.
    pub sleepless_backoffs: u64,
    /// Idle rounds spent in a monitor wait, counted from process start.
    /// Zero unless the spin_monitor lever is on and the host's monitor
    /// wait works, so it tells a run that engaged the monitor from one that
    /// did not.
    pub monitor_rounds: u64,
}

pub(crate) fn spin_snapshot() -> SpinState {
    SpinState {
        window_rounds: flynnel::spin_window(),
        total_idle_yields: flynnel::total_idle_yields(),
        adaptive: flynnel::sched::spin_adaptive(),
        adapt_decisions: flynnel::spin_adapt_decisions(),
        join_parks: flynnel::total_join_parks(),
        long_yields: flynnel::total_long_yields(),
        yield_histogram: flynnel::yield_histogram().to_vec(),
        park_events: flynnel::total_park_events(),
        rescue_events: flynnel::total_rescue_events(),
        self_rescues: flynnel::total_self_rescues(),
        sleepless_backoffs: flynnel::total_sleepless_backoffs(),
        monitor_rounds: flynnel::total_monitor_rounds(),
    }
}

/// Reads how long a worker spins before it parks, and how many idle
/// yields the pool has made since the counter was last reset.
///
/// # Examples
///
/// `Get-FlynnelSpinWindow`
///
/// `(Get-FlynnelSpinWindow).TotalIdleYields`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelSpinWindow",
    alias = "Get-FlySpinWindow",
    output = ["Flynnel.SpinState"]
)]
#[derive(Default)]
pub struct GetFlynnelSpinWindow {}

impl Cmdlet for GetFlynnelSpinWindow {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        ps.write(spin_snapshot())
    }
}

/// Sets the spin window, in yield rounds, and writes back what is now
/// in force.
///
/// Pinning the window stops the adaptive controller from changing
/// it. That matters when the controller is what you were
/// measuring: pinned, both arms of such a comparison are the same arm.
/// Set-FlynnelSpinAdaptive turns the controller back on.
///
/// This is process-wide.
///
/// # Examples
///
/// `Set-FlynnelSpinWindow -Rounds 8`
///
/// `Set-FlynnelSpinWindow -Rounds 500`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelSpinWindow",
    alias = "Set-FlySpinWindow",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SpinState"]
)]
#[derive(Default)]
pub struct SetFlynnelSpinWindow {
    /// Yield rounds before a worker parks.
    #[param(mandatory, position = 0)]
    pub rounds: u32,
}

impl Cmdlet for SetFlynnelSpinWindow {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let action = format!("set every worker's spin window to {} rounds", self.rounds);
        if !ps.should_process("the pool's spin window", &action)? {
            return Ok(());
        }
        flynnel::set_spin_window(self.rounds);
        let now = spin_snapshot();
        if now.window_rounds != self.rounds {
            pwrs::warning!(
                ps,
                "asked for {} rounds and the window reads {}; the controller clamps it to \
                 the range it can use",
                self.rounds,
                now.window_rounds
            )?;
        }
        ps.write(now)
    }
}

/// Turns the adaptive spin controller on or off and writes the window
/// now in force.
///
/// With it on the window shrinks under a bursty-idle workload and
/// grows back; with it off the window stays where it was last set.
///
/// This is process-wide.
///
/// # Examples
///
/// `Set-FlynnelSpinAdaptive -On`
///
/// `Set-FlynnelSpinAdaptive -Off`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelSpinAdaptive",
    alias = "Set-FlySpinAdaptive",
    default_parameter_set = "On",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SpinState"]
)]
#[derive(Default)]
pub struct SetFlynnelSpinAdaptive {
    /// Let the controller move the window.
    #[param(set = "On")]
    pub on: bool,
    /// Leave the window where it was last set.
    #[param(set = "Off")]
    pub off: bool,
}

impl Cmdlet for SetFlynnelSpinAdaptive {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let action = if self.off {
            "stop the controller moving it"
        } else {
            "let the controller move it"
        };
        if !ps.should_process("the pool's spin window", action)? {
            return Ok(());
        }
        flynnel::set_spin_adaptive(!self.off);
        ps.write(spin_snapshot())
    }
}

/// Zeroes the idle-yield counter, so a following measurement counts
/// only its own yields.
///
/// # Examples
///
/// `Reset-FlynnelSpinStats`
///
/// `Reset-FlynnelSpinStats; Invoke-FlynnelMap -InputObject $a -Operation Square; Get-FlynnelSpinWindow`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Reset",
    noun = "FlynnelSpinStats",
    alias = "Reset-FlySpinStats",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SpinState"]
)]
#[derive(Default)]
pub struct ResetFlynnelSpinStats {}

impl Cmdlet for ResetFlynnelSpinStats {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process(
            "the pool's spin statistics",
            "discard what they have accumulated",
        )? {
            return Ok(());
        }
        flynnel::reset_spin_stats();
        ps.write(spin_snapshot())
    }
}

// ---------------------------------------------------------------------
// The split multiplier and what the observer sees
// ---------------------------------------------------------------------

/// The leaf-splitting multiplier and the window it was derived from.
#[psclass(name = "Flynnel.SplitState")]
#[derive(Clone, Default)]
pub struct SplitState {
    /// The multiplier in force, between one and eight.
    pub multiplier: u32,
    /// Leaves the observer has timed in the current window.
    pub leaf_count: u64,
    /// Items those leaves covered.
    pub leaf_items: u64,
    /// Mean nanoseconds a leaf took, null until enough leaves have
    /// reported to mean anything.
    pub mean_leaf_ns: Option<u64>,
    /// Nanoseconds an item took, null on the same condition.
    pub per_item_ns: Option<u64>,
    /// Spread of the per-item cost, in parts per thousand of the mean
    /// squared. Null until the window has enough leaves, and while the
    /// mean item costs under the 256 ns unit it is squared in.
    pub per_item_cv2_per_mille: Option<u64>,
    /// Spread of the whole-leaf cost, on the same scale, and null on the
    /// same conditions with the mean leaf in place of the mean item.
    pub leaf_cv2_per_mille: Option<u64>,
}

pub(crate) fn split_snapshot() -> SplitState {
    let stats = flynnel::sched::split_observer::snapshot_leaf_stats();
    SplitState {
        multiplier: flynnel::sched::split_observer::split_multiplier(),
        leaf_count: stats.count,
        leaf_items: stats.items,
        mean_leaf_ns: flynnel::sched::split_observer::observed_mean_leaf_ns(),
        per_item_ns: flynnel::sched::split_observer::observed_per_item_ns(stats),
        per_item_cv2_per_mille: flynnel::sched::split_observer::per_item_cv_squared_per_mille(
            stats,
        ),
        leaf_cv2_per_mille: flynnel::sched::split_observer::leaf_cv_squared_per_mille(stats),
    }
}

/// Reads the leaf-splitting multiplier and the window the observer
/// derived it from: how many leaves it timed, what they covered, and
/// the spread of their cost.
///
/// A figure the window is too sparse to support comes back as nothing
/// rather than as zero, because a zero spread and an unmeasured one
/// are different facts and only one of them is about the workload.
///
/// # Examples
///
/// `Get-FlynnelSplitMultiplier`
///
/// `(Get-FlynnelSplitMultiplier).PerItemCv2PerMille`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelSplitMultiplier",
    alias = "Get-FlySplitMultiplier",
    output = ["Flynnel.SplitState"]
)]
#[derive(Default)]
pub struct GetFlynnelSplitMultiplier {}

impl Cmdlet for GetFlynnelSplitMultiplier {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        ps.write(split_snapshot())
    }
}

/// Sets the leaf-splitting multiplier and writes back what is now in
/// force.
///
/// The value is clamped to between one and eight. With the observer
/// running, it overwrites this on its next window, so a pinned
/// multiplier stays in effect only while the observer is not started.
///
/// This is process-wide.
///
/// # Examples
///
/// `Set-FlynnelSplitMultiplier -Value 4`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelSplitMultiplier",
    alias = "Set-FlySplitMultiplier",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SplitState"]
)]
#[derive(Default)]
pub struct SetFlynnelSplitMultiplier {
    /// The multiplier, clamped to one through eight.
    #[param(mandatory, position = 0)]
    pub value: u32,
}

impl Cmdlet for SetFlynnelSplitMultiplier {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let action = format!("set it to {}", self.value);
        if !ps.should_process("the pool's split multiplier", &action)? {
            return Ok(());
        }
        flynnel::sched::split_observer::set_split_multiplier(self.value);
        let now = split_snapshot();
        if now.multiplier != self.value {
            pwrs::warning!(
                ps,
                "asked for {} and the multiplier reads {}; it is clamped to one through eight",
                self.value,
                now.multiplier
            )?;
        }
        ps.write(now)
    }
}

/// Zeroes the observer's leaf window, so the next figures describe
/// only what follows.
///
/// # Examples
///
/// `Reset-FlynnelSplitStats`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Reset",
    noun = "FlynnelSplitStats",
    alias = "Reset-FlySplitStats",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SplitState"]
)]
#[derive(Default)]
pub struct ResetFlynnelSplitStats {}

impl Cmdlet for ResetFlynnelSplitStats {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        if !ps.should_process(
            "the pool's split statistics",
            "discard what they have accumulated",
        )? {
            return Ok(());
        }
        flynnel::sched::split_observer::reset_leaf_stats();
        ps.write(split_snapshot())
    }
}

/// Starts the background observer that retunes the split multiplier
/// from the pool's measured steal rate.
///
/// Safe to call twice: the observer starts once per process, and a
/// second call writes the state without starting another.
///
/// The observer runs on the IO pool and resubmits itself each window,
/// so without an IO pool it cannot start. The crate's own start is a
/// silent no-op in that case; this warns instead, because a multiplier
/// nothing is retuning reads exactly like one that is.
///
/// # Examples
///
/// `Start-FlynnelSplitObserver`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Start",
    noun = "FlynnelSplitObserver",
    alias = "Start-FlySplitObserver",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.SplitState"]
)]
#[derive(Default)]
pub struct StartFlynnelSplitObserver {}

impl Cmdlet for StartFlynnelSplitObserver {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let has_io_pool = flynnel::sched::global_io_pool().is_some();
        let action = if has_io_pool {
            "start it on the IO pool"
        } else {
            "start it, which does nothing without an IO pool"
        };
        if !ps.should_process("the split observer", action)? {
            return Ok(());
        }
        flynnel::sched::split_observer::spawn_observer();
        if !has_io_pool {
            pwrs::warning!(
                ps,
                "there is no IO pool in this process, so the observer did not start and the \
                 split multiplier will stay where it is; set FLYNNEL_SCHED_SMT_AS_IO=1 before \
                 the pool starts, or build one with New-FlynnelIoPool"
            )?;
        }
        ps.write(split_snapshot())
    }
}

// ---------------------------------------------------------------------
// The IO pool
// ---------------------------------------------------------------------

/// A pool of threads for blocking work, kept off the scheduler's own
/// workers so a blocking task cannot occupy one.
#[psclass(name = "Flynnel.IoPool", mode = proxy)]
pub struct IoPool {
    /// Threads in this pool.
    pub worker_count: u64,
    #[psfield(skip)]
    inner: std::sync::Arc<flynnel::sched::io_pool::IoPool>,
}

/// The operations of a `Flynnel.IoPool`.
#[psmethods]
impl IoPool {
    /// A pool of WorkerCount threads for blocking work.
    ///
    /// A script gets to this as `[Flynnel.IoPool]::new(4)`.
    /// New-FlynnelIoPool builds its pool here as well, so the two routes
    /// make the same object, and nothing submits to either:
    /// New-FlynnelIoPool's help says why.
    pub fn new(worker_count: u32) -> PsResult<IoPool> {
        if worker_count == 0 {
            return Err(no_workers().terminating());
        }
        let inner = flynnel::sched::io_pool::IoPool::new(worker_count as usize);
        Ok(IoPool {
            worker_count: inner.worker_count() as u64,
            inner,
        })
    }

    /// Threads in this pool.
    pub fn workers(&self) -> PsResult<u64> {
        Ok(self.inner.worker_count() as u64)
    }
}

/// The refusal of a pool with no workers, which the constructor and
/// New-FlynnelIoPool's binder give in the same words.
fn no_workers() -> PsError {
    PsError::new(
        ErrorCategory::InvalidArgument,
        "FlynnelArgument",
        "WorkerCount must be at least one",
    )
}

/// Refuses a pool with no workers while WorkerCount binds, so the
/// refusal names the parameter and comes before any confirmation.
fn at_least_one_worker(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(no_workers());
    }
    Ok(())
}

/// Makes a pool of threads for blocking work.
///
/// # Nothing submits to the pool this returns
///
/// One cmdlet does route to a pool: `Measure-FlynnelFileHash
/// -UseIoPool` reads its files off one instead of off the arena. It
/// uses the process-wide pool from `global_io_pool()`, which is not
/// the object this cmdlet returns, so a pool made here starts threads
/// that stay idle however the kernels are called.
///
/// The switch cannot be pointed at that object either. The Rust pool
/// it owns is a skipped field, which is what stops a value copy from
/// including the handle, and a class with one cannot be taken as a
/// typed cmdlet parameter.
///
/// The process-wide pool is built from the environment before the
/// first dispatch: `global_io_pool()` publishes its pool once, so a
/// session that has already dispatched cannot gain one afterward.
///
/// What this cmdlet is good for, then, is starting a pool and reading
/// the width it actually got. It is said plainly because the
/// alternative is a script that creates a pool, sees the worker count
/// it set, passes `-UseIoPool`, and concludes the two are
/// connected.
///
/// A script block could not be submitted in any case: it runs only on
/// the thread that owns the pipeline.
///
/// # Examples
///
/// `$io = New-FlynnelIoPool -WorkerCount 4`
///
/// `(New-FlynnelIoPool -WorkerCount 4).WorkerCount`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelIoPool",
    alias = "New-FlyIoPool",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.IoPool"]
)]
#[derive(Default)]
pub struct NewFlynnelIoPool {
    /// How many threads, at least one.
    #[param(mandatory, position = 0, validate_with = at_least_one_worker)]
    pub worker_count: u32,
}

impl Cmdlet for NewFlynnelIoPool {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let action = format!("start {} threads", self.worker_count);
        if !ps.should_process("a new IO pool", &action)? {
            return Ok(());
        }
        ps.write(IoPool::new(self.worker_count)?)
    }
}

/// Reads the process's own IO pool.
///
/// A process where it was never started has none, and this writes a
/// warning and nothing rather than an empty pool, because an empty
/// pool and an absent one are different states.
///
/// # Examples
///
/// `Get-FlynnelIoPool`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelIoPool",
    alias = "Get-FlyIoPool",
    output = ["Flynnel.IoPool"]
)]
#[derive(Default)]
pub struct GetFlynnelIoPool {}

impl Cmdlet for GetFlynnelIoPool {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let Some(pool) = flynnel::sched::io_pool::global_io_pool() else {
            pwrs::warning!(
                ps,
                "this process has no global IO pool: nothing has started one, which is not \
                 the same as one with no workers"
            )?;
            return Ok(());
        };
        ps.write(IoPool {
            worker_count: pool.worker_count() as u64,
            inner: std::sync::Arc::clone(pool),
        })
    }
}
