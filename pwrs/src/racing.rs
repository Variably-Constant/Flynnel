//! Racing: several attempts at one piece of work, and what taking the
//! first of them buys.
//!
//! # The two shapes answer opposite questions
//!
//! `Measure-FlynnelRaceAny` fires several attempts and keeps whichever
//! finishes first, signaling the rest to stop. That is the
//! tail-latency move: where an attempt's latency varies, firing a few
//! and taking the earliest trims the slow tail. What it reports is
//! what that trim is worth on this host, as `TailRatio`: the slowest
//! arm's time divided by the winner's, so 1.0 is a race that saved
//! nothing and larger is more trimmed.
//!
//! `Measure-FlynnelExploreSelect` runs every attempt to completion and
//! picks the best by a comparator. Nothing is canceled, because a
//! slow explorer that finds the best answer is the entire point. What
//! it reports is what exploring costs: every arm is paid for.
//!
//! Run both over the same shape and the pair answers whether hedging
//! is worth it here, which is a property of the host and the workload
//! rather than of the scheduler.
//!
//! # Racing plans rather than attempts
//!
//! `Measure-FlynnelPlanRace` and `Measure-FlynnelPlanExplore` are the
//! same two shapes over candidate plans: every arm maps the same input
//! with one declared kernel, each under its own plan, all at once on one
//! pool, and a losing race arm stops at the next block it would start.
//! The winner is the plan that finished first beside the others, which
//! is what hedging across plans asks, not what a sweep of each plan alone
//! answers.
//!
//! # The call returns when every arm has returned
//!
//! Both of them. Canceling a loser does not hand the call back early;
//! it stops the loser from spending more. That is the crate's join
//! contract and the rows say so through `SlowestArmNs`, which is what
//! the call actually waited for.
//!
//! # Cancellation is observed, not imposed
//!
//! A losing arm stops at its next check, not the instant a peer wins,
//! so the body here polls the token between blocks of work rather than
//! per item: a token read per item would cost more than the work it
//! guards. `CanceledEarly` counts the arms that saw it and stopped,
//! and a race where none did is a race whose arms all finished before
//! the winner's signal reached them, which is a real answer about how
//! even this host is.
//!
//! # What is not bound here, and why
//!
//! The other seven racing entry points need an arm that can decline,
//! refute or disagree with another arm. Every body this module can
//! offer is a declared deterministic kernel: it cannot answer None to
//! a contract it failed, it has nothing to refute, and two arms of it
//! agree by construction. A cmdlet over `race_agree` would always
//! answer unanimous, which would be a property of the binding rather
//! than of the work. They carry census entries saying so.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

use crate::slot::OnceSlot;

use pwrs::prelude::*;

use flynnel::kernels::{self, BlockError, Job};
use flynnel::sched::par_iter::{for_each_chunk_indexed_min_leaf, last_background_stopped};
use flynnel::{CancelToken, JobPlan, explore_select, race_any};

use crate::host::arg_err;
use crate::kernels::{MapOp, MapOperands, check_operands, map_each};
use crate::plan::Plan;
use crate::validate::{above_zero_u32, attempts_above_zero};

/// How often an arm looks at the cancel token, in items.
///
/// A read per item costs more than the arithmetic it guards; a read
/// per arm would never see a signal at all. Between blocks is where a
/// poll is cheap and still timely.
const POLL_EVERY: usize = 4096;

/// The plan every racing cmdlet dispatches its arms under: one arm per
/// leaf, each declared to cost the collapse threshold dispatches route
/// on, and at least a nanosecond, the least cost that keeps the arms
/// from running inline one after another. Every arm then starts at once,
/// as the help says, whatever an arm really costs. In a background scope's
/// script the plan is background work, and a race still runs every arm.
fn arms_plan(n: usize) -> JobPlan {
    let per_arm = flynnel::sched::par_iter::routing_dispatch_profile()
        .collapse_threshold_ns
        .clamp(1, u64::from(u32::MAX)) as u32;
    crate::scope::lane(JobPlan::bare(0, n as u32).with_estimated_per_item_ns(per_arm))
}

/// What one arm of a race did.
#[psclass(name = "Flynnel.RaceArm")]
#[derive(Clone, Default)]
pub struct RaceArm {
    /// Which attempt this was.
    pub index: u32,
    /// How long it ran.
    pub elapsed_ns: u64,
    /// Items it got through before it stopped or finished.
    pub items_done: u32,
    /// Whether it saw the cancel signal and stopped short. False on
    /// the winner, and false on a loser that finished before the
    /// signal reached it.
    pub canceled_early: bool,
    /// Whether this arm won.
    pub won: bool,
    /// Its checksum, so the arms can be compared and the optimizer
    /// cannot delete the loop. Arms that ran to completion agree.
    pub checksum: f64,
}

/// What a race cost and what it saved.
#[psclass(name = "Flynnel.RaceOutcome")]
#[derive(Clone, Default)]
pub struct RaceOutcome {
    /// Attempts fired.
    pub attempts: u32,
    /// The attempt that won.
    pub winner_index: u32,
    /// How long the winner took.
    pub winner_ns: u64,
    /// How long the slowest arm took. The call waited for this,
    /// because canceling a loser stops it spending more rather than
    /// handing the call back.
    pub slowest_arm_ns: u64,
    /// Wall time of the whole call.
    pub total_ns: u64,
    /// Arms that saw the cancel signal and stopped short. Zero means
    /// every loser finished before the winner's signal reached it,
    /// which says this host's arms are even rather than that
    /// cancellation is broken.
    pub canceled_early: u32,
    /// The slowest arm's time over the winner's. What hedging trimmed
    /// on this host for this shape: 1.0 is a race that saved nothing.
    pub tail_ratio: f64,
    /// Items each arm was given.
    pub count: u32,
}

/// The slowest arm's time over the winner's, which is what hedging
/// trimmed.
///
/// One function because two rows carry this field and a ratio is the
/// kind of thing that gets written the other way round: the operands
/// here already appeared reversed in one place, stated against the
/// code that produces them.
///
/// A winner of zero means the race was too short to time, and 1.0
/// says what that is worth, which is nothing.
fn tail_ratio_of(slowest_ns: u64, winner_ns: u64) -> f64 {
    if winner_ns == 0 {
        1.0
    } else {
        slowest_ns as f64 / winner_ns as f64
    }
}

/// One arm's work: the declared operation over its own range, looking
/// at the cancel token between blocks.
fn run_arm(
    index: usize,
    count: usize,
    reps: u32,
    each: &(dyn Fn(&mut f64) + Send + Sync),
    token: Option<&CancelToken>,
) -> RaceArm {
    let t0 = std::time::Instant::now();
    let mut acc = 0.0f64;
    let mut done = 0usize;
    let mut canceled = false;
    while done < count {
        if let Some(t) = token
            && t.is_canceled()
        {
            canceled = true;
            break;
        }
        let end = (done + POLL_EVERY).min(count);
        for i in done..end {
            // Above zero and small, so every declared operation
            // answers finitely: Log and Sqrt are defined and Exp does
            // not overflow.
            let mut x = 1.0 + (i % 64) as f64 * 0.125;
            for _ in 0..reps {
                each(&mut x);
            }
            acc += x;
        }
        done = end;
    }
    RaceArm {
        index: index as u32,
        elapsed_ns: t0.elapsed().as_nanos() as u64,
        items_done: done as u32,
        canceled_early: canceled,
        won: false,
        checksum: acc,
    }
}

/// Fires several attempts at one declared operation and keeps
/// whichever finishes first, signaling the rest to stop.
///
/// The tail-latency move. Where an attempt's latency varies, firing a
/// few and taking the earliest trims the slow tail, and TailRatio is
/// what that trim was worth here: the slowest arm's time over the
/// winner's, where 1.0 is a race that saved nothing.
///
/// The call returns once every arm has returned. Canceling a loser
/// stops it spending more; it does not hand the call back early, and
/// SlowestArmNs is what the call actually waited for. That is the
/// crate's join contract and this cmdlet does not pretend otherwise.
///
/// CanceledEarly counts the arms that saw the signal and stopped.
/// Zero is a real answer and the common one at small sizes: it means
/// every loser finished before the winner's signal reached it, which
/// says the arms on this host are even rather than that cancellation
/// failed. Raise Count or Repetitions to give the signal time to
/// arrive.
///
/// Every arm runs the same body, so a difference between them is the
/// host and not the work. That is the point: what is being measured is
/// the spread this machine puts on identical attempts.
///
/// # Examples
///
/// `Measure-FlynnelRaceAny -Count 200000 -Attempts 8 -Operation Sqrt`
///
/// `(Measure-FlynnelRaceAny -Count 500000 -Attempts 16 -Operation Exp).TailRatio`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelRaceAny",
    alias = "Measure-FlyRaceAny",
    output = ["Flynnel.RaceOutcome"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelRaceAny {
    /// Items each arm is given.
    #[param(mandatory, position = 0, validate_with = above_zero_u32)]
    pub count: u32,
    /// How many attempts to fire.
    #[param(position = 1, validate_with = attempts_above_zero)]
    pub attempts: Option<u32>,
    /// The declared operation each item goes through.
    #[param(position = 2)]
    pub operation: MapOp,
    /// How many times to apply it per item, which is the lever for
    /// per-item weight.
    #[param]
    pub repetitions: Option<u32>,
    /// Write a row per arm as well as the outcome, for a caller
    /// looking at the spread rather than the summary.
    #[param]
    pub include_arms: bool,
    /// Clamp's lower bound.
    #[param]
    pub min: Option<f64>,
    /// Clamp's upper bound.
    #[param]
    pub max: Option<f64>,
    /// Scale's multiplier.
    #[param]
    pub factor: Option<f64>,
    /// Offset's addend.
    #[param]
    pub addend: Option<f64>,
}

/// The operands shared by both cmdlets here.
fn operands(
    min: Option<f64>,
    max: Option<f64>,
    factor: Option<f64>,
    addend: Option<f64>,
) -> MapOperands {
    MapOperands {
        min,
        max,
        factor,
        addend,
    }
}

/// Attempts, four when unset. Zero is refused while binding: a race of
/// none has no winner, and the crate answers None rather than erroring,
/// which a cmdlet must not turn into an empty row.
fn attempt_count(attempts: Option<u32>) -> usize {
    match attempts {
        Some(n) => n as usize,
        None => 4,
    }
}

impl Cmdlet for MeasureFlynnelRaceAny {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelRaceAny {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelRaceAny {
    /// Races the attempts and writes the outcome, and each arm when asked,
    /// to `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let count = self.count as usize;
        let n = attempt_count(self.attempts);
        let reps = self.repetitions.unwrap_or(1).max(1);
        let each: Arc<dyn Fn(&mut f64) + Send + Sync> = map_each(
            self.operation,
            operands(self.min, self.max, self.factor, self.addend),
        )?
        .into();
        let plan = arms_plan(n);

        // The arms write their own rows here rather than through the
        // race's return, because race_any hands back only the winner
        // and the spread across the losers is most of the answer.
        let arms: Arc<Vec<OnceSlot<RaceArm>>> =
            Arc::new((0..n).map(|_| OnceSlot::new()).collect());
        let canceled = Arc::new(AtomicU32::new(0));

        let body = Arc::clone(&each);
        let slots = Arc::clone(&arms);
        let counter = Arc::clone(&canceled);
        let t0 = std::time::Instant::now();
        let won = race_any(&plan, n, move |i, token| {
            let arm = run_arm(i, count, reps, body.as_ref(), Some(token));
            if arm.canceled_early {
                counter.fetch_add(1, Ordering::Relaxed);
            }
            let elapsed = arm.elapsed_ns;
            // Each arm owns slot i alone, so the put always keeps its row.
            slots[i].put(arm);
            elapsed
        });
        let total_ns = t0.elapsed().as_nanos() as u64;

        let Some((winner_index, winner_ns)) = won else {
            return Err(arg_err("the race returned no winner, which needs at least one attempt")
                .terminating());
        };

        let mut rows: Vec<RaceArm> = Vec::with_capacity(n);
        for (i, slot) in arms.iter().enumerate() {
            match slot.take() {
                Some(mut arm) => {
                    arm.won = i == winner_index;
                    rows.push(arm);
                }
                // An arm with no row never ran its body, which is a
                // finding rather than a gap to skip over.
                None => {
                    return Err(arg_err(format!(
                        "attempt {i} left no row, so it never ran and the outcome below \
                         would describe fewer arms than were fired"
                    ))
                    .terminating());
                }
            }
        }
        let slowest = rows.iter().map(|a| a.elapsed_ns).max().unwrap_or(winner_ns);

        out.write(RaceOutcome {
            attempts: n as u32,
            winner_index: winner_index as u32,
            winner_ns,
            slowest_arm_ns: slowest,
            total_ns,
            canceled_early: canceled.load(Ordering::Relaxed),
            tail_ratio: tail_ratio_of(slowest, winner_ns),
            count: self.count,
        })?;
        if self.include_arms {
            for arm in rows {
                out.write(arm)?;
            }
        }
        Ok(())
    }
}

/// Runs every attempt at one declared operation to completion and
/// reports the fastest, canceling nothing.
///
/// The complement of Measure-FlynnelRaceAny. Nothing is canceled
/// because a slow explorer that finds the best answer is the entire
/// point of this shape, so what this reports is what exploring costs:
/// every arm is paid for, and TotalNs covers all of them.
///
/// The comparator here is wall time, with the earlier index kept on a
/// tie, so the winner is the fastest arm and is deterministic given
/// deterministic arms.
///
/// Run this and Measure-FlynnelRaceAny over the same shape and the
/// pair says whether hedging is worth it on this host: the race's
/// TailRatio is what canceling saved, and this cmdlet's spread is
/// what it would have cost to keep every arm.
///
/// # Examples
///
/// `Measure-FlynnelExploreSelect -Count 200000 -Attempts 8 -Operation Sqrt`
///
/// `Measure-FlynnelExploreSelect -Count 200000 -Attempts 8 -Operation Sqrt -IncludeArms`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelExploreSelect",
    alias = "Measure-FlyExploreSelect",
    output = ["Flynnel.RaceOutcome"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelExploreSelect {
    /// Items each arm is given.
    #[param(mandatory, position = 0, validate_with = above_zero_u32)]
    pub count: u32,
    /// How many attempts to run.
    #[param(position = 1, validate_with = attempts_above_zero)]
    pub attempts: Option<u32>,
    /// The declared operation each item goes through.
    #[param(position = 2)]
    pub operation: MapOp,
    /// How many times to apply it per item.
    #[param]
    pub repetitions: Option<u32>,
    /// Write a row per arm as well as the outcome.
    #[param]
    pub include_arms: bool,
    /// Clamp's lower bound.
    #[param]
    pub min: Option<f64>,
    /// Clamp's upper bound.
    #[param]
    pub max: Option<f64>,
    /// Scale's multiplier.
    #[param]
    pub factor: Option<f64>,
    /// Offset's addend.
    #[param]
    pub addend: Option<f64>,
}

impl Cmdlet for MeasureFlynnelExploreSelect {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelExploreSelect {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelExploreSelect {
    /// Runs every attempt to completion and writes the outcome, and each
    /// arm when asked, to `out`: the pipeline, or the command's job under
    /// -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let count = self.count as usize;
        let n = attempt_count(self.attempts);
        let reps = self.repetitions.unwrap_or(1).max(1);
        let each: Arc<dyn Fn(&mut f64) + Send + Sync> = map_each(
            self.operation,
            operands(self.min, self.max, self.factor, self.addend),
        )?
        .into();
        let plan = arms_plan(n);

        // Every arm's row is collected here, because explore_select
        // hands back only the winner and the spread is the answer.
        let slots: Arc<Vec<OnceSlot<RaceArm>>> =
            Arc::new((0..n).map(|_| OnceSlot::new()).collect());
        let body = Arc::clone(&each);
        let keep = Arc::clone(&slots);

        let t0 = std::time::Instant::now();
        let picked = explore_select(
            &plan,
            n,
            move |i| {
                // No token: this shape cancels nothing.
                let arm = run_arm(i, count, reps, body.as_ref(), None);
                let elapsed = arm.elapsed_ns;
                keep[i].put(arm);
                elapsed
            },
            // Fastest wins; the crate keeps the earlier index on a tie.
            |a, b| a < b,
        );
        let total_ns = t0.elapsed().as_nanos() as u64;

        let Some((winner_index, winner_ns)) = picked else {
            return Err(arg_err("the exploration returned nothing, which needs at least one attempt")
                .terminating());
        };

        let mut rows: Vec<RaceArm> = Vec::with_capacity(n);
        for (i, slot) in slots.iter().enumerate() {
            match slot.take() {
                Some(mut arm) => {
                    arm.won = i == winner_index;
                    rows.push(arm);
                }
                None => {
                    return Err(arg_err(format!(
                        "attempt {i} left no row, so it never ran and the outcome below \
                         would describe fewer arms than were run"
                    ))
                    .terminating());
                }
            }
        }
        let slowest = rows.iter().map(|a| a.elapsed_ns).max().unwrap_or(winner_ns);

        out.write(RaceOutcome {
            attempts: n as u32,
            winner_index: winner_index as u32,
            winner_ns,
            slowest_arm_ns: slowest,
            total_ns,
            // Nothing is canceled in this shape, and a zero here is
            // the shape rather than a host that was even.
            canceled_early: 0,
            tail_ratio: tail_ratio_of(slowest, winner_ns),
            count: self.count,
        })?;
        if self.include_arms {
            for arm in rows {
                out.write(arm)?;
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------
// Racing candidate plans over one declared kernel
// ---------------------------------------------------------------------

/// What one candidate plan's arm did.
#[psclass(name = "Flynnel.PlanArm")]
#[derive(Clone, Default)]
pub struct PlanArm {
    /// Which candidate this was: its place in -Plan.
    pub index: u32,
    /// The candidate it ran under.
    pub plan: Plan,
    /// How long after the race or exploration began this arm started
    /// mapping. Arms that started together read close to each other; an
    /// arm that waited for a worker reads later by that wait.
    pub started_ns: u64,
    /// How long it ran.
    pub elapsed_ns: u64,
    /// Blocks it ran before it stopped or finished.
    pub blocks_done: u32,
    /// Blocks the kernel cut the input into.
    pub blocks: u32,
    /// Whether it saw the cancel signal and stopped short. False on the
    /// winner, and on a loser that finished before the signal reached
    /// it.
    pub canceled_early: bool,
    /// Whether this arm won.
    pub won: bool,
    /// The sum of the arm's output, empty for an arm that stopped short.
    /// Arms that finished agree, because every one ran the same kernel
    /// over the same input.
    pub checksum: Option<f64>,
}

/// One arm's outcome before its row is written: everything but the
/// plan, which the row takes from -Plan by index.
struct PlanRun {
    started_ns: u64,
    elapsed_ns: u64,
    blocks_done: u32,
    blocks: u32,
    canceled_early: bool,
    /// The arm's output when it ran every block, summed into its row's
    /// checksum once the race or exploration is over, outside every
    /// arm's time.
    output: Option<Vec<f64>>,
    /// A refusal the kernel answered for a reason other than the cancel.
    refused: Option<String>,
}

/// One copy of `input` per arm, each in a slot its arm takes, all made
/// before any arm starts, so no arm's start waits on copying its input
/// and a race is decided by the plans alone.
fn arm_inputs(input: &[f64], n: usize) -> Vec<OnceSlot<Vec<f64>>> {
    (0..n)
        .map(|_| {
            let slot = OnceSlot::new();
            slot.put(input.to_vec());
            slot
        })
        .collect()
}

/// One arm: the declared map over `data`, the arm's own copy of the
/// input, each phase's blocks dispatched under `plan`, the cancel token
/// read before every block. `begun` is when the race or exploration
/// began, which the arm's start is reported against.
///
/// A block the token stopped is left unrun, so the kernel's phase cannot
/// end and the job refuses; that refusal is the cancel, and the arm
/// reports the blocks it ran.
fn plan_arm(
    plan: &JobPlan,
    begun: std::time::Instant,
    mut data: Vec<f64>,
    op: MapOp,
    operands: MapOperands,
    token: Option<&CancelToken>,
) -> PlanRun {
    let t0 = std::time::Instant::now();
    let started_ns = t0.saturating_duration_since(begun).as_nanos() as u64;
    let done = AtomicU32::new(0);
    let blocks = AtomicU32::new(0);
    let stopped = std::sync::atomic::AtomicBool::new(false);
    let mut background_stopped = false;
    let outcome = kernels::map(&mut data, op.to_kernel(), operands).and_then(|job| {
        // A map is one phase, so its block count is phase zero's.
        blocks.store(job.blocks(0).unwrap_or(0) as u32, Ordering::Relaxed);
        kernels::drive(job, |n, body| {
            let first: OnceSlot<BlockError> = OnceSlot::new();
            let mut slots = vec![(); n];
            for_each_chunk_indexed_min_leaf(plan, &mut slots, 1, |start, chunk| {
                for b in start..start + chunk.len() {
                    if let Some(t) = token
                        && t.is_canceled()
                    {
                        stopped.store(true, Ordering::Relaxed);
                        return;
                    }
                    match body(b) {
                        Ok(()) => {
                            done.fetch_add(1, Ordering::Relaxed);
                        }
                        Err(e) => {
                            first.put(e);
                        }
                    }
                }
            });
            background_stopped |= plan.background && last_background_stopped();
            match first.take() {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    });
    let elapsed_ns = t0.elapsed().as_nanos() as u64;
    let canceled_early = stopped.load(Ordering::Relaxed);
    // A plan in the background that stopped for a foreground dispatch
    // leaves blocks unrun as the cancel does, and is reported as that
    // stop, with the job's own refusal after it.
    let refused = match (&outcome, canceled_early) {
        (Err(r), false) if background_stopped => Some(format!(
            "the arm's plan is in the background and a foreground dispatch began before every \
             block had run ({})",
            r.message
        )),
        (Err(r), false) => Some(r.message.clone()),
        _ => None,
    };
    PlanRun {
        started_ns,
        elapsed_ns,
        blocks_done: done.load(Ordering::Relaxed),
        blocks: blocks.load(Ordering::Relaxed),
        canceled_early,
        output: (outcome.is_ok() && !canceled_early).then_some(data),
        refused,
    }
}

/// The candidates and the input every arm maps, checked before any arm
/// runs.
fn plan_race_inputs(plans: &[Plan], count: u32) -> PsResult<(Vec<JobPlan>, Vec<f64>)> {
    if plans.is_empty() {
        return Err(arg_err("-Plan needs at least one candidate").terminating());
    }
    // Each candidate learns its dispatch at a keyed site of its own, so
    // the candidates of one call learn apart.
    let candidates = plans
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let site = flynnel::site_for_key(0x504C_414E_5241_4345 ^ i as u64);
            p.to_job_plan().map(|plan| plan.with_site_if_none(site))
        })
        .collect::<PsResult<Vec<_>>>()?;
    // Above zero and small, so every declared operation answers finitely,
    // as the identical-attempt cmdlets' items are.
    let input = (0..count as usize).map(|i| 1.0 + (i % 64) as f64 * 0.125).collect();
    Ok((candidates, input))
}

/// The rows of a plan race or exploration, refused when an arm's kernel
/// refused for a reason other than the cancel.
fn plan_rows(plans: &[Plan], runs: Vec<PlanRun>, winner: usize) -> PsResult<Vec<PlanArm>> {
    runs.into_iter()
        .enumerate()
        .map(|(i, run)| match run.refused {
            Some(why) => Err(PsError::new(
                ErrorCategory::InvalidResult,
                "FlynnelPlanArm",
                format!("candidate {i}'s kernel refused: {why}"),
            )
            .terminating()),
            None => Ok(PlanArm {
                index: i as u32,
                plan: plans[i].clone(),
                started_ns: run.started_ns,
                elapsed_ns: run.elapsed_ns,
                blocks_done: run.blocks_done,
                blocks: run.blocks,
                canceled_early: run.canceled_early,
                won: i == winner,
                checksum: run.output.map(|data| data.iter().sum()),
            }),
        })
        .collect()
}

/// Races one declared kernel under several candidate plans and keeps
/// whichever finishes first, signaling the rest to stop.
///
/// Every candidate maps the same Count items with the same Operation,
/// each over its own copy, its blocks dispatched under its own plan. The
/// arms run at the same time on one pool, so each arm's time is taken
/// beside the others: the winner is the plan that finishes first while
/// the rest contend for the same workers, which is the question hedging
/// across plans asks, and not the one a sweep of each plan alone
/// answers.
///
/// A losing arm reads the cancel signal before each block it starts and
/// stops there, so CanceledEarly counts the arms that stopped short and
/// BlocksDone says how far each got. The call returns once every arm has
/// returned, as Measure-FlynnelRaceAny's does.
///
/// Each candidate learns its dispatch at a site of its own, unless its
/// plan carries one.
///
/// # Examples
///
/// `$plans = 1, 4, 12 | ForEach-Object { New-FlynnelPlan -KOuter 20 -BatchSize 1000000 -Workers $_ }`
///
/// `Measure-FlynnelPlanRace -Plan $plans -Count 1000000 -Operation Sqrt -IncludeArms`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelPlanRace",
    alias = "Measure-FlyPlanRace",
    output = ["Flynnel.RaceOutcome", "Flynnel.PlanArm"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelPlanRace {
    /// The candidate plans, one arm each.
    #[param(mandatory, position = 0)]
    pub plan: Vec<Plan>,
    /// Items each arm maps.
    #[param(mandatory, position = 1, validate_with = above_zero_u32)]
    pub count: u32,
    /// The declared operation every arm maps.
    #[param(position = 2)]
    pub operation: MapOp,
    /// Write a row per arm as well as the outcome.
    #[param]
    pub include_arms: bool,
    /// Clamp's lower bound.
    #[param]
    pub min: Option<f64>,
    /// Clamp's upper bound.
    #[param]
    pub max: Option<f64>,
    /// Scale's multiplier.
    #[param]
    pub factor: Option<f64>,
    /// Offset's addend.
    #[param]
    pub addend: Option<f64>,
}

impl Cmdlet for MeasureFlynnelPlanRace {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelPlanRace {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelPlanRace {
    /// Races the candidate plans and writes the outcome, and each arm when
    /// asked, to `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (candidates, input) = plan_race_inputs(&self.plan, self.count)?;
        let operands = operands(self.min, self.max, self.factor, self.addend);
        // The operands are checked once here, before any arm runs.
        check_operands(self.operation, operands)?;
        let n = candidates.len();
        let runs: Arc<Vec<OnceSlot<PlanRun>>> = Arc::new((0..n).map(|_| OnceSlot::new()).collect());
        let slots = Arc::clone(&runs);
        let op = self.operation;
        let candidates = Arc::new(candidates);
        let arms = Arc::clone(&candidates);
        let inputs = Arc::new(arm_inputs(&input, n));
        let copies = Arc::clone(&inputs);
        let t0 = std::time::Instant::now();
        let won = race_any(&arms_plan(n), n, move |i, token| {
            let data = copies[i]
                .take()
                .expect("race_any runs each attempt once, so its copy is still in its slot");
            let run = plan_arm(&arms[i], t0, data, op, operands, Some(token));
            let elapsed = run.elapsed_ns;
            slots[i].put(run);
            elapsed
        });
        let total_ns = t0.elapsed().as_nanos() as u64;
        let Some((winner_index, winner_ns)) = won else {
            return Err(arg_err("the race returned no winner, which needs at least one candidate")
                .terminating());
        };
        let mut collected = Vec::with_capacity(n);
        for (i, slot) in runs.iter().enumerate() {
            match slot.take() {
                Some(run) => collected.push(run),
                None => {
                    return Err(arg_err(format!(
                        "candidate {i} left no row, so it never ran and the outcome would \
                         describe fewer arms than were fired"
                    ))
                    .terminating());
                }
            }
        }
        let rows = plan_rows(&self.plan, collected, winner_index)?;
        let slowest = rows.iter().map(|a| a.elapsed_ns).max().unwrap_or(winner_ns);
        out.write(RaceOutcome {
            attempts: n as u32,
            winner_index: winner_index as u32,
            winner_ns,
            slowest_arm_ns: slowest,
            total_ns,
            canceled_early: rows.iter().filter(|a| a.canceled_early).count() as u32,
            tail_ratio: tail_ratio_of(slowest, winner_ns),
            count: self.count,
        })?;
        if self.include_arms {
            for arm in rows {
                out.write(arm)?;
            }
        }
        Ok(())
    }
}

/// Runs one declared kernel under every candidate plan to completion and
/// reports the fastest, canceling nothing.
///
/// The complement of Measure-FlynnelPlanRace over the same candidates:
/// every arm maps all Count items and is paid for, the winner is the
/// candidate with the least wall time, and the earlier one is kept on a
/// tie. The arms run at the same time on one pool, so each time is taken
/// beside the others, as the race's are.
///
/// # Examples
///
/// `Measure-FlynnelPlanExplore -Plan $plans -Count 1000000 -Operation Sqrt -IncludeArms`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Measure",
    noun = "FlynnelPlanExplore",
    alias = "Measure-FlyPlanExplore",
    output = ["Flynnel.RaceOutcome", "Flynnel.PlanArm"],
    as_job = "runtime"
)]
#[derive(Default, Clone)]
pub struct MeasureFlynnelPlanExplore {
    /// The candidate plans, one arm each.
    #[param(mandatory, position = 0)]
    pub plan: Vec<Plan>,
    /// Items each arm maps.
    #[param(mandatory, position = 1, validate_with = above_zero_u32)]
    pub count: u32,
    /// The declared operation every arm maps.
    #[param(position = 2)]
    pub operation: MapOp,
    /// Write a row per arm as well as the outcome.
    #[param]
    pub include_arms: bool,
    /// Clamp's lower bound.
    #[param]
    pub min: Option<f64>,
    /// Clamp's upper bound.
    #[param]
    pub max: Option<f64>,
    /// Scale's multiplier.
    #[param]
    pub factor: Option<f64>,
    /// Offset's addend.
    #[param]
    pub addend: Option<f64>,
}

impl Cmdlet for MeasureFlynnelPlanExplore {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for MeasureFlynnelPlanExplore {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl MeasureFlynnelPlanExplore {
    /// Runs every candidate plan to completion and writes the outcome, and
    /// each arm when asked, to `out`: the pipeline, or the command's job
    /// under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        let (candidates, input) = plan_race_inputs(&self.plan, self.count)?;
        let operands = operands(self.min, self.max, self.factor, self.addend);
        check_operands(self.operation, operands)?;
        let n = candidates.len();
        let op = self.operation;
        let inputs = arm_inputs(&input, n);
        let t0 = std::time::Instant::now();
        let runs: Vec<OnceSlot<PlanRun>> = (0..n).map(|_| OnceSlot::new()).collect();
        let picked = explore_select(
            &arms_plan(n),
            n,
            |i| {
                let data = inputs[i]
                    .take()
                    .expect("explore_select runs each explorer once, so its copy is still in its slot");
                let run = plan_arm(&candidates[i], t0, data, op, operands, None);
                let elapsed = run.elapsed_ns;
                runs[i].put(run);
                elapsed
            },
            // Fastest wins; the crate keeps the earlier index on a tie.
            |a, b| a < b,
        );
        let total_ns = t0.elapsed().as_nanos() as u64;
        let Some((winner_index, winner_ns)) = picked else {
            return Err(arg_err("the exploration returned nothing, which needs at least one candidate")
                .terminating());
        };
        let mut collected = Vec::with_capacity(n);
        for (i, slot) in runs.iter().enumerate() {
            match slot.take() {
                Some(run) => collected.push(run),
                None => {
                    return Err(arg_err(format!(
                        "candidate {i} left no row, so it never ran and the outcome would \
                         describe fewer arms than were run"
                    ))
                    .terminating());
                }
            }
        }
        let rows = plan_rows(&self.plan, collected, winner_index)?;
        let slowest = rows.iter().map(|a| a.elapsed_ns).max().unwrap_or(winner_ns);
        out.write(RaceOutcome {
            attempts: n as u32,
            winner_index: winner_index as u32,
            winner_ns,
            slowest_arm_ns: slowest,
            total_ns,
            // Nothing is canceled in this shape.
            canceled_early: 0,
            tail_ratio: tail_ratio_of(slowest, winner_ns),
            count: self.count,
        })?;
        if self.include_arms {
            for arm in rows {
                out.write(arm)?;
            }
        }
        Ok(())
    }
}
