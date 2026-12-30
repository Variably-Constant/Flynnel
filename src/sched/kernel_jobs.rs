//! Runs a built-in operation on the pool.
//!
//! [`crate::kernels`] cuts an operation's input into blocks and combines
//! what the blocks give. It runs no block itself. [`run_job`] runs them on
//! this crate's workers.

use core::hash::{Hash, Hasher};
use core::ops::Range;
use std::panic::Location;

use crate::kernels::{self, BlockError, Job, Refusal};
use crate::sched::call_site::{site_for_key, site_for_location};
use crate::sched::par_iter::{Walk, dispatch_indexed, last_background_stopped};
use crate::sched::plan::JobPlan;
use crate::sched::set_once::SetOnce;

/// Run `job` on the workers and return its result.
///
/// `items` is the length of the job's input: the elements of an array, the
/// bytes of a text, or the number of files. `plan` sets how the job's blocks
/// are dispatched. It cannot change the result, because a job cuts its
/// blocks from its input alone. A time that the plan states with
/// [`JobPlan::with_estimated_per_item_ns`] is the time for one of `items`.
///
/// The dispatch is measured at the caller's source line, as every dispatch
/// of this crate is, unless the plan names a site.
///
/// # Errors
///
/// What the job refuses. When the plan is [in the
/// background](JobPlan::in_background) and its dispatch stops before every
/// block has run, the refusal's id is [`RefusalId::BackgroundStopped`].
///
/// [`RefusalId::BackgroundStopped`]: crate::kernels::RefusalId::BackgroundStopped
///
/// # Examples
///
/// ```
/// use flynnel::kernels::{self, ReduceOp, Refusal};
/// use flynnel::{JobPlan, run_job};
///
/// let numbers = vec![0.5; 100_000];
/// let plan = JobPlan::new(0, 100_000);
/// let job = kernels::reduce(&numbers, ReduceOp::Sum, None, None)?;
/// let sum = run_job(&plan, numbers.len(), job)?;
/// assert_eq!(sum.value, Some(50_000.0));
/// # Ok::<(), Refusal>(())
/// ```
#[track_caller]
pub fn run_job<J: Job>(plan: &JobPlan, items: usize, job: J) -> Result<J::Answer, Refusal> {
    run_job_from(Location::caller(), plan, items, job)
}

/// [`run_job`], measured at the source line `from`.
///
/// For a function that runs jobs for its own callers from inside a closure,
/// where the callers' lines are no longer known. It reads
/// [`Location::caller`] before the closure and passes it here, so each of
/// its callers is measured separately.
///
/// With the [`kernel_phase_sites`] lever on, each phase of a job whose plan
/// names no site is measured at a site of its own, which its line, its
/// phase and the size of its blocks select.
///
/// [`kernel_phase_sites`]: crate::sched::levers::kernel_phase_sites
///
/// # Errors
///
/// As [`run_job`].
pub fn run_job_from<J: Job>(
    from: &'static Location<'static>,
    plan: &JobPlan,
    items: usize,
    job: J,
) -> Result<J::Answer, Refusal> {
    let by_phase = plan.site.is_none() && crate::sched::levers::kernel_phase_sites();
    let kernel = by_phase.then(|| line_id(from));
    let mut located = plan.with_site_if_none(site_for_location(from));
    let mut phase = 0usize;
    let mut stopped = false;
    let answer = kernels::drive(job, |blocks, run_block| {
        // The phase's first error; one that a later block returns is dropped.
        let first: SetOnce<BlockError> = SetOnce::new();
        let run_blocks = |some: Range<usize>| {
            for block in some {
                if let Err(error) = run_block(block) {
                    first.get_or_build(|| error);
                }
            }
        };
        if blocks > 0 {
            let block_items = items.div_ceil(blocks);
            if let Some(kernel) = kernel {
                located = plan.with_site(site_for_key(phase_site_key(kernel, phase, block_items)));
            }
            let dispatch = timed_by_block(located, block_items);
            dispatch_indexed(&dispatch, blocks, Walk::from_least(1), &|start, count| {
                run_blocks(start..start + count);
            });
            stopped = dispatch.background && last_background_stopped();
        }
        phase += 1;
        match first.get() {
            Some(error) => Err(*error),
            None => Ok(()),
        }
    });
    // A phase with a block unrun cannot end, so a job whose last dispatch
    // stopped has refused, and names the block rather than the stop.
    if stopped && answer.is_err() {
        return Err(Refusal::background_stopped());
    }
    answer
}

/// `plan` for a dispatch whose items are blocks of `block_items` items each:
/// a time that the caller stated for one item becomes the time for one block.
///
/// The plan's profile stays as the time for one item set it, since a block
/// of cheap items is cheap work of a greater length.
pub(crate) fn timed_by_block(mut plan: JobPlan, block_items: usize) -> JobPlan {
    if plan.estimated_per_item_ns_explicit
        && let Some(item_ns) = plan.estimated_per_item_ns
    {
        let block_ns = u64::from(item_ns).saturating_mul(block_items as u64);
        plan.estimated_per_item_ns = Some(block_ns.min(u64::from(u32::MAX)) as u32);
    }
    plan
}

/// A source line as a number, for [`phase_site_key`].
fn line_id(at: &Location<'_>) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    at.file().hash(&mut hasher);
    at.line().hash(&mut hasher);
    at.column().hash(&mut hasher);
    hasher.finish()
}

/// The key of the site where one phase of a kernel is measured: the kernel,
/// the phase, and the base-2 logarithm of the phase's block size in items.
///
/// Blocks within a factor of two of each other share a site, so a kernel
/// adds at most its phases times the size classes of its inputs: three
/// phases for the sort, and 32 classes for any input that fits in a .NET
/// array.
fn phase_site_key(kernel: u64, phase: usize, block_items: usize) -> u64 {
    let mut hasher = std::hash::DefaultHasher::new();
    kernel.hash(&mut hasher);
    phase.hash(&mut hasher);
    block_items.max(1).ilog2().hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{MapOp, MapOperands, ReduceOp, RefusalId, drive_serial};

    fn numbers(count: usize) -> Vec<f64> {
        (0..count).map(|i| (i % 1_013) as f64 - 500.0).collect()
    }

    #[test]
    fn a_job_on_the_pool_returns_what_it_returns_on_one_thread() {
        let counts = [0, 1, 2_048, 100_000, 1_000_000];
        for count in counts.into_iter().filter(|count| !cfg!(miri) || *count <= 2_048) {
            let input = numbers(count);
            let plan = JobPlan::new(0, count as u32);

            let mut mapped = input.clone();
            let mut serial = input.clone();
            let square = |data| kernels::map(data, MapOp::Square, MapOperands::default());
            run_job(&plan, count, square(&mut mapped).expect("a map")).expect("it finishes");
            drive_serial(square(&mut serial).expect("a map")).expect("it finishes");
            assert_eq!(mapped, serial, "{count} numbers squared");

            let total = || kernels::reduce(&input, ReduceOp::Sum, None, None).expect("a sum");
            assert_eq!(
                run_job(&plan, count, total()).expect("it finishes").value,
                drive_serial(total()).expect("it finishes").value,
                "{count} numbers added"
            );

            assert_eq!(
                run_job(&plan, count, kernels::sort(&input, false)).expect("it finishes"),
                drive_serial(kernels::sort(&input, false)).expect("it finishes"),
                "{count} numbers sorted"
            );
        }
    }

    #[test]
    fn a_time_stated_for_one_item_becomes_the_time_for_one_block() {
        let plan = JobPlan::new(0, 1_000_000).with_estimated_per_item_ns(12);
        let by_block = timed_by_block(plan, 3_907);
        assert_eq!(by_block.estimated_per_item_ns, Some(46_884));
        assert!(by_block.estimated_per_item_ns_explicit);
        assert_eq!(by_block.use_smt, plan.use_smt, "the profile follows one item's time");
        assert_eq!(by_block.oversubscription_log2, plan.oversubscription_log2);

        let long = timed_by_block(plan, usize::MAX);
        assert_eq!(long.estimated_per_item_ns, Some(u32::MAX));

        let unstated = JobPlan::new(0, 1_000_000);
        assert_eq!(timed_by_block(unstated, 3_907), unstated);
    }

    #[test]
    fn a_phase_site_key_follows_the_kernel_the_phase_and_the_size_class() {
        let map = line_id(Location::caller());
        let sort = line_id(Location::caller());
        assert_ne!(map, sort, "two lines are two kernels");
        let key = phase_site_key(map, 0, 4096);
        assert_eq!(key, phase_site_key(map, 0, 4096), "one phase and size class is one key");
        assert_eq!(key, phase_site_key(map, 0, 8191), "a block under twice the size shares it");
        assert_ne!(key, phase_site_key(map, 0, 8192), "twice the size is another class");
        assert_ne!(key, phase_site_key(map, 1, 4096), "each phase has its own");
        assert_ne!(key, phase_site_key(sort, 0, 4096), "each kernel has its own");
        let keys: std::collections::HashSet<u64> = (0..7)
            .flat_map(|phase| (0..32).map(move |class| phase_site_key(map, phase, 1usize << class)))
            .collect();
        assert_eq!(keys.len(), 7 * 32, "no two of a kernel's keys meet");
    }

    #[test]
    fn a_background_job_that_foreground_work_stops_is_refused_with_the_stop() {
        let node = crate::sched::arena::global_local_arena().node_arc(None);
        let mut input = numbers(100_000);
        let count = input.len();
        let plan = JobPlan::new(0, count as u32).in_background();
        let _foreground = node.sleep.note_unslotted_foreground();
        let answer = run_job(&plan, count, kernels::prefix_sum(&mut input));
        assert_eq!(answer.map_err(|refusal| refusal.id), Err(RefusalId::BackgroundStopped));
    }

    #[test]
    fn a_refusal_of_the_job_comes_back_as_it_is() {
        let input = [1.0, f64::NAN, 3.0];
        let plan = JobPlan::new(0, 3);
        let on_pool = run_job(&plan, 3, kernels::histogram(&input, 4, None, None).expect("a job"));
        let serial = drive_serial(kernels::histogram(&input, 4, None, None).expect("a job"));
        assert_eq!(on_pool.map(|h| h.map(|h| h.counts)), serial.map(|h| h.map(|h| h.counts)));
    }
}
