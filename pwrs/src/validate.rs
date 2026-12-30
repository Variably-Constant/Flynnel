//! Checks the binder runs on one parameter's value as it binds it, through
//! `validate_with`, so a refused value never gets to a command's body or
//! its job. PowerShell reports a refusal as ParameterArgumentValidationError
//! naming the parameter, with the message here after it.

use pwrs::prelude::*;

fn refuse(message: &str) -> PsError {
    PsError::new(ErrorCategory::InvalidArgument, "FlynnelArgument", message)
}

/// Refuses a count of zero: a command given none has nothing to do.
pub(crate) fn above_zero_u32(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(refuse("The value must be above zero."));
    }
    Ok(())
}

/// Refuses a measuring window outside zero to ten minutes, NaN included.
pub(crate) fn window_seconds(value: &PsObject) -> PsResult<()> {
    let seconds = f64::from_ps(value)?;
    if !(seconds > 0.0 && seconds <= 600.0) {
        return Err(refuse("Seconds must be above zero and no more than 600."));
    }
    Ok(())
}

/// Refuses a workload-shape field past one byte, which is all the shape
/// stores for it.
pub(crate) fn fits_a_byte(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? > u32::from(u8::MAX) {
        return Err(refuse(
            "The workload shape stores this in one byte, so it must be at most 255.",
        ));
    }
    Ok(())
}

/// Refuses zero iterations: zero rounds time nothing.
pub(crate) fn at_least_one_iteration(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(refuse(
            "Iterations must be at least one, because zero rounds time nothing.",
        ));
    }
    Ok(())
}

/// Refuses a share above a thousand parts per thousand.
pub(crate) fn per_mille(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? > 1000 {
        return Err(refuse("The value is parts per thousand, so at most 1000."));
    }
    Ok(())
}

/// Refuses a 64-bit count or time of zero.
pub(crate) fn above_zero_u64(value: &PsObject) -> PsResult<()> {
    if u64::from_ps(value)? == 0 {
        return Err(refuse("The value must be above zero."));
    }
    Ok(())
}

/// Refuses a NUMA node this host does not have, naming the host's range.
pub(crate) fn a_node_of_this_host(value: &PsObject) -> PsResult<()> {
    let node = u32::from_ps(value)?;
    let n = flynnel::numa_topology::numa_topology().num_nodes;
    if node >= n {
        return Err(refuse(&format!(
            "Node {node} is not on this host, which has {n} numbered 0 to {}.",
            n.saturating_sub(1)
        )));
    }
    Ok(())
}

/// Refuses a pinned worker count of zero: a plan pinned to no workers
/// runs nothing.
pub(crate) fn a_pinned_worker_count(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(refuse(
            "Workers must be at least one, because a plan pinned to none runs nothing.",
        ));
    }
    Ok(())
}

/// Refuses a ring capacity below one, which describes no ring.
pub(crate) fn a_ring_capacity(value: &PsObject) -> PsResult<()> {
    let capacity = i64::from_ps(value)?;
    if capacity < 1 {
        return Err(refuse(&format!(
            "Capacity must be at least one; {capacity} describes no ring."
        )));
    }
    Ok(())
}

/// Refuses a producer or consumer count below one, which would leave a
/// ring with none of them where the script expects some.
pub(crate) fn a_handle_count(value: &PsObject) -> PsResult<()> {
    let n = i64::from_ps(value)?;
    if n < 1 {
        return Err(refuse(&format!(
            "The count must be at least one; {n} was asked for."
        )));
    }
    Ok(())
}

/// Refuses a pop count below one, which requests nothing from the ring.
pub(crate) fn a_pop_count(value: &PsObject) -> PsResult<()> {
    let count = i64::from_ps(value)?;
    if count < 1 {
        return Err(refuse(&format!(
            "Count must be at least one; {count} requests nothing from the ring."
        )));
    }
    Ok(())
}

/// Refuses a cost that is not finite or is below zero, NaN included.
pub(crate) fn a_finite_cost(value: &PsObject) -> PsResult<()> {
    let ns = f64::from_ps(value)?;
    if !ns.is_finite() || ns < 0.0 {
        return Err(refuse("The value must be a finite cost at or above zero."));
    }
    Ok(())
}

/// Refuses an imbalance measured over no generations, which is not a
/// reading.
pub(crate) fn at_least_one_generation(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(refuse(
            "The value must be at least one, because an imbalance over no generations is not \
             a reading.",
        ));
    }
    Ok(())
}

/// Refuses zero attempts: a race of none has no winner.
pub(crate) fn attempts_above_zero(value: &PsObject) -> PsResult<()> {
    if u32::from_ps(value)? == 0 {
        return Err(refuse(
            "Attempts must be above zero, because a race of none has no winner.",
        ));
    }
    Ok(())
}
