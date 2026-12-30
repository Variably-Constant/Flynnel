//! How the pool's workers wait. These functions are at the package's root
//! because the crate re-exports them at its root: the spin window, which the
//! adaptive controller can set, and the counts of how waiting workers spent
//! and ended their waits. Whether the controller is on is read with
//! flynnel.sched.spin_adaptive, the Python form of the crate's
//! `sched::spin_adaptive`.

use pyo3::prelude::*;
use pyo3::types::PyModule;

/// Yield rounds a worker runs before it parks.
#[pyfunction]
fn spin_window() -> u32 {
    flynnel::spin_window()
}

/// Sets the spin window to `rounds` yield rounds.
#[pyfunction]
fn set_spin_window(rounds: u32) {
    flynnel::set_spin_window(rounds)
}

/// Turns the adaptive controller, which sets the spin window, on or off.
#[pyfunction]
fn set_spin_adaptive(on: bool) {
    flynnel::set_spin_adaptive(on)
}

/// Whether the adaptive controller sets the spin window.
#[pyfunction]
fn spin_adaptive() -> bool {
    flynnel::sched::spin_adaptive()
}

/// Zeroes the idle-yield count and the park and rescue counts.
#[pyfunction]
fn reset_spin_stats() {
    flynnel::reset_spin_stats()
}

/// Times the controller has recomputed the spin window, counted from
/// process start and never reset.
#[pyfunction]
fn spin_adapt_decisions() -> u64 {
    flynnel::spin_adapt_decisions()
}

/// Yields the pool has made since the counter was last reset.
#[pyfunction]
fn total_idle_yields() -> u64 {
    flynnel::total_idle_yields()
}

/// Join waits that parked in the kernel rather than yielding, under either
/// join-park switch, counted from process start.
#[pyfunction]
fn total_join_parks() -> u64 {
    flynnel::total_join_parks()
}

/// Timed yields that ran past the line at which a yield is taken to have
/// lost its core, counted from process start. Yields are timed only while
/// the join_park_oversubscribed switch is on.
#[pyfunction]
fn total_long_yields() -> u64 {
    flynnel::total_long_yields()
}

/// Every timed yield by length, in log2 buckets of microseconds: element 0
/// is under a microsecond, element i from 2^(i-1) up to 2^i, and the last
/// from 2^14 up.
#[pyfunction]
fn yield_histogram() -> Vec<u64> {
    flynnel::yield_histogram().to_vec()
}

/// Workers that committed to a park, since process start or the last
/// reset_spin_stats. With the adaptive controller on, each recompute of the
/// spin window restarts this count as well.
#[pyfunction]
fn total_park_events() -> u64 {
    flynnel::total_park_events()
}

/// Workers that found work inside the spin window after going sleepy and
/// without parking, counted as total_park_events is.
#[pyfunction]
fn total_rescue_events() -> u64 {
    flynnel::total_rescue_events()
}

/// Times a worker that had published itself as sleeping found work or
/// shutdown on its recheck and stayed awake, counted from process start.
#[pyfunction]
fn total_self_rescues() -> u64 {
    flynnel::total_self_rescues()
}

/// Times a worker backed off instead of spinning, counted from process
/// start. Zero unless workers are being denied a park.
#[pyfunction]
fn total_sleepless_backoffs() -> u64 {
    flynnel::total_sleepless_backoffs()
}

/// Idle rounds spent in a monitor wait, counted from process start. Zero
/// unless the spin_monitor switch is on and the host's monitor wait works.
#[pyfunction]
fn total_monitor_rounds() -> u64 {
    flynnel::total_monitor_rounds()
}

/// Waits that took the host's monitor for part of a latch spin, counted
/// from process start. Zero unless the latch_monitor switch is on and the
/// host's monitor wait works.
#[pyfunction]
fn total_latch_monitor_waits() -> u64 {
    flynnel::total_latch_monitor_waits()
}

/// Monitor armings issued inside latch monitor waits, counted from process
/// start; over total_latch_monitor_waits it is what the monitor costs per
/// wait.
#[pyfunction]
fn total_latch_monitor_arms() -> u64 {
    flynnel::total_latch_monitor_arms()
}

/// Waits on a shared-memory backend's result cell that got to the monitor
/// part of their spin, counted from process start. Zero unless the
/// backend_spin_monitor switch is on and the host's monitor wait works.
#[pyfunction]
fn total_backend_monitor_waits() -> u64 {
    flynnel::total_backend_monitor_waits()
}

/// Monitor armings issued inside backend monitor waits, counted from
/// process start.
#[pyfunction]
fn total_backend_monitor_arms() -> u64 {
    flynnel::total_backend_monitor_arms()
}

/// Adds the spin window and the wait counts at the package's root, and the
/// controller's reading at `flynnel.sched`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    root.add_function(wrap_pyfunction!(spin_window, root)?)?;
    root.add_function(wrap_pyfunction!(set_spin_window, root)?)?;
    root.add_function(wrap_pyfunction!(set_spin_adaptive, root)?)?;
    root.add_function(wrap_pyfunction!(reset_spin_stats, root)?)?;
    root.add_function(wrap_pyfunction!(spin_adapt_decisions, root)?)?;
    root.add_function(wrap_pyfunction!(total_idle_yields, root)?)?;
    root.add_function(wrap_pyfunction!(total_join_parks, root)?)?;
    root.add_function(wrap_pyfunction!(total_long_yields, root)?)?;
    root.add_function(wrap_pyfunction!(yield_histogram, root)?)?;
    root.add_function(wrap_pyfunction!(total_park_events, root)?)?;
    root.add_function(wrap_pyfunction!(total_rescue_events, root)?)?;
    root.add_function(wrap_pyfunction!(total_self_rescues, root)?)?;
    root.add_function(wrap_pyfunction!(total_sleepless_backoffs, root)?)?;
    root.add_function(wrap_pyfunction!(total_monitor_rounds, root)?)?;
    root.add_function(wrap_pyfunction!(total_latch_monitor_waits, root)?)?;
    root.add_function(wrap_pyfunction!(total_latch_monitor_arms, root)?)?;
    root.add_function(wrap_pyfunction!(total_backend_monitor_waits, root)?)?;
    root.add_function(wrap_pyfunction!(total_backend_monitor_arms, root)?)?;
    let sched = crate::module_at(root, "sched")?;
    sched.add_function(wrap_pyfunction!(spin_adaptive, &sched)?)?;
    // The line past which a timed yield counts as long, the window for which
    // a long yield counts the process as oversubscribed, as timedeltas, and
    // the histogram's bucket count.
    let oversubscription = crate::module_at(root, "sched.oversubscription")?;
    oversubscription.add("LONG_YIELD", flynnel::sched::oversubscription::LONG_YIELD)?;
    oversubscription.add("WINDOW", flynnel::sched::oversubscription::WINDOW)?;
    oversubscription.add(
        "YIELD_BUCKETS",
        flynnel::sched::oversubscription::YIELD_BUCKETS,
    )?;
    Ok(())
}
