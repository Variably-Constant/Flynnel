//! The Python form of the crate's `sched::trace` module, imported as
//! `flynnel.sched.trace`. While tracing is on, each thread records scheduler
//! events in its own ring buffer. This module turns tracing on and off,
//! reads the calling thread's events, writes them to the process's standard
//! error, and sets the request that makes the pool's workers write theirs.
//! The pool's recording hook, its workers' flush check and their
//! registration are not bound; the census lists why.

use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::trace;

use crate::module_at;
use crate::types::mirror_enum;

mirror_enum! {
    /// The instrumentation point an event came from, numbered as the crate
    /// numbers it, which is the event number a dump writes.
    TraceEvent mirrors flynnel::sched::trace::TraceEvent
        in "flynnel.sched.trace" at "sched.trace" {
        /// A dispatch entered for_each_chunk; the payload is its item count.
        DispatchEnter = 1,
        /// The dispatch returned; the payload is its item count.
        DispatchExit = 2,
        /// A leaf body is about to run.
        LeafStart = 3,
        /// The leaf body completed.
        LeafEnd = 4,
        /// A join pushed its right half, or a cooperative fan-out published
        /// its jobs with its closure count as the payload.
        JoinPush = 5,
        /// A join began waiting for its right half, or a fan-out for its
        /// siblings.
        JoinWaitBegin = 6,
        /// The wait ended. From a join the payload is 1 when a thief ran the
        /// right half and 0 when the joining thread ran it itself.
        JoinWaitEnd = 7,
        /// A sampled park ended in a wake; the payload is the wake's cost in
        /// nanoseconds.
        WorkerWake = 8,
        /// A thief stole from a peer. Nothing in the library emits it.
        StealHit = 9,
        /// An external caller pushed its wrapped join to a slot deque and
        /// woke the primaries.
        SlotPush = 10,
        /// The external caller's wait on its slot job ended: payload 1 while
        /// it spun, 0 after it parked.
        SlotWaitEnd = 11,
        /// A primary began running an external caller's wrapped join.
        SlotJobStart = 12,
        /// That join returned on the primary.
        SlotJobEnd = 13,
        /// A parker is about to wait. The payload is its strategy, 0 for the
        /// kernel park, 1 for `WAITPKG` and 2 for `MONITORX`, plus 16 when
        /// the park is half of a timed probe.
        ParkEnter = 14,
        /// The wait controller moved the process to another strategy, the
        /// payload encoded as ParkEnter's.
        WaitSwitch = 15,
        /// A pool worker committed to parking; the payload is its index.
        PoolPark = 16,
        /// A producer claimed a parked worker to wake it; the payload is the
        /// worker's index.
        PoolWake = 17,
        /// A worker's idle episode began waiting on the host's monitor:
        /// payload 1 for `WAITPKG`, 2 for `MONITORX`.
        SpinMonitor = 18,
        /// A latch waiter took the host's monitor for part of its spin:
        /// payload 1 for `WAITPKG`, 2 for `MONITORX`, plus 32 on the slot
        /// path.
        LatchMonitor = 19,
        /// A thief is about to set the latch of a job it stole and ran.
        LatchSet = 20,
        /// A join waiter's wait ended after at least one yield; the payload
        /// is the last yield's length in microseconds.
        JoinLastYield = 21,
    }
}

/// One event from a thread's trace ring.
#[pyclass(module = "flynnel.sched.trace", frozen)]
pub struct TraceRecord {
    inner: trace::TraceRecord,
}

const _: () = crate::fits_python::<TraceRecord>();

#[pymethods]
impl TraceRecord {
    /// The instrumentation point that emitted it.
    #[getter]
    fn event(&self) -> TraceEvent {
        self.inner.event.into()
    }

    /// Its integer payload, whose meaning the event gives.
    #[getter]
    fn payload(&self) -> u32 {
        self.inner.payload
    }

    /// When it was recorded: time-stamp-counter cycles on x86-64, and
    /// nanoseconds since the process first read the trace clock elsewhere,
    /// as TIMESTAMP_IS_CYCLES says.
    #[getter]
    fn tsc(&self) -> u64 {
        self.inner.tsc
    }

    fn __repr__(&self) -> String {
        format!(
            "TraceRecord(event=TraceEvent.{:?}, payload={}, tsc={})",
            TraceEvent::from(self.inner.event),
            self.inner.payload,
            self.inner.tsc,
        )
    }
}

/// Whether the trace ring records, seeded from `FLYNNEL_TRACE` on the first
/// call.
#[pyfunction]
fn is_enabled() -> bool {
    trace::is_enabled()
}

/// Turns tracing on or off and returns the previous setting. Each thread
/// records from its next event on.
#[pyfunction]
fn set_enabled(on: bool) -> bool {
    trace::set_enabled(on)
}

/// Returns a copy of every event in the calling thread's ring, oldest first.
/// The ring is not changed, and it still has its events after tracing is
/// turned off.
#[pyfunction]
fn snapshot_current_thread() -> Vec<TraceRecord> {
    trace::snapshot_current_thread()
        .into_iter()
        .map(|inner| TraceRecord { inner })
        .collect()
}

/// Empties the calling thread's ring.
#[pyfunction]
fn reset_current_thread() {
    trace::reset_current_thread()
}

/// Writes the calling thread's ring to the process's standard error while
/// tracing is on, one `TRACE,<thread_name>,<event number>,<payload>,<tsc>`
/// row per event. The rows go to the process's standard error, not to
/// sys.stderr.
#[pyfunction]
fn dump_to_stderr(thread_name: &str) {
    trace::dump_to_stderr(thread_name)
}

/// dump_to_stderr under `label`, then empties the calling thread's ring.
#[pyfunction]
fn flush_with_label(label: &str) {
    trace::flush_with_label(label)
}

/// Has each pool worker dump its ring to standard error on its next loop
/// pass while tracing is on.
#[pyfunction]
fn request_worker_flush() {
    trace::request_worker_flush()
}

/// Worker dumps completed in full since process start. A requester waits on
/// this count before reading standard error, or the newest rows are cut off.
#[pyfunction]
fn worker_flushes_done() -> u64 {
    trace::worker_flushes_done()
}

/// Clears the flush request after a dump cycle, so the next one fires.
#[pyfunction]
fn clear_worker_flush_request() {
    trace::clear_worker_flush_request()
}

/// Adds the family at `flynnel.sched.trace`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = module_at(root, TraceEvent::AT)?;
    module.add_class::<TraceEvent>()?;
    module.add_class::<TraceRecord>()?;
    module.add_function(wrap_pyfunction!(is_enabled, &module)?)?;
    module.add_function(wrap_pyfunction!(set_enabled, &module)?)?;
    module.add_function(wrap_pyfunction!(snapshot_current_thread, &module)?)?;
    module.add_function(wrap_pyfunction!(reset_current_thread, &module)?)?;
    module.add_function(wrap_pyfunction!(dump_to_stderr, &module)?)?;
    module.add_function(wrap_pyfunction!(flush_with_label, &module)?)?;
    module.add_function(wrap_pyfunction!(request_worker_flush, &module)?)?;
    module.add_function(wrap_pyfunction!(worker_flushes_done, &module)?)?;
    module.add_function(wrap_pyfunction!(clear_worker_flush_request, &module)?)?;
    // True where a record's tsc counts time-stamp-counter cycles.
    module.add("TIMESTAMP_IS_CYCLES", trace::TIMESTAMP_IS_CYCLES)?;
    Ok(())
}
