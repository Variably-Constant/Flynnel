//! The Python form of the crate's `sched::occupancy` module, imported as
//! `flynnel.sched.occupancy`. It measures what fraction of an interval a
//! thread spent running on a core. A window covers the interval, and a
//! sample reports the result. Where the platform cannot count a thread's
//! time, the result gives the reason instead of a count. It is never zero,
//! because zero is a real count for a thread that got no time on a core.

use std::thread::{self, ThreadId};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::sched::occupancy;

use crate::module_at;
use crate::types::mirror_enum;

mirror_enum! {
    /// Why a thread's on-core count is absent.
    NoReading mirrors flynnel::sched::occupancy::NoReading
        in "flynnel.sched.occupancy" at "sched.occupancy" {
        /// This platform reports no per-thread CPU time.
        NoClock,
        /// The per-thread clock exists on this platform and the read failed.
        Unreadable,
    }
}

/// A thread's on-core count, or why there is none. The count is in
/// timestamp-counter ticks on Windows and nanoseconds elsewhere, so it is
/// only divided by an elapsed count from the same clock.
#[pyclass(module = "flynnel.sched.occupancy", frozen, eq)]
#[derive(PartialEq)]
pub struct ThreadTicks {
    inner: occupancy::ThreadTicks,
}

#[pymethods]
impl ThreadTicks {
    /// Measured for a count, Absent for none.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            occupancy::ThreadTicks::Measured(_ticks) => "Measured",
            occupancy::ThreadTicks::Absent(_reason) => "Absent",
        }
    }

    /// The count, or None where there is nothing to count.
    fn ticks(&self) -> Option<u64> {
        self.inner.ticks()
    }

    /// Why the count is absent, or None for a measured one.
    #[getter]
    fn reason(&self) -> Option<NoReading> {
        match self.inner {
            occupancy::ThreadTicks::Measured(_ticks) => None,
            occupancy::ThreadTicks::Absent(reason) => Some(reason.into()),
        }
    }

    fn __repr__(&self) -> String {
        match self.inner {
            occupancy::ThreadTicks::Measured(ticks) => format!("ThreadTicks.Measured({ticks})"),
            occupancy::ThreadTicks::Absent(reason) => {
                format!("ThreadTicks.Absent(NoReading.{:?})", NoReading::from(reason))
            }
        }
    }
}

/// An interval's on-core and elapsed ticks, both from one clock so their
/// ratio is a fraction: Measured when the thread's own clock was read at
/// both ends, Unmeasured when the interval elapsed with no on-core count.
#[pyclass(module = "flynnel.sched.occupancy", frozen, eq)]
#[derive(PartialEq)]
pub struct OccupancySample {
    inner: occupancy::OccupancySample,
}

#[pymethods]
impl OccupancySample {
    /// Measured or Unmeasured.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            occupancy::OccupancySample::Measured { .. } => "Measured",
            occupancy::OccupancySample::Unmeasured { .. } => "Unmeasured",
        }
    }

    /// Ticks the thread spent on a core, or None for an unmeasured interval.
    #[getter]
    fn thread_ticks(&self) -> Option<u64> {
        match self.inner {
            occupancy::OccupancySample::Measured { thread_ticks, .. } => Some(thread_ticks),
            occupancy::OccupancySample::Unmeasured { .. } => None,
        }
    }

    /// Ticks of elapsed time over the interval.
    #[getter]
    fn wall_ticks(&self) -> u64 {
        match self.inner {
            occupancy::OccupancySample::Measured { wall_ticks, .. }
            | occupancy::OccupancySample::Unmeasured { wall_ticks, .. } => wall_ticks,
        }
    }

    /// Why there is no on-core count, or None for a measured interval.
    #[getter]
    fn reason(&self) -> Option<NoReading> {
        match self.inner {
            occupancy::OccupancySample::Measured { .. } => None,
            occupancy::OccupancySample::Unmeasured { reason, .. } => Some(reason.into()),
        }
    }

    /// Occupancy in hundredths, saturating at 100, or None for an interval
    /// this platform could not measure.
    fn percent(&self) -> Option<u32> {
        self.inner.percent()
    }

    /// Occupancy in parts per thousand, computed from the two counts rather
    /// than by scaling the percentage, and None when percent is None.
    fn per_mille(&self) -> Option<u32> {
        self.inner.per_mille()
    }

    fn __repr__(&self) -> String {
        match self.inner {
            occupancy::OccupancySample::Measured {
                thread_ticks,
                wall_ticks,
            } => format!(
                "OccupancySample.Measured(thread_ticks={thread_ticks}, wall_ticks={wall_ticks})"
            ),
            occupancy::OccupancySample::Unmeasured { wall_ticks, reason } => format!(
                "OccupancySample.Unmeasured(wall_ticks={wall_ticks}, reason=NoReading.{:?})",
                NoReading::from(reason)
            ),
        }
    }
}

/// A window over whatever the starting thread does next, reporting what
/// fraction of it that thread spent on a core. Both ends read the starting
/// thread's clock, so sample raises RuntimeError on any other thread.
#[pyclass(module = "flynnel.sched.occupancy", frozen)]
pub struct OccupancyWindow {
    inner: occupancy::OccupancyWindow,
    /// The thread that started the window, whose clock both ends read.
    owner: ThreadId,
}

const _: () = crate::fits_python::<ThreadTicks>();
const _: () = crate::fits_python::<OccupancySample>();
const _: () = crate::fits_python::<OccupancyWindow>();

#[pymethods]
impl OccupancyWindow {
    /// Opens a window on the calling thread.
    #[staticmethod]
    fn start() -> Self {
        Self {
            inner: occupancy::OccupancyWindow::start(),
            owner: thread::current().id(),
        }
    }

    /// Returns the interval since start: Measured when both ends have a
    /// count, and Unmeasured with the reason otherwise. The window stays
    /// open, so each sample covers the whole time since start. Raises
    /// RuntimeError on a thread other than the one that started it.
    fn sample(&self) -> PyResult<OccupancySample> {
        if thread::current().id() != self.owner {
            return Err(PyRuntimeError::new_err(
                "sample must run on the thread that started the window, because the window reads that thread's clock",
            ));
        }
        Ok(OccupancySample {
            inner: self.inner.sample(),
        })
    }
}

/// Ticks the calling thread has spent on a core, in timestamp-counter ticks
/// on Windows and nanoseconds elsewhere, or absent with the reason where the
/// platform reports no per-thread time or the read failed.
#[pyfunction]
fn thread_on_core_ticks() -> ThreadTicks {
    ThreadTicks {
        inner: occupancy::thread_on_core_ticks(),
    }
}

/// Adds the family at `flynnel.sched.occupancy`.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    let module = module_at(root, NoReading::AT)?;
    module.add_class::<NoReading>()?;
    module.add_class::<ThreadTicks>()?;
    module.add_class::<OccupancySample>()?;
    module.add_class::<OccupancyWindow>()?;
    module.add_function(wrap_pyfunction!(thread_on_core_ticks, &module)?)?;
    Ok(())
}
