//! The job protocol under `flynnel.kernels`: a kernel's job as an object
//! its caller drives, block by block, on whatever threads it likes.
//!
//! A job returns what its kernel's function returns, to the bit, because a
//! job's blocks depend on its input alone. `blocks(phase)` returns how many
//! blocks the open phase has. `run(phase, block)` runs one block with the
//! GIL released, so a ThreadPoolExecutor can run a phase's blocks at once.
//! `end_phase(phase)` combines the results of the phase's blocks once all
//! of them have finished, and `finish()` returns the result once every
//! phase has ended.
//! `drive_serial(job)` runs a job's phases in order on the calling thread
//! through the crate's own driver and returns the same result.
//!
//! A job owns a copy of its input, taken when it is made, and the crate's
//! job borrows that copy. A block run outside the protocol raises
//! `BlockError`. A phase ended before its blocks finished, or a call to
//! `finish()` before every phase has ended, raises RuntimeError with the
//! crate's message.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::kernels::{self, Job as CrateJob};

use super::refusal_err;
use crate::types::mirror_enum;

pyo3::create_exception!(
    flynnel.kernels,
    BlockError,
    PyRuntimeError,
    "A block run outside the job protocol: one already claimed in its phase, \
     one of a phase that is not the open one, or one past the phase's last \
     block."
);

mirror_enum! {
    /// The state of one block of a job's open phase.
    BlockState mirrors flynnel::kernels::BlockState in "flynnel.kernels" at "kernels" {
        /// Not yet claimed; running it now runs it.
        NotRun,
        /// Claimed and not finished: running now, or stopped part way by a
        /// panic, which run raises as PanicException and which leaves the
        /// block's output partly written.
        Started,
        /// Finished, its output complete.
        Done,
    }
}

/// A block run outside the protocol, as the exception it raises.
fn block_err(e: kernels::BlockError) -> PyErr {
    BlockError::new_err(e.to_string())
}

/// A crate job with the converter that turns its result into a Python
/// object, its type erased so one Python class works for every kernel's job.
pub(super) trait ErasedJob: Send + Sync {
    fn blocks(&self, phase: usize) -> Option<usize>;
    fn state(&self, phase: usize, block: usize) -> Option<kernels::BlockState>;
    fn run(&self, phase: usize, block: usize) -> Result<(), kernels::BlockError>;
    fn end_phase(&mut self, phase: usize) -> Result<(), kernels::Refusal>;
    /// The result, as the kernel's function returns it.
    fn finish(self: Box<Self>, py: Python<'_>) -> PyResult<Py<PyAny>>;
}

/// The converter from the crate's result and the job's input to the Python
/// object the kernel's function returns.
pub(super) type Answer<D, A> = fn(Python<'_>, A, &D) -> PyResult<Py<PyAny>>;

/// A crate job and the input it borrows, stored together.
///
/// The input is in an allocation this `Owned` owns and frees in `Drop`,
/// after dropping the job, so the input outlives every use of the job's
/// borrow of it. Nothing else reads or writes the input until the job is
/// dropped; the converter reads it once `finish` has consumed the job.
pub(super) struct Owned<D: 'static, J: CrateJob + 'static> {
    job: Option<J>,
    input: *mut D,
    answer: Answer<D, J::Answer>,
}

// SAFETY: `input` is accessed only through the job until the job is
// dropped, and through `finish` after that. The job is Send, and the input
// is Send and Sync, so moving the `Owned` to another thread moves only Send
// data.
unsafe impl<D: Send + Sync + 'static, J: CrateJob + Send + 'static> Send for Owned<D, J> {}
// SAFETY: as for Send. Shared use accesses the input only through the job,
// which is Sync.
unsafe impl<D: Send + Sync + 'static, J: CrateJob + Send + Sync + 'static> Sync for Owned<D, J> {}

impl<D: 'static, J: CrateJob + 'static> Owned<D, J> {
    /// `input` moved into an allocation of its own, the job `make` builds
    /// over it, and `answer` to convert its result. A refusal from `make`
    /// frees the input.
    pub(super) fn new(
        input: D,
        make: impl FnOnce(&'static mut D) -> Result<J, kernels::Refusal>,
        answer: Answer<D, J::Answer>,
    ) -> Result<Self, kernels::Refusal> {
        let raw = Box::into_raw(Box::new(input));
        let mut owned = Self {
            job: None,
            input: raw,
            answer,
        };
        // SAFETY: `raw` is an allocation this `Owned` owns until `Drop` frees
        // it, and `Drop` drops the job first, so the reference never outlives
        // the input. Until the job is dropped, only the job uses the reference.
        let borrowed: &'static mut D = unsafe { &mut *raw };
        owned.job = Some(make(borrowed)?);
        Ok(owned)
    }
}

impl<D: 'static, J: CrateJob + 'static> Drop for Owned<D, J> {
    fn drop(&mut self) {
        drop(self.job.take());
        // SAFETY: `input` came from Box::into_raw in `new` and is freed only
        // here, after the job that borrowed it was dropped on the line above.
        drop(unsafe { Box::from_raw(self.input) });
    }
}

impl<D, J> ErasedJob for Owned<D, J>
where
    D: Send + Sync + 'static,
    J: CrateJob + Send + Sync + 'static,
{
    fn blocks(&self, phase: usize) -> Option<usize> {
        self.job.as_ref().and_then(|job| job.blocks(phase))
    }

    fn state(&self, phase: usize, block: usize) -> Option<kernels::BlockState> {
        self.job.as_ref().and_then(|job| job.state(phase, block))
    }

    fn run(&self, phase: usize, block: usize) -> Result<(), kernels::BlockError> {
        match &self.job {
            Some(job) => job.run(phase, block),
            None => Err(kernels::BlockError::NotThisPhase { phase, open: None }),
        }
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), kernels::Refusal> {
        match &mut self.job {
            Some(job) => job.end_phase(phase),
            None => Err(kernels::Refusal {
                id: kernels::RefusalId::Internal,
                message: format!("phase {phase} was ended after the job returned its result"),
            }),
        }
    }

    fn finish(mut self: Box<Self>, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let Some(job) = self.job.take() else {
            return Err(PyRuntimeError::new_err("the job's result was taken already"));
        };
        let answer = py.detach(|| job.finish()).map_err(refusal_err)?;
        // SAFETY: `finish` consumed the job, so nothing borrows the input any
        // more, and the input stays allocated until this `Owned` is dropped.
        let input = unsafe { &*self.input };
        (self.answer)(py, answer, input)
    }
}

/// One kernel's job: its blocks, for its caller to run, and its result.
#[pyclass(module = "flynnel.kernels")]
pub struct Job {
    kernel: &'static str,
    inner: Option<Box<dyn ErasedJob>>,
}

impl Job {
    /// A job of `kernel` that returns what that kernel's function returns.
    pub(super) fn new<D, J>(kernel: &'static str, owned: Owned<D, J>) -> Self
    where
        D: Send + Sync + 'static,
        J: CrateJob + Send + 'static,
    {
        Self {
            kernel,
            inner: Some(Box::new(owned)),
        }
    }

    fn answered(kernel: &str) -> PyErr {
        PyRuntimeError::new_err(format!(
            "this {kernel} job has returned its result, and a job returns its result only once"
        ))
    }

    fn live(&self) -> PyResult<&dyn ErasedJob> {
        match &self.inner {
            Some(job) => Ok(job.as_ref()),
            None => Err(Self::answered(self.kernel)),
        }
    }

    fn live_mut(&mut self) -> PyResult<&mut dyn ErasedJob> {
        let kernel = self.kernel;
        match &mut self.inner {
            Some(job) => Ok(job.as_mut()),
            None => Err(Self::answered(kernel)),
        }
    }

    /// Returns the job's result. The job is used up, so a second call raises
    /// RuntimeError.
    fn take_answer(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self.inner.take() {
            Some(job) => job.finish(py),
            None => Err(Self::answered(self.kernel)),
        }
    }
}

#[pymethods]
impl Job {
    /// The kernel this job runs.
    #[getter]
    fn kernel(&self) -> &'static str {
        self.kernel
    }

    /// How many blocks `phase` has, or None when `phase` is not the open
    /// phase, which once every phase has ended is every phase.
    fn blocks(&self, phase: usize) -> PyResult<Option<usize>> {
        Ok(self.live()?.blocks(phase))
    }

    /// The state of block `block` of `phase`, or None when `phase` is not
    /// open or has no such block.
    fn state(&self, phase: usize, block: usize) -> PyResult<Option<BlockState>> {
        Ok(self.live()?.state(phase, block).map(BlockState::from))
    }

    /// Runs block `block` of `phase` with the GIL released. The block is
    /// claimed before any of its work, so a second call for it raises
    /// BlockError and does nothing.
    fn run(slf: PyRef<'_, Self>, py: Python<'_>, phase: usize, block: usize) -> PyResult<()> {
        let job = slf.live()?;
        py.detach(|| job.run(phase, block)).map_err(block_err)
    }

    /// Closes `phase`, with the GIL released: refuses, naming the block,
    /// unless every block of it finished, then folds the phase's results in
    /// block order.
    fn end_phase(&mut self, py: Python<'_>, phase: usize) -> PyResult<()> {
        let job = self.live_mut()?;
        py.detach(|| job.end_phase(phase)).map_err(refusal_err)
    }

    /// Returns the result once every phase has ended: what the kernel's
    /// function returns for the same input. A job returns its result only
    /// once.
    fn finish(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.take_answer(py)
    }
}

/// A Python job's phases as a crate job that returns nothing, so the
/// crate's own driver runs them. The result is taken after that, with the
/// GIL held.
struct Phases<'a>(&'a mut dyn ErasedJob);

impl CrateJob for Phases<'_> {
    type Answer = ();

    fn blocks(&self, phase: usize) -> Option<usize> {
        self.0.blocks(phase)
    }

    fn state(&self, phase: usize, block: usize) -> Option<kernels::BlockState> {
        self.0.state(phase, block)
    }

    fn run(&self, phase: usize, block: usize) -> Result<(), kernels::BlockError> {
        self.0.run(phase, block)
    }

    fn end_phase(&mut self, phase: usize) -> Result<(), kernels::Refusal> {
        self.0.end_phase(phase)
    }

    fn finish(self) -> Result<(), kernels::Refusal> {
        Ok(())
    }
}

/// Runs `job`'s phases in order on the calling thread with the GIL
/// released, through the crate's own serial driver, and returns what
/// `job.finish()` would.
#[pyfunction]
fn drive_serial(py: Python<'_>, job: &Bound<'_, Job>) -> PyResult<Py<PyAny>> {
    let mut job = job.try_borrow_mut()?;
    {
        let inner = job.live_mut()?;
        py.detach(|| kernels::drive_serial(Phases(inner)))
            .map_err(refusal_err)?;
    }
    job.take_answer(py)
}

/// Adds the job protocol to `flynnel.kernels`.
pub(super) fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::module_at(root, BlockState::AT)?.add_class::<BlockState>()?;
    let at = crate::module_at(root, "kernels")?;
    at.add_class::<Job>()?;
    at.add("BlockError", root.py().get_type::<BlockError>())?;
    at.add_function(wrap_pyfunction!(drive_serial, &at)?)?;
    Ok(())
}
