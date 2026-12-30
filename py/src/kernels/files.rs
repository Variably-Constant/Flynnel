//! The file kernels under `flynnel.kernels`: BLAKE3 hashing, the manifest
//! check, the literal search, and line and byte counts, one block per
//! file, run on the pool with the GIL released.
//!
//! A call over many paths returns a [`FileRows`]: a row for each path that
//! read and a [`Refusal`] for each path that did not, both in input order,
//! so a run over a thousand files reports the nine it could not open rather
//! than raising at the first. Only an argument the kernel cannot take
//! raises, as ValueError. `file_hash_streamed` hashes one file and raises
//! OSError when it cannot read it.
//!
//! A path is a str or an os.PathLike and crosses as the str the crate
//! reads. A path that is not valid UTF-8 is refused as an argument.

use std::ffi::CStr;
use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyRuntimeWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::kernels;

use super::{jobs, kernel_plan, refusal_err, run_on_pool};
use crate::plan::Plan;
use crate::types::mirror_enum;

mirror_enum! {
    /// Which kind of refusal a [`Refusal`] is.
    RefusalId mirrors flynnel::kernels::RefusalId in "flynnel.kernels" at "kernels" {
        /// An argument the kernel cannot take.
        Argument,
        /// An input the kernel could not read.
        Unreadable,
        /// A background dispatch stopped before every block had run.
        BackgroundStopped,
        /// A state the kernel's own logic says cannot arise.
        Internal,
    }
}

#[pymethods]
impl RefusalId {
    /// The identifier the module's error records use: `FlynnelArgument`,
    /// `FlynnelUnreadable`, `FlynnelBackgroundStopped` or `FlynnelInternal`.
    fn as_str(&self) -> &'static str {
        kernels::RefusalId::from(*self).as_str()
    }
}

/// A path a file kernel could not read, in the words the module writes.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct Refusal {
    /// The path, as the kernel read it.
    #[pyo3(get)]
    path: String,
    /// Which kind of refusal: Unreadable for a path that could not be read.
    #[pyo3(get)]
    id: RefusalId,
    /// The text, which names the path.
    #[pyo3(get)]
    message: String,
}

impl Refusal {
    fn new(path: &str, refusal: kernels::Refusal) -> Self {
        Self {
            path: path.to_string(),
            id: refusal.id.into(),
            message: refusal.message,
        }
    }
}

/// Where a file kernel's reads ran.
#[derive(Clone, Copy)]
enum Route {
    /// The scheduler's own workers.
    Workers,
    /// The process-wide IO pool.
    IoPool,
    /// Wherever a job's caller ran its blocks.
    Caller,
}

impl Route {
    fn as_str(self) -> &'static str {
        match self {
            Self::Workers => "workers",
            Self::IoPool => "io_pool",
            Self::Caller => "caller",
        }
    }
}

/// What a file kernel returns over its paths: a row for each path that
/// read and a refusal for each that did not, both in input order.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct FileRows {
    rows: Vec<Py<PyAny>>,
    refusals: Vec<Py<Refusal>>,
    route: Option<Route>,
}

impl FileRows {
    /// A result over `paths` paths. With none there was nothing to read,
    /// so no route ran.
    fn new(rows: Vec<Py<PyAny>>, refusals: Vec<Py<Refusal>>, route: Route, paths: usize) -> Self {
        Self {
            rows,
            refusals,
            route: (paths > 0).then_some(route),
        }
    }
}

#[pymethods]
impl FileRows {
    /// The rows, in input order. A search gives one row per matching line,
    /// so a file that read and matched nothing gives none.
    #[getter]
    fn rows(&self, py: Python<'_>) -> Vec<Py<PyAny>> {
        self.rows.iter().map(|row| row.clone_ref(py)).collect()
    }

    /// The paths that could not be read, in input order.
    #[getter]
    fn refusals(&self, py: Python<'_>) -> Vec<Py<Refusal>> {
        self.refusals
            .iter()
            .map(|refusal| refusal.clone_ref(py))
            .collect()
    }

    /// Where the reads ran: "workers" for the scheduler's own, "io_pool"
    /// for the process-wide IO pool, "caller" for a job whose blocks its
    /// caller ran, or None when no path was given.
    #[getter]
    fn route(&self) -> Option<&'static str> {
        self.route.map(Route::as_str)
    }
}

/// A line of a file that matched.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct FileMatch {
    /// The file the line came from.
    #[pyo3(get)]
    path: String,
    /// The line's position, counting from one.
    #[pyo3(get)]
    line_number: u64,
    /// The line, without its terminator.
    #[pyo3(get)]
    line: String,
}

impl From<kernels::FileMatch> for FileMatch {
    fn from(m: kernels::FileMatch) -> Self {
        Self {
            path: m.path,
            line_number: m.line_number,
            line: m.line,
        }
    }
}

/// What one file measured.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct FileMeasure {
    /// The file this describes.
    #[pyo3(get)]
    path: String,
    /// How many lines it has. A final line with no terminator counts.
    /// Zero from file_byte, which counts no lines.
    #[pyo3(get)]
    lines: u64,
    /// How many bytes it has.
    #[pyo3(get)]
    bytes: u64,
}

impl From<kernels::FileMeasure> for FileMeasure {
    fn from(m: kernels::FileMeasure) -> Self {
        Self {
            path: m.path,
            lines: m.lines,
            bytes: m.bytes,
        }
    }
}

/// A file's BLAKE3 root.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct FileHash {
    /// The file this describes.
    #[pyo3(get)]
    path: String,
    /// The BLAKE3 root, lower-case hex.
    #[pyo3(get)]
    hash: String,
    /// How many bytes were read.
    #[pyo3(get)]
    bytes: u64,
}

impl From<kernels::FileHash> for FileHash {
    fn from(h: kernels::FileHash) -> Self {
        Self {
            path: h.path,
            hash: h.hash,
            bytes: h.bytes,
        }
    }
}

/// One file checked against a manifest.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct HashCheck {
    /// The file this describes.
    #[pyo3(get)]
    path: String,
    /// What the manifest said it should be, lower-case hex.
    #[pyo3(get)]
    expected: String,
    /// What it hashed to, or None when the file could not be read.
    #[pyo3(get)]
    actual: Option<String>,
    /// Whether the two agree. False for a file that could not be read, so
    /// a filter on it cannot pass an unreadable file.
    #[pyo3(get)]
    is_match: bool,
}

impl From<kernels::HashCheck> for HashCheck {
    fn from(c: kernels::HashCheck) -> Self {
        Self {
            path: c.path,
            expected: c.expected,
            actual: c.actual,
            is_match: c.is_match,
        }
    }
}

// ---------------------------------------------------------------------
// Crossing
// ---------------------------------------------------------------------

/// A path as the str the crate reads, refused as an argument when it is
/// not valid UTF-8.
fn path_string(path: PathBuf) -> PyResult<String> {
    path.into_os_string().into_string().map_err(|raw| {
        PyValueError::new_err(format!(
            "{} is not valid UTF-8, and the file kernels read a path as text",
            raw.to_string_lossy()
        ))
    })
}

fn path_strings(paths: Vec<PathBuf>) -> PyResult<Vec<String>> {
    paths.into_iter().map(path_string).collect()
}

/// A per-path result as rows and refusals, each row made into its Python
/// objects by `each`.
fn per_path<R>(
    py: Python<'_>,
    results: Vec<Result<R, kernels::Refusal>>,
    paths: &[String],
    route: Route,
    mut each: impl FnMut(Python<'_>, R) -> PyResult<Vec<Py<PyAny>>>,
) -> PyResult<FileRows> {
    if results.len() != paths.len() {
        return Err(PyRuntimeError::new_err(format!(
            "the kernel returned {} rows for {} paths; this is a defect in the kernel, not in \
             the input",
            results.len(),
            paths.len()
        )));
    }
    let mut rows = Vec::with_capacity(results.len());
    let mut refusals = Vec::new();
    for (result, path) in results.into_iter().zip(paths) {
        match result {
            Ok(row) => rows.extend(each(py, row)?),
            Err(refusal) => refusals.push(Py::new(py, Refusal::new(path, refusal))?),
        }
    }
    Ok(FileRows::new(rows, refusals, route, paths.len()))
}

fn measure_row(py: Python<'_>, m: kernels::FileMeasure) -> PyResult<Vec<Py<PyAny>>> {
    Ok(vec![Py::new(py, FileMeasure::from(m))?.into_any()])
}

fn hash_row(py: Python<'_>, h: kernels::FileHash) -> PyResult<Vec<Py<PyAny>>> {
    Ok(vec![Py::new(py, FileHash::from(h))?.into_any()])
}

// ---------------------------------------------------------------------
// The IO pool route
// ---------------------------------------------------------------------

/// The warning raised when a hash is requested on the IO pool in a process
/// that has no IO pool, with the same text as the module's.
const NO_IO_POOL: &CStr = c"this process has no IO pool, so the reads ran on the scheduler's workers. Set FLYNNEL_SCHED_SMT_AS_IO before the first dispatch to create one";

/// Hashes each file on the process-wide IO pool, or returns None when the
/// process has none. Each file streams through the crate's one-file hash,
/// so this route gives the same root as the kernel. A file whose task
/// returned no result, which only a panic in the task can cause, is a
/// refusal naming it.
fn hash_on_io_pool(paths: &[String]) -> Option<Vec<Result<kernels::FileHash, kernels::Refusal>>> {
    let pool = flynnel::sched::io_pool::global_io_pool()?;
    let (tx, rx) = std::sync::mpsc::channel();
    for (i, path) in paths.iter().enumerate() {
        let tx = tx.clone();
        let path = path.clone();
        pool.submit(move || {
            let row = kernels::file_hash_streamed(&path);
            if tx.send((i, row)).is_err() {
                eprintln!(
                    "flynnel: the result channel for {path} closed before its hash was reported"
                );
            }
        });
    }
    drop(tx);
    let mut slots: Vec<Option<Result<kernels::FileHash, kernels::Refusal>>> =
        (0..paths.len()).map(|_unfilled| None).collect();
    for (i, row) in rx {
        slots[i] = Some(row);
    }
    Some(
        slots
            .into_iter()
            .zip(paths)
            .map(|(slot, path)| match slot {
                Some(row) => row,
                None => Err(kernels::Refusal {
                    id: kernels::RefusalId::Unreadable,
                    message: format!(
                        "{path} could not be read: the IO pool task for it did not return a result"
                    ),
                }),
            })
            .collect(),
    )
}

// ---------------------------------------------------------------------
// The kernels
// ---------------------------------------------------------------------

/// Searches each file in `paths` for the literal `pattern`, matching bytes
/// ordinally, with `ignore_case` folding the ASCII range and nothing else.
/// Each matching line is a FileMatch row.
#[pyfunction]
#[pyo3(signature = (pattern, paths, *, ignore_case=false, plan=None))]
fn search_file<'py>(
    py: Python<'py>,
    pattern: &str,
    paths: Vec<PathBuf>,
    ignore_case: bool,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<FileRows> {
    let paths = path_strings(paths)?;
    let n = paths.len();
    let plan = kernel_plan(plan.as_deref(), n)?;
    let results = py.detach(|| -> PyResult<_> {
        let job = kernels::search_file(pattern, &paths, ignore_case).map_err(refusal_err)?;
        run_on_pool(&plan, job, n)
    })?;
    per_path(py, results, &paths, Route::Workers, |py, matches| {
        matches
            .into_iter()
            .map(|m| Ok(Py::new(py, FileMatch::from(m))?.into_any()))
            .collect()
    })
}

/// Counts the lines and bytes of each file in `paths`. A final line with
/// no terminator counts, so a one-line file with no newline has one line.
#[pyfunction]
#[pyo3(signature = (paths, *, plan=None))]
fn file_line<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<FileRows> {
    let paths = path_strings(paths)?;
    let n = paths.len();
    let plan = kernel_plan(plan.as_deref(), n)?;
    let results = py.detach(|| run_on_pool(&plan, kernels::file_line(&paths), n))?;
    per_path(py, results, &paths, Route::Workers, measure_row)
}

/// The byte length of each file in `paths`, from its metadata rather than
/// its contents, so it works for a file too large to read into memory. The
/// line count is zero because no line was counted.
#[pyfunction]
#[pyo3(signature = (paths, *, plan=None))]
fn file_byte<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<FileRows> {
    let paths = path_strings(paths)?;
    let n = paths.len();
    let plan = kernel_plan(plan.as_deref(), n)?;
    let results = py.detach(|| run_on_pool(&plan, kernels::file_byte(&paths), n))?;
    per_path(py, results, &paths, Route::Workers, measure_row)
}

/// Hashes each file in `paths` with BLAKE3. Several workers hash different
/// parts of a long file, cut as BLAKE3's own tree is, so the root is
/// standard BLAKE3.
///
/// With `use_io_pool` the reads run on the process-wide IO pool, so a
/// blocking read does not occupy a worker that compute could use. A process
/// with no IO pool, which is one started without FLYNNEL_SCHED_SMT_AS_IO
/// set, hashes on the workers instead, warns with a RuntimeWarning, and
/// reports it in the result's route.
#[pyfunction]
#[pyo3(signature = (paths, *, use_io_pool=false, plan=None))]
fn file_hash<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    use_io_pool: bool,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<FileRows> {
    let paths = path_strings(paths)?;
    let n = paths.len();
    let plan = kernel_plan(plan.as_deref(), n)?;
    let wanted = use_io_pool && n > 0;
    let (results, route) = py.detach(|| -> PyResult<_> {
        let pooled = if wanted {
            hash_on_io_pool(&paths)
        } else {
            None
        };
        match pooled {
            Some(rows) => Ok((rows, Route::IoPool)),
            None => Ok((
                run_on_pool(&plan, kernels::file_hash(&paths), n)?,
                Route::Workers,
            )),
        }
    })?;
    if wanted && matches!(route, Route::Workers) {
        let category = py.get_type::<PyRuntimeWarning>();
        PyErr::warn(py, category.as_any(), NO_IO_POOL, 1)?;
    }
    per_path(py, results, &paths, route, hash_row)
}

/// Checks each file in `paths` against the root `manifest` gives for it, in
/// the same order; case in the manifest does not matter. Every path is a
/// row, an unreadable one with actual None and is_match False, and is a
/// refusal as well, so a check never passes a file by leaving it out.
#[pyfunction]
#[pyo3(signature = (paths, manifest, *, plan=None))]
fn file_hash_check<'py>(
    py: Python<'py>,
    paths: Vec<PathBuf>,
    manifest: Vec<String>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<FileRows> {
    let paths = path_strings(paths)?;
    let n = paths.len();
    let plan = kernel_plan(plan.as_deref(), n)?;
    let checked = py.detach(|| -> PyResult<_> {
        let job = kernels::file_hash_check(&paths, &manifest).map_err(refusal_err)?;
        run_on_pool(&plan, job, n)
    })?;
    checked_rows(py, checked, &paths, Route::Workers)
}

/// A manifest check's result as rows and refusals: every path a row, and
/// each unreadable one a refusal as well.
fn checked_rows(
    py: Python<'_>,
    checked: Vec<kernels::HashChecked>,
    paths: &[String],
    route: Route,
) -> PyResult<FileRows> {
    let mut rows = Vec::with_capacity(checked.len());
    let mut refusals = Vec::new();
    for (row, path) in checked.into_iter().zip(paths) {
        if let Some(refusal) = row.refusal {
            refusals.push(Py::new(py, Refusal::new(path, refusal))?);
        }
        rows.push(Py::new(py, HashCheck::from(row.check))?.into_any());
    }
    Ok(FileRows::new(rows, refusals, route, paths.len()))
}

/// Hashes one file with BLAKE3, streamed through one hasher on the calling
/// thread with the GIL released, for a caller that runs its own reads. The
/// root is the one file_hash returns. Raises OSError when the file cannot
/// be read.
#[pyfunction]
fn file_hash_streamed(py: Python<'_>, path: PathBuf) -> PyResult<FileHash> {
    let path = path_string(path)?;
    let row = py
        .detach(|| kernels::file_hash_streamed(&path))
        .map_err(refusal_err)?;
    Ok(FileHash::from(row))
}

/// The warning the module writes after a run that could not read
/// `refused` of its `total` inputs, or None when it read them all.
#[pyfunction]
fn refusal_tally(refused: usize, total: usize) -> Option<String> {
    kernels::refusal_tally(refused, total)
}

// ---------------------------------------------------------------------
// The file kernels' jobs
// ---------------------------------------------------------------------

/// The job behind `search_file`, which returns its FileRows.
#[pyfunction]
#[pyo3(signature = (pattern, paths, *, ignore_case=false))]
fn search_file_job(pattern: &str, paths: Vec<PathBuf>, ignore_case: bool) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        path_strings(paths)?,
        |paths| kernels::search_file(pattern, paths, ignore_case),
        |py, results, paths| {
            let rows = per_path(py, results, paths, Route::Caller, |py, matches| {
                matches
                    .into_iter()
                    .map(|m| Ok(Py::new(py, FileMatch::from(m))?.into_any()))
                    .collect()
            })?;
            Ok(Py::new(py, rows)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("search_file", owned))
}

/// The job behind `file_line`, which returns its FileRows.
#[pyfunction]
fn file_line_job(paths: Vec<PathBuf>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        path_strings(paths)?,
        |paths| Ok(kernels::file_line(paths)),
        |py, results, paths| {
            let rows = per_path(py, results, paths, Route::Caller, measure_row)?;
            Ok(Py::new(py, rows)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("file_line", owned))
}

/// The job behind `file_byte`, which returns its FileRows.
#[pyfunction]
fn file_byte_job(paths: Vec<PathBuf>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        path_strings(paths)?,
        |paths| Ok(kernels::file_byte(paths)),
        |py, results, paths| {
            let rows = per_path(py, results, paths, Route::Caller, measure_row)?;
            Ok(Py::new(py, rows)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("file_byte", owned))
}

/// The job behind `file_hash`, which returns its FileRows. Its first phase
/// has a block for each file, and its second, when there is one, has a block
/// for each part of the long files.
#[pyfunction]
fn file_hash_job(paths: Vec<PathBuf>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        path_strings(paths)?,
        |paths| Ok(kernels::file_hash(paths)),
        |py, results, paths| {
            let rows = per_path(py, results, paths, Route::Caller, hash_row)?;
            Ok(Py::new(py, rows)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("file_hash", owned))
}

/// The job behind `file_hash_check`, which returns its FileRows.
#[pyfunction]
fn file_hash_check_job(paths: Vec<PathBuf>, manifest: Vec<String>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        (path_strings(paths)?, manifest),
        |(paths, manifest)| kernels::file_hash_check(paths, manifest),
        |py, checked, (paths, _manifest)| {
            let rows = checked_rows(py, checked, paths, Route::Caller)?;
            Ok(Py::new(py, rows)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("file_hash_check", owned))
}

/// Adds the file kernels to `flynnel.kernels`.
pub(super) fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::module_at(root, RefusalId::AT)?.add_class::<RefusalId>()?;
    let at = crate::module_at(root, "kernels")?;
    at.add_class::<Refusal>()?;
    at.add_class::<FileRows>()?;
    at.add_class::<FileMatch>()?;
    at.add_class::<FileMeasure>()?;
    at.add_class::<FileHash>()?;
    at.add_class::<HashCheck>()?;
    at.add_function(wrap_pyfunction!(search_file, &at)?)?;
    at.add_function(wrap_pyfunction!(file_line, &at)?)?;
    at.add_function(wrap_pyfunction!(file_byte, &at)?)?;
    at.add_function(wrap_pyfunction!(file_hash, &at)?)?;
    at.add_function(wrap_pyfunction!(file_hash_check, &at)?)?;
    at.add_function(wrap_pyfunction!(file_hash_streamed, &at)?)?;
    at.add_function(wrap_pyfunction!(refusal_tally, &at)?)?;
    at.add_function(wrap_pyfunction!(search_file_job, &at)?)?;
    at.add_function(wrap_pyfunction!(file_line_job, &at)?)?;
    at.add_function(wrap_pyfunction!(file_byte_job, &at)?)?;
    at.add_function(wrap_pyfunction!(file_hash_job, &at)?)?;
    at.add_function(wrap_pyfunction!(file_hash_check_job, &at)?)?;
    Ok(())
}
