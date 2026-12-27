//! What every backend here has: the exception it raises and the handle of a
//! kernel. WebAssembly is in [`wasm`], and JAX is in [`tpu_jax`].

use std::sync::atomic::{AtomicU64, Ordering};

use pyo3::exceptions::{PyException, PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::backend::BackendError as Refusal;
use flynnel::backend::wasm::WasmSignature;

mod tpu_jax;
mod wasm;

pyo3::create_exception!(
    flynnel,
    BackendError,
    PyException,
    "A backend could not start, compile a kernel, run it or copy memory. The \
     text gives the reason."
);

/// A backend's refusal as the exception it raises.
fn error(refusal: &Refusal) -> PyErr {
    BackendError::new_err(refusal.to_string())
}

/// `cause` with the name of the value it is about before its text: a ValueError
/// for a number that does not fit, and a TypeError for any other value.
fn named(py: Python<'_>, name: &str, cause: PyErr) -> PyErr {
    let text = format!("{name}: {}", cause.value(py));
    let misfit = cause.is_instance_of::<PyValueError>(py) || cause.is_instance_of::<PyOverflowError>(py);
    let named = if misfit { PyValueError::new_err(text) } else { PyTypeError::new_err(text) };
    named.set_cause(py, Some(cause));
    named
}

/// The words for the argument at `position`, which is 0 for the first one.
fn argument(position: usize) -> String {
    format!("argument {}", position + 1)
}

/// The backend that `start` starts, or its refusal as a `BackendError`. A note
/// gives the reason of a refusal that has no text of its own, so the message
/// has the notes raised while `start` ran, and then the refusal.
fn started<B>(start: impl FnOnce() -> Result<B, Refusal>) -> PyResult<B> {
    /// A note without the name of the part of the crate that raised it.
    fn text(note: &str) -> &str {
        match note
            .strip_prefix("[flynnel::")
            .and_then(|named| named.split_once("] "))
        {
            Some((_part, text)) => text,
            None => note,
        }
    }

    let (backend, notes) = flynnel::notice::raised_during(start);
    backend.map_err(|refusal| {
        if notes.is_empty() {
            return error(&refusal);
        }
        let why: Vec<&str> = notes.iter().map(|note| text(note)).collect();
        BackendError::new_err(format!("{} ({refusal})", why.join("; ")))
    })
}

/// The number of the next backend object. A handle has the number of the
/// object that made it.
fn next_backend() -> u64 {
    static STARTED: AtomicU64 = AtomicU64::new(0);
    STARTED.fetch_add(1, Ordering::Relaxed)
}

/// A kernel that was registered with a backend. The calls of that backend take
/// it as their first argument.
#[pyclass(module = "flynnel", frozen)]
pub struct KernelHandle {
    /// The name of the kernel's function.
    #[pyo3(get)]
    name: String,
    handle: flynnel::KernelHandle,
    backend: u64,
    /// The types of a WebAssembly function.
    signature: Option<WasmSignature>,
}

#[pymethods]
impl KernelHandle {
    fn __repr__(&self) -> String {
        format!("<flynnel.KernelHandle of {}>", self.name)
    }
}

impl KernelHandle {
    /// Refuses a handle that another object than `backend` made.
    fn check_backend(&self, backend: u64) -> PyResult<()> {
        if self.backend == backend {
            return Ok(());
        }
        Err(PyValueError::new_err(format!(
            "the kernel {} was registered with another backend",
            self.name
        )))
    }
}

/// Adds the exception and the handle at the extension's root, where the crate
/// re-exports them, and each backend in its submodule.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    root.add("BackendError", root.py().get_type::<BackendError>())?;
    root.add_class::<KernelHandle>()?;
    wasm::register(root)?;
    tpu_jax::register(root)
}
