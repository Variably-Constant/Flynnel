//! The background scope, and the stop it ends a dispatch with.
//!
//! `with flynnel.background_scope(until=flag):` makes every dispatch this
//! thread makes inside it background work, which gives way to foreground
//! work on the pool. The crate's own scope stops a dispatch by unwinding,
//! and an unwind may never cross into Python, so the scope here is
//! per-thread state each dispatching call reads: [`run`] opens the crate's
//! scope inside the call's own Rust frame, and a stop comes back as
//! `BackgroundStopped`.

use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};

pyo3::create_exception!(
    flynnel,
    BackgroundStopped,
    pyo3::exceptions::PyException,
    "A dispatch stopped before every block ran, because foreground work \
     arrived on the pool or the background scope's StopFlag was set. The \
     call that raised it returns no value."
);

thread_local! {
    /// How many background scopes this thread has open.
    static OPEN: Cell<u32> = const { Cell::new(0) };
    /// The flags of this thread's open scopes that were given one.
    static FLAGS: RefCell<Vec<Arc<AtomicBool>>> = const { RefCell::new(Vec::new()) };
}

/// A stop condition a caller sets from any thread. A background scope given
/// one ends its dispatches once it is set.
#[pyclass(module = "flynnel", frozen)]
pub struct StopFlag {
    raised: Arc<AtomicBool>,
}

#[pymethods]
impl StopFlag {
    /// A flag that is not set.
    #[new]
    fn new() -> Self {
        Self {
            raised: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Sets the flag: every scope that uses it stops at its next check.
    fn set(&self) {
        self.raised.store(true, Ordering::Release);
    }

    /// Clears the flag.
    fn clear(&self) {
        self.raised.store(false, Ordering::Release);
    }

    /// Whether the flag is set.
    fn is_set(&self) -> bool {
        self.raised.load(Ordering::Acquire)
    }
}

/// A background scope over the entering thread's dispatches, the value
/// `background_scope` returns.
#[pyclass(module = "flynnel", frozen)]
pub struct BackgroundScope {
    until: Option<Arc<AtomicBool>>,
}

#[pymethods]
impl BackgroundScope {
    /// Opens the scope on this thread.
    fn __enter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        OPEN.with(|open| open.set(open.get() + 1));
        if let Some(flag) = &slf.until {
            FLAGS.with(|flags| flags.borrow_mut().push(Arc::clone(flag)));
        }
        slf
    }

    /// Closes the scope, letting any exception through.
    #[pyo3(signature = (*_exit))]
    fn __exit__(&self, _exit: &Bound<'_, PyTuple>) -> bool {
        if self.until.is_some() {
            FLAGS.with(|flags| {
                flags.borrow_mut().pop();
            });
        }
        OPEN.with(|open| open.set(open.get().saturating_sub(1)));
        false
    }
}

/// A background scope over this thread's dispatches, ended early once
/// `until` is set. Every dispatch made inside it is background work, and
/// one that stops raises `BackgroundStopped`.
#[pyfunction]
#[pyo3(signature = (until=None))]
fn background_scope(until: Option<PyRef<'_, StopFlag>>) -> BackgroundScope {
    BackgroundScope {
        until: until.map(|flag| Arc::clone(&flag.raised)),
    }
}

/// Whether this thread has a background scope open.
pub(crate) fn is_open() -> bool {
    OPEN.with(Cell::get) > 0
}

/// Runs a dispatching call's work, inside the crate's background scope when
/// this thread has one open. The GIL must be released then, for other threads
/// to set the scope's flags.
pub(crate) fn run<R>(work: impl FnOnce() -> R) -> PyResult<R> {
    if !is_open() {
        return Ok(work());
    }
    let flags = FLAGS.with(|flags| flags.borrow().clone());
    let ran = if flags.is_empty() {
        flynnel::in_background_scope(work)
    } else {
        flynnel::in_background_scope_until(
            move || flags.iter().any(|flag| flag.load(Ordering::Acquire)),
            work,
        )
    };
    match ran {
        Ok(value) => Ok(value),
        Err(flynnel::BackgroundStopped) => Err(stopped()),
    }
}

/// The exception a stopped dispatch raises.
pub(crate) fn stopped() -> PyErr {
    BackgroundStopped::new_err(
        "the dispatch stopped for foreground work or its StopFlag before every block ran, so \
         it returns no value",
    )
}

/// Adds the scope to the extension's root, where the crate re-exports it.
pub fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    root.add_class::<StopFlag>()?;
    root.add_function(wrap_pyfunction!(background_scope, root)?)?;
    root.add("BackgroundStopped", root.py().get_type::<BackgroundStopped>())?;
    Ok(())
}
