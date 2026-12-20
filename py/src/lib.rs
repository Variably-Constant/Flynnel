//! Flynnel as a Python package, bound to the crate directly.
//!
//! The package mirrors the crate's modules. An item the crate re-exports at
//! its root sits at the package's root (`flynnel.JobPlan`); every other item
//! sits in the submodule named for its crate module
//! (`flynnel.kernels.map`). Each family registers its classes and functions
//! through [`module_at`], and the package's `__init__` makes every
//! submodule importable by its dotted name.
//!
//! `__binds__` maps every exported name, dotted from the package root, to
//! the crate paths it reaches, which is what the census reads to prove the
//! package covers the crate.
//!
//! Flynnel's own kernels run on its pool with the GIL released. A Python
//! callable a call takes as a body runs on the calling thread, under the
//! GIL.

use pyo3::prelude::*;
use pyo3::types::PyModule;

mod binds;
mod kernels;
mod levers;
mod numa_latency;
mod occupancy;
mod plan;
mod scope;
mod sleep;
mod slot;
mod spin;
mod split_observer;
mod trace;
mod types;

/// Fails the build for a class whose Rust layout asks for more alignment than
/// the 16 bytes Python's object allocator gives an instance. Such a class is
/// placed off its alignment, and code compiled for that alignment faults, so
/// a class holding a crate value inline is checked with this, and an
/// over-aligned crate value is held in a `Box`.
pub(crate) const fn fits_python<T>() {
    assert!(
        std::mem::align_of::<T>() <= 16,
        "a class is aligned past the 16 bytes Python gives an instance"
    );
}

/// The submodule at a dotted path under `root`, made and attached where it
/// does not exist yet. An empty path is `root` itself.
pub(crate) fn module_at<'py>(
    root: &Bound<'py, PyModule>,
    path: &str,
) -> PyResult<Bound<'py, PyModule>> {
    let mut here = root.clone();
    for name in path.split('.').filter(|name| !name.is_empty()) {
        let next = if here.hasattr(name)? {
            here.getattr(name)?.cast_into::<PyModule>()?
        } else {
            let made = PyModule::new(root.py(), name)?;
            here.add_submodule(&made)?;
            made
        };
        here = next;
    }
    Ok(here)
}

/// The extension, imported as `flynnel._flynnel` and re-exported whole by
/// the `flynnel` package.
#[pymodule(gil_used = false)]
fn _flynnel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    types::register(m)?;
    plan::register(m)?;
    scope::register(m)?;
    kernels::register(m)?;
    levers::register(m)?;
    spin::register(m)?;
    sleep::register(m)?;
    split_observer::register(m)?;
    occupancy::register(m)?;
    trace::register(m)?;
    numa_latency::register(m)?;
    binds::register(m)
}
