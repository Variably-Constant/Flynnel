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
//! Flynnel's own kernels run on its pool, whose threads never take the GIL.
//! A kernel holds the GIL while it uses the caller's array, and releases it
//! during any other work. A Python callable a call takes as a body runs on
//! the calling thread, under the GIL.

use pyo3::prelude::*;
use pyo3::types::PyModule;

mod backend;
mod binds;
mod kernels;
mod levers;
mod numa_latency;
mod numbers;
mod occupancy;
mod plan;
mod scope;
mod sleep;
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

/// Each submodule with the text that Python's `help` shows for it.
const MODULES: &[(&str, &str)] = &[
    ("backend", "Functions in another language or on another device."),
    (
        "backend.tpu_jax",
        "Python functions that JAX runs on a TPU, a graphics card or the processor.",
    ),
    ("backend.wasm", "Functions of WebAssembly modules, which all workers can run."),
    ("kernels", "The built-in operations on arrays, text and files."),
    ("sched", "The scheduler: its settings, and what it measures."),
    (
        "sched.adaptive_cooperative",
        "The ways to give several closures to the workers in one call.",
    ),
    (
        "sched.adaptive_variant_routing",
        "The tables that choose how a call is divided.",
    ),
    ("sched.deque_tier", "How far away a worker can be that takes work from another."),
    ("sched.levers", "The scheduler's switches, which environment variables set."),
    (
        "sched.numa_latency",
        "How long a write on one core takes until another core sees it.",
    ),
    ("sched.occupancy", "What part of a period a thread ran on a core."),
    (
        "sched.oversubscription",
        "The limits for a yield that counts as long, which is a sign of more running threads than cores.",
    ),
    ("sched.plan", "How a plan's size chooses the kind of its dispatch."),
    ("sched.sleep", "Ways for one thread to wait until another thread wakes it."),
    (
        "sched.split_observer",
        "The time that the parts of a call take, and the multiplier for the number of parts.",
    ),
    ("sched.trace", "The events that each thread records while tracing is on."),
    ("sched.workload_shape", "What a caller can state about the work of one item."),
];

/// The extension, imported as `flynnel._flynnel` and re-exported whole by
/// the `flynnel` package.
#[pymodule(gil_used = false)]
fn _flynnel(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    types::register(m)?;
    plan::register(m)?;
    scope::register(m)?;
    kernels::register(m)?;
    backend::register(m)?;
    levers::register(m)?;
    spin::register(m)?;
    sleep::register(m)?;
    split_observer::register(m)?;
    occupancy::register(m)?;
    trace::register(m)?;
    numa_latency::register(m)?;
    for (path, doc) in MODULES {
        module_at(m, path)?.setattr("__doc__", *doc)?;
    }
    binds::register(m)
}
