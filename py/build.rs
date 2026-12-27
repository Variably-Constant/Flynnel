//! Tells the extension which kind of Python it is built for. PyO3 sets
//! `Py_GIL_DISABLED`, for a Python without a GIL, and its other markers in its
//! own crate alone.

fn main() {
    pyo3_build_config::use_pyo3_cfgs();
}
