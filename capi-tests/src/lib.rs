//! The C test suite for `flynnel-capi`: `c/ctests.c`, compiled by the
//! host's C compiler against `capi/include/flynnel.h`, and linked against
//! the library it checks.

// The suite calls the library's entries by their C names, so the library
// is linked into every binary that links this crate.
use flynnel_capi as _;

unsafe extern "C" {
    /// Runs every check in `c/ctests.c`, printing each failure's line to
    /// stderr, and returns how many failed.
    pub fn flynnel_ctests_run() -> i32;
}
