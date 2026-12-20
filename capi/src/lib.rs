//! `flynnel-capi`: the C ABI for Flynnel.
//!
//! The header this crate generates, `include/flynnel.h`, is the surface a
//! C or C++ program, or a program in any language that binds through C,
//! builds against. Every entry returns `int32_t`: `FLYNNEL_OK`, or a code
//! `flynnel_strerror` names, with the specifics of a failure in a detail on
//! the calling thread that `flynnel_last_error_detail` copies out.
//!
//! Objects are named by 64-bit handles carrying a slot and its generation,
//! so a stale or made-up handle is refused rather than followed, and
//! `flynnel_handle_destroy` destroys an object of any kind. A panic inside
//! an entry is caught at the boundary: the call returns `FLYNNEL_E_PANIC`,
//! and the handle it ran on is poisoned until it is destroyed.
//!
//! The ABI may change while its major version is 0.

#![warn(missing_docs)]

pub mod binds;
pub mod error;
pub mod handle;
pub mod runtime;
pub mod scope;

pub use error::*;
pub use handle::{FLYNNEL_HANDLE_NONE, flynnel_handle};
pub use runtime::{
    FLYNNEL_ABI_VERSION_MAJOR, FLYNNEL_ABI_VERSION_MINOR, FLYNNEL_ABI_VERSION_PATCH, flynnel_abi_version,
    flynnel_handle_destroy, flynnel_live_handles, flynnel_version,
};
pub use scope::*;
