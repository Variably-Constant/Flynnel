//! Every Rust and C program Flynnel's wiki shows, compiled into this crate
//! so its test can run each one as a process of its own, and the page
//! reader that test checks every block of the wiki with.
//!
//! `build.rs` extracts the programs: each Rust program into a module of
//! its own, each C program compiled by the host's C compiler with its
//! `main` renamed. [`run`] calls one by the page and line it is shown at.

// The C programs call the ABI; naming the crate makes the linker load its
// library beside the C objects that reference it.
extern crate flynnel_capi;

pub mod page;

mod programs {
    include!(concat!(env!("OUT_DIR"), "/programs.rs"));
}

pub use programs::run;
