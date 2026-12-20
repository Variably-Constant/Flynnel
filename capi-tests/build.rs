//! Compiles the C test suite against the committed header with the host's
//! own C compiler, into a static library the Rust tests call. Every C
//! warning is an error, as clippy's are on the Rust side.

fn main() {
    println!("cargo::rerun-if-changed=c/ctests.c");
    println!("cargo::rerun-if-changed=../capi/include/flynnel.h");
    cc::Build::new()
        .file("c/ctests.c")
        .include("../capi/include")
        .warnings(true)
        .extra_warnings(true)
        .warnings_into_errors(true)
        .compile("flynnel_ctests");
}
