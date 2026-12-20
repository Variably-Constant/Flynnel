//! Runs the C test suite against the library.

#[test]
fn the_c_suite_passes() {
    // SAFETY: the suite takes no arguments and calls only the library's
    // entries, each with arguments it owns.
    let failures = unsafe { flynnel_capi_tests::flynnel_ctests_run() };
    assert_eq!(failures, 0, "{failures} C checks failed; each one's line is on stderr");
}
