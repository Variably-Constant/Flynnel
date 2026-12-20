//! The boundary every entry crosses, through the functions a C caller
//! calls: codes and their names, the detail of a failing call, handles
//! refused once destroyed, stop flags, and the background scope's nesting.

use std::ffi::{CStr, c_char};

use flynnel_capi::*;

/// The detail of the last failing call on this thread.
fn detail() -> String {
    // SAFETY: with a null buffer the call writes nothing and returns the
    // size.
    let needed = unsafe { flynnel_last_error_detail(std::ptr::null_mut(), 0) };
    let mut buf: Vec<c_char> = vec![0; needed];
    // SAFETY: `buf` has `needed` writable bytes.
    let written = unsafe { flynnel_last_error_detail(buf.as_mut_ptr(), buf.len()) };
    assert_eq!(written, needed, "the size is the same on the second call");
    // SAFETY: the copy is NUL-terminated inside `buf`.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_str()
        .expect("the detail is UTF-8")
        .to_owned()
}

/// The name `flynnel_strerror` gives `code`.
fn name_of(code: i32) -> String {
    // SAFETY: flynnel_strerror returns a static NUL-terminated string.
    unsafe { CStr::from_ptr(flynnel_strerror(code)) }
        .to_str()
        .expect("a code's name is UTF-8")
        .to_owned()
}

/// A new stop flag's handle.
fn new_flag() -> flynnel_handle {
    let mut flag = FLYNNEL_HANDLE_NONE;
    // SAFETY: `flag` is a writable handle.
    assert_eq!(unsafe { flynnel_stop_flag_new(&mut flag) }, FLYNNEL_OK);
    assert_ne!(flag, FLYNNEL_HANDLE_NONE, "zero is never issued");
    flag
}

/// How many background scopes are open on this thread.
fn depth() -> u32 {
    let mut depth = u32::MAX;
    // SAFETY: `depth` is a writable u32.
    assert_eq!(unsafe { flynnel_background_scope_depth(&mut depth) }, FLYNNEL_OK);
    depth
}

#[test]
fn every_code_has_a_name_and_a_code_the_library_never_returns_is_named_unknown() {
    let codes = [
        FLYNNEL_OK,
        FLYNNEL_E_INVALID_ARGUMENT,
        FLYNNEL_E_INVALID_HANDLE,
        FLYNNEL_E_WRONG_KIND,
        FLYNNEL_E_PANIC,
        FLYNNEL_E_HANDLE_POISONED,
        FLYNNEL_E_BUFFER_TOO_SMALL,
        FLYNNEL_E_INVALID_UTF8,
        FLYNNEL_E_NOT_SUPPORTED,
        FLYNNEL_BACKGROUND_STOPPED,
        FLYNNEL_E_NO_SCOPE_OPEN,
    ];
    let mut names: Vec<String> = codes.iter().map(|code| name_of(*code)).collect();
    for (code, name) in codes.iter().zip(&names) {
        assert_ne!(name, "unknown code", "code {code} has no name");
    }
    names.sort();
    names.dedup();
    assert_eq!(names.len(), codes.len(), "no two codes share a name");
    assert_eq!(name_of(-1), "unknown code");
    assert_eq!(name_of(9_999), "unknown code");
}

#[test]
fn a_detail_copy_is_cut_to_the_buffer_and_returns_the_size_it_needs() {
    // SAFETY: a null pointer is refused before it is written.
    assert_eq!(unsafe { flynnel_stop_flag_new(std::ptr::null_mut()) }, FLYNNEL_E_INVALID_ARGUMENT);
    let full = detail();
    assert_eq!(full, "out is null");
    let mut short: [c_char; 4] = [1; 4];
    // SAFETY: `short` has 4 writable bytes.
    let needed = unsafe { flynnel_last_error_detail(short.as_mut_ptr(), short.len()) };
    assert_eq!(needed, full.len() + 1);
    // SAFETY: the copy is NUL-terminated inside `short`.
    let cut = unsafe { CStr::from_ptr(short.as_ptr()) }.to_str().expect("UTF-8");
    assert_eq!(cut, "out", "three bytes and the terminator fit");
}

#[test]
fn the_detail_describes_the_latest_failing_call() {
    // SAFETY: a null pointer is refused before it is written.
    assert_eq!(unsafe { flynnel_live_handles(std::ptr::null_mut()) }, FLYNNEL_E_INVALID_ARGUMENT);
    assert_eq!(detail(), "out is null");
    assert_eq!(flynnel_background_scope_leave(), FLYNNEL_E_NO_SCOPE_OPEN);
    assert!(
        detail().contains("no background scope open"),
        "the detail describes this call, not the one before: {}",
        detail()
    );
}

#[test]
fn a_destroyed_stop_flag_is_refused_and_the_detail_says_why() {
    let flag = new_flag();
    assert_eq!(flynnel_stop_flag_raise(flag), FLYNNEL_OK);
    let mut raised = false;
    // SAFETY: `raised` is a writable bool.
    assert_eq!(unsafe { flynnel_stop_flag_is_raised(flag, &mut raised) }, FLYNNEL_OK);
    assert!(raised);
    assert_eq!(flynnel_stop_flag_lower(flag), FLYNNEL_OK);
    // SAFETY: as above.
    assert_eq!(unsafe { flynnel_stop_flag_is_raised(flag, &mut raised) }, FLYNNEL_OK);
    assert!(!raised);

    assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_OK);
    assert_eq!(flynnel_stop_flag_raise(flag), FLYNNEL_E_INVALID_HANDLE);
    assert!(detail().contains("names no live object"), "{}", detail());
    assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_E_INVALID_HANDLE);
    assert!(detail().contains("destroyed before this call"), "{}", detail());
    assert_eq!(flynnel_handle_destroy(FLYNNEL_HANDLE_NONE), FLYNNEL_E_INVALID_HANDLE);
    assert!(detail().contains("never issued"), "{}", detail());
}

#[test]
fn a_handle_made_up_from_a_live_one_is_refused() {
    let flag = new_flag();
    let next_generation = flag.wrapping_add(1 << 32);
    assert_eq!(flynnel_stop_flag_raise(next_generation), FLYNNEL_E_INVALID_HANDLE);
    assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_OK);
}

#[test]
fn background_scopes_nest_and_a_leave_with_none_open_is_refused() {
    let flag = new_flag();
    assert_eq!(depth(), 0);
    assert_eq!(flynnel_background_scope_enter(FLYNNEL_HANDLE_NONE), FLYNNEL_OK);
    assert_eq!(flynnel_background_scope_enter(flag), FLYNNEL_OK);
    assert_eq!(depth(), 2);
    assert_eq!(flynnel_background_scope_leave(), FLYNNEL_OK);
    assert_eq!(flynnel_background_scope_leave(), FLYNNEL_OK);
    assert_eq!(depth(), 0);
    assert_eq!(flynnel_background_scope_leave(), FLYNNEL_E_NO_SCOPE_OPEN);
    assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_OK);
}

#[test]
fn a_scope_does_not_open_on_a_destroyed_flag() {
    let flag = new_flag();
    assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_OK);
    assert_eq!(flynnel_background_scope_enter(flag), FLYNNEL_E_INVALID_HANDLE);
    assert_eq!(depth(), 0, "a refused enter opens nothing");
}

#[test]
fn scopes_are_per_thread() {
    assert_eq!(flynnel_background_scope_enter(FLYNNEL_HANDLE_NONE), FLYNNEL_OK);
    let other = std::thread::spawn(depth).join().expect("the other thread");
    assert_eq!(other, 0, "a scope opened here is not open on another thread");
    assert_eq!(flynnel_background_scope_leave(), FLYNNEL_OK);
}

#[test]
fn live_handles_counts_what_was_made_and_not_destroyed() {
    let flags: Vec<flynnel_handle> = (0..5).map(|_| new_flag()).collect();
    let mut live = 0u64;
    // SAFETY: `live` is a writable u64.
    assert_eq!(unsafe { flynnel_live_handles(&mut live) }, FLYNNEL_OK);
    assert!(live >= 5, "the five flags made here are live, beside any another test made");
    for flag in flags {
        assert_eq!(flynnel_handle_destroy(flag), FLYNNEL_OK);
    }
}

#[test]
fn the_abi_version_is_major_zero_and_the_library_version_is_the_package_one() {
    let version = flynnel_abi_version();
    assert_eq!(version >> 16, FLYNNEL_ABI_VERSION_MAJOR);
    assert_eq!((version >> 8) & 0xff, FLYNNEL_ABI_VERSION_MINOR);
    assert_eq!(version & 0xff, FLYNNEL_ABI_VERSION_PATCH);
    // SAFETY: flynnel_version returns a static NUL-terminated string.
    let text = unsafe { CStr::from_ptr(flynnel_version()) }.to_str().expect("UTF-8");
    assert_eq!(text, env!("CARGO_PKG_VERSION"));
}
