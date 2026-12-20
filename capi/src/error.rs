//! The error model. Every entry returns an `int32_t`: [`FLYNNEL_OK`], or a
//! code [`flynnel_strerror`] names. A failing call leaves its specifics in
//! a detail on the calling thread, which [`flynnel_last_error_detail`]
//! copies out.

use std::cell::{Cell, RefCell};
use std::ffi::{CStr, c_char};

/// The call did what it was asked.
pub const FLYNNEL_OK: i32 = 0;
/// An argument is null where a value is required, or outside its range.
pub const FLYNNEL_E_INVALID_ARGUMENT: i32 = 1;
/// The handle names no live object: one never issued, one destroyed, or
/// one made up.
pub const FLYNNEL_E_INVALID_HANDLE: i32 = 2;
/// The handle names an object of a kind the call does not take.
pub const FLYNNEL_E_WRONG_KIND: i32 = 3;
/// The call panicked. The detail is the panic's text, and the handle the
/// call ran on, if any, is poisoned until it is destroyed.
pub const FLYNNEL_E_PANIC: i32 = 4;
/// An earlier panic in a call on this handle left its object unusable;
/// every call on it but its destroy returns this.
pub const FLYNNEL_E_HANDLE_POISONED: i32 = 5;
/// The caller's buffer is too small for what the call writes.
pub const FLYNNEL_E_BUFFER_TOO_SMALL: i32 = 6;
/// A string argument is not valid UTF-8.
pub const FLYNNEL_E_INVALID_UTF8: i32 = 7;
/// The host or this build lacks what the call needs: a device, its
/// driver, or a feature the library was built without. The detail names
/// which.
pub const FLYNNEL_E_NOT_SUPPORTED: i32 = 8;
/// A dispatch made inside a background scope open on this thread stopped
/// before every leaf ran: a foreground dispatch was running on the pool,
/// or a flag of a scope open on this thread was raised. Leaves that had
/// started finished first.
pub const FLYNNEL_BACKGROUND_STOPPED: i32 = 9;
/// `flynnel_background_scope_leave` was called on a thread with no
/// background scope open.
pub const FLYNNEL_E_NO_SCOPE_OPEN: i32 = 10;

/// The name [`flynnel_strerror`] gives a code, which is also the detail of
/// a failing call that wrote none of its own.
fn code_name(code: i32) -> &'static CStr {
    match code {
        FLYNNEL_OK => c"ok",
        FLYNNEL_E_INVALID_ARGUMENT => c"an argument is null where a value is required, or outside its range",
        FLYNNEL_E_INVALID_HANDLE => c"the handle names no live object",
        FLYNNEL_E_WRONG_KIND => c"the handle names an object of another kind",
        FLYNNEL_E_PANIC => c"the call panicked",
        FLYNNEL_E_HANDLE_POISONED => c"an earlier panic left this handle's object unusable",
        FLYNNEL_E_BUFFER_TOO_SMALL => c"the caller's buffer is too small",
        FLYNNEL_E_INVALID_UTF8 => c"a string argument is not valid UTF-8",
        FLYNNEL_E_NOT_SUPPORTED => c"the host or this build lacks what the call needs",
        FLYNNEL_BACKGROUND_STOPPED => c"a background dispatch stopped before every leaf ran",
        FLYNNEL_E_NO_SCOPE_OPEN => c"no background scope is open on this thread",
        _unknown => c"unknown code",
    }
}

/// The name of a code, as a static NUL-terminated string. Safe from any
/// thread at any time; a code this library does not return is named as
/// unknown.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_strerror(code: i32) -> *const c_char {
    code_name(code).as_ptr()
}

/// The detail of the last failing call on this thread.
enum Detail {
    /// A code's own name, written by [`finish`] for a call that wrote none.
    Name(&'static CStr),
    /// Text a failing call wrote.
    Text(String),
}

thread_local! {
    /// The detail [`flynnel_last_error_detail`] copies out.
    static DETAIL: RefCell<Detail> = const { RefCell::new(Detail::Name(c"ok")) };
    /// The code the current call's [`fail`] wrote a detail for, or
    /// [`FLYNNEL_OK`] when it wrote none.
    static WRITTEN_FOR: Cell<i32> = const { Cell::new(FLYNNEL_OK) };
}

/// Records a failure's specifics and returns its code, so a failing arm
/// reads as one expression.
pub(crate) fn fail(code: i32, text: impl Into<String>) -> i32 {
    DETAIL.with(|detail| *detail.borrow_mut() = Detail::Text(text.into()));
    WRITTEN_FOR.with(|written| written.set(code));
    code
}

/// Ends an entry's call: a failing code whose call wrote no detail for it
/// gets the code's own name, so the detail always describes this call's
/// failure and never an earlier one's. A successful call leaves the detail
/// as it was.
pub(crate) fn finish(code: i32) -> i32 {
    let written = WRITTEN_FOR.with(|written| written.replace(FLYNNEL_OK));
    if code != FLYNNEL_OK && written != code {
        DETAIL.with(|detail| *detail.borrow_mut() = Detail::Name(code_name(code)));
    }
    code
}

/// Copies the detail of the last failing call on this thread into `buf`,
/// NUL-terminated, and returns the number of bytes the whole detail needs
/// with its terminator. A return larger than `cap` means the copy was cut
/// short: call again with a buffer of the returned size. With `buf` null
/// or `cap` zero nothing is copied and only the size is returned. The
/// detail describes the most recent failure and means something only
/// right after a call returned a code other than `FLYNNEL_OK`.
///
/// # Safety
///
/// `buf` is null or points to `cap` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flynnel_last_error_detail(buf: *mut c_char, cap: usize) -> usize {
    DETAIL.with(|detail| {
        let detail = detail.borrow();
        let bytes = match &*detail {
            Detail::Name(name) => name.to_bytes(),
            Detail::Text(text) => text.as_bytes(),
        };
        let needed = bytes.len() + 1;
        if buf.is_null() || cap == 0 {
            return needed;
        }
        let copied = bytes.len().min(cap - 1);
        // SAFETY: the caller guarantees `cap` writable bytes at `buf`, and
        // `copied + 1 <= cap`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), copied);
            *buf.add(copied) = 0;
        }
        needed
    })
}
