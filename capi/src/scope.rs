//! The background scope a thread opens around its calls: the C form of the
//! crate's `in_background_scope` and `in_background_scope_until`.
//!
//! `flynnel_background_scope_enter` opens a scope on the calling thread,
//! with a stop flag or without one, and `flynnel_background_scope_leave`
//! closes the innermost. While one is open, a dispatching entry the thread
//! calls runs its dispatch as background work in the crate's scope and
//! returns `FLYNNEL_BACKGROUND_STOPPED` when the dispatch stops, because a
//! foreground dispatch was running on the pool or a flag of a scope open
//! on the thread was raised. Scopes nest. A stop flag is an object under a
//! handle, which any thread may raise.

use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::error::{FLYNNEL_E_INVALID_ARGUMENT, FLYNNEL_E_NO_SCOPE_OPEN, FLYNNEL_OK, fail};
use crate::handle::{FLYNNEL_HANDLE_NONE, flynnel_handle};
use crate::runtime::{Entry, OBJECTS, Object, entry, resolve, with_object};

thread_local! {
    /// The background scopes open on this thread, outermost first: each
    /// one's stop flag, or `None` for a scope opened without one.
    static SCOPES: RefCell<Vec<Option<Arc<Entry>>>> = const { RefCell::new(Vec::new()) };
}

/// Makes a stop flag, lowered, and writes its handle to `out`.
///
/// # Safety
///
/// `out` points to a writable `flynnel_handle`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flynnel_stop_flag_new(out: *mut flynnel_handle) -> i32 {
    entry(|| {
        if out.is_null() {
            return fail(FLYNNEL_E_INVALID_ARGUMENT, "out is null");
        }
        let handle = OBJECTS.insert(Arc::new(Entry::new(Object::StopFlag(AtomicBool::new(false)))));
        // SAFETY: checked non-null above; the caller guarantees it is
        // writable.
        unsafe { out.write(handle) };
        FLYNNEL_OK
    })
}

/// Raises the stop flag `flag`: a dispatch in a background scope opened
/// with it stops at its next boundary, whichever thread opened the scope.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_stop_flag_raise(flag: flynnel_handle) -> i32 {
    with_object(flag, |entry| match &entry.object {
        Object::StopFlag(raised) => {
            raised.store(true, Ordering::Release);
            FLYNNEL_OK
        }
    })
}

/// Lowers the stop flag `flag`, so dispatches in the scopes opened with it
/// run every leaf again.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_stop_flag_lower(flag: flynnel_handle) -> i32 {
    with_object(flag, |entry| match &entry.object {
        Object::StopFlag(raised) => {
            raised.store(false, Ordering::Release);
            FLYNNEL_OK
        }
    })
}

/// Writes to `out` whether the stop flag `flag` is raised.
///
/// # Safety
///
/// `out` points to a writable `bool`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flynnel_stop_flag_is_raised(flag: flynnel_handle, out: *mut bool) -> i32 {
    with_object(flag, |entry| {
        if out.is_null() {
            return fail(FLYNNEL_E_INVALID_ARGUMENT, "out is null");
        }
        match &entry.object {
            Object::StopFlag(raised) => {
                let value = raised.load(Ordering::Acquire);
                // SAFETY: checked non-null above; the caller guarantees it
                // is writable.
                unsafe { out.write(value) };
                FLYNNEL_OK
            }
        }
    })
}

/// Opens a background scope on the calling thread, with the stop flag
/// `flag`, or with none when `flag` is `FLYNNEL_HANDLE_NONE`. It stays
/// open until the matching `flynnel_background_scope_leave` on this
/// thread. An open scope has its own reference to its flag's object, so
/// destroying the flag's handle while the scope is open does not stop the
/// scope reading the flag.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_background_scope_enter(flag: flynnel_handle) -> i32 {
    entry(|| {
        let flag = if flag == FLYNNEL_HANDLE_NONE {
            None
        } else {
            match resolve(flag) {
                Ok(entry) => match &entry.object {
                    Object::StopFlag(_) => Some(entry),
                },
                Err(code) => return code,
            }
        };
        SCOPES.with(|scopes| scopes.borrow_mut().push(flag));
        FLYNNEL_OK
    })
}

/// Closes the innermost background scope open on the calling thread.
/// Returns `FLYNNEL_E_NO_SCOPE_OPEN` when none is.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_background_scope_leave() -> i32 {
    entry(|| match SCOPES.with(|scopes| scopes.borrow_mut().pop()) {
        Some(closed) => {
            drop(closed);
            FLYNNEL_OK
        }
        None => fail(
            FLYNNEL_E_NO_SCOPE_OPEN,
            "flynnel_background_scope_leave was called with no background scope open on this thread",
        ),
    })
}

/// Writes to `out` how many background scopes are open on the calling
/// thread.
///
/// # Safety
///
/// `out` points to a writable `uint32_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flynnel_background_scope_depth(out: *mut u32) -> i32 {
    entry(|| {
        if out.is_null() {
            return fail(FLYNNEL_E_INVALID_ARGUMENT, "out is null");
        }
        let depth = SCOPES.with(|scopes| scopes.borrow().len()) as u32;
        // SAFETY: checked non-null above; the caller guarantees it is
        // writable.
        unsafe { out.write(depth) };
        FLYNNEL_OK
    })
}
