//! The boundary every entry crosses, the objects handles name, and the ABI
//! version.
//!
//! A panic inside an entry is caught here and returned as
//! [`FLYNNEL_E_PANIC`], with its text as the detail; a panic in a call on a
//! handle also poisons that handle's object, and every later call on it
//! but its destroy returns [`FLYNNEL_E_HANDLE_POISONED`].

use std::any::Any;
use std::ffi::c_char;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

use crate::error::{
    FLYNNEL_E_HANDLE_POISONED, FLYNNEL_E_INVALID_ARGUMENT, FLYNNEL_E_INVALID_HANDLE, FLYNNEL_E_PANIC,
    FLYNNEL_OK, fail, finish,
};
use crate::handle::{HandleTable, NotRemoved, flynnel_handle};

/// The ABI's major version. Every function signature, code and handle
/// encoding may change while it is 0.
pub const FLYNNEL_ABI_VERSION_MAJOR: u32 = 0;
/// The ABI's minor version: the highest tier this library includes, plus
/// one.
pub const FLYNNEL_ABI_VERSION_MINOR: u32 = 1;
/// The ABI's patch version.
pub const FLYNNEL_ABI_VERSION_PATCH: u32 = 0;

/// The ABI version as `(major << 16) | (minor << 8) | patch`.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_abi_version() -> u32 {
    (FLYNNEL_ABI_VERSION_MAJOR << 16) | (FLYNNEL_ABI_VERSION_MINOR << 8) | FLYNNEL_ABI_VERSION_PATCH
}

/// This library's version, as a static NUL-terminated string. Its package
/// version tracks the flynnel crate's, as the Python package's
/// `__version__` does, so it names the scheduler the library was built
/// from.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_version() -> *const c_char {
    // A package version has no NUL in it, so the one appended here is the
    // string's only terminator.
    const VERSION: &str = concat!(env!("CARGO_PKG_VERSION"), "\0");
    VERSION.as_ptr().cast()
}

/// What a handle names.
pub(crate) enum Object {
    /// A flag a caller raises to stop the dispatches of the background
    /// scopes opened with it.
    StopFlag(AtomicBool),
}

impl Object {
    /// The name of the object's kind, for a detail that refuses it.
    pub(crate) fn kind(&self) -> &'static str {
        match self {
            Object::StopFlag(_) => "stop flag",
        }
    }
}

/// An object under a handle, and the text of the panic that poisoned it,
/// if one did.
pub(crate) struct Entry {
    pub(crate) object: Object,
    /// Set once, by the first panic in a call on this object, and freed
    /// only when the entry drops; null until then.
    poison: AtomicPtr<String>,
}

impl Entry {
    pub(crate) fn new(object: Object) -> Self {
        Self { object, poison: AtomicPtr::new(core::ptr::null_mut()) }
    }

    /// Records `text` as the panic that poisoned this object, unless an
    /// earlier panic's text is already recorded, which then stays.
    fn poison(&self, text: String) {
        let boxed = Box::into_raw(Box::new(text));
        match self.poison.compare_exchange(core::ptr::null_mut(), boxed, Ordering::AcqRel, Ordering::Acquire) {
            Ok(was) => debug_assert!(was.is_null(), "the exchange published over a null pointer"),
            Err(earlier) => {
                debug_assert!(!earlier.is_null(), "a failed exchange read an earlier text");
                // SAFETY: never published, so this is its only owner.
                drop(unsafe { Box::from_raw(boxed) });
            }
        }
    }

    /// The text of the panic that poisoned this object, if one did.
    fn poisoned(&self) -> Option<String> {
        let text = self.poison.load(Ordering::Acquire);
        // SAFETY: a non-null pointer came from `poison`'s Box::into_raw and
        // is freed only when the entry drops, which outlives this borrow.
        unsafe { text.as_ref() }.cloned()
    }
}

impl Drop for Entry {
    fn drop(&mut self) {
        let text = *self.poison.get_mut();
        if !text.is_null() {
            // SAFETY: it came from Box::into_raw in `poison`, and the entry
            // is being dropped, so nothing else reaches it.
            drop(unsafe { Box::from_raw(text) });
        }
    }
}

/// Every object a handle names, in this process.
pub(crate) static OBJECTS: HandleTable<Entry> = HandleTable::new();

/// The text of a panic payload: the `&str` or `String` passed to `panic!`,
/// or a fixed description for a payload of any other type.
fn panic_text(payload: &(dyn Any + Send)) -> String {
    match (payload.downcast_ref::<&str>(), payload.downcast_ref::<String>()) {
        (Some(text), _) => (*text).to_owned(),
        (None, Some(text)) => text.clone(),
        (None, None) => "a panic whose payload is not text".to_owned(),
    }
}

/// Runs an entry that touches no handle. A panic becomes
/// [`FLYNNEL_E_PANIC`], and a failing call leaves a detail that describes
/// it.
pub(crate) fn entry(call: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(call)) {
        Ok(code) => finish(code),
        Err(payload) => finish(fail(FLYNNEL_E_PANIC, format!("panic: {}", panic_text(payload.as_ref())))),
    }
}

/// The entry `handle` names, or the code refusing it with its detail
/// written.
pub(crate) fn resolve(handle: flynnel_handle) -> Result<Arc<Entry>, i32> {
    let Some(entry) = OBJECTS.get(handle) else {
        return Err(fail(
            FLYNNEL_E_INVALID_HANDLE,
            format!("handle {handle:#x} names no live object"),
        ));
    };
    if let Some(text) = entry.poisoned() {
        return Err(fail(
            FLYNNEL_E_HANDLE_POISONED,
            format!("handle {handle:#x}'s {} was poisoned by an earlier panic: {text}", entry.object.kind()),
        ));
    }
    Ok(entry)
}

/// Runs an entry on the object `handle` names. A panic poisons that
/// object and becomes [`FLYNNEL_E_PANIC`], and a failing call leaves a
/// detail that describes it.
pub(crate) fn with_object(handle: flynnel_handle, call: impl FnOnce(&Entry) -> i32) -> i32 {
    let entry = match resolve(handle) {
        Ok(entry) => entry,
        Err(code) => return finish(code),
    };
    match catch_unwind(AssertUnwindSafe(|| call(&entry))) {
        Ok(code) => finish(code),
        Err(payload) => {
            let text = panic_text(payload.as_ref());
            entry.poison(text.clone());
            finish(fail(FLYNNEL_E_PANIC, format!("panic: {text}")))
        }
    }
}

/// Destroys the object `handle` names, of any kind, poisoned or not. A
/// call running on it on another thread finishes on its own reference,
/// and the object is freed when that call returns.
#[unsafe(no_mangle)]
pub extern "C" fn flynnel_handle_destroy(handle: flynnel_handle) -> i32 {
    entry(|| match OBJECTS.remove(handle) {
        Ok(()) => FLYNNEL_OK,
        Err(NotRemoved::NeverIssued) => fail(
            FLYNNEL_E_INVALID_HANDLE,
            format!("handle {handle:#x} was never issued by this library"),
        ),
        Err(NotRemoved::AlreadyRemoved) => fail(
            FLYNNEL_E_INVALID_HANDLE,
            format!("handle {handle:#x} was destroyed before this call"),
        ),
        Err(NotRemoved::RemovedMeanwhile) => fail(
            FLYNNEL_E_INVALID_HANDLE,
            format!("handle {handle:#x} was destroyed by another call during this one"),
        ),
    })
}

/// Writes to `out` how many objects handles name now, across every
/// thread: what a program has made and not yet destroyed.
///
/// # Safety
///
/// `out` points to a writable `uint64_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn flynnel_live_handles(out: *mut u64) -> i32 {
    entry(|| {
        if out.is_null() {
            return fail(FLYNNEL_E_INVALID_ARGUMENT, "out is null");
        }
        let live = OBJECTS.live() as u64;
        // SAFETY: checked non-null above; the caller guarantees it is
        // writable.
        unsafe { out.write(live) };
        FLYNNEL_OK
    })
}
