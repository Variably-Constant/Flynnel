//! Where the library's notes go.
//!
//! A note is a line for whoever runs the program: a calibration
//! outcome, a lever value that could not be read, a device that would
//! not start. With no sink installed each note goes to stderr as one
//! line. A program that embeds Flynnel and keeps its console for itself
//! installs a sink with [`set_sink`]; while one is installed, every note
//! goes to that function, which may log it or drop it. [`raised_during`]
//! also returns the notes of one call to the code that made it.
//!
//! ```
//! use std::sync::atomic::{AtomicUsize, Ordering};
//!
//! static NOTES: AtomicUsize = AtomicUsize::new(0);
//!
//! fn count_note(_note: &str) {
//!     NOTES.fetch_add(1, Ordering::Relaxed);
//! }
//!
//! flynnel::notice::set_sink(Some(count_note));
//! flynnel::notice::set_sink(None);
//! ```
//!
//! Installing is one atomic store and delivering a note is one atomic
//! load, so neither takes a lock and a sink can be set from any thread
//! at any time. A note delivered while the sink is being replaced goes
//! to one of the two sinks, never to neither. The `FLYNNEL_TRACE` dump
//! is event data rather than a note and goes to stderr whatever sink is
//! installed.

use core::cell::{Cell, RefCell};
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

/// A function that receives each note, one line without its newline.
pub type NoticeSink = fn(&str);

/// The installed sink as a data pointer, null when none is installed.
static SINK: AtomicPtr<()> = AtomicPtr::new(ptr::null_mut());

/// The notes of one [`raised_during`], which keeps this on its stack.
struct Raised {
    notes: RefCell<Vec<String>>,
    /// The call of [`raised_during`] around this one, or null.
    outer: *const Raised,
}

thread_local! {
    /// The innermost [`raised_during`] of this thread, null when none runs.
    static RAISED: Cell<*const Raised> = const { Cell::new(ptr::null()) };
}

/// What `work` returns, and the notes that this thread raised while `work`
/// ran, in order. Each note also goes to the sink, or to stderr.
///
/// [`BackendError::DeviceUnavailable`](crate::BackendError::DeviceUnavailable)
/// has no text of its own, and a note gives the reason. This function
/// returns both, so that a program can show them together.
///
/// # Example
///
/// ```no_run
/// # #[cfg(feature = "tpu-jax-reference")]
/// # {
/// use flynnel::backend::tpu_jax::TpuJaxBackend;
/// use flynnel::notice;
///
/// let (started, notes) = notice::raised_during(TpuJaxBackend::new);
/// if let Err(error) = started {
///     println!("{error}: {}", notes.join("; "));
/// }
/// # }
/// ```
pub fn raised_during<R>(work: impl FnOnce() -> R) -> (R, Vec<String>) {
    /// Makes the outer call the innermost again, also when `work` panics.
    struct Leave(*const Raised);
    impl Drop for Leave {
        fn drop(&mut self) {
            RAISED.set(self.0);
        }
    }

    let outer = RAISED.get();
    let raised = Raised { notes: RefCell::new(Vec::new()), outer };
    RAISED.set(&raised);
    let leave = Leave(outer);
    let returned = work();
    drop(leave);
    (returned, raised.notes.into_inner())
}

/// Send each later note to `sink`, or to stderr with `None`.
pub fn set_sink(sink: Option<NoticeSink>) {
    let raw = match sink {
        Some(f) => f as *mut (),
        None => ptr::null_mut(),
    };
    SINK.store(raw, Ordering::Release);
}

/// Deliver one note to the installed sink, or to stderr when none is.
///
/// A note that is a single literal gets to the sink without being
/// copied; one with arguments is formatted into a string first.
pub(crate) fn emit(args: core::fmt::Arguments<'_>) {
    let mut call = match RAISED.try_with(Cell::get) {
        Ok(innermost) => innermost,
        // No `raised_during` runs on a thread that is ending.
        Err(_ending) => ptr::null(),
    };
    while !call.is_null() {
        // SAFETY: `raised_during` set the pointer on this thread to a value
        // on its own stack, and it sets the pointer back before it returns
        // or unwinds. `outer` was the pointer before, so the same holds.
        let raised = unsafe { &*call };
        let note = args.to_string();
        raised.notes.borrow_mut().push(note);
        call = raised.outer;
    }
    let raw = SINK.load(Ordering::Acquire);
    if raw.is_null() {
        eprintln!("{args}");
        return;
    }
    // SAFETY: SINK holds either null, handled above, or a pointer that
    // set_sink made from a NoticeSink, and a function pointer cast to a
    // data pointer and transmuted to its own function type is that
    // same function.
    let sink = unsafe { core::mem::transmute::<*mut (), NoticeSink>(raw) };
    match args.as_str() {
        Some(literal) => sink(literal),
        None => sink(&args.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::sync::atomic::AtomicBool;

    /// Which of this test's notes the sink received. Notes from tests
    /// running beside this one can get to the sink while it is installed,
    /// so the sink marks only the three it knows and ignores the rest.
    static FORMATTED: AtomicBool = AtomicBool::new(false);
    static LITERAL: AtomicBool = AtomicBool::new(false);
    static STDERR: AtomicBool = AtomicBool::new(false);

    fn record(note: &str) {
        let flag = match note {
            "a note with 42 in it" => &FORMATTED,
            "a note that is one literal" => &LITERAL,
            n if n.starts_with("a note for stderr") => &STDERR,
            _ => return,
        };
        flag.store(true, Ordering::Release);
    }

    #[test]
    fn an_installed_sink_takes_every_note_and_none_leaves_them_on_stderr() {
        set_sink(Some(record));
        notice!("a note with {} in it", 42);
        notice!("a note that is one literal");
        set_sink(None);
        notice!("a note for stderr, which the sink never sees");
        assert!(FORMATTED.load(Ordering::Acquire));
        assert!(LITERAL.load(Ordering::Acquire));
        assert!(!STDERR.load(Ordering::Acquire));
    }

    #[test]
    fn a_call_gets_the_notes_that_its_own_thread_raised() {
        let ((inner, other), notes) = raised_during(|| {
            notice!("first");
            let ((), inner) = raised_during(|| notice!("second, {}", "inside"));
            let other = std::thread::spawn(|| {
                raised_during(|| notice!("raised on another thread")).1
            });
            (inner, other.join().expect("the other thread"))
        });
        notice!("raised after the call");
        assert_eq!(inner, ["second, inside"]);
        assert_eq!(other, ["raised on another thread"]);
        assert_eq!(notes, ["first", "second, inside"]);
        assert!(raised_during(|| ()).1.is_empty());
    }

    #[test]
    fn a_call_that_panics_leaves_no_collector_behind() {
        let panicked = std::panic::catch_unwind(|| {
            raised_during(|| -> () { panic!("the work of this test panics") })
        });
        assert!(panicked.is_err());
        assert!(RAISED.get().is_null());
        notice!("raised after the panic");
    }
}
