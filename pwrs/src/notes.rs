//! The flynnel crate's notes, written on the verbose stream of this
//! module's commands instead of stderr.
//!
//! The load hook, which runs when the module is first imported into any
//! runspace of the process, installs [`keep`] as the crate's notice sink,
//! so a note raised on any thread is kept here. Every command calls [`say`]
//! first in its `process`: it writes the kept notes, oldest first, as
//! `Flynnel noted: <note>`, and returns a guard that writes the notes
//! kept while the command ran when `process` returns. A command run
//! without `-Verbose` takes the notes and writes nothing. The sink stays
//! installed after `Remove-Module`, so a note raised then waits for the
//! first command after the next import.

use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use pwrs::prelude::*;

/// The notes kept for the next command to write.
static KEPT: Notes = Notes::new();

/// Installs the crate's notice sink. Every import runs it, and installing
/// the same sink again changes nothing.
pub(crate) fn route() {
    flynnel::notice::set_sink(Some(keep));
}

/// The crate's notice sink, and where the module keeps a note of its own.
pub(crate) fn keep(note: &str) {
    KEPT.keep(note);
}

/// Writes the kept notes on `out`'s verbose stream and returns the guard
/// that writes the ones kept after this, when it drops. Every command
/// calls it first in its `process`, and a command's job first in its
/// work, with the job's streams.
pub(crate) fn say<S: Streams>(out: &S) -> PsResult<Said<'_, S>> {
    KEPT.write(out)?;
    Ok(Said { out })
}

/// Writes the notes kept while its command ran, when it drops.
pub(crate) struct Said<'a, S: Streams> {
    out: &'a S,
}

impl<S: Streams> Drop for Said<'_, S> {
    fn drop(&mut self) {
        // A stopped pipeline or job takes no record and a panic is already
        // on its way to the engine, so the notes wait for the next command.
        if !KEPT.any() || self.out.stopping() || std::thread::panicking() {
            return;
        }
        if let Err(refused) = KEPT.write(self.out) {
            KEPT.keep(&format!(
                "a command could not write Flynnel's notes on its verbose stream: {refused}"
            ));
        }
    }
}

/// One kept note: where it falls in the order notes were raised, its
/// text, and the note kept before it.
struct Kept {
    raised: u64,
    note: String,
    older: *mut Kept,
}

/// Notes on a stack pushed by compare-exchange at its head and taken whole
/// by one swap, so keeping a note takes no lock and finding none kept is
/// one load.
struct Notes {
    newest: AtomicPtr<Kept>,
    raised: AtomicU64,
}

impl Notes {
    const fn new() -> Self {
        Self {
            newest: AtomicPtr::new(ptr::null_mut()),
            raised: AtomicU64::new(0),
        }
    }

    fn keep(&self, note: &str) {
        self.push(self.raised.fetch_add(1, Ordering::Relaxed), note.to_owned());
    }

    fn push(&self, raised: u64, note: String) {
        let kept = Box::into_raw(Box::new(Kept {
            raised,
            note,
            older: ptr::null_mut(),
        }));
        let mut newest = self.newest.load(Ordering::Relaxed);
        loop {
            // SAFETY: `kept` came from Box::into_raw above and no other
            // thread reaches it until the exchange publishes it.
            unsafe { (*kept).older = newest };
            match self.newest.compare_exchange_weak(
                newest,
                kept,
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(newer) => newest = newer,
            }
        }
    }

    fn any(&self) -> bool {
        !self.newest.load(Ordering::Relaxed).is_null()
    }

    /// Every kept note in the order raised, leaving none kept.
    fn take(&self) -> Vec<(u64, String)> {
        let mut next = self.newest.swap(ptr::null_mut(), Ordering::Acquire);
        let mut notes = Vec::new();
        while !next.is_null() {
            // SAFETY: every kept note came from Box::into_raw in `push`,
            // and the swap made this call the only holder of the chain.
            let Kept {
                raised,
                note,
                older,
            } = *unsafe { Box::from_raw(next) };
            notes.push((raised, note));
            next = older;
        }
        notes.sort_unstable_by_key(|&(raised, _)| raised);
        notes
    }

    /// Writes every kept note on `out`'s verbose stream in the order
    /// raised. With the stream off they are taken and written nowhere; a
    /// job's stream keeps every record for Receive-Job.
    fn write(&self, out: &impl Streams) -> PsResult<()> {
        if !self.any() {
            return Ok(());
        }
        let notes = self.take();
        self.write_each(notes, |note| {
            out.verbose_if(|| format!("Flynnel noted: {note}"))
        })
    }

    /// Writes `notes` in order with `write`. A note `write` refuses is
    /// kept again, with every note after it, and the refusal returned.
    fn write_each(
        &self,
        notes: Vec<(u64, String)>,
        mut write: impl FnMut(&str) -> PsResult<()>,
    ) -> PsResult<()> {
        let mut notes = notes.into_iter();
        while let Some((raised, note)) = notes.next() {
            if let Err(refused) = write(&note) {
                self.push(raised, note);
                notes.for_each(|(raised, note)| self.push(raised, note));
                return Err(refused);
            }
        }
        Ok(())
    }
}

impl Drop for Notes {
    fn drop(&mut self) {
        drop(self.take());
    }
}

#[cfg(test)]
mod tests {
    use super::{KEPT, Notes, keep, say};
    use core::cell::Cell;
    use core::sync::atomic::AtomicBool;
    use pwrs::prelude::*;
    use pwrs::sys::{PS_STREAM_VERBOSE, PsHandle};
    use pwrs::testing;

    fn texts(notes: Vec<(u64, String)>) -> Vec<String> {
        notes.into_iter().map(|(_, note)| note).collect()
    }

    #[test]
    fn notes_come_back_once_in_the_order_raised() {
        let notes = Notes::new();
        notes.keep("one");
        notes.keep("two");
        notes.keep("three");
        assert!(notes.any());
        assert_eq!(texts(notes.take()), ["one", "two", "three"]);
        assert!(!notes.any());
        assert!(notes.take().is_empty(), "a taken note came back");
    }

    #[test]
    fn every_note_kept_from_many_threads_is_taken_once() {
        let notes = Notes::new();
        std::thread::scope(|scope| {
            for thread in 0..8 {
                let notes = &notes;
                scope.spawn(move || {
                    for i in 0..500 {
                        notes.keep(&format!("{thread}:{i}"));
                    }
                });
            }
        });
        let taken = notes.take();
        assert_eq!(taken.len(), 4000);
        let raised: Vec<u64> = taken.iter().map(|&(raised, _)| raised).collect();
        assert_eq!(raised, (0..4000).collect::<Vec<u64>>());
        for thread in 0..8 {
            let own: Vec<usize> = taken
                .iter()
                .filter_map(|(_, note)| note.strip_prefix(&format!("{thread}:")))
                .map(|i| i.parse().expect("an index"))
                .collect();
            assert_eq!(own, (0..500).collect::<Vec<usize>>(), "thread {thread}");
        }
    }

    #[test]
    fn a_refused_note_is_kept_again_with_every_note_after_it() {
        let notes = Notes::new();
        notes.keep("a");
        notes.keep("b");
        notes.keep("c");
        let taken = notes.take();
        notes.keep("raised while writing");
        let mut written = Vec::new();
        let refused = notes.write_each(taken, |note| {
            if note == "b" {
                return Err(PsError::new(
                    ErrorCategory::WriteError,
                    "Refused",
                    "the stream refused",
                ));
            }
            written.push(note.to_owned());
            Ok(())
        });
        match refused {
            Ok(()) => panic!("a refusal was not returned"),
            Err(e) => assert_eq!(e.error_id, "Refused"),
        }
        assert_eq!(written, ["a"]);
        assert_eq!(texts(notes.take()), ["b", "c", "raised while writing"]);
    }

    /// The only test that touches the module's own store, so no other
    /// test takes these notes between the steps.
    #[test]
    fn a_command_writes_the_kept_notes_on_verbose_as_it_starts_and_returns() {
        let _host = testing::install();
        let stopping = AtomicBool::new(false);
        let scratch = Cell::new(Vec::new());
        let line = |note: &str| (PS_STREAM_VERBOSE, format!("Flynnel noted: {note}"));
        testing::take_streams();

        keep("before the command");
        {
            // SAFETY: the fake host is installed, and this thread stands in
            // for the pipeline thread for the token's one phase.
            let ps = unsafe { Pipeline::new(PsHandle::NULL, &stopping, &scratch) };
            let _said = say(&ps).expect("say");
            assert_eq!(testing::take_streams(), [line("before the command")]);
            keep("while the command ran");
            assert!(
                testing::take_streams().is_empty(),
                "a note was written before the command returned"
            );
        }
        assert_eq!(testing::take_streams(), [line("while the command ran")]);

        testing::set_stream_enabled(PS_STREAM_VERBOSE, false);
        keep("for a command without -Verbose");
        {
            // SAFETY: as above.
            let quiet = unsafe { Pipeline::new(PsHandle::NULL, &stopping, &scratch) };
            let _said = say(&quiet).expect("say");
        }
        assert!(testing::take_streams().is_empty());
        assert!(
            !KEPT.any(),
            "a command without -Verbose left its notes kept"
        );
        testing::set_stream_enabled(PS_STREAM_VERBOSE, true);

        {
            // SAFETY: as above.
            let ps = unsafe { Pipeline::new(PsHandle::NULL, &stopping, &scratch) };
            let _said = say(&ps).expect("say");
            keep("as the pipeline stopped");
            stopping.store(true, core::sync::atomic::Ordering::Relaxed);
        }
        assert!(
            testing::take_streams().is_empty(),
            "a stopped pipeline was written to"
        );
        stopping.store(false, core::sync::atomic::Ordering::Relaxed);
        {
            // SAFETY: as above.
            let ps = unsafe { Pipeline::new(PsHandle::NULL, &stopping, &scratch) };
            let _said = say(&ps).expect("say");
        }
        assert_eq!(testing::take_streams(), [line("as the pipeline stopped")]);
    }
}
