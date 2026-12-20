//! Cells set once and read without waiting.
//!
//! [`SetOnce`] holds a value any first caller may build: racing first
//! callers each build one, one compare-and-swap publishes it, and the
//! others drop theirs. A build must therefore be harmless to repeat, and
//! a costly one raced costs its time once per racer. [`ClaimOnce`] holds a
//! value only one caller may build, because building it has effects: the
//! caller that claims the build makes it, and a caller that finds the build
//! claimed is answered `None` at once and goes on without the value.
//!
//! A read of a published value is one acquire load. A static cell keeps its
//! value for the life of the process; a cell that is dropped drops its
//! value. [`FlagOnce`] and [`WordOnce`] keep a bool or a word in the atomic
//! itself, so a read touches no line but the cell's.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, Ordering};

/// [`FlagOnce`]'s word before any caller has found the flag.
const UNKNOWN: u8 = 0;
/// [`FlagOnce`]'s word for a flag found false.
const NO: u8 = 1;
/// [`FlagOnce`]'s word for a flag found true.
const YES: u8 = 2;

/// A flag found once: racing first callers each find it, the first to
/// store wins, and the others answer the winner's.
pub(crate) struct FlagOnce(AtomicU8);

impl FlagOnce {
    /// A flag not yet found.
    pub(crate) const fn new() -> Self {
        Self(AtomicU8::new(UNKNOWN))
    }

    /// The flag, once found.
    #[inline]
    pub(crate) fn get(&self) -> Option<bool> {
        match self.0.load(Ordering::Acquire) {
            NO => Some(false),
            YES => Some(true),
            _ => None,
        }
    }

    /// The flag, found by this call when no caller has found it.
    #[inline]
    pub(crate) fn get_or_find(&self, find: impl FnOnce() -> bool) -> bool {
        match self.get() {
            Some(flag) => flag,
            None => self.find_and_publish(find),
        }
    }

    #[cold]
    #[inline(never)]
    fn find_and_publish(&self, find: impl FnOnce() -> bool) -> bool {
        let found = if find() { YES } else { NO };
        match self
            .0
            .compare_exchange(UNKNOWN, found, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => found == YES,
            Err(first) => first == YES,
        }
    }
}

/// [`WordOnce`]'s word before any caller has found it; no caller stores it.
pub(crate) const UNSET: u64 = u64::MAX;

/// A word found once, kept in the atomic itself: racing first callers each
/// find it, the first to store wins, and the others answer the winner's.
/// A caller encodes its value as any word but [`UNSET`].
pub(crate) struct WordOnce(AtomicU64);

impl WordOnce {
    /// A word not yet found.
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(UNSET))
    }

    /// The word, once found.
    #[inline]
    pub(crate) fn get(&self) -> Option<u64> {
        match self.0.load(Ordering::Acquire) {
            UNSET => None,
            word => Some(word),
        }
    }

    /// The word, found by this call when no caller has found it. `find`
    /// must not answer [`UNSET`]; a debug build asserts it.
    #[inline]
    pub(crate) fn get_or_find(&self, find: impl FnOnce() -> u64) -> u64 {
        match self.get() {
            Some(word) => word,
            None => self.find_and_publish(find),
        }
    }

    #[cold]
    #[inline(never)]
    fn find_and_publish(&self, find: impl FnOnce() -> u64) -> u64 {
        let found = find();
        debug_assert_ne!(found, UNSET, "a WordOnce value is never UNSET");
        match self
            .0
            .compare_exchange(UNSET, found, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => found,
            Err(first) => first,
        }
    }
}

/// A value published once, by whichever first caller's compare-and-swap
/// wins.
pub(crate) struct SetOnce<T> {
    ptr: AtomicPtr<T>,
    _owns: PhantomData<T>,
}

// SAFETY: a published value is read through shared references from any
// thread, which needs `T: Sync`, and is built on one thread and dropped on
// whichever thread drops the cell, which needs `T: Send`.
unsafe impl<T: Send + Sync> Sync for SetOnce<T> {}

impl<T> SetOnce<T> {
    /// A cell with nothing published.
    pub(crate) const fn new() -> Self {
        Self {
            ptr: AtomicPtr::new(core::ptr::null_mut()),
            _owns: PhantomData,
        }
    }

    /// The published value, if there is one.
    #[inline]
    pub(crate) fn get(&self) -> Option<&T> {
        let published = self.ptr.load(Ordering::Acquire);
        // SAFETY: a non-null pointer came from `Box::into_raw` in `publish`
        // and is freed only by `drop`, which no shared reference outlives.
        unsafe { published.as_ref() }
    }

    /// The published value, built and published by this call when there is
    /// none. Racing first callers each build; one publishes, the others drop
    /// what they built and read the winner's.
    #[inline]
    pub(crate) fn get_or_build(&self, build: impl FnOnce() -> T) -> &T {
        match self.get() {
            Some(value) => value,
            None => self.build_and_publish(build),
        }
    }

    #[cold]
    #[inline(never)]
    fn build_and_publish(&self, build: impl FnOnce() -> T) -> &T {
        match self.publish(build()) {
            Ok(value) => value,
            Err((value, refused)) => {
                drop(refused);
                value
            }
        }
    }

    /// Publish `value` when nothing is published. `Err` hands `value` back
    /// when another value was published first.
    pub(crate) fn set(&self, value: T) -> Result<(), T> {
        match self.publish(value) {
            Ok(_) => Ok(()),
            Err((_, refused)) => Err(refused),
        }
    }

    /// The published value, taken out of the cell, or `None` when nothing
    /// was published.
    pub(crate) fn into_inner(mut self) -> Option<T> {
        self.take()
    }

    /// The published value, taken out and the cell left empty, or `None`
    /// when nothing was published.
    pub(crate) fn take(&mut self) -> Option<T> {
        let published = core::mem::replace(self.ptr.get_mut(), core::ptr::null_mut());
        if published.is_null() {
            return None;
        }
        // SAFETY: the pointer came from `Box::into_raw`, and `&mut self`
        // means no reference to it remains; the cell now holds null.
        Some(*unsafe { Box::from_raw(published) })
    }

    /// Publish `value` unless a value is published already: `Ok` with this
    /// value as published, or `Err` with the published value and `value`
    /// handed back.
    pub(crate) fn publish(&self, value: T) -> Result<&T, (&T, T)> {
        let fresh = Box::into_raw(Box::new(value));
        match self.ptr.compare_exchange(
            core::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            // SAFETY: the exchange published `fresh`, which stays until the
            // cell drops.
            Ok(_) => Ok(unsafe { &*fresh }),
            Err(winner) => {
                // SAFETY: the exchange failed, so `fresh` was never published
                // and this call alone holds it; `winner` is non-null and was
                // published as `fresh` would have been.
                let refused = *unsafe { Box::from_raw(fresh) };
                Err((unsafe { &*winner }, refused))
            }
        }
    }
}

impl<T> Drop for SetOnce<T> {
    fn drop(&mut self) {
        let published = *self.ptr.get_mut();
        if !published.is_null() {
            // SAFETY: the pointer came from `Box::into_raw` and `&mut self`
            // means no reference to it remains.
            drop(unsafe { Box::from_raw(published) });
        }
    }
}

/// No caller holds the build.
const OPEN: u8 = 0;
/// A caller holds the build, or has published the value.
const CLAIMED: u8 = 1;

/// A value built by the one caller that claims the build.
pub(crate) struct ClaimOnce<T> {
    claim: AtomicU8,
    value: SetOnce<T>,
}

impl<T> ClaimOnce<T> {
    /// A cell with nothing built and the build open.
    pub(crate) const fn new() -> Self {
        Self {
            claim: AtomicU8::new(OPEN),
            value: SetOnce::new(),
        }
    }

    /// The published value, if there is one.
    #[cfg(any(test, feature = "wgpu-reference"))]
    pub(crate) fn get(&self) -> Option<&T> {
        self.value.get()
    }

    /// The published value, or, when there is none, the value this call
    /// builds after claiming the build. `None` when another caller holds
    /// the build: that caller is not waited for. A build that panics opens
    /// the build again.
    #[inline]
    pub(crate) fn get_or_claim(&self, build: impl FnOnce() -> T) -> Option<&T> {
        match self.value.get() {
            Some(value) => Some(value),
            None => self.claim_and_build(build),
        }
    }

    #[cold]
    #[inline(never)]
    fn claim_and_build(&self, build: impl FnOnce() -> T) -> Option<&T> {
        if self
            .claim
            .compare_exchange(OPEN, CLAIMED, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            // Another caller holds the build, or published since this
            // call's first read.
            return self.value.get();
        }
        let reopen = Reopen(&self.claim);
        let built = build();
        core::mem::forget(reopen);
        match self.value.publish(built) {
            Ok(value) => Some(value),
            // Only the claimer publishes, so nothing is published first.
            Err((value, refused)) => {
                drop(refused);
                Some(value)
            }
        }
    }
}

/// Opens a claimed build again when dropped, which happens only when the
/// build unwinds.
struct Reopen<'a>(&'a AtomicU8);

impl Drop for Reopen<'_> {
    fn drop(&mut self) {
        self.0.store(OPEN, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    /// Counts its drops, so a test can see which builds were dropped.
    struct Counted {
        drops: Arc<AtomicUsize>,
        builder: usize,
    }

    impl Drop for Counted {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn spin_until(flag: &AtomicBool) {
        while !flag.load(Ordering::Acquire) {
            core::hint::spin_loop();
        }
    }

    #[test]
    fn a_cell_answers_the_first_value_it_publishes() {
        let cell = SetOnce::new();
        assert!(cell.get().is_none());
        assert_eq!(*cell.get_or_build(|| 7u32), 7);
        assert_eq!(*cell.get_or_build(|| 9u32), 7, "a published value stays");
        assert_eq!(cell.set(11), Err(11), "a set after publishing hands its value back");
        assert_eq!(cell.get().copied(), Some(7));
    }

    #[test]
    fn a_set_on_an_empty_cell_publishes() {
        let cell = SetOnce::new();
        assert_eq!(cell.set(3u32), Ok(()));
        assert_eq!(cell.get().copied(), Some(3));
    }

    #[test]
    fn racing_builders_publish_one_value_and_drop_the_rest() {
        let drops = Arc::new(AtomicUsize::new(0));
        let builds = AtomicUsize::new(0);
        let start = AtomicBool::new(false);
        let cell = SetOnce::new();
        let read: Vec<usize> = std::thread::scope(|s| {
            let racers: Vec<_> = (0..8)
                .map(|builder| {
                    let (cell, start, builds, drops) = (&cell, &start, &builds, &drops);
                    s.spawn(move || {
                        spin_until(start);
                        cell.get_or_build(|| {
                            builds.fetch_add(1, Ordering::SeqCst);
                            Counted {
                                drops: Arc::clone(drops),
                                builder,
                            }
                        })
                        .builder
                    })
                })
                .collect();
            start.store(true, Ordering::Release);
            racers
                .into_iter()
                .map(|racer| racer.join().expect("a racer panicked"))
                .collect()
        });
        assert!(read.iter().all(|&b| b == read[0]), "every caller reads the one published value");
        let built = builds.load(Ordering::SeqCst);
        assert!(built >= 1);
        assert_eq!(drops.load(Ordering::SeqCst), built - 1, "each losing build is dropped");
        drop(cell);
        assert_eq!(drops.load(Ordering::SeqCst), built, "dropping the cell drops its value");
    }

    #[test]
    fn a_caller_that_finds_the_build_claimed_goes_on_without_it() {
        let cell = ClaimOnce::new();
        let building = AtomicBool::new(false);
        let finish = AtomicBool::new(false);
        std::thread::scope(|s| {
            let builder = s.spawn(|| {
                cell.get_or_claim(|| {
                    building.store(true, Ordering::Release);
                    spin_until(&finish);
                    5u32
                })
                .copied()
            });
            spin_until(&building);
            assert_eq!(cell.get_or_claim(|| 6), None, "a claimed build is not waited for");
            finish.store(true, Ordering::Release);
            assert_eq!(builder.join().expect("the builder panicked"), Some(5));
        });
        assert_eq!(cell.get().copied(), Some(5));
        assert_eq!(cell.get_or_claim(|| 6).copied(), Some(5), "the published value stays");
    }

    #[test]
    fn a_flag_answers_what_its_first_finder_found() {
        let flag = FlagOnce::new();
        assert_eq!(flag.get(), None);
        assert!(!flag.get_or_find(|| false));
        assert!(!flag.get_or_find(|| true), "a found flag stays");
        assert_eq!(flag.get(), Some(false));
        let set = FlagOnce::new();
        assert!(set.get_or_find(|| true));
        assert_eq!(set.get(), Some(true));
    }

    #[test]
    fn racing_finders_of_a_word_all_answer_the_first_stored() {
        let word = WordOnce::new();
        let start = AtomicBool::new(false);
        let read: Vec<u64> = std::thread::scope(|s| {
            let racers: Vec<_> = (0..8u64)
                .map(|finder| {
                    let (word, start) = (&word, &start);
                    s.spawn(move || {
                        spin_until(start);
                        word.get_or_find(|| finder)
                    })
                })
                .collect();
            start.store(true, Ordering::Release);
            racers
                .into_iter()
                .map(|racer| racer.join().expect("a racer panicked"))
                .collect()
        });
        assert!(read.iter().all(|&w| w == read[0]), "every finder answers the stored word");
        assert_eq!(word.get(), Some(read[0]));
    }

    #[test]
    fn a_build_that_panics_opens_the_build_again() {
        let cell = ClaimOnce::<u32>::new();
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cell.get_or_claim(|| panic!("the build fails"))
        }));
        assert!(failed.is_err());
        assert!(cell.get().is_none());
        assert_eq!(cell.get_or_claim(|| 3).copied(), Some(3), "a later caller claims and builds");
    }
}
