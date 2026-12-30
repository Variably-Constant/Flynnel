//! A stack that many threads push to and that one call takes whole.
//!
//! A push is a compare-exchange and a take is a swap, so neither waits.
//!
//! A push can read the head, be delayed while the stack is taken and that
//! entry freed, and then succeed because a new entry got the same address.
//! The link then leads to the new entry, which is right for the address and
//! wrong for a pointer, since it was made from the freed one. Entries
//! therefore expose their address, and a taker makes its pointer from the
//! address ([`linked`]).

// The notify ring uses `linked` alone, `verify_chain` the stack, and only
// the wgpu backend all of it.
#![cfg_attr(not(feature = "wgpu-reference"), allow(dead_code))]

use core::iter::FusedIterator;
use core::ptr;
use core::sync::atomic::{AtomicPtr, Ordering};

/// The entry at the address of `link`, or null for a null link. The entry's
/// maker has called `expose_provenance` on its pointer.
#[inline]
pub(crate) fn linked<E>(link: *mut E) -> *mut E {
    ptr::with_exposed_provenance_mut(link.addr())
}

struct Entry<T> {
    value: T,
    /// The entry pushed before this one. Only its address counts.
    older: *mut Entry<T>,
}

/// The stack. Each operation is `SeqCst`, so a thread that pushes and then
/// reads a flag, and one that sets the flag and then takes, cannot both miss
/// what the other did.
pub(crate) struct TakeAll<T> {
    newest: AtomicPtr<Entry<T>>,
}

// SAFETY: the stack owns its values and gives each one to one taker, so it
// moves values between threads and shares none.
unsafe impl<T: Send> Send for TakeAll<T> {}
// SAFETY: as for `Send`.
unsafe impl<T: Send> Sync for TakeAll<T> {}

impl<T> TakeAll<T> {
    pub(crate) const fn new() -> Self {
        Self { newest: AtomicPtr::new(ptr::null_mut()) }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.newest.load(Ordering::SeqCst).is_null()
    }

    pub(crate) fn push(&self, value: T) {
        let entry = Box::into_raw(Box::new(Entry { value, older: ptr::null_mut() }));
        entry.expose_provenance();
        let mut head = self.newest.load(Ordering::Relaxed);
        loop {
            // SAFETY: the entry is this call's until the exchange succeeds.
            unsafe { (*entry).older = head };
            match self.newest.compare_exchange_weak(
                head,
                entry,
                Ordering::SeqCst,
                Ordering::Relaxed,
            ) {
                Ok(_older) => return,
                Err(current) => head = current,
            }
        }
    }

    /// Everything on the stack, newest first, leaving it empty.
    pub(crate) fn take(&self) -> Taken<T> {
        Taken { next: self.newest.swap(ptr::null_mut(), Ordering::SeqCst) }
    }
}

impl<T> Default for TakeAll<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for TakeAll<T> {
    fn drop(&mut self) {
        drop(self.take());
    }
}

/// What one [`TakeAll::take`] took. Dropping it drops the values not yet
/// returned.
pub(crate) struct Taken<T> {
    next: *mut Entry<T>,
}

impl<T> Taken<T> {
    /// The same values, oldest first.
    pub(crate) fn oldest_first(mut self) -> Self {
        let mut turned: *mut Entry<T> = ptr::null_mut();
        while !self.next.is_null() {
            let entry = linked(self.next);
            // SAFETY: `take` made the whole chain this value's alone.
            self.next = unsafe { core::mem::replace(&mut (*entry).older, turned) };
            turned = entry;
        }
        self.next = turned;
        self
    }
}

impl<T> Iterator for Taken<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.next.is_null() {
            return None;
        }
        // SAFETY: each entry came from `Box::into_raw` in `push`, and `take`
        // made the chain this value's alone, so each box is made once.
        let Entry { value, older } = *unsafe { Box::from_raw(linked(self.next)) };
        self.next = older;
        Some(value)
    }
}

impl<T> FusedIterator for Taken<T> {}

impl<T> Drop for Taken<T> {
    fn drop(&mut self) {
        self.for_each(drop);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::thread;

    #[test]
    fn a_take_returns_everything_in_either_order() {
        let stack = TakeAll::new();
        assert!(stack.is_empty());
        for value in 0..5 {
            stack.push(value);
        }
        assert!(!stack.is_empty());
        assert_eq!(stack.take().collect::<Vec<_>>(), [4, 3, 2, 1, 0]);
        assert!(stack.is_empty());
        for value in 0..5 {
            stack.push(value);
        }
        assert_eq!(stack.take().oldest_first().collect::<Vec<_>>(), [0, 1, 2, 3, 4]);
        assert_eq!(stack.take().oldest_first().count(), 0);
    }

    #[test]
    fn values_that_nobody_takes_are_dropped_once() {
        let value = Arc::new(());
        let stack = TakeAll::new();
        for _ in 0..6 {
            stack.push(Arc::clone(&value));
        }
        let mut taken = stack.take().oldest_first();
        assert!(taken.next().is_some());
        for _ in 0..3 {
            stack.push(Arc::clone(&value));
        }
        assert_eq!(Arc::strong_count(&value), 1 + 5 + 3);
        drop(taken);
        assert_eq!(Arc::strong_count(&value), 1 + 3);
        drop(stack);
        assert_eq!(Arc::strong_count(&value), 1);
    }

    /// Entries are freed and their addresses used again while other threads
    /// push.
    #[test]
    fn pushes_and_takes_at_once_move_each_value_once() {
        const PUSHERS: usize = 3;
        const EACH: usize = if cfg!(miri) { 40 } else { 50_000 };
        let stack = Arc::new(TakeAll::new());
        let seen: Arc<Vec<AtomicUsize>> =
            Arc::new((0..PUSHERS * EACH).map(|_| AtomicUsize::new(0)).collect());
        let taken = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::new();
        for pusher in 0..PUSHERS {
            let stack = Arc::clone(&stack);
            threads.push(thread::spawn(move || {
                for value in 0..EACH {
                    stack.push(pusher * EACH + value);
                }
            }));
        }
        for _ in 0..2 {
            let (stack, seen, taken) = (Arc::clone(&stack), Arc::clone(&seen), Arc::clone(&taken));
            threads.push(thread::spawn(move || {
                while taken.load(Ordering::Acquire) < PUSHERS * EACH {
                    for value in stack.take() {
                        seen[value].fetch_add(1, Ordering::Relaxed);
                        taken.fetch_add(1, Ordering::AcqRel);
                    }
                    thread::yield_now();
                }
            }));
        }
        for thread in threads {
            thread.join().expect("a thread of the test");
        }
        assert!(seen.iter().all(|times| times.load(Ordering::Relaxed) == 1));
    }
}
