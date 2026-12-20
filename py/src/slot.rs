//! A slot one value goes into and comes out of, with no lock: the first
//! error of a dispatch's blocks.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, Ordering};

/// Holds at most one value. The first put keeps its value and a later one
/// is dropped; a take empties the slot, and dropping the slot drops what it
/// still holds.
pub(crate) struct OnceSlot<T> {
    value: AtomicPtr<T>,
    owns: PhantomData<T>,
}

// SAFETY: a value moves in through `put` on one thread and out through
// `take` or the slot's drop on another, and no reference to it is ever
// handed out, so sharing the slot needs only that the value can move
// between threads.
unsafe impl<T: Send> Sync for OnceSlot<T> {}

impl<T> OnceSlot<T> {
    /// An empty slot.
    pub(crate) const fn new() -> Self {
        Self {
            value: AtomicPtr::new(core::ptr::null_mut()),
            owns: PhantomData,
        }
    }

    /// Keeps `value` unless the slot already holds one, in which case
    /// `value` is dropped. Answers whether it was kept.
    pub(crate) fn put(&self, value: T) -> bool {
        let fresh = Box::into_raw(Box::new(value));
        match self.value.compare_exchange(
            core::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => true,
            Err(current) => {
                debug_assert!(!current.is_null(), "a failed exchange found a value");
                // SAFETY: the exchange failed, so `fresh` was never
                // published and this is its only owner.
                drop(unsafe { Box::from_raw(fresh) });
                false
            }
        }
    }

    /// The value, leaving the slot empty.
    pub(crate) fn take(&self) -> Option<T> {
        let held = self.value.swap(core::ptr::null_mut(), Ordering::AcqRel);
        if held.is_null() {
            return None;
        }
        // SAFETY: the swap took the pointer out of the slot, so this is its
        // only owner, and it came from Box::into_raw in `put`.
        Some(*unsafe { Box::from_raw(held) })
    }
}

impl<T> Drop for OnceSlot<T> {
    fn drop(&mut self) {
        drop(self.take());
    }
}
