//! A slot one value goes into and comes out of, with no lock: the first
//! error of a dispatch's blocks, or one race arm's row.

use core::marker::PhantomData;
use core::sync::atomic::{AtomicPtr, Ordering};

/// Stores at most one value. The first put keeps its value and a later
/// one is dropped; a take empties the slot, and dropping the slot drops
/// the value it still contains.
pub(crate) struct OnceSlot<T> {
    value: AtomicPtr<T>,
    owns: PhantomData<T>,
}

// SAFETY: a value moves in through `put` on one thread and out through
// `take` or the slot's drop on another, and no method ever returns a
// reference to it, so sharing the slot needs only that the value can move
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

    /// Keep `value` unless the slot already has one, in which case
    /// `value` is dropped. Returns whether it was kept.
    pub(crate) fn put(&self, value: T) -> bool {
        let fresh = Box::into_raw(Box::new(value));
        match self.value.compare_exchange(
            core::ptr::null_mut(),
            fresh,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => true,
            Err(_held) => {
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
        // SAFETY: the swap took the pointer out of the slot, so this is
        // its only owner, and it came from Box::into_raw in `put`.
        Some(*unsafe { Box::from_raw(held) })
    }
}

impl<T> Drop for OnceSlot<T> {
    fn drop(&mut self) {
        drop(self.take());
    }
}

#[cfg(test)]
mod tests {
    use super::OnceSlot;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn the_first_put_wins_and_a_take_empties_the_slot() {
        let slot = OnceSlot::new();
        assert!(slot.put(1));
        assert!(!slot.put(2));
        assert_eq!(slot.take(), Some(1));
        assert_eq!(slot.take(), None);
        assert!(slot.put(3), "an emptied slot takes a value again");
    }

    #[test]
    fn of_many_threads_exactly_one_put_is_kept_and_none_is_lost_track_of() {
        struct Counted(Arc<AtomicUsize>);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let slot = OnceSlot::new();
        let kept = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    if slot.put(Counted(Arc::clone(&drops))) {
                        kept.fetch_add(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert_eq!(kept.load(Ordering::SeqCst), 1);
        assert_eq!(drops.load(Ordering::SeqCst), 7, "every losing value is dropped");
        drop(slot);
        assert_eq!(drops.load(Ordering::SeqCst), 8, "the slot drops the value it contained");
    }
}
