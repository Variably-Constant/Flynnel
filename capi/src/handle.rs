//! The handle table: a 64-bit handle names one live object through a slot
//! in its low half and the slot's generation in its high half, so a handle
//! to a destroyed object, or a made-up one, is refused rather than
//! followed, and zero is never issued. No lock is taken.
//!
//! Slots are in segments, each twice the one before and allocated the
//! first time an insert gets to it, so the table grows with the objects it
//! names and has no ceiling short of a `u32` of slots. A call clones its
//! object's `Arc` out under a hazard, so a destroy on another thread never
//! frees an object a call is running on: the object is freed when the
//! last clone is dropped, at the end of the last call using it.

use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};
use std::sync::Arc;

use flynnel::sched::hazard::{HazardDomain, HazardGuard};

/// A handle: zero is never issued.
#[allow(non_camel_case_types)]
pub type flynnel_handle = u64;

/// The handle no object has.
pub const FLYNNEL_HANDLE_NONE: flynnel_handle = 0;

/// Slots in the first segment; segment `k` has `FIRST << k`.
const FIRST: usize = 16;
/// Segments enough for every index a `u32` addresses: the last index's
/// segment is `ilog2(u32::MAX / FIRST + 1)`, which is 28.
const SEGMENTS: usize = 29;
/// Calls cloning an object out at once.
const READERS: usize = 64;
/// Destroyed objects awaiting a sweep.
const RETIRED: usize = 64;

struct Slot<T> {
    /// The object and the generation it went in under, or null.
    value: AtomicPtr<(u32, Arc<T>)>,
    generation: AtomicU32,
    next_free: AtomicU32,
}

impl<T> Slot<T> {
    fn empty() -> Self {
        Self {
            value: AtomicPtr::new(core::ptr::null_mut()),
            generation: AtomicU32::new(0),
            next_free: AtomicU32::new(0),
        }
    }
}

/// Why [`HandleTable::remove`] removed nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NotRemoved {
    /// The handle is zero, or names a slot no insert has gotten to.
    NeverIssued,
    /// The slot is empty or names a later object: the handle's object was
    /// removed before this call.
    AlreadyRemoved,
    /// Another removal of the same object finished between this call's
    /// read of the slot and its exchange.
    RemovedMeanwhile,
}

/// Objects of type `T` under handles, an `Arc<T>` cloned out on every
/// read.
pub(crate) struct HandleTable<T> {
    segments: [AtomicPtr<Slot<T>>; SEGMENTS],
    /// Slots used at least once.
    high_water: AtomicU32,
    /// The free list's head: a tag in the high half that every change
    /// moves, and a slot's index plus one in the low half, zero when
    /// empty.
    free: AtomicU64,
    domain: HazardDomain<(u32, Arc<T>), READERS, RETIRED>,
}

/// The segment and offset of slot `index`.
fn locate(index: u32) -> (usize, usize) {
    let index = index as usize;
    let segment = (index / FIRST + 1).ilog2() as usize;
    (segment, index - FIRST * ((1 << segment) - 1))
}

/// A handle's slot and generation, or `None` for zero.
fn decode(handle: flynnel_handle) -> Option<(u32, u32)> {
    let index = (handle as u32).checked_sub(1)?;
    Some((index, (handle >> 32) as u32))
}

impl<T> HandleTable<T> {
    /// An empty table.
    pub(crate) const fn new() -> Self {
        Self {
            segments: [const { AtomicPtr::new(core::ptr::null_mut()) }; SEGMENTS],
            high_water: AtomicU32::new(0),
            free: AtomicU64::new(0),
            domain: HazardDomain::new(),
        }
    }

    /// Slot `index`, or `None` when its segment was never allocated.
    fn slot(&self, index: u32) -> Option<&Slot<T>> {
        let (segment, offset) = locate(index);
        let base = self.segments.get(segment)?.load(Ordering::Acquire);
        if base.is_null() {
            return None;
        }
        // SAFETY: a published segment has FIRST << segment slots and is
        // never freed while the table lives, and `locate` puts `offset`
        // inside it.
        Some(unsafe { &*base.add(offset) })
    }

    /// Slot `index`, allocating its segment if no insert has gotten to it.
    fn slot_or_grow(&self, index: u32) -> &Slot<T> {
        let (segment, offset) = locate(index);
        let source = &self.segments[segment];
        let mut base = source.load(Ordering::Acquire);
        if base.is_null() {
            let len = FIRST << segment;
            let fresh: Box<[Slot<T>]> = (0..len).map(|_| Slot::empty()).collect();
            let fresh = Box::into_raw(fresh) as *mut Slot<T>;
            base = match source.compare_exchange(
                core::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => fresh,
                Err(installed) => {
                    // SAFETY: never published, so this is its only owner.
                    drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(fresh, len)) });
                    installed
                }
            };
        }
        // SAFETY: as in `slot`.
        unsafe { &*base.add(offset) }
    }

    fn pop_free(&self) -> Option<u32> {
        let mut head = self.free.load(Ordering::Acquire);
        loop {
            let top = head as u32;
            if top == 0 {
                return None;
            }
            let index = top - 1;
            let next = self.slot(index)?.next_free.load(Ordering::Relaxed);
            let moved = ((head >> 32).wrapping_add(1) << 32) | u64::from(next);
            match self.free.compare_exchange_weak(head, moved, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(index),
                Err(seen) => head = seen,
            }
        }
    }

    fn push_free(&self, index: u32, slot: &Slot<T>) {
        let mut head = self.free.load(Ordering::Acquire);
        loop {
            slot.next_free.store(head as u32, Ordering::Relaxed);
            let moved = ((head >> 32).wrapping_add(1) << 32) | u64::from(index + 1);
            match self.free.compare_exchange_weak(head, moved, Ordering::Release, Ordering::Acquire) {
                Ok(_) => return,
                Err(seen) => head = seen,
            }
        }
    }

    /// Puts `object` in the table and returns the handle that names it,
    /// which is never zero.
    pub(crate) fn insert(&self, object: Arc<T>) -> flynnel_handle {
        let index = match self.pop_free() {
            Some(index) => index,
            None => self.high_water.fetch_add(1, Ordering::AcqRel),
        };
        let slot = self.slot_or_grow(index);
        let generation = slot.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        // The slot came off the free list or past the high-water mark, so
        // it is empty.
        slot.value
            .store(Box::into_raw(Box::new((generation, object))), Ordering::Release);
        (u64::from(generation) << 32) | (u64::from(index) + 1)
    }

    /// The object `handle` names, as a clone of its `Arc`, or `None` when
    /// the handle names nothing in the table now.
    pub(crate) fn get(&self, handle: flynnel_handle) -> Option<Arc<T>> {
        let (index, generation) = decode(handle)?;
        let slot = self.slot(index)?;
        let guard = self.protect(slot);
        let found = match guard.get() {
            Some((held, object)) if *held == generation => Some(Arc::clone(object)),
            _ => None,
        };
        guard.release_from(&slot.value);
        found
    }

    /// What `slot` holds, protected until the guard drops.
    fn protect<'table>(
        &'table self,
        slot: &'table Slot<T>,
    ) -> HazardGuard<'table, (u32, Arc<T>), READERS, RETIRED> {
        // SAFETY: a slot holds null or a box, and `remove` retires in this
        // domain what it takes out of one. The guard borrows the table, so
        // none is left when the table drops and frees the other boxes.
        unsafe { self.domain.protect_any(&slot.value) }
    }

    /// Takes the object `handle` names out of the table. An object a call
    /// is still running on is freed when that call drops its clone.
    pub(crate) fn remove(&self, handle: flynnel_handle) -> Result<(), NotRemoved> {
        let Some((index, generation)) = decode(handle) else {
            return Err(NotRemoved::NeverIssued);
        };
        let Some(slot) = self.slot(index) else {
            return Err(NotRemoved::NeverIssued);
        };
        let guard = self.protect(slot);
        let Some(held) = guard.get().filter(|held| held.0 == generation) else {
            guard.release_from(&slot.value);
            return Err(NotRemoved::AlreadyRemoved);
        };
        let expected = held as *const (u32, Arc<T>) as *mut (u32, Arc<T>);
        // The guard stays held across the exchange so `expected` cannot
        // be freed and its address taken by a later insert in this slot.
        // SeqCst because this unlink is one of the four operations in the
        // hazard domain's Dekker pair; see HazardDomain::retire.
        let exchanged =
            slot.value
                .compare_exchange(expected, core::ptr::null_mut(), Ordering::SeqCst, Ordering::Acquire);
        guard.release_from(&slot.value);
        match exchanged {
            Ok(removed) => {
                // SAFETY: the exchange removed it from the only source a
                // read looks at, and it is retired once.
                unsafe { self.domain.retire(removed) };
                self.push_free(index, slot);
                Ok(())
            }
            Err(now_in_slot) => {
                debug_assert_ne!(now_in_slot, expected, "a failed exchange read another value");
                Err(NotRemoved::RemovedMeanwhile)
            }
        }
    }

    /// How many objects the table names now.
    pub(crate) fn live(&self) -> usize {
        let used = self.high_water.load(Ordering::Acquire);
        (0..used)
            .filter_map(|index| self.slot(index))
            .filter(|slot| !slot.value.load(Ordering::Acquire).is_null())
            .count()
    }
}

impl<T> Drop for HandleTable<T> {
    fn drop(&mut self) {
        for (segment, source) in self.segments.iter_mut().enumerate() {
            let base = *source.get_mut();
            if base.is_null() {
                continue;
            }
            let len = FIRST << segment;
            // SAFETY: the table is being dropped, so no read or removal is
            // in flight, and the segment and every object still in it are
            // owned by the table alone.
            let slots = unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(base, len)) };
            for slot in slots.iter() {
                let value = slot.value.load(Ordering::Acquire);
                if !value.is_null() {
                    // SAFETY: as above; it came from Box::into_raw.
                    drop(unsafe { Box::from_raw(value) });
                }
            }
        }
        self.domain.sweep();
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::{FIRST, HandleTable, NotRemoved, SEGMENTS, locate};

    #[test]
    fn segments_tile_the_index_space_without_a_gap() {
        assert_eq!(locate(0), (0, 0));
        assert_eq!(locate(15), (0, 15));
        assert_eq!(locate(16), (1, 0));
        assert_eq!(locate(47), (1, 31));
        assert_eq!(locate(48), (2, 0));
        let (segment, offset) = locate(u32::MAX);
        assert!(segment < SEGMENTS);
        assert!(offset < FIRST << segment);
    }

    #[test]
    fn a_handle_reads_its_object_until_it_is_removed() {
        let table = HandleTable::new();
        let a = table.insert(Arc::new(7u64));
        let b = table.insert(Arc::new(9u64));
        assert_ne!(a, 0);
        assert_eq!(table.get(a).as_deref(), Some(&7));
        assert_eq!(table.get(b).as_deref(), Some(&9));
        assert_eq!(table.remove(a), Ok(()));
        assert!(table.get(a).is_none());
        assert_eq!(table.remove(a), Err(NotRemoved::AlreadyRemoved));
        assert_eq!(table.remove(0), Err(NotRemoved::NeverIssued));
        assert!(table.get(0).is_none(), "zero names nothing");
        assert_eq!(table.live(), 1);
    }

    #[test]
    fn a_reused_slot_refuses_the_handle_it_named_before() {
        let table = HandleTable::new();
        let first = table.insert(Arc::new(1u32));
        assert_eq!(table.remove(first), Ok(()));
        let second = table.insert(Arc::new(2u32));
        assert!(table.get(first).is_none());
        assert_eq!(table.remove(first), Err(NotRemoved::AlreadyRemoved));
        assert_eq!(table.get(second).as_deref(), Some(&2));
        assert_eq!(first as u32, second as u32, "the freed slot is the one reused");
    }

    #[test]
    fn a_clone_taken_before_a_removal_outlives_it() {
        let table = HandleTable::new();
        let handle = table.insert(Arc::new(String::from("still here")));
        let clone = table.get(handle).expect("the handle names its object");
        assert_eq!(table.remove(handle), Ok(()));
        assert_eq!(clone.as_str(), "still here");
    }

    #[test]
    fn the_table_grows_past_its_first_segment_and_names_every_object() {
        let table = HandleTable::new();
        let handles: Vec<u64> = (0..200u32).map(|i| table.insert(Arc::new(i))).collect();
        for (i, h) in handles.iter().enumerate() {
            assert_eq!(table.get(*h).as_deref(), Some(&(i as u32)));
        }
        std::thread::scope(|scope| {
            for chunk in handles.chunks(50) {
                let table = &table;
                scope.spawn(move || {
                    for h in chunk {
                        assert!(table.get(*h).is_some());
                        assert_eq!(table.remove(*h), Ok(()));
                    }
                });
            }
        });
        assert!(handles.iter().all(|h| table.get(*h).is_none()));
        assert_eq!(table.live(), 0);
    }
}
