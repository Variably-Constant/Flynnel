//! Handles a native caller passes back by value, each naming one value
//! while that value is in the table, with no lock.
//!
//! A handle is a slot and the generation the slot had when the value
//! went in, so a handle to a removed value is refused, and a read with it
//! never returns the value that took its slot next. Slots are in
//! segments, each twice the one before and allocated the first time an
//! insert gets to it, so the table grows with the values it stores at
//! once and has no ceiling short of a `u32` of slots. A read copies the
//! value out under a hazard, so a removal never frees a value a read is
//! copying.

use core::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering};

use flynnel::sched::hazard::{HazardDomain, HazardGuard};

/// Slots in the first segment; segment `k` has `FIRST << k`.
const FIRST: usize = 16;
/// Segments enough for every index a `u32` addresses: the last index's
/// segment is `ilog2(u32::MAX / FIRST + 1)`, which is 28.
const SEGMENTS: usize = 29;
/// Reads copying a value out at once.
const READERS: usize = 64;
/// Removed values awaiting a sweep.
const RETIRED: usize = 64;

struct Slot<T> {
    /// The value and the generation it went in under, or null.
    value: AtomicPtr<(u32, T)>,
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

/// Values of type `T` under handles, a `T` copied out on every read.
pub(crate) struct HandleTable<T> {
    segments: [AtomicPtr<Slot<T>>; SEGMENTS],
    /// Slots used at least once.
    high_water: AtomicU32,
    /// The free list's head: a tag in the high half that every change
    /// moves, and a slot's index plus one in the low half, zero when
    /// empty.
    free: AtomicU64,
    /// The table is `Send` and `Sync` only when this is, so only for a `T`
    /// that is both.
    domain: HazardDomain<(u32, T), READERS, RETIRED>,
}

/// The segment and offset of slot `index`.
fn locate(index: u32) -> (usize, usize) {
    let index = index as usize;
    let segment = (index / FIRST + 1).ilog2() as usize;
    (segment, index - FIRST * ((1 << segment) - 1))
}

impl<T: Copy> HandleTable<T> {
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

    /// Put `value` in the table and return the handle that names it,
    /// which is never zero.
    pub(crate) fn insert(&self, value: T) -> u64 {
        let index = self
            .pop_free()
            .unwrap_or_else(|| self.high_water.fetch_add(1, Ordering::AcqRel));
        let slot = self.slot_or_grow(index);
        let generation = slot.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        // The slot came off the free list or past the high-water mark, so
        // it is empty.
        slot.value
            .store(Box::into_raw(Box::new((generation, value))), Ordering::Release);
        (u64::from(generation) << 32) | (u64::from(index) + 1)
    }

    /// The value `handle` names, copied out, or `None` when it names
    /// nothing in the table now.
    pub(crate) fn get(&self, handle: u64) -> Option<T> {
        let (index, generation) = decode(handle)?;
        let slot = self.slot(index)?;
        let guard = self.protect(slot);
        let found = match guard.get() {
            Some(&(held, value)) if held == generation => Some(value),
            _ => None,
        };
        guard.release_from(&slot.value);
        found
    }

    /// What `slot` holds, protected until the guard drops.
    fn protect<'table>(
        &'table self,
        slot: &'table Slot<T>,
    ) -> HazardGuard<'table, (u32, T), READERS, RETIRED> {
        // SAFETY: a slot holds null or a box, and `remove` retires in this
        // domain what it takes out of one. The guard borrows the table, so
        // none is left when the table drops and frees the other boxes.
        unsafe { self.domain.protect_any(&slot.value) }
    }

    /// Take the value `handle` names out of the table. Returns whether
    /// it was there.
    pub(crate) fn remove(&self, handle: u64) -> bool {
        let Some((index, generation)) = decode(handle) else {
            return false;
        };
        let Some(slot) = self.slot(index) else {
            return false;
        };
        let guard = self.protect(slot);
        let Some(held) = guard.get().filter(|held| held.0 == generation) else {
            guard.release_from(&slot.value);
            return false;
        };
        let expected = held as *const (u32, T) as *mut (u32, T);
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
                true
            }
            Err(_moved_on) => false,
        }
    }
}

/// A handle's slot and generation, or `None` for zero.
fn decode(handle: u64) -> Option<(u32, u32)> {
    let index = (handle as u32).checked_sub(1)?;
    Some((index, (handle >> 32) as u32))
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
            // in flight, and the segment and every value still in it are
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
    use super::{HandleTable, locate};

    #[test]
    fn segments_tile_the_index_space_without_a_gap() {
        assert_eq!(locate(0), (0, 0));
        assert_eq!(locate(15), (0, 15));
        assert_eq!(locate(16), (1, 0));
        assert_eq!(locate(47), (1, 31));
        assert_eq!(locate(48), (2, 0));
        let (segment, offset) = locate(u32::MAX);
        assert!(segment < super::SEGMENTS);
        assert!(offset < super::FIRST << segment);
    }

    #[test]
    fn a_handle_reads_its_value_until_it_is_removed() {
        let table = HandleTable::new();
        let a = table.insert(7u64);
        let b = table.insert(9u64);
        assert_ne!(a, 0);
        assert_eq!(table.get(a), Some(7));
        assert_eq!(table.get(b), Some(9));
        assert!(table.remove(a));
        assert_eq!(table.get(a), None);
        assert!(!table.remove(a), "a second removal finds nothing");
        assert_eq!(table.get(0), None, "zero names nothing");
    }

    #[test]
    fn a_reused_slot_refuses_the_handle_it_held_before() {
        let table = HandleTable::new();
        let first = table.insert(1u32);
        assert!(table.remove(first));
        let second = table.insert(2u32);
        assert_eq!(table.get(first), None);
        assert_eq!(table.get(second), Some(2));
        assert_eq!(first as u32, second as u32, "the freed slot is the one reused");
    }

    #[test]
    fn the_table_grows_past_its_first_segment_and_keeps_every_value() {
        let table = HandleTable::new();
        let handles: Vec<u64> = (0..200u32).map(|i| table.insert(i)).collect();
        for (i, h) in handles.iter().enumerate() {
            assert_eq!(table.get(*h), Some(i as u32));
        }
        std::thread::scope(|scope| {
            for chunk in handles.chunks(50) {
                let table = &table;
                scope.spawn(move || {
                    for h in chunk {
                        assert!(table.get(*h).is_some());
                        assert!(table.remove(*h));
                    }
                });
            }
        });
        assert!(handles.iter().all(|h| table.get(*h).is_none()));
    }
}
