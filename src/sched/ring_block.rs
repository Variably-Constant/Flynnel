//! One zeroed allocation that the deque rings of an arena are carved
//! from.
//!
//! A pool has two rings for each of four tiers of every worker and
//! external slot, and a process pushes to few of them. A block of this
//! size comes from the operating system as untouched zero pages, so a
//! pool's start faults none of it in and a page faults in on the thread
//! that first pushes to a ring on it. All-zero bytes are a valid empty
//! ring for both deques.

use core::ptr::NonNull;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Alignment of every ring carved out: one cache line.
const RING_ALIGN: usize = 64;

/// Bytes a ring of `count` items of `T` takes from a block.
pub(crate) const fn ring_bytes<T>(count: usize) -> usize {
    (count * size_of::<T>()).next_multiple_of(RING_ALIGN)
}

/// The slots a requested capacity rounds up to: a power of two, at least
/// two.
pub(crate) const fn ring_slots(capacity: usize) -> usize {
    let at_least_two = if capacity > 2 { capacity } else { 2 };
    at_least_two.next_power_of_two()
}

/// A zeroed allocation rings are carved from, freed when the last ring
/// holding it drops.
pub(crate) struct RingBlock {
    allocation: NonNull<u8>,
    layout: Layout,
    /// The allocation's first cache line.
    start: NonNull<u8>,
    bytes: usize,
    taken: AtomicUsize,
}

// SAFETY: the block owns its allocation, and each ring it hands out is
// disjoint from the others, so sharing the block shares nothing but the
// `taken` atomic.
unsafe impl Send for RingBlock {}
// SAFETY: as above.
unsafe impl Sync for RingBlock {}

impl RingBlock {
    /// A block of `bytes` zeroed bytes aligned to a cache line.
    pub(crate) fn new(bytes: usize) -> Arc<Self> {
        // The allocators take their zero-page path only at their own
        // alignment, so the cache line is reached by offset.
        let layout = match Layout::from_size_align(bytes + RING_ALIGN, 16) {
            Ok(layout) => layout,
            Err(error) => panic!("a ring block of {bytes} bytes has no layout: {error}"),
        };
        // SAFETY: the layout's size is at least RING_ALIGN, so non-zero.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(allocation) = NonNull::new(raw) else {
            handle_alloc_error(layout);
        };
        let lead = raw.align_offset(RING_ALIGN);
        // SAFETY: the lead is under RING_ALIGN, which the allocation
        // carries past `bytes`, so the offset stays inside it.
        let start = unsafe { allocation.add(lead) };
        Arc::new(Self { allocation, layout, start, bytes, taken: AtomicUsize::new(0) })
    }

    /// Carves a ring of `count` items of `T`, zeroed and aligned to a
    /// cache line, that no other carve overlaps.
    pub(crate) fn carve<T>(&self, count: usize) -> NonNull<T> {
        assert!(align_of::<T>() <= RING_ALIGN, "a ring item aligns past a cache line");
        let bytes = ring_bytes::<T>(count);
        let offset = self.taken.fetch_add(bytes, Ordering::Relaxed);
        assert!(offset + bytes <= self.bytes, "a ring block was sized short of its rings");
        // SAFETY: the check above keeps the ring inside the block, and
        // `taken` hands each offset out once.
        unsafe { self.start.add(offset).cast() }
    }
}

impl Drop for RingBlock {
    fn drop(&mut self) {
        // SAFETY: `allocation` came from `alloc_zeroed` with this layout.
        unsafe { dealloc(self.allocation.as_ptr(), self.layout) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings_come_zeroed_aligned_and_disjoint() {
        let block = RingBlock::new(ring_bytes::<u64>(32) + ring_bytes::<u8>(100));
        let first = block.carve::<u64>(32);
        let second = block.carve::<u8>(100);
        assert_eq!(first.as_ptr() as usize % RING_ALIGN, 0);
        assert_eq!(second.as_ptr() as usize % RING_ALIGN, 0);
        assert!(first.as_ptr() as usize + ring_bytes::<u64>(32) <= second.as_ptr() as usize);
        // SAFETY: each ring is `count` items long and the block is alive.
        let (first, second) = unsafe {
            (
                core::slice::from_raw_parts(first.as_ptr(), 32),
                core::slice::from_raw_parts(second.as_ptr(), 100),
            )
        };
        assert!(first.iter().all(|item| *item == 0) && second.iter().all(|item| *item == 0));
    }

    #[test]
    #[should_panic(expected = "sized short")]
    fn a_carve_past_the_block_is_refused() {
        let block = RingBlock::new(ring_bytes::<u64>(8));
        block.carve::<u64>(8);
        block.carve::<u64>(1);
    }
}
