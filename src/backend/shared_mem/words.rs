//! Copies to and from mapped memory that other threads and other processes
//! use at the same time, and the claims that keep two threads of this
//! process apart.
//!
//! A copy moves whole 8-byte words with relaxed atomic operations, so it is
//! well-defined when another thread writes the same bytes: the copy can then
//! have words from both. The sequence number or counter of each deque shows
//! whether a copy counts.

use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::khpd::LineItem;

/// A type that is made of whole 8-byte words.
///
/// # Safety
///
/// The size is a multiple of 8, there is no padding, and every bit pattern is
/// a value of the type.
pub(super) unsafe trait Words: Copy {}

// SAFETY: 56 bytes, no padding, any bit pattern.
unsafe impl Words for [u64; 7] {}
// SAFETY: two `u32` and eight bytes, no padding, any bit pattern.
unsafe impl Words for LineItem {}
// SAFETY: as for one item.
unsafe impl Words for [LineItem; 3] {}

/// Stores `value` at `to`.
///
/// # Safety
///
/// `to` points to a `T` in mapped memory that stays mapped during the call,
/// it is aligned to 8 bytes, and this process has no reference to those
/// bytes.
#[inline(always)]
pub(super) unsafe fn store_words<T: Words>(to: *mut T, value: &T) {
    let to = to.cast::<u64>();
    let from = core::ptr::from_ref(value).cast::<u64>();
    for i in 0..size_of::<T>() / 8 {
        // SAFETY: word `i` is inside both, `to` is aligned by the caller's
        // promise, and `Words` has no padding, so each word is initialized.
        unsafe { AtomicU64::from_ptr(to.add(i)).store(from.add(i).read_unaligned(), Ordering::Relaxed) };
    }
}

/// The value at `from`.
///
/// # Safety
///
/// As for [`store_words`].
#[inline(always)]
pub(super) unsafe fn load_words<T: Words>(from: *mut T) -> T {
    let from = from.cast::<u64>();
    let mut value = core::mem::MaybeUninit::<T>::uninit();
    let to = value.as_mut_ptr().cast::<u64>();
    for i in 0..size_of::<T>() / 8 {
        // SAFETY: word `i` is inside both, and `from` is aligned by the
        // caller's promise.
        unsafe { to.add(i).write_unaligned(AtomicU64::from_ptr(from.add(i)).load(Ordering::Relaxed)) };
    }
    // SAFETY: the loop wrote every word, and any bit pattern is a `T`.
    unsafe { value.assume_init() }
}

/// Something one thread of this process at a time may do. It has a cache
/// line of its own, so taking it does not disturb the mapped memory.
#[repr(align(64))]
pub(super) struct Claim(AtomicBool);

/// A held [`Claim`], given back when it drops.
pub(super) struct Claimed<'a>(&'a AtomicBool);

impl Claim {
    pub(super) const fn new() -> Self {
        Self(AtomicBool::new(false))
    }

    /// Takes the claim, or returns `None` at once while another thread has
    /// it.
    #[inline(always)]
    pub(super) fn take(&self) -> Option<Claimed<'_>> {
        // A `Claimed` gives the claim back when it drops, so one exists only
        // for the thread that got it.
        if self.0.swap(true, Ordering::Acquire) { None } else { Some(Claimed(&self.0)) }
    }
}

impl Drop for Claimed<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// The steps of a wait for a few instructions of another thread: a pause
/// each, and a yield at every 64th, in case that thread has no processor.
pub(super) struct Wait(u32);

impl Wait {
    pub(super) const fn new() -> Self {
        Self(0)
    }

    #[inline]
    pub(super) fn step(&mut self) {
        self.0 = self.0.wrapping_add(1);
        if self.0 & 63 == 0 {
            std::thread::yield_now();
        } else {
            core::hint::spin_loop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_copy_there_and_back_is_the_same_value() {
        let value: [u64; 7] = core::array::from_fn(|i| 0x0102_0304_0506_0708 * (i as u64 + 1));
        let mut memory = [0u64; 7];
        // SAFETY: a local array of the same type that nothing else uses.
        let back = unsafe {
            store_words(&raw mut memory, &value);
            load_words(&raw mut memory)
        };
        assert_eq!(back, value);
        assert_eq!(memory, value);
    }

    #[test]
    fn a_claim_has_one_holder_until_it_is_given_back() {
        let claim = Claim::new();
        let held = claim.take();
        assert!(held.is_some());
        assert!(claim.take().is_none(), "a second caller does not get it");
        assert!(claim.take().is_none(), "a refused caller gives nothing back");
        drop(held);
        assert!(claim.take().is_some(), "it is free again");
    }
}
