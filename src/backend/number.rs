//! Slices of numbers as bytes: [`as_bytes`] and [`as_bytes_mut`] for the
//! functions that take bytes, and the conversions behind the backends'
//! typed copies, whose memory is little-endian.

#[cfg(any(feature = "wasm-reference", feature = "wgpu-reference"))]
use std::borrow::Cow;

mod sealed {
    /// Every bit pattern is a value and no byte is padding, so a slice and
    /// its bytes can stand for each other.
    ///
    /// Generic code outside the crate can call these methods on a
    /// [`Number`](super::Number), so their names begin with `wasm_` and do
    /// not collide with a method of the caller's own trait.
    pub trait Plain: Copy + std::fmt::Display + Send + Sync + 'static {
        /// The number as an integer, or `None` for one with a fraction, for
        /// NaN and for the infinities. A float past the range of `i128`
        /// gives the end of that range.
        #[cfg(feature = "wasm-reference")]
        fn wasm_whole(self) -> Option<i128>;
        /// The nearest `f32`.
        #[cfg(feature = "wasm-reference")]
        fn wasm_single(self) -> f32;
        /// The nearest `f64`.
        #[cfg(feature = "wasm-reference")]
        fn wasm_double(self) -> f64;
    }
}

/// A number type whose slices a backend copies to and from memory of its
/// own: the integers of 8 to 64 bits, `f32` and `f64`.
pub trait Number: sealed::Plain {}

macro_rules! numbers {
    ($($number:ty),+; $whole:expr) => {$(
        impl sealed::Plain for $number {
            #[cfg(feature = "wasm-reference")]
            fn wasm_whole(self) -> Option<i128> {
                $whole(self)
            }

            #[cfg(feature = "wasm-reference")]
            fn wasm_single(self) -> f32 {
                self as f32
            }

            #[cfg(feature = "wasm-reference")]
            fn wasm_double(self) -> f64 {
                self as f64
            }
        }

        impl Number for $number {}
    )+};
}

numbers!(u8, i8, u16, i16, u32, i32, u64, i64; |integer| Some(i128::from(integer)));
numbers!(f32; |float: f32| (float.fract() == 0.0).then_some(float as i128));
numbers!(f64; |float: f64| (float.fract() == 0.0).then_some(float as i128));

/// The bytes of `numbers`, in the order this computer stores them, for a
/// function that takes bytes.
///
/// # Example
///
/// ```
/// use flynnel::backend::{as_bytes, as_bytes_mut};
///
/// let sent = [1.5_f32, 2.5];
/// let mut received = [0.0_f32; 2];
/// as_bytes_mut(&mut received).copy_from_slice(as_bytes(&sent));
/// assert_eq!(received, sent);
/// ```
pub fn as_bytes<T: Number>(numbers: &[T]) -> &[u8] {
    // SAFETY: a `Number` has no padding, so every byte of the slice is
    // initialized, and a byte needs no alignment.
    unsafe { std::slice::from_raw_parts(numbers.as_ptr().cast::<u8>(), size_of_val(numbers)) }
}

/// The bytes of `numbers`, in the order this computer stores them, for a
/// function that writes bytes. [`as_bytes`] has an example.
pub fn as_bytes_mut<T: Number>(numbers: &mut [T]) -> &mut [u8] {
    // SAFETY: every bit pattern is a `Number`, so whatever is written is a
    // valid number, and a byte needs no alignment.
    unsafe {
        std::slice::from_raw_parts_mut(numbers.as_mut_ptr().cast::<u8>(), size_of_val(numbers))
    }
}

/// The bytes of `numbers`, little-endian: the slice's own on a
/// little-endian computer, a copy on any other.
#[cfg(any(feature = "wasm-reference", feature = "wgpu-reference"))]
pub(crate) fn bytes_of<T: Number>(numbers: &[T]) -> Cow<'_, [u8]> {
    let bytes = as_bytes(numbers);
    if cfg!(target_endian = "little") {
        return Cow::Borrowed(bytes);
    }
    let mut swapped = bytes.to_vec();
    swap_each(size_of::<T>(), &mut swapped);
    Cow::Owned(swapped)
}

/// Fill `numbers` with the little-endian bytes `read` writes.
#[cfg(any(feature = "wasm-reference", feature = "wgpu-reference"))]
pub(crate) fn fill<T: Number, E>(
    numbers: &mut [T],
    read: impl FnOnce(&mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    let bytes = as_bytes_mut(numbers);
    read(bytes)?;
    if cfg!(target_endian = "big") {
        swap_each(size_of::<T>(), bytes);
    }
    Ok(())
}

/// Reverse the bytes of each number of `size` bytes in `bytes`.
#[cfg(any(feature = "wasm-reference", feature = "wgpu-reference"))]
fn swap_each(size: usize, bytes: &mut [u8]) {
    for number in bytes.chunks_exact_mut(size) {
        number.reverse();
    }
}

#[cfg(all(test, any(feature = "wasm-reference", feature = "wgpu-reference")))]
mod tests {
    use super::*;

    #[test]
    fn a_slice_and_its_bytes_stand_for_each_other() {
        assert_eq!(*bytes_of(&[1u32, 0x0A0B_0C0D]), [1, 0, 0, 0, 0x0D, 0x0C, 0x0B, 0x0A]);
        assert_eq!(*bytes_of(&[1.0f32]), [0, 0, 0x80, 0x3F]);
        assert_eq!(bytes_of::<u64>(&[]).len(), 0);

        let mut back = [0i16; 2];
        fill(&mut back, |bytes| {
            bytes.copy_from_slice(&[0xFE, 0xFF, 2, 1]);
            Ok::<(), ()>(())
        })
        .expect("the bytes are copied");
        assert_eq!(back, [-2, 0x0102]);
        assert_eq!(fill(&mut back, |_| Err("nothing to read")), Err("nothing to read"));
    }

    #[test]
    fn swapping_reverses_the_bytes_of_each_number() {
        let mut bytes = [1, 2, 3, 4, 5, 6, 7, 8];
        swap_each(4, &mut bytes);
        assert_eq!(bytes, [4, 3, 2, 1, 8, 7, 6, 5]);
        swap_each(1, &mut bytes);
        assert_eq!(bytes, [4, 3, 2, 1, 8, 7, 6, 5]);
    }
}
