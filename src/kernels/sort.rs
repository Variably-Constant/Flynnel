//! The sort of an array.
//!
//! One block copies a short input and sorts the copy, and it does the same
//! with an input of medium length that is already in order. Any other input
//! is divided into classes, which are ranges of values, in three phases:
//!
//! 1. Each block finds the class of each of its numbers and counts how many
//!    numbers each class has.
//! 2. Each block writes its numbers into the result, where every class has
//!    its final place.
//! 3. The classes are sorted there, each by one block.
//!
//! The limits of the classes come from a sample of the input. They set how
//! even the blocks of the last phase are, and cannot change the result.
//!
//! The sizes below are smaller under Miri, which interprets the tests and
//! needs minutes for a long array.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{
    __m256i, _mm256_cmpgt_epi64, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_packs_epi16,
    _mm256_packs_epi32, _mm256_set1_epi64x,
};
use std::cell::UnsafeCell;
use std::mem::{MaybeUninit, replace};
use std::ops::Range;

use super::simd::Level;
use super::{Block, Blocks, Job, OwnParts, Refusal, Tracker, tracked};

/// The least number of elements in a block of the first two phases, where
/// the input has that many. An input of less than two such blocks is sorted
/// whole, since three phases cost more there than they save.
const BLOCK_MIN: usize = if cfg!(miri) { 64 } else { 8192 };

/// The most blocks in the first two phases.
const BLOCKS_MAX: usize = 64;

/// The most elements of an input that is sorted whole when it is already in
/// order. One thread copies a longer one more slowly than several do.
const IN_ORDER_MAX: usize = if cfg!(miri) { 512 } else { 262_144 };

/// The average number of elements in a class, where the input is short
/// enough to have fewer classes than [`CLASSES_MAX`].
const CLASS_LEN: usize = if cfg!(miri) { 16 } else { 2048 };

/// The most classes: the number of a class fits in a byte.
const CLASSES_MAX: usize = 256;

/// How many elements of the input the sample has for each class.
const SAMPLES: usize = 4;

/// One count for each class.
type Counts = [usize; CLASSES_MAX];

/// Inverts every bit but the sign of a negative number's bits. The function
/// is its own inverse.
#[inline(always)]
fn turned(bits: i64) -> i64 {
    bits ^ (((bits >> 63) as u64) >> 1) as i64
}

/// How many values are a NaN with a minus sign. [`turned`] gives them the
/// lowest integers, below that of negative infinity.
const MINUS_NANS: i64 = (1 << 52) - 1;

/// The key of a number: the keys of two numbers compare as integers the way
/// `f64::total_cmp` compares the numbers, and the key of a NaN is above the
/// key of every number. A `mask` of -1 reverses the order of the keys, for a
/// descending sort, and 0 leaves it.
#[inline(always)]
fn key_of(number: f64, mask: i64) -> i64 {
    // The difference wraps round for a NaN with a minus sign alone, which
    // moves these from the lowest keys to the highest.
    turned(number.to_bits() as i64).wrapping_sub(MINUS_NANS) ^ mask
}

/// The bits of the number that has `key`.
#[inline(always)]
fn bits_of(key: i64, mask: i64) -> i64 {
    turned((key ^ mask).wrapping_add(MINUS_NANS))
}

/// Replace each key with the bits of its number.
#[inline(always)]
fn into_bits(keys: &mut [i64], mask: i64) {
    for key in keys {
        *key = bits_of(*key, mask);
    }
}

// ---------------------------------------------------------------------
// The classes
// ---------------------------------------------------------------------

/// The limits are kept in groups of this many.
const GROUP: usize = 16;

/// Classes of keys, in ascending order: every key of a class is less than
/// every key of the next one.
///
/// Limits divide the keys into ranges, and a key that equals a limit is the
/// highest of its range. Without repeated numbers, the classes are these
/// ranges.
struct Classes {
    /// The limits in ascending order. The entries that are left over are
    /// `i64::MAX`, which no key exceeds.
    limits: [[i64; GROUP]; GROUP],
    /// The last limit of each group, for the search with vector registers.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    lasts: [i64; GROUP],
    /// Whether the keys that equal a limit have a class of their own, which
    /// needs no sorting. It is set when the sample shows that one number
    /// occurs very often. Range `r` then makes two classes: `2 * r`, and
    /// above it `2 * r + 1`, whose keys equal limit `r`.
    repeats: bool,
}

/// Places in an input of `len` elements that follow no pattern, the same
/// ones in every call.
fn sampled_places(len: usize) -> impl Iterator<Item = usize> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    std::iter::repeat_with(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((u128::from(state) * len as u128) >> 64) as usize
    })
}

/// How many of `limits` are less than `key`, of which each lane has a copy.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,popcnt")]
fn rank(limits: &[i64; GROUP], key: __m256i) -> usize {
    let [a, b, c, d] = std::array::from_fn(|quarter| {
        let four: &[i64; 4] = &limits.as_chunks().0[quarter];
        // SAFETY: the reference is to the 32 bytes that the load reads.
        let four = unsafe { _mm256_loadu_si256(std::ptr::from_ref(four).cast()) };
        _mm256_cmpgt_epi64(key, four)
    });
    let less = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
    // Each limit is two bytes of `less`.
    (_mm256_movemask_epi8(less).count_ones() / 2) as usize
}

impl Classes {
    /// Classes of about the same size for `input`, which must not be empty.
    fn new(input: &[f64], mask: i64) -> Self {
        let ranges = (input.len() / CLASS_LEN).clamp(4, CLASSES_MAX);
        let mut sample: Vec<i64> = sampled_places(input.len())
            .take(ranges * SAMPLES)
            .map(|place| key_of(input[place], mask))
            .collect();
        sample.sort_unstable();
        let pick = |ranges: usize| -> Vec<i64> {
            (1..ranges)
                .map(|range| sample[range * sample.len() / ranges])
                .collect()
        };
        let mut found = pick(ranges);
        let repeats = found.windows(2).any(|pair| pair[0] == pair[1]);
        if repeats {
            // Each limit makes two classes here, so half as many limits make
            // the same number of classes.
            found = pick(ranges / 2);
            found.dedup();
        }
        let mut limits = [[i64::MAX; GROUP]; GROUP];
        limits.as_flattened_mut()[..found.len()].copy_from_slice(&found);
        Self {
            limits,
            lasts: limits.map(|group| group[GROUP - 1]),
            repeats,
        }
    }

    /// Whether all keys of `class` are equal.
    fn is_one_key(&self, class: usize) -> bool {
        self.repeats && class % 2 == 1
    }

    /// Write the class of each of `numbers` to `found`, which is as long, and
    /// return how many numbers each class has.
    ///
    /// `REPEATS` is the value of `repeats`. `range_of` returns the range of a
    /// key, which is the number of limits that are less than the key.
    #[inline(always)]
    fn classify<const REPEATS: bool>(
        &self,
        numbers: &[f64],
        mask: i64,
        found: &mut [MaybeUninit<u8>],
        range_of: impl Fn(i64) -> usize,
    ) -> Counts {
        let limits = self.limits.as_flattened();
        let mut counts = [0; CLASSES_MAX];
        for (slot, number) in found.iter_mut().zip(numbers) {
            let key = key_of(*number, mask);
            let mut class = range_of(key) % CLASSES_MAX;
            if REPEATS {
                class = (2 * class + usize::from(key == limits[class])) % CLASSES_MAX;
            }
            counts[class] += 1;
            slot.write(class as u8);
        }
        counts
    }

    /// [`Classes::classify`] with a binary search, for any processor.
    #[inline(always)]
    fn classify_by_search<const REPEATS: bool>(
        &self,
        numbers: &[f64],
        mask: i64,
        found: &mut [MaybeUninit<u8>],
    ) -> Counts {
        let limits = self.limits.as_flattened();
        self.classify::<REPEATS>(numbers, mask, found, |key| {
            let mut range = 0;
            for step in [128, 64, 32, 16, 8, 4, 2, 1] {
                range += step * usize::from(limits[(range + step - 1) % CLASSES_MAX] < key);
            }
            range
        })
    }

    /// [`Classes::classify`] for a processor with AVX2, which compares a key
    /// with four limits at once.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,popcnt")]
    fn classify_by_rank<const REPEATS: bool>(
        &self,
        numbers: &[f64],
        mask: i64,
        found: &mut [MaybeUninit<u8>],
    ) -> Counts {
        self.classify::<REPEATS>(numbers, mask, found, |key| {
            let key = _mm256_set1_epi64x(key);
            // The last limit of all is not less than any key, so the group
            // is at most 15.
            let group = rank(&self.lasts, key) % GROUP;
            GROUP * group + rank(&self.limits[group], key)
        })
    }

    /// [`Classes::classify`] the fastest way that `level` has.
    #[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
    fn classify_at(
        &self,
        level: Level,
        numbers: &[f64],
        mask: i64,
        found: &mut [MaybeUninit<u8>],
    ) -> Counts {
        assert_eq!(found.len(), numbers.len(), "each number has a class");
        #[cfg(target_arch = "x86_64")]
        if level >= Level::V3 {
            // SAFETY: a processor of this level has AVX2 and POPCNT.
            return unsafe {
                if self.repeats {
                    self.classify_by_rank::<true>(numbers, mask, found)
                } else {
                    self.classify_by_rank::<false>(numbers, mask, found)
                }
            };
        }
        if self.repeats {
            self.classify_by_search::<true>(numbers, mask, found)
        } else {
            self.classify_by_search::<false>(numbers, mask, found)
        }
    }
}

// ---------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------

/// Memory for `len` values, which nothing has written yet.
fn unwritten<T>(len: usize) -> Vec<MaybeUninit<T>> {
    Box::new_uninit_slice(len).into_vec()
}

/// The values that have been written to `memory`.
///
/// # Safety
///
/// Every value has been written.
unsafe fn written<T>(memory: Vec<MaybeUninit<T>>) -> Vec<T> {
    memory
        .into_iter()
        // SAFETY: the caller makes sure that the value has been written.
        .map(|value| unsafe { value.assume_init() })
        .collect()
}

/// The memory of the result while the second phase writes it.
struct Unordered(Vec<UnsafeCell<MaybeUninit<i64>>>);

// SAFETY: a shared `Unordered` is used only through `write`, whose callers
// write each place from one thread.
unsafe impl Sync for Unordered {}

impl Unordered {
    /// Memory for `len` keys.
    fn new(len: usize) -> Self {
        Self(unwritten(len).into_iter().map(UnsafeCell::new).collect())
    }

    /// Write one key.
    ///
    /// # Safety
    ///
    /// No other thread writes the same place.
    #[inline(always)]
    unsafe fn write(&self, place: usize, key: i64) {
        let cell = self.0[place].get();
        // SAFETY: the pointer is to a cell of this memory, and the caller
        // makes sure that this thread is the only one that uses it.
        unsafe { cell.write(MaybeUninit::new(key)) };
    }

    /// The memory with everything that was written.
    fn into_memory(self) -> Vec<MaybeUninit<i64>> {
        self.0.into_iter().map(UnsafeCell::into_inner).collect()
    }
}

/// The state that the open phase reads and writes.
enum Step {
    /// The only phase of an input that one block sorts whole.
    Whole(OwnParts<i64>),
    /// The first of three phases.
    Count(Counting),
    /// The second phase.
    Place(Placing),
    /// The last phase.
    Sort(Sorting),
    /// Every phase has ended. These are the bits of the sorted numbers.
    Done(Vec<i64>),
}

/// The state of the first phase.
struct Counting {
    /// The class of each number of the input.
    found: OwnParts<MaybeUninit<u8>>,
    /// For each block, how many of its numbers each class has.
    counts: OwnParts<MaybeUninit<Counts>>,
}

/// The state of the second phase.
struct Placing {
    /// The class of each number of the input.
    found: Vec<u8>,
    /// For each block, the place in the result of its first key of each
    /// class.
    places: Vec<Counts>,
    /// The end of each class in the result.
    ends: Counts,
    result: Unordered,
}

/// The state of the last phase.
struct Sorting {
    /// The result, cut into the range of each block.
    parts: OwnParts<i64>,
    /// The classes that each block sorts.
    groups: Vec<Range<usize>>,
    /// The end of each class in the result.
    ends: Counts,
}

/// [`sort`]'s job.
pub struct SortJob<'a> {
    input: &'a [f64],
    /// The mask of [`key_of`]: -1 for a descending sort, otherwise 0.
    mask: i64,
    blocks: Blocks,
    /// `None` for an input that one block sorts whole.
    classes: Option<Box<Classes>>,
    step: Step,
    tracker: Tracker,
}

/// Whether the keys of the numbers ascend from the first to the last, or
/// descend without two equal ones. The standard library sorts keys in either
/// order in one pass. The check ends at the first key that is not in order.
fn is_in_order(input: &[f64], mask: i64) -> bool {
    let key = |number: &f64| key_of(*number, mask);
    input.is_sorted_by(|a, b| key(a) <= key(b)) || input.is_sorted_by(|a, b| key(a) > key(b))
}

/// Sort `input` from the lowest number to the highest, or from the highest
/// to the lowest when `descending` is set. -0.0 is below 0.0, and every NaN
/// is above every number.
///
/// Each number has one place in this order, so the result is the same for
/// any division of the input into blocks.
pub fn sort(input: &[f64], descending: bool) -> SortJob<'_> {
    let len = input.len();
    let blocks = Blocks::new(len, BLOCK_MIN, BLOCKS_MAX);
    let count = blocks.count();
    let mask = if descending { -1 } else { 0 };
    let (classes, step, open) = if len <= 1 {
        let bits = input.iter().map(|x| x.to_bits() as i64).collect();
        (None, Step::Done(bits), None)
    } else if count == 1 || (len <= IN_ORDER_MAX && is_in_order(input, mask)) {
        let whole = OwnParts::new(vec![0; len], [len]);
        (None, Step::Whole(whole), Some(1))
    } else {
        let classes = Box::new(Classes::new(input, mask));
        let counting = Counting {
            found: OwnParts::new(unwritten(len), (0..count).map(|block| blocks.range(block).end)),
            counts: OwnParts::new(unwritten(count), 1..=count),
        };
        (Some(classes), Step::Count(counting), Some(count))
    };
    SortJob {
        input,
        mask,
        blocks,
        classes,
        step,
        tracker: Tracker::new(open),
    }
}

impl SortJob<'_> {
    /// Write the keys of `block` into the result.
    #[inline(always)]
    fn place(&self, placing: &Placing, block: usize) {
        let range = self.blocks.range(block);
        // A copy, because the counts of two blocks can share a cache line.
        let mut places = placing.places[block];
        let found = &placing.found[range.clone()];
        for (class, number) in found.iter().zip(&self.input[range]) {
            let place = &mut places[usize::from(*class)];
            // SAFETY: `lay_out` gave each block, for each class, as many
            // places of its own as `found` has numbers of that class in the
            // block, and a block runs once.
            unsafe { placing.result.write(*place, key_of(*number, self.mask)) };
            *place += 1;
        }
    }

    /// Sort the classes of `block`'s group.
    #[inline(always)]
    fn sort_group(&self, classes: &Classes, sorting: &Sorting, block: usize) {
        let mut part = sorting.parts.take(block);
        let group = sorting.groups[block].clone();
        let mut rest: &mut [i64] = &mut part;
        for class in group {
            let begin = if class == 0 {
                0
            } else {
                sorting.ends[class - 1]
            };
            let (keys, others) = rest.split_at_mut(sorting.ends[class] - begin);
            if !classes.is_one_key(class) {
                keys.sort_unstable();
            }
            into_bits(keys, self.mask);
            rest = others;
        }
    }
}

impl Block for SortJob<'_> {
    #[inline(always)]
    fn run_block(&self, _phase: usize, block: usize) {
        match (&self.step, &self.classes) {
            (Step::Whole(whole), _) => {
                let mut keys = whole.take(block);
                for (slot, number) in keys.iter_mut().zip(self.input) {
                    *slot = key_of(*number, self.mask);
                }
                keys.sort_unstable();
                into_bits(&mut keys, self.mask);
            }
            (Step::Count(counting), Some(classes)) => {
                let numbers = &self.input[self.blocks.range(block)];
                let mut found = counting.found.take(block);
                let counts = classes.classify_at(self.tracker.level(), numbers, self.mask, &mut found);
                counting.counts.take(block)[0].write(counts);
            }
            (Step::Place(placing), _) => self.place(placing, block),
            (Step::Sort(sorting), Some(classes)) => self.sort_group(classes, sorting, block),
            (Step::Count(_) | Step::Sort(_), None) | (Step::Done(_), _) => {
                panic!("the sort's open phase has no work for block {block}")
            }
        }
    }
}

/// Turn the counts of each block into its places in the result, and return
/// the end of each class in the result.
///
/// The classes follow each other in the result, and in each class the blocks
/// follow each other, so every place belongs to one block.
fn lay_out(blocks: &mut [Counts]) -> Counts {
    let mut next = [0; CLASSES_MAX];
    for counts in &*blocks {
        for (sum, count) in next.iter_mut().zip(counts) {
            *sum += *count;
        }
    }
    let mut begin = 0;
    for slot in &mut next {
        let count = replace(slot, begin);
        begin += count;
    }
    for counts in blocks {
        for (slot, place) in next.iter_mut().zip(counts) {
            let count = replace(place, *slot);
            *slot += count;
        }
    }
    next
}

/// The classes in groups of at least [`CLASS_LEN`] elements, except for the
/// last group, which can have fewer.
fn group(ends: &Counts) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let (mut first, mut begin) = (0, 0);
    for (class, end) in ends.iter().enumerate() {
        if end - begin >= CLASS_LEN {
            groups.push(first..class + 1);
            (first, begin) = (class + 1, *end);
        }
    }
    if begin < ends[CLASSES_MAX - 1] {
        groups.push(first..CLASSES_MAX);
    }
    groups
}

impl Job for SortJob<'_> {
    type Answer = Vec<f64>;

    tracked!();

    fn end_phase(&mut self, phase: usize) -> Result<(), Refusal> {
        self.tracker.check_ended(phase)?;
        let (step, open) = match replace(&mut self.step, Step::Done(Vec::new())) {
            Step::Whole(whole) => (Step::Done(whole.into_vec()), None),
            Step::Count(Counting { found, counts }) => {
                // SAFETY: every block has finished, as `check_ended` found,
                // and has written its counts and a class for each number.
                let (found, mut places) =
                    unsafe { (written(found.into_vec()), written(counts.into_vec())) };
                let ends = lay_out(&mut places);
                let placing = Placing {
                    found,
                    places,
                    ends,
                    result: Unordered::new(self.input.len()),
                };
                (Step::Place(placing), Some(self.blocks.count()))
            }
            Step::Place(Placing { ends, result, .. }) => {
                // SAFETY: every block has finished, as `check_ended` found,
                // and has written its places, which together are all places.
                let keys = unsafe { written(result.into_memory()) };
                let groups = group(&ends);
                let parts = OwnParts::new(keys, groups.iter().map(|group| ends[group.end - 1]));
                let open = groups.len();
                let sorting = Sorting {
                    parts,
                    groups,
                    ends,
                };
                (Step::Sort(sorting), Some(open))
            }
            Step::Sort(sorting) => (Step::Done(sorting.parts.into_vec()), None),
            Step::Done(_) => {
                return Err(Refusal::internal("the sort had a phase after its last one"));
            }
        };
        self.step = step;
        self.tracker.advance(open);
        Ok(())
    }

    fn finish(self) -> Result<Vec<f64>, Refusal> {
        self.tracker.check_finished()?;
        let Step::Done(bits) = self.step else {
            return Err(Refusal::internal("the sort's phases ended without a result"));
        };
        Ok(bits.into_iter().map(|bits| f64::from_bits(bits as u64)).collect())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread;

    use super::super::{drive, drive_serial, simd};
    use super::*;
    use crate::{JobPlan, run_job};

    /// Numbers in an order that follows no pattern, the same in every call.
    fn mixed(count: usize) -> Vec<f64> {
        sampled_places(1 << 40)
            .take(count)
            .map(|place| place as f64 - (1u64 << 39) as f64)
            .collect()
    }

    /// The bits of each number, which are the same for every NaN.
    fn bits(numbers: &[f64]) -> Vec<u64> {
        let bits = |x: &f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
        numbers.iter().map(bits).collect()
    }

    /// The order that a sort gives, NaN above every number.
    fn order(a: &f64, b: &f64) -> std::cmp::Ordering {
        a.is_nan().cmp(&b.is_nan()).then_with(|| a.total_cmp(b))
    }

    /// Numbers of every kind, from the one with the lowest key to the one
    /// with the highest.
    const SPECIAL: [f64; 13] = [
        f64::NEG_INFINITY,
        f64::MIN,
        -1.5,
        -f64::MIN_POSITIVE,
        -0.0,
        0.0,
        f64::from_bits(1),
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::INFINITY,
        f64::NAN,
        f64::from_bits(u64::MAX),
        f64::from_bits((0xFFF << 52) + 1),
    ];

    /// Inputs of `count` numbers in several orders, with a name for each.
    fn inputs(count: usize) -> Vec<(&'static str, Vec<f64>)> {
        let random = mixed(count);
        let mut ascending = random.clone();
        ascending.sort_unstable_by(order);
        let mut last_is_lowest = ascending.clone();
        if let Some(last) = last_is_lowest.last_mut() {
            *last = f64::NEG_INFINITY;
        }
        let each = |change: fn(usize, f64) -> f64| -> Vec<f64> {
            random.iter().enumerate().map(|(i, x)| change(i, *x)).collect()
        };
        vec![
            ("one number", vec![2.5; count]),
            ("two numbers", each(|_, x| if x > 0.0 { 1.0 } else { -1.0 })),
            ("ten numbers", each(|_, x| (x % 10.0).floor())),
            ("one number often", each(|i, x| if i % 10 == 0 { x } else { 7.0 })),
            ("special numbers", each(|i, x| if i % 3 == 0 { SPECIAL[i % 13] } else { x })),
            ("ascending in pairs", (0..count).map(|i| (i / 2) as f64).collect()),
            ("descending", ascending.iter().rev().copied().collect()),
            ("the last is the lowest", last_is_lowest),
            ("ascending", ascending),
            ("random", random),
        ]
    }

    /// The sorted numbers after Flynnel's workers have run the blocks.
    fn on_the_pool(input: &[f64], descending: bool) -> Vec<f64> {
        let plan = JobPlan::new(0, input.len() as u32);
        run_job(&plan, input.len(), sort(input, descending)).expect("it finishes")
    }

    /// The sorted numbers after three threads have run the blocks.
    fn on_three_threads(input: &[f64], descending: bool) -> Vec<f64> {
        let sorted = drive(sort(input, descending), |blocks, run_block| {
            let next = AtomicUsize::new(0);
            thread::scope(|scope| {
                for _thread in 0..3 {
                    scope.spawn(|| {
                        loop {
                            let block = next.fetch_add(1, Ordering::Relaxed);
                            if block >= blocks {
                                break;
                            }
                            run_block(block).expect("each block runs once");
                        }
                    });
                }
            });
            Ok(())
        });
        sorted.expect("it finishes")
    }

    fn returns_what_the_standard_library_returns(sorted: fn(&[f64], bool) -> Vec<f64>) {
        let limit = 2 * BLOCK_MIN;
        let long = [limit - 1, limit, limit + 1, 12 * BLOCK_MIN + 3, 73 * BLOCK_MIN];
        for count in [0, 1, 2, 3].into_iter().chain(long) {
            for (name, input) in inputs(count) {
                let mut expected = input.clone();
                expected.sort_unstable_by(order);
                for descending in [false, true] {
                    assert!(
                        bits(&sorted(&input, descending)) == bits(&expected),
                        "{name}, {count} numbers, descending: {descending}"
                    );
                    expected.reverse();
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "Miri does not run the pool")]
    fn a_sort_on_the_pool_returns_what_the_standard_library_returns() {
        returns_what_the_standard_library_returns(on_the_pool);
    }

    #[test]
    fn a_sort_on_other_threads_returns_what_the_standard_library_returns() {
        returns_what_the_standard_library_returns(on_three_threads);
    }

    #[test]
    fn a_key_has_the_order_of_its_number_and_gives_the_bits_back() {
        for pair in SPECIAL.windows(2) {
            assert!(key_of(pair[0], 0) < key_of(pair[1], 0), "{pair:?} ascend");
            assert!(key_of(pair[0], -1) > key_of(pair[1], -1), "{pair:?} descend");
        }
        for (number, mask) in SPECIAL.iter().flat_map(|x| [(x, 0), (x, -1)]) {
            let back = bits_of(key_of(*number, mask), mask) as u64;
            assert_eq!(back, number.to_bits(), "{number} with the mask {mask}");
        }
        assert_eq!(key_of(SPECIAL[0], 0), i64::MIN);
        assert_eq!(key_of(SPECIAL[12], 0), i64::MAX);
    }

    #[test]
    fn every_nan_is_above_every_number() {
        let input = [2.0, -f64::NAN, f64::INFINITY, f64::NAN, f64::NEG_INFINITY];
        let sorted = drive_serial(sort(&input, false)).expect("it finishes");
        assert_eq!(sorted[..3], [f64::NEG_INFINITY, 2.0, f64::INFINITY]);
        assert!(sorted[3].is_nan() && sorted[4].is_nan(), "{sorted:?}");

        let sorted = drive_serial(sort(&input, true)).expect("it finishes");
        assert!(sorted[0].is_nan() && sorted[1].is_nan(), "{sorted:?}");
        assert_eq!(sorted[2..], [f64::INFINITY, 2.0, f64::NEG_INFINITY]);
    }

    #[test]
    fn a_class_is_the_number_of_limits_below_a_key_at_every_level() {
        for (name, input) in inputs(2 * BLOCK_MIN) {
            let classes = Classes::new(&input, 0);
            let limits = classes.limits.as_flattened();
            let class_of = |number: &f64| {
                let key = key_of(*number, 0);
                let range = limits.iter().filter(|limit| **limit < key).count();
                if classes.repeats {
                    2 * range + usize::from(limits[range] == key)
                } else {
                    range
                }
            };
            let expected: Vec<u8> = input.iter().map(|x| class_of(x) as u8).collect();
            for level in simd::levels_offered() {
                let mut found = unwritten(input.len());
                let counts = classes.classify_at(level, &input, 0, &mut found);
                // SAFETY: `classify_at` writes a class for every number.
                let found = unsafe { written(found) };
                assert!(found == expected, "{name} at {level:?}");
                for (class, count) in counts.iter().enumerate() {
                    let there = expected.iter().filter(|found| usize::from(**found) == class);
                    assert_eq!(*count, there.count(), "{name} at {level:?}, class {class}");
                }
            }
        }
    }

    #[test]
    fn a_number_that_occurs_often_needs_no_sorting() {
        let numbers = mixed(12 * BLOCK_MIN);
        let half = |(i, x): (usize, &f64)| if i % 2 == 0 { *x } else { 7.0 };
        let input: Vec<f64> = numbers.iter().enumerate().map(half).collect();
        let classes = Classes::new(&input, 0);
        assert!(classes.repeats, "half of the numbers are 7");
        let mut found = unwritten(1);
        let counts = classes.classify_at(simd::Level::Base, &[7.0], 0, &mut found);
        let class = counts.iter().position(|count| *count == 1).expect("a class");
        assert!(classes.is_one_key(class), "7 has a class of its own");

        assert!(!Classes::new(&numbers, 0).repeats, "no number occurs twice");
    }

    #[test]
    fn a_short_or_ordered_input_has_one_phase_and_a_longer_one_three() {
        let phases = |input: &[f64]| {
            let mut phases = 0;
            let sorted = drive(sort(input, false), |blocks, body| {
                phases += 1;
                (0..blocks).try_for_each(body)
            });
            assert_eq!(sorted.expect("it finishes").len(), input.len());
            phases
        };
        assert_eq!(phases(&mixed(1)), 0);
        assert_eq!(phases(&mixed(2 * BLOCK_MIN - 1)), 1);
        assert_eq!(phases(&mixed(2 * BLOCK_MIN)), 3);
        assert_eq!(phases(&vec![1.0; 2 * BLOCK_MIN]), 1);
        assert_eq!(phases(&vec![1.0; IN_ORDER_MAX + 1]), 3);

        let ascending: Vec<f64> = (0..2 * BLOCK_MIN).map(|i| i as f64).collect();
        let in_pairs: Vec<f64> = ascending.iter().map(|x| (x / 2.0).floor()).collect();
        assert!(is_in_order(&ascending, 0) && is_in_order(&ascending, -1));
        assert!(is_in_order(&in_pairs, 0) && !is_in_order(&in_pairs, -1));
    }

    #[test]
    fn the_places_of_the_blocks_cover_the_result_once() {
        let input = mixed(3 * BLOCK_MIN);
        let sorted = drive_serial(sort(&input, true)).expect("it finishes");
        let mut expected = input;
        expected.sort_unstable_by(|a, b| b.total_cmp(a));
        assert_eq!(bits(&sorted), bits(&expected));

        let mut blocks = [[0; CLASSES_MAX]; 3];
        for (block, counts) in blocks.iter_mut().enumerate() {
            for (class, count) in counts.iter_mut().enumerate() {
                *count = (class * 7 + block) % 5;
            }
        }
        let counts = blocks;
        let ends = lay_out(&mut blocks);
        let mut next = 0;
        for class in 0..CLASSES_MAX {
            for block in 0..blocks.len() {
                assert_eq!(blocks[block][class], next, "block {block}, class {class}");
                next += counts[block][class];
            }
            assert_eq!(ends[class], next, "the end of class {class}");
        }
    }
}
