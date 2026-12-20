"""The split observer: the multiplier the pool's split budget scales by, the
leaf-time counters it is derived from, and the readings taken from them."""

import time

from flynnel.sched import split_observer
from flynnel.sched.split_observer import LeafStats

# Four leaves of 2560 ns over eight items. The leaf scale shifts each time by
# 8, so the mean leaf is 10 units and its square 100; the mean item is
# 1280 ns, whose square is 25 units of 2^16 square nanoseconds.
FOUR_LEAVES = dict(count=4, sum_ns=10_240, sumsq_scaled=600, items=8, sumsq_per_item=400)


def test_a_snapshot_reads_back_the_counters_it_was_built_from():
    stats = LeafStats(**FOUR_LEAVES)
    counters = (stats.count, stats.sum_ns, stats.sumsq_scaled, stats.items, stats.sumsq_per_item)
    assert counters == (4, 10_240, 600, 8, 400)
    assert repr(stats) == (
        "LeafStats(count=4, sum_ns=10240, sumsq_scaled=600, items=8, sumsq_per_item=400)"
    )


def test_the_readings_follow_the_crates_arithmetic():
    stats = LeafStats(**FOUR_LEAVES)
    assert split_observer.observed_per_item_ns(stats) == 1280
    # 600 / 4 less 10 squared, over 10 squared, per mille.
    assert split_observer.leaf_cv_squared_per_mille(stats) == 500
    # 400 less 25 for each of 8 items, over 8, over 25, per mille.
    assert split_observer.per_item_cv_squared_per_mille(stats) == 1000


def test_fewer_than_four_leaves_give_no_reading():
    stats = LeafStats(**{**FOUR_LEAVES, "count": 3})
    assert split_observer.observed_per_item_ns(stats) is None
    assert split_observer.leaf_cv_squared_per_mille(stats) is None
    assert split_observer.per_item_cv_squared_per_mille(stats) is None


def test_no_item_count_gives_no_per_item_reading_but_keeps_the_leaf_spread():
    stats = LeafStats(**{**FOUR_LEAVES, "items": 0})
    assert split_observer.observed_per_item_ns(stats) is None
    assert split_observer.per_item_cv_squared_per_mille(stats) is None
    assert split_observer.leaf_cv_squared_per_mille(stats) == 500


def test_leaves_too_short_to_resolve_give_no_spread():
    # A mean leaf and a mean item of 250 ns both square to zero units.
    stats = LeafStats(count=4, sum_ns=1_000, sumsq_scaled=0, items=4, sumsq_per_item=0)
    assert split_observer.leaf_cv_squared_per_mille(stats) is None
    assert split_observer.per_item_cv_squared_per_mille(stats) is None


def test_a_reset_zeroes_the_counters_of_an_idle_pool():
    # The pool left idle long enough for its workers to settle.
    time.sleep(0.05)
    split_observer.reset_leaf_stats()
    stats = split_observer.snapshot_leaf_stats()
    assert (stats.count, stats.sum_ns, stats.items) == (0, 0, 0)
    assert split_observer.observed_mean_leaf_ns() is None


def test_the_multiplier_reads_back_and_is_clamped_to_one_through_eight():
    before = split_observer.split_multiplier()
    try:
        split_observer.set_split_multiplier(3)
        assert split_observer.split_multiplier() == 3
        split_observer.set_split_multiplier(0)
        assert split_observer.split_multiplier() == 1
        split_observer.set_split_multiplier(100)
        assert split_observer.split_multiplier() == 8
    finally:
        split_observer.set_split_multiplier(before)


def test_starting_the_observer_twice_leaves_one_multiplier_in_range():
    split_observer.spawn_observer()
    split_observer.spawn_observer()
    assert 1 <= split_observer.split_multiplier() <= 8


def test_the_classifier_quantum_is_a_count_of_leaves():
    assert isinstance(split_observer.AUTO_CLASSIFY_QUANTUM, int)
    assert split_observer.AUTO_CLASSIFY_QUANTUM > 0
