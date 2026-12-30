"""How the pool's workers wait: the spin window, its controller, and the
counts of how waiting workers spent and ended their waits."""

import time

import flynnel
from flynnel import kernels
from flynnel.kernels import MapOp

GROWING = [
    "spin_adapt_decisions",
    "total_join_parks",
    "total_long_yields",
    "total_self_rescues",
    "total_sleepless_backoffs",
    "total_monitor_rounds",
    "total_latch_monitor_waits",
    "total_latch_monitor_arms",
    "total_backend_monitor_waits",
    "total_backend_monitor_arms",
]


def test_the_window_reads_back_what_it_was_set_to_with_the_controller_off():
    flynnel.set_spin_adaptive(False)
    assert flynnel.sched.spin_adaptive() is False
    flynnel.set_spin_window(8)
    assert flynnel.spin_window() == 8


def test_the_controller_switch_reads_back():
    flynnel.set_spin_adaptive(True)
    assert flynnel.sched.spin_adaptive() is True
    flynnel.set_spin_adaptive(False)
    assert flynnel.sched.spin_adaptive() is False


def test_a_reset_zeroes_the_idle_park_and_rescue_counts():
    # The controller is off, because each recompute of the spin window
    # restarts the park count, and the pool is left idle long enough for its
    # workers to stop spinning.
    flynnel.set_spin_adaptive(False)
    time.sleep(0.05)
    flynnel.reset_spin_stats()
    assert flynnel.total_idle_yields() == 0
    assert flynnel.total_park_events() == 0
    assert flynnel.total_rescue_events() == 0


def test_the_counts_from_process_start_only_grow_across_a_dispatch():
    before = {name: getattr(flynnel, name)() for name in GROWING}
    kernels.map(list(range(10_000)), MapOp.Square)
    after = {name: getattr(flynnel, name)() for name in GROWING}
    for name in GROWING:
        assert isinstance(after[name], int), name
        assert after[name] >= before[name], name
    assert flynnel.total_idle_yields() >= 0


def test_the_yield_histogram_has_its_module_s_bucket_count():
    from flynnel.sched import oversubscription

    histogram = flynnel.yield_histogram()
    assert len(histogram) == oversubscription.YIELD_BUCKETS
    assert all(isinstance(count, int) and count >= 0 for count in histogram)


def test_a_long_yield_is_shorter_than_the_window_it_keeps_the_process_counted():
    from datetime import timedelta

    from flynnel.sched import oversubscription

    assert isinstance(oversubscription.LONG_YIELD, timedelta)
    assert timedelta(0) < oversubscription.LONG_YIELD < oversubscription.WINDOW
