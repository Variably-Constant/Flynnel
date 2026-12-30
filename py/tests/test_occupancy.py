"""Whether a thread is getting its core: a window over an interval, the
samples and tick counts it returns, and why a count is absent where there is
none."""

import sys
import threading
import time

from flynnel.sched import occupancy
from flynnel.sched.occupancy import NoReading, OccupancySample, OccupancyWindow, ThreadTicks


def spin(seconds):
    """Spins for about ``seconds``, so the calling thread stays on its core."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def test_a_thread_count_is_measured_or_says_why_not():
    ticks = occupancy.thread_on_core_ticks()
    assert isinstance(ticks, ThreadTicks)
    if ticks.kind == "Measured":
        assert isinstance(ticks.ticks(), int)
        assert ticks.reason is None
        assert repr(ticks) == f"ThreadTicks.Measured({ticks.ticks()})"
    else:
        assert ticks.kind == "Absent"
        assert ticks.ticks() is None
        assert isinstance(ticks.reason, NoReading)
        assert repr(ticks).startswith("ThreadTicks.Absent(NoReading.")
    assert ticks == ticks


def test_every_host_the_gate_runs_on_has_a_per_thread_clock():
    # Windows, Linux and FreeBSD each read one, so an absent count on them is
    # a platform arm that measures nothing.
    if sys.platform in ("win32", "linux") or sys.platform.startswith("freebsd"):
        assert occupancy.thread_on_core_ticks().kind == "Measured"


def test_a_window_reports_the_interval_since_it_started():
    window = OccupancyWindow.start()
    spin(0.02)
    first = window.sample()
    spin(0.02)
    second = window.sample()
    assert isinstance(first, OccupancySample)
    assert second.wall_ticks >= first.wall_ticks > 0
    for sample in (first, second):
        if sample.kind == "Measured":
            assert isinstance(sample.thread_ticks, int)
            assert sample.reason is None
            assert 0 <= sample.percent() <= 100
            assert 0 <= sample.per_mille() <= 1000
            assert repr(sample).startswith("OccupancySample.Measured(thread_ticks=")
        else:
            assert sample.kind == "Unmeasured"
            assert sample.thread_ticks is None
            assert isinstance(sample.reason, NoReading)
            assert sample.percent() is None and sample.per_mille() is None
            assert repr(sample).startswith("OccupancySample.Unmeasured(wall_ticks=")
    assert first == first


def test_a_window_sampled_on_another_thread_raises():
    window = OccupancyWindow.start()
    caught = []

    def sample():
        try:
            window.sample()
        except RuntimeError as refused:
            caught.append(str(refused))

    other = threading.Thread(target=sample)
    other.start()
    other.join()
    assert len(caught) == 1
    assert "thread that started the window" in caught[0]
