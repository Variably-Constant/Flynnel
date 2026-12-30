"""How a thread sleeps: the parker one thread waits on and others wake, the
wait strategies a parker can use, the process's wait controller, and the
count of waits in which the host's monitor wait did not work."""

import threading

import pytest

from flynnel.sched import sleep
from flynnel.sched.sleep import Parker, WaitStrategy

MONITOR_WAITS = [WaitStrategy.Waitpkg, WaitStrategy.Monitorx]


def wake_from_another_thread(parker, flag):
    """Sets ``flag`` and unparks ``parker`` from a thread of its own, and
    returns that thread."""

    def wake():
        flag.set()
        parker.unpark()

    waker = threading.Thread(target=wake)
    waker.start()
    return waker


def test_the_baseline_is_the_kernel_park_and_pick_returns_a_strategy():
    assert WaitStrategy.baseline() == WaitStrategy.StdPark
    assert isinstance(WaitStrategy.pick(), WaitStrategy)


def test_a_parker_follows_the_controller_and_a_pinned_one_always_uses_its_strategy():
    assert isinstance(Parker(8).wait_strategy(), WaitStrategy)
    pinned = Parker.with_strategy(8, WaitStrategy.StdPark)
    assert pinned.wait_strategy() == WaitStrategy.StdPark


def test_many_parkers_work_at_once():
    # The crate aligns a parker to its own cache line and Python aligns an
    # instance to only 16 bytes, so the binding stores each parker in a Box
    # of its own. Instances then work at any address Python allocates.
    parkers = [Parker(1) for _ in range(256)]
    assert all(isinstance(parker.wait_strategy(), WaitStrategy) for parker in parkers)


def test_a_monitor_wait_is_pinned_where_the_host_runs_it_and_refused_where_not():
    for strategy in MONITOR_WAITS:
        try:
            parker = Parker.with_strategy(0, strategy)
        except ValueError as refused:
            assert "does not run" in str(refused)
            continue
        assert parker.wait_strategy() == strategy
        woken = threading.Event()
        waker = wake_from_another_thread(parker, woken)
        assert parker.park_until(woken.is_set) is True
        waker.join()


def test_a_ready_predicate_returns_without_parking():
    assert Parker(4).park_until(lambda: True) is True


def test_a_wake_sent_before_a_kernel_park_is_stored_for_it():
    parker = Parker.with_strategy(2, WaitStrategy.StdPark)
    parker.unpark()
    assert parker.park_until(lambda: False) is True


def test_a_wake_from_another_thread_ends_the_park():
    parker = Parker(8)
    woken = threading.Event()
    waker = wake_from_another_thread(parker, woken)
    assert parker.park_until(woken.is_set) is True
    waker.join()


def test_a_shutdown_ends_every_park_and_reads_back():
    parker = Parker(4)
    assert parker.is_shutdown() is False
    parker.shutdown()
    assert parker.is_shutdown() is True
    assert parker.park_until(lambda: False) is False


def test_an_exception_from_the_predicate_ends_the_park_and_is_raised():
    with pytest.raises(ZeroDivisionError):
        Parker(4).park_until(lambda: 1 // 0)


def test_a_park_on_a_thread_that_did_not_build_the_parker_raises():
    parker = Parker(4)
    caught = []

    def park():
        try:
            parker.park_until(lambda: True)
        except RuntimeError as refused:
            caught.append(str(refused))

    other = threading.Thread(target=park)
    other.start()
    other.join()
    assert len(caught) == 1
    assert "thread that built the parker" in caught[0]


def test_the_controller_reports_what_it_has_measured():
    report = sleep.wait_controller().report()
    counts = [
        report.baseline_ns,
        report.challenger_ns,
        report.baseline_samples,
        report.challenger_samples,
        report.switches,
    ]
    assert all(isinstance(count, int) and count >= 0 for count in counts)
    assert isinstance(report.score, int)
    assert isinstance(report.in_use, WaitStrategy)
    assert report.probe_every > 0
    assert report == report
    assert repr(report).startswith("WaitControllerReport(baseline_ns=")


def test_monitor_doubts_returns_a_count_and_a_span():
    doubts, span = sleep.monitor_doubts()
    assert isinstance(doubts, int) and doubts >= 0
    assert isinstance(span, int) and span >= 0


def test_monitor_wait_held_warns_that_it_is_deprecated_and_returns_true():
    with pytest.warns(DeprecationWarning, match="monitor_doubts"):
        assert sleep.monitor_wait_held() is True
