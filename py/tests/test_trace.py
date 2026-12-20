"""The per-thread trace ring: whether it records, the calling thread's
events and their dump, and the request that has the pool's workers dump
theirs."""

import platform

import pytest

from flynnel import kernels
from flynnel.kernels import MapOp
from flynnel.sched import trace
from flynnel.sched.trace import TraceEvent, TraceRecord


@pytest.fixture
def tracing():
    """Tracing on for one test, the calling thread's ring emptied first and
    the switch put back after."""
    before = trace.set_enabled(True)
    trace.reset_current_thread()
    yield
    trace.reset_current_thread()
    trace.set_enabled(before)


def dispatch():
    kernels.map(list(range(50_000)), MapOp.Square)


def test_events_carry_the_numbers_a_dump_writes():
    assert int(TraceEvent.DispatchEnter) == 1
    assert int(TraceEvent.ParkEnter) == 14
    assert int(TraceEvent.JoinLastYield) == 21


def test_the_timestamp_unit_is_cycles_on_x86_64_only():
    on_x86_64 = platform.machine().lower() in ("amd64", "x86_64")
    assert trace.TIMESTAMP_IS_CYCLES is on_x86_64


def test_the_switch_answers_what_it_held_before():
    before = trace.set_enabled(True)
    try:
        assert trace.is_enabled() is True
        assert trace.set_enabled(False) is True
        assert trace.is_enabled() is False
    finally:
        trace.set_enabled(before)


def test_nothing_records_while_tracing_is_off():
    before = trace.set_enabled(False)
    try:
        trace.reset_current_thread()
        dispatch()
        assert trace.snapshot_current_thread() == []
    finally:
        trace.set_enabled(before)


def test_the_rings_records_are_in_the_order_recorded(tracing):
    dispatch()
    records = trace.snapshot_current_thread()
    for record in records:
        assert isinstance(record, TraceRecord)
        assert isinstance(record.event, TraceEvent)
        assert isinstance(record.payload, int)
        assert repr(record).startswith("TraceRecord(event=TraceEvent.")
    stamps = [record.tsc for record in records]
    assert stamps == sorted(stamps)


def test_a_reset_empties_the_calling_threads_ring(tracing):
    dispatch()
    trace.reset_current_thread()
    assert trace.snapshot_current_thread() == []


def test_a_flush_writes_one_row_per_event_and_empties_the_ring(tracing, capfd):
    dispatch()
    held = len(trace.snapshot_current_thread())
    capfd.readouterr()
    trace.flush_with_label("py-trace")
    rows = [
        line
        for line in capfd.readouterr().err.splitlines()
        if line.startswith("TRACE,py-trace,")
    ]
    assert len(rows) == held
    assert trace.snapshot_current_thread() == []


def test_a_dump_leaves_the_ring_as_it_was(tracing, capfd):
    dispatch()
    held = len(trace.snapshot_current_thread())
    capfd.readouterr()
    trace.dump_to_stderr("py-dump")
    rows = [
        line
        for line in capfd.readouterr().err.splitlines()
        if line.startswith("TRACE,py-dump,")
    ]
    assert len(rows) == held
    assert len(trace.snapshot_current_thread()) == held


def test_a_worker_flush_request_is_set_and_cleared():
    done = trace.worker_flushes_done()
    trace.request_worker_flush()
    trace.clear_worker_flush_request()
    assert isinstance(done, int)
    assert trace.worker_flushes_done() >= done
