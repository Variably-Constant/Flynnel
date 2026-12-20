"""The background scope and its stop."""

import array

import pytest

import flynnel
from flynnel import kernels

COUNT = 1_000_000


def numbers():
    return array.array("d", range(COUNT))


def test_a_stop_flag_sets_and_clears():
    flag = flynnel.StopFlag()
    assert flag.is_set() is False
    flag.set()
    assert flag.is_set() is True
    flag.clear()
    assert flag.is_set() is False


def test_work_in_a_scope_with_no_foreground_completes():
    with flynnel.background_scope():
        total = kernels.reduce(numbers(), kernels.ReduceOp.Sum).value
    assert total == float(sum(range(COUNT)))


def test_a_set_flag_stops_the_scopes_dispatch_and_the_pool_runs_on():
    flag = flynnel.StopFlag()
    flag.set()
    with pytest.raises(flynnel.BackgroundStopped):
        with flynnel.background_scope(until=flag):
            kernels.reduce(numbers(), kernels.ReduceOp.Sum)
    assert kernels.reduce(numbers(), kernels.ReduceOp.Sum).value == float(sum(range(COUNT)))


def test_a_cleared_flag_lets_the_scope_finish():
    flag = flynnel.StopFlag()
    with flynnel.background_scope(until=flag):
        total = kernels.reduce(numbers(), kernels.ReduceOp.Sum).value
    assert total == float(sum(range(COUNT)))


def test_an_exception_passes_out_of_the_scope_and_closes_it():
    with pytest.raises(ZeroDivisionError):
        with flynnel.background_scope():
            raise ZeroDivisionError("raised inside the scope")
    flag = flynnel.StopFlag()
    flag.set()
    with flynnel.background_scope(until=flag):
        pass
    assert kernels.reduce(numbers(), kernels.ReduceOp.Sum).value == float(sum(range(COUNT)))


def test_a_background_plan_with_no_foreground_completes():
    plan = flynnel.JobPlan(14, COUNT, background=True)
    total = kernels.reduce(numbers(), kernels.ReduceOp.Sum, plan=plan).value
    assert total == float(sum(range(COUNT)))
