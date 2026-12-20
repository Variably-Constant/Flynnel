"""The array kernels, against plain Python arithmetic."""

import array
import math
import statistics

import pytest

import flynnel
from flynnel import kernels
from flynnel.kernels import MapOp, ReduceOp, ZipOp

DATA = [((i * 37) % 101) / 7.0 - 5.0 for i in range(10_000)]


def doubles(values):
    return array.array("d", values)


def test_map_answers_a_new_array_and_leaves_its_input():
    source = doubles(DATA)
    squared = kernels.map(source, MapOp.Square)
    assert isinstance(squared, array.array)
    assert squared.typecode == "d"
    assert list(squared) == [x * x for x in DATA]
    assert list(source) == DATA


@pytest.mark.parametrize(
    "op, expected",
    [
        (MapOp.Abs, abs),
        (MapOp.Negate, lambda x: -x),
        (MapOp.Floor, math.floor),
        (MapOp.Ceiling, math.ceil),
        (MapOp.Sqrt, lambda x: math.sqrt(x) if x >= 0 else math.nan),
    ],
)
def test_maps_that_round_exactly_match_python(op, expected):
    got = list(kernels.map(doubles(DATA), op))
    want = [float(expected(x)) for x in DATA]
    for g, w in zip(got, want):
        assert g == w or (math.isnan(g) and math.isnan(w))


def test_map_takes_the_operands_its_operation_needs():
    assert list(kernels.map(doubles([1.0, 5.0, 9.0]), MapOp.Clamp, min=2.0, max=8.0)) == [2.0, 5.0, 8.0]
    assert list(kernels.map(doubles([1.0, 2.0]), MapOp.Scale, factor=3.0)) == [3.0, 6.0]
    assert list(kernels.map(doubles([1.0, 2.0]), MapOp.Offset, addend=0.5)) == [1.5, 2.5]


def test_clamp_without_its_bounds_is_refused():
    with pytest.raises(ValueError):
        kernels.map(doubles([1.0]), MapOp.Clamp)


def test_a_list_crosses_as_well_as_a_buffer():
    assert list(kernels.map([1.0, -2.0], MapOp.Abs)) == [1.0, 2.0]


def test_map_into_writes_the_buffer_it_was_given():
    target = doubles([1.0, -2.0, 3.0])
    assert kernels.map_into(target, MapOp.Negate) is None
    assert list(target) == [-1.0, 2.0, -3.0]


def test_an_in_place_kernel_refuses_a_read_only_buffer_and_a_list():
    with pytest.raises(TypeError):
        kernels.map_into(memoryview(bytes(16)).cast("d"), MapOp.Negate)
    with pytest.raises(TypeError):
        kernels.map_into([1.0], MapOp.Negate)


def test_zip_combines_element_by_element():
    right = [x * 0.5 + 1.0 for x in DATA]
    added = kernels.zip(doubles(DATA), doubles(right), ZipOp.Add)
    assert list(added) == [a + b for a, b in zip(DATA, right)]
    larger = kernels.zip(doubles(DATA), doubles(right), ZipOp.Max)
    assert list(larger) == [max(a, b) for a, b in zip(DATA, right)]


def test_zip_refuses_arrays_of_two_lengths():
    with pytest.raises(ValueError):
        kernels.zip(doubles([1.0, 2.0]), doubles([1.0]), ZipOp.Add)


def test_zip_into_writes_the_left_buffer():
    left = doubles([1.0, 2.0])
    assert kernels.zip_into(left, doubles([10.0, 20.0]), ZipOp.Multiply) is None
    assert list(left) == [10.0, 40.0]


def test_the_reductions_match_python():
    data = doubles(DATA)
    assert kernels.reduce(data, ReduceOp.Min).value == min(DATA)
    assert kernels.reduce(data, ReduceOp.Max).value == max(DATA)
    total = kernels.reduce(data, ReduceOp.Sum)
    assert total.operation == ReduceOp.Sum
    assert total.count == len(DATA)
    assert math.isclose(total.value, math.fsum(DATA), rel_tol=1e-12, abs_tol=1e-9)
    mean = kernels.reduce(data, ReduceOp.Mean).value
    assert math.isclose(mean, math.fsum(DATA) / len(DATA), rel_tol=1e-12, abs_tol=1e-12)
    variance = kernels.reduce(data, ReduceOp.Variance).value
    assert math.isclose(variance, statistics.pvariance(DATA), rel_tol=1e-9)
    matching = kernels.reduce(data, ReduceOp.CountMatching, min=-1.0, max=1.0).value
    assert matching == sum(1 for x in DATA if -1.0 <= x <= 1.0)
    assert kernels.reduce(doubles([1.5, 2.0, -3.0]), ReduceOp.Product).value == -9.0


def test_count_matching_needs_both_bounds():
    with pytest.raises(ValueError, match="CountMatching"):
        kernels.reduce(doubles(DATA), ReduceOp.CountMatching, min=0.0)


def test_an_empty_input_has_a_sum_and_no_mean():
    assert kernels.reduce(doubles([]), ReduceOp.Sum).value == 0.0
    assert kernels.reduce(doubles([]), ReduceOp.Mean).value is None


def test_prefix_sum_is_the_running_total():
    assert list(kernels.prefix_sum(doubles([1.0, 2.0, 3.0, 4.0]))) == [1.0, 3.0, 6.0, 10.0]
    running = kernels.prefix_sum(doubles(DATA))
    assert math.isclose(running[-1], math.fsum(DATA), rel_tol=1e-9, abs_tol=1e-6)
    target = doubles([1.0, 2.0, 3.0, 4.0])
    assert kernels.prefix_sum_into(target) is None
    assert list(target) == [1.0, 3.0, 6.0, 10.0]


def test_a_histogram_counts_every_element_once():
    hist = kernels.histogram(doubles(DATA), 10)
    assert sum(hist.counts) == len(DATA)
    assert (hist.low, hist.high) == (min(DATA), max(DATA))
    assert math.isclose(hist.width, (hist.high - hist.low) / 10)
    bins = hist.bins()
    assert [b.index for b in bins] == list(range(10))
    assert [b.count for b in bins] == hist.counts
    assert bins[0].low == hist.low
    assert math.isclose(bins[-1].high, hist.high)


def test_a_histogram_of_nothing_is_none_and_zero_bins_is_refused():
    assert kernels.histogram(doubles([]), 4) is None
    with pytest.raises(ValueError):
        kernels.histogram(doubles(DATA), 0)


def test_the_dot_product_matches_a_compensated_sum():
    right = [x * 0.25 for x in DATA]
    got = kernels.dot_product(doubles(DATA), doubles(right))
    assert math.isclose(got, math.fsum(a * b for a, b in zip(DATA, right)), rel_tol=1e-9)


def test_sort_ascending_and_descending():
    assert list(kernels.sort(doubles(DATA))) == sorted(DATA)
    assert list(kernels.sort(doubles(DATA), descending=True)) == sorted(DATA, reverse=True)


def test_a_plan_changes_how_the_blocks_run_and_never_the_answer():
    data = doubles(DATA)
    plain = kernels.reduce(data, ReduceOp.Sum).value
    for plan in (
        flynnel.JobPlan(14, len(DATA), workers=1),
        flynnel.JobPlan(14, len(DATA), workers=4),
        flynnel.JobPlan(14, len(DATA), smt=True),
    ):
        assert kernels.reduce(data, ReduceOp.Sum, plan=plan).value == plain
