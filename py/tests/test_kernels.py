"""The array kernels, against plain Python arithmetic."""

import array
import ctypes
import math
import statistics
import sys
import threading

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


@pytest.mark.parametrize("code", "bBhHiIlLqQfd")
def test_an_array_of_any_type_of_number_is_read(code):
    numbers = array.array(code, [1, 2, 120])
    assert list(kernels.map(numbers, MapOp.Square)) == [1.0, 4.0, 14400.0]
    every_second = memoryview(numbers)[::2]
    assert list(kernels.map(every_second, MapOp.Square)) == [1.0, 14400.0]


@pytest.mark.parametrize("code", "hiqfd")
def test_an_array_that_starts_at_an_odd_address_is_read(code):
    numbers = array.array(code, [1, 2, 120])
    memory = memoryview(b"x" + numbers.tobytes())[1:].cast(code)
    assert list(kernels.map(memory, MapOp.Square)) == [1.0, 4.0, 14400.0]


def test_bytes_and_other_sequences_of_numbers_are_read():
    for numbers in (bytes([1, 2, 200]), (1, 2.0, True + 199), range(1, 201, 199)):
        squares = list(kernels.map(numbers, MapOp.Square))
        assert squares == [float(n) ** 2 for n in numbers]


@pytest.mark.parametrize("order", [ctypes.c_double.__ctype_be__, ctypes.c_double.__ctype_le__])
def test_an_array_in_either_byte_order_is_read(order):
    numbers = (order * 3)(1.5, 2.5, 300.0)
    assert list(kernels.map(numbers, MapOp.Negate)) == [-1.5, -2.5, -300.0]
    numpy = pytest.importorskip("numpy")
    numbers = numpy.array([1.5, 2.5, 300.0], dtype=">f8" if order is ctypes.c_double.__ctype_be__ else "<f8")
    assert list(kernels.map(numbers, MapOp.Negate)) == [-1.5, -2.5, -300.0]


@pytest.mark.parametrize("dtype", ["int16", "<f8", ">f8", "float16", "bool"])
def test_a_table_is_read_row_after_row(dtype):
    numpy = pytest.importorskip("numpy")
    table = numpy.array([[1, 0, 1], [0, 1, 0]], dtype=dtype)
    assert list(kernels.map(table, MapOp.Negate)) == [-1.0, 0.0, -1.0, 0.0, -1.0, 0.0]
    assert list(kernels.map(table.T, MapOp.Negate)) == [-1.0, 0.0, 0.0, -1.0, -1.0, 0.0]


def test_an_in_place_kernel_refuses_numbers_in_the_other_byte_order():
    numpy = pytest.importorskip("numpy")
    other = ">f8" if sys.byteorder == "little" else "<f8"
    numbers = numpy.array([1.5, 2.5], dtype=other)
    with pytest.raises((TypeError, BufferError)):
        kernels.map_into(numbers, MapOp.Negate)
    assert numbers.tolist() == [1.5, 2.5]


def test_a_value_that_is_no_array_of_numbers_is_refused():
    for value in ("12", ["one"], 5, None, memoryview(b"ab").cast("c")):
        with pytest.raises(TypeError, match="expected an array or a sequence of numbers"):
            kernels.map(value, MapOp.Square)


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


@pytest.mark.parametrize("count", [10_000, 40_000])
def test_sort_ascending_and_descending(count):
    # One worker sorts fewer than 16,384 numbers. The workers divide a longer
    # array into ranges of values.
    numbers = [((i * 7919) % 30_011) / 7.0 for i in range(count)]
    assert list(kernels.sort(doubles(numbers))) == sorted(numbers)
    assert list(kernels.sort(doubles(numbers), descending=True)) == sorted(numbers, reverse=True)


def test_sort_puts_every_nan_above_every_number():
    # A NaN has a sign too. A result that an x86-64 processor cannot
    # calculate is a NaN with a minus sign.
    numbers = doubles([2.0, -math.nan, math.inf, math.nan, -1.0])
    ascending = list(kernels.sort(numbers))
    assert ascending[:3] == [-1.0, 2.0, math.inf]
    assert all(math.isnan(x) for x in ascending[3:])
    descending = list(kernels.sort(numbers, descending=True))
    assert all(math.isnan(x) for x in descending[:2])
    assert descending[2:] == [math.inf, 2.0, -1.0]


def test_a_calculation_leaves_the_array_it_reads():
    left = doubles(DATA)
    right = doubles([x * 0.25 for x in DATA])
    kernels.reduce(left, ReduceOp.Variance)
    kernels.histogram(left, 10)
    kernels.dot_product(left, right)
    kernels.dot_product(left, left)
    kernels.zip(left, right, ZipOp.Multiply)
    kernels.sort(left)
    assert list(left) == DATA
    assert list(right) == [x * 0.25 for x in DATA]


def test_an_in_place_kernel_reads_an_operand_that_shares_its_memory():
    numbers = doubles(DATA)
    kernels.zip_into(numbers, numbers, ZipOp.Add)
    assert list(numbers) == [x + x for x in DATA]

    numbers = doubles(DATA)
    view = memoryview(numbers)
    kernels.zip_into(view[1:], view[:-1], ZipOp.Subtract)
    assert numbers[0] == DATA[0]
    assert list(numbers[1:]) == [b - a for a, b in zip(DATA, DATA[1:])]


def test_an_in_place_kernel_changes_every_second_number():
    numbers = doubles(DATA)
    kernels.map_into(memoryview(numbers)[::2], MapOp.Negate)
    assert list(numbers) == [-x if i % 2 == 0 else x for i, x in enumerate(DATA)]


def test_a_background_dispatch_calculates_the_same():
    background = flynnel.JobPlan(14, len(DATA), background=True)
    data = doubles(DATA)
    assert kernels.reduce(data, ReduceOp.Sum, plan=background).value == kernels.reduce(data, ReduceOp.Sum).value
    target, expected = doubles(DATA), doubles(DATA)
    kernels.prefix_sum_into(target, plan=background)
    kernels.prefix_sum_into(expected)
    assert target == expected
    with flynnel.background_scope():
        kernels.zip_into(data, data, ZipOp.Add)
    assert list(data) == [x + x for x in DATA]


@pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(),
    reason="without a GIL, another thread can write at any time",
)
def test_no_other_thread_writes_while_an_array_is_read():
    count = 100_000
    ones, twos = doubles([1.0]) * count, doubles([2.0]) * count
    numbers = doubles(ones)
    stop = threading.Event()

    def rewrite():
        while not stop.is_set():
            numbers[:] = twos
            numbers[:] = ones

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    writer = threading.Thread(target=rewrite)
    writer.start()
    try:
        sums = {kernels.reduce(numbers, ReduceOp.Sum).value for _ in range(300)}
    finally:
        stop.set()
        writer.join()
        sys.setswitchinterval(interval)
    assert sums <= {count * 1.0, count * 2.0}


def test_sort_puts_every_nan_above_every_number():
    # A NaN has a sign too. A result that an x86-64 processor cannot
    # calculate is a NaN with a minus sign.
    numbers = doubles([2.0, -math.nan, math.inf, math.nan, -1.0])
    ascending = list(kernels.sort(numbers))
    assert ascending[:3] == [-1.0, 2.0, math.inf]
    assert all(math.isnan(x) for x in ascending[3:])
    descending = list(kernels.sort(numbers, descending=True))
    assert all(math.isnan(x) for x in descending[:2])
    assert descending[2:] == [math.inf, 2.0, -1.0]


def test_a_plan_changes_how_the_blocks_run_and_never_the_answer():
    data = doubles(DATA)
    plain = kernels.reduce(data, ReduceOp.Sum).value
    for plan in (
        flynnel.JobPlan(14, len(DATA), workers=1),
        flynnel.JobPlan(14, len(DATA), workers=4),
        flynnel.JobPlan(14, len(DATA), smt=True),
    ):
        assert kernels.reduce(data, ReduceOp.Sum, plan=plan).value == plain
