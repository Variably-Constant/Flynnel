"""WebAssembly functions that Python calls once, for every number of an array,
and in a copy of their module with a memory of its own."""

import array
import base64
import threading
import time
from decimal import Decimal

import pytest

import flynnel
from flynnel.backend.wasm import WasmBackend, WasmType

# A module that exports its memory and these functions:
#   add     (i32, i32) -> i32
#   divide  (i32, i32) -> i32, which fails for a division by zero
#   square  (i64) -> i64
#   half    (f64) -> f64
#   both    (i64, f32) -> (i64, f32), which returns its arguments
#   scale   (i32 at, i32 count, f64 factor), which multiplies the f64 numbers
#           from byte `at` by the factor
#   wide    () -> v128
MODULE = base64.b64decode(
    "AGFzbQEAAAABIgZgAn9/AX9gAX4BfmABfAF8YAJ+fQJ+fWADf398AGAAAXsDCAcAAAECAwQFBQMB"
    "AAEHPwgGbWVtb3J5AgADYWRkAAAGZGl2aWRlAAEGc3F1YXJlAAIEaGFsZgADBGJvdGgABAVzY2Fs"
    "ZQAFBHdpZGUABgpvBwcAIAAgAWoLBwAgACABbQsHACAAIAB+Cw4AIABEAAAAAAAA4D+iCwYAIAAg"
    "AQsqAAJAA0AgAUUNASAAIAArAwAgAqI5AwAgAEEIaiEAIAFBAWshAQwACwsLFAD9DAEAAAAAAAAA"
    "AgAAAAAAAAAL"
)

WASM = WasmBackend()
ADD = WASM.register_kernel("add", MODULE)
DIVIDE = WASM.register_kernel("divide", MODULE)
SQUARE = WASM.register_kernel("square", MODULE)
HALF = WASM.register_kernel("half", MODULE)
BOTH = WASM.register_kernel("both", MODULE)
SCALE = WASM.register_kernel("scale", MODULE)


def test_a_backend_has_the_number_it_was_made_with():
    assert WASM.device_id == 0
    assert WasmBackend(device_id=7).device_id == 7


def test_a_signature_gives_the_types_of_a_function():
    signature = WASM.signature(BOTH)
    assert signature.parameters == [WasmType.I64, WasmType.F32]
    assert signature.results == [WasmType.I64, WasmType.F32]
    assert WASM.signature(SCALE).parameters == [WasmType.I32, WasmType.I32, WasmType.F64]
    assert WASM.signature(SCALE).results == []


def test_a_handle_has_the_name_of_its_function_and_belongs_to_its_backend():
    assert ADD.name == "add"
    assert repr(ADD) == "<flynnel.KernelHandle of add>"
    other = WasmBackend()
    for call in other.call, other.call_arrays, other.signature, other.instance:
        with pytest.raises(ValueError, match="the kernel add was registered with another backend"):
            call(ADD)


def test_a_module_or_function_that_cannot_be_used_gives_the_reason():
    with pytest.raises(flynnel.BackendError, match="compile failed"):
        WASM.register_kernel("add", b"\1\2\3")
    with pytest.raises(flynnel.BackendError, match="absent.*not found"):
        WASM.register_kernel("absent", MODULE)
    with pytest.raises(flynnel.BackendError, match="returns"):
        WASM.register_kernel("wide", MODULE)


def test_a_call_returns_what_the_function_returns():
    assert WASM.call(ADD, 3, 4) == 7
    assert WASM.call(SQUARE, 2**31) == 2**62
    assert WASM.call(HALF, 5) == 2.5
    assert WASM.call(BOTH, -9, 0.5) == (-9, 0.5)
    assert WASM.call(SCALE, 0, 0, 1.0) is None


def test_a_call_takes_a_number_of_any_type_that_fits():
    for three in 3, 3.0, Decimal(3):
        assert WASM.call(ADD, three, 4) == 7
    assert WASM.call(ADD, True, 4) == 5
    assert WASM.call(SQUARE, -(2**31)) == 2**62
    assert WASM.call(HALF, 2**64) == 2.0**63


def test_integers_are_signed_unless_unsigned_is_requested():
    assert WASM.call(ADD, 2**32 - 1, 0) == -1
    assert WASM.call(ADD, -1, 0, unsigned=True) == 2**32 - 1
    assert WASM.call(BOTH, 2**64 - 1, 0) == (-1, 0.0)
    assert WASM.call(BOTH, -1, 0, unsigned=True) == (2**64 - 1, 0.0)
    signed = WASM.call_arrays(ADD, [-2, -1], 0)
    assert (signed.typecode, list(signed)) == ("i", [-2, -1])
    unsigned = WASM.call_arrays(ADD, [-2, -1], 0, unsigned=True)
    assert (unsigned.typecode, list(unsigned)) == ("I", [2**32 - 2, 2**32 - 1])
    unsigned = WASM.call_arrays(SQUARE, [1, 2], unsigned=True)
    assert (unsigned.typecode, list(unsigned)) == ("Q", [1, 4])


def test_arguments_that_do_not_fit_the_function_are_refused():
    with pytest.raises(ValueError, match="argument 2: 2.5 does not fit into an i32"):
        WASM.call(ADD, 1, 2.5)
    with pytest.raises(ValueError, match="argument 1: 4294967296 does not fit into an i32"):
        WASM.call(ADD, 2**32, 1)
    for number in 2**64, -(2**63) - 1:
        with pytest.raises(ValueError, match="argument 1: .* does not fit into 64 bits"):
            WASM.call(SQUARE, number)
    for wrong in None, "12", {}:
        with pytest.raises(TypeError, match="argument 1: "):
            WASM.call(HALF, wrong)
        with pytest.raises(TypeError, match="argument 1: "):
            WASM.call_arrays(HALF, wrong)
    with pytest.raises(TypeError, match="the function add takes 2 arguments, and was given 1"):
        WASM.call(ADD, 1)
    with pytest.raises(TypeError, match="the function square takes 1 argument, and was given 2"):
        WASM.call_arrays(SQUARE, [1, 2], [3, 4])
    for numbers in [1, 2], range(3), array.array("i", [1]):
        with pytest.raises(TypeError, match="argument 2 is an array.*WasmBackend.call_arrays"):
            WASM.call(ADD, 1, numbers)


def test_an_error_of_the_function_gives_its_reason():
    with pytest.raises(flynnel.BackendError, match="divide by zero"):
        WASM.call(DIVIDE, 1, 0)
    assert WASM.call(DIVIDE, 84, 2) == 42


def test_calls_for_an_array_return_the_results_in_order():
    numbers = array.array("q", range(1, 20_001))
    squares = WASM.call_arrays(SQUARE, numbers)
    assert isinstance(squares, array.array)
    assert squares.typecode == "q"
    assert list(squares) == [number * number for number in numbers]


@pytest.mark.parametrize("code", "bBhHiIlLqQfd")
def test_an_array_of_any_type_of_number_becomes_the_type_of_the_parameter(code):
    numbers = array.array(code, [2, 5, 120])
    assert list(WASM.call_arrays(SQUARE, numbers)) == [4, 25, 14400]
    halves = WASM.call_arrays(HALF, numbers)
    assert (halves.typecode, list(halves)) == ("d", [1.0, 2.5, 60.0])
    every_second = memoryview(numbers)[::2]
    assert list(WASM.call_arrays(SQUARE, every_second)) == [4, 14400]


def test_other_sequences_of_numbers_are_read_too():
    assert list(WASM.call_arrays(SQUARE, [3, 5])) == [9, 25]
    assert list(WASM.call_arrays(SQUARE, range(3))) == [0, 1, 4]
    assert list(WASM.call_arrays(SQUARE, (3, 4.0, Decimal(5)))) == [9, 16, 25]
    assert list(WASM.call_arrays(HALF, [1, 2.5])) == [0.5, 1.25]
    # A float64 cannot hold the second number. The result has its lowest 64 bits.
    assert list(WASM.call_arrays(SQUARE, [1.0, 2**53 + 1])) == [1, 2**54 + 1]
    # An int64 cannot hold the second number, and an uint64 can.
    assert list(WASM.call_arrays(SQUARE, [1, 2**63 + 1])) == [1, 1]


def test_each_parameter_takes_an_array_or_one_number_for_all_calls():
    sums = WASM.call_arrays(ADD, range(1, 4), array.array("d", [10, 20, 30]))
    assert (sums.typecode, list(sums)) == ("i", [11, 22, 33])
    assert list(WASM.call_arrays(ADD, 5, [1, 2, 3])) == [6, 7, 8]
    assert list(WASM.call_arrays(ADD, 5, 6)) == [11]
    assert list(WASM.call_arrays(SQUARE, [])) == []
    assert WASM.call_arrays(HALF, []).typecode == "d"


def test_calls_run_under_a_plan():
    plan = flynnel.JobPlan(8, 1000, per_item_ns=50_000)
    assert list(WASM.call_arrays(SQUARE, range(1000), plan=plan))[-1] == 999 * 999


def test_the_first_call_that_failed_is_named():
    divisors = [1] * 1000
    divisors[400] = divisors[700] = 0
    with pytest.raises(flynnel.BackendError, match="(?s)call 400: .*divide by zero"):
        WASM.call_arrays(DIVIDE, 1, divisors)


def test_arrays_that_do_not_fit_the_function_are_refused():
    with pytest.raises(
        ValueError, match="argument 1: 2.5, the number at position 1, does not fit into an i64"
    ):
        WASM.call_arrays(SQUARE, array.array("d", [1, 2.5]))
    with pytest.raises(
        ValueError, match="argument 1: the number at position 1: 2.5 does not fit into an i64"
    ):
        WASM.call_arrays(SQUARE, [1, 2.5])
    with pytest.raises(TypeError, match="argument 1: the number at position 2: "):
        WASM.call_arrays(SQUARE, [1, 2, None])
    with pytest.raises(TypeError, match="argument 1: the number at position 0: "):
        WASM.call_arrays(SQUARE, [[1, 2], [3, 4]])
    with pytest.raises(flynnel.BackendError, match="different lengths"):
        WASM.call_arrays(ADD, [1, 2, 3], [1, 2])
    with pytest.raises(flynnel.BackendError, match=r"returns \(i64, f32\).*needs one number"):
        WASM.call_arrays(BOTH, [1, 2], 1)


def test_calls_in_the_background_stop_for_foreground_work():
    flag = flynnel.StopFlag()
    flag.set()
    with pytest.raises(flynnel.BackgroundStopped):
        with flynnel.background_scope(until=flag):
            WASM.call_arrays(SQUARE, range(1000))

    numbers = array.array("q", range(100_000))
    finished = threading.Event()

    def call_in_the_foreground():
        while not finished.is_set():
            WASM.call_arrays(SQUARE, numbers)

    foreground = threading.Thread(target=call_in_the_foreground)
    foreground.start()
    try:
        plan = flynnel.JobPlan(8, len(numbers), background=True)
        latest = time.monotonic() + 60
        with pytest.raises(flynnel.BackgroundStopped):
            while time.monotonic() < latest:
                WASM.call_arrays(SQUARE, numbers, plan=plan)
    finally:
        finished.set()
        foreground.join()


def test_a_copy_of_a_module_takes_an_array_through_its_memory():
    copy = WASM.instance(SCALE)
    assert copy.memory_bytes() == 65536
    numbers = array.array("d", range(1000))
    assert copy.write(16, numbers) is None
    assert copy.call("scale", 16, 1000, 2.5) is None
    assert copy.read(16, numbers) is None
    assert list(numbers) == [number * 2.5 for number in range(1000)]
    assert copy.signature("add").parameters == [WasmType.I32, WasmType.I32]
    assert copy.call("add", -1, 0, unsigned=True) == 2**32 - 1

    # Another copy has a memory of its own.
    fresh = array.array("d", [1.0])
    WASM.instance(SCALE).read(16 + 8, fresh)
    assert list(fresh) == [0.0]


def test_a_copy_reads_and_writes_every_type_and_every_second_number():
    copy = WASM.instance(SCALE)
    for code in "bBhHiIlLqQfd":
        written = array.array(code, [1, 2, 3, 4])
        copy.write(0, written)
        read = array.array(code, [0, 0, 0, 0])
        copy.read(0, read)
        assert read == written
        copy.write(0, memoryview(written)[::2])
        copy.read(0, memoryview(read)[1::2])
        assert list(read) == [1, 1, 3, 3]
    copy.write(0, b"\1\0\0\0")
    number = array.array("i", [0])
    copy.read(0, number)
    assert list(number) == [1]


def test_a_copy_gives_the_reason_for_what_it_cannot_do():
    copy = WASM.instance(SCALE)
    two = array.array("d", [1, 2])
    for transfer in copy.write, copy.read:
        with pytest.raises(
            flynnel.BackendError, match="16 bytes from byte 65528 of a memory of 65536 bytes"
        ):
            transfer(65528, two)
        for untyped in [1, 2], 3, None:
            with pytest.raises(TypeError, match="an array that states the type of its numbers"):
                transfer(0, untyped)
    with pytest.raises(TypeError, match="read-only"):
        copy.read(0, bytes(8))
    with pytest.raises(flynnel.BackendError, match="absent.*not found"):
        copy.call("absent")
    with pytest.raises(flynnel.BackendError, match="absent.*not found"):
        copy.signature("absent")
    with pytest.raises(TypeError, match="argument 2 is an array.*WasmInstance.write"):
        copy.call("scale", 0, [1, 2], 1.0)
    with pytest.raises(flynnel.BackendError, match="divide by zero"):
        copy.call("divide", 1, 0)
    assert copy.call("divide", 84, 2) == 42


def test_numpy_arrays_and_numbers_are_taken_as_they_are():
    numpy = pytest.importorskip("numpy")
    table = numpy.arange(6, dtype="int16").reshape(2, 3)
    assert list(WASM.call_arrays(SQUARE, table)) == [0, 1, 4, 9, 16, 25]
    assert list(WASM.call_arrays(SQUARE, table.T)) == [0, 9, 1, 16, 4, 25]
    assert list(WASM.call_arrays(HALF, table.astype(">f8"))) == [0, 0.5, 1, 1.5, 2, 2.5]
    assert WASM.call(ADD, numpy.int64(3), numpy.float32(4)) == 7
    assert numpy.asarray(WASM.call_arrays(SQUARE, table)).dtype == "int64"
    copy = WASM.instance(SCALE)
    copy.write(0, table)
    back = numpy.zeros((2, 3), dtype="int16")
    copy.read(0, back)
    assert (back == table).all()
