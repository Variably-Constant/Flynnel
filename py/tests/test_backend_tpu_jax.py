"""JAX functions that Python calls, where a Python of the PATH can import JAX,
and the error where none can."""

import array

import pytest

import flynnel
from flynnel.backend.tpu_jax import TpuJaxBackend, replies_unclaimed
from flynnel.backend.wasm import WasmBackend

SAME = "def same(count, a): return a"
SCALE = "def scale(count, numbers, factor): return numbers * factor"


@pytest.fixture(scope="module")
def jax():
    try:
        return TpuJaxBackend(device_id=7)
    except flynnel.BackendError as error:
        assert "no Python with JAX on PATH: python3: " in str(error)
        pytest.skip(str(error))


def floats(*numbers):
    return array.array("f", numbers)


def test_a_missing_python_gives_the_reason(monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(flynnel.BackendError, match="^no Python with JAX on PATH: python3: .*; python: "):
        TpuJaxBackend()


def test_a_backend_names_its_devices(jax):
    assert jax.device_id == 7
    assert len(jax.devices()) > 0
    assert replies_unclaimed() == 0


def test_a_call_takes_arrays_and_numbers_and_returns_an_array(jax):
    scale = jax.register_kernel("scale", SCALE)
    assert scale.name == "scale"
    [scaled] = jax.call(scale, 3, floats(1, 2, 3), 2.5)
    assert isinstance(scaled, memoryview)
    assert (scaled.format, scaled.shape, scaled.tolist()) == ("f", (3,), [2.5, 5.0, 7.5])
    [doubled] = jax.call(scale, 3, array.array("i", [1, 2, 3]), 2)
    assert (doubled.format, doubled.tolist()) == ("i", [2, 4, 6])


@pytest.mark.parametrize("code", "bBhHiIf")
def test_an_array_returns_with_the_type_it_was_sent_with(jax, code):
    same = jax.register_kernel("same", SAME)
    [numbers] = jax.call(same, 0, array.array(code, [1, 0, 1]))
    assert (numbers.format, numbers.tolist()) == (code, [1, 0, 1])


def test_one_number_returns_as_a_number(jax):
    same = jax.register_kernel("same", SAME)
    for number in 0.5, -3, 2**31 - 1, True:
        [returned] = jax.call(same, 0, number)
        assert returned == number
        assert type(returned) is type(number)


def test_a_function_can_use_the_count_and_return_several_arrays(jax):
    source = "def two(count, table):\n    return table.sum(axis=0), jnp.arange(count) > 1"
    two = jax.register_kernel("two", source)
    table = memoryview(floats(1, 2, 3, 4, 5, 6)).cast("B").cast("f", (2, 3))
    sums, flags = jax.call(two, 4, table)
    assert sums.tolist() == [5.0, 7.0, 9.0]
    assert (flags.format, flags.tolist()) == ("?", [False, False, True, True])
    none = jax.register_kernel("none", "def none(count): return None")
    assert jax.call(none, 0) == []


def test_arrays_have_the_shape_that_jax_gives_them(jax):
    turn = jax.register_kernel("turn", "def turn(count, table): return table.T")
    table = memoryview(floats(1, 2, 3, 4, 5, 6)).cast("B").cast("f", (2, 3))
    [turned] = jax.call(turn, 0, table)
    assert turned.shape == (3, 2)
    assert turned.tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert turned[2, 1] == 6.0
    empty = jax.register_kernel("empty", "def empty(count): return jnp.ones((count, 3))")
    [ones] = jax.call(empty, 2)
    assert ones.shape == (2, 3)
    [nothing] = jax.call(empty, 0)
    assert nothing.tolist() == []


def test_numpy_reads_the_results_and_its_arrays_are_taken(jax):
    numpy = pytest.importorskip("numpy")
    source = """
def distances(count, points):
    difference = points[:, None, :] - points[None, :, :]
    return jnp.sqrt((difference ** 2).sum(axis=-1))
"""
    distances = jax.register_kernel("distances", source)
    points = numpy.array([[0, 0], [3, 4], [6, 8]], dtype="float32")
    [table] = jax.call(distances, len(points), points)
    assert numpy.asarray(table).tolist() == [[0, 5, 10], [5, 0, 5], [10, 5, 0]]
    same = jax.register_kernel("same", SAME)
    [turned] = jax.call(same, 0, points.T)
    assert (numpy.asarray(turned) == points.T).all()
    [half] = jax.call(same, 0, numpy.float16([0.5, 2]))
    assert numpy.asarray(half).dtype == "float16"
    [scalar] = jax.call(same, 0, numpy.float32(0.25))
    assert scalar == 0.25


def test_arguments_without_a_type_are_refused(jax):
    same = jax.register_kernel("same", SAME)
    for untyped in [1.0, 2.0], "text", (1,):
        with pytest.raises(TypeError, match="argument 1: .* does not state the type"):
            jax.call(same, 0, untyped)
    with pytest.raises(TypeError, match="argument 2: "):
        jax.call(same, 0, 1, None)
    with pytest.raises(ValueError, match="argument 1: .* does not fit into 64 bits"):
        jax.call(same, 0, 2**64)
    with pytest.raises(TypeError, match="argument 1: .*format '>f8'|argument 1: .*format '>d'"):
        numpy = pytest.importorskip("numpy")
        jax.call(same, 0, numpy.zeros(2, dtype=">f8"))
    # JAX's integers have 32 bits by default.
    with pytest.raises(flynnel.BackendError, match="OverflowError.*2147483648"):
        jax.call(same, 0, 2**31)
    with pytest.raises(flynnel.BackendError, match="float64.*array of float32.*jax_enable_x64"):
        jax.call(same, 0, array.array("d", [1, 2]))


def test_an_error_of_the_function_gives_its_reason_and_the_next_call_runs(jax):
    scale = jax.register_kernel("scale", SCALE)
    with pytest.raises(flynnel.BackendError, match="TypeError"):
        jax.call(scale, 0, floats(1, 2, 3), floats(1, 2, 3, 4))
    half = jax.register_kernel("half", "def half(count, a): return a.astype(jnp.bfloat16)")
    with pytest.raises(flynnel.BackendError, match="bfloat16.*astype"):
        jax.call(half, 0, 1.0)
    assert jax.call(scale, 0, 4, 5) == [20]


def test_source_that_cannot_be_used_gives_the_reason(jax):
    with pytest.raises(flynnel.BackendError, match="absent"):
        jax.register_kernel("absent", "def other(count): return 1")
    with pytest.raises(flynnel.BackendError, match="SyntaxError"):
        jax.register_kernel("broken", "def broken(count) return 1")


def test_a_handle_belongs_to_its_backend(jax):
    same = jax.register_kernel("same", SAME)
    with pytest.raises(ValueError, match="the kernel same was registered with another backend"):
        WasmBackend().call(same, 1)


def test_the_source_can_turn_on_64_bit_numbers():
    # The setting holds for a whole Python process, so this one is the test's own.
    try:
        wide = TpuJaxBackend()
    except flynnel.BackendError as error:
        pytest.skip(str(error))
    source = "jax.config.update('jax_enable_x64', True)\ndef twice(count, a): return a + a"
    twice = wide.register_kernel("twice", source)
    [sums] = wide.call(twice, 0, array.array("d", [0.1, 0.2]))
    assert (sums.format, sums.tolist()) == ("d", [0.2, 0.4])
    [sums] = wide.call(twice, 0, array.array("q", [2**32]))
    assert (sums.format, sums.tolist()) == ("q", [2**33])
