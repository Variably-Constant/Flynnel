"""The job protocol: a kernel's job, driven by its caller on threads of
its own or by drive_serial, returns what the kernel's function returns, to
the bit."""

import array
from concurrent.futures import ThreadPoolExecutor

import pytest

from flynnel import kernels
from flynnel.kernels import BlockError, BlockState, MapOp, ReduceOp, TextTransform, ZipOp

DATA = [((i * 37) % 101) / 7.0 - 5.0 for i in range(50_000)]
OTHER = [x * 0.5 + 1.0 for x in DATA]
TEXT = "".join(
    f"line {i} café ERROR naïve\r\n" if i % 7 == 0 else f"line {i} plain\n"
    for i in range(20_000)
)


def doubles(values):
    return array.array("d", values)


def drive_on_threads(job, workers=4, phase=0):
    """Runs each phase's blocks from `phase` on a thread pool, ends the
    phase, and returns the job's result."""
    with ThreadPoolExecutor(workers) as pool:
        while (count := job.blocks(phase)) is not None:
            list(pool.map(lambda block: job.run(phase, block), range(count)))
            job.end_phase(phase)
            phase += 1
    return job.finish()


def test_array_jobs_driven_on_threads_match_their_kernels():
    assert list(drive_on_threads(kernels.map_job(DATA, MapOp.Square))) == list(
        kernels.map(DATA, MapOp.Square)
    )
    assert list(drive_on_threads(kernels.zip_job(DATA, OTHER, ZipOp.Add))) == list(
        kernels.zip(DATA, OTHER, ZipOp.Add)
    )
    total = drive_on_threads(kernels.reduce_job(DATA, ReduceOp.Sum))
    assert (total.operation, total.count, total.value) == (
        ReduceOp.Sum,
        len(DATA),
        kernels.reduce(DATA, ReduceOp.Sum).value,
    )
    assert list(drive_on_threads(kernels.prefix_sum_job(DATA))) == list(kernels.prefix_sum(DATA))
    assert drive_on_threads(kernels.histogram_job(DATA, 16)).counts == kernels.histogram(DATA, 16).counts
    assert drive_on_threads(kernels.dot_product_job(DATA, OTHER)) == kernels.dot_product(DATA, OTHER)
    assert list(drive_on_threads(kernels.sort_job(DATA, descending=True))) == list(
        kernels.sort(DATA, descending=True)
    )


def test_drive_serial_matches_the_kernel():
    assert list(kernels.drive_serial(kernels.map_job(DATA, MapOp.Abs))) == list(
        kernels.map(DATA, MapOp.Abs)
    )
    assert kernels.drive_serial(kernels.histogram_job([], 4)) is None
    assert list(kernels.drive_serial(kernels.sort_job(DATA))) == sorted(DATA)


def test_an_into_job_writes_its_buffer_when_it_finishes():
    target = doubles([1.0, -2.0, 3.0])
    job = kernels.map_into_job(target, MapOp.Negate)
    assert list(target) == [1.0, -2.0, 3.0]
    assert kernels.drive_serial(job) is None
    assert list(target) == [-1.0, 2.0, -3.0]
    left = doubles([1.0, 2.0])
    assert kernels.drive_serial(kernels.zip_into_job(left, doubles([10.0, 20.0]), ZipOp.Multiply)) is None
    assert list(left) == [10.0, 40.0]
    running = doubles([1.0, 2.0, 3.0])
    assert kernels.drive_serial(kernels.prefix_sum_into_job(running)) is None
    assert list(running) == [1.0, 3.0, 6.0]


def test_a_job_refuses_blocks_run_outside_its_protocol():
    job = kernels.sort_job(DATA)
    assert job.kernel == "sort"
    count = job.blocks(0)
    assert count > 1
    assert job.blocks(1) is None
    assert job.state(0, 0) == BlockState.NotRun
    job.run(0, 0)
    assert job.state(0, 0) == BlockState.Done
    assert job.state(0, count) is None
    with pytest.raises(BlockError, match="already claimed"):
        job.run(0, 0)
    with pytest.raises(BlockError, match="the phase has"):
        job.run(0, count)
    with pytest.raises(BlockError, match="while phase 0 is open"):
        job.run(1, 0)
    with pytest.raises(RuntimeError, match="never ran"):
        job.end_phase(0)
    assert issubclass(BlockError, RuntimeError)
    assert BlockError.__module__ == "flynnel.kernels"


def test_a_job_returns_its_result_once():
    job = kernels.map_job(DATA, MapOp.Square)
    kernels.drive_serial(job)
    with pytest.raises(RuntimeError, match="returns its result only once"):
        job.finish()
    with pytest.raises(RuntimeError, match="returns its result only once"):
        job.blocks(0)
    early = kernels.sort_job(DATA)
    with pytest.raises(RuntimeError, match="phase 0 is open"):
        early.finish()


def test_a_refused_argument_raises_when_the_job_is_made(tmp_path):
    with pytest.raises(ValueError, match="Clamp"):
        kernels.map_job(DATA, MapOp.Clamp)
    with pytest.raises(ValueError, match="Pattern must not be empty"):
        kernels.search_text_job("x", "")
    path = tmp_path / "a.bin"
    path.write_bytes(b"a")
    with pytest.raises(ValueError, match="Manifest"):
        kernels.file_hash_check_job([str(path)], [])


def test_file_jobs_return_rows_from_the_callers_route(tmp_path):
    good = tmp_path / "good.txt"
    good.write_bytes(b"one panic\ntwo\n")
    missing = tmp_path / "missing.txt"
    paths = [str(good), str(missing)]
    lines = drive_on_threads(kernels.file_line_job(paths))
    assert [(m.path, m.lines) for m in lines.rows] == [(str(good), 2)]
    assert [r.path for r in lines.refusals] == [str(missing)]
    assert lines.route == "caller"
    sizes = kernels.drive_serial(kernels.file_byte_job(paths))
    assert [m.bytes for m in sizes.rows] == [14]
    found = kernels.drive_serial(kernels.search_file_job("PANIC", paths, ignore_case=True))
    assert [(m.line_number, m.line) for m in found.rows] == [(1, "one panic")]
    root = kernels.file_hash([str(good)]).rows[0].hash
    checked = kernels.drive_serial(kernels.file_hash_check_job(paths, [root, root]))
    assert [c.is_match for c in checked.rows] == [True, False]
    assert [r.path for r in checked.refusals] == [str(missing)]


def test_one_large_files_hash_job_runs_a_second_phase_of_subtrees(tmp_path):
    big = tmp_path / "big.bin"
    big.write_bytes(bytes((i * 31) % 251 for i in range(3_000_000)))
    job = kernels.file_hash_job([str(big)])
    assert job.blocks(0) == 1
    job.run(0, 0)
    job.end_phase(0)
    assert job.blocks(1) > 1
    hashed = drive_on_threads(job, phase=1)
    assert hashed.rows[0].hash == kernels.file_hash([str(big)]).rows[0].hash


def test_text_jobs_match_the_text_kernels():
    found = drive_on_threads(kernels.search_text_job(TEXT, "ERROR"))
    expected = kernels.search_text(TEXT, "ERROR")
    assert [(m.index, m.byte_index, m.line_number, m.line) for m in found] == [
        (m.index, m.byte_index, m.line_number, m.line) for m in expected
    ]
    measure = kernels.drive_serial(kernels.text_count_job(TEXT, pattern="ERROR"))
    plain = kernels.text_count(TEXT, pattern="ERROR")
    assert (measure.bytes, measure.lines, measure.words, measure.matches) == (
        plain.bytes,
        plain.lines,
        plain.words,
        plain.matches,
    )
    assert drive_on_threads(kernels.split_text_job(TEXT, "ERROR", no_empty=True)) == kernels.split_text(
        TEXT, "ERROR", no_empty=True
    )
    assert kernels.drive_serial(kernels.update_text_job(TEXT, TextTransform.ToUpper)) == TEXT.upper()
    assert kernels.drive_serial(
        kernels.update_text_job(TEXT, TextTransform.Replace, pattern="ERROR", replacement="WARN")
    ) == TEXT.replace("ERROR", "WARN")
