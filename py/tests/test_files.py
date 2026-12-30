"""The file kernels: a row for each path that read and a refusal for each
that did not, in input order, against the files' own contents and
BLAKE3's published roots."""

import os
import pathlib
import subprocess
import sys

import pytest

import flynnel
from flynnel import kernels
from flynnel.kernels import RefusalId

# BLAKE3's published roots: of no bytes, and of b"abc".
EMPTY_ROOT = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
ABC_ROOT = "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"


def write(directory, name, data):
    path = directory / name
    path.write_bytes(data)
    return str(path)


def test_file_line_counts_each_file_in_input_order(tmp_path):
    paths = [
        write(tmp_path, "two.txt", b"a\nb\n"),
        write(tmp_path, "open.txt", b"a\r\nb"),
        write(tmp_path, "empty.txt", b""),
    ]
    answer = kernels.file_line(paths)
    assert [(m.path, m.lines, m.bytes) for m in answer.rows] == [
        (paths[0], 2, 4),
        (paths[1], 2, 4),
        (paths[2], 0, 0),
    ]
    assert answer.refusals == []
    assert answer.route == "workers"


def test_file_byte_reads_the_length_and_counts_no_lines(tmp_path):
    path = write(tmp_path, "five.txt", b"1\n2\n3")
    (row,) = kernels.file_byte([path]).rows
    assert (row.path, row.lines, row.bytes) == (path, 0, 5)


def test_an_unreadable_path_is_a_refusal_and_the_rest_are_still_read(tmp_path):
    good = write(tmp_path, "good.txt", b"x\n")
    missing = str(tmp_path / "missing.txt")
    later = write(tmp_path, "later.txt", b"y\nz\n")
    answer = kernels.file_line([good, missing, later])
    assert [m.path for m in answer.rows] == [good, later]
    (refusal,) = answer.refusals
    assert refusal.path == missing
    assert refusal.id == RefusalId.Unreadable
    assert refusal.id.as_str() == "FlynnelUnreadable"
    assert refusal.message.startswith(f"{missing} could not be read: ")


def test_search_file_returns_each_matching_line(tmp_path):
    first = write(tmp_path, "a.txt", b"one\r\nTwo panic\nthree")
    second = write(tmp_path, "b.txt", b"panic\n")
    answer = kernels.search_file("PANIC", [first, second], ignore_case=True)
    assert [(m.path, m.line_number, m.line) for m in answer.rows] == [
        (first, 2, "Two panic"),
        (second, 1, "panic"),
    ]
    assert kernels.search_file("PANIC", [first, second]).rows == []


def test_an_empty_pattern_is_refused_as_an_argument(tmp_path):
    path = write(tmp_path, "a.txt", b"a")
    with pytest.raises(ValueError, match="Pattern must not be empty"):
        kernels.search_file("", [path])


def test_a_path_like_crosses_as_its_str(tmp_path):
    path = tmp_path / "p.txt"
    path.write_bytes(b"1\n")
    (row,) = kernels.file_line([pathlib.Path(path)]).rows
    assert row.path == str(path)


def test_no_paths_give_no_rows_and_no_route():
    answer = kernels.file_line([])
    assert (answer.rows, answer.refusals, answer.route) == ([], [], None)


def test_file_hash_returns_the_published_roots(tmp_path):
    paths = [write(tmp_path, "empty.bin", b""), write(tmp_path, "abc.bin", b"abc")]
    rows = kernels.file_hash(paths).rows
    assert [(h.path, h.hash, h.bytes) for h in rows] == [
        (paths[0], EMPTY_ROOT, 0),
        (paths[1], ABC_ROOT, 3),
    ]
    assert kernels.file_hash_streamed(paths[1]).hash == ABC_ROOT


def test_a_large_file_hashes_alike_split_and_streamed(tmp_path):
    data = bytes((i * 31) % 251 for i in range(3_000_000))
    big = write(tmp_path, "big.bin", data)
    small = write(tmp_path, "abc.bin", b"abc")
    # One file alone is split across the workers by BLAKE3's own tree; two
    # files stream through one hasher each; file_hash_streamed reads on the
    # calling thread.
    (split,) = kernels.file_hash([big]).rows
    streamed = kernels.file_hash([big, small]).rows[0]
    alone = kernels.file_hash_streamed(big)
    assert split.hash == streamed.hash == alone.hash
    assert split.bytes == len(data)


def test_file_hash_streamed_raises_for_an_unreadable_file(tmp_path):
    with pytest.raises(OSError, match="could not be read"):
        kernels.file_hash_streamed(str(tmp_path / "missing.bin"))


def test_a_manifest_check_includes_an_unreadable_file_as_a_failing_row(tmp_path):
    good = write(tmp_path, "abc.bin", b"abc")
    wrong = write(tmp_path, "wrong.bin", b"abd")
    missing = str(tmp_path / "missing.bin")
    answer = kernels.file_hash_check(
        [good, wrong, missing], [ABC_ROOT.upper(), ABC_ROOT, ABC_ROOT]
    )
    checks = answer.rows
    assert [(c.path, c.is_match) for c in checks] == [
        (good, True),
        (wrong, False),
        (missing, False),
    ]
    assert checks[0].expected == ABC_ROOT
    assert checks[0].actual == ABC_ROOT
    assert checks[2].actual is None
    assert [r.path for r in answer.refusals] == [missing]


def test_a_manifest_of_another_length_is_refused(tmp_path):
    good = write(tmp_path, "abc.bin", b"abc")
    with pytest.raises(ValueError, match="Manifest"):
        kernels.file_hash_check([good], [])


def hash_in_a_child(path, smt_as_io):
    """file_hash(use_io_pool=True) in a fresh interpreter, which checks once
    whether it has an IO pool, with FLYNNEL_SCHED_SMT_AS_IO set or removed.
    Returns the route, the warnings raised and the root."""
    env = dict(os.environ)
    env.pop("FLYNNEL_SCHED_SMT_AS_IO", None)
    if smt_as_io:
        env["FLYNNEL_SCHED_SMT_AS_IO"] = "1"
    script = (
        "import sys, warnings\n"
        "from flynnel import kernels\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        "    answer = kernels.file_hash([sys.argv[1]], use_io_pool=True)\n"
        "print(answer.route)\n"
        "print(len(caught), caught[0].category.__name__ if caught else '-')\n"
        "print(answer.rows[0].hash)\n"
    )
    done = subprocess.run(
        [sys.executable, "-I", "-c", script, path],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    return done.stdout.split("\n")[:3]


def test_a_hash_requested_on_a_missing_io_pool_warns_and_runs_on_the_workers(tmp_path):
    path = write(tmp_path, "abc.bin", b"abc")
    assert hash_in_a_child(path, smt_as_io=False) == ["workers", "1 RuntimeWarning", ABC_ROOT]


def test_a_hash_on_the_io_pool_returns_the_same_root(tmp_path):
    path = write(tmp_path, "abc.bin", b"abc")
    assert hash_in_a_child(path, smt_as_io=True) == ["io_pool", "0 -", ABC_ROOT]


def test_the_tally_is_the_modules_warning():
    assert kernels.refusal_tally(0, 3) is None
    assert kernels.refusal_tally(1, 2) == (
        "1 of 2 input(s) could not be read; each one has an error record above"
    )


def test_a_plan_changes_how_the_files_are_read_and_never_the_result(tmp_path):
    paths = [write(tmp_path, f"{i}.txt", b"line\n" * i) for i in range(1, 9)]
    plain = [(m.lines, m.bytes) for m in kernels.file_line(paths).rows]
    for plan in (
        flynnel.JobPlan(3, len(paths), workers=1),
        flynnel.JobPlan(3, len(paths), workers=4),
    ):
        assert [(m.lines, m.bytes) for m in kernels.file_line(paths, plan=plan).rows] == plain
