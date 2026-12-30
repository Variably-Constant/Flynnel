"""The text kernels, against Python's own str methods."""

import pytest

import flynnel
from flynnel import kernels
from flynnel.kernels import TextTransform

# Over 64 KiB, so the kernels split it into several blocks, and not all
# ASCII, so a match's code point index and its UTF-8 byte offset differ.
LOG = "".join(
    f"line {i} café ERROR naïve\r\n" if i % 7 == 0 else f"line {i} plain\n"
    for i in range(20_000)
)


def every_offset(text, pattern):
    """Every position `pattern` starts at in `text`, overlaps included."""
    found = []
    at = text.find(pattern)
    while at != -1:
        found.append(at)
        at = text.find(pattern, at + 1)
    return found


def test_search_text_finds_every_match_by_code_point_and_byte():
    matches = kernels.search_text(LOG, "ERROR")
    assert [m.index for m in matches] == every_offset(LOG, "ERROR")
    lines = LOG.splitlines()
    for m in matches[:50] + matches[-50:]:
        assert LOG[m.index :].startswith("ERROR")
        assert m.byte_index == len(LOG[: m.index].encode())
        assert m.line_number == LOG.count("\n", 0, m.index) + 1
        assert m.line == lines[m.line_number - 1]


def test_overlapping_occurrences_are_each_a_match():
    assert [m.index for m in kernels.search_text("aaaa", "aa")] == [0, 1, 2]


def test_a_match_on_a_last_line_with_no_terminator_has_the_whole_line():
    (m,) = kernels.search_text("first\nlast ERROR", "ERROR")
    assert (m.index, m.byte_index, m.line_number, m.line) == (11, 11, 2, "last ERROR")


def test_text_count_matches_python():
    measure = kernels.text_count(LOG, pattern="ERROR")
    assert measure.bytes == len(LOG.encode())
    assert measure.lines == LOG.count("\n")
    assert measure.words == len(LOG.split())
    assert measure.matches == LOG.count("ERROR")
    unterminated = kernels.text_count("a\nb")
    assert unterminated.lines == 2
    assert unterminated.matches is None


def test_split_text_matches_str_split():
    assert kernels.split_text(LOG, "ERROR") == LOG.split("ERROR")
    assert kernels.split_text("a,,b,", ",") == ["a", "", "b", ""]
    assert kernels.split_text("a,,b,", ",", no_empty=True) == ["a", "b"]
    assert kernels.split_text("", ",") == [""]


def test_update_text_replaces_and_deletes_as_str_replace_does():
    replaced = kernels.update_text(
        LOG, TextTransform.Replace, pattern="ERROR", replacement="WARN"
    )
    assert replaced == LOG.replace("ERROR", "WARN")
    deleted = kernels.update_text(LOG, TextTransform.Replace, pattern="ERROR")
    assert deleted == LOG.replace("ERROR", "")


def test_update_text_maps_case_as_python_does():
    assert kernels.update_text(LOG, TextTransform.ToUpper) == LOG.upper()
    assert kernels.update_text(LOG, TextTransform.ToLower) == LOG.lower()
    # A capital sigma lowers by the letters on both sides of it, so the
    # pieces of a long text must not split a word.
    greek = "ΟΔΟΣ ΚΑΙ ΟΔΟΣ\n" * 6_000
    assert kernels.update_text(greek, TextTransform.ToLower) == greek.lower()


def test_the_argument_refusals_raise_value_error():
    with pytest.raises(ValueError, match="Pattern must not be empty"):
        kernels.search_text("x", "")
    with pytest.raises(ValueError, match="Pattern must not be empty"):
        kernels.text_count("x", pattern="")
    with pytest.raises(ValueError, match="Separator must not be empty"):
        kernels.split_text("x", "")
    with pytest.raises(ValueError, match="Replace needs Pattern"):
        kernels.update_text("x", TextTransform.Replace)


def test_a_str_with_no_utf8_form_raises_before_any_work():
    with pytest.raises(UnicodeEncodeError):
        kernels.search_text("a\ud800b", "a")


def test_a_plan_changes_how_the_blocks_run_and_never_the_result():
    plain = [m.index for m in kernels.search_text(LOG, "ERROR")]
    for plan in (
        flynnel.JobPlan(14, len(LOG), workers=1),
        flynnel.JobPlan(14, len(LOG), workers=4),
    ):
        assert [m.index for m in kernels.search_text(LOG, "ERROR", plan=plan)] == plain
