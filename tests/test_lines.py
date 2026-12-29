"""Tests for the line and table-row primitives: model_atlas.cards.lines."""

from __future__ import annotations

from model_atlas.cards.lines import delimiter_alignments, is_delimiter_row, row_cells, split_lines


def _cells(row: str) -> list[str]:
    return [row[a:b] for a, b in row_cells(row, 0, len(row))]


def test_split_lines_keeps_exact_offsets_for_lf_crlf_and_a_lone_cr() -> None:
    assert split_lines("a\r\nb\nc\rd") == [(0, 3, "a"), (3, 5, "b"), (5, 8, "c\rd")]
    assert split_lines("") == []


def test_cells_drop_a_leading_and_a_trailing_pipe_and_trim_whitespace() -> None:
    assert _cells("| a |  b  | c |") == ["a", "b", "c"]
    assert _cells("a | b") == ["a", "b"]
    assert _cells("| a | b") == ["a", "b"]
    assert _cells("a | b |") == ["a", "b"]


def test_an_escaped_pipe_is_content_and_a_doubled_backslash_does_not_escape() -> None:
    assert _cells(r"| a\|b | c |") == [r"a\|b", "c"]
    assert _cells("| a\\\\| c |") == ["a\\\\", "c"]


def test_empty_cells_and_degenerate_rows() -> None:
    assert _cells("| | x |") == ["", "x"]
    assert _cells("||") == [""]
    assert row_cells("|", 0, 1) == []
    assert row_cells("   ", 0, 3) == []
    assert _cells("plain") == ["plain"]


def test_cell_ranges_are_absolute_into_the_text() -> None:
    text = "xx| a | bb |"
    assert [text[a:b] for a, b in row_cells(text, 2, len(text))] == ["a", "bb"]
    assert row_cells(text, 2, len(text)) == [(4, 5), (8, 10)]


def test_a_delimiter_row_is_dashes_with_optional_colons_and_a_pipe() -> None:
    assert is_delimiter_row("|---|---|")
    assert is_delimiter_row("--- | :-:")
    assert is_delimiter_row("| :-- | --: |")
    assert not is_delimiter_row("---")
    assert not is_delimiter_row("| a | b |")
    assert not is_delimiter_row("|  |")
    assert not is_delimiter_row("")


def test_alignments_are_read_from_the_colons() -> None:
    assert delimiter_alignments("| :-- | :-: | --: | --- |") == ("left", "center", "right", "")
