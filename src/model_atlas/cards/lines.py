r"""Lines: the line and table-row primitives the card structure reader shares.

`split_lines(text)` cuts a text into lines, each as `(start, end, content)`: `end` is past the line's terminator
and `content` has none. A terminator is LF or CRLF; a lone CR is content.

`row_cells(text, start, end)` cuts the table row that occupies `text[start:end]` (no terminator) into its cells,
each as the half-open character range of the cell's content with the surrounding whitespace trimmed. A cell
separator is a `|` that is not escaped: a `|` preceded by an odd run of backslashes is content. A leading and a
trailing separator are dropped, so `| a | b |`, `a | b` and `| a | b` all have two cells. A row of nothing but
one `|` has no cells; `| |` has one empty cell, whose range is empty and sits where its content would begin.

`is_delimiter_row(line)` is the pure decision for the row under a table header: every cell is a run of `-` with
an optional `:` at either end, and the line has a `|` (`---` alone is a thematic break, not a delimiter
row). `delimiter_alignments(line)` reads the alignment of each column of such a row: "left" (`:--`), "right" (`--:`), "center" (`:-:`) or "" (`---`).

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib.
"""

from __future__ import annotations

import re

# A line as (start, end, content): `end` is past its terminator, and `content` has none.
Line = tuple[int, int, str]

_DELIMITER_CELL = re.compile(r":?-+:?")


def split_lines(text: str) -> list[Line]:
    """Each line of `text` as (start, end, content). A terminator is LF or CRLF; a lone CR is content."""
    lines: list[Line] = []
    start = 0
    while start < len(text):
        newline = text.find("\n", start)
        end = len(text) if newline == -1 else newline + 1
        chunk = text[start:end]
        if chunk.endswith("\r\n"):
            content = chunk[:-2]
        elif chunk.endswith("\n"):
            content = chunk[:-1]
        else:
            content = chunk
        lines.append((start, end, content))
        start = end
    return lines


def _separators(text: str, start: int, end: int) -> list[int]:
    """The positions of the unescaped `|` in `text[start:end]`."""
    found: list[int] = []
    backslashes = 0
    for position in range(start, end):
        char = text[position]
        if char == "\\":
            backslashes += 1
            continue
        if char == "|" and backslashes % 2 == 0:
            found.append(position)
        backslashes = 0
    return found


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    """The range of `text[start:end]` without its surrounding whitespace; empty at `start` when all blank."""
    first = start
    while first < end and text[first].isspace():
        first += 1
    if first == end:
        return start, start
    last = end
    while text[last - 1].isspace():
        last -= 1
    return first, last


def row_cells(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """The cell content ranges of the table row `text[start:end]`, in column order."""
    separators = _separators(text, start, end)
    first = start
    while first < end and text[first].isspace():
        first += 1
    last = end
    while last > first and text[last - 1].isspace():
        last -= 1
    if first == last:
        return []
    low, high = first, last
    if separators and separators[0] == first:
        low = first + 1
        separators = separators[1:]
        if low == last:
            return []
    if separators and separators[-1] == last - 1 and last - 1 >= low:
        high = last - 1
        separators = separators[:-1]
    bounds = [low, *[position + 1 for position in separators]]
    ends = [*separators, high]
    return [_trimmed(text, a, b) for a, b in zip(bounds, ends)]


def is_delimiter_row(line: str) -> bool:
    """Whether `line` is the row under a table header: every cell is dashes with optional edge colons."""
    if "|" not in line:
        return False
    cells = row_cells(line, 0, len(line))
    if not cells:
        return False
    return all(_DELIMITER_CELL.fullmatch(line[a:b]) is not None for a, b in cells)


def delimiter_alignments(line: str) -> tuple[str, ...]:
    """The alignment of each column of a delimiter row: "left", "right", "center" or ""."""
    alignments: list[str] = []
    for a, b in row_cells(line, 0, len(line)):
        cell = line[a:b]
        left, right = cell.startswith(":"), cell.endswith(":")
        alignments.append("center" if left and right else "left" if left else "right" if right else "")
    return tuple(alignments)
