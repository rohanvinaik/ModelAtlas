r"""Inline: the markdown inline reader of the card structure.

`read_inline(card, ranges)` reads the text that the character ranges of `card` hold, joined by a newline
between ranges, into its *visible text* and the `Piece`s that carry it. Inline markup is read and dropped from
the visible text, and never lost: every visible character keeps the source offset it came from.

- `**x**` and `__x__` are strong; `*x*` and `_x_` are em; `***x***` is both. An `_` inside a word is a
  character, not a delimiter. A delimiter that finds no partner, or whose neighbours forbid it (an opener is
  followed by a non-space, a closer is preceded by one), is kept as a character.
- `` `x` `` is code: its characters are kept exactly and carry no further markup.
- `[text](target)` is a link and `![alt](target)` an image: the visible text is the text or the alt, whose
  pieces carry `href` (the target) and, for an image, `image`. Brackets without a `(target)` are characters.
- A backslash before a punctuation character is dropped and the character kept as a character.
- Anything else, HTML included, is characters.

A `Piece` is a maximal run of visible characters that share their marks and sit on consecutive source offsets.
`span` is the run's half-open range in the visible text, `source` its range in `card`, and the two have equal
length, so `card[source[0]:source[1]] == text[span[0]:span[1]]` holds for every piece. `emphasis` lists the
`"strong"` and `"em"` marks around the run, outermost first.

`read_inline(card, ranges, parse=False)` keeps the characters exactly, as one unmarked run per contiguous range.

Bounded: nesting deeper than `_MAX_DEPTH` is read as characters, so no input can exhaust the stack.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib.
"""

from __future__ import annotations

import string
from collections.abc import Sequence
from dataclasses import dataclass

_PUNCTUATION = frozenset(string.punctuation)
_MAX_DEPTH = 24
_EMPHASIS_MARKS = {1: ("em",), 2: ("strong",), 3: ("strong", "em")}


@dataclass(frozen=True)
class Piece:
    """A run of visible characters that share their marks and sit on consecutive source offsets.

    `span` is the run's range in the visible text and `source` its range in the card; both have the same length.
    `emphasis` is the `"strong"` / `"em"` marks around the run, outermost first. `code` marks a code span, `href`
    is the target of the link or image the run is the text of, and `image` marks an image's alt text.
    """

    span: tuple[int, int]
    source: tuple[int, int]
    emphasis: tuple[str, ...] = ()
    code: bool = False
    href: str | None = None
    image: bool = False


# One visible character: (its index in the joined text, its emphasis marks, code, href, image).
_Unit = tuple[int, tuple[str, ...], bool, str | None, bool]


def read_inline(card: str, ranges: Sequence[tuple[int, int]], parse: bool = True) -> tuple[str, tuple[Piece, ...]]:
    """The visible text of `card[a:b]` for each range, joined by newlines, and the pieces that carry it."""
    joined: list[str] = []
    offsets: list[int] = []
    for number, (start, end) in enumerate(ranges):
        if number:
            newline = card.find("\n", ranges[number - 1][1])
            joined.append("\n")
            offsets.append(ranges[number - 1][1] if newline == -1 else newline)
        joined.extend(card[start:end])
        offsets.extend(range(start, end))
    text = "".join(joined)
    if parse:
        units = _Reader(text).read()
    else:
        units = [(index, (), False, None, False) for index in range(len(text))]
    return _pieces(text, offsets, units)


def _pieces(text: str, offsets: list[int], units: list[_Unit]) -> tuple[str, tuple[Piece, ...]]:
    """The visible text of `units` over `text`, and the pieces that carry it."""
    visible = "".join(text[unit[0]] for unit in units)
    pieces: list[Piece] = []
    first = 0
    for position in range(1, len(units) + 1):
        if position < len(units):
            before, after = units[position - 1], units[position]
            if before[1:] == after[1:] and offsets[after[0]] == offsets[before[0]] + 1:
                continue
        if position > first:
            marks = units[first]
            pieces.append(
                Piece(
                    span=(first, position),
                    source=(offsets[marks[0]], offsets[units[position - 1][0]] + 1),
                    emphasis=marks[1],
                    code=marks[2],
                    href=marks[3],
                    image=marks[4],
                )
            )
        first = position
    return visible, tuple(pieces)


class _Reader:
    """Reads the inline markup of one joined text into visible-character units."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.units: list[_Unit] = []

    def read(self) -> list[_Unit]:
        self._read(0, len(self.text), (), None, False, 0)
        return self.units

    def _emit(self, index: int, emphasis: tuple[str, ...], code: bool, href: str | None, image: bool) -> None:
        self.units.append((index, emphasis, code, href, image))

    def _read(
        self, low: int, high: int, emphasis: tuple[str, ...], href: str | None, image: bool, depth: int
    ) -> None:
        text = self.text
        index = low
        while index < high:
            char = text[index]
            if char == "\\" and index + 1 < high and text[index + 1] in _PUNCTUATION:
                self._emit(index + 1, emphasis, False, href, image)
                index += 2
            elif char == "`":
                index = self._code(index, high, emphasis, href, image)
            elif char in "[!" and depth < _MAX_DEPTH:
                index = self._link(index, high, emphasis, href, image, depth)
            elif char in "*_" and depth < _MAX_DEPTH:
                index = self._emphasis(index, high, emphasis, href, image, depth)
            else:
                self._emit(index, emphasis, False, href, image)
                index += 1

    def _run(self, index: int, high: int, char: str) -> int:
        """The index past the run of `char` that starts at `index`."""
        while index < high and self.text[index] == char:
            index += 1
        return index

    def _code(self, index: int, high: int, emphasis: tuple[str, ...], href: str | None, image: bool) -> int:
        """Read the backtick run at `index`: a code span when a run of the same length closes it, else text."""
        text = self.text
        opener_end = self._run(index, high, "`")
        width = opener_end - index
        scan = opener_end
        while scan < high:
            if text[scan] != "`":
                scan += 1
                continue
            run_end = self._run(scan, high, "`")
            if run_end - scan == width:
                for position in range(opener_end, scan):
                    self._emit(position, emphasis, True, href, image)
                return run_end
            scan = run_end
        for position in range(index, opener_end):
            self._emit(position, emphasis, False, href, image)
        return opener_end

    def _bracket_close(self, index: int, high: int) -> int | None:
        """The index of the `]` that closes the `[` at `index`, or None. Escapes and code spans are skipped."""
        text = self.text
        depth = 0
        scan = index
        while scan < high:
            char = text[scan]
            if char == "\\":
                scan += 2
                continue
            if char == "`":
                end = self._run(scan, high, "`")
                close = text.find("`" * (end - scan), end, high)
                scan = end if close == -1 else close + (end - scan)
                continue
            if char == "[":
                depth += 1
            elif char == "]":
                depth -= 1
                if depth == 0:
                    return scan
            scan += 1
        return None

    def _target_close(self, index: int, high: int) -> int | None:
        """The index of the `)` that closes the `(` at `index`, or None. Nested parentheses are balanced."""
        text = self.text
        depth = 0
        scan = index
        while scan < high:
            char = text[scan]
            if char == "\\":
                scan += 2
                continue
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
                if depth == 0:
                    return scan
            scan += 1
        return None

    def _link(
        self, index: int, high: int, emphasis: tuple[str, ...], href: str | None, image: bool, depth: int
    ) -> int:
        """Read `[text](target)` or `![alt](target)` at `index`; otherwise the one character there is text."""
        text = self.text
        is_image = text[index] == "!"
        bracket = index + 1 if is_image else index
        if text[index] == "!" and not (bracket < high and text[bracket] == "["):
            self._emit(index, emphasis, False, href, image)
            return index + 1
        close = self._bracket_close(bracket, high)
        if close is not None and close + 1 < high and text[close + 1] == "(":
            end = self._target_close(close + 1, high)
            if end is not None:
                words = text[close + 2 : end].split()
                target = words[0].strip("<>") if words else ""
                self._read(bracket + 1, close, emphasis, target, image or is_image, depth + 1)
                return end + 1
        self._emit(index, emphasis, False, href, image)
        return index + 1

    def _emphasis(
        self, index: int, high: int, emphasis: tuple[str, ...], href: str | None, image: bool, depth: int
    ) -> int:
        """Read the delimiter run at `index`: emphasis when a closing run partners it, else characters."""
        text = self.text
        char = text[index]
        run_end = self._run(index, high, char)
        width = run_end - index
        opens = run_end < high and not text[run_end].isspace()
        if char == "_" and index > 0 and text[index - 1].isalnum():
            opens = False
        if opens:
            for count in range(min(width, 3), 0, -1):
                found = self._closer(run_end, high, char, count)
                if found is None:
                    continue
                for position in range(index, run_end - count):
                    self._emit(position, emphasis, False, href, image)
                self._read(run_end, found, (*emphasis, *_EMPHASIS_MARKS[count]), href, image, depth + 1)
                return found + count
        for position in range(index, run_end):
            self._emit(position, emphasis, False, href, image)
        return run_end

    def _closer(self, low: int, high: int, char: str, count: int) -> int | None:
        """The start of the first run of `char`, of at least `count`, that closes emphasis opened before `low`."""
        text = self.text
        scan = low
        while scan < high:
            current = text[scan]
            if current == "\\":
                scan += 2
            elif current == "`":
                end = self._run(scan, high, "`")
                close = text.find("`" * (end - scan), end, high)
                scan = end if close == -1 else close + (end - scan)
            elif current == char:
                end = self._run(scan, high, char)
                if scan > low and end - scan >= count and not text[scan - 1].isspace():
                    if char == "*" or end >= high or not text[end].isalnum():
                        return scan
                scan = end
            else:
                scan += 1
        return None
