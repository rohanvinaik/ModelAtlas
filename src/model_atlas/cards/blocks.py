r"""Blocks: the markdown structure reader for a model card (markdown with a YAML front-matter header).

`split_card(text)` returns the structural blocks of a card in document order. `line_role` is the
pure per-line decision it rests on, and `Block` is the record both work with.

Lines end at LF ("\n") or CRLF ("\r\n"); a lone CR is content. One leading byte order mark (U+FEFF)
is dropped before splitting: it is an encoding artifact, not content, and the spans index the text
after it. A block's `span` runs from the start of its first line to the end of its last line,
terminators included, so `text == stripped[span[0]:span[1]]` holds for every block, where `stripped`
is the text with that one leading BOM dropped.

`split_card` rules:
- HEADER: a `---` line at position 0, closed by the next `---` line. One block, both fence lines
  included, emitted first. An unclosed leading `---` is not front matter: the text is read as body.
- HEADING: one block per heading line. `level` is its number of `#`.
- ITEM: one block per list-item line.
- CODE: a fence from its opener line to its closer line, both included. The opener is a backtick
  fence (```) or a tilde fence (~~~). The closer is a line of the same marker, with at least as many
  of it as the opener, and nothing else but trailing whitespace. An unclosed fence runs to the end
  of the text.
- TABLE, QUOTE, PROSE: consecutive lines of that role form one block.
- A blank line, or a `---` line outside the front matter (a thematic break), ends the block before it
  and emits no block.
- `path`: the 0-based indices, into the returned list, of the HEADING blocks that enclose the block,
  outermost first. A HEADING first pops every open heading of its own level or deeper, then takes
  the open headings that remain as its path. Every other block takes the open headings as they
  stand. Only HEADING changes the open headings. List nesting is not in `path`.

Accepted limits (bounded): a fence must start at column 0. An indented fence, opener or closer, reads
as TEXT, so an indented closing fence does not close an unindented opener, and the CODE block runs
on. An indented list-continuation line reads as TEXT, so it is a PROSE block of its own rather than
part of its ITEM; its path still names the item's section.

`line_role` recognises only the following literal forms (each one is a generalisation of the
examples in the T-D1 checks; nothing else is recognised):
- FENCE: a line beginning with three backticks or three tildes, outside a code fence. Inside a code
  fence, a line made only of three or more backticks, or only of three or more tildes (trailing
  whitespace ignored), is FENCE: `split_card` then checks its marker and length against the opener.
- FRONT_MATTER_FENCE: a line exactly equal to `---`, outside a code fence. The role carries no
  position, so the caller decides whether it is at the front-matter boundary.
- HEADING: one to six `#` characters followed by a space, outside a code fence.
- BLANK: an empty line or a line of only whitespace, outside a code fence.
- ITEM: a line beginning with `- `, outside a code fence.
- TABLE_ROW: a line beginning with `|`, outside a code fence.
- QUOTE: a line beginning with `>`, outside a code fence.
- TEXT: every other line, and every line inside a code fence that is not a closing FENCE.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

BLOCK_KINDS: frozenset[str] = frozenset({"HEADER", "HEADING", "PROSE", "ITEM", "TABLE", "CODE", "QUOTE"})

_ATX_HEADING = re.compile(r"#{1,6} ")
_CLOSING_FENCE = re.compile(r"(?:`{3,}|~{3,})")
_BOM = "\ufeff"

# A line as (start, end, content): `end` is past its terminator, and `content` has none.
_Line = tuple[int, int, str]
# A block before its path is known, as (kind, start, end, level).
_Raw = tuple[str, int, int, int]
# The block kind each of these roles starts, and the kinds whose consecutive lines merge into one block.
_ROLE_KIND = {"TEXT": "PROSE", "TABLE_ROW": "TABLE", "QUOTE": "QUOTE"}
_MERGED_KINDS = frozenset({"PROSE", "TABLE", "QUOTE"})


@dataclass(frozen=True)
class Block:
    """One structural block of a card.

    `span` is the half-open character range `[start, end)` into the text `split_card` read (the input
    with one leading BOM dropped), so that `text == that_text[span[0]:span[1]]`. `level` is the
    heading depth (1 to 6) for a HEADING and 0 otherwise. `path` is the 0-based indices, into the
    list `split_card` returns, of the HEADING blocks that enclose this block, outermost first (see
    the module docstring).
    """

    kind: str
    text: str
    span: tuple[int, int]
    level: int
    path: tuple[int, ...]


def line_role(line: str, in_code_fence: bool) -> str:
    """The role of one line, given whether the line sits inside a code fence.

    Returns one of "FENCE", "FRONT_MATTER_FENCE", "HEADING", "ITEM", "TABLE_ROW", "QUOTE",
    "BLANK", "TEXT". The checks are in the order of the module docstring.
    """
    if in_code_fence:
        return "FENCE" if _CLOSING_FENCE.fullmatch(line.rstrip()) else "TEXT"
    if line.startswith(("```", "~~~")):
        return "FENCE"
    if line == "---":
        return "FRONT_MATTER_FENCE"
    if _ATX_HEADING.match(line):
        return "HEADING"
    if line.strip() == "":
        return "BLANK"
    if line.startswith("- "):
        return "ITEM"
    if line.startswith("|"):
        return "TABLE_ROW"
    if line.startswith(">"):
        return "QUOTE"
    return "TEXT"


def split_card(text: str) -> list[Block]:
    """The structural blocks of `text`, in document order. The rules are in the module docstring.

    One leading byte order mark is dropped first, and the spans index the text after it.
    """
    if text.startswith(_BOM):
        text = text[len(_BOM) :]
    lines = _split_lines(text)
    raw: list[_Raw] = []
    first = 0
    close = _front_matter_close(lines)
    if close is not None:
        raw.append(("HEADER", lines[0][0], lines[close][1], 0))
        first = close + 1
    _body_blocks(text, lines, first, raw)
    return _with_paths(text, raw)


def _split_lines(text: str) -> list[_Line]:
    """Each line of `text` as (start, end, content). A terminator is LF or CRLF; a lone CR is content."""
    lines: list[_Line] = []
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


def _front_matter_close(lines: list[_Line]) -> int | None:
    """The index of the `---` line closing a leading front matter, or None when there is none."""
    if not lines or line_role(lines[0][2], False) != "FRONT_MATTER_FENCE":
        return None
    for index in range(1, len(lines)):
        if line_role(lines[index][2], False) == "FRONT_MATTER_FENCE":
            return index
    return None


def _fence_close(lines: list[_Line], opener: int) -> int | None:
    """The index of the line closing the fence opened at `opener`, or None if it never closes.

    `line_role` gives a closer's shape: a run of backticks or of tildes, with trailing whitespace
    only. The marker and the length are checked here, against the opener: the closer must use the
    same marker, at least as many times as the opener.
    """
    opening = lines[opener][2]
    marker = opening[0]
    length = len(opening) - len(opening.lstrip(marker))
    for index in range(opener + 1, len(lines)):
        closer = lines[index][2].rstrip()
        # Accepted (bounded): an indented closer is TEXT here, so it does not close the fence.
        if line_role(closer, True) == "FENCE" and closer[0] == marker and len(closer) >= length:
            return index
    return None


def _body_blocks(text: str, lines: list[_Line], first: int, raw: list[_Raw]) -> None:
    """Append the body's blocks from line `first` on. Roles are read outside any fence."""
    index = first
    while index < len(lines):
        start, end, content = lines[index]
        role = line_role(content, False)
        if role == "FENCE":
            close = _fence_close(lines, index)
            code_end = len(text) if close is None else lines[close][1]
            raw.append(("CODE", start, code_end, 0))
            index = len(lines) if close is None else close + 1
            continue
        if role == "HEADING":
            _add(raw, "HEADING", start, end, len(content) - len(content.lstrip("#")))
        elif role == "ITEM":
            _add(raw, "ITEM", start, end, 0)
        elif role in _ROLE_KIND:
            # Accepted (bounded): an indented continuation line is its own PROSE block.
            _add(raw, _ROLE_KIND[role], start, end, 0)
        # BLANK, and a FRONT_MATTER_FENCE outside the front matter (a thematic break), emit nothing.
        index += 1


def _add(raw: list[_Raw], kind: str, start: int, end: int, level: int) -> None:
    """Append a block, or extend the last one when a merged kind continues it with no gap."""
    if kind in _MERGED_KINDS and raw and raw[-1][0] == kind and raw[-1][2] == start:
        raw[-1] = (kind, raw[-1][1], end, level)
    else:
        raw.append((kind, start, end, level))


def _with_paths(text: str, raw: list[_Raw]) -> list[Block]:
    """Turn the raw blocks into Blocks, giving each its path through the open headings."""
    blocks: list[Block] = []
    sections: list[tuple[int, int]] = []  # (level, output index) of each open heading
    for kind, start, end, level in raw:
        if kind == "HEADING":
            while sections and sections[-1][0] >= level:
                sections.pop()
        path = tuple(index for _, index in sections)
        if kind == "HEADING":
            sections.append((level, len(blocks)))
        blocks.append(
            Block(kind=kind, text=text[start:end], span=(start, end), level=level, path=path)
        )
    return blocks
