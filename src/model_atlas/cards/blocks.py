r"""Blocks: the markdown structure reader for a model card (markdown with a YAML front-matter header).

`split_card(text)` returns the structural blocks of a card in document order. `line_role` is the
pure per-line decision it rests on, and `Block` is the record both work with. The blocks are the first layer
of the card structure (`structure.read_structure`): observations, groups and regions are read from them.

Lines end at LF ("\n") or CRLF ("\r\n"); a lone CR is content. One leading byte order mark (U+FEFF)
is dropped before splitting: it is an encoding artifact, not content, and the spans index the text
after it. A block's `span` runs from the start of its first line to the end of its last line,
terminators included, so `text == stripped[span[0]:span[1]]` holds for every block, where `stripped`
is the text with that one leading BOM dropped.

`split_card` rules:
- HEADER: a `---` line at position 0, closed by the next `---` line. One block, both fence lines
  included, emitted first. An unclosed leading `---` is not front matter: the text is read as body.
- HEADING: one block per ATX heading line (`#` to `######`, up to three spaces of indent). `level` is its
  number of `#`.
- ITEM: one block per list item: a bullet (`-`, `*`, `+`) or an ordered marker (`1.`, `1)`) and a space. The
  item runs on over the immediately following lines that are indented deeper than its marker and are plain text
  (a wrapped item). `marker` is the marker text and `depth` is the number of items open around the item.
- CODE: a fence from its opener line to its closer line, both included. The opener is a backtick
  fence (```) or a tilde fence (~~~), indented or not; `info` is the text after the fence marker. The closer is
  a line of the same marker, with at least as many of it as the opener, and nothing else but whitespace.
  An unclosed fence runs to the end of the text.
- COMMENT: an HTML comment, from the line that opens it (`<!--`) to the line that holds the `-->`, both included;
  an unclosed comment runs to the end of the text.
- TABLE: consecutive rows that begin with `|`, or a header row that holds a `|` with a delimiter row under it
  (`a | b` over `--- | ---`) and the consecutive rows after them that hold a `|`.
- QUOTE, PROSE: consecutive lines of that role form one block.
- A blank line, or a thematic break (`---`, `***`, `___`, `- - -`) outside the front matter, ends the block
  before it and emits no block. A thematic break also closes every open list.
- `path`: the 0-based indices, into the returned list, of the HEADING blocks that enclose the block,
  outermost first. A HEADING first pops every open heading of its own level or deeper, then takes
  the open headings that remain as its path. Every other block takes the open headings as they
  stand. Only HEADING changes the open headings.
- `depth`: the number of ITEM blocks open around the block. An item at an indent less than two past an open
  item's indent closes it; a block does the same. So `- a`, `  - b` is depth 0 then 1, `- a`, `- b` is 0 then 0,
  and an indented paragraph or fence under an item is at the item's depth plus one. A blank line closes
  nothing, so items split by a blank line stay one list.

Accepted limits (bounded): a setext heading (`Title` over `=====`) is PROSE, the underline another block; an
indented code block (four spaces) is not recognised, and an indented line that opens no other block is PROSE;
a paragraph after a blank line that is indented under an item is a block of its own at the item's depth, not
part of the item; HTML other than a comment is read as text, never as structure.

`line_role` recognises only the following literal forms:
- FENCE: a line beginning, after any indent, with three backticks (the rest holding no backtick) or three tildes,
  outside a code fence. Inside a code fence, a line made only of three or more backticks, or only of three or
  more tildes (indent and trailing whitespace ignored), is FENCE: `split_card` then checks its marker and length
  against the opener.
- FRONT_MATTER_FENCE: a line exactly equal to `---`, outside a code fence. The role carries no
  position, so the caller decides whether it is at the front-matter boundary.
- BREAK: a thematic break other than the bare `---`: three or more `-`, `*` or `_`, alone, spaces between.
- HEADING: one to six `#` characters followed by a space, tab or the end of the line, outside a code fence.
- BLANK: an empty line or a line of only whitespace, outside a code fence.
- COMMENT: a line beginning, after any indent, with `<!--`.
- ITEM: a line beginning, after any indent, with a bullet or an ordered marker and a space, outside a code fence.
- TABLE_ROW: a line beginning with `|`, outside a code fence.
- QUOTE: a line beginning with `>`, outside a code fence.
- TEXT: every other line, and every line inside a code fence that is not a closing FENCE.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and `lines`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .lines import Line, is_delimiter_row, split_lines

BLOCK_KINDS: frozenset[str] = frozenset(
    {"HEADER", "HEADING", "PROSE", "ITEM", "TABLE", "CODE", "QUOTE", "COMMENT"}
)

_ATX_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+|$)")
_ATX_CLOSING = re.compile(r"(?:^|[ \t])#+$")
_CLOSING_FENCE = re.compile(r"(?:`{3,}|~{3,})")
_OPENING_FENCE = re.compile(r"[ \t]*(`{3,}|~{3,})(.*)")
_ITEM_PREFIX = re.compile(r"([ \t]*)([-*+]|\d{1,9}[.)])[ \t]+")
_BREAK = re.compile(r" {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})")
_COMMENT_OPEN = re.compile(r"[ \t]{0,3}<!--")
_NUMBER = re.compile(r"[ \t]*(\d+)")
_BOM = "\ufeff"

# A block before its path is known.
_ROLE_KIND = {"TEXT": "PROSE", "TABLE_ROW": "TABLE", "QUOTE": "QUOTE"}
_MERGED_KINDS = frozenset({"PROSE", "TABLE", "QUOTE"})


@dataclass(frozen=True)
class Block:
    """One structural block of a card.

    `span` is the half-open character range `[start, end)` into the text `split_card` read (the input
    with one leading BOM dropped), so that `text == that_text[span[0]:span[1]]`. `level` is the
    heading depth (1 to 6) for a HEADING and 0 otherwise. `path` is the 0-based indices, into the
    list `split_card` returns, of the HEADING blocks that enclose this block, outermost first (see
    the module docstring). `depth` is the number of ITEM blocks open around the block; `marker` is an ITEM's
    list marker ("-", "*", "+", "1." or "1)") and "" for every other kind; `info` is a CODE block's info string
    (the text after the fence marker, stripped) and "" for every other kind.
    """

    kind: str
    text: str
    span: tuple[int, int]
    level: int
    path: tuple[int, ...]
    depth: int = 0
    marker: str = ""
    info: str = ""


@dataclass
class _Raw:
    """A block before its path is known."""

    kind: str
    start: int
    end: int
    level: int = 0
    depth: int = 0
    marker: str = ""
    info: str = ""
    indent: int = 0


def indent_width(line: str) -> int:
    """The width of the whitespace that begins `line`: a space is 1 and a tab is 4."""
    width = 0
    for char in line:
        if char == " ":
            width += 1
        elif char == "\t":
            width += 4
        else:
            break
    return width


def line_role(line: str, in_code_fence: bool) -> str:
    """The role of one line, given whether the line sits inside a code fence.

    Returns one of "FENCE", "FRONT_MATTER_FENCE", "BREAK", "HEADING", "COMMENT", "ITEM", "TABLE_ROW",
    "QUOTE", "BLANK", "TEXT". The checks are in the order of the module docstring.
    """
    if in_code_fence:
        return "FENCE" if _CLOSING_FENCE.fullmatch(line.strip()) else "TEXT"
    opening = _OPENING_FENCE.fullmatch(line)
    if opening is not None and not (opening.group(1)[0] == "`" and "`" in opening.group(2)):
        return "FENCE"
    if line == "---":
        return "FRONT_MATTER_FENCE"
    if _BREAK.fullmatch(line.rstrip()):
        return "BREAK"
    if _ATX_HEADING.match(line):
        return "HEADING"
    if line.strip() == "":
        return "BLANK"
    if _COMMENT_OPEN.match(line):
        return "COMMENT"
    if _ITEM_PREFIX.match(line):
        return "ITEM"
    if line.startswith("|"):
        return "TABLE_ROW"
    if line.startswith(">"):
        return "QUOTE"
    return "TEXT"


def item_prefix(line: str) -> tuple[int, str, int] | None:
    """An item line's `(indent, marker, content_start)`, or None when `line` opens no item.

    `indent` is the width of the whitespace before the marker, `marker` the marker text, and `content_start`
    the index in `line` where the item's content begins.
    """
    match = _ITEM_PREFIX.match(line)
    if match is None:
        return None
    return indent_width(match.group(1)), match.group(2), match.end()


def heading_parts(line: str) -> tuple[int, int, int] | None:
    """An ATX heading line's `(level, content_start, content_end)` in `line`, or None for a non-heading.

    The content is the heading text without the opening `#` run and without a closing `#` run (one that
    follows whitespace), and without surrounding whitespace.
    """
    match = _ATX_HEADING.match(line)
    if match is None:
        return None
    start, end = match.end(), len(line.rstrip())
    if start >= end:
        return len(match.group(1)), end, end
    closing = _ATX_CLOSING.search(line[start:end])
    if closing is not None:
        end = start + closing.start()
        while end > start and line[end - 1] in " \t":
            end -= 1
    return len(match.group(1)), start, end


def fence_info(line: str) -> str:
    """The info string of a fence opener line: the text after the fence marker, stripped."""
    opening = _OPENING_FENCE.fullmatch(line)
    return "" if opening is None else opening.group(2).strip()


def split_card(text: str) -> list[Block]:
    """The structural blocks of `text`, in document order. The rules are in the module docstring.

    One leading byte order mark is dropped first, and the spans index the text after it.
    """
    if text.startswith(_BOM):
        text = text[len(_BOM) :]
    lines = split_lines(text)
    raw: list[_Raw] = []
    first = 0
    close = _front_matter_close(lines)
    if close is not None:
        raw.append(_Raw("HEADER", lines[0][0], lines[close][1]))
        first = close + 1
    _body_blocks(text, lines, first, raw)
    return _with_paths(text, raw)


def _front_matter_close(lines: list[Line]) -> int | None:
    """The index of the `---` line closing a leading front matter, or None when there is none."""
    if not lines or line_role(lines[0][2], False) != "FRONT_MATTER_FENCE":
        return None
    for index in range(1, len(lines)):
        if line_role(lines[index][2], False) == "FRONT_MATTER_FENCE":
            return index
    return None


def _fence_close(lines: list[Line], opener: int) -> int | None:
    """The index of the line closing the fence opened at `opener`, or None if it never closes.

    `line_role` gives a closer's shape: a run of backticks or of tildes, with whitespace only around it.
    The marker and the length are checked here, against the opener: the closer must use the same marker,
    at least as many times as the opener.
    """
    opening = lines[opener][2].lstrip()
    marker = opening[0]
    length = len(opening) - len(opening.lstrip(marker))
    for index in range(opener + 1, len(lines)):
        closer = lines[index][2].strip()
        if line_role(closer, True) == "FENCE" and closer[0] == marker and len(closer) >= length:
            return index
    return None


def _comment_close(lines: list[Line], opener: int) -> int | None:
    """The index of the line holding the `-->` that closes the comment opened at `opener`, or None."""
    content = lines[opener][2]
    if "-->" in content[content.index("<!--") + 4 :]:
        return opener
    for index in range(opener + 1, len(lines)):
        if "-->" in lines[index][2]:
            return index
    return None


def _table_end(lines: list[Line], header: int) -> int | None:
    """For a text line that may head a table without a leading `|`, the index past the table's last row.

    A header row holds a `|` and the line under it is a delimiter row. The table runs on over the following
    lines that are table rows or text with a `|`. None when `header` heads no table.
    """
    if "|" not in lines[header][2] or header + 1 >= len(lines) or not is_delimiter_row(lines[header + 1][2]):
        return None
    end = header + 2
    while end < len(lines):
        role = line_role(lines[end][2], False)
        if role == "TABLE_ROW" or (role == "TEXT" and "|" in lines[end][2]):
            end += 1
        else:
            break
    return end


def _body_blocks(text: str, lines: list[Line], first: int, raw: list[_Raw]) -> None:
    """Append the body's blocks from line `first` on. Roles are read outside any fence."""
    open_items: list[int] = []  # the indent of each open item, outermost first
    index = first
    while index < len(lines):
        start, end, content = lines[index]
        role = line_role(content, False)
        indent = indent_width(content)
        if role in ("BLANK", "BREAK", "FRONT_MATTER_FENCE"):
            # Blank: no block, no list closed. A break outside the front matter closes every list.
            if role != "BLANK":
                open_items.clear()
            index += 1
            continue
        if role == "TEXT" and raw and raw[-1].kind == "ITEM" and raw[-1].end == start and indent > raw[-1].indent:
            raw[-1].end = end  # a wrapped item: the line continues the item above it
            index += 1
            continue
        while open_items and open_items[-1] + 2 > indent:
            open_items.pop()
        depth = len(open_items)
        if role == "FENCE":
            close = _fence_close(lines, index)
            code_end = len(text) if close is None else lines[close][1]
            raw.append(_Raw("CODE", start, code_end, depth=depth, info=fence_info(content)))
            index = len(lines) if close is None else close + 1
            continue
        if role == "COMMENT":
            close = _comment_close(lines, index)
            comment_end = len(text) if close is None else lines[close][1]
            raw.append(_Raw("COMMENT", start, comment_end, depth=depth))
            index = len(lines) if close is None else close + 1
            continue
        if role == "ITEM" and _interrupts_nothing(content, raw, start):
            prefix = item_prefix(content)
            assert prefix is not None  # the role is ITEM
            raw.append(_Raw("ITEM", start, end, depth=depth, marker=prefix[1], indent=prefix[0]))
            open_items.append(prefix[0])
        elif role == "HEADING":
            level = heading_parts(content)
            raw.append(_Raw("HEADING", start, end, level=0 if level is None else level[0], depth=depth))
        elif role == "TEXT" and (table_end := _table_end(lines, index)) is not None:
            raw.append(_Raw("TABLE", start, lines[table_end - 1][1], depth=depth))
            index = table_end
            continue
        else:
            # An ordered line that cannot interrupt a paragraph is plain text.
            kind = _ROLE_KIND["TEXT" if role == "ITEM" else role]
            _add(raw, kind, start, end, depth)
        index += 1


def _interrupts_nothing(content: str, raw: list[_Raw], start: int) -> bool:
    """Whether the item line `content` may open an item here.

    An ordered line directly under a paragraph opens an item only when it counts from 1: `2019. Then` in a
    wrapped paragraph is text. A bullet, or an ordered line anywhere else, always opens an item.
    """
    prefix = item_prefix(content)
    if prefix is None:
        return False
    if prefix[1][0].isdigit() and raw and raw[-1].kind == "PROSE" and raw[-1].end == start:
        number = _NUMBER.match(content)
        return number is not None and int(number.group(1)) == 1
    return True


def _add(raw: list[_Raw], kind: str, start: int, end: int, depth: int) -> None:
    """Append a block, or extend the last one when a merged kind continues it with no gap at the same depth."""
    last = raw[-1] if raw else None
    if kind in _MERGED_KINDS and last is not None and last.kind == kind and last.end == start and last.depth == depth:
        last.end = end
    else:
        raw.append(_Raw(kind, start, end, depth=depth))


def _with_paths(text: str, raw: list[_Raw]) -> list[Block]:
    """Turn the raw blocks into Blocks, giving each its path through the open headings."""
    blocks: list[Block] = []
    sections: list[tuple[int, int]] = []  # (level, output index) of each open heading
    for piece in raw:
        if piece.kind == "HEADING":
            while sections and sections[-1][0] >= piece.level:
                sections.pop()
        path = tuple(index for _, index in sections)
        if piece.kind == "HEADING":
            sections.append((piece.level, len(blocks)))
        blocks.append(
            Block(
                kind=piece.kind,
                text=text[piece.start : piece.end],
                span=(piece.start, piece.end),
                level=piece.level,
                path=path,
                depth=piece.depth,
                marker=piece.marker,
                info=piece.info,
            )
        )
    return blocks
