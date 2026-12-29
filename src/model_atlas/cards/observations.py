r"""Observations: each block's visible text and exact structural evidence (the Story Engine's source_observations).

`read_observations(card, blocks)` reads each block of `card` (the text `split_card` read the blocks from) into one
`Observation`, in block order: the block's *visible text* with the markup that only structured it removed, the
pieces of that text (`inline.Piece`), and the list context the block sits in.

What is visible, by kind:
- PROSE: each line with its surrounding whitespace removed, the lines joined by a newline.
- HEADING: the heading text, without the `#` run before it and without a closing `#` run.
- ITEM: the item's text, without its marker; a wrapped item's later lines with their indent removed.
- QUOTE: the quoted lines, without their `>` markers.
- These four are read as inline markdown (`inline.read_inline`): emphasis, code and links become the marks of
  pieces, never characters of the text.
- HEADER: the YAML between the fences. CODE: the lines between the fences, exactly. COMMENT: the text between
  `<!--` and `-->`. TABLE: the rows, exactly. These four are kept exactly, with no inline reading; a table's
  cells are read by `tables.read_table`.

Every visible character keeps its source offset: for each piece, `card[source[0]:source[1]]` is
`text[span[0]:span[1]]`. `Observation.source_span(start, end)` carries a range of the visible text to the card.
An `Anchor(block, span)` is a range of one block's visible text, the evidence a region names.

List context. `item_path` is the block indices of the ITEM blocks around the block, outermost first, ending with
the block itself when it is an ITEM. `list_path` is the id of the list each of those items belongs to, in the
same order; a list's id is the block index of its first item. Items are in one list when they are siblings under
the same parent item (or none), use the same marker family (one bullet character, or one ordered delimiter),
and nothing but a blank line stands between them; a block that closes the list's depth ends the list.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `blocks`, `inline`
and `lines`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block, heading_parts, item_prefix
from .inline import Piece, read_inline
from .lines import split_lines

_INLINE_KINDS = frozenset({"PROSE", "HEADING", "ITEM", "QUOTE"})


@dataclass(frozen=True)
class Anchor:
    """A range of one block's visible text. `block` indexes the block list and `span` the observation's text."""

    block: int
    span: tuple[int, int]


@dataclass(frozen=True)
class Observation:
    """One block's visible text, its pieces and its list context.

    `kind` is the block's kind and `heading_level` is the depth of a HEADING (None for any other kind).
    `content` is the card range from the first to the last visible character's line content: the whole
    range the visible text was read from. `item_path` and `list_path` are described in the module docstring.
    """

    block: int
    kind: str
    heading_level: int | None
    list_path: tuple[int, ...]
    item_path: tuple[int, ...]
    text: str
    content: tuple[int, int]
    pieces: tuple[Piece, ...]

    def source_offset(self, index: int) -> int:
        """The card offset of the visible character at `index`. The index must be within the text."""
        for piece in self.pieces:
            if piece.span[0] <= index < piece.span[1]:
                return piece.source[0] + index - piece.span[0]
        raise IndexError(index)

    def source_span(self, start: int, end: int) -> tuple[int, int]:
        """The card range of the visible range `[start, end)`; empty at the start character's offset if empty."""
        if start >= end:
            return (self.content[1],) * 2 if start >= len(self.text) else (self.source_offset(start),) * 2
        return self.source_offset(start), self.source_offset(end - 1) + 1

    def anchor(self) -> Anchor:
        """The anchor of the whole visible text."""
        return Anchor(self.block, (0, len(self.text)))


def read_observations(card: str, blocks: list[Block]) -> tuple[Observation, ...]:
    """One observation per block, in block order. `card` is the text the blocks' spans index."""
    scopes = _list_scopes(blocks)
    observations: list[Observation] = []
    for index, block in enumerate(blocks):
        ranges = content_ranges(card, block)
        text, pieces = read_inline(card, ranges, parse=block.kind in _INLINE_KINDS)
        list_path, item_path = scopes[index]
        observations.append(
            Observation(
                block=index,
                kind=block.kind,
                heading_level=block.level if block.kind == "HEADING" else None,
                list_path=list_path,
                item_path=item_path,
                text=text,
                content=(ranges[0][0], ranges[-1][1]) if ranges else (block.span[0], block.span[0]),
                pieces=pieces,
            )
        )
    return tuple(observations)


def content_ranges(card: str, block: Block) -> list[tuple[int, int]]:
    """The card range of each line's content in `block`, as the module docstring says each kind is read."""
    lines = [
        (start + block.span[0], content)
        for start, _, content in split_lines(card[block.span[0] : block.span[1]])
    ]
    ranges: list[tuple[int, int]] = []
    if block.kind == "HEADER":
        inner = lines[1:-1] if len(lines) > 1 else []
        return [(start, start + len(content)) for start, content in inner]
    if block.kind == "CODE":
        return _code_ranges(lines)
    if block.kind == "COMMENT":
        return _comment_ranges(lines)
    if block.kind == "TABLE":
        return [(start, start + len(content)) for start, content in lines]
    for number, (start, content) in enumerate(lines):
        low, high = 0, len(content.rstrip())
        if block.kind == "HEADING":
            parts = heading_parts(content)
            low, high = (0, 0) if parts is None else (parts[1], parts[2])
        elif block.kind == "ITEM" and number == 0:
            prefix = item_prefix(content)
            low = 0 if prefix is None else prefix[2]
        elif block.kind == "QUOTE":
            low = _quote_start(content)
        else:
            low = len(content) - len(content.lstrip())
        ranges.append((start + low, start + max(low, high)))
    return ranges


def _quote_start(content: str) -> int:
    """The index in a quote line past its `>` markers and the one space after each."""
    index = len(content) - len(content.lstrip())
    while index < len(content) and content[index] == ">":
        index += 1
        if index < len(content) and content[index] in " \t":
            index += 1
    return index


def _code_ranges(lines: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """The lines between a code fence's opener and its closer; to the end when the fence is unclosed."""
    opener = lines[0][1].lstrip()
    marker = opener[0]
    length = len(opener) - len(opener.lstrip(marker))
    closer = lines[-1][1].strip()
    closed = len(lines) > 1 and set(closer) == {marker} and len(closer) >= length
    inner = lines[1:-1] if closed else lines[1:]
    return [(start, start + len(content)) for start, content in inner]


def _comment_ranges(lines: list[tuple[int, str]]) -> list[tuple[int, int]]:
    """The comment's lines without the `<!--` that opens it and the `-->` that closes it."""
    ranges: list[tuple[int, int]] = []
    for number, (start, content) in enumerate(lines):
        low = content.index("<!--") + 4 if number == 0 else 0
        high = len(content)
        if number == len(lines) - 1:
            close = content.rfind("-->")
            if close >= low:
                high = close
        ranges.append((start + low, start + high))
    return ranges


def _family(marker: str) -> str:
    """The list family of a marker: its bullet character, or `ordered` and its delimiter."""
    return f"ordered{marker[-1]}" if marker[0].isdigit() else marker


def _list_scopes(blocks: list[Block]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """For each block, its `(list_path, item_path)`. The module docstring says what they are."""
    scopes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    open_items: list[int] = []
    list_of: dict[int, int] = {}  # an item's block index -> the id of its list
    lists: dict[int, tuple[int, str, int | None]] = {}  # depth -> (list id, family, parent item)
    for index, block in enumerate(blocks):
        del open_items[block.depth :]
        for depth in [depth for depth in lists if depth > block.depth or (depth == block.depth and block.kind != "ITEM")]:
            del lists[depth]
        if block.kind == "ITEM":
            parent = open_items[-1] if open_items else None
            family = _family(block.marker)
            current = lists.get(block.depth)
            if current is None or current[1] != family or current[2] != parent:
                current = (index, family, parent)
                lists[block.depth] = current
            list_of[index] = current[0]
            path = (*open_items, index)
        else:
            path = tuple(open_items)
        scopes.append((tuple(list_of[item] for item in path), path))
        if block.kind == "ITEM":
            open_items.append(index)
    return scopes

