r"""Regions: the bounded structural candidates of a card (the Story Engine's source_regions).

`read_regions(blocks, observations, groups, runs)` returns the card's regions in order of their first block. A
region is a stretch of blocks that the card's own structure sets apart, with the blocks that introduce it. A
region assigns no semantic role: that is the section table's and the readers' work.

A `Region` has: `id`; `kind`; `extent`, the half-open range of block indices; `span`, the card range of those
blocks; `introducer`, the `Anchor`s of the text that introduces it (empty when nothing does); `groups`, the ids of
the groups it covers; `item`, the `ItemRef` of an ITEM_INTRODUCTION; and `enclosing_sections`, the ids of the
sections that enclose it, outermost first. The kinds:

- FRONT_MATTER: the HEADER block. Id `front-matter`.
- NATIVE_SECTION: a heading and every block after it up to the next heading of the same or a shallower level.
  Introducer: the heading. Id `section:<n>`, `n` the heading's block index.
- STYLED_SECTION: a paragraph that is wholly emphasised (`**Default settings**`) and introduces nothing else, with
  every block after it up to the next such paragraph or heading. Introducer: the paragraph. Id
  `styled-section:<n>`.
- LIST: one LIST group. LIST_RUN: a run of lists. TABLE: one TABLE group. CODE: one CODE block (a usage
  snippet, a configuration, a download command). Ids `region:<group id>`, `region:<run id>`, `region:<group id>`
  and `code:<n>`. Introducer: the block right before it when that block is a heading, wholly emphasised text, or
  text ending in a colon; for a block inside an item the block before may also be that item. Otherwise none.
- ITEM_INTRODUCTION: an item whose text begins with a lead-in (`**Developed by:**`, `temperature:`), covering the
  item and everything nested in it. Introducer: the lead-in. Id `item-introduction:<group id>:<block>`. The
  lead-in is the leading emphasised text when that ends in `.`, `:`, `?`, `!` or a dash (or when the item
  has several blocks and is all emphasis), and otherwise the text up to the first colon, if it begins with a
  letter and is followed by space and more text. An item that is all emphasis in one block has no lead-in.

The Story Engine's FRAGMENT_HEADING and LIST_SUBSECTION have no counterpart: a card is one fragment, and a
paragraph between two items ends the list, so no list holds a label inside it.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `blocks`, `groups` and
`observations`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block
from .groups import Group, GroupItem, Run
from .observations import Anchor, Observation

_LEAD_IN_ENDINGS = (".", ":", "?", "!", "\u2013", "\u2014")
_STYLED_LEVEL = 7


@dataclass(frozen=True)
class ItemRef:
    """The item an ITEM_INTRODUCTION is about: its group's id and its ITEM block's index."""

    group: str
    block: int


@dataclass(frozen=True)
class Region:
    """One region of the card. The module docstring says what each field holds."""

    id: str
    kind: str
    extent: tuple[int, int]
    span: tuple[int, int]
    introducer: tuple[Anchor, ...] = ()
    groups: tuple[str, ...] = ()
    item: ItemRef | None = None
    enclosing_sections: tuple[str, ...] = ()


def read_regions(
    blocks: list[Block],
    observations: tuple[Observation, ...],
    groups: tuple[Group, ...],
    runs: tuple[Run, ...],
) -> tuple[Region, ...]:
    """The regions of the card, in order of their extent, kind and id."""
    made: list[Region] = []

    def region(
        ident: str,
        kind: str,
        extent: tuple[int, int],
        introducer: tuple[Anchor, ...] = (),
        groups: tuple[str, ...] = (),
        item: ItemRef | None = None,
    ) -> None:
        span = (blocks[extent[0]].span[0], blocks[extent[1] - 1].span[1])
        made.append(Region(ident, kind, extent, span, introducer, groups, item))

    if blocks and blocks[0].kind == "HEADER":
        region("front-matter", "FRONT_MATTER", (0, 1))
    headings = [index for index, block in enumerate(blocks) if block.kind == "HEADING"]
    for index in headings:
        level = blocks[index].level
        end = next((later for later in headings if later > index and blocks[later].level <= level), len(blocks))
        region(f"section:{index}", "NATIVE_SECTION", (index, end), introducer=(observations[index].anchor(),))
    for group in groups:
        kind = "LIST" if group.kind == "LIST" else "TABLE"
        introducer = _introducer(blocks, observations, group.extent[0], group.parent_item)
        region(f"region:{group.id}", kind, group.extent, introducer=introducer, groups=(group.id,))
    for run in runs:
        parent = next(group.parent_item for group in groups if group.id == run.groups[0])
        introducer = _introducer(blocks, observations, run.extent[0], parent)
        region(f"region:{run.id}", "LIST_RUN", run.extent, introducer=introducer, groups=run.groups)
    for index, block in enumerate(blocks):
        if block.kind == "CODE":
            path = observations[index].item_path
            introducer = _introducer(blocks, observations, index, path[-1] if path else None)
            region(f"code:{index}", "CODE", (index, index + 1), introducer=introducer)
    for group in groups:
        for position, item in enumerate(group.items):
            lead_in = _lead_in(observations[item.block], item)
            if lead_in is not None:
                end = group.items[position + 1].block if position + 1 < len(group.items) else group.extent[1]
                region(
                    f"item-introduction:{group.id}:{item.block}",
                    "ITEM_INTRODUCTION",
                    (item.block, end),
                    introducer=(lead_in,),
                    groups=(group.id,),
                    item=ItemRef(group.id, item.block),
                )
    introduced = {anchor.block for found in made if found.kind in {"LIST", "LIST_RUN", "TABLE", "CODE"} for anchor in found.introducer}
    styled = [
        index
        for index, observation in enumerate(observations)
        if _is_styled(observation) and index not in introduced
    ]
    boundaries = sorted({*styled, *headings})
    for index in styled:
        end = next((later for later in boundaries if later > index), len(blocks))
        region(f"styled-section:{index}", "STYLED_SECTION", (index, end), introducer=(observations[index].anchor(),))
    return _enclosed(made, blocks)


def _emphasised(observation: Observation) -> bool:
    """Whether the observation has text and every piece of its non-blank text is emphasised."""
    texts = [(piece, observation.text[piece.span[0] : piece.span[1]]) for piece in observation.pieces]
    solid = [piece for piece, text in texts if text.strip()]
    return bool(solid) and all(piece.emphasis for piece in solid)


def _is_styled(observation: Observation) -> bool:
    """Whether the observation is a paragraph outside any item that is wholly emphasised."""
    return observation.kind == "PROSE" and not observation.item_path and _emphasised(observation)


def _introducer(
    blocks: list[Block], observations: tuple[Observation, ...], first: int, parent_item: int | None
) -> tuple[Anchor, ...]:
    """The anchors of the block right before `first` when it introduces what starts there, else ()."""
    if first == 0:
        return ()
    before = observations[first - 1]
    if blocks[first - 1].kind == "ITEM" and first - 1 != parent_item:
        return ()
    if before.kind == "HEADING" or _emphasised(before) or before.text.rstrip().endswith(":"):
        return (before.anchor(),)
    return ()


def _lead_in(observation: Observation, item: GroupItem) -> Anchor | None:
    """The anchor of an item's lead-in, or None. The module docstring says what a lead-in is."""
    text, pieces = observation.text, observation.pieces
    solid = [piece for piece in pieces if text[piece.span[0] : piece.span[1]].strip()]
    everything_emphasised = all(
        piece.emphasis or not text[piece.span[0] : piece.span[1]].strip() for piece in pieces
    )
    if len(item.blocks) == 1 and solid and everything_emphasised:
        return None
    if solid and solid[0].emphasis:
        end = solid[0].span[1]
        for piece in pieces[pieces.index(solid[0]) + 1 :]:
            if piece.emphasis or not text[piece.span[0] : piece.span[1]].strip():
                end = piece.span[1]
            else:
                break
        low, high = _trim(text, 0, end)
        if text[low:high].endswith(_LEAD_IN_ENDINGS):
            return Anchor(observation.block, (low, high))
        if everything_emphasised and len(item.blocks) > 1:
            return Anchor(observation.block, (low, high))
    return _colon_prefix(observation)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """The range `[start, end)` of `text` without its surrounding whitespace."""
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _colon_prefix(observation: Observation) -> Anchor | None:
    """The anchor of the text up to the first colon, when a lead-in follows the rules of the module docstring.

    The colon is the first one outside quotes, parentheses, brackets and code.
    """
    text = observation.text
    code = {i for piece in observation.pieces if piece.code for i in range(*piece.span)}
    quote = False
    paren = bracket = 0
    colon = None
    for index, char in enumerate(text):
        if index in code:
            continue
        if char == '"':
            quote = not quote
        elif quote:
            continue
        elif char == "(":
            paren += 1
        elif char == ")":
            paren = max(0, paren - 1)
        elif char == "[":
            bracket += 1
        elif char == "]":
            bracket = max(0, bracket - 1)
        elif char == ":" and paren == 0 and bracket == 0:
            colon = index
            break
    if colon is None:
        return None
    low, high = _trim(text, 0, colon + 1)
    if low == high or not text[low].isalpha():
        return None
    if colon + 1 >= len(text) or not text[colon + 1].isspace() or not text[colon + 1 :].strip():
        return None
    return Anchor(observation.block, (low, high))


def _enclosed(made: list[Region], blocks: list[Block]) -> tuple[Region, ...]:
    """The regions, sorted, each with the ids of the sections that enclose it."""
    sections = [found for found in made if found.kind in {"NATIVE_SECTION", "STYLED_SECTION"}]

    def level(section: Region) -> int:
        return blocks[section.extent[0]].level if section.kind == "NATIVE_SECTION" else _STYLED_LEVEL

    regions: list[Region] = []
    for found in made:
        containing = [
            section
            for section in sections
            if found.kind != "FRONT_MATTER"
            and section is not found
            and section.extent != found.extent
            and section.extent[0] <= found.extent[0]
            and section.extent[1] >= found.extent[1]
            and not (found.kind == "NATIVE_SECTION" and section.kind == "NATIVE_SECTION" and level(section) >= level(found))
        ]
        containing.sort(key=lambda section: (level(section), section.extent[0]))
        regions.append(
            Region(
                found.id,
                found.kind,
                found.extent,
                found.span,
                found.introducer,
                found.groups,
                found.item,
                tuple(section.id for section in containing),
            )
        )
    regions.sort(key=lambda found: (*found.extent, found.kind, found.id))
    return tuple(regions)
