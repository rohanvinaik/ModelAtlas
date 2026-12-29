"""Units: the contextual objects of a card (the Story Engine's `contextual_units`, carried to the card).

This module holds two readings. `read_contexts` (below, "Contexts and units") is the card reader's: the bounded
contexts the topology hypotheses and the structure regions give a card, and the literal source units each of
them governs. `read_objects` is the earlier section-level reading, kept unchanged because `read.read_card` still
calls it until the closure rebuild (tasks 4.2) replaces that entry.

Contexts and units. `read_contexts(structure, model_id)` gives every region of the structure one `Context`: the
bounded scope the region sets apart, with the function(s) the topology anchors (`sections.read_topology_anchors`) hypothesise
for it, their standing (EXPLICIT, SUPPORTED or UNRESOLVED), the anchors of its introducer, the ids of the sections that enclose it
(`enclosing`), its `parent` (the context its functions were inherited from, else the nearest enclosing section) and its evidence.
Scope is chosen from the structure's extent and the semantic warrant together: a region's own explicit introducer
first, then the nearest explicit enclosing section, then the cues of its members, and never a guess.

Each block of the card is cut into literal `Unit`s (a sentence of prose, a heading, a lead-in, the sentence that
introduces a list, a whole code fence, table or front matter). Each unit names the `Context` that governs it: the one
the structure sets closest around its block, a resolved (single-function) context before an unresolved one, the narrower
extent before the wider (the Story Engine's `_context_for`). A unit that announces its own kind or authorship in
a sentence ("This is a merged version of ...", "Developed by ...") inside a region that leaves several functions open is
refined to a local context of the one function it announces, which keeps the region as its parent. Nothing here
reads a subject, polarity, predicate or operand: that is the channel readers', over these contexts and the roster of
`participants`.

Section objects. `read_objects(blocks)` groups a card's blocks into sections and gives each one an `Object`: its purpose (the
section heading's purpose, from `sections.section_purpose`), its recognition standing, the atoms read from its
body, and whether it is boilerplate. The statement layer (T-D4) reads these objects. An object carries no
subject, polarity or scope: that is bound in T-D4, not here.

Partition. A HEADING block opens its own section and belongs to no other section. Every other block belongs to
the section of its nearest enclosing heading, `path[-1]`. The blocks before the first HEADING form a leading
section with no heading. Sections are therefore contiguous runs of blocks in document order.

`_object_standing(purpose)` is the pure decision: "EXPLICIT" when the heading names a purpose, and "UNRESOLVED"
when it is UNKNOWN, so an unrecognised section is kept, never guessed. A CREDITS section is boilerplate: it is
marked, and it yields no atoms.

Duplicates. A section's body is the joined text of its non-heading blocks. Two bodies repeat each other when
their keys match: lower case, whitespace collapsed (runs to one space, both ends trimmed). A later section whose
key matches an earlier one's gets `duplicate_of` set to the id of the first section with that key. This catches
an exact copy-paste only. A translated repeat is not detected: its headings fall to UNKNOWN.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`atoms`, `blocks`, `groups`, `observations`, `regions`, `sections` and `structure`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from .atoms import Atom, read_atoms
from .blocks import Block
from .groups import Group, GroupItem
from .observations import Anchor, Observation
from .regions import ItemRef, Region
from .sections import FUNCTIONS, UNRESOLVED, AnchorHypothesis, Evidence, read_topology_anchors, section_purpose
from .structure import CardStructure

OBJECT_STANDINGS: frozenset[str] = frozenset({"EXPLICIT", "UNRESOLVED"})


@dataclass(frozen=True)
class Object:
    """One contextual object: a section of a card, with its purpose, standing and atoms.

    `id` is "obj:" followed by the section's 0-based index among the card's sections, in document order.
    `extent` is the half-open span from the start of the section's first block to the end of its last block.
    `duplicate_of` is the id of the first earlier object with the same body key, or None.
    """

    id: str
    purpose: str
    standing: str
    extent: tuple[int, int]
    atoms: tuple[Atom, ...]
    boilerplate: bool
    duplicate_of: str | None = None


def _object_standing(purpose: str) -> str:
    """The standing of a section with this purpose: EXPLICIT for a named purpose, UNRESOLVED for UNKNOWN."""
    return "EXPLICIT" if purpose != "UNKNOWN" else "UNRESOLVED"


def _content_key(object_body_text: str) -> str:
    """The duplicate key of a body: lower case, whitespace collapsed (runs to one space, both ends trimmed)."""
    return " ".join(object_body_text.lower().split())


def read_objects(blocks: list[Block]) -> list[Object]:
    """The contextual objects of a card, in document order, one per section.

    `blocks` is the list `split_card` returns: each block's `path` indexes into it.
    """
    # Partition: each section is (its heading's index, or None for the leading section; its member indices).
    sections: list[tuple[int | None, list[int]]] = []
    section_of: dict[int, int] = {}  # a heading's block index -> its index in `sections`
    for index, block in enumerate(blocks):
        if block.kind == "HEADING":
            section_of[index] = len(sections)
            sections.append((index, [index]))
        elif block.path:
            sections[section_of[block.path[-1]]][1].append(index)
        else:
            # Before the first HEADING. The leading section, when it exists, is section 0.
            if not sections:
                sections.append((None, []))
            sections[0][1].append(index)

    objects: list[Object] = []
    first_by_key: dict[str, str] = {}  # body key -> id of the first section with that key
    for section_index, (heading_index, members) in enumerate(sections):
        object_id = f"obj:{section_index}"
        purpose = "UNKNOWN" if heading_index is None else section_purpose(blocks[heading_index].text)
        body = [blocks[i] for i in members if blocks[i].kind != "HEADING"]
        boilerplate = purpose == "CREDITS"
        atoms: tuple[Atom, ...] = ()
        if not boilerplate:
            atoms = tuple(atom for block in body for atom in read_atoms(block))
        key = _content_key("\n".join(block.text for block in body))
        first = first_by_key.setdefault(key, object_id)
        objects.append(
            Object(
                id=object_id,
                purpose=purpose,
                standing=_object_standing(purpose),
                extent=(blocks[members[0]].span[0], blocks[members[-1]].span[1]),
                atoms=atoms,
                boilerplate=boilerplate,
                duplicate_of=None if first == object_id else first,
            )
        )
    return objects


# ---------------------------------------------------------------------------------------------------
# Contexts and units
# ---------------------------------------------------------------------------------------------------

LOCAL_KIND = "LOCAL_SENTENCE"
"""The `kind` of a context that a unit's own sentence set up (a local refinement), not a region."""

UNIT_KINDS: frozenset[str] = frozenset(
    {
        "BODY",
        "HEADING",
        "ITEM_INTRODUCTION",
        "GROUP_INTRODUCTION",
        "CODE",
        "TABLE",
        "FRONT_MATTER",
        "COMMENT",
    }
)
"""The kinds of a `Unit`. BODY is a sentence (or fragment) of prose, an item or a quote."""

# How near a region kind sits to the text it covers: the closer region wins a tie of everything else.
_KIND_ORDER: dict[str, int] = {
    "ITEM_INTRODUCTION": 0,
    "LIST": 1,
    "TABLE": 1,
    "CODE": 1,
    "LIST_RUN": 2,
    "NATIVE_SECTION": 3,
    "STYLED_SECTION": 3,
    "FRONT_MATTER": 3,
}
_EXTENT_KINDS = frozenset({"NATIVE_SECTION", "STYLED_SECTION", "FRONT_MATTER", "CODE"})
_GROUP_INTRODUCED = frozenset({"LIST", "LIST_RUN", "TABLE", "CODE"})
_WHOLE_BLOCK_UNITS: dict[str, str] = {
    "HEADER": "FRONT_MATTER",
    "HEADING": "HEADING",
    "CODE": "CODE",
    "TABLE": "TABLE",
    "COMMENT": "COMMENT",
}
_ABBREVIATIONS = frozenset(
    {
        "u.s.",
        "e.g.",
        "i.e.",
        "etc.",
        "vs.",
        "dr.",
        "mr.",
        "ms.",
        "sr.",
        "jr.",
        "inc.",
        "ltd.",
        "co.",
        "fig.",
        "figs.",
        "approx.",
        "al.",
        "ph.d.",
        "no.",
    }
)
_CLOSERS = "'\"\u201d\u2019)]}"
_OPENERS = "\"'\u201c\u2018"
_INITIALS = re.compile(r"(?:[a-z]\.)+")
_LAST_TOKEN = re.compile(r"(\S+)\Z")

# Sentences that announce what the source says it is, or who made it, with the one function each announces.
# Each is searched, ignoring case, in the text of one BODY unit within its first 120 characters. A unit that
# matches refines an enclosing context that left that function open; it never overrides a settled one. The
# operand a cue leaves (the parent of "a merged version of ...") is read by `participants`, not here.
_LOCAL_CUES: tuple[tuple[tuple[str, ...], re.Pattern[str]], ...] = (
    (
        ("DERIVATION", "PROVENANCE"),
        re.compile(r"\b(?:quantiz|quantis|merg|convert)(?:ed|e|es|ing)?\s+by\b", re.IGNORECASE),
    ),
    (
        ("DERIVATION",),
        re.compile(
            r"\b(?:merged?|quantized|quantised|converted|fine-?tuned|finetuned|distilled|abliterated|uncensored)\s+"
            r"(?:[\w-]+\s+){0,2}?(?:version|variant|build|copy|release|checkpoint|model|merge|quant|quantization|adapter)s?"
            r"\s+(?:of|from)\b"
            r"|\b(?:a|an|the)\s+(?:merge|quantizations?|quantisations?|conversion|fine-?tunes?|finetunes?|distillation)\s+of\b"
            r"|\b(?:fine-?tuned|finetuned|quantized|quantised|converted|distilled)\s+(?:from|on top of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        ("PROVENANCE",),
        re.compile(r"\b(?:developed|created|authored|maintained|funded|built|released|published)\s+by\b", re.IGNORECASE),
    ),
)
_LOCAL_WINDOW = 120


@dataclass(frozen=True)
class Context:
    """One bounded context: a region's scope, or a unit's own refinement of it.

    `id` is the region's id, or `local:<block>:<start>:<end>` for a refinement (`region` is then None and
    `kind` is `LOCAL_KIND`). `extent` is the half-open range of blocks; `local_span` is the unit's range when the
    context is local. `functions` are the candidate functions (`sections.FUNCTIONS` order), `standing` one of
    `sections.STANDINGS`, `purpose` the section purpose it carries or UNRESOLVED. `introducer` are the anchors
    of the text that introduces it, `enclosing` the ids of the sections around it (outermost first). `parent` is
    the context it takes its functions from, else the nearest enclosing section, else None; `inherited_from`
    is set only in the first case. `evidence` is the provenance.
    """

    id: str
    region: str | None
    kind: str
    extent: tuple[int, int]
    local_span: Anchor | None
    functions: tuple[str, ...]
    standing: str
    purpose: str
    introducer: tuple[Anchor, ...]
    enclosing: tuple[str, ...]
    parent: str | None
    inherited_from: str | None
    evidence: tuple[Evidence, ...]

    @property
    def resolved(self) -> bool:
        """Whether the context names exactly one function."""
        return len(self.functions) == 1


@dataclass(frozen=True)
class Unit:
    """One literal source unit: a range of one block's visible text, and the context that governs it.

    `id` is `u:<block>:<start>:<end>`, `index` its place among the card's units, `span` its range in the block's
    visible text and `text` that range. `kind` is one of `UNIT_KINDS`. `regions` are the ids of every region the
    unit's block belongs to, in region order. `context` is the id of the governing `Context`, or None when no
    region holds the block. `introduces` are the ids of the regions this unit's text introduces. `group` is the id
    of the group the block sits in and `item` the item it belongs to, or None.
    """

    id: str
    index: int
    block: int
    span: tuple[int, int]
    text: str
    kind: str
    regions: tuple[str, ...]
    context: str | None
    introduces: tuple[str, ...]
    group: str | None
    item: ItemRef | None

    def anchor(self) -> Anchor:
        """The anchor of the unit's text."""
        return Anchor(self.block, self.span)


@dataclass(frozen=True)
class ContextReading:
    """The contexts and units of one card. `block_contexts[i]` is the id of the context governing block `i`."""

    contexts: tuple[Context, ...]
    units: tuple[Unit, ...]
    block_contexts: tuple[str | None, ...]

    def context(self, ident: str | None) -> Context | None:
        """The context with this id, or None."""
        if ident is None:
            return None
        return next((found for found in self.contexts if found.id == ident), None)

    def units_in(self, ident: str) -> tuple[Unit, ...]:
        """The units that context `ident` governs, in order."""
        return tuple(unit for unit in self.units if unit.context == ident)


def read_contexts(
    structure: CardStructure,
    model_id: str | None = None,
    hypotheses: tuple[AnchorHypothesis, ...] | None = None,
) -> ContextReading:
    """The contexts and units of `structure`.

    `hypotheses` are the topology anchors of `structure`; they are read with `model_id` when not given. The
    reading is deterministic and total: a card with no regions has no contexts, and any text gives units.
    """
    found = hypotheses if hypotheses is not None else read_topology_anchors(structure, model_id)
    anchors = {item.region: item for item in found}
    contexts = [_region_context(region, anchors[region.id]) for region in structure.regions]
    context_map = {item.id: item for item in contexts}
    index = _GroupIndex.of(structure)
    block_contexts = tuple(
        _context_for(block, structure.regions, context_map, index) for block in range(len(structure.blocks))
    )
    units = _units(structure, context_map, index, block_contexts)
    units, local = _refine_locally(structure, units, context_map)
    contexts.extend(local)
    return ContextReading(
        tuple(contexts),
        tuple(replace(unit, index=number) for number, unit in enumerate(units)),
        block_contexts,
    )


def _region_context(region: Region, hypothesis: AnchorHypothesis) -> Context:
    nearest = hypothesis.enclosing[-1] if hypothesis.enclosing else None
    return Context(
        id=region.id,
        region=region.id,
        kind=region.kind,
        extent=region.extent,
        local_span=None,
        functions=hypothesis.functions,
        standing=hypothesis.standing,
        purpose=hypothesis.purpose,
        introducer=region.introducer,
        enclosing=hypothesis.enclosing,
        parent=hypothesis.inherited_from or nearest,
        inherited_from=hypothesis.inherited_from,
        evidence=hypothesis.evidence,
    )


# ---------------------------------------------------------------------------------------------------
# Which context governs a block
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _GroupIndex:
    """Where each block sits among the groups: its direct group, and its item."""

    by_id: dict[str, Group]
    block_group: dict[int, str]
    block_item: dict[int, tuple[str, GroupItem]]

    @staticmethod
    def of(structure: CardStructure) -> _GroupIndex:
        block_group: dict[int, str] = {}
        block_item: dict[int, tuple[str, GroupItem]] = {}
        for group in structure.groups:
            for item in group.items:
                for block in item.blocks:
                    block_group.setdefault(block, group.id)
                    block_item.setdefault(block, (group.id, item))
        for group in structure.groups:
            if group.table is not None:
                block_group[group.node] = group.id  # a table is its own group, even inside an item
        return _GroupIndex({group.id: group for group in structure.groups}, block_group, block_item)


def _is_member(region: Region, block: int, index: _GroupIndex) -> bool:
    """Whether `block` (already inside the region's extent) belongs to the region's own members."""
    if region.kind in _EXTENT_KINDS:
        return True
    wanted = set(region.groups)
    direct = index.block_group.get(block)
    if direct is not None and direct in wanted:
        return True
    current = direct
    seen: set[str] = set()
    while current is not None and current in index.by_id and current not in seen:
        seen.add(current)
        current = index.by_id[current].parent
        if current is not None and current in wanted:
            return True
    if region.kind == "ITEM_INTRODUCTION" and region.item is not None:
        held = index.block_item.get(block)
        if held is not None and held[0] == region.item.group and held[1].block == region.item.block:
            return True
        if direct is not None and index.by_id[direct].parent_item == region.item.block:
            return True
    return False


def _context_for(
    block: int, regions: tuple[Region, ...], contexts: dict[str, Context], index: _GroupIndex
) -> str | None:
    """The id of the context that governs `block`, or None.

    The candidates are the regions whose extent holds the block and whose members include it. The best has, in
    order: a single function before several; for a single function, the narrower extent of the context that
    its functions and standing were inherited from (an inherited prior has the extent of its source); for several,
    the narrower extent of the region itself; the nearer region kind; the narrower extent; the earlier region.
    """
    best: tuple[tuple[int, int, int, int, int], str] | None = None
    for position, region in enumerate(regions):
        if not region.extent[0] <= block < region.extent[1] or not _is_member(region, block, index):
            continue
        context = contexts[region.id]
        origin = context
        visited = {origin.id}
        while origin.parent is not None and origin.parent in contexts and origin.parent not in visited:
            parent = contexts[origin.parent]
            if (parent.functions, parent.standing) != (context.functions, context.standing):
                break
            visited.add(parent.id)
            origin = parent
        width = region.extent[1] - region.extent[0]
        key = (
            0 if context.resolved else 1,
            origin.extent[1] - origin.extent[0] if context.resolved else width,
            _KIND_ORDER.get(region.kind, 9),
            width,
            position,
        )
        if best is None or key < best[0]:
            best = (key, region.id)
    return None if best is None else best[1]


# ---------------------------------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------------------------------


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _abbreviated(text: str, position: int) -> bool:
    """Whether the token that ends at `position` is an abbreviation, so that its full stop ends no sentence."""
    found = _LAST_TOKEN.search(text[: position + 1])
    if found is None:
        return False
    token = found.group(1).lower().rstrip(_CLOSERS)
    return token in _ABBREVIATIONS or bool(_INITIALS.fullmatch(token))


def sentence_cuts(observation: Observation) -> list[int]:
    """The offsets in the visible text where a new sentence starts. Full stops inside code spans end nothing."""
    text = observation.text
    code = {i for piece in observation.pieces if piece.code for i in range(*piece.span)}
    cuts: list[int] = []
    for i, char in enumerate(text):
        if char not in ".!?" or i in code or _abbreviated(text, i):
            continue
        j = i + 1
        if j < len(text) and text[j].isspace():
            while j < len(text) and text[j].isspace():
                j += 1
            if j < len(text) and (text[j].isupper() or text[j].isdigit() or text[j] in _OPENERS):
                cuts.append(j)
        elif j + 1 < len(text) and text[j].isupper() and text[j + 1].islower():
            cuts.append(j)
    return cuts


def _intervals(text: str, cuts: list[int], boundaries: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The non-blank ranges of `text` between the sentence cuts and the edges of the introducers."""
    points = {0, len(text), *cuts}
    for start, end in boundaries:
        points.update((start, end))
    ordered = sorted(point for point in points if 0 <= point <= len(text))
    return [(a, b) for a, b in zip(ordered, ordered[1:], strict=False) if text[a:b].strip()]


def _units(
    structure: CardStructure,
    contexts: dict[str, Context],
    index: _GroupIndex,
    block_contexts: tuple[str | None, ...],
) -> list[Unit]:
    regions = structure.regions
    order = {region.id: position for position, region in enumerate(regions)}
    introduced: dict[int, list[tuple[Region, Anchor]]] = {}
    for region in regions:
        for anchor in region.introducer:
            introduced.setdefault(anchor.block, []).append((region, anchor))
    units: list[Unit] = []
    for block, observation in enumerate(structure.observations):
        text = observation.text
        if not text.strip():
            continue
        member_ids = tuple(
            region.id
            for region in regions
            if region.extent[0] <= block < region.extent[1] and _is_member(region, block, index)
        )
        item_held = index.block_item.get(block)
        item_ref = None if item_held is None else ItemRef(item_held[0], item_held[1].block)
        group = index.block_group.get(block)
        here = introduced.get(block, [])
        whole = observation.kind in _WHOLE_BLOCK_UNITS or _styled_heading(block, here, contexts, text)
        if whole:
            kind = _WHOLE_BLOCK_UNITS.get(observation.kind, "HEADING")
            intervals = [_trim(text, 0, len(text))]
        else:
            lead_ins = [anchor.span for region, anchor in here if region.kind == "ITEM_INTRODUCTION"]
            intervals = [_trim(text, *item) for item in _intervals(text, sentence_cuts(observation), lead_ins)]
            kind = "BODY"
        last = intervals[-1]
        for start, end in intervals:
            unit_kind = kind
            matching = [region for region, anchor in here if _trim(text, *anchor.span) == (start, end)]
            if not whole and any(region.kind == "ITEM_INTRODUCTION" for region in matching):
                unit_kind = "ITEM_INTRODUCTION"
            elif not whole and (start, end) == last and any(r.kind in _GROUP_INTRODUCED for r, _ in here):
                unit_kind = "GROUP_INTRODUCTION"
            introduces = {region.id for region in matching}
            if not whole:
                introduces |= {r.id for r, _ in here if r.kind in {"LIST", "LIST_RUN"} and (start, end) == last}
            if whole:
                introduces |= {region.id for region, _ in here}
            context = block_contexts[block]
            if unit_kind == "GROUP_INTRODUCTION":
                targets = sorted(
                    (r for r, _ in here if r.kind in _GROUP_INTRODUCED and r.id in contexts),
                    key=lambda r: (0 if r.kind == "LIST_RUN" else 1, order[r.id]),
                )
                if targets:
                    context = targets[0].id
            units.append(
                Unit(
                    id=f"u:{block}:{start}:{end}",
                    index=0,
                    block=block,
                    span=(start, end),
                    text=text[start:end],
                    kind=unit_kind,
                    regions=member_ids,
                    context=context,
                    introduces=tuple(sorted(introduces, key=lambda ident: order[ident])),
                    group=group,
                    item=item_ref,
                )
            )
    return units


def _styled_heading(
    block: int, here: list[tuple[Region, Anchor]], contexts: dict[str, Context], text: str
) -> bool:
    """Whether the block is wholly the introducer of a styled section whose function the card settles."""
    return any(
        region.kind == "STYLED_SECTION"
        and contexts[region.id].standing != UNRESOLVED
        and _trim(text, *anchor.span) == _trim(text, 0, len(text))
        for region, anchor in here
    )


# ---------------------------------------------------------------------------------------------------
# Local refinement
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Announcement:
    """A sentence that announces its own function: the functions, the cue's range and where its operand begins (past the space that follows the cue).

    Offsets index the text of the unit. The operand of "a merged version of X" begins at `X`: each cue ends on the
    preposition ("of", "from", "by") that introduces it.
    """

    functions: tuple[str, ...]
    cue: tuple[int, int]
    operand: int


def announced(text: str, functions: tuple[str, ...]) -> Announcement | None:
    """The announcement `text` makes among the candidate `functions`, or None.

    The first cue (in the order of the table) that matches within the first 120 characters and announces at
    least one candidate function wins; the functions it announces that are not candidates are dropped.
    """
    window = text[:_LOCAL_WINDOW]
    for cued, pattern in _LOCAL_CUES:
        found = pattern.search(window)
        if found is None:
            continue
        kept = tuple(function for function in cued if function in functions)
        if kept:
            operand = found.end()
            while operand < len(text) and text[operand].isspace():
                operand += 1
            return Announcement(kept, (found.start(), found.end()), operand)
    return None


def _refine_locally(
    structure: CardStructure, units: list[Unit], contexts: dict[str, Context]
) -> tuple[list[Unit], list[Context]]:
    """Give each BODY unit that announces its own function inside an open region a local context of that function.

    The region must leave several functions open (or hold the unit in no region); a unit never overrides a
    settled single-function context, and never claims a function the region does not allow. The local context's
    standing is EXPLICIT: the sentence says so in the source's own words. Its parent is the context it refines.
    """
    refined: list[Unit] = []
    made: list[Context] = []
    for unit in units:
        enclosing = contexts.get(unit.context) if unit.context else None
        if unit.kind != "BODY" or (enclosing is not None and enclosing.resolved):
            refined.append(unit)
            continue
        allowed = enclosing.functions if enclosing is not None else FUNCTIONS
        cue = announced(unit.text, allowed)
        if cue is None:
            refined.append(unit)
            continue
        functions = cue.functions
        anchor = Anchor(unit.block, (unit.span[0] + cue.cue[0], unit.span[0] + cue.cue[1]))
        ident = f"local:{unit.block}:{unit.span[0]}:{unit.span[1]}"
        context = Context(
            id=ident,
            region=None,
            kind=LOCAL_KIND,
            extent=(unit.block, unit.block + 1),
            local_span=unit.anchor(),
            functions=functions,
            standing="EXPLICIT",
            purpose=UNRESOLVED if enclosing is None else enclosing.purpose,
            introducer=(anchor,),
            enclosing=() if enclosing is None else enclosing.enclosing,
            parent=unit.context,
            inherited_from=None,
            evidence=(Evidence("explicit-local-sentence", (anchor,), functions),),
        )
        made.append(context)
        refined.append(replace(unit, context=ident))
    return refined, made

