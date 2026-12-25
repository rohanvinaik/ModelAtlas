"""Units: the contextual objects of a card, one per section (the Story Engine's step-2b).

`read_objects(blocks)` groups a card's blocks into sections and gives each one an `Object`: its purpose (the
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

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and `atoms`, `blocks`
and `sections`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .atoms import Atom, read_atoms
from .blocks import Block
from .sections import section_purpose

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
