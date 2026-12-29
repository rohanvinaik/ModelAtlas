"""Recognition: the frame a card reading is interpreted in (card-position-encode, design section 4, stage 1).

`recognition_frame(reading)` gives, for every record of one `CardReading` (each statement, relation and residual), the
disclosure function(s) of the region that governs it and the standing of that recognition. It is a pure function of the
reading alone: it consumes `CardReading.governing_context` (a record's id to the id of the context that governs it) and
`CardReading.context_functions` (a context's id to its candidate functions in `sections.FUNCTIONS` order and its
standing), both surfaced by the reader, and reads nothing else.

The frame is the active layer's prior. It narrows which function governs an occurrence; it decides no position, no bank
and no sign, and it assigns no meaning to a phrase. The same words under a capability region and under a limitations
region carry different governing functions here, and what each then means is the projection stage's work over the
object-theory (Wave C), not this module's.

For each record, a `Governance` holds:

- `context`: the id of the governing context, or None where the reader placed the record in none (a front-matter
  statement, a relation or residual that names no context);
- `functions`: the governing context's full candidate tuple, in the reader's order and never collapsed to one: a region
  that leaves several functions open carries all of them. Where nothing is established it is `(UNRESOLVED,)`, the
  `sections.UNRESOLVED` sentinel, never a guess;
- `standing`: the context's standing (`sections.STANDINGS`: EXPLICIT, SUPPORTED, UNRESOLVED).

A record is UNRESOLVED (functions `(UNRESOLVED,)`, standing UNRESOLVED) when it has no governing context, when its
context is not described by the reading, when the context's standing is UNRESOLVED (the reader holds all ten functions
open there), when its standing is not one of `STANDINGS`, or when its functions are empty. A recognized card type is
not a field of the frame: the construction sub-type is read downstream from the construction-history relations.

This module is pure: no I/O, no database, no side effects. It imports only the stdlib and the card modules
`sections` and `semantic_read`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .sections import STANDINGS, UNRESOLVED
from .semantic_read import CardReading

UNRESOLVED_FUNCTIONS: tuple[str, ...] = (UNRESOLVED,)
"""The functions of a record nothing governs: the UNRESOLVED sentinel as a one-element tuple."""


@dataclass(frozen=True)
class Governance:
    """What governs one record: its context (or None), the candidate functions of that context, and the standing."""

    record_id: str
    context: str | None
    functions: tuple[str, ...]
    standing: str

    @property
    def resolved(self) -> bool:
        """Whether any function is established (the record is not UNRESOLVED)."""
        return self.functions != UNRESOLVED_FUNCTIONS


@dataclass(frozen=True)
class Frame:
    """The recognition frame of one reading: a `Governance` for each statement, relation and residual.

    `entries` lists them in the reading's order (statements, then relations, then residuals). `of(record_id)` is the
    lookup; a record id the reading does not hold raises `KeyError`.
    """

    entries: tuple[Governance, ...]

    def of(self, record_id: str) -> Governance:
        for entry in self.entries:
            if entry.record_id == record_id:
                return entry
        raise KeyError(record_id)

    def __iter__(self) -> Iterator[Governance]:
        return iter(self.entries)

    def __len__(self) -> int:
        return len(self.entries)


def _unresolved(record_id: str, context: str | None) -> Governance:
    return Governance(record_id, context, UNRESOLVED_FUNCTIONS, UNRESOLVED)


def _governance(reading: CardReading, record_id: str) -> Governance:
    context = reading.governing_context.get(record_id)
    if context is None:
        return _unresolved(record_id, None)
    described = reading.context_functions.get(context)
    if described is None:
        return _unresolved(record_id, context)
    functions, standing = described
    if standing not in STANDINGS or standing == UNRESOLVED or not functions:
        return _unresolved(record_id, context)
    return Governance(record_id, context, tuple(functions), standing)


def recognition_frame(reading: CardReading) -> Frame:
    """The frame of `reading`: the governing function(s) and standing of each of its records. Pure; narrows, decides nothing."""
    ids = (
        *(statement.id for statement in reading.statements),
        *(relation.id for relation in reading.relations),
        *(residual.id for residual in reading.residuals),
    )
    return Frame(tuple(_governance(reading, record_id) for record_id in ids))


__all__ = ["UNRESOLVED_FUNCTIONS", "Frame", "Governance", "recognition_frame"]
