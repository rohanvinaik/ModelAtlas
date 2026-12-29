"""Transformation-property-preservation (card-position-encode, design section 4, stage 4).

`preserve(interpretations, objects, object_theory)` carries the projections of a base object across the
construction-history edges of one reading to the objects derived from it, where the object-theory warrants it, and
nowhere else. It is mechanism over the object-theory it is given: it writes no concept content and decides no
transformation's meaning. Which projection travels across which edge-kind is the theory's
(`Projection.travels_across`, read through `object_theory.projection_travels`); this module only transfers, narrows,
prunes and unions.

It consumes stage 3's output (`project.Interpretations`). The projections a surviving interpretation already holds are
the ones the projection stage established with the recognition frame, so a function-gated concept is included; they are
read from each interpretation's provenance, never re-derived with `satisfies` or `project_concept`. The types
`Interpretations`, `Interpretation`, `ProjectionProvenance`, `BankCell` and `DroppedInterpretation` are the projection
stage's and are reused unchanged.

The edges. Each `Transformation` of the `ObjectSet` is a construction-history edge: its `kind` (the reader's lineage
kind: `derived_from`, `finetuned_from`, `merged_from`, `quantized_from`) names what the edge is, `base` the object it came
from, `derived` the object that came of it. An edge is crossed once, bases before the objects derived from them, so a
projection that reached an object by one edge can cross the next (a chain). An edge whose base or derived is not an
object of the set, or that joins an object to itself, carries nothing. An edge-kind that no projection lists in
`travels_across` carries nothing (including a kind that is not one of the four).

One crossing. For an edge and one surviving interpretation of the derived object (`d`) paired with one surviving
interpretation of the base (`b`), every projection `b` holds (each entry of its provenance, with its effective sign) is
looked up in the object-theory (the concept's projection on that bank, matched by position among the concept's entries
in provenance, which `project` writes in projection order, falling back to the concept's first projection on that
bank). If `projection_travels(projection, edge.kind)` is False the projection is not transferred, and `d`'s cell for that
bank is left exactly as it was: never inherited, never set to ZERO. If it is True the cell of `d` for that bank (opened
with `cell.start(BANK_BIPOLARITY[bank])` when `d` has none) is narrowed with `cell.intersect` to the state of the sign
(POS, NEG or ZERO, never SILENT); a mask 0 drops the pairing as `empty_cell`, exactly as the projection stage does. The
transferred projection is appended to `d`'s provenance with the base's concept, bank, sign and records.

Pairing. The interpretations of different objects are independent, so a derived interpretation meets each surviving base
interpretation in turn. The result for a pairing that is not dropped is one interpretation of the derived object; a
pairing that is dropped is a `DroppedInterpretation`. Identical results are one. A derived interpretation survives as
long as one pairing does. A base with no surviving interpretation transfers nothing, so the derived object's
interpretations stand unchanged.

A derived object with no records of its own (nothing attached to it) has no interpretation to narrow. For it, a seed
interpretation (no choices, no concepts, no cells) is crossed in the same way, and only the pairings that transferred a
projection to it are kept; otherwise the object stays without one and its cells stay open. An object that has
records, none of whose interpretations survived the projection stage, places nothing and is left so; the records
of an object whose every interpretation is dropped by a transfer join `unplaced`.

Across survivors. `placements` is rebuilt for every object that has a surviving interpretation: per bank some survivor
holds a cell for, the union of the survivors' masks, a survivor that holds none for that bank standing at the bank's
opening state, as in the projection stage. ZERO and SILENT are never added to stand in for openness.

This module is pure: no I/O, no DB, no side effects. It imports only the stdlib, `cell`, `contract` and the card modules
`object_theory`, `objects` and `project`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from .. import cell
from ..contract import BANK_BIPOLARITY, Bank
from .object_theory import ObjectTheory, Projection, projection_travels
from .objects import ObjectSet, Transformation
from .project import (
    EMPTY_CELL,
    BankCell,
    DroppedInterpretation,
    Interpretation,
    Interpretations,
    ObjectBank,
    ProjectionProvenance,
)

_SIGN_STATE: dict[str, int] = {"POS": cell.POS, "NEG": cell.NEG, "ZERO": cell.ZERO}
_BANK_ORDER: dict[Bank, int] = {bank: index for index, bank in enumerate(Bank)}


def preserve(
    interpretations: Interpretations,
    objects: ObjectSet,
    object_theory: ObjectTheory,
) -> Interpretations:
    """Transfer warranted projections across the construction-history edges. Pure; transfers nothing unwarranted."""
    known = frozenset(objects.object_ids)
    current: dict[str, list[Interpretation]] = {
        object_id: list(interpretations.of_object(object_id))
        for object_id in objects.object_ids
    }
    dropped: list[DroppedInterpretation] = list(interpretations.dropped)
    unplaced: list[str] = list(interpretations.unplaced)
    dead: set[str] = set()

    for edge in _ordered_edges(objects.transformations, known):
        if edge.derived in dead:
            continue
        pairings = _cross(edge, current, objects, object_theory)
        if pairings is None:
            continue
        survivors, lost = pairings
        dropped.extend(lost)
        current[edge.derived] = survivors
        if not survivors:
            dead.add(edge.derived)
            unplaced.extend(
                record
                for record in objects.attached_to(edge.derived)
                if record not in unplaced
            )

    final = tuple(
        item for object_id in objects.object_ids for item in current[object_id]
    )
    placements = tuple(
        united
        for object_id in objects.object_ids
        for united in _union(object_id, current[object_id])
    )
    return Interpretations(
        interpretations=final,
        dropped=tuple(dropped),
        placements=placements,
        unplaced=tuple(unplaced),
        object_theory_version=interpretations.object_theory_version,
    )


# ---------------------------------------------------------------------------------------------------
# The edges, bases before what is derived from them
# ---------------------------------------------------------------------------------------------------


def _ordered_edges(
    transformations: Sequence[Transformation], known: frozenset[str]
) -> list[Transformation]:
    """The usable edges, each once, in an order that puts an object's incoming edges after its base's own.

    A cycle among the edges has no such order; the edges left in a cycle follow in their given order, each still crossed
    once.
    """
    pending = [
        edge
        for edge in transformations
        if edge.base in known and edge.derived in known and edge.base != edge.derived
    ]
    ordered: list[Transformation] = []
    while pending:
        waiting = {edge.derived for edge in pending}
        ready = [edge for edge in pending if edge.base not in waiting]
        if not ready:
            ordered.extend(pending)
            break
        ordered.extend(ready)
        pending = [edge for edge in pending if edge not in ready]
    return ordered


# ---------------------------------------------------------------------------------------------------
# One edge
# ---------------------------------------------------------------------------------------------------


def _cross(
    edge: Transformation,
    current: dict[str, list[Interpretation]],
    objects: ObjectSet,
    object_theory: ObjectTheory,
) -> tuple[list[Interpretation], list[DroppedInterpretation]] | None:
    """The derived object's interpretations after this edge, and those dropped by it; None when nothing changes."""
    bases = current[edge.base]
    if not bases:
        return None
    heirs = current[edge.derived]
    seeding = not heirs
    if seeding:
        if objects.attached_to(edge.derived):
            return None
        heirs = [Interpretation(edge.derived, (), (), (), (), ())]

    kept: list[Interpretation] = []
    lost: list[DroppedInterpretation] = []
    for heir in heirs:
        for base in bases:
            outcome, changed = _transfer(heir, base, edge.kind, object_theory)
            if isinstance(outcome, Interpretation):
                if (changed or not seeding) and outcome not in kept:
                    kept.append(outcome)
            elif outcome not in lost:
                lost.append(outcome)
    if seeding and not kept and not lost:
        return None
    return kept, lost


def _held(
    base: Interpretation, object_theory: ObjectTheory
) -> list[tuple[ProjectionProvenance, Projection]]:
    """Each projection the base interpretation holds, with the object-theory's projection it is an instance of."""
    seen: dict[str, int] = {}
    found: list[tuple[ProjectionProvenance, Projection]] = []
    for entry in base.provenance:
        position = seen.get(entry.concept, 0)
        seen[entry.concept] = position + 1
        concept = object_theory.concept(entry.concept)
        if concept is None:
            continue
        projections = concept.projections
        if position < len(projections) and projections[position].bank == entry.bank:
            found.append((entry, projections[position]))
            continue
        match = next((p for p in projections if p.bank == entry.bank), None)
        if match is not None:
            found.append((entry, match))
    return found


def _transfer(
    heir: Interpretation,
    base: Interpretation,
    kind: str,
    object_theory: ObjectTheory,
) -> tuple[Interpretation | DroppedInterpretation, bool]:
    """The derived interpretation with the base's warranted projections applied, and whether any was transferred."""
    cells: dict[Bank, int] = {item.bank: item.mask for item in heir.cells}
    provenance = list(heir.provenance)
    transferred = False
    for entry, projection in _held(base, object_theory):
        if not projection_travels(projection, kind):
            continue
        bank = entry.bank
        opened = cells[bank] if bank in cells else cell.start(BANK_BIPOLARITY[bank])
        cells[bank] = cell.intersect(opened, _SIGN_STATE[entry.sign])
        if cell.is_conflict(cells[bank]):
            return (
                DroppedInterpretation(
                    heir.object, heir.functions, heir.operands, EMPTY_CELL, bank.value
                ),
                transferred,
            )
        transferred = True
        if entry not in provenance:
            provenance.append(entry)
    if not transferred:
        return heir, False
    return (
        replace(
            heir,
            cells=tuple(
                BankCell(bank, mask)
                for bank, mask in sorted(
                    cells.items(), key=lambda kv: _BANK_ORDER[kv[0]]
                )
            ),
            provenance=tuple(provenance),
        ),
        True,
    )


# ---------------------------------------------------------------------------------------------------
# Across survivors
# ---------------------------------------------------------------------------------------------------


def _union(object_id: str, kept: Sequence[Interpretation]) -> tuple[ObjectBank, ...]:
    """Per bank some survivor holds a cell for, the union of the survivors' masks (one without it holds the opening)."""
    banks = sorted(
        {item.bank for survivor in kept for item in survivor.cells},
        key=lambda bank: _BANK_ORDER[bank],
    )
    united: list[ObjectBank] = []
    for bank in banks:
        mask = 0
        for survivor in kept:
            mask |= next(
                (item.mask for item in survivor.cells if item.bank == bank),
                cell.start(BANK_BIPOLARITY[bank]),
            )
        united.append(ObjectBank(object_id, bank, mask))
    return tuple(united)


__all__ = ["preserve"]
