"""Transformation-property-preservation over configuration-cells (card-position-encode, design section 5, stage 5).

`preserve(interpretations, objects, geometry, object_theory)` carries the restrictions a base object holds across the
construction-history edges of one reading to the objects derived from it, where the object-theory warrants it, and
nowhere else. It is mechanism over the geometry and the object-theory it is given: it writes no concept content and
decides no transformation's meaning. Which restriction travels across which edge-kind is the theory's
(`RestrictionRule.travels_across`, read through `object_theory.restriction_travels`); what a restriction admits is the
geometry's (`geometry.region`); this module only transfers, narrows, prunes and unions.

It consumes the projection stage's output (`project.Interpretations`, the configured form) and does not re-derive
anything: the restrictions a surviving interpretation holds (`Interpretation.restrictions`: concept, bank, restriction,
records) are the ones the projection stage established with the recognition frame, so a function-gated concept is
included. The types `Interpretations`, `Interpretation`, `ConfiguredBank`, `RestrictionProvenance`,
`DroppedInterpretation`, `ObjectConfiguration` and `ObjectJoint` are the projection stage's and are reused unchanged.

The edges. Each `Transformation` of the `ObjectSet` is a construction-history edge: its `kind` (the reader's lineage
kind: `derived_from`, `finetuned_from`, `merged_from`, `quantized_from`) names what the edge is, `base` the object it came
from, `derived` the object that came of it. An edge is crossed once, bases before the objects derived from them, so a
restriction that reached an object by one edge can cross the next (a chain). An edge whose base or derived is not an
object of the set, or that joins an object to itself, carries nothing. An edge-kind that no restriction rule lists in
`travels_across` carries nothing (including a kind that is not one of the four).

One crossing. For an edge and one surviving interpretation of the derived object (`d`) paired with one surviving
interpretation of the base (`b`), each restriction carries its originating rule. That rule must belong to its
concept and explicitly name the edge kind in `travels_across`. A computed value keeps this warrant. Older
provenance without a rule must match exactly one rule in that concept or it stays on the base.

- PRESERVE: the cell of `d` for the bank (opened with `cell.start(geometry[bank])` when `d` has none) is narrowed with
  `cell.intersect(cell, region(geometry[bank], restriction))`, and the transferred restriction is appended to `d`'s
  restrictions (the base's concept, bank, restriction and records; a restriction `d` already holds is not listed twice).
  A cell that narrows to empty drops the pairing (`empty_cell`, the bank's value), exactly as the projection stage does.
- NON-PRESERVE: nothing is done. `d`'s cell for that bank stays as it was: if `d` held none it stays open (absent from
  `configurations`, held at `cell.start` in the joint), never inherited from the base, never a fabricated neutral. An
  open cell and an explicit neutral (ZERO) are different cells.

Only restrictions travel. Facts are not transported, a derived fact is not recomputed from a transported base fact, and
no constraint is placed between two unresolved positions across an edge; those are downstream (design section 5, R58).

Pairing. The interpretations of different objects are independent, so a derived interpretation meets each surviving base
interpretation in turn. The result for a pairing that is not dropped is one interpretation of the derived object; a
pairing that is dropped is a `DroppedInterpretation`. Identical results are one. A derived interpretation survives as
long as one pairing does. A base with no surviving interpretation transfers nothing, so the derived object's
interpretations stand unchanged.

A derived object with no records of its own (nothing attached to it) has no interpretation to narrow. For it, a seed
interpretation (no choices, no concepts, no cells) is crossed in the same way, and only the pairings that transferred a
restriction to it are kept; otherwise the object stays without one and its cells stay open. An object that has records,
none of whose interpretations survived the projection stage, places nothing and is left so; the records of an object
whose every interpretation is dropped by a transfer join `unplaced`.

Across survivors. `configurations` is rebuilt for every object that has a surviving interpretation: per bank some
survivor holds a cell for, the union of the survivors' cells (`cell.union`), a survivor that holds none for that bank
standing at the bank's opening (`cell.start`). `joints` is rebuilt the same way, one row per survivor. A bank in
`geometry` is needed for every restriction transferred and every bank some survivor holds; one the mapping lacks raises
`ProjectError("no_bank_geometry")`, as in the projection stage. The geometry compile errors (`GeometryError`) propagate.

This module is pure: no I/O, no DB, no side effects. It imports only the stdlib, `cell`, `contract` and the card modules
`geometry`, `object_theory`, `objects` and `project`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from .. import cell
from ..cell import PositionCell
from ..contract import Bank
from .geometry import BankGeometry, bank_geometries, region
from .object_theory import (
    ObjectTheory,
    RestrictionRule,
    restriction_travels,
)
from .objects import ObjectSet, Transformation
from .project import (
    EMPTY_CELL,
    ConfiguredBank,
    DroppedInterpretation,
    Interpretation,
    Interpretations,
    ObjectConfiguration,
    ObjectJoint,
    ProjectError,
    RestrictionProvenance,
)

_BANK_ORDER: dict[Bank, int] = {bank: index for index, bank in enumerate(Bank)}


def preserve(
    interpretations: Interpretations,
    objects: ObjectSet,
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
) -> Interpretations:
    """Transfer warranted restrictions across the construction-history edges. Pure; transfers nothing unwarranted."""
    geometry = bank_geometries(geometry)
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
        crossed = _cross(edge, current, objects, geometry, object_theory)
        if crossed is None:
            continue
        survivors, lost = crossed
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
    configurations: list[ObjectConfiguration] = []
    joints: list[ObjectJoint] = []
    for object_id in objects.object_ids:
        if not current[object_id]:
            continue
        joint = _joint(object_id, current[object_id], geometry)
        joints.append(joint)
        for bank in joint.banks:
            position = joint.marginal(bank)
            if position is not None:
                configurations.append(ObjectConfiguration(object_id, bank, position))
    return Interpretations(
        interpretations=final,
        dropped=tuple(dropped),
        placements=(),
        unplaced=tuple(unplaced),
        object_theory_version=interpretations.object_theory_version,
        configurations=tuple(configurations),
        joints=tuple(joints),
        geometry_version=interpretations.geometry_version,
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
    geometry: Mapping[Bank, BankGeometry],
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
            outcome, changed = _transfer(
                heir, base, edge.kind, geometry, object_theory, edge.relations
            )
            if isinstance(outcome, Interpretation):
                if (changed or not seeding) and outcome not in kept:
                    kept.append(outcome)
            elif outcome not in lost:
                lost.append(outcome)
    if seeding and not kept and not lost:
        return None
    return kept, lost


def _rules_of(
    held: RestrictionProvenance, object_theory: ObjectTheory
) -> list[RestrictionRule]:
    """The rules of the held restriction's concept that yield it (a bound taken from a fact matches any bound)."""
    concept = object_theory.concept(held.concept)
    if concept is None:
        return []
    if held.rule is not None:
        return [held.rule] if held.rule in concept.restrictions else []
    # Old hand-built provenance has no rule identity. Never borrow an ambiguous warrant.
    shape = held.restriction
    matches = [
        rule
        for rule in concept.restrictions
        if rule.bank == held.bank
        and rule.kind == shape.kind
        and rule.target == shape.target
        and rule.sign == shape.sign
        and (bool(rule.point_from or rule.value_from) or rule.values == shape.values)
        and rule.relation == shape.relation
        and (bool(rule.lo_from) or rule.lo == shape.lo)
        and (bool(rule.hi_from) or rule.hi == shape.hi)
    ]
    return matches if len(matches) == 1 else []


def _warranted(
    held: RestrictionProvenance, kind: str, object_theory: ObjectTheory
) -> bool:
    """Whether some rule yielding the held restriction lists the edge-kind in its `travels_across`."""
    return any(
        restriction_travels(rule, kind) for rule in _rules_of(held, object_theory)
    )


def _bank_geometry(geometry: Mapping[Bank, BankGeometry], bank: Bank) -> BankGeometry:
    """The bank's geometry; a bank the mapping lacks is a seed/geometry mismatch and raises."""
    found = geometry.get(bank)
    if found is None:
        raise ProjectError("no_bank_geometry")
    return found


def _transfer(
    heir: Interpretation,
    base: Interpretation,
    kind: str,
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
    edge_records: tuple[str, ...] = (),
) -> tuple[Interpretation | DroppedInterpretation, bool]:
    """The derived interpretation with the base's warranted restrictions applied, and whether any was transferred."""
    positions: dict[Bank, PositionCell] = {
        item.bank: item.position for item in heir.configurations
    }
    made = list(heir.restrictions)
    transferred = False
    for held in base.restrictions:
        if not _warranted(held, kind, object_theory):
            continue
        bank_geometry = _bank_geometry(geometry, held.bank)
        opened = positions.get(held.bank)
        if opened is None:
            opened = cell.start(bank_geometry)
        narrowed = cell.intersect(opened, region(bank_geometry, held.restriction))
        if cell.empty(narrowed):
            return (
                DroppedInterpretation(
                    heir.object, heir.functions, heir.operands, EMPTY_CELL, held.bank.value
                ),
                transferred,
            )
        positions[held.bank] = narrowed
        transferred = True
        transported = replace(held, records=tuple(dict.fromkeys((*held.records, *edge_records))))
        if transported not in made:
            made.append(transported)
    if not transferred:
        return heir, False
    return (
        replace(
            heir,
            configurations=tuple(
                ConfiguredBank(bank, position)
                for bank, position in sorted(
                    positions.items(), key=lambda kv: _BANK_ORDER[kv[0]]
                )
            ),
            restrictions=tuple(made),
        ),
        True,
    )


# ---------------------------------------------------------------------------------------------------
# Across survivors
# ---------------------------------------------------------------------------------------------------


def _joint(
    object_id: str,
    kept: Sequence[Interpretation],
    geometry: Mapping[Bank, BankGeometry],
) -> ObjectJoint:
    """The joint of one object's survivors: each survivor's cell for every bank some survivor restricted.

    A survivor that did not restrict a bank holds the bank's opening (`cell.start`). One row per survivor, one cell per
    bank: the product of the banks' marginals is never formed.
    """
    banks = tuple(
        sorted(
            {item.bank for survivor in kept for item in survivor.configurations},
            key=lambda bank: _BANK_ORDER[bank],
        )
    )
    return ObjectJoint(
        object_id,
        banks,
        tuple(
            tuple(_held(survivor, bank, geometry) for bank in banks)
            for survivor in kept
        ),
    )


def _held(
    survivor: Interpretation, bank: Bank, geometry: Mapping[Bank, BankGeometry]
) -> PositionCell:
    """The survivor's cell for the bank, or the bank's opening when it did not restrict it."""
    held = survivor.position(bank)
    return held if held is not None else cell.start(_bank_geometry(geometry, bank))


__all__ = ["preserve"]
