"""Projection by constraint propagation (card-position-encode, design section 4, stage 3).

`project(reading, frame, objects, object_theory)` says, for each object of one reading, what bank states the
object-theory leaves possible, over every way the recognition left the object's records open. It is mechanism over the
object-theory it is given: it writes no concept content and maps no phrase to a bank. What a concept is, which bank it
bears on and at what sign are the theory's; this module only evaluates, narrows, prunes and unions.

The `reading` is passed in because the object-theory's conditions test `Statement` and `Relation` content that the
`frame` and the `objects` reference only by id.

The slice. For each object that has records attached (`ObjectSet.attachments`), the statements and relations attached to
it, in attachment order, form its `ReadingSlice`. The slice's `governing_functions` is the set of the functions assigned
to those records by the interpretation (see below), so a `FunctionCondition` can evaluate. A record's function enters
the slice only when it is established: the `UNRESOLVED` sentinel never does.

Interpretations. An interpretation of one object assigns, to each of its records that recognition left open, one choice:

- a statement or relation whose `Frame` entry holds several candidate functions takes one of them as its governing
  function; candidates that no `FunctionCondition` of the object-theory names are indistinguishable to it and make one
  choice (the first of them in the frame's order stands for the class), so the space is not multiplied by differences
  the theory cannot see;
- a relation attached to the object that holds an operand of kind REFERENCE with several `candidates` takes one
  candidate for it: the operand is then read as the term naming that candidate (a TERM operand, the same role), and the
  relation's status follows (`relations.relation_status`), so a relation left PARTIAL by that operand alone is READ in
  that interpretation. A record not attached to any object (`ObjectSet.unattached`) is in no slice; nothing is attached
  here by guess.

An object's interpretation space is the product of those choices over its records. Spaces of different objects do not
meet: an object whose every interpretation is dropped does not drop another's.

Within one interpretation. The concepts asserted are those the slice satisfies (`object_theory.satisfies`), closed over
`ConceptDef.entails` (an entailed concept is added whether or not its own constitutive conditions hold). If any asserted
concept excludes another asserted one, the interpretation is dropped (`mutual_exclusion`). Otherwise, in theory order,
each asserted concept yields its `(bank, sign)` projections (`project_concept` for a satisfied concept; for a concept
only entailed, each of its projections signed by `sign_of_projection` over the slice). The object's cell for that bank is
opened once with `cell.start(BANK_BIPOLARITY[bank])`, then narrowed with `cell.intersect` to the state of the sign
(POS, NEG or ZERO: the projection asserts the bank applies, so never SILENT). `cell.intersect` is the only operation that
changes a cell. A cell that narrows to mask 0 (two projections demand incompatible signs, or NEG lands on a unipolar bank,
which opens without NEG) makes the interpretation inconsistent: it is dropped (`empty_cell`), never given a forced sign.

Across survivors. Per object per bank, the cell is the union of the survivors' masks: every state possible under any
survivor. A survivor that did not project onto the bank holds it at its opening state (`cell.start`), so it says nothing
and the union is the opening state. A bank with one state across the survivors has resolved; a bank with several is open.
The open states are the survivors' own: ZERO and SILENT are never added to stand in for the openness. An object with
records and no surviving interpretation places nothing: its records are listed in `unplaced`, for the residual stage.

Provenance. Each surviving interpretation lists, for each projection it made, the concept, bank and sign, and the records
of the slice that individually satisfy some condition the concept's projection rests on (its constitutive conditions and
the sign case that decided the sign).

This module is pure: no I/O, no DB, no side effects. It imports only the stdlib, `cell`, `contract` and the card modules
`object_theory`, `objects`, `recognition`, `relations` and `semantic_read`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import product

from .. import cell
from ..contract import BANK_BIPOLARITY, Bank
from .object_theory import (
    ConceptDef,
    Condition,
    FunctionCondition,
    ObjectTheory,
    Projection,
    ReadingSlice,
    holds,
    project_concept,
    satisfies,
    sign_of_projection,
)
from .objects import ObjectSet
from .recognition import UNRESOLVED_FUNCTIONS, Frame
from .relations import Operand, Relation, relation_status
from .semantic_read import CardReading
from .statement import Statement

MUTUAL_EXCLUSION = "mutual_exclusion"
EMPTY_CELL = "empty_cell"
DROP_REASONS: frozenset[str] = frozenset({MUTUAL_EXCLUSION, EMPTY_CELL})
"""Why an interpretation was dropped: two asserted concepts exclude each other, or a bank's cell narrowed to mask 0."""

_SIGN_STATE: dict[str, int] = {"POS": cell.POS, "NEG": cell.NEG, "ZERO": cell.ZERO}
_BANK_ORDER: dict[Bank, int] = {bank: index for index, bank in enumerate(Bank)}


@dataclass(frozen=True)
class FunctionChoice:
    """One record's governing function, chosen from its frame candidates."""

    record: str
    function: str


@dataclass(frozen=True)
class OperandChoice:
    """One REFERENCE operand (by its index in the relation's operands) read as the term naming `candidate`."""

    record: str
    operand: int
    candidate: str


@dataclass(frozen=True)
class ProjectionProvenance:
    """One projection a surviving interpretation made: the concept, the bank, the sign, and the records resting on it."""

    concept: str
    bank: Bank
    sign: str
    records: tuple[str, ...]


@dataclass(frozen=True)
class BankCell:
    """One bank's cell (its mask) under one interpretation."""

    bank: Bank
    mask: int


@dataclass(frozen=True)
class Interpretation:
    """A surviving interpretation of one object: its choices, the concepts asserted, its cells, and provenance."""

    object: str
    functions: tuple[FunctionChoice, ...]
    operands: tuple[OperandChoice, ...]
    concepts: tuple[str, ...]
    cells: tuple[BankCell, ...]
    provenance: tuple[ProjectionProvenance, ...]


@dataclass(frozen=True)
class DroppedInterpretation:
    """An interpretation that was inconsistent: `reason` is in `DROP_REASONS`; `detail` names what clashed.

    For `mutual_exclusion` the detail is the two concept ids, joined by "|", in theory order; for `empty_cell` it is the
    bank's value.
    """

    object: str
    functions: tuple[FunctionChoice, ...]
    operands: tuple[OperandChoice, ...]
    reason: str
    detail: str


@dataclass(frozen=True)
class ObjectBank:
    """One object's cell for one bank: the union of its surviving interpretations' masks."""

    object: str
    bank: Bank
    mask: int

    @property
    def resolved(self) -> bool:
        """Whether one state remains."""
        return cell.is_decided(self.mask)

    @property
    def open(self) -> bool:
        """Whether several states remain."""
        return cell.is_residual(self.mask)


@dataclass(frozen=True)
class Interpretations:
    """What the projection stage leaves: survivors, dropped, the unioned cells, and the records that placed nothing.

    `placements` lists, per object (in `ObjectSet.object_ids` order) and per bank (in `Bank` order), the union of the
    survivors' masks, for each bank some survivor projected onto. `unplaced` lists the records (in attachment order) of
    every object that has records and no surviving interpretation.
    """

    interpretations: tuple[Interpretation, ...]
    dropped: tuple[DroppedInterpretation, ...]
    placements: tuple[ObjectBank, ...]
    unplaced: tuple[str, ...]
    object_theory_version: str

    def of_object(self, object_id: str) -> tuple[Interpretation, ...]:
        """The surviving interpretations of this object."""
        return tuple(item for item in self.interpretations if item.object == object_id)

    def mask(self, object_id: str, bank: Bank) -> int | None:
        """The unioned mask of this object's bank, or None when no survivor projected onto it."""
        for item in self.placements:
            if item.object == object_id and item.bank == bank:
                return item.mask
        return None


def project(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    object_theory: ObjectTheory,
) -> Interpretations:
    """Project each object's records through `object_theory` by constraint propagation. Pure; decides no residual."""
    statements = {item.id: item for item in reading.statements}
    relations = {item.id: item for item in reading.relations}
    governing = {entry.record_id: entry.functions for entry in frame}
    named = _named_functions(object_theory)

    survivors: list[Interpretation] = []
    dropped: list[DroppedInterpretation] = []
    placements: list[ObjectBank] = []
    unplaced: list[str] = []
    for object_id in objects.object_ids:
        records = objects.attached_to(object_id)
        if not records:
            continue
        kept: list[Interpretation] = []
        for functions, operands in _choices(records, relations, governing, named):
            outcome = _interpret(
                object_id,
                records,
                statements,
                relations,
                governing,
                functions,
                operands,
                object_theory,
            )
            if isinstance(outcome, Interpretation):
                kept.append(outcome)
            else:
                dropped.append(outcome)
        if kept:
            survivors.extend(kept)
            placements.extend(_union(object_id, kept))
        else:
            unplaced.extend(records)
    return Interpretations(
        interpretations=tuple(survivors),
        dropped=tuple(dropped),
        placements=tuple(placements),
        unplaced=tuple(unplaced),
        object_theory_version=object_theory.object_theory_version,
    )


# ---------------------------------------------------------------------------------------------------
# The space of interpretations
# ---------------------------------------------------------------------------------------------------


def _named_functions(object_theory: ObjectTheory) -> frozenset[str]:
    """The functions some `FunctionCondition` of the theory names: the only ones its conditions can tell apart."""
    found: set[str] = set()
    for concept in object_theory.concepts:
        for condition in _all_conditions(concept):
            if isinstance(condition, FunctionCondition):
                found |= condition.functions
    return frozenset(found)


def _all_conditions(concept: ConceptDef) -> tuple[Condition, ...]:
    """Every condition a concept rests on: its constitutive ones and those of every sign case of every projection."""
    found: list[Condition] = list(concept.constitutive)
    for projection in concept.projections:
        for case in projection.cases:
            found.extend(case.when)
    return tuple(found)


def _function_classes(
    candidates: tuple[str, ...], named: frozenset[str]
) -> tuple[str, ...]:
    """The distinct governing-function choices among `candidates`, in the frame's order.

    Candidates the theory does not name are one choice, stood for by the first of them.
    """
    chosen: list[str] = []
    unnamed_seen = False
    for function in candidates:
        if function in named:
            chosen.append(function)
        elif not unnamed_seen:
            unnamed_seen = True
            chosen.append(function)
    return tuple(chosen)


def _open_operands(relation: Relation) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """The (index, candidates) of the relation's REFERENCE operands that hold several candidates."""
    return tuple(
        (index, operand.candidates)
        for index, operand in enumerate(relation.operands)
        if operand.kind == "REFERENCE" and len(operand.candidates) > 1
    )


def _choices(
    records: Sequence[str],
    relations: dict[str, Relation],
    governing: dict[str, tuple[str, ...]],
    named: frozenset[str],
) -> list[tuple[tuple[FunctionChoice, ...], tuple[OperandChoice, ...]]]:
    """The product of one object's open choices, in a fixed order: functions by record, then operands by record."""
    function_slots: list[tuple[str, tuple[str, ...]]] = []
    operand_slots: list[tuple[str, int, tuple[str, ...]]] = []
    for record in records:
        candidates = governing.get(record, UNRESOLVED_FUNCTIONS)
        if len(candidates) > 1:
            function_slots.append((record, _function_classes(candidates, named)))
        relation = relations.get(record)
        if relation is not None:
            operand_slots.extend(
                (record, index, found) for index, found in _open_operands(relation)
            )
    function_sets = product(*(slot[1] for slot in function_slots))
    operand_sets = list(product(*(slot[2] for slot in operand_slots)))
    return [
        (
            tuple(
                FunctionChoice(slot[0], function)
                for slot, function in zip(function_slots, picked, strict=True)
            ),
            tuple(
                OperandChoice(slot[0], slot[1], found)
                for slot, found in zip(operand_slots, resolved, strict=True)
            ),
        )
        for picked in function_sets
        for resolved in operand_sets
    ]


# ---------------------------------------------------------------------------------------------------
# One interpretation
# ---------------------------------------------------------------------------------------------------


def _resolve_operands(relation: Relation, choices: dict[int, str]) -> Relation:
    """The relation with each chosen REFERENCE operand read as the term naming its candidate; status follows."""
    if not choices:
        return relation
    operands = tuple(
        Operand(kind="TERM", ref=choices[index], text=choices[index], role=operand.role)
        if index in choices
        else operand
        for index, operand in enumerate(relation.operands)
    )
    return replace(relation, operands=operands, status=relation_status(operands))


def _slice(
    records: Sequence[str],
    statements: dict[str, Statement],
    relations: dict[str, Relation],
    governing: dict[str, tuple[str, ...]],
    functions: dict[str, str],
    operands: tuple[OperandChoice, ...],
) -> tuple[ReadingSlice, dict[str, ReadingSlice]]:
    """The object's slice under one interpretation, and each record's own one-record slice (for provenance)."""
    by_relation: dict[str, dict[int, str]] = {}
    for choice in operands:
        by_relation.setdefault(choice.record, {})[choice.operand] = choice.candidate
    statement_list: list[Statement] = []
    relation_list: list[Relation] = []
    each: dict[str, ReadingSlice] = {}
    every: set[str] = set()
    for record in records:
        function = functions.get(record)
        if function is None:
            candidates = governing.get(record, UNRESOLVED_FUNCTIONS)
            function = candidates[0] if len(candidates) == 1 else ""
        established = (
            frozenset()
            if not function or (function,) == UNRESOLVED_FUNCTIONS
            else frozenset({function})
        )
        every |= established
        if record in statements:
            statement_list.append(statements[record])
            each[record] = ReadingSlice(
                statements=(statements[record],), governing_functions=established
            )
        elif record in relations:
            resolved = _resolve_operands(relations[record], by_relation.get(record, {}))
            relation_list.append(resolved)
            each[record] = ReadingSlice(
                relations=(resolved,), governing_functions=established
            )
    whole = ReadingSlice(
        relations=tuple(relation_list),
        statements=tuple(statement_list),
        governing_functions=frozenset(every),
    )
    return whole, each


def _asserted(
    object_theory: ObjectTheory, reading_slice: ReadingSlice
) -> tuple[frozenset[str], frozenset[str]]:
    """The concept ids asserted (satisfied, closed over entails) and, of them, those that are satisfied themselves."""
    satisfied = frozenset(
        c.id for c in object_theory.concepts if satisfies(c, reading_slice)
    )
    asserted = set(satisfied)
    frontier = list(satisfied)
    while frontier:
        concept = object_theory.concept(frontier.pop())
        if concept is None:
            continue
        for entailed in concept.entails:
            if entailed not in asserted:
                asserted.add(entailed)
                frontier.append(entailed)
    return frozenset(asserted), satisfied


def _clash(object_theory: ObjectTheory, asserted: frozenset[str]) -> str:
    """The first two asserted concepts (in theory order) one of which excludes the other, as "a|b"; "" if none."""
    ordered = [c for c in object_theory.concepts if c.id in asserted]
    for first in ordered:
        for second in ordered:
            if second.id in first.excludes:
                return f"{first.id}|{second.id}"
    return ""


def _projections(
    concept: ConceptDef, reading_slice: ReadingSlice, satisfied: bool
) -> tuple[tuple[Projection, str], ...]:
    """The concept's projections with their signs over the slice, in projection order."""
    if satisfied:
        signs = project_concept(concept, reading_slice)
        return tuple(zip(concept.projections, (sign for _, sign in signs), strict=True))
    return tuple((p, sign_of_projection(p, reading_slice)) for p in concept.projections)


def _supporting(
    concept: ConceptDef,
    projection: Projection,
    reading_slice: ReadingSlice,
    each: dict[str, ReadingSlice],
) -> tuple[str, ...]:
    """The records that individually satisfy a condition this projection of the concept rests on."""
    conditions: list[Condition] = list(concept.constitutive)
    for case in projection.cases:
        if all(holds(condition, reading_slice) for condition in case.when):
            conditions.extend(case.when)
            break
    return tuple(
        record
        for record, single in each.items()
        if any(holds(condition, single) for condition in conditions)
    )


def _interpret(
    object_id: str,
    records: Sequence[str],
    statements: dict[str, Statement],
    relations: dict[str, Relation],
    governing: dict[str, tuple[str, ...]],
    functions: tuple[FunctionChoice, ...],
    operands: tuple[OperandChoice, ...],
    object_theory: ObjectTheory,
) -> Interpretation | DroppedInterpretation:
    chosen = {item.record: item.function for item in functions}
    whole, each = _slice(records, statements, relations, governing, chosen, operands)
    asserted, satisfied = _asserted(object_theory, whole)

    clash = _clash(object_theory, asserted)
    if clash:
        return DroppedInterpretation(
            object_id, functions, operands, MUTUAL_EXCLUSION, clash
        )

    cells: dict[Bank, int] = {}
    made: list[ProjectionProvenance] = []
    for concept in object_theory.concepts:
        if concept.id not in asserted:
            continue
        for projection, sign in _projections(concept, whole, concept.id in satisfied):
            bank = projection.bank
            opened = cells[bank] if bank in cells else cell.start(BANK_BIPOLARITY[bank])
            cells[bank] = cell.intersect(opened, _SIGN_STATE[sign])
            if cell.is_conflict(cells[bank]):
                return DroppedInterpretation(
                    object_id, functions, operands, EMPTY_CELL, bank.value
                )
            made.append(
                ProjectionProvenance(
                    concept.id,
                    bank,
                    sign,
                    _supporting(concept, projection, whole, each),
                )
            )
    return Interpretation(
        object=object_id,
        functions=functions,
        operands=operands,
        concepts=tuple(c.id for c in object_theory.concepts if c.id in asserted),
        cells=tuple(
            BankCell(bank, mask)
            for bank, mask in sorted(cells.items(), key=lambda kv: _BANK_ORDER[kv[0]])
        ),
        provenance=tuple(made),
    )


# ---------------------------------------------------------------------------------------------------
# Across survivors
# ---------------------------------------------------------------------------------------------------


def _union(object_id: str, kept: Sequence[Interpretation]) -> tuple[ObjectBank, ...]:
    """Per bank some survivor projected onto, the union of the survivors' masks (a silent survivor holds the opening)."""
    banks = sorted(
        {item.bank for kept_one in kept for item in kept_one.cells},
        key=lambda b: _BANK_ORDER[b],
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


__all__ = [
    "DROP_REASONS",
    "EMPTY_CELL",
    "MUTUAL_EXCLUSION",
    "BankCell",
    "DroppedInterpretation",
    "FunctionChoice",
    "Interpretation",
    "Interpretations",
    "ObjectBank",
    "OperandChoice",
    "ProjectionProvenance",
    "project",
]
