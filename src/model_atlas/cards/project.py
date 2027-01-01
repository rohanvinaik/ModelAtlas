"""Projection over configuration-cells (card-position-encode, design sections 2 and 5, stages 3 and 4).

`project(reading, frame, objects, geometry, object_theory, *, quantities=())` says, for each object of one reading, which
configurations of each bank the object-theory leaves possible, over every way the recognition left the object's records
open. It is mechanism over the geometry and the object-theory it is given: it writes no concept content, maps no phrase
to a bank and decides no distinction a bank draws. What a concept is, which restriction it makes on which bank and at
which bound are the theory's; what a restriction admits is the geometry's; this module only establishes, derives,
narrows, prunes and unions.

A missing bank is a placement residual. A malformed restriction in an authored geometry is an error.

The `reading` is passed in because the object-theory's conditions test `Statement` and `Relation` content that the
`frame` and the `objects` reference only by id.

The slice. For each object that has records attached (`ObjectSet.attachments`), the statements and relations attached to
it, in attachment order, form its `ReadingSlice`. The slice's `governing_functions` is the set of the functions assigned
to those records by the interpretation (see below), so a `FunctionCondition` can evaluate; a record's function enters
the slice only when it is established: the `UNRESOLVED` sentinel never does. The slice's `quantities` are the caller's
`Quantity`s whose `evidence` names a record of the object; one that names none of its records is in no slice (nothing is
attached by guess), and the reading itself carries none.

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
concept excludes another asserted one, the interpretation is dropped (`mutual_exclusion`). Otherwise the facts each
satisfied concept establishes (`object_theory.establish_facts`) are pooled and closed under the theory's derivations
(`derive_facts`), and, in theory order, each satisfied concept yields its `(bank, restriction)` pairs
(`object_theory.resolved_rules`). The object's cell for a bank is opened once with `cell.start(geometry[bank])`, then
narrowed with `cell.intersect(cell, region(geometry[bank], restriction))`, so the cell holds the configurations every
restriction admits together (a magnitude bound and a membership on one bank narrow different constituents and both
hold). `cell.intersect` is the only operation that changes a cell. A cell that narrows to empty (two restrictions
admit no configuration together, or a NEG direction lands on a unipolar bank) makes the interpretation inconsistent: it
is dropped (`empty_cell`), never forced. An entailed concept that is not itself satisfied establishes no fact and no
restriction: the theory computes restrictions only for a satisfied concept.

Across survivors. Per object per bank, the cell is the union of the survivors' cells (`cell.union`): every configuration
possible under any survivor. A survivor that did not restrict the bank holds it at its opening (`cell.start`). The union
alone over-approximates, so the joint is kept as well: `ObjectJoint` holds, for each survivor in order, its cell for
every bank some survivor restricted (one row per survivor, one cell per bank: linear, never the product of the banks'
marginals). A cross-bank combination is possible only where one survivor's row allows every bank of it (`admits`); the
marginals never admit one that no survivor does. An object with records and no surviving interpretation places nothing:
its records are listed in `unplaced`, for the residual stage.

Provenance. Each surviving interpretation lists, for each restriction it made, the concept, bank, restriction, and the
records of the slice that individually satisfy some condition the contraction rests on (the concept's constitutive
conditions, the `when` of the rules that yield it, and the records its facts name as evidence).

The compatibility form without geometry still supports direct callers of the sign-cell API. Production
placement and preservation use the configured form, which retains joint alternatives.

This module is pure: no I/O, no DB, no side effects. It imports only the stdlib, `cell`, `contract` and the card modules
`geometry`, `object_theory`, `objects`, `recognition`, `relations` and `semantic_read`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import product
from typing import overload

from .. import cell
from ..cell import PositionCell
from ..contract import BANK_BIPOLARITY, Bank
from .geometry import BankGeometry, Region, Restriction, bank_geometries, region
from .object_theory import (
    ConceptDef,
    Condition,
    Fact,
    FunctionCondition,
    ObjectTheory,
    Projection,
    Quantity,
    ReadingSlice,
    derive_facts,
    establish_facts,
    has_geometry,
    RelationCondition,
    holds,
    project_concept,
    RestrictionRule,
    resolved_rules,
    witnesses,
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


class ProjectError(Exception):
    """Raised with a short code string as its only argument, e.g. "no_bank_geometry"."""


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
class ConfiguredBank:
    """One bank's configuration-cell under one interpretation."""

    bank: Bank
    position: PositionCell


@dataclass(frozen=True)
class RestrictionProvenance:
    """One contraction a surviving interpretation made: the concept, the bank, the restriction, and the records behind it."""

    concept: str
    bank: Bank
    restriction: Restriction
    records: tuple[str, ...]
    rule: RestrictionRule | None = None
    properties: tuple[str, ...] = ()


@dataclass(frozen=True)
class Interpretation:
    """A surviving interpretation of one object: its choices, the concepts asserted, its cells, and provenance.

    `cells` and `provenance` are the four-state form (the compatibility `project` fills them, the configured one leaves
    them empty). `facts`, `configurations` and `restrictions` are the configured form: the pooled facts closed under the
    derivations, the object's configuration-cell for each bank it restricted (in `Bank` order), and each contraction in
    the order it was made.
    """

    object: str
    functions: tuple[FunctionChoice, ...]
    operands: tuple[OperandChoice, ...]
    concepts: tuple[str, ...]
    cells: tuple[BankCell, ...]
    provenance: tuple[ProjectionProvenance, ...]
    facts: tuple[Fact, ...] = ()
    configurations: tuple[ConfiguredBank, ...] = ()
    restrictions: tuple[RestrictionProvenance, ...] = ()
    # Per-record establishment survives even when no projection is available.
    established: tuple[tuple[str, str], ...] = ()
    unavailable: tuple[tuple[str, Bank], ...] = ()

    def position(self, bank: Bank) -> PositionCell | None:
        """This interpretation's configuration-cell for the bank, or None when it did not restrict it."""
        for item in self.configurations:
            if item.bank == bank:
                return item.position
        return None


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
class ObjectConfiguration:
    """One object's configuration-cell for one bank: the union of its surviving interpretations' cells."""

    object: str
    bank: Bank
    position: PositionCell


Query = Mapping[Bank, PositionCell | Region]
"""A cross-bank combination asked of a joint: per bank, the configurations (a cell or a compiled region) wanted."""


@dataclass(frozen=True)
class ObjectJoint:
    """The interpretation-level joint of one object: its survivors' cells, side by side across the banks.

    `rows[i]` is the i-th surviving interpretation of the object (`Interpretations.of_object` order), holding one cell
    per bank of `banks` (the banks some survivor restricted; a survivor that did not holds the bank's opening). The joint
    is these rows and nothing larger: a combination across banks is possible only where a single row allows it, so the
    marginal unions never admit one no survivor allows. Nothing is expanded; a question is answered row by row.
    """

    object: str
    banks: tuple[Bank, ...]
    rows: tuple[tuple[PositionCell, ...], ...]

    def marginal(self, bank: Bank) -> PositionCell | None:
        """The union over the rows of the bank's cells, or None when no survivor restricted the bank."""
        if bank not in self.banks:
            return None
        column = self.banks.index(bank)
        return cell.union(row[column] for row in self.rows)

    def admits(self, query: Query) -> bool:
        """Whether one survivor allows the whole combination: every queried bank's cell shares a configuration with it.

        A bank no survivor restricted is not constrained by the joint and is ignored. No rows admit nothing.
        """
        return any(self._allows(row, query) for row in self.rows)

    def given(self, query: Query) -> ObjectJoint:
        """The joint with only the rows that admit `query`, each queried bank's cell narrowed by it (`cell.intersect`)."""
        kept: list[tuple[PositionCell, ...]] = []
        for row in self.rows:
            if not self._allows(row, query):
                continue
            kept.append(
                tuple(
                    cell.intersect(position, _as_region(query[bank]))
                    if bank in query
                    else position
                    for bank, position in zip(self.banks, row, strict=True)
                )
            )
        return replace(self, rows=tuple(kept))

    def _allows(self, row: tuple[PositionCell, ...], query: Query) -> bool:
        return all(
            cell.possible(position, query[bank])
            for bank, position in zip(self.banks, row, strict=True)
            if bank in query
        )


def _as_region(wanted: PositionCell | Region) -> Region:
    return wanted.region if isinstance(wanted, PositionCell) else wanted


@dataclass(frozen=True)
class Interpretations:
    """What the projection stage leaves: survivors, dropped, the unioned cells, and the records that placed nothing.

    `placements` lists, per object (in `ObjectSet.object_ids` order) and per bank (in `Bank` order), the union of the
    survivors' masks, for each bank some survivor projected onto (the compatibility form). `configurations` lists the
    same per object and bank as the union of the survivors' configuration-cells, and `joints` the interpretation-level
    joint of each object that has survivors (the configured form; `geometry_version` is the geometries' version, "" for
    the compatibility form). `unplaced` lists the records (in attachment order) of every object that has records and no
    surviving interpretation.
    """

    interpretations: tuple[Interpretation, ...]
    dropped: tuple[DroppedInterpretation, ...]
    placements: tuple[ObjectBank, ...]
    unplaced: tuple[str, ...]
    object_theory_version: str
    configurations: tuple[ObjectConfiguration, ...] = ()
    joints: tuple[ObjectJoint, ...] = ()
    geometry_version: str = ""

    def of_object(self, object_id: str) -> tuple[Interpretation, ...]:
        """The surviving interpretations of this object."""
        return tuple(item for item in self.interpretations if item.object == object_id)

    def mask(self, object_id: str, bank: Bank) -> int | None:
        """The unioned mask of this object's bank, or None when no survivor projected onto it."""
        for item in self.placements:
            if item.object == object_id and item.bank == bank:
                return item.mask
        return None

    def configuration(self, object_id: str, bank: Bank) -> PositionCell | None:
        """The unioned configuration-cell of this object's bank, or None when no survivor restricted it."""
        for item in self.configurations:
            if item.object == object_id and item.bank == bank:
                return item.position
        return None

    def joint(self, object_id: str) -> ObjectJoint | None:
        """The interpretation-level joint of this object's survivors, or None when it has none."""
        for item in self.joints:
            if item.object == object_id:
                return item
        return None


Interpret = Callable[
    [str, Sequence[str], tuple[FunctionChoice, ...], tuple[OperandChoice, ...]],
    Interpretation | DroppedInterpretation,
]
"""One interpretation of one object (its id, its records, its function and operand choices): kept or dropped."""


@overload
def project(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
    *,
    quantities: Sequence[Quantity] = (),
) -> Interpretations: ...
@overload
def project(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    geometry: ObjectTheory,
) -> Interpretations: ...
def project(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    geometry: Mapping[Bank, BankGeometry] | ObjectTheory,
    object_theory: ObjectTheory | None = None,
    *,
    quantities: Sequence[Quantity] = (),
) -> Interpretations:
    """Project each object's records through `object_theory` over the bank geometries. Pure; decides no residual.

    Given `geometry` (a `Bank` -> `BankGeometry` mapping) and `object_theory`: the configured form, over
    configuration-cells (`quantities` are the typed quantities the reader parsed, attached to an object by the records
    their `evidence` names). Given the object-theory alone in the fourth place: the compatibility form over four-state
    masks (no quantities). Anything else raises `ProjectError` ("missing_object_theory" or "bad_arguments").
    """
    if isinstance(geometry, ObjectTheory):
        if object_theory is not None or quantities:
            raise ProjectError("bad_arguments")
        return _project_signs(reading, frame, objects, geometry)
    if object_theory is None:
        raise ProjectError("missing_object_theory")
    return _project_configured(
        reading, frame, objects, bank_geometries(geometry), object_theory, tuple(quantities)
    )


def _drive(
    objects: ObjectSet,
    object_theory: ObjectTheory,
    relations: dict[str, Relation],
    governing: dict[str, tuple[str, ...]],
    interpret: Interpret,
    contexts: Mapping[str, str] | None = None,
) -> tuple[dict[str, list[Interpretation]], list[DroppedInterpretation], list[str]]:
    """Every object's interpretations, split into the survivors by object (in object order), the dropped, the unplaced."""
    named = _named_functions(object_theory)
    survivors: dict[str, list[Interpretation]] = {}
    dropped: list[DroppedInterpretation] = []
    unplaced: list[str] = []
    for object_id in objects.object_ids:
        records = objects.attached_to(object_id)
        if not records:
            continue
        kept: list[Interpretation] = []
        for functions, operands in _choices(records, relations, governing, named, contexts):
            outcome = interpret(object_id, records, functions, operands)
            if isinstance(outcome, Interpretation):
                kept.append(outcome)
            else:
                dropped.append(outcome)
        if kept:
            survivors[object_id] = kept
        else:
            unplaced.extend(records)
    return survivors, dropped, unplaced


def _project_signs(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    object_theory: ObjectTheory,
) -> Interpretations:
    """The compatibility form: four-state masks from the concepts' sign projections."""
    statements = {item.id: item for item in reading.statements}
    relations = {item.id: item for item in reading.relations}
    governing = {entry.record_id: entry.functions for entry in frame}

    def interpret(
        object_id: str,
        records: Sequence[str],
        functions: tuple[FunctionChoice, ...],
        operands: tuple[OperandChoice, ...],
    ) -> Interpretation | DroppedInterpretation:
        return _interpret(
            object_id,
            records,
            statements,
            relations,
            governing,
            functions,
            operands,
            object_theory,
        )

    survivors, dropped, unplaced = _drive(
        objects, object_theory, relations, governing, interpret, reading.governing_context
    )
    return Interpretations(
        interpretations=tuple(item for kept in survivors.values() for item in kept),
        dropped=tuple(dropped),
        placements=tuple(
            united
            for object_id, kept in survivors.items()
            for united in _union(object_id, kept)
        ),
        unplaced=tuple(unplaced),
        object_theory_version=object_theory.object_theory_version,
    )


def _project_configured(
    reading: CardReading,
    frame: Frame,
    objects: ObjectSet,
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
    quantities: tuple[Quantity, ...],
) -> Interpretations:
    """The configured form: configuration-cells narrowed by the concepts' restrictions, with the joint kept."""
    statements = {item.id: item for item in reading.statements}
    relations = {item.id: item for item in reading.relations}
    governing = {entry.record_id: entry.functions for entry in frame}

    def interpret(
        object_id: str,
        records: Sequence[str],
        functions: tuple[FunctionChoice, ...],
        operands: tuple[OperandChoice, ...],
    ) -> Interpretation | DroppedInterpretation:
        return _interpret_configured(
            object_id,
            records,
            statements,
            relations,
            governing,
            functions,
            operands,
            bound_quantities(objects, object_id, quantities),
            geometry,
            object_theory,
        )

    # Only enumerate choices which the configured theory can distinguish.
    # The full frame and unresolved operands remain available to the residuals.
    tests = [_all_conditions(concept) for concept in object_theory.concepts]
    relation_kinds = {c.kind for group in tests for c in group if isinstance(c, RelationCondition)}
    branching = {key: r for key, r in relations.items() if r.kind in relation_kinds}
    function_tests = [
        tuple(c for c in group if not isinstance(c, FunctionCondition))
        for group in tests if any(isinstance(c, FunctionCondition) for c in group)
    ]
    relevant = {}
    for key, candidates in governing.items():
        if len(candidates) < 2 or key in branching:
            relevant[key] = candidates
            continue
        witness = ReadingSlice(
            statements=(statements[key],) if key in statements else (),
            quantities=_named_by(quantities, key),
        )
        if any(not terms or any(holds(c, witness) for c in terms) for terms in function_tests):
            relevant[key] = candidates
    survivors, dropped, unplaced = _drive(
        objects, object_theory, branching, relevant, interpret, reading.governing_context
    )
    configurations: list[ObjectConfiguration] = []
    joints: list[ObjectJoint] = []
    for object_id, kept in survivors.items():
        joint = _joint(object_id, kept, geometry)
        joints.append(joint)
        for bank in joint.banks:
            position = joint.marginal(bank)
            if position is not None:
                configurations.append(ObjectConfiguration(object_id, bank, position))
    return Interpretations(
        interpretations=tuple(item for kept in survivors.values() for item in kept),
        dropped=tuple(dropped),
        placements=(),
        unplaced=tuple(unplaced),
        object_theory_version=object_theory.object_theory_version,
        configurations=tuple(configurations),
        joints=tuple(joints),
        geometry_version="|".join(
            sorted({g.geometry_version for g in geometry.values()})
        ),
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
    for rule in concept.restrictions:
        found.extend(rule.when)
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
    contexts: Mapping[str, str] | None = None,
) -> list[tuple[tuple[FunctionChoice, ...], tuple[OperandChoice, ...]]]:
    """The product of one object's open choices, in a fixed order: functions by record, then operands by record."""
    # Records governed by one context share one choice. In particular a long
    # front matter list must not generate a Cartesian power of that choice.
    function_slots: dict[str, tuple[str, ...]] = {}
    context_of: dict[str, str] = {}
    operand_slots: list[tuple[str, int, tuple[str, ...]]] = []
    for record in records:
        candidates = governing.get(record, UNRESOLVED_FUNCTIONS)
        if len(candidates) > 1:
            context = (contexts or {}).get(record, record)
            context_of[record] = context
            function_slots[context] = _function_classes(candidates, named)
        relation = relations.get(record)
        if relation is not None:
            operand_slots.extend(
                (record, index, found) for index, found in _open_operands(relation)
            )
    function_sets = product(*function_slots.values())
    operand_sets = list(product(*(slot[2] for slot in operand_slots)))
    return [
        (
            tuple(
                FunctionChoice(record, choices[context])
                for record, context in context_of.items()
            ),
            tuple(
                OperandChoice(slot[0], slot[1], found)
                for slot, found in zip(operand_slots, resolved, strict=True)
            ),
        )
        for picked in function_sets
        for choices in (dict(zip(function_slots, picked, strict=True)),)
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
    quantities: Sequence[Quantity] = (),
) -> tuple[ReadingSlice, dict[str, ReadingSlice]]:
    """The object's slice under one interpretation, and each record's own one-record slice (for provenance).

    `quantities` are the object's own (those whose evidence names one of its records); a record's one-record slice
    holds those whose evidence names that record.
    """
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
                statements=(statements[record],),
                governing_functions=established,
                quantities=_named_by(quantities, record),
            )
        elif record in relations:
            resolved = _resolve_operands(relations[record], by_relation.get(record, {}))
            relation_list.append(resolved)
            each[record] = ReadingSlice(
                relations=(resolved,),
                governing_functions=established,
                quantities=_named_by(quantities, record),
            )
    whole = ReadingSlice(
        relations=tuple(relation_list),
        statements=tuple(statement_list),
        governing_functions=frozenset(every),
        records=tuple(each.values()),
        quantities=tuple(quantities),
    )
    return whole, each


def _named_by(quantities: Sequence[Quantity], record: str) -> tuple[Quantity, ...]:
    """The quantities whose evidence names this record."""
    return tuple(item for item in quantities if record in item.evidence)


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
    conditions = concept.constitutive
    for case in projection.cases:
        if witnesses((*conditions, *case.when), reading_slice):
            conditions += case.when
            break
    sources = witnesses(conditions, reading_slice)
    return tuple(record for record, single in each.items() if single in sources)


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
# One interpretation, over configuration-cells
# ---------------------------------------------------------------------------------------------------


def _bank_geometry(geometry: Mapping[Bank, BankGeometry], bank: Bank) -> BankGeometry:
    """The bank's geometry; a restriction on a bank the mapping lacks is a seed/geometry mismatch and raises."""
    found = geometry.get(bank)
    if found is None:
        raise ProjectError("no_bank_geometry")
    return found


def bound_quantities(
    objects: ObjectSet, object_id: str, quantities: Sequence[Quantity]
) -> tuple[Quantity, ...]:
    """Require both a matching subject and an attached record. Normalize aliases before joining."""
    subjects = {object_id}
    for artifact in objects.artifacts:
        if artifact.id == object_id:
            subjects.add(artifact.participant)
            if artifact.designation:
                subjects.add(artifact.designation)
            if artifact.disclosed:
                subjects.update(("this_model", objects.model_id))
    records = set(objects.attached_to(object_id))
    return tuple(
        replace(q, subject=object_id) for q in quantities
        if q.subject in subjects and q.evidence and set(q.evidence) <= records
    )


def _support(
    rule: RestrictionRule, sources: Sequence[ReadingSlice], facts: tuple[Fact, ...],
    each: dict[str, ReadingSlice], theory: ObjectTheory,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Walk the derivation backwards so both operands are cited and counted as used."""
    used = {p for p in (rule.point_from, rule.lo_from, rule.hi_from) if p}
    cited = {r.id for s in sources for r in s.statements} | {
        r.id for s in sources for r in s.relations
    }
    pending = list(used)
    derivations = {d.id: d for d in theory.derivations}
    while pending:
        name = pending.pop()
        for fact in facts:
            if fact.property != name or not fact.evidence:
                continue
            derivation = derivations.get(fact.evidence[0])
            if derivation is None or derivation.output != name:
                cited.update(fact.evidence[1:])
            else:
                pending.extend(p for p in derivation.inputs if p not in used)
                used.update(derivation.inputs)
    return tuple(r for r in each if r in cited), tuple(sorted(used))


def _interpret_configured(
    object_id: str,
    records: Sequence[str],
    statements: dict[str, Statement],
    relations: dict[str, Relation],
    governing: dict[str, tuple[str, ...]],
    functions: tuple[FunctionChoice, ...],
    operands: tuple[OperandChoice, ...],
    quantities: tuple[Quantity, ...],
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
) -> Interpretation | DroppedInterpretation:
    chosen = {item.record: item.function for item in functions}
    whole, each = _slice(
        records, statements, relations, governing, chosen, operands, quantities
    )
    asserted, satisfied = _asserted(object_theory, whole)

    clash = _clash(object_theory, asserted)
    if clash:
        return DroppedInterpretation(
            object_id, functions, operands, MUTUAL_EXCLUSION, clash
        )

    holding = [c for c in object_theory.concepts if c.id in satisfied]
    facts = derive_facts(
        tuple(fact for c in holding for fact in establish_facts(c, whole)),
        object_theory,
    )
    positions: dict[Bank, PositionCell] = {}
    made: list[RestrictionProvenance] = []
    established: list[tuple[str, str]] = []
    unavailable: list[tuple[str, Bank]] = []
    for concept in holding:
        for source in witnesses(concept.constitutive, whole):
            held: tuple[Statement | Relation, ...] = (*source.statements, *source.relations)
            for record in held:
                established.append((record.id, concept.id))
                unavailable.extend((record.id, r.bank) for r in concept.restrictions
                                   if not has_geometry(r, geometry) and witnesses((*concept.constitutive, *r.when), whole))
        for rule, restriction, sources in resolved_rules(concept, whole, facts, geometry):
            bank = rule.bank
            if bank not in geometry:
                continue
            bank_geometry = geometry[bank]
            opened = positions[bank] if bank in positions else cell.start(bank_geometry)
            narrowed = cell.intersect(opened, region(bank_geometry, restriction))
            if cell.empty(narrowed):
                return DroppedInterpretation(
                    object_id, functions, operands, EMPTY_CELL, bank.value
                )
            positions[bank] = narrowed
            _support_records, properties = _support(rule, sources, facts, each, object_theory)
            made.append(
                RestrictionProvenance(
                    concept.id,
                    bank,
                    restriction,
                    _support_records,
                    rule,
                    properties,
                )
            )
    return Interpretation(
        object=object_id,
        functions=functions,
        operands=operands,
        concepts=tuple(c.id for c in object_theory.concepts if c.id in asserted),
        cells=(),
        provenance=(),
        facts=facts,
        configurations=tuple(
            ConfiguredBank(bank, position)
            for bank, position in sorted(
                positions.items(), key=lambda kv: _BANK_ORDER[kv[0]]
            )
        ),
        restrictions=tuple(made),
        established=tuple(dict.fromkeys(established)),
        unavailable=tuple(dict.fromkeys(unavailable)),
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
            key=lambda b: _BANK_ORDER[b],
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
    return held if held is not None else cell.start(geometry[bank])


__all__ = [
    "DROP_REASONS",
    "EMPTY_CELL",
    "MUTUAL_EXCLUSION",
    "BankCell",
    "ConfiguredBank",
    "DroppedInterpretation",
    "FunctionChoice",
    "Interpretation",
    "Interpretations",
    "ObjectBank",
    "ObjectConfiguration",
    "ObjectJoint",
    "OperandChoice",
    "ProjectError",
    "ProjectionProvenance",
    "Query",
    "RestrictionProvenance",
    "bound_quantities",
    "project",
]
