"""Object-theory: the representation and mechanism by which a concept projects onto the banks.

An object-theory says what each concept IS, by its constitutive relationships (which reader
relations or statement predicates establish it), what it entails and excludes, and its
projections: for each bank it bears on, a rule from the established sub-reading to a sign.

This module is the representation and the mechanism only. It holds NO concept content: the
types, the loader (`load_object_theory`, which reads a seed given as data) and the pure total
functions `satisfies` and `project_concept`. The one exception is `fixture_object_theory`,
a small, deliberately generic theory for tests, labelled as such; it is not a production seed.

A concept's conditions may also test the governing disclosure function of the record that carries the
evidence (`FunctionCondition`), supplied by the caller in the slice; and a projection names the
construction-history edge-kinds across which it transfers to a derived object (`travels_across`,
read through `projection_travels`); so does a restriction rule (`RestrictionRule.travels_across`, read through
`restriction_travels`).

A projection's sign is one of `SIGN_CODES` ("POS", "NEG", "ZERO"). SILENT is the absence of
evidence, decided downstream; a projection never yields it.

Facts, derivations, restrictions. Before any positional consequence the theory establishes typed
`Fact`s (a subject's property, with a value, units, an exactness and the evidence that established it)
from the `Quantity`s the reader parsed, through a satisfied concept's `FactRule`s (`establish_facts`);
it runs its `Derivation`s, pure arithmetic rules given as data, over them to a fixpoint
(`derive_facts`); and a concept's `RestrictionRule`s compute, from those facts, geometry
`Restriction`s on admissible positions (`restrictions_of`). `project_concept` stays the sign-only view.
None of the rules here is content: they are data a seed supplies.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib,
`contract`, `geometry`, `relations` and `statement`.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

from ..contract import Bank
from .geometry import (
    EXACT,
    RESTRICTION_KINDS,
    BankGeometry,
    GeometryError,
    Magnitude,
    Restriction,
    point_for_quantity,
)
from .relations import RELATION_KINDS, STATUSES, Relation
from .statement import MODALITIES, POLARITIES, Literal, Statement

SIGN_CODES: frozenset[str] = frozenset({"POS", "NEG", "ZERO"})
"""The signs a projection may yield. Never SILENT: silence is absence of evidence."""

EXACTNESS_CODES: tuple[str, ...] = ("exact", "estimate", "bound", "range")
"""How firmly a quantity or fact is known, strongest to weakest. A "range" carries a `high` end."""

_EXACTNESS_RANK: dict[str, int] = {code: i for i, code in enumerate(EXACTNESS_CODES)}

DERIVATION_OPS: frozenset[str] = frozenset(
    {"product", "sum", "difference", "ratio", "min", "max"}
)
"""The arithmetic a derivation may apply to its inputs, in order. `difference` and `ratio` take exactly two."""

_ANY = ""
"""A condition field left at this value does not constrain."""


class ObjectTheoryError(Exception):
    """Raised with a short code string as its only argument, e.g. "bad_sign"."""


@dataclass(frozen=True)
class RelationCondition:
    """Holds when the slice has a relation of `kind` (and, if `role` is set, one of its operands has that role).

    `status` is the status the relation must have ("READ" by default, so a relation with an unread
    operand does not establish anything); `""` accepts any status.
    """

    kind: str
    role: str = _ANY
    status: str = "READ"

    def __post_init__(self) -> None:
        if self.kind not in RELATION_KINDS:
            raise ObjectTheoryError("bad_relation_kind")
        if self.status != _ANY and self.status not in STATUSES:
            raise ObjectTheoryError("bad_status")


@dataclass(frozen=True)
class StatementCondition:
    """Holds when the slice has a Literal statement whose predicate is `predicate`.

    `polarity` and `modality` default to "positive" and "asserted", so a denied or merely possible
    claim does not establish a concept unless the condition says so; `""` accepts any.
    """

    predicate: str
    polarity: str = "positive"
    modality: str = "asserted"

    def __post_init__(self) -> None:
        if not self.predicate:
            raise ObjectTheoryError("missing_predicate")
        if self.polarity != _ANY and self.polarity not in POLARITIES:
            raise ObjectTheoryError("bad_polarity")
        if self.modality != _ANY and self.modality not in MODALITIES:
            raise ObjectTheoryError("bad_modality")


@dataclass(frozen=True)
class FunctionCondition:
    """Holds when the slice's governing disclosure function is one of `functions`.

    The governing function(s) are supplied by the caller in `ReadingSlice.governing_functions`
    (the recognition frame's output); the condition holds when any of them is in `functions`.
    A slice with no governing function supplied never satisfies it.
    """

    functions: frozenset[str]

    def __post_init__(self) -> None:
        if not self.functions:
            raise ObjectTheoryError("no_functions")
        if not all(isinstance(f, str) and f for f in self.functions):
            raise ObjectTheoryError("bad_function")


@dataclass(frozen=True)
class QuantityCondition:
    """Holds when the slice has a parsed `Quantity` of `property` (and `unit`, and an allowed exactness).

    `unit` of `""` accepts any unit; an empty `exactness` set accepts any exactness.
    """

    property: str
    unit: str = _ANY
    exactness: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.property:
            raise ObjectTheoryError("missing_property")
        if not self.exactness <= set(EXACTNESS_CODES):
            raise ObjectTheoryError("bad_exactness")


Condition: TypeAlias = (
    RelationCondition | StatementCondition | FunctionCondition | QuantityCondition
)


def _check_measure(
    subject: str, prop: str, value: object, exactness: str, high: object
) -> None:
    if not subject:
        raise ObjectTheoryError("missing_subject")
    if not prop:
        raise ObjectTheoryError("missing_property")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ObjectTheoryError("bad_value")
    if exactness not in _EXACTNESS_RANK:
        raise ObjectTheoryError("bad_exactness")
    if exactness != "range":
        if high is not None:
            raise ObjectTheoryError("bad_range")
    elif (
        isinstance(high, bool)
        or not isinstance(high, (int, float))
        or not math.isfinite(high)
        or high < value
    ):
        raise ObjectTheoryError("bad_range")


@dataclass(frozen=True)
class Quantity:
    """A typed quantity the reader parsed: `subject`'s `property` is `value` `unit` (to `high` if a range).

    `evidence` names what in the reading it was parsed from (record or span ids, as the caller supplies).
    """

    subject: str
    property: str
    value: float
    unit: str = ""
    exactness: str = "exact"
    high: float | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_measure(self.subject, self.property, self.value, self.exactness, self.high)


@dataclass(frozen=True)
class Fact:
    """A typed fact: `subject`'s `property` is `value` `unit` (to `high` if a range), known to `exactness`.

    `evidence` is what established it: the concept (or derivation) id, then the evidence of the
    quantities or the `subject:property` keys of the facts it came from.
    """

    subject: str
    property: str
    value: float
    unit: str = ""
    exactness: str = "exact"
    high: float | None = None
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_measure(self.subject, self.property, self.value, self.exactness, self.high)


@dataclass(frozen=True)
class ReadingSlice:
    """A sub-reading: the relations and statements a concept is tested against.

    `governing_functions` are the disclosure function(s) governing the records of the slice, as
    the caller supplies them; empty (the default) means none is supplied. `quantities` are the
    typed quantities the reader parsed from the slice's records.
    """

    relations: tuple[Relation, ...] = ()
    statements: tuple[Statement, ...] = ()
    governing_functions: frozenset[str] = frozenset()
    quantities: tuple[Quantity, ...] = ()


Established: TypeAlias = ReadingSlice
"""The established sub-reading a projection rule reads; the same shape as a slice."""


@dataclass(frozen=True)
class SignCase:
    """One case of a sign rule: when every condition in `when` holds, the sign is `sign`."""

    when: tuple[Condition, ...]
    sign: str

    def __post_init__(self) -> None:
        if not self.when:
            raise ObjectTheoryError("empty_case")
        if self.sign not in SIGN_CODES:
            raise ObjectTheoryError("bad_sign")


@dataclass(frozen=True)
class Projection:
    """A concept's bearing on one bank, and the pure rule that gives its sign.

    The rule: the first of `cases`, in order, whose conditions all hold in the established
    sub-reading gives its sign; if none holds the sign is `sign`.

    `travels_across` is the set of construction-history edge-kinds across which this projection,
    established on a base object, transfers to a derived object; empty (the default) means it
    transfers across none.
    """

    bank: Bank
    sign: str
    cases: tuple[SignCase, ...] = ()
    travels_across: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.bank, Bank):
            raise ObjectTheoryError("bad_bank")
        if self.sign not in SIGN_CODES:
            raise ObjectTheoryError("bad_sign")
        if not all(isinstance(kind, str) and kind for kind in self.travels_across):
            raise ObjectTheoryError("bad_edge_kind")


@dataclass(frozen=True)
class FactRule:
    """How a satisfied concept establishes a fact: each slice quantity of `quantity` becomes a fact of `property`.

    `unit` of `""` accepts any unit of the quantity; the fact keeps the quantity's own unit.
    """

    property: str
    quantity: str
    unit: str = _ANY

    def __post_init__(self) -> None:
        if not self.property or not self.quantity:
            raise ObjectTheoryError("missing_property")


@dataclass(frozen=True)
class RestrictionRule:
    """A concept's bearing on `bank` as a geometry `Restriction`, computed from the established facts.

    `kind`, `target`, `sign`, `values`, `relation`, `lo` and `hi` are the fields of the `Restriction`
    it yields. `lo_from` / `hi_from` name a fact property whose value becomes `lo` / `hi`, overriding
    the static field; the rule applies only when that fact is present and its value is a whole,
    non-negative number of a non-range exactness. `when` conditions must all hold in the slice.

    `point_from` names a fact property whose point quantity resolves, through the `target`
    magnitude's `point_for_quantity` over the bank's geometry, to the one point of an `exact`
    restriction (the rule's own `values` must then be empty). It applies only when that fact is
    present, of a non-range exactness and of one subject, and the geometry is given; otherwise the
    rule yields nothing.

    `travels_across` is the set of construction-history edge-kinds across which this restriction,
    held by a base object, transfers to a derived object (read through `restriction_travels`);
    empty (the default) means it transfers across none.
    """

    bank: Bank
    kind: str
    target: str = ""
    sign: str = ""
    values: tuple[str, ...] = ()
    relation: str = ""
    lo: int | None = None
    hi: int | None = None
    lo_from: str = ""
    hi_from: str = ""
    when: tuple[Condition, ...] = ()
    travels_across: frozenset[str] = frozenset()
    point_from: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.bank, Bank):
            raise ObjectTheoryError("bad_bank")
        if self.point_from and (
            self.kind != EXACT or self.values or not self.target
        ):
            raise ObjectTheoryError("bad_restriction_rule")
        if not all(isinstance(kind, str) and kind for kind in self.travels_across):
            raise ObjectTheoryError("bad_edge_kind")
        if self.kind not in RESTRICTION_KINDS:
            raise ObjectTheoryError("bad_restriction_kind")
        try:
            self.restriction(self.lo, self.hi)
        except GeometryError as exc:
            raise ObjectTheoryError("bad_restriction_rule") from exc

    def restriction(
        self, lo: int | None, hi: int | None, values: tuple[str, ...] | None = None
    ) -> Restriction:
        """The `Restriction` of this rule's static fields with the given bounds (and values, if given)."""
        return Restriction(
            self.kind,
            self.target,
            self.sign,
            self.values if values is None else values,
            lo,
            hi,
            self.relation,
        )


@dataclass(frozen=True)
class ConceptDef:
    """A concept: its constitutive conditions, what it entails and excludes, and its projections.

    `constitutive` must be non-empty (a concept that nothing establishes would hold of every
    reading). All of its conditions must hold for the concept to be satisfied. A bank appears in
    at most one projection. `facts` say which facts it establishes; `restrictions` its computed
    restrictions on positions (a bank may carry several).
    """

    id: str
    constitutive: tuple[Condition, ...]
    entails: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    projections: tuple[Projection, ...] = ()
    facts: tuple[FactRule, ...] = ()
    restrictions: tuple[RestrictionRule, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise ObjectTheoryError("missing_id")
        if not self.constitutive:
            raise ObjectTheoryError("no_constitutive")
        if self.id in self.entails or self.id in self.excludes:
            raise ObjectTheoryError("self_reference")
        if set(self.entails) & set(self.excludes):
            raise ObjectTheoryError("entails_and_excludes")
        banks = [p.bank for p in self.projections]
        if len(banks) != len(set(banks)):
            raise ObjectTheoryError("duplicate_projection_bank")


@dataclass(frozen=True)
class Derivation:
    """A pure rule composing facts into a new fact: `output` = `op` over the `inputs`, in order.

    It fires for each subject that has a point fact (exactness other than "range") of every input
    property. The new fact carries `unit` and the weakest exactness of its inputs (exact, estimate,
    bound); a bound's direction is not tracked. A `ratio` by zero does not fire.
    """

    id: str
    output: str
    inputs: tuple[str, ...]
    op: str
    unit: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            raise ObjectTheoryError("missing_id")
        if not self.output:
            raise ObjectTheoryError("missing_property")
        if self.op not in DERIVATION_OPS:
            raise ObjectTheoryError("bad_op")
        needs_two = self.op in ("difference", "ratio")
        if (
            (len(self.inputs) != 2 if needs_two else len(self.inputs) < 2)
            or not all(self.inputs)
            or len(set(self.inputs)) != len(self.inputs)
        ):
            raise ObjectTheoryError("bad_inputs")
        if self.output in self.inputs:
            raise ObjectTheoryError("self_input")


@dataclass(frozen=True)
class ObjectTheory:
    """A versioned collection of concept definitions and the derivations over facts.

    No two derivations share an id or an output property.
    """

    concepts: tuple[ConceptDef, ...]
    object_theory_version: str
    derivations: tuple[Derivation, ...] = ()

    def __post_init__(self) -> None:
        if not self.object_theory_version:
            raise ObjectTheoryError("missing_version")
        if len({d.id for d in self.derivations}) != len(self.derivations):
            raise ObjectTheoryError("duplicate_derivation")
        if len({d.output for d in self.derivations}) != len(self.derivations):
            raise ObjectTheoryError("duplicate_derivation_output")
        ids = [c.id for c in self.concepts]
        if len(ids) != len(set(ids)):
            raise ObjectTheoryError("duplicate_concept")
        known = set(ids)
        for concept in self.concepts:
            if not (set(concept.entails) | set(concept.excludes)) <= known:
                raise ObjectTheoryError("unknown_concept_reference")

    def concept(self, concept_id: str) -> ConceptDef | None:
        """The concept with this id, or None."""
        for concept in self.concepts:
            if concept.id == concept_id:
                return concept
        return None


# ---------------------------------------------------------------------------
# Mechanism: pure total functions over the representation.
# ---------------------------------------------------------------------------


def _relation_holds(condition: RelationCondition, relation: Relation) -> bool:
    if relation.kind != condition.kind:
        return False
    if condition.status != _ANY and relation.status != condition.status:
        return False
    return condition.role == _ANY or any(
        operand.role == condition.role for operand in relation.operands
    )


def _statement_holds(condition: StatementCondition, statement: Statement) -> bool:
    body = statement.body
    if not isinstance(body, Literal) or body.predicate != condition.predicate:
        return False
    if condition.polarity != _ANY and body.polarity != condition.polarity:
        return False
    return condition.modality == _ANY or body.modality == condition.modality


def _quantity_holds(condition: QuantityCondition, quantity: Quantity) -> bool:
    if quantity.property != condition.property:
        return False
    if condition.unit != _ANY and quantity.unit != condition.unit:
        return False
    return not condition.exactness or quantity.exactness in condition.exactness


def holds(condition: Condition, reading_slice: ReadingSlice) -> bool:
    """Whether the slice has a relation, statement, quantity or governing function that the condition describes."""
    if isinstance(condition, FunctionCondition):
        return bool(condition.functions & reading_slice.governing_functions)
    if isinstance(condition, QuantityCondition):
        return any(_quantity_holds(condition, q) for q in reading_slice.quantities)
    if isinstance(condition, RelationCondition):
        return any(_relation_holds(condition, r) for r in reading_slice.relations)
    return any(_statement_holds(condition, s) for s in reading_slice.statements)


def satisfies(concept: ConceptDef, reading_slice: ReadingSlice) -> bool:
    """Whether the slice establishes the concept: every constitutive condition holds in it."""
    return all(holds(condition, reading_slice) for condition in concept.constitutive)


def sign_of_projection(projection: Projection, established: Established) -> str:
    """The sign of one projection: the first case that holds, else the projection's own sign."""
    for case in projection.cases:
        if all(holds(condition, established) for condition in case.when):
            return case.sign
    return projection.sign


def projection_travels(projection: Projection, edge_kind: str) -> bool:
    """Whether the projection transfers across a construction-history edge of this kind."""
    return edge_kind in projection.travels_across


def restriction_travels(rule: RestrictionRule, edge_kind: str) -> bool:
    """Whether the restriction rule transfers across a construction-history edge of this kind."""
    return edge_kind in rule.travels_across


def project_concept(
    concept: ConceptDef, established: Established
) -> tuple[tuple[Bank, str], ...]:
    """The (bank, sign) projections a satisfied concept yields, in projection order.

    A concept the slice does not satisfy yields nothing.
    """
    if not satisfies(concept, established):
        return ()
    return tuple(
        (projection.bank, sign_of_projection(projection, established))
        for projection in concept.projections
    )


def _fact_key(fact: Fact) -> tuple[str, str]:
    return (fact.subject, fact.property)


def establish_facts(concept: ConceptDef, established: Established) -> tuple[Fact, ...]:
    """The facts a satisfied concept establishes from the slice's quantities, in rule then quantity order.

    One fact per (rule, matching quantity), carrying the rule's property, the quantity's subject,
    value, unit, exactness and high end, and as evidence the concept id then the quantity's
    evidence. A concept the slice does not satisfy establishes none.
    """
    if not satisfies(concept, established):
        return ()
    facts: list[Fact] = []
    for rule in concept.facts:
        for quantity in established.quantities:
            if quantity.property != rule.quantity:
                continue
            if rule.unit != _ANY and quantity.unit != rule.unit:
                continue
            facts.append(
                Fact(
                    quantity.subject,
                    rule.property,
                    quantity.value,
                    quantity.unit,
                    quantity.exactness,
                    quantity.high,
                    (concept.id, *quantity.evidence),
                )
            )
    return tuple(facts)


def _combine(op: str, values: Sequence[float]) -> float | None:
    if op == "product":
        out = 1.0
        for v in values:
            out *= v
        return out
    if op == "sum":
        return sum(values)
    if op == "difference":
        return values[0] - values[1]
    if op == "ratio":
        return None if values[1] == 0 else values[0] / values[1]
    return min(values) if op == "min" else max(values)


def _apply(derivation: Derivation, subject: str, held: Mapping[tuple[str, str], Fact]) -> Fact | None:
    inputs = [held.get((subject, prop)) for prop in derivation.inputs]
    if any(f is None or f.exactness == "range" for f in inputs):
        return None
    facts = [f for f in inputs if f is not None]
    value = _combine(derivation.op, [f.value for f in facts])
    if value is None or not math.isfinite(value):
        return None
    exactness = max((f.exactness for f in facts), key=_EXACTNESS_RANK.__getitem__)
    evidence = (derivation.id, *(f"{f.subject}:{f.property}" for f in facts))
    return Fact(subject, derivation.output, value, derivation.unit, exactness, None, evidence)


def derive_facts(facts: Sequence[Fact], theory: ObjectTheory) -> tuple[Fact, ...]:
    """The facts closed under the theory's derivations: a fixpoint, sorted by (subject, property).

    Facts are keyed by (subject, property); of several given for one key the first wins, and a
    derivation never replaces a fact already held. Derivations are applied until none adds a fact,
    which ends because each pass adds a new key from a finite set. Applying it to its own result
    returns that result, and the result does not depend on the order of the derivations.
    """
    held: dict[tuple[str, str], Fact] = {}
    for fact in facts:
        held.setdefault(_fact_key(fact), fact)
    changed = True
    while changed:
        changed = False
        for subject in sorted({k[0] for k in held}):
            for derivation in theory.derivations:
                if (subject, derivation.output) in held:
                    continue
                derived = _apply(derivation, subject, held)
                if derived is not None:
                    held[_fact_key(derived)] = derived
                    changed = True
    return tuple(held[key] for key in sorted(held))


def _bound_from(property_name: str, facts: Sequence[Fact]) -> int | None:
    if not property_name:
        return None
    for fact in facts:
        if fact.property != property_name or fact.exactness == "range":
            continue
        value = fact.value
        if value >= 0 and value == int(value):
            return int(value)
    return None


def _point_value(property_name: str, facts: Sequence[Fact]) -> float | None:
    for fact in facts:
        if fact.property == property_name and fact.exactness != "range":
            return fact.value
    return None


def _resolved_point(
    rule: RestrictionRule,
    facts: Sequence[Fact],
    geometry: Mapping[Bank, BankGeometry] | None,
) -> str | None:
    """The point `rule.point_from` resolves to, or None (abstain) when it cannot."""
    if geometry is None or rule.bank not in geometry:
        return None
    value = _point_value(rule.point_from, facts)
    if value is None:
        return None
    try:
        target = geometry[rule.bank].constituent(rule.target)
        if not isinstance(target, Magnitude):
            return None
        return point_for_quantity(target, value)
    except GeometryError:
        return None


def restrictions_of(
    concept: ConceptDef,
    established: Established,
    theory: ObjectTheory | None = None,
    subject: str = "",
    geometry: Mapping[Bank, BankGeometry] | None = None,
) -> tuple[tuple[Bank, Restriction], ...]:
    """The (bank, restriction) pairs a satisfied concept yields, computed from the established facts.

    The facts are the concept's `establish_facts`, closed under `theory`'s derivations when a theory
    is given. With `subject` set only that subject's facts are read; with `""` all are, and a
    `lo_from` / `hi_from` property held by facts of several subjects makes its rule not apply. A rule
    whose `when` conditions fail, or whose named fact is missing or not a whole non-negative
    number of non-range exactness, yields nothing. Results are in rule order; a concept the slice
    does not satisfy yields nothing.

    A rule with `point_from` resolves its fact's value to a point of the rule's target magnitude in
    `geometry[rule.bank]` and yields an `exact` restriction at that point; with no `geometry`, no
    geometry for the bank, a target that is not a magnitude with `boundaries`, or the fact missing,
    of range exactness or held by several subjects, the rule yields nothing (no guess). Units are
    not converted: the fact's value is read against the authored cutoffs as it stands.
    """
    if not satisfies(concept, established):
        return ()
    facts = establish_facts(concept, established)
    if theory is not None:
        facts = derive_facts(facts, theory)
    if subject:
        facts = tuple(f for f in facts if f.subject == subject)
    out: list[tuple[Bank, Restriction]] = []
    for rule in concept.restrictions:
        if not all(holds(c, established) for c in rule.when):
            continue
        if rule.point_from:
            point = None if _ambiguous(rule, facts) else _resolved_point(rule, facts, geometry)
            if point is not None:
                out.append((rule.bank, rule.restriction(rule.lo, rule.hi, (point,))))
            continue
        lo, hi = rule.lo, rule.hi
        if rule.lo_from or rule.hi_from:
            if _ambiguous(rule, facts):
                continue
            lo = _bound_from(rule.lo_from, facts) if rule.lo_from else lo
            hi = _bound_from(rule.hi_from, facts) if rule.hi_from else hi
            if (rule.lo_from and lo is None) or (rule.hi_from and hi is None):
                continue
        try:
            out.append((rule.bank, rule.restriction(lo, hi)))
        except GeometryError:
            continue
    return tuple(out)


def _ambiguous(rule: RestrictionRule, facts: Sequence[Fact]) -> bool:
    for name in (rule.lo_from, rule.hi_from, rule.point_from):
        if name and len({f.subject for f in facts if f.property == name}) > 1:
            return True
    return False


# ---------------------------------------------------------------------------
# Loader: a seed given as data becomes the representation.
# ---------------------------------------------------------------------------

_CONCEPT_KEYS = frozenset(
    {"id", "constitutive", "entails", "excludes", "projections", "facts", "restrictions"}
)
_THEORY_KEYS = frozenset({"object_theory_version", "concepts", "derivations"})
_FACT_RULE_KEYS = frozenset({"property", "quantity", "unit"})
_RESTRICTION_KEYS = frozenset(
    {
        "bank",
        "kind",
        "target",
        "sign",
        "values",
        "relation",
        "lo",
        "hi",
        "lo_from",
        "hi_from",
        "when",
        "travels_across",
        "point_from",
    }
)
_DERIVATION_KEYS = frozenset({"id", "output", "inputs", "op", "unit"})
_QUANTITY_KEYS = frozenset({"source", "property", "unit", "exactness"})
_PROJECTION_KEYS = frozenset({"bank", "sign", "cases", "travels_across"})
_CASE_KEYS = frozenset({"when", "sign"})
_RELATION_KEYS = frozenset({"source", "kind", "role", "status"})
_STATEMENT_KEYS = frozenset({"source", "predicate", "polarity", "modality"})
_FUNCTION_KEYS = frozenset({"source", "functions"})


def load_object_theory(data: Mapping[str, Any]) -> ObjectTheory:
    """Read a seed, given as data, into an `ObjectTheory`.

    The shape: `{"object_theory_version": str, "concepts": [concept, ...]}`; a concept is
    `{"id": str, "constitutive": [condition, ...], "entails": [id, ...], "excludes": [id, ...],
    "projections": [{"bank": str, "sign": str, "cases": [{"when": [condition, ...], "sign": str}]}]}`;
    a condition is `{"source": "relation", "kind": str, "role": str, "status": str}` or
    `{"source": "statement", "predicate": str, "polarity": str, "modality": str}` or
    `{"source": "function", "functions": [str, ...]}` or
    `{"source": "quantity", "property": str, "unit": str, "exactness": [str, ...]}`, its optional
    fields defaulting as the condition classes do; a projection may also carry
    `"travels_across": [edge_kind, ...]`. A concept may also carry `"facts": [{"property": str,
    "quantity": str, "unit": str}]` and `"restrictions": [{"bank": str, "kind": str, "target": str,
    "sign": str, "values": [str, ...], "relation": str, "lo": int, "hi": int, "lo_from": str,
    "hi_from": str, "point_from": str, "when": [condition, ...], "travels_across": [edge_kind, ...]}]`; the theory may carry `"derivations": [{"id": str,
    "output": str, "inputs": [str, ...], "op": str, "unit": str}]`. Any malformed or unknown part
    raises `ObjectTheoryError` with a short code.
    """
    node = _mapping(data, "bad_theory", _THEORY_KEYS)
    version = node.get("object_theory_version")
    if not isinstance(version, str) or not version:
        raise ObjectTheoryError("missing_version")
    concepts = tuple(
        _concept(item) for item in _sequence(node.get("concepts", ()), "bad_concepts")
    )
    derivations = tuple(
        _derivation(item)
        for item in _sequence(node.get("derivations", ()), "bad_derivations")
    )
    return ObjectTheory(
        concepts=concepts, object_theory_version=version, derivations=derivations
    )


def _mapping(value: object, code: str, allowed: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ObjectTheoryError(code)
    if not all(isinstance(key, str) for key in value):
        raise ObjectTheoryError(code)
    if set(value) - allowed:
        raise ObjectTheoryError("unknown_key")
    return value


def _sequence(value: object, code: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ObjectTheoryError(code)
    return value


def _text(value: object, code: str) -> str:
    if not isinstance(value, str):
        raise ObjectTheoryError(code)
    return value


def _ids(value: object, code: str) -> tuple[str, ...]:
    return tuple(_text(item, code) for item in _sequence(value, code))


def _concept(item: object) -> ConceptDef:
    node = _mapping(item, "bad_concept", _CONCEPT_KEYS)
    return ConceptDef(
        id=_text(node.get("id", ""), "bad_id"),
        constitutive=_conditions(node.get("constitutive", ())),
        entails=_ids(node.get("entails", ()), "bad_entails"),
        excludes=_ids(node.get("excludes", ()), "bad_excludes"),
        projections=tuple(
            _projection(p)
            for p in _sequence(node.get("projections", ()), "bad_projections")
        ),
        facts=tuple(
            _fact_rule(f) for f in _sequence(node.get("facts", ()), "bad_facts")
        ),
        restrictions=tuple(
            _restriction_rule(r)
            for r in _sequence(node.get("restrictions", ()), "bad_restrictions")
        ),
    )


def _fact_rule(item: object) -> FactRule:
    node = _mapping(item, "bad_fact_rule", _FACT_RULE_KEYS)
    return FactRule(
        property=_text(node.get("property", ""), "bad_property"),
        quantity=_text(node.get("quantity", ""), "bad_property"),
        unit=_text(node.get("unit", _ANY), "bad_unit"),
    )


def _opt_int(value: object, code: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObjectTheoryError(code)
    return value


def _restriction_rule(item: object) -> RestrictionRule:
    node = _mapping(item, "bad_restriction", _RESTRICTION_KEYS)
    try:
        bank = Bank(_text(node.get("bank", ""), "bad_bank"))
    except ValueError as exc:
        raise ObjectTheoryError("bad_bank") from exc
    return RestrictionRule(
        bank=bank,
        kind=_text(node.get("kind", ""), "bad_restriction_kind"),
        target=_text(node.get("target", ""), "bad_target"),
        sign=_text(node.get("sign", ""), "bad_sign"),
        values=_ids(node.get("values", ()), "bad_values"),
        relation=_text(node.get("relation", ""), "bad_relation"),
        lo=_opt_int(node.get("lo"), "bad_bounds"),
        hi=_opt_int(node.get("hi"), "bad_bounds"),
        lo_from=_text(node.get("lo_from", ""), "bad_property"),
        hi_from=_text(node.get("hi_from", ""), "bad_property"),
        point_from=_text(node.get("point_from", ""), "bad_property"),
        when=_conditions(node.get("when", ())),
        travels_across=frozenset(
            _ids(node.get("travels_across", ()), "bad_edge_kind")
        ),
    )


def _derivation(item: object) -> Derivation:
    node = _mapping(item, "bad_derivation", _DERIVATION_KEYS)
    return Derivation(
        id=_text(node.get("id", ""), "bad_id"),
        output=_text(node.get("output", ""), "bad_property"),
        inputs=_ids(node.get("inputs", ()), "bad_inputs"),
        op=_text(node.get("op", ""), "bad_op"),
        unit=_text(node.get("unit", ""), "bad_unit"),
    )


def _conditions(value: object) -> tuple[Condition, ...]:
    return tuple(_condition(item) for item in _sequence(value, "bad_conditions"))


def _condition(item: object) -> Condition:
    if not isinstance(item, Mapping):
        raise ObjectTheoryError("bad_condition")
    source = item.get("source")
    if source == "relation":
        node = _mapping(item, "bad_condition", _RELATION_KEYS)
        return RelationCondition(
            kind=_text(node.get("kind", ""), "bad_relation_kind"),
            role=_text(node.get("role", _ANY), "bad_role"),
            status=_text(node.get("status", "READ"), "bad_status"),
        )
    if source == "statement":
        node = _mapping(item, "bad_condition", _STATEMENT_KEYS)
        return StatementCondition(
            predicate=_text(node.get("predicate", ""), "missing_predicate"),
            polarity=_text(node.get("polarity", "positive"), "bad_polarity"),
            modality=_text(node.get("modality", "asserted"), "bad_modality"),
        )
    if source == "function":
        node = _mapping(item, "bad_condition", _FUNCTION_KEYS)
        return FunctionCondition(
            functions=frozenset(_ids(node.get("functions", ()), "bad_function"))
        )
    if source == "quantity":
        node = _mapping(item, "bad_condition", _QUANTITY_KEYS)
        return QuantityCondition(
            property=_text(node.get("property", ""), "missing_property"),
            unit=_text(node.get("unit", _ANY), "bad_unit"),
            exactness=frozenset(_ids(node.get("exactness", ()), "bad_exactness")),
        )
    raise ObjectTheoryError("bad_condition_source")


def _projection(item: object) -> Projection:
    node = _mapping(item, "bad_projection", _PROJECTION_KEYS)
    try:
        bank = Bank(_text(node.get("bank", ""), "bad_bank"))
    except ValueError as exc:
        raise ObjectTheoryError("bad_bank") from exc
    cases = tuple(_case(c) for c in _sequence(node.get("cases", ()), "bad_cases"))
    travels = frozenset(_ids(node.get("travels_across", ()), "bad_edge_kind"))
    return Projection(
        bank=bank,
        sign=_text(node.get("sign", ""), "bad_sign"),
        cases=cases,
        travels_across=travels,
    )


def _case(item: object) -> SignCase:
    node = _mapping(item, "bad_case", _CASE_KEYS)
    return SignCase(
        when=_conditions(node.get("when", ())),
        sign=_text(node.get("sign", ""), "bad_sign"),
    )


# ---------------------------------------------------------------------------
# TEST FIXTURE. Not the production seed; it carries no claim about what any real
# concept means. Its ids are all "fixture."-prefixed and its bank assignments are
# arbitrary, chosen only so the mechanism has something to project.
# ---------------------------------------------------------------------------

FIXTURE_VERSION = "fixture-1"

_FIXTURE_DATA: dict[str, Any] = {
    "object_theory_version": FIXTURE_VERSION,
    "concepts": [
        {
            "id": "fixture.single_relation",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "excludes": ["fixture.denied_predicate"],
            "projections": [{"bank": "CAPABILITY", "sign": "POS"}],
        },
        {
            "id": "fixture.relation_with_role",
            "constitutive": [
                {"source": "relation", "kind": "requires", "role": "fixture_role"}
            ],
            "entails": ["fixture.single_relation"],
            "projections": [
                {"bank": "EFFICIENCY", "sign": "NEG"},
                {"bank": "COMPATIBILITY", "sign": "ZERO"},
            ],
        },
        {
            "id": "fixture.denied_predicate",
            "constitutive": [
                {
                    "source": "statement",
                    "predicate": "fixture_predicate",
                    "polarity": "negative",
                }
            ],
            "excludes": ["fixture.single_relation"],
            "projections": [{"bank": "CAPABILITY", "sign": "NEG"}],
        },
        {
            "id": "fixture.casewise_sign",
            "constitutive": [
                {"source": "relation", "kind": "evaluated_on"},
                {"source": "statement", "predicate": "fixture_predicate"},
            ],
            "projections": [
                {
                    "bank": "QUALITY",
                    "sign": "POS",
                    "cases": [
                        {
                            "when": [{"source": "relation", "kind": "limited_by"}],
                            "sign": "NEG",
                        }
                    ],
                },
                {"bank": "DOMAIN", "sign": "POS"},
            ],
        },
        {
            "id": "fixture.function_gated",
            "constitutive": [
                {
                    "source": "function",
                    "functions": ["fixture_function_a", "fixture_function_b"],
                },
                {"source": "relation", "kind": "supports"},
            ],
            "projections": [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from", "finetuned_from"],
                },
                {"bank": "QUALITY", "sign": "ZERO"},
            ],
        },
        {
            "id": "fixture.point_resolved",
            "constitutive": [
                {"source": "quantity", "property": "fixture_quantity_c"},
            ],
            "facts": [
                {"property": "fixture.fact_c", "quantity": "fixture_quantity_c"},
            ],
            "restrictions": [
                {
                    "bank": "CAPABILITY",
                    "kind": "exact",
                    "target": "fixture-magnitude",
                    "point_from": "fixture.fact_c",
                },
            ],
        },
        {
            "id": "fixture.quantified",
            "constitutive": [
                {"source": "function", "functions": ["fixture_function_a"]},
                {"source": "quantity", "property": "fixture_quantity_a"},
                {"source": "quantity", "property": "fixture_quantity_b"},
            ],
            "facts": [
                {"property": "fixture.fact_a", "quantity": "fixture_quantity_a"},
                {"property": "fixture.fact_b", "quantity": "fixture_quantity_b"},
            ],
            "restrictions": [
                {
                    "bank": "CAPABILITY",
                    "kind": "depth_bound",
                    "target": "fixture-magnitude",
                    "sign": "POS",
                    "hi_from": "fixture.fact_ab",
                    "travels_across": ["quantized_from"],
                },
                {
                    "bank": "DOMAIN",
                    "kind": "node_membership",
                    "target": "fixture-membership",
                    "values": ["fixture-prop-x"],
                    "when": [{"source": "relation", "kind": "supports"}],
                },
            ],
        },
    ],
    "derivations": [
        {
            "id": "fixture.derive_ab",
            "output": "fixture.fact_ab",
            "inputs": ["fixture.fact_a", "fixture.fact_b"],
            "op": "product",
            "unit": "fixture_unit_ab",
        }
    ],
}


def fixture_object_theory() -> ObjectTheory:
    """A small, deliberately generic object-theory for tests; NOT the production seed."""
    return load_object_theory(_FIXTURE_DATA)
