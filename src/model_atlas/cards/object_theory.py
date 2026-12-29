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
read through `projection_travels`).

A projection's sign is one of `SIGN_CODES` ("POS", "NEG", "ZERO"). SILENT is the absence of
evidence, decided downstream; a projection never yields it.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib,
`contract`, `relations` and `statement`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

from ..contract import Bank
from .relations import RELATION_KINDS, STATUSES, Relation
from .statement import MODALITIES, POLARITIES, Literal, Statement

SIGN_CODES: frozenset[str] = frozenset({"POS", "NEG", "ZERO"})
"""The signs a projection may yield. Never SILENT: silence is absence of evidence."""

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


Condition: TypeAlias = RelationCondition | StatementCondition | FunctionCondition


@dataclass(frozen=True)
class ReadingSlice:
    """A sub-reading: the relations and statements a concept is tested against.

    `governing_functions` are the disclosure function(s) governing the records of the slice, as
    the caller supplies them; empty (the default) means none is supplied.
    """

    relations: tuple[Relation, ...] = ()
    statements: tuple[Statement, ...] = ()
    governing_functions: frozenset[str] = frozenset()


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
class ConceptDef:
    """A concept: its constitutive conditions, what it entails and excludes, and its projections.

    `constitutive` must be non-empty (a concept that nothing establishes would hold of every
    reading). All of its conditions must hold for the concept to be satisfied. A bank appears in
    at most one projection.
    """

    id: str
    constitutive: tuple[Condition, ...]
    entails: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()
    projections: tuple[Projection, ...] = ()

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
class ObjectTheory:
    """A versioned collection of concept definitions."""

    concepts: tuple[ConceptDef, ...]
    object_theory_version: str

    def __post_init__(self) -> None:
        if not self.object_theory_version:
            raise ObjectTheoryError("missing_version")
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


def holds(condition: Condition, reading_slice: ReadingSlice) -> bool:
    """Whether the slice has a relation, statement or governing function that the condition describes."""
    if isinstance(condition, FunctionCondition):
        return bool(condition.functions & reading_slice.governing_functions)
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


# ---------------------------------------------------------------------------
# Loader: a seed given as data becomes the representation.
# ---------------------------------------------------------------------------

_CONCEPT_KEYS = frozenset({"id", "constitutive", "entails", "excludes", "projections"})
_THEORY_KEYS = frozenset({"object_theory_version", "concepts"})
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
    `{"source": "function", "functions": [str, ...]}`, its optional fields defaulting as the
    condition classes do; a projection may also carry `"travels_across": [edge_kind, ...]`. Any malformed or unknown part raises
    `ObjectTheoryError` with a short code.
    """
    node = _mapping(data, "bad_theory", _THEORY_KEYS)
    version = node.get("object_theory_version")
    if not isinstance(version, str) or not version:
        raise ObjectTheoryError("missing_version")
    concepts = tuple(
        _concept(item) for item in _sequence(node.get("concepts", ()), "bad_concepts")
    )
    return ObjectTheory(concepts=concepts, object_theory_version=version)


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
    ],
}


def fixture_object_theory() -> ObjectTheory:
    """A small, deliberately generic object-theory for tests; NOT the production seed."""
    return load_object_theory(_FIXTURE_DATA)
