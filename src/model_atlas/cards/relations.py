"""Relation and Residual: the record shapes that sit beside `Statement`.

A `Relation` states how things the card establishes bear on one another. Its `kind` is one
of two vocabularies: an artifact relationship (the proposition verbs, `ARTIFACT_KINDS`) or a
compositional relationship (how claims relate to claims, `COMPOSITIONAL_KINDS`). Its
`operands` are `Operand`s that point at a statement, another relation, a context, a literal
term, an unresolved reference or an unread source span; a relation may therefore take
relations as operands. Its `status` is READ, or PARTIAL while an operand is still an
unresolved reference or an unread span.

A `Residual` is a span the reader could not settle, kept with its verbatim source, its
typed `reason` and the alternatives that survive. Nothing unread is guessed.

`canonical` and `from_canonical` here are the one JSON byte form of `Relation`, `Operand`
and `Residual`, in the same encoding as `statement.canonical`; they also accept the
statement shapes, so a mixed reading round-trips through one pair of functions.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib,
`statement` and `contract`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ..contract import Provenance
from . import statement as _statement
from .statement import (
    UNRESOLVED_RULE,
    Rule,
    Statement,
    StatementError,
    _class_of,
    _optional,
    _provenance_from_node,
    _required,
    _rule_from_node,
    _span_from_node,
    _to_node,
)

ARTIFACT_KINDS: frozenset[str] = frozenset(
    {
        "is_a",
        "has_property",
        "derived_from",
        "finetuned_from",
        "merged_from",
        "quantized_from",
        "supports",
        "trained_on",
        "trained_by",
        "intended_for",
        "runs_with",
        "requires",
        "limited_by",
        "evaluated_on",
        "developed_by",
        "cites",
    }
)
"""The artifact relationships: the proposition verbs, whose operand the source supplies."""

COMPOSITIONAL_KINDS: frozenset[str] = frozenset(
    {
        "REFERENCE",
        "DEFINITION",
        "GROUP",
        "CONJUNCTION",
        "ALTERNATIVE",
        "CONTRAST",
        "CONDITION",
        "PURPOSE",
        "ATTRIBUTION",
        "EXAMPLE",
        "ELABORATION",
        "COMPARISON",
    }
)
"""The compositional relationships: how one claim bears on another."""

RELATION_KINDS: frozenset[str] = ARTIFACT_KINDS | COMPOSITIONAL_KINDS

REF_OPERAND_KINDS: frozenset[str] = frozenset({"STATEMENT", "RELATION", "CONTEXT"})
"""Operands that name a record by id: a statement, a relation, a contextual object."""

SPAN_OPERAND_KINDS: frozenset[str] = frozenset({"TERM", "SOURCE", "REFERENCE"})
"""Operands that point at source text: a literal term, an unread span, an unresolved reference."""

OPERAND_KINDS: frozenset[str] = REF_OPERAND_KINDS | SPAN_OPERAND_KINDS

OPEN_OPERAND_KINDS: frozenset[str] = frozenset({"SOURCE", "REFERENCE"})
"""Operand kinds that are not yet read: a relation holding one is PARTIAL."""

STATUSES: frozenset[str] = frozenset({"READ", "PARTIAL"})

RESIDUAL_REASONS: frozenset[str] = frozenset(
    {
        "UNRESOLVED_ATTACHMENT",
        "UNREAD_LITERAL",
        "UNRESOLVED_REFERENCE",
        "UNRESOLVED_GROUP",
        "UNRESOLVED_SUBJECT",
        "COMPETING_SCOPE",
        "CONFLICTING_SCOPE",
        "CONFLICTING_DISCLOSURE",
    }
)
"""Why a span stayed unread. A span that fits none of these is not yet a residual."""


@dataclass(frozen=True)
class Operand:
    """One operand of a relation.

    `kind` decides which other fields are used:

    - STATEMENT, RELATION, CONTEXT: `ref` is the id of that record.
    - TERM: `text` is the literal term; `span` is where it stands.
    - SOURCE: `span` is an unread stretch of source and `expected` names what it should be.
    - REFERENCE: as SOURCE, and `candidates` lists the ids it may refer to.

    `role` names the part the operand plays (a quantization method, a container format, a
    numeric format, ...); "" when the relation has no named role for it.
    """

    kind: str
    ref: str = ""
    text: str = ""
    span: tuple[int, int] | None = None
    expected: str = ""
    candidates: tuple[str, ...] = ()
    role: str = ""

    def __post_init__(self) -> None:
        if self.kind not in OPERAND_KINDS:
            raise StatementError("bad_operand_kind")
        if self.kind in REF_OPERAND_KINDS and not self.ref:
            raise StatementError("missing_operand_ref")
        if self.kind == "TERM" and not self.text:
            raise StatementError("missing_operand_text")
        if self.kind in OPEN_OPERAND_KINDS and (self.span is None or not self.expected):
            raise StatementError("missing_operand_source")


def relation_status(operands: tuple[Operand, ...]) -> str:
    """PARTIAL if any operand is an unread source span or an unresolved reference, else READ."""
    return "PARTIAL" if any(item.kind in OPEN_OPERAND_KINDS for item in operands) else "READ"


@dataclass(frozen=True)
class Relation:
    """A kind, its operands, and the status that follows from them.

    `status` must equal `relation_status(operands)`. `context` is the id of the contextual
    object the relation was read in, or "".
    """

    id: str
    source_ref: str
    kind: str
    operands: tuple[Operand, ...]
    status: str
    rule: Rule = UNRESOLVED_RULE
    span: tuple[int, int] | None = None
    context: str = ""
    evidence: tuple[Provenance, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise StatementError("missing_id")
        if self.kind not in RELATION_KINDS:
            raise StatementError("bad_relation_kind")
        if self.status not in STATUSES:
            raise StatementError("bad_status")
        if self.status != relation_status(self.operands):
            raise StatementError("status_mismatch")


@dataclass(frozen=True)
class Residual:
    """A span the reader could not settle.

    `source` is the verbatim text of the span, `reason` is one of `RESIDUAL_REASONS`,
    `family` names the reading family that stalled, `relation` is the id of the relation it
    stalled inside (or ""), and `candidates` are the ids of the alternatives that survive.
    """

    id: str
    source_ref: str
    family: str
    reason: str
    span: tuple[int, int]
    source: str
    context: str = ""
    relation: str = ""
    candidates: tuple[str, ...] = ()
    evidence: tuple[Provenance, ...] = ()

    def __post_init__(self) -> None:
        if not self.id:
            raise StatementError("missing_id")
        if self.reason not in RESIDUAL_REASONS:
            raise StatementError("bad_reason")
        if self.span[0] > self.span[1]:
            raise StatementError("bad_span")


def canonical(obj: object) -> str:
    """The one JSON byte form of `obj`: as `statement.canonical`, plus the shapes here."""
    node: Any = [_node(x) for x in obj] if isinstance(obj, (tuple, list)) else _node(obj)
    return json.dumps(node, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def from_canonical(text: str) -> Statement | Relation | Residual:
    """Rebuild the Statement, Relation or Residual that `canonical` wrote."""
    try:
        node = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StatementError("bad_json") from exc
    tag = _class_of(node, ("Statement", "Relation", "Residual"))
    if tag == "Statement":
        return _statement.from_canonical(text)
    if tag == "Relation":
        return _relation_from_node(node)
    return _residual_from_node(node)


def _node(obj: object) -> dict[str, Any]:
    if isinstance(obj, Relation):
        return {
            "class": "Relation",
            "id": obj.id,
            "source_ref": obj.source_ref,
            "kind": obj.kind,
            "operands": [_node(o) for o in obj.operands],
            "status": obj.status,
            "rule": _to_node(obj.rule),
            "span": None if obj.span is None else list(obj.span),
            "context": obj.context,
            "evidence": [_to_node(p) for p in obj.evidence],
        }
    if isinstance(obj, Operand):
        return {
            "class": "Operand",
            "kind": obj.kind,
            "ref": obj.ref,
            "text": obj.text,
            "span": None if obj.span is None else list(obj.span),
            "expected": obj.expected,
            "candidates": list(obj.candidates),
            "role": obj.role,
        }
    if isinstance(obj, Residual):
        return {
            "class": "Residual",
            "id": obj.id,
            "source_ref": obj.source_ref,
            "family": obj.family,
            "reason": obj.reason,
            "span": list(obj.span),
            "source": obj.source,
            "context": obj.context,
            "relation": obj.relation,
            "candidates": list(obj.candidates),
            "evidence": [_to_node(p) for p in obj.evidence],
        }
    return _to_node(obj)


def operand_from_canonical(text: str) -> Operand:
    """Rebuild the Operand that `canonical` wrote."""
    try:
        node = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StatementError("bad_json") from exc
    return _operand_from_node(node)


def _operand_from_node(node: Any) -> Operand:
    _class_of(node, ("Operand",))
    return Operand(
        kind=_required(node, "kind"),
        ref=_optional(node, "ref", ""),
        text=_optional(node, "text", ""),
        span=_span_from_node(_optional(node, "span", None)),
        expected=_optional(node, "expected", ""),
        candidates=tuple(_optional(node, "candidates", ())),
        role=_optional(node, "role", ""),
    )


def _relation_from_node(node: Any) -> Relation:
    _class_of(node, ("Relation",))
    return Relation(
        id=_required(node, "id"),
        source_ref=_required(node, "source_ref"),
        kind=_required(node, "kind"),
        operands=tuple(_operand_from_node(o) for o in _required(node, "operands")),
        status=_enum_status(_required(node, "status")),
        rule=_rule_from_node(_required(node, "rule")),
        span=_span_from_node(_required(node, "span")),
        context=_optional(node, "context", ""),
        evidence=tuple(_provenance_from_node(p) for p in _optional(node, "evidence", ())),
    )


def _residual_from_node(node: Any) -> Residual:
    _class_of(node, ("Residual",))
    span = _span_from_node(_required(node, "span"))
    if span is None:
        raise StatementError("missing_key")
    return Residual(
        id=_required(node, "id"),
        source_ref=_required(node, "source_ref"),
        family=_required(node, "family"),
        reason=_required(node, "reason"),
        span=span,
        source=_required(node, "source"),
        context=_optional(node, "context", ""),
        relation=_optional(node, "relation", ""),
        candidates=tuple(_optional(node, "candidates", ())),
        evidence=tuple(_provenance_from_node(p) for p in _optional(node, "evidence", ())),
    )


def _enum_status(value: Any) -> str:
    # `status` is a plain string checked by Relation; a non-string cannot be one of STATUSES.
    if not isinstance(value, str):
        raise StatementError("bad_enum")
    return value


__all__ = [
    "ARTIFACT_KINDS",
    "COMPOSITIONAL_KINDS",
    "OPERAND_KINDS",
    "RELATION_KINDS",
    "RESIDUAL_REASONS",
    "STATUSES",
    "Operand",
    "Relation",
    "Residual",
    "canonical",
    "from_canonical",
    "operand_from_canonical",
    "relation_status",
]
