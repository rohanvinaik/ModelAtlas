"""Statement: one claim, the standing that holds it, and its admission decision.

A `Statement` pairs a body (a `Literal` claim, or an `Opaque` span not yet read) with the
`Rule` it is derived by, the `Standing` that holds it, and the `scope` it is asserted over.
`admission_code` decides, from a `Standing` alone, whether the claim may be used as a premise.

`canonical` and `from_canonical` are the one JSON byte form of these objects. Each object is
a JSON object whose "class" key names its class; its other keys are its fields.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib,
`standing` and `contract`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status

POLARITIES: frozenset[str] = frozenset({"positive", "negative", "unresolved"})
SCOPES: frozenset[str] = frozenset({"this_model", "base", "sibling", "variant", "general"})
MODALITIES: frozenset[str] = frozenset({"asserted", "possible", "planned", "necessary", "recommended"})
"""How the claim is put: asserted, possible, planned, necessary or recommended."""
ASSERTED = "asserted"
DEFAULT_ATTRIBUTION = "source"
"""The claim is made by the card itself; any other value names who holds it."""


class StatementError(Exception):
    """Raised with a short code string as its only argument, e.g. "missing_rule"."""


@dataclass(frozen=True)
class Literal:
    """One claim: the EVENT node `[subject, predicate, value]` and its independent dimensions.

    `subject`, `predicate` and `value` are the EVENT[subject, verb, object] node. The
    dimensions are separate axes, none implied by another:

    - `polarity`: the predicate affirmed, denied or unresolved ("does not support video").
    - `modality`: one of `MODALITIES` ("video support is planned").
    - `attribution`: who makes or holds the claim; `DEFAULT_ATTRIBUTION` when the card does.
    - `condition`: the source's literal text of what must hold for the claim to apply
      ("only when the projector is loaded"); "" when the claim is unconditional.
    """

    subject: str
    predicate: str
    value: str
    polarity: str
    evidence: tuple[Provenance, ...] = ()
    modality: str = ASSERTED
    attribution: str = DEFAULT_ATTRIBUTION
    condition: str = ""

    def __post_init__(self) -> None:
        if self.polarity not in POLARITIES:
            raise StatementError("bad_polarity")
        if self.modality not in MODALITIES:
            raise StatementError("bad_modality")
        if not self.attribution:
            raise StatementError("missing_attribution")


@dataclass(frozen=True)
class Opaque:
    """A span not yet read: neither true nor false."""

    ref: str


@dataclass(frozen=True)
class Rule:
    id: str
    version: str
    premises: tuple[str, ...] = ()
    warrants: tuple[str, ...] = ()


UNRESOLVED_RULE = Rule("unresolved", "unresolved")
"""The explicit "derivation unknown" rule."""


@dataclass(frozen=True)
class Statement:
    id: str
    source_ref: str
    body: Literal | Opaque
    rule: Rule
    span: tuple[int, int] | None
    standing: Standing
    scope: str

    def __post_init__(self) -> None:
        if not self.id:
            raise StatementError("missing_id")
        if self.rule is None:
            raise StatementError("missing_rule")
        if self.scope not in SCOPES:
            raise StatementError("bad_scope")


def admission_code(s: Standing, *, accepts_interpolated: bool = False) -> str:
    """The admission verdict for a standing, by one precedence.

    A proposed standing is never a premise. A standing whose resolution is not RESOLVED is
    not admitted. A resolved KNOWN standing is accepted. A resolved INTERPOLATED standing is
    accepted only when `accepts_interpolated` is true.
    """
    if s.status is Status.PROPOSED:
        return "proposed_refused"
    if s.resolution is not Resolution.RESOLVED:
        return "resolution_unresolved"
    if s.status is Status.KNOWN:
        return "accepted"
    if s.status is Status.INTERPOLATED and accepts_interpolated:
        return "accepted"
    return "standing_not_accepted"


def canonical(obj: object) -> str:
    """The one JSON byte form of `obj`: sorted keys, compact separators, non-ASCII kept."""
    node: Any = [_to_node(x) for x in obj] if isinstance(obj, (tuple, list)) else _to_node(obj)
    return json.dumps(node, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def from_canonical(text: str) -> Statement:
    """Rebuild the Statement that `canonical` wrote. The constructor checks run again."""
    try:
        node = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StatementError("bad_json") from exc
    return _statement_from_node(node)


# ---------------------------------------------------------------------------
# Encoding: each object becomes a dict with its "class" key and its fields.
# ---------------------------------------------------------------------------


def _to_node(obj: object) -> dict[str, Any]:
    if isinstance(obj, Statement):
        return {
            "class": "Statement",
            "id": obj.id,
            "source_ref": obj.source_ref,
            "body": _to_node(obj.body),
            "rule": _to_node(obj.rule),
            "span": None if obj.span is None else list(obj.span),
            "standing": _to_node(obj.standing),
            "scope": obj.scope,
        }
    if isinstance(obj, Literal):
        return {
            "class": "Literal",
            "subject": obj.subject,
            "predicate": obj.predicate,
            "value": obj.value,
            "polarity": obj.polarity,
            "evidence": [_to_node(p) for p in obj.evidence],
            "modality": obj.modality,
            "attribution": obj.attribution,
            "condition": obj.condition,
        }
    if isinstance(obj, Opaque):
        return {"class": "Opaque", "ref": obj.ref}
    if isinstance(obj, Rule):
        return {
            "class": "Rule",
            "id": obj.id,
            "version": obj.version,
            "premises": list(obj.premises),
            "warrants": list(obj.warrants),
        }
    if isinstance(obj, Standing):
        return {
            "class": "Standing",
            "status": obj.status.value,
            "resolution": obj.resolution.value,
            "warrant": [_to_node(p) for p in obj.warrant],
        }
    if isinstance(obj, Provenance):
        return {
            "class": "Provenance",
            "source_type": obj.source_type.value,
            "source_ref": obj.source_ref,
            "extractor": obj.extractor,
        }
    raise TypeError(f"canonical: no canonical form for {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Decoding: each position accepts only the classes that can stand there.
# ---------------------------------------------------------------------------

_EnumT = TypeVar("_EnumT", bound=Enum)


def _class_of(node: Any, allowed: tuple[str, ...]) -> str:
    try:
        tag = node["class"]
    except KeyError:
        raise StatementError("missing_class") from None
    if tag not in allowed:
        raise StatementError("unknown_class")
    return tag


def _required(node: Any, key: str) -> Any:
    try:
        return node[key]
    except KeyError:
        raise StatementError("missing_key") from None


def _optional(node: Any, key: str, default: Any) -> Any:
    try:
        return node[key]
    except KeyError:
        return default


def _enum(enum_type: type[_EnumT], value: Any) -> _EnumT:
    try:
        return enum_type(value)
    except ValueError:
        raise StatementError("bad_enum") from None


def _statement_from_node(node: Any) -> Statement:
    _class_of(node, ("Statement",))
    return Statement(
        id=_required(node, "id"),
        source_ref=_required(node, "source_ref"),
        body=_body_from_node(_required(node, "body")),
        rule=_rule_from_node(_required(node, "rule")),
        span=_span_from_node(_required(node, "span")),
        standing=_standing_from_node(_required(node, "standing")),
        scope=_required(node, "scope"),
    )


def _body_from_node(node: Any) -> Literal | Opaque:
    if _class_of(node, ("Literal", "Opaque")) == "Literal":
        return _literal_from_node(node)
    return _opaque_from_node(node)


def _literal_from_node(node: Any) -> Literal:
    return Literal(
        subject=_required(node, "subject"),
        predicate=_required(node, "predicate"),
        value=_required(node, "value"),
        polarity=_required(node, "polarity"),
        evidence=tuple(_provenance_from_node(p) for p in _optional(node, "evidence", ())),
        modality=_optional(node, "modality", ASSERTED),
        attribution=_optional(node, "attribution", DEFAULT_ATTRIBUTION),
        condition=_optional(node, "condition", ""),
    )


def _opaque_from_node(node: Any) -> Opaque:
    return Opaque(ref=_required(node, "ref"))


def _rule_from_node(node: Any) -> Rule:
    _class_of(node, ("Rule",))
    return Rule(
        id=_required(node, "id"),
        version=_required(node, "version"),
        premises=tuple(_optional(node, "premises", ())),
        warrants=tuple(_optional(node, "warrants", ())),
    )


def _span_from_node(node: Any) -> tuple[int, int] | None:
    if node is None:
        return None
    return tuple(node)


def _standing_from_node(node: Any) -> Standing:
    _class_of(node, ("Standing",))
    return Standing(
        status=_enum(Status, _required(node, "status")),
        resolution=_enum(Resolution, _required(node, "resolution")),
        warrant=tuple(_provenance_from_node(p) for p in _optional(node, "warrant", ())),
    )


def _provenance_from_node(node: Any) -> Provenance:
    _class_of(node, ("Provenance",))
    return Provenance(
        source_type=_enum(EvidenceType, _required(node, "source_type")),
        source_ref=_optional(node, "source_ref", ""),
        extractor=_optional(node, "extractor", ""),
    )
