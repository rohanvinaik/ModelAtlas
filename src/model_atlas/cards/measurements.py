"""Decode only designated numeric operands. Every measurement cites its own record."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace

from .object_theory import Quantity
from .semantic_read import CardReading
from .statement import Literal, Statement

# Source field names, never searches of a sentence or model identifier.
COUNT_ROLES = {
    "parameter_size": "total",
    "parameter_count": "total",
    "total_parameters": "total",
    "active_parameters": "active",
    "trainable_parameters": "trainable",
}
_SCALES = {"b": 1.0, "billion": 1.0, "m": 0.001, "million": 0.001, "k": 1e-6}


def _billions(text: str) -> float | None:
    token = text.strip().lower()
    factor = 1e-9
    for suffix, scale in _SCALES.items():
        if token.endswith(suffix):
            token = token.removesuffix(suffix).strip()
            factor = scale
            break
    if not token.replace(".", "", 1).isdecimal():
        return None
    n = float(token)
    if factor == 1e-9 and not n.is_integer():
        return None
    # Use division for raw integer counts so boundary values agree across sources.
    value = n / 1e9 if factor == 1e-9 else n * factor
    return value if math.isfinite(value) and value > 0 else None


def _counts(st: Statement, role: str) -> tuple[Quantity, ...]:
    if not isinstance(st.body, Literal):
        return ()
    number, sep, active = st.body.value.strip().lower().partition("-a")
    total = _billions(number)
    if total is None:
        return ()
    subject = st.body.subject
    first = Quantity(
        subject, "parameter_count", total, "B", evidence=(st.id,), role=role
    )
    if not sep:
        return (first,)
    second = _billions(active)
    if role != "total" or second is None or second > total:
        return ()
    return (
        first,
        Quantity(
            subject, "parameter_count", second, "B", evidence=(st.id,), role="active"
        ),
    )


def normalize_measurement(q: Quantity) -> Quantity:
    """Canonicalize explicitly unit-bearing external counts, preserving precision and evidence."""
    if q.property != "parameter_count":
        return q
    factor = {"parameters": 1e-9, "count": 1e-9, **_SCALES}.get(q.unit.casefold())
    if factor is None:
        return q

    def scale(n: float) -> float:
        return n / 1e9 if factor == 1e-9 else n * factor

    return replace(
        q,
        unit="B",
        value=scale(q.value),
        high=None if q.high is None else scale(q.high),
    )


def measurements(reading: CardReading) -> tuple[Quantity, ...]:
    """Read property and measurement roles from the reader's relation operands."""
    roles: dict[str, set[str]] = {}
    properties: dict[str, str] = {}
    exactness: dict[str, set[str]] = {}
    comparisons: set[str] = set()
    for rel in reading.relations:
        refs = [o.ref for o in rel.operands if o.kind == "STATEMENT"]
        if rel.kind == "COMPARISON":
            comparisons.update(refs)
        if rel.kind != "has_property":
            continue
        terms: Mapping[str, str] = {
            o.role: o.text for o in rel.operands if o.kind == "TERM"
        }
        for ref in refs:
            properties[ref] = terms.get("property", "")
            if "measurement_exactness" in terms:
                exactness.setdefault(ref, set()).add(terms["measurement_exactness"])
            if "measurement_role" in terms:
                roles.setdefault(ref, set()).add(terms["measurement_role"])
    out: list[Quantity] = []
    for st in reading.statements:
        if not isinstance(st.body, Literal) or st.id in comparisons:
            continue
        pred = st.body.predicate
        role = COUNT_ROLES.get(pred)
        if properties.get(st.id) == "size" or st.rule.id == "derivation.size":
            role = "total"
        if role:
            alternatives = roles.get(st.id, {role})
            if len(alternatives) == 1 and alternatives <= {
                "total",
                "active",
                "trainable",
            }:
                precision = exactness.get(st.id, {"exact"})
                if len(precision) == 1 and precision <= {"exact", "estimate", "bound"}:
                    out.extend(
                        replace(q, exactness=next(iter(precision)))
                        for q in _counts(st, next(iter(alternatives)))
                    )
        elif pred in {"context_length", "precision_bits"}:
            value = st.body.value
            if value.isdecimal() and 0 < float(value) < 1e308:
                unit = "tokens" if pred == "context_length" else "bits"
                out.append(
                    Quantity(
                        st.body.subject, pred, float(value), unit, evidence=(st.id,)
                    )
                )
    return tuple(out)
