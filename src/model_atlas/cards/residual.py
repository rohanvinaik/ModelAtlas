"""Per-card structural residuals. No inference about which gaps merit new theory."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from ..contract import Bank
from .evidence import Evidence
from .object_theory import Fact, ObjectTheory, Quantity
from .objects import ObjectSet
from .project import Interpretation, Interpretations, bound_quantities
from .recognition import Frame
from .relations import Relation, Residual, canonical
from .snapshot import region_data
from .statement import Literal, Statement


@dataclass(frozen=True)
class PlacementResidual:
    record: str
    object: str | None
    reason: str
    verbatim: str
    structure: dict[str, Any]
    fact: Fact | Quantity | None = None
    bank: Bank | None = None

    def data(self) -> dict[str, Any]:
        return asdict(self)


def _fact_records(
    fact: Fact, item: Interpretation, theory: ObjectTheory
) -> tuple[str, ...]:
    """Unprojected derived facts still point all the way back to their premises."""
    pending = [fact]
    seen: set[Fact] = set()
    records: dict[str, None] = {}
    rules = {r.id: r for r in theory.derivations}
    while pending:
        current = pending.pop()
        if current in seen or not current.evidence:
            continue
        seen.add(current)
        rule = rules.get(current.evidence[0])
        if rule and current.property == rule.output:
            pending.extend(f for f in item.facts if f.property in rule.inputs)
        else:
            records.update(dict.fromkeys(current.evidence[1:]))
    return tuple(records)


def residuals(
    evidence: Evidence,
    frame: Frame,
    objects: ObjectSet,
    result: Interpretations,
    theory: ObjectTheory,
    admitted: frozenset[str],
) -> tuple[PlacementResidual, ...]:
    """Count records and facts separately, preserving partial use on each alternative."""
    reading = evidence.reading
    every: tuple[Statement | Relation | Residual, ...] = (
        *reading.statements, *reading.relations, *reading.residuals,
    )
    records: dict[str, Statement | Relation | Residual] = {r.id: r for r in every}
    governance = {entry.record_id: entry for entry in frame}
    owners = {a.record: a.object for a in objects.attachments}
    established: dict[str, set[str]] = defaultdict(set)
    used: set[str] = set()
    partial: set[str] = set()
    missing: set[tuple[str, Bank]] = set()
    facts: list[tuple[str, Fact | Quantity]] = []
    accounted: set[tuple[str, str, str, float, str, str, float | None]] = set()
    for item in result.interpretations:
        for rid, concept_id in item.established:
            established[rid].add(concept_id)
            concept = theory.concept(concept_id)
            if concept and concept.retain_operand:
                partial.add(rid)
        missing.update(item.unavailable)
        consumed = {
            p for restriction in item.restrictions for p in restriction.properties
        }
        used.update(r for restriction in item.restrictions for r in restriction.records)
        for fact in item.facts:
            ids = _fact_records(fact, item, theory)
            for rid in ids:
                if rid not in records:
                    continue
                origin = theory.concept(fact.evidence[0]) if fact.evidence else None
                if origin:
                    for rule in origin.facts:
                        if rule.property == fact.property:
                            accounted.add(
                                (
                                    rid,
                                    rule.quantity,
                                    fact.role,
                                    fact.value,
                                    fact.unit,
                                    fact.exactness,
                                    fact.high,
                                )
                            )
                if fact.property not in consumed:
                    facts.append((rid, fact))
    out: list[PlacementResidual] = []

    def add(
        rid: str,
        reason: str,
        *,
        fact: Fact | Quantity | None = None,
        bank: Bank | None = None,
        **details: Any,
    ) -> None:
        record = records.get(rid)
        entry = governance.get(rid)
        structure = {
            "captured_at": evidence.captured_at,
            "record": json.loads(canonical(record)) if record is not None else None,
            "governance": asdict(entry) if entry else None,
            "concepts": sorted(established[rid]),
            **details,
        }
        out.append(
            PlacementResidual(
                rid,
                owners.get(rid),
                reason,
                evidence.sources.get(rid, ""),
                structure,
                fact,
                bank,
            )
        )

    for gap in reading.residuals:
        add(gap.id, "reader_residual", reader_reason=gap.reason)
    for rid, bank in sorted(missing):
        add(rid, "bank_disclosure_without_geometry", bank=bank)
    # Retain a typed measurement even when no concept accepts its role or units.
    for original in evidence.quantities:
        oid = owners.get(original.evidence[0]) if original.evidence else None
        bound = bound_quantities(objects, oid, (original,)) if oid is not None else ()
        if not bound:
            add(
                next(iter(original.evidence), ""),
                "unattached_record",
                fact=original,
                component="measurement_subject",
            )
        for q in bound:
            for rid in q.evidence:
                if owners.get(rid) != oid or rid not in admitted:
                    continue
                key = (rid, q.property, q.role, q.value, q.unit, q.exactness, q.high)
                if key not in accounted:
                    facts.append((rid, q))
    for rid, unprojected in dict.fromkeys(facts):
        add(rid, "established_fact_unprojected", fact=unprojected)
    accounted_ids = {rid for rid, _ in facts} | {rid for rid, _ in missing}
    dropped = set(result.unplaced)
    attached: tuple[Statement | Relation, ...] = (*reading.statements, *reading.relations)
    for rec in attached:
        rid = rec.id
        if rid not in owners:
            add(rid, "unattached_record")
        elif rid in dropped:
            add(
                rid,
                "all_interpretations_dropped",
                conflicts=[
                    asdict(d) for d in result.dropped if d.object == owners[rid]
                ],
            )
        elif rid not in admitted:
            add(rid, "not_admitted")
        elif rid in partial:
            add(rid, "established_fact_unprojected", component="operand")
        elif rid not in used and rid not in accounted_ids:
            if isinstance(rec, Relation):
                refs = {o.ref for o in rec.operands if o.kind == "STATEMENT"}
                # A read relation simply restating a used proposition is accounted for.
                if (
                    refs
                    and refs <= used
                    and all(
                        o.role
                        in {
                            "subject",
                            "proposition",
                            "property",
                            "measurement_role",
                            "measurement_exactness",
                            "parent",
                        }
                        for o in rec.operands
                    )
                ):
                    continue
            if established[rid] or (
                isinstance(rec, Statement)
                and isinstance(rec.body, Literal)
                and rec.rule.id == "structural_field"
            ):
                add(rid, "established_fact_unprojected")
            else:
                add(rid, "no_satisfying_concept")
    for joint in result.joints:
        for index, bank in enumerate(joint.banks):
            alternatives = tuple(dict.fromkeys(row[index].region for row in joint.rows))
            if len(alternatives) <= 1 and all(len(r.boxes) <= 1 for r in alternatives):
                continue
            witnesses = dict.fromkeys(
                rid
                for i in result.of_object(joint.object)
                for h in i.restrictions
                if h.bank == bank
                for rid in h.records
            )
            for rid in witnesses:
                add(
                    rid,
                    "divergent_surviving_configurations",
                    bank=bank,
                    alternatives=[region_data(r) for r in alternatives],
                )
    return tuple(out)
