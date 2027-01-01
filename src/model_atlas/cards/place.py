"""Pure placement. Caller supplies the reading, the authored theory and the observation time."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ..contract import Bank
from .emission import Item, admitted_statement, emit
from .evidence import Evidence, collect_evidence
from .geometry import BankGeometry
from .object_theory import ObjectTheory, Quantity
from .objects import ObjectSet, build_objects
from .project import Interpretations, project
from .recognition import Frame, recognition_frame
from .reconcile import LINEAGE_KINDS
from .residual import PlacementResidual, residuals
from .semantic_read import CardReading
from .statement import Literal
from .transform import preserve


@dataclass(frozen=True)
class Placement:
    items: tuple[Item, ...]
    residuals: tuple[PlacementResidual, ...]
    interpretations: Interpretations
    objects: ObjectSet
    frame: Frame


def _premises(
    reading: CardReading, objects: ObjectSet
) -> tuple[ObjectSet, frozenset[str]]:
    """An inadmissible record must not indirectly constrain a co-admitted record.

    Keep all objects for residuals. Only admitted attachments participate in
    propagation. A relation stands on all the propositions it cites.
    """
    live = {
        s.id
        for s in reading.statements
        if admitted_statement(s)
        and not (
            isinstance(s.body, Literal)
            and s.scope == "this_model"
            and s.body.predicate in LINEAGE_KINDS
            and s.body.value.strip() in {"", objects.model_id}
        )
    }
    for relation in reading.relations:
        refs = {op.ref for op in relation.operands if op.kind == "STATEMENT"}
        if refs and refs <= live:
            live.add(relation.id)
    return replace(
        objects,
        attachments=tuple(a for a in objects.attachments if a.record in live),
        transformations=tuple(
            e for e in objects.transformations if set(e.relations) <= live
        ),
    ), frozenset(live)


def place(
    reading: CardReading,
    model_id: str,
    geometry: Mapping[Bank, BankGeometry],
    object_theory: ObjectTheory,
    *,
    evidence: Evidence | None = None,
    captured_at: str = "",
    quantities: tuple[Quantity, ...] = (),
) -> Placement:
    if evidence is None:
        evidence = collect_evidence(
            reading, quantities=quantities, captured_at=captured_at, model_id=model_id
        )
    elif quantities or (captured_at and captured_at != evidence.captured_at):
        raise ValueError(
            "supply measurements and timestamp on the evidence or on place, never both"
        )
    if evidence.original is not None and reading is not evidence.reading:
        original = evidence.original
        if (
            reading != original
            or reading.source_text != original.source_text
            or reading.governing_context != original.governing_context
            or reading.context_functions != original.context_functions
        ):
            raise ValueError("evidence was collected for a different reading")
    reading = evidence.reading
    frame = recognition_frame(reading)
    objects = build_objects(reading, model_id)
    eligible, admitted = _premises(reading, objects)
    # QUALITY has an independent downstream warrant even for a caller-supplied theory.
    available: dict[Bank, BankGeometry] = {
        bank: g for bank, g in geometry.items() if bank != Bank.QUALITY
    }
    projected = project(
        reading,
        frame,
        eligible,
        available,
        object_theory,
        quantities=evidence.quantities,
    )
    result = preserve(projected, eligible, available, object_theory)
    return Placement(
        emit(evidence, objects, result),
        residuals(evidence, frame, objects, result, object_theory, admitted),
        result,
        objects,
        frame,
    )
