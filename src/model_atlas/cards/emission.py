"""Materialize admitted configuration cells into the existing reconciler vocabulary."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from .. import cell
from ..contract import VOCABULARY, Bank
from ..db_bootstrap import ZERO_STATES
from ..standing import Resolution, Standing, weakest
from .evidence import Evidence
from .geometry import GraphPart, Mask, Membership, SetPart
from .objects import DISCLOSED, ObjectSet
from .project import Interpretations
from .snapshot import SNAPSHOT_KEY, encode_snapshot
from .statement import Literal, Statement, admission_code, canonical

Item = dict[str, Any]
STAMP = "card_place:1"
ACTIVE_PARAMETERS_KEY = "active_parameters_b"
"""The searchable metadata key for a mixture-of-experts model's ACTIVE parameters (billions): compute, where the
EFFICIENCY size position is the total (memory). It is metadata, never a magnitude of the bank."""


def admitted_statement(st: Statement) -> bool:
    body = st.body
    return (
        isinstance(body, Literal)
        and body.polarity == "positive"
        and body.modality == "asserted"
        and not body.condition
        and admission_code(st.standing, accepts_interpolated=True) == "accepted"
        and (
            (body.subject == DISCLOSED and st.scope == "this_model")
            or (
                body.subject != DISCLOSED and st.scope in {"base", "sibling", "variant"}
            )
        )
    )


def _item(table: str, key: dict[str, str], row: Item, stamp: str) -> Item:
    return {
        "op": "upsert",
        "table": table,
        "key": key,
        "row": row,
        "host": "card_encode",
        "captured_at": stamp,
    }


def _standing(statements: Iterable[Statement]) -> Standing:
    premises = tuple(statements)
    return Standing(
        weakest(s.standing.status for s in premises),
        Resolution.RESOLVED,
        tuple(dict.fromkeys(p for s in premises for p in s.standing.warrant)),
    )


def _entailed(position: cell.PositionCell) -> tuple[set[str], set[tuple[str, str]]]:
    """Only identities shared by all boxes. Never create a label from an open operand."""
    labels: list[set[str]] = []
    edges: list[set[tuple[str, str]]] = []
    for box in position.region.boxes:
        named: set[str] = set()
        witnessed: set[tuple[str, str]] = set()
        for target, part in box.parts:
            axis = position.geometry.constituent(target)
            if isinstance(part, SetPart) and isinstance(axis, Membership):
                named.update(part.required.intersection(axis.names))
            elif isinstance(part, Mask) and len(part.points) == 1 and not part.beyond:
                named.update(part.points)
            elif isinstance(part, GraphPart):
                witnessed.update(part.witnesses)
        labels.append(named)
        edges.append(witnessed)
    return (
        (set.intersection(*labels), set.intersection(*edges))
        if labels
        else (set(), set())
    )


def _links(
    model_id: str,
    edges: set[tuple[str, str]],
    stamp: str,
    premises: tuple[Statement, ...],
) -> list[Item]:
    items: list[Item] = []
    stubs: set[str] = set()
    for kind, parent in sorted(edges):
        if not parent or parent == model_id:
            continue
        matching = [
            s
            for s in premises
            if isinstance(s.body, Literal)
            and s.body.predicate == kind
            and s.body.value == parent
            and s.scope == "this_model"
        ]
        if not matching:
            continue
        standing = _standing(matching)
        if parent not in stubs:
            items.append(
                _item(
                    "models",
                    {"model_id": parent},
                    {
                        "source": "stub",
                        "author": "",
                        "display_name": parent.split("/")[-1],
                    },
                    stamp,
                )
            )
            stubs.add(parent)
        relation = "fine_tuned_from" if kind == "finetuned_from" else kind
        items.append(
            _item(
                "model_links",
                {
                    "source_id": model_id,
                    "target_id": parent,
                    "relation": relation,
                },
                {
                    "weight": 1.0,
                    "status": standing.status.value,
                    "resolution": standing.resolution.value,
                    "warrant": canonical(standing.warrant),
                    "reader_version": STAMP,
                },
                stamp,
            )
        )
    return items


def _active_parameters(
    evidence: Evidence, statements: dict[str, Statement]
) -> float | None:
    """The one ACTIVE parameter count (billions) the model states, or None (absent or in conflict).

    Only a count of this model whose every cited statement is admitted counts; a model with two different
    active counts states none.
    """
    values: set[float] = set()
    for q in evidence.quantities:
        if q.property != "parameter_count" or q.role != "active" or q.subject != DISCLOSED:
            continue
        cited = [statements[e] for e in q.evidence if e in statements]
        if cited and all(map(admitted_statement, cited)):
            values.add(float(q.value))
    return next(iter(values)) if len(values) == 1 else None


def emit(
    evidence: Evidence, objects: ObjectSet, result: Interpretations
) -> tuple[Item, ...]:
    reading, stamp = evidence.reading, evidence.captured_at
    model_id = objects.model_id
    items: list[Item] = []
    statements = {s.id: s for s in reading.statements}
    refs = {
        r.id: tuple(o.ref for o in r.operands if o.kind == "STATEMENT")
        for r in reading.relations
    }
    for st in reading.statements:
        body = st.body
        if (
            isinstance(body, Literal)
            and st.scope == "this_model"
            and body.subject == DISCLOSED
            and body.predicate in {"license", "benchmark"}
            and st.rule.id != "structural_field"
        ):
            items.append(
                _item(
                    "model_metadata",
                    {"model_id": model_id, "key": body.predicate},
                    {"value": body.value, "value_type": "held_content"},
                    stamp,
                )
            )

    active = _active_parameters(evidence, statements)
    if active is not None:
        items.append(
            _item(
                "model_metadata",
                {"model_id": model_id, "key": ACTIVE_PARAMETERS_KEY},
                {"value": str(active), "value_type": "float"},
                stamp,
            )
        )

    for configuration in result.configurations:
        bank = configuration.bank
        if configuration.object != objects.model.id or bank == Bank.QUALITY:
            continue
        records = dict.fromkeys(
            rid
            for i in result.of_object(objects.model.id)
            for h in i.restrictions
            if h.bank == bank
            for rid in h.records
        )
        ids = dict.fromkeys(sid for rid in records for sid in refs.get(rid, (rid,)))
        premises = tuple(statements[sid] for sid in ids if sid in statements)
        if not any(s.scope == "this_model" for s in premises) or not all(
            map(admitted_statement, premises)
        ):
            continue
        standing = _standing(premises)
        status = standing.status.value
        warrant = canonical(standing.warrant)
        position = configuration.position
        key = {"model_id": model_id, "bank": bank.value}
        mask = cell.compatibility_mask(position)
        items.append(
            _item(
                "model_position_cells",
                {**key, "layer": status},
                {
                    "mask": format(mask, "x"),
                    "warrant": warrant,
                    "reader_version": STAMP,
                },
                stamp,
            )
        )
        nav = cell.navigation(position)
        if nav.sign is not None and nav.depth is not None:
            predicates = sorted(
                {s.body.predicate for s in premises if isinstance(s.body, Literal)}
            )
            items.append(
                _item(
                    "model_positions",
                    key,
                    {
                        "path_sign": nav.sign,
                        "path_depth": nav.depth,
                        "path_nodes": json.dumps(nav.path or ()),
                        "zero_state": ZERO_STATES[bank.value],
                        "confidence": 1.0,
                        "evidence": "card:" + ",".join(predicates),
                        "status": status,
                        "resolution": standing.resolution.value,
                        "reader_version": STAMP,
                    },
                    stamp,
                )
            )
        labels, edges = _entailed(position)
        for label in sorted(labels):
            if label not in VOCABULARY or VOCABULARY[label][0] != bank:
                continue
            items.append(
                _item(
                    "model_anchors",
                    {**key, "anchor_label": label},
                    {
                        "weight": 1.0,
                        "status": status,
                        "resolution": standing.resolution.value,
                        "warrant": warrant,
                        "reader_version": STAMP,
                    },
                    stamp,
                )
            )
        if bank == Bank.LINEAGE:
            items.extend(_links(model_id, edges, stamp, premises))

    # Even an empty snapshot replaces the previous one.
    items.append(
        _item(
            "model_metadata",
            {"model_id": model_id, "key": SNAPSHOT_KEY},
            {
                "value": encode_snapshot(
                    model_id, stamp, reading.reader_version, result
                ),
                "value_type": "json",
            },
            stamp,
        )
    )
    return tuple(items)
