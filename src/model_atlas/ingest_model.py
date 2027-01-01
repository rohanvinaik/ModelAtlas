"""Build a portable model record through semantic placement, then reconcile it locally.

The frozen path supplies the capture time. Live ingestion samples the clock once.
Only application takes a connection. The caller controls its transaction.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import db
from .admin import CANONICAL_TABLES, ensure_anchor
from .cards.emission import ACTIVE_PARAMETERS_KEY
from .cards.evidence import NAME_BAND_PREFIX
from .cards.snapshot import SNAPSHOT_KEY
from .extraction.deterministic import structural_metadata
from .extraction.pipeline import (
    _build_canonical_items,
    _infer_hardware_requirement,
    _utc_iso_z,
    build_placement,
)
from .record import ModelRecord
from .reconciler import reconcile_items, retract_absent_card_rows
from .sources.base import SourceAdapter
from .sources.context import ModelContext

# Distinguish held content from the symbolic snapshot.
_HELD_VALUE_TYPE = "held_content"


@dataclass(frozen=True)
class IngestReport:
    """What one `ingest_model` call submitted, by category. Counts are as submitted, not as newly inserted."""

    model_id: str
    positions: int
    links: int
    anchors: int
    cells: int
    metadata: int
    held: int
    retractions: int = 0


def _route_card_items(
    items: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Split placement items by table: canonical, held content (model_metadata), facet anchors (model_anchors).

    The reconciler accepts only canonical tables, so held content goes through `db.set_metadata` and facet anchors
    through `ensure_anchor` + `db.link_anchor`.
    """
    canonical: list[dict[str, Any]] = []
    held: list[dict[str, Any]] = []
    facets: list[dict[str, Any]] = []
    for item in items:
        table = item["table"]
        if table in CANONICAL_TABLES:
            canonical.append(item)
        elif table == "model_metadata":
            held.append(item)
        elif table == "model_anchors":
            facets.append(item)
        else:
            raise ValueError(f"placement emitted an unrouted table: {table!r}")
    return canonical, held, facets


def _count(items: Sequence[dict[str, Any]], table: str) -> int:
    return sum(1 for item in items if item["table"] == table)


def _facet_spec(item: dict[str, Any], model_id: str) -> dict[str, Any]:
    """One card facet anchor as a spec. Its source and reason are the ones the card writes its facets with."""
    row = item["row"]
    return {
        "label": item["key"]["anchor_label"],
        "bank": item["key"]["bank"],
        "source": "card_encode",
        "reason": f"card_encode for {model_id}",
        "weight": row["weight"],
        "status": row["status"],
        "resolution": row["resolution"],
        "warrant": row["warrant"],
        "reader_version": row["reader_version"],
    }


def build_model_record(ctx: ModelContext, *, captured_at: str | None = None) -> ModelRecord:
    """Extract one model's record from its fetched context. Performs no write and takes no connection.

    Admitted anchors must be entailed in the static vocabulary. No connection or live lookup is required.
    """
    inp = ctx.model_input
    mid = inp.model_id
    captured_at = _utc_iso_z() if captured_at is None else captured_at

    # The metric snapshot (the dynamism input): the popularity counts the fetch returned as non-zero, at the fetch time,
    # each with its window (HF's fixed semantics: downloads is a rolling 30-day count, likes is cumulative). A zero or
    # missing count is not written, since a stored 0 would be a faked observation. ModelInput cannot tell 0 from missing,
    # so this live path keeps that convention; the observation path (reread/driver.interpret_one) preserves nulls.
    metrics: dict[str, dict[str, Any]] = {}
    if inp.likes:
        metrics["likes"] = {"value": float(inp.likes), "window": "cumulative"}
    if inp.downloads:
        metrics["downloads"] = {"value": float(inp.downloads), "window": "rolling-30d"}

    placement = build_placement(ctx, captured_at)
    card_output = list(placement.items)
    card_canonical, held_items, facet_items = _route_card_items(card_output)
    canonical = _build_canonical_items(inp, captured_at) + card_canonical

    # Keep the wire slot for previously certified records. A second source
    # of labels here would bypass proof and admission in placement.
    metadata: list[dict[str, Any]] = [
        {"key": key, "value": value, "value_type": value_type}
        for key, (value, value_type) in structural_metadata(inp).items()
    ]
    totals = {
        f.value for item in placement.interpretations.of_object(placement.objects.model.id)
        for f in item.facts if f.property == "parameter_count" and f.role == "total"
        and any(f.property in h.properties for h in item.restrictions)
        # A size guessed from the name is find-only: it never becomes the cached parameter_count_b fact.
        and not any(e.startswith(NAME_BAND_PREFIX) for e in f.evidence)
    }
    if len(totals) == 1:
        total = str(next(iter(totals)))
        metadata.append({"key": "parameter_count_b", "value": total, "value_type": "float"})
        metadata.append({"key": "inference_hardware_req", "value": _infer_hardware_requirement(total, ""),
                         "value_type": "str"})
    for item in held_items:
        metadata.append(
            {
                "key": item["key"]["key"],
                "value": item["row"]["value"],
                "value_type": item["row"]["value_type"],
            }
        )
    if ctx.last_modified is not None:
        metadata.append({"key": "last_modified", "value": ctx.last_modified, "value_type": "str"})

    return ModelRecord(
        model_id=mid,
        canonical_items=tuple(canonical),
        certified_anchors=(),
        card_facet_anchors=tuple(_facet_spec(item, mid) for item in facet_items),
        metadata=tuple(metadata),
        card_encode_output=tuple(card_output),
        residuals=tuple(json.loads(json.dumps(gap.data(), allow_nan=False)) for gap in placement.residuals),
        metric_snapshot={"captured_at": captured_at, "metrics": metrics},
    )


def apply_record(conn: sqlite3.Connection, record: ModelRecord) -> IngestReport:
    """Write one model record into `conn`, the local canonical side. The module docstring gives the order."""
    stats = reconcile_items(list(record.canonical_items), conn, apply=True, source_label="ingest_model")
    if stats.errors:
        raise ValueError(stats.errors)

    # Older JSONL can include a negative facet. Never revive it as a current anchor.
    positive = tuple(
        a for a in record.card_facet_anchors
        if a["weight"] > 0 and a["status"] in {"known", "interpolated"} and a["resolution"] == "resolved"
    )
    for spec in record.certified_anchors:
        anchor_id = ensure_anchor(
            conn, spec["label"], spec["bank"], source=spec["source"], reason=spec["reason"]
        )
        db.link_anchor(
            conn,
            record.model_id,
            anchor_id,
            confidence=spec["confidence"],
            reader_version=spec["reader_version"],
        )
    for spec in positive:
        anchor_id = ensure_anchor(
            conn, spec["label"], spec["bank"], source=spec["source"], reason=spec["reason"]
        )
        db.link_anchor(
            conn,
            record.model_id,
            anchor_id,
            weight=spec["weight"],
            status=spec["status"],
            resolution=spec["resolution"],
            warrant=spec["warrant"],
            reader_version=spec["reader_version"],
        )

    # Metadata, in record order: the card's held license is written after the deterministic one, so the stated one wins.
    replacing = any(row["key"] == SNAPSHOT_KEY for row in record.metadata)
    if replacing and not any(row["key"] == "parameter_count_b" for row in record.metadata):
        db.clear_size_metadata(conn, record.model_id)
    if replacing and not any(row["key"] == ACTIVE_PARAMETERS_KEY for row in record.metadata):
        db.clear_active_metadata(conn, record.model_id)
    for row in record.metadata:
        db.set_metadata(conn, record.model_id, row["key"], row["value"], row["value_type"])

    # The metric snapshot (R40): telemetry in model_metric_history, not canonical. Its rows carry the fetch time, and an
    # empty snapshot writes nothing.
    db.record_metric_snapshot(
        conn,
        record.model_id,
        record.metric_snapshot["metrics"],
        record.metric_snapshot["captured_at"],
    )

    # Retraction (T-Enc2, R36): given the card's full encode output, and last, so a restated fact is skipped.
    restated = [item for item in record.card_encode_output if item["table"] != "model_anchors"]
    restated.extend({"table": "model_anchors", "key": {"anchor_label": spec["label"]}}
                    for spec in (*record.certified_anchors, *positive))
    retraction = retract_absent_card_rows(conn, record.model_id, restated, replacing_extraction=replacing)

    held = sum(1 for row in record.metadata if row["value_type"] == _HELD_VALUE_TYPE)
    return IngestReport(
        model_id=record.model_id,
        positions=_count(record.canonical_items, "model_positions"),
        links=_count(record.canonical_items, "model_links"),
        anchors=len(record.certified_anchors) + len(positive),
        cells=_count(record.canonical_items, "model_position_cells"),
        metadata=len(record.metadata) - held,
        held=held,
        retractions=retraction.positions + retraction.links + retraction.anchors + retraction.cells,
    )


def ingest_model(conn: sqlite3.Connection, model_id: str, *, source: SourceAdapter) -> IngestReport:
    """Ingest one model's trusted facts from `source` into `conn`: fetch once, build the record, apply it."""
    return apply_record(conn, build_model_record(source.get_detail(model_id)))
