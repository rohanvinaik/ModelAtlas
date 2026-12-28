"""The trusted ingest of one model: build a record, then apply it (OpenSpec trusted-reextraction-pipeline, P2 and P3a; R38).

`build_model_record(ctx)` is the extraction. It takes the fetched `ModelContext`, runs the deterministic and pattern
extractors and the card reader with `encode`, the reader given its kind's presumptions and censors (`kinds/profiles`),
and returns a `ModelRecord`: the trust-stamped canonical items, the
certified anchor specs, the card's facet anchor specs, the metadata rows in write order, encode's full output, and the
metric snapshot. It writes nothing and takes no connection, so it can run where the canonical database is not.

`apply_record(conn, record)` is the local write, in this order:

- the canonical items through `reconcile_items`;
- the certified anchors, then the card's facet anchors, through `ensure_anchor` + `db.link_anchor` (Mode 2;
  `model_anchors` is not canonical);
- the metadata rows through `db.set_metadata`;
- the metric snapshot through `db.record_metric_snapshot` (telemetry in `model_metric_history`, not canonical; an empty
  snapshot writes nothing);
- the retraction, through `retract_absent_card_rows`, of the model's prior card-sourced rows that a re-read card no
  longer states (T-Enc2, R36). It is given the card's full encode output and runs last, so a restated fact, already
  written live, is skipped.

It returns an `IngestReport` of what it submitted, by category.

`ingest_model(conn, model_id, *, source)` composes the two: one fetch, then build, then apply.

Trust is stamped only on the knowable facts (R34, R36): deterministic positions whose status is KNOWN, deterministic
anchors that are not inferred, certifier AUTO_ADDED anchors, and card facts (encode's own stamp). Inferred
deterministic facts and pattern facts are written unstamped. QUALITY is derive-only (R35): no QUALITY position and no
QUALITY anchor is written here. Lineage comes only from the card reader (R34).
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import db
from .admin import CANONICAL_TABLES, ensure_anchor
from .cards.encode import encode
from .cards.read import read_card
from .extraction.deterministic import extract as extract_deterministic
from .extraction.patterns import extract as extract_patterns
from .extraction.pipeline import (
    _build_canonical_items,
    _certified_anchor_specs,
    _infer_hardware_requirement,
    _utc_iso_z,
)
from .kinds.profiles import kind_rules
from .record import ModelRecord
from .reconciler import reconcile_items, retract_absent_card_rows
from .sources.base import SourceAdapter
from .sources.context import ModelContext

# The value_type of encode's held rows (the card's held content). No deterministic or pattern metadata row carries it.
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
    """Split encode's items by table: canonical, held content (model_metadata), facet anchors (model_anchors).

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
            raise ValueError(f"encode emitted an unrouted table: {table!r}")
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


def build_model_record(ctx: ModelContext) -> ModelRecord:
    """Extract one model's record from its fetched context. Performs no write and takes no connection.

    The certifier decides on the static vocabulary only. This side holds no connection, so it reads no live vocabulary.
    """
    inp = ctx.model_input
    mid = inp.model_id
    captured_at = _utc_iso_z()

    # The metric snapshot (the dynamism input): the popularity counts the fetch returned as non-zero, at the fetch time,
    # each with its window (HF's fixed semantics: downloads is a rolling 30-day count, likes is cumulative). A zero or
    # missing count is not written, since a stored 0 would be a faked observation. ModelInput cannot tell 0 from missing,
    # so this live path keeps that convention; the observation path (reread/driver.interpret_one) preserves nulls.
    metrics: dict[str, dict[str, Any]] = {}
    if inp.likes:
        metrics["likes"] = {"value": float(inp.likes), "window": "cumulative"}
    if inp.downloads:
        metrics["downloads"] = {"value": float(inp.downloads), "window": "rolling-30d"}

    det = extract_deterministic(inp)
    pat = extract_patterns(
        model_id=mid,
        author=inp.author,
        tags=inp.tags,
        library_name=inp.library_name,
        pipeline_tag=inp.pipeline_tag,
    )
    presumptions, censors = kind_rules(inp.config)
    reading = read_card(ctx.card_text, presumptions=presumptions, censors=censors)
    card_output = encode(mid, list(reading.statements), captured_at)
    card_canonical, held_items, facet_items = _route_card_items(card_output)

    # Canonical items: deterministic and pattern first, the card last, so a card-stated value overrides the
    # extracted value for the same key (later write wins).
    canonical = _build_canonical_items(inp, det, pat, captured_at) + card_canonical

    # Certified anchors: deterministic and pattern through the certifier, on the static vocabulary (no connection).
    certified = _certified_anchor_specs(inp, det.anchors, pat.anchors, live_vocab={})

    # Metadata, in write order: deterministic, then pattern, then the hardware class (recomputed as extract_and_store
    # does), then the card's held content (so the stated license wins over the deterministic one), then last_modified.
    metadata: list[dict[str, Any]] = [
        {"key": key, "value": value, "value_type": value_type}
        for key, (value, value_type) in det.metadata.items()
    ]
    metadata.extend(
        {"key": key, "value": value, "value_type": value_type}
        for key, (value, value_type) in pat.metadata.items()
    )
    param_b = det.metadata.get("parameter_count_b")
    if param_b:
        quant = pat.metadata.get("quantization_level", ("", ""))[0]
        hw_req = _infer_hardware_requirement(param_b[0], quant)
        metadata.append({"key": "inference_hardware_req", "value": hw_req, "value_type": "str"})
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
        certified_anchors=tuple(certified),
        card_facet_anchors=tuple(_facet_spec(item, mid) for item in facet_items),
        metadata=tuple(metadata),
        card_encode_output=tuple(card_output),
        metric_snapshot={"captured_at": captured_at, "metrics": metrics},
    )


def apply_record(conn: sqlite3.Connection, record: ModelRecord) -> IngestReport:
    """Write one model record into `conn`, the local canonical side. The module docstring gives the order."""
    reconcile_items(list(record.canonical_items), conn, apply=True, source_label="ingest_model")

    # Anchors: the certifier's first, then the card's facets, so anchor ids are assigned in the same order as before.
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
    for spec in record.card_facet_anchors:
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
    retraction = retract_absent_card_rows(conn, record.model_id, list(record.card_encode_output))

    held = sum(1 for row in record.metadata if row["value_type"] == _HELD_VALUE_TYPE)
    return IngestReport(
        model_id=record.model_id,
        positions=_count(record.canonical_items, "model_positions"),
        links=_count(record.canonical_items, "model_links"),
        anchors=len(record.certified_anchors) + len(record.card_facet_anchors),
        cells=_count(record.canonical_items, "model_position_cells"),
        metadata=len(record.metadata) - held,
        held=held,
        retractions=retraction.positions + retraction.links + retraction.anchors,
    )


def ingest_model(conn: sqlite3.Connection, model_id: str, *, source: SourceAdapter) -> IngestReport:
    """Ingest one model's trusted facts from `source` into `conn`: fetch once, build the record, apply it."""
    return apply_record(conn, build_model_record(source.get_detail(model_id)))
