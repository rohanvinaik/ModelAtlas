"""The trusted ingest entry: one model, one fetch, one write set (OpenSpec trusted-reextraction-pipeline, P2).

`ingest_model(conn, model_id, *, source)` fetches the model once (`SourceAdapter.get_detail` gives a `ModelContext`),
runs the deterministic and pattern extractors and the card reader with `encode`, and writes what they read:

- positions, links, cells and the lineage stub, as canonical items through `reconcile_items`;
- anchors through the certifier and `ensure_anchor` + `db.link_anchor` (Mode 2; `model_anchors` is not canonical);
- metadata and held content through `db.set_metadata`.

It returns an `IngestReport` of what it submitted, by category.

Trust is stamped only on the knowable facts (R34, R36): deterministic positions whose status is KNOWN, deterministic
anchors that are not inferred, certifier AUTO_ADDED anchors, and card facts (encode's own stamp). Inferred
deterministic facts and pattern facts are written unstamped. QUALITY is derive-only (R35): no QUALITY position and no
QUALITY anchor is written here. Lineage comes only from the card reader (R34).
"""

from __future__ import annotations

import sqlite3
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
    _certified_link_anchors,
    _infer_hardware_requirement,
    _utc_iso_z,
)
from .reconciler import reconcile_items
from .sources.base import SourceAdapter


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


def _count(items: list[dict[str, Any]], table: str) -> int:
    return sum(1 for item in items if item["table"] == table)


def ingest_model(conn: sqlite3.Connection, model_id: str, *, source: SourceAdapter) -> IngestReport:
    """Ingest one model's trusted facts from `source` into `conn`. The module docstring gives the write set."""
    ctx = source.get_detail(model_id)
    inp = ctx.model_input
    mid = inp.model_id
    captured_at = _utc_iso_z()

    det = extract_deterministic(inp)
    pat = extract_patterns(
        model_id=mid,
        author=inp.author,
        tags=inp.tags,
        library_name=inp.library_name,
        pipeline_tag=inp.pipeline_tag,
    )
    reading = read_card(ctx.card_text)
    card_canonical, held_items, facet_items = _route_card_items(
        encode(mid, list(reading.statements), captured_at)
    )

    # Canonical items: deterministic and pattern first, the card last, so a card-stated value overrides the
    # extracted value for the same key (later write wins).
    canonical = _build_canonical_items(inp, det, pat, captured_at, trusted=True) + card_canonical
    reconcile_items(canonical, conn, apply=True, source_label="ingest_model")

    # Anchors: deterministic and pattern through the certifier, then the card's facets (the same precedence).
    anchors = _certified_link_anchors(conn, inp, det.anchors, pat.anchors, trusted=True)
    for item in facet_items:
        row = item["row"]
        anchor_id = ensure_anchor(
            conn,
            item["key"]["anchor_label"],
            item["key"]["bank"],
            source="card_encode",
            reason=f"card_encode for {mid}",
        )
        db.link_anchor(
            conn,
            mid,
            anchor_id,
            weight=row["weight"],
            status=row["status"],
            resolution=row["resolution"],
            warrant=row["warrant"],
            reader_version=row["reader_version"],
        )
    anchors += len(facet_items)

    # Metadata: deterministic, then pattern, then the hardware class (recomputed as extract_and_store does), then
    # the card's held content (so the stated license wins over the deterministic one), then last_modified.
    metadata = 0
    for key, (value, value_type) in det.metadata.items():
        db.set_metadata(conn, mid, key, value, value_type)
        metadata += 1
    for key, (value, value_type) in pat.metadata.items():
        db.set_metadata(conn, mid, key, value, value_type)
        metadata += 1
    param_b = det.metadata.get("parameter_count_b")
    if param_b:
        quant = pat.metadata.get("quantization_level", ("", ""))[0]
        hw_req = _infer_hardware_requirement(param_b[0], quant)
        db.set_metadata(conn, mid, "inference_hardware_req", hw_req, "str")
        metadata += 1
    held = 0
    for item in held_items:
        db.set_metadata(
            conn,
            item["key"]["model_id"],
            item["key"]["key"],
            item["row"]["value"],
            item["row"]["value_type"],
        )
        held += 1
    if ctx.last_modified is not None:
        db.set_metadata(conn, mid, "last_modified", ctx.last_modified, "str")
        metadata += 1

    return IngestReport(
        model_id=mid,
        positions=_count(canonical, "model_positions"),
        links=_count(canonical, "model_links"),
        anchors=anchors,
        cells=_count(canonical, "model_position_cells"),
        metadata=metadata,
        held=held,
    )
