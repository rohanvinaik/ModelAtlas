"""The emittable record of one model's ingest: plain data, no connection (R38).

`ModelRecord` is what `ingest_model`'s build side extracts and its apply side writes. It holds dicts and tuples
only, so it serialises to one JSON line (`to_jsonl`) and reads back to an equal record (`from_jsonl`). A remote
worker can emit the line; the local side applies it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelRecord:
    """One model's ingest, as data.

    canonical_items: reconciler items for positions, links, cells and stub models, trust-stamped. The primary model precedes placement.
    certified_anchors: certifier specs {label, bank, source, reason, confidence, reader_version}, in verdict order.
    card_facet_anchors: card facet specs {label, bank, source, reason, weight, status, resolution, warrant,
        reader_version}.
    metadata: set_metadata rows {key, value, value_type}, in write order. A held row has value_type "held_content".
    residuals: structural placement residuals in JSON form, including verbatim source.
    card_encode_output: the full raw placement output, including its symbolic snapshot. It is the input to the retraction (T-Enc2).
    metric_snapshot: {captured_at, metrics: {name: {value, window}}}. Each metric carries the window its value covers, and
        null is preserved: a None value means the source did not supply the metric, never 0. The live build carries the
        non-zero counts it has (likes cumulative, downloads rolling-30d), so a zero is not written there; the observation
        path (reread/driver.interpret_one) carries every metric the observation holds. captured_at is the fetch time (live)
        or the observation's capture time (interpreted). apply_record writes them through db.record_metric_snapshot; empty
        metrics write nothing.
    """

    model_id: str
    canonical_items: tuple[dict[str, Any], ...]
    certified_anchors: tuple[dict[str, Any], ...]
    card_facet_anchors: tuple[dict[str, Any], ...]
    metadata: tuple[dict[str, Any], ...]
    card_encode_output: tuple[dict[str, Any], ...]
    metric_snapshot: dict[str, Any]
    residuals: tuple[dict[str, Any], ...] = ()


def to_jsonl(record: ModelRecord) -> str:
    """The record as one JSON line. Keys are sorted, so the same record always gives the same line."""
    payload: dict[str, Any] = {
        "model_id": record.model_id,
        "canonical_items": list(record.canonical_items),
        "certified_anchors": list(record.certified_anchors),
        "card_facet_anchors": list(record.card_facet_anchors),
        "metadata": list(record.metadata),
        "card_encode_output": list(record.card_encode_output),
        "metric_snapshot": record.metric_snapshot,
        "residuals": list(record.residuals),
    }
    return json.dumps(payload, sort_keys=True)


def from_jsonl(line: str) -> ModelRecord:
    """The record that `to_jsonl` wrote as `line`. The round trip is exact: the result equals the original."""
    payload = json.loads(line)
    return ModelRecord(
        model_id=payload["model_id"],
        canonical_items=tuple(payload["canonical_items"]),
        certified_anchors=tuple(payload["certified_anchors"]),
        card_facet_anchors=tuple(payload["card_facet_anchors"]),
        metadata=tuple(payload["metadata"]),
        card_encode_output=tuple(payload["card_encode_output"]),
        metric_snapshot=payload["metric_snapshot"],
        residuals=tuple(payload.get("residuals", ())),
    )
