"""The re-read DAG's node functions (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

Hamilton collects every public function of this module as a node and wires it by parameter name:

    corpus_model_ids(conn) -> emitted_records(corpus_model_ids, dispatcher) -> apply_report(emitted_records, conn)
        -> derive_report(apply_report, conn) -> run_report(apply_report, derive_report)

`conn` and `dispatcher` are the inputs the driver supplies. The report types live in the package `__init__`, and the
remote unit and the driver in `driver`, so the public functions of this module are exactly the five nodes.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from typing import Any

from .. import derive
from ..derive import DeriveReport
from ..ingest_model import apply_record
from ..record import from_jsonl
from . import ApplyReport, RereadReport

# The fleet's per-item cost document (spine-07, fleet.schedule.record/1). A cost line carries this in its schema key,
# with the item's id, node, attempt, wall_s and peak_rss_mb.
_COST_SCHEMA = "fleet.schedule.record/1"


def corpus_model_ids(conn: sqlite3.Connection) -> list[str]:
    """The HF-fetchable corpus: every model whose source is 'huggingface'. Stubs and ollama rows are not HF re-reads (R38)."""
    return [
        row[0]
        for row in conn.execute(
            "SELECT model_id FROM models WHERE source='huggingface'"
        )
    ]


def emitted_records(corpus_model_ids: list[str], dispatcher: Any) -> Iterator[str]:
    """The lines the dispatcher emits for the corpus: one ModelRecord JSON line per model, and one cost line per item."""
    return iter(dispatcher(corpus_model_ids))


def apply_report(
    emitted_records: Iterator[str], conn: sqlite3.Connection
) -> ApplyReport:
    """Apply every emitted line into `conn` and sum the counts.

    Each line is hashed as reconcile_file hashes its lines: sha256 of the line's text, first 32 hex digits. A line whose
    hash was already seen in this run is skipped and counted as replayed. A line with a "schema" key is a cost line: its
    schema must be the fleet's record schema, and it is kept as emitted. Every other line is a ModelRecord, applied
    through apply_record, and its IngestReport is summed into the counts.
    """
    seen: set[str] = set()
    replayed = 0
    models = 0
    positions = links = anchors = cells = metadata = held = retractions = 0
    costs: list[dict[str, Any]] = []
    for line in emitted_records:
        digest = hashlib.sha256(line.encode("utf-8")).hexdigest()[:32]
        if digest in seen:
            replayed += 1
            continue
        seen.add(digest)
        payload = json.loads(line)
        if "schema" in payload:
            if payload["schema"] != _COST_SCHEMA:
                raise ValueError(f"unknown emitted schema: {payload['schema']!r}")
            costs.append(payload)
            continue
        ingest = apply_record(conn, from_jsonl(line))
        models += 1
        positions += ingest.positions
        links += ingest.links
        anchors += ingest.anchors
        cells += ingest.cells
        metadata += ingest.metadata
        held += ingest.held
        retractions += ingest.retractions
    return ApplyReport(
        models=models,
        replayed=replayed,
        positions=positions,
        links=links,
        anchors=anchors,
        cells=cells,
        metadata=metadata,
        held=held,
        retractions=retractions,
        costs=tuple(costs),
    )


def derive_report(apply_report: ApplyReport, conn: sqlite3.Connection) -> DeriveReport:
    """The derive pass over the fully re-read trusted graph, run once. It consumes apply_report, so it runs after every line is applied."""
    return derive.derive_evidence(conn)


def run_report(apply_report: ApplyReport, derive_report: DeriveReport) -> RereadReport:
    """The run's one report: the apply's counts and costs, with the derive pass's report."""
    return RereadReport(apply=apply_report, derive=derive_report)
