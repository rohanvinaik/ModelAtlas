"""The re-read DAG's node functions (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

Hamilton collects every public function of this module as a node and wires it by parameter name:

    planned_ids(ledger) -> emitted_records(planned_ids, dispatcher, shard_size) -> apply_report(emitted_records, conn)
        -> coverage(ledger, membership) -> derive_report(apply_report, coverage, planned_ids, membership, conn)
        -> run_report(apply_report, derive_report, coverage)

`ledger`, `membership`, `dispatcher`, `shard_size` and `conn` are the inputs the driver supplies. The completion check and
its report types live in `ledger`, the report type in the package `__init__`, and the remote unit and the driver in
`driver`, so the public functions of this module are exactly the six nodes.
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
from .ledger import CorpusIncompleteError, CoverageReport, LedgerView

# The fleet's per-item cost document (spine-07, fleet.schedule.record/1). A cost line carries this in its schema key,
# with the item's id, node, attempt, wall_s and peak_rss_mb.
_COST_SCHEMA = "fleet.schedule.record/1"


def planned_ids(ledger: LedgerView) -> list[str]:
    """The ids to interpret: the run's ACQUIRED ids, sorted. UNAVAILABLE and EXCLUDED items have no model to interpret."""
    return ledger.acquired()


def coverage(ledger: LedgerView, membership: frozenset[str]) -> CoverageReport:
    """The run's completion against the admitted membership: the ledger's shared check (design D5), returned unchanged."""
    return ledger.coverage(membership)


def emitted_records(planned_ids: list[str], dispatcher: Any, shard_size: int) -> Iterator[str]:
    """The lines the dispatcher emits for the planned ids, one shard at a time.

    The ids are chunked, in their given order, into batches of `shard_size`, and each batch is dispatched in turn. Each
    dispatch yields one ModelRecord JSON line per model and one cost line per item, as the dispatcher emits them. An empty
    list dispatches nothing.
    """
    for start in range(0, len(planned_ids), shard_size):
        yield from dispatcher(planned_ids[start : start + shard_size])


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
    applied: set[str] = set()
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
        record = from_jsonl(line)
        if record.model_id in applied:
            raise CorpusIncompleteError(f"conflicting records for {record.model_id}")
        ingest = apply_record(conn, record)
        applied.add(ingest.model_id)
        positions += ingest.positions
        links += ingest.links
        anchors += ingest.anchors
        cells += ingest.cells
        metadata += ingest.metadata
        held += ingest.held
        retractions += ingest.retractions
    return ApplyReport(
        models=len(applied),
        applied_ids=frozenset(applied),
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


def derive_report(
    apply_report: ApplyReport, coverage: CoverageReport, planned_ids: list[str],
    membership: frozenset[str], conn: sqlite3.Connection,
) -> DeriveReport:
    """The derive pass over the fully re-read trusted graph, run once, and only over a verified complete corpus (design D5).

    It consumes apply_report and coverage, so it runs after every line is applied and after completion is verified. When
    the corpus is not complete it raises CorpusIncompleteError, and derive does not run.
    """
    if not coverage.complete:
        sample = ", ".join(coverage.uncovered[:10])
        raise CorpusIncompleteError(
            f"corpus incomplete: {coverage.members} admitted, {coverage.acquired} acquired, "
            f"{coverage.unavailable} unavailable, {coverage.excluded} excluded, "
            f"{coverage.unresolved} unresolved, {coverage.planned} planned; "
            f"{len(coverage.uncovered)} admitted ids uncovered"
            + (f" (first: {sample})" if sample else "")
        )
    expected = frozenset(planned_ids)
    applied = apply_report.applied_ids
    if not expected or applied != expected or not expected <= membership:
        raise CorpusIncompleteError(
            f"interpretation incomplete: {len(expected)} acquired, {len(applied)} applied, "
            f"missing {sorted(expected - applied)[:10]}, "
            f"unexpected {sorted((applied - expected) | (expected - membership))[:10]}"
        )
    return derive.derive_evidence(conn)


def run_report(
    apply_report: ApplyReport, derive_report: DeriveReport, coverage: CoverageReport
) -> RereadReport:
    """The run's one report: the apply's counts and costs, the derive pass's report, and the verified coverage."""
    return RereadReport(apply=apply_report, derive=derive_report, coverage=coverage)
