"""The derive pass: graph-level evidence computed after the reconciler (D6, R27, R32).

QUALITY positions and the coherence store are pure functions of the trusted canonical data and the
graph they form, so this pass runs after the canonical writes (PKGD cadence: reconcile, then derive).
It composes the existing pieces and owns only the cadence, the report and the modes:

- QUALITY: `quality.quality_items_from_significance` builds the QUALITY reconciler items for every model with
  a basis, from the one `measure_significance` pass the derive pass runs over the whole graph. A model with no
  basis gets no item (R9, absent). The items are applied through `reconciler.reconcile_items`.
- Surprise and significance: each model's surprise (`significance.surprise`, the sum of idf over its warranted
  anchors) and its significance (reach κ from the same pass) are stored as float metadata through
  `db.set_metadata`. Only a model in the basis set with at least one warranted anchor is written; every other
  model is abstained (written nothing).
- Coherence: `cross_bank_coherence.coherence_readings` over each model's `decompose`d bank
  configuration, read AFTER the QUALITY write, because the Bank enum includes QUALITY and a written
  QUALITY position is a trusted bank position. A reading is stored only for a model with a basis, via
  `db.record_coherence_reading` (whole-set replace per model).

Modes: `apply=False` writes nothing and reports the same counts an apply would. Its coherence step
reads the store without this run's QUALITY writes, so the relations it computes can differ from an
apply's; they are not stored either way. `explain=<model_id>` reports that model's significance band,
dynamism sign, basis and QUALITY code, and writes nothing.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from dataclasses import dataclass
from typing import Any

from .cross_bank_coherence import coherence_readings, decompose
from .db import get_connection, record_coherence_reading, set_metadata
from .db_queries import batch_get_warranted_anchor_sets, compute_anchor_idf
from .dynamism import dynamism_of
from .graph import ModelGraph, load_graph
from .quality import _reread_models, quality_items_from_significance, quality_position_codes
from .reconciler import reconcile_items
from .significance import (
    SIGNIFICANCE_KEY,
    SURPRISE_KEY,
    band_of,
    measure_significance,
    surprise,
)

SOURCE_LABEL = "derive_evidence"


@dataclass(frozen=True)
class DeriveReport:
    """What one pass wrote, or under a dry run would write.

    quality_written: models given a QUALITY position. quality_absent: graph models with no basis, given
    none. coherence_written: models whose coherence reading is recorded (or would be, under a dry run).
    surprise_written, significance_written: models whose surprise and significance are stored (or would be,
    under a dry run): the basis set with at least one warranted anchor.
    quality_errors: the reconciler's error strings for the QUALITY items, empty when none.
    explain: the named model's payload in explain mode, None otherwise. The counts are zero in explain
    mode, because explain computes no pass.
    """

    quality_written: int
    quality_absent: int
    coherence_written: int
    surprise_written: int = 0
    significance_written: int = 0
    quality_errors: tuple[str, ...] = ()
    explain: dict[str, Any] | None = None


def _graph_models(graph: ModelGraph) -> list[str]:
    return sorted(n for n in graph.nodes if graph.node_kind.get(n) == "model")


def _corpus(conn: sqlite3.Connection) -> list[str]:
    return [row[0] for row in conn.execute("SELECT model_id FROM models ORDER BY model_id")]


def _explain(graph: ModelGraph, conn: sqlite3.Connection, model_id: str) -> dict[str, Any]:
    """The inputs that produce one model's QUALITY code: its significance band, dynamism sign and
    basis, and the code `quality_position_codes` gives them. Read only; the band uses the same
    whole-graph significance pass as the derive pass."""
    channels, stats, seed = measure_significance(graph)
    if model_id not in channels:
        raise ValueError(f"{model_id!r} is not a model in the trusted graph")
    band = band_of(channels[model_id], stats, model_id in seed)
    sign = dynamism_of(conn, model_id)
    has_basis = model_id in _reread_models(conn)
    return {
        "model_id": model_id,
        "significance_band": band,
        "dynamism_sign": sign,
        "has_basis": has_basis,
        "quality_code": quality_position_codes(band, sign, has_basis),
    }


def derive_evidence(
    conn: sqlite3.Connection, *, apply: bool = True, explain: str | None = None
) -> DeriveReport:
    """Run the derive pass over the connection's trusted canonical data.

    The writes go through `conn`; the caller commits (the reconciler's contract). With `explain` set,
    nothing is written whatever `apply` says, and the report carries only the explain payload. A
    dry run (`apply=False`) computes the same counts and writes nothing.
    """
    graph = load_graph(conn)
    if explain is not None:
        return DeriveReport(0, 0, 0, explain=_explain(graph, conn, explain))

    # One whole-graph significance pass, shared by the QUALITY step and the surprise and significance stores.
    channels, stats, seed = measure_significance(graph)
    items = quality_items_from_significance(channels, stats, seed, conn)
    written = {item["key"]["model_id"] for item in items if item["table"] == "model_positions"}
    quality_stats = reconcile_items(items, conn, apply=apply, source_label=SOURCE_LABEL)

    decompositions = {model_id: decompose(conn, model_id) for model_id in _corpus(conn)}
    readings = coherence_readings(graph, decompositions)
    basis = _reread_models(conn)
    recorded = [model_id for model_id in sorted(readings) if model_id in basis]
    if apply:
        for model_id in recorded:
            record_coherence_reading(conn, model_id, readings[model_id].relations)

    # Surprise and significance: stored for a model in the basis set with at least one warranted anchor
    # (the derived-evidence abstain rule); every other model is written nothing.
    warranted = batch_get_warranted_anchor_sets(conn, sorted(basis))
    evidence_models = [model_id for model_id in sorted(basis) if warranted.get(model_id)]
    idf = compute_anchor_idf(conn)
    surprises = {model_id: surprise(warranted[model_id], idf) for model_id in evidence_models}
    if apply:
        for model_id in evidence_models:
            set_metadata(conn, model_id, SURPRISE_KEY, str(surprises[model_id]), "float")
            set_metadata(conn, model_id, SIGNIFICANCE_KEY, str(float(channels[model_id].reach)), "float")

    return DeriveReport(
        quality_written=len(written),
        quality_absent=len(_graph_models(graph)) - len(written),
        coherence_written=len(recorded),
        surprise_written=len(evidence_models),
        significance_written=len(evidence_models),
        quality_errors=tuple(quality_stats.errors),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``python -m model_atlas.derive [--dry-run] [--explain MODEL_ID]``."""
    parser = argparse.ArgumentParser(
        description="Derive QUALITY and coherence evidence after the reconciler."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Write nothing; report the counts the pass would write.",
    )
    parser.add_argument(
        "--explain",
        metavar="MODEL_ID",
        default=None,
        help="Report one model's significance band, dynamism sign and QUALITY code; write nothing.",
    )
    args = parser.parse_args(argv)

    conn = get_connection()
    try:
        report = derive_evidence(conn, apply=not args.dry_run, explain=args.explain)
        if not args.dry_run and args.explain is None:
            conn.commit()
    finally:
        conn.close()

    if report.explain is not None:
        for key, value in report.explain.items():
            sys.stdout.write(f"{key}: {value}\n")
    else:
        sys.stdout.write(f"quality_written: {report.quality_written}\n")
        sys.stdout.write(f"quality_absent: {report.quality_absent}\n")
        sys.stdout.write(f"coherence_written: {report.coherence_written}\n")
        sys.stdout.write(f"surprise_written: {report.surprise_written}\n")
        sys.stdout.write(f"significance_written: {report.significance_written}\n")
    for error in report.quality_errors:
        sys.stdout.write(f"quality_error: {error}\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
