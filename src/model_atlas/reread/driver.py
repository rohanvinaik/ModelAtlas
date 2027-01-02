"""The re-read runner's entry points (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

`interpret_one` is the interpretation remote unit: one fleet item reads one model's frozen observation and builds its
record. It fetches nothing, writes nothing and takes no connection. `run_interpretation` is the local side: it builds the
Hamilton driver over `nodes` and executes `run_report`, which verifies the run's completion before the derive pass. It is
not a DAG node, so it lives here and not in `nodes`.
"""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from typing import Any

from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]

from ..acquisition.observation import Observation
from ..ingest_model import build_model_record
from ..record import ModelRecord
from ..sources.context import observation_context, observation_stamp
from . import RereadReport, nodes
from .ledger import LedgerView


def interpret_one(observation: Observation) -> ModelRecord:
    """One model's ModelRecord, read from its frozen observation: no network, no connection, no write.

    The observation is turned back into the ModelContext that `HuggingFaceAdapter.get_detail` builds from the live
    repository, with the same coercions, and `build_model_record` runs over that context. So an observation interprets
    to the record the live fetch gives, except for the metric snapshot. D9 replaces that snapshot with the observation's
    own: its captured_at, so a re-interpreted observation keeps its time and not the interpretation clock, and every
    metric the observation holds with its window, null preserved (not ModelInput, which collapses null to 0).
    """
    ctx = observation_context(observation)
    stamp = observation_stamp(observation)
    record = build_model_record(ctx, captured_at=stamp)
    snapshot_metrics = {
        name: {"value": m.value, "window": m.window.value}
        for name, m in observation.metadata.metrics.items()
    }
    return replace(record, metric_snapshot={"captured_at": stamp, "metrics": snapshot_metrics})


def run_interpretation(
    conn: sqlite3.Connection,
    *,
    ledger: LedgerView,
    membership: frozenset[str],
    dispatcher: Any,
    shard_size: int,
) -> RereadReport:
    """Interpret the run's acquired corpus into `conn`, verify its completion, derive, and return the one report.

    `ledger` plans the work: its ACQUIRED ids are dispatched in shards of `shard_size`. `membership` is the admitted set
    that completion is verified against. The derive pass runs only when the run is complete, so when an admitted id has no
    terminal disposition the run raises CorpusIncompleteError and derive does not run.

    `conn` MUST be a freshly initialized staging DB (design D7): the new network is built into a clean database, never
    rebuilt in place. The caller owns opening and initializing it, and committing. `shard_size` must be at least 1; that
    is checked before the driver is built.
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be at least 1, got {shard_size}")
    dag = hamilton_driver.Builder().with_modules(nodes).build()
    result = dag.execute(
        ["run_report"],
        inputs={
            "conn": conn,
            "ledger": ledger,
            "membership": membership,
            "dispatcher": dispatcher,
            "shard_size": shard_size,
        },
    )
    report: RereadReport = result["run_report"]
    return report
