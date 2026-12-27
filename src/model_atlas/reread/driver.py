"""The re-read runner's entry points (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

`reread_one` is the remote unit: one fleet item fetches one model, builds its record and returns the JSON line. It
writes nothing and takes no connection. `run_reread` is the local side: it builds the Hamilton driver over `nodes` and
executes `run_report`. It is not a DAG node, so it lives here and not in `nodes`.
"""

from __future__ import annotations

import sqlite3
from typing import Any

from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]

from ..ingest_model import build_model_record
from ..record import to_jsonl
from ..sources.base import SourceAdapter
from . import RereadReport, nodes


def reread_one(model_id: str, *, source: SourceAdapter) -> str:
    """One model's ModelRecord as its JSON line: fetch it, build the record, serialise it. Writes nothing."""
    return to_jsonl(build_model_record(source.get_detail(model_id)))


def run_reread(
    conn: sqlite3.Connection,
    *,
    source: SourceAdapter,
    dispatcher: Any,
    shard_size: int,
) -> RereadReport:
    """Re-read the HF corpus: dispatch it, apply the emitted lines into `conn`, derive, and return the one report.

    `shard_size` must be at least 1; that is checked before the driver is built. `source` is not read by the local DAG,
    because the remote unit builds its own source. The caller commits.
    """
    if shard_size < 1:
        raise ValueError(f"shard_size must be at least 1, got {shard_size}")
    dag = hamilton_driver.Builder().with_modules(nodes).build()
    result = dag.execute(
        ["run_report"], inputs={"conn": conn, "dispatcher": dispatcher}
    )
    report: RereadReport = result["run_report"]
    return report
