"""The re-read runner's entry points (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

`interpret_one` is the interpretation remote unit: one fleet item reads one model's frozen observation and builds its
record. It fetches nothing, writes nothing and takes no connection. `run_interpretation` is the local side: it builds the
Hamilton driver over `nodes` and executes `run_report`, which verifies the run's completion before the derive pass. It is
not a DAG node, so it lives here and not in `nodes`.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any

from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]

from ..acquisition.observation import Observation
from ..extraction.deterministic import ModelInput
from ..ingest_model import build_model_record
from ..record import ModelRecord
from ..sources.context import ModelContext
from . import RereadReport, nodes
from .ledger import Ledger


def interpret_one(observation: Observation) -> ModelRecord:
    """One model's ModelRecord, read from its frozen observation: no network, no connection, no write.

    The observation is turned back into the ModelContext that `HuggingFaceAdapter.get_detail` builds from the live
    repository, with the same coercions, and `build_model_record` runs over that context. So an observation interprets
    to the record the live fetch gives, except for the metric snapshot. D9 replaces that snapshot with the observation's
    own: its captured_at, so a re-interpreted observation keeps its time and not the interpretation clock, and every
    metric the observation holds with its window, null preserved (not ModelInput, which collapses null to 0).
    """
    fields = observation.metadata.fields
    metrics = observation.metadata.metrics
    config_file = observation.artifacts.files.get("config.json")
    readme_file = observation.artifacts.files.get("README.md")
    config: dict | None = None
    if config_file is not None:
        try:
            config = json.loads(config_file.text)
        except Exception:
            # fetch_config reads an unparseable config.json as absent, so it is None here too.
            config = None
    likes = metrics["likes"].value if "likes" in metrics else None
    downloads = metrics["downloads"].value if "downloads" in metrics else None
    created_at = fields.get("created_at")
    last_modified = fields.get("last_modified")
    card_data = fields.get("card_data")
    model_input = ModelInput(
        model_id=fields.get("id") or observation.model_id,
        author=fields.get("author") or "",
        pipeline_tag=fields.get("pipeline_tag") or "",
        tags=list(fields.get("tags") or []),
        library_name=fields.get("library_name") or "",
        likes=int(likes or 0),
        downloads=int(downloads or 0),
        created_at=str(datetime.fromisoformat(created_at)) if created_at else None,
        # get_detail's getattr(info, "license", "") is always "": ModelInfo has no license attribute.
        license_str="",
        safetensors_info=fields.get("safetensors"),
        config=config,
        source="huggingface",
    )
    ctx = ModelContext(
        model_input=model_input,
        card_text="" if readme_file is None else readme_file.text,
        base_model=card_data.get("base_model") if isinstance(card_data, dict) else None,
        last_modified=str(datetime.fromisoformat(last_modified)) if last_modified else None,
    )
    record = build_model_record(ctx)
    # D9: the snapshot is the observation's own. Its stamp is the observation's captured_at, in the UTC "Z" form that
    # build_model_record writes; its metrics are every metric the observation holds, with its window and its null.
    stamp = observation.captured_at.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    snapshot_metrics = {name: {"value": m.value, "window": m.window.value} for name, m in metrics.items()}
    return replace(record, metric_snapshot={"captured_at": stamp, "metrics": snapshot_metrics})


def run_interpretation(
    conn: sqlite3.Connection,
    *,
    ledger: Ledger,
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
