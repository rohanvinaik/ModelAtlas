"""Hand tests for the re-read runner: the remote unit, the Hamilton DAG and the driver (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

The dispatcher is a stub that yields crafted lines: one ModelRecord line per model, built by the real build_model_record
from a crafted ModelContext, and one cost line in the fleet's record shape. No fleet and no network is reached, and the
database is in memory. Where a test needs a fixed derive report, derive_evidence is replaced; one test runs the real pass.
"""

from __future__ import annotations

import inspect
import json
import socket
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]

import model_atlas.db as db
import model_atlas.derive as derive_module
import model_atlas.ingest_model as im
from model_atlas.acquisition import observation as frozen
from model_atlas.derive import DeriveReport
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.ingest_model import apply_record, build_model_record
from model_atlas.record import ModelRecord, from_jsonl, to_jsonl
from model_atlas.reread import RereadReport, driver, nodes
from model_atlas.reread.driver import interpret_one, run_interpretation
from model_atlas.reread.ledger import CorpusIncompleteError, CoverageReport, Disposition, Ledger
from model_atlas.sources.context import ModelContext

FROZEN_NOW = "2026-12-27T00:00:00Z"

CARD = """---
license: apache-2.0
library_name: transformers
pipeline_tag: text-generation
---
# Tiny

A card body.
"""

TINY = "acme/Tiny-Model-7B-Instruct-code-GGUF-Q4_K_M"
TINY_INPUT = ModelInput(
    model_id=TINY,
    author="acme",
    pipeline_tag="text-generation",
    tags=["gguf", "code", "en", "license:mit", "chat"],
    library_name="gguf",
    likes=5,
    downloads=40,
    created_at="2020-01-01T00:00:00Z",
    license_str="mit",
)

OBSERVED = "acme/Observed-Model"
OBSERVED_INPUT = ModelInput(
    model_id=OBSERVED,
    author="acme",
    pipeline_tag="text-generation",
    config={"architectures": ["LlamaForCausalLM"]},
    safetensors_info={"parameters": {"BF16": 7_000_000_000}},
)

CONTEXTS: dict[str, ModelContext] = {
    TINY: ModelContext(
        model_input=TINY_INPUT, card_text=CARD, base_model=None, last_modified=None
    ),
    OBSERVED: ModelContext(
        model_input=OBSERVED_INPUT, card_text="", base_model=None, last_modified=None
    ),
}

DAG_NODES = {
    "planned_ids",
    "coverage",
    "emitted_records",
    "apply_report",
    "derive_report",
    "run_report",
}
DAG_INPUTS = {"conn", "ledger", "membership", "dispatcher", "shard_size"}
RUN = "run-1"


@pytest.fixture(autouse=True)
def _frozen_capture_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """build_model_record stamps captured_at from the clock; freeze it so two builds of one model give one line."""
    monkeypatch.setattr(im, "_utc_iso_z", lambda: FROZEN_NOW)


def _record_line(model_id: str) -> str:
    return to_jsonl(build_model_record(CONTEXTS[model_id]))


def _cost_line(model_id: str, wall_s: float, peak_rss_mb: float) -> str:
    cost = {
        "schema": "fleet.schedule.record/1",
        "id": model_id,
        "node": "m1max",
        "attempt": 1,
        "wall_s": wall_s,
        "peak_rss_mb": peak_rss_mb,
    }
    return json.dumps(cost, sort_keys=True)


def _stub_dispatcher(
    lines: list[str], given: list[list[str]] | None = None
) -> Callable[[list[str]], Iterator[str]]:
    """A dispatcher that records the model ids it is given and yields the crafted lines."""

    def dispatch(model_ids: list[str]) -> Iterator[str]:
        if given is not None:
            given.append(list(model_ids))
        return iter(lines)

    return dispatch


def _records_for() -> Callable[[list[str]], Iterator[str]]:
    """A dispatcher that yields one ModelRecord line per model in each batch it is given."""

    def dispatch(model_ids: list[str]) -> Iterator[str]:
        return iter([_record_line(model_id) for model_id in model_ids])

    return dispatch


def _fresh_conn() -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:")
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    db.init_db(connection)
    return connection


def _ledger(tmp_path: Path) -> Ledger:
    """A ledger on a tmp DB for the run RUN. Reopening the same path sees the same rows."""
    return Ledger(tmp_path / "ledger.db", run_id=RUN)


def _dump(conn: sqlite3.Connection) -> dict[str, list[tuple[Any, ...]]]:
    """Every row of the tables an ingest writes, in a stable order. Equal dumps mean the same rows."""
    tables = (
        "models",
        "model_positions",
        "model_position_cells",
        "model_links",
        "model_metadata",
        "anchors",
        "model_anchors",
    )
    return {
        table: sorted(
            (tuple(row) for row in conn.execute(f"SELECT * FROM {table}")), key=repr
        )
        for table in tables
    }


def _fixed_derive(monkeypatch: pytest.MonkeyPatch, report: DeriveReport) -> None:
    monkeypatch.setattr(
        derive_module, "derive_evidence", lambda conn, **_kwargs: report
    )


def _spy_derive(monkeypatch: pytest.MonkeyPatch) -> list[sqlite3.Connection]:
    """Replace derive_evidence with a spy: it records each connection it is given and returns an empty report."""
    calls: list[sqlite3.Connection] = []

    def spy(conn: sqlite3.Connection, **_kwargs: Any) -> DeriveReport:
        calls.append(conn)
        return DeriveReport(quality_written=0, quality_absent=0, coherence_written=0)

    monkeypatch.setattr(derive_module, "derive_evidence", spy)
    return calls


def test_planned_ids_is_exactly_the_acquired_set_sorted(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.plan(
        [TINY, OBSERVED, "acme/unavailable", "acme/excluded", "acme/planned", "acme/unresolved"]
    )
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    ledger.record("acme/unavailable", Disposition.UNAVAILABLE)
    ledger.record("acme/excluded", Disposition.EXCLUDED)
    ledger.record("acme/unresolved", Disposition.UNRESOLVED)
    assert nodes.planned_ids(ledger) == sorted([TINY, OBSERVED])


def test_coverage_is_the_ledgers_own_check_for_the_membership(tmp_path: Path) -> None:
    ledger = _ledger(tmp_path)
    ledger.plan([TINY, OBSERVED])
    ledger.record(TINY, Disposition.ACQUIRED)
    membership = frozenset({TINY, OBSERVED, "acme/absent"})
    assert nodes.coverage(ledger, membership) == ledger.coverage(membership)


@pytest.mark.parametrize(
    ("shard_size", "expected"),
    [
        (1, [["a"], ["b"], ["c"], ["d"], ["e"]]),
        (2, [["a", "b"], ["c", "d"], ["e"]]),
        (5, [["a", "b", "c", "d", "e"]]),
        (99, [["a", "b", "c", "d", "e"]]),
    ],
)
def test_emitted_records_dispatches_one_batch_per_shard(
    shard_size: int, expected: list[list[str]]
) -> None:
    given: list[list[str]] = []

    def dispatch(model_ids: list[str]) -> Iterator[str]:
        given.append(list(model_ids))
        return iter([f"line:{model_id}" for model_id in model_ids])

    ids = ["a", "b", "c", "d", "e"]
    lines = list(nodes.emitted_records(ids, dispatch, shard_size))
    assert given == expected
    assert lines == [f"line:{model_id}" for model_id in ids]


def test_emitted_records_dispatches_nothing_for_an_empty_plan() -> None:
    given: list[list[str]] = []
    lines = list(nodes.emitted_records([], _stub_dispatcher([], given), 2))
    assert given == []
    assert lines == []


OBS_ID = "acme/Frozen-Model-7B"
OBS_SHA = "0123456789abcdef0123456789abcdef01234567"
OBS_CAPTURED = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
OBS_CREATED = datetime(2024, 3, 1, 9, 30, tzinfo=timezone.utc)
OBS_MODIFIED = datetime(2026, 11, 2, 18, 5, 7, 123456, tzinfo=timezone.utc)
OBS_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "max_position_embeddings": 32768,
    "hidden_size": 4096,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "vocab_size": 32000,
}
OBS_SAFETENSORS = {"parameters": {"BF16": 7_000_000_000}, "total": 7_000_000_000}
OBS_TAGS = ("transformers", "safetensors", "text-generation", "license:apache-2.0", "en")
OBS_PRESENT = frozen.Probe(state=frozen.Reachability.PRESENT, error_class=None)
OBS_ABSENT = frozen.Probe(state=frozen.Reachability.ABSENT, error_class=None)
OBS_CAPTURED_STAMP = "2026-12-27T12:00:00Z"  # OBS_CAPTURED in the UTC "Z" form the metric snapshot uses


def _observation(
    config_text: str | None = json.dumps(OBS_CONFIG), readme_text: str | None = CARD
) -> frozen.Observation:
    """A recorded observation of OBS_ID. A file that was not present has no artifact and an absent probe."""
    files: dict[str, frozen.Artifact] = {}
    if config_text is not None:
        files["config.json"] = frozen.Artifact(
            filename="config.json", revision=OBS_SHA, text=config_text
        )
    if readme_text is not None:
        files["README.md"] = frozen.Artifact(
            filename="README.md", revision=OBS_SHA, text=readme_text
        )
    return frozen.Observation(
        model_id=OBS_ID,
        captured_at=OBS_CAPTURED,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=OBS_SHA,
        call_params=frozen.CallParams(
            expand=None, files_metadata=False, securityStatus=False
        ),
        metadata=frozen.MetadataBlock(
            fields={
                "id": OBS_ID,
                "author": "acme",
                "sha": OBS_SHA,
                "created_at": OBS_CREATED.isoformat(),
                "last_modified": OBS_MODIFIED.isoformat(),
                "private": False,
                "disabled": False,
                "gated": False,
                "library_name": "transformers",
                "pipeline_tag": "text-generation",
                "tags": list(OBS_TAGS),
                "safetensors": OBS_SAFETENSORS,
                "card_data": {
                    "base_model": "acme/Frozen-Base-7B",
                    "license": "apache-2.0",
                    "pipeline_tag": "text-generation",
                },
                "config": {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
            },
            metrics={
                "downloads": frozen.Metric(value=40, window=frozen.Window.ROLLING_30D),
                "downloads_all_time": frozen.Metric(
                    value=400, window=frozen.Window.CUMULATIVE
                ),
                "likes": frozen.Metric(value=5, window=frozen.Window.CUMULATIVE),
                "trending_score": frozen.Metric(
                    value=None, window=frozen.Window.HF_COMPUTED
                ),
            },
        ),
        reachability=frozen.ReachabilityBlock(
            gated=False,
            private=False,
            disabled=False,
            metadata=OBS_PRESENT,
            artifacts={
                "config.json": OBS_PRESENT if config_text is not None else OBS_ABSENT,
                "README.md": OBS_PRESENT if readme_text is not None else OBS_ABSENT,
            },
        ),
        artifacts=frozen.ArtifactBlock(files=files),
    )


def _without_snapshot(record: ModelRecord) -> ModelRecord:
    """The record with its metric snapshot emptied: the part the determinism check compares. The snapshot is sourced
    from the observation (D9), so it is checked on its own."""
    return replace(record, metric_snapshot={})


def test_interpret_one_reads_the_frozen_observation_to_the_live_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built: list[ModelContext] = []
    build = driver.build_model_record

    def spy(ctx: ModelContext, **kwargs: Any) -> ModelRecord:
        built.append(ctx)
        return build(ctx, **kwargs)

    monkeypatch.setattr(driver, "build_model_record", spy)
    live = ModelContext(
        model_input=ModelInput(
            model_id=OBS_ID,
            author="acme",
            pipeline_tag="text-generation",
            tags=list(OBS_TAGS),
            library_name="transformers",
            likes=5,
            downloads=40,
            created_at=str(OBS_CREATED),
            license_str="",
            safetensors_info=OBS_SAFETENSORS,
            config=OBS_CONFIG,
            source="huggingface",
        ),
        card_text=CARD,
        base_model="acme/Frozen-Base-7B",
        last_modified=str(OBS_MODIFIED),
    )
    record = interpret_one(_observation())
    assert built == [live]
    # The record is stamped with the observation's own captured_at, not the interpretation clock (D9).
    frozen_live = build_model_record(live, captured_at=OBS_CAPTURED_STAMP)
    assert _without_snapshot(record) == _without_snapshot(frozen_live)
    assert record.metric_snapshot == {
        "captured_at": OBS_CAPTURED_STAMP,
        "metrics": {
            "downloads": {"value": 40, "window": "rolling-30d"},
            "downloads_all_time": {"value": 400, "window": "cumulative"},
            "likes": {"value": 5, "window": "cumulative"},
            "trending_score": {"value": None, "window": "hf-computed"},
        },
    }
    stamp = record.metric_snapshot["captured_at"]
    assert datetime.fromisoformat(stamp.replace("Z", "+00:00")) == OBS_CAPTURED
    assert record.model_id == OBS_ID
    round_tripped = frozen.from_jsonl(frozen.to_jsonl(_observation()))
    assert interpret_one(round_tripped) == record


@pytest.mark.parametrize("config_text", [None, "{not json"])
def test_interpret_one_reads_an_absent_card_and_config_as_get_detail_did(
    config_text: str | None,
) -> None:
    base = _observation(config_text=config_text, readme_text=None)
    empty = frozen.MetadataBlock(
        fields={
            "id": OBS_ID,
            "author": None,
            "pipeline_tag": None,
            "tags": None,
            "library_name": None,
            "created_at": None,
            "last_modified": None,
            "safetensors": None,
            "card_data": None,
        },
        metrics={
            "likes": frozen.Metric(value=None, window=frozen.Window.CUMULATIVE),
            "downloads": frozen.Metric(value=None, window=frozen.Window.ROLLING_30D),
        },
    )
    live = ModelContext(
        model_input=ModelInput(
            model_id=OBS_ID,
            author="",
            pipeline_tag="",
            tags=[],
            library_name="",
            likes=0,
            downloads=0,
            created_at=None,
            license_str="",
            safetensors_info=None,
            config=None,
            source="huggingface",
        ),
        card_text="",
        base_model=None,
        last_modified=None,
    )
    record = interpret_one(replace(base, metadata=empty))
    frozen_live = build_model_record(live, captured_at=OBS_CAPTURED_STAMP)
    assert _without_snapshot(record) == _without_snapshot(frozen_live)
    assert record.metric_snapshot == {
        "captured_at": OBS_CAPTURED_STAMP,
        "metrics": {
            "likes": {"value": None, "window": "cumulative"},
            "downloads": {"value": None, "window": "rolling-30d"},
        },
    }


def test_interpret_one_makes_no_network_call(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("interpret_one opened a socket")

    monkeypatch.setattr(socket, "socket", refuse)
    assert interpret_one(_observation()).model_id == OBS_ID


def test_interpret_one_takes_the_observation_alone() -> None:
    assert list(inspect.signature(interpret_one).parameters) == ["observation"]


def test_apply_report_applies_each_record_and_sums_the_ingest_counts() -> None:
    lines = [_record_line(TINY), _record_line(OBSERVED)]
    conn = _fresh_conn()
    report = nodes.apply_report(iter(lines), conn)

    expected = _fresh_conn()
    ingests = [apply_record(expected, from_jsonl(line)) for line in lines]
    assert _dump(conn) == _dump(expected)
    assert report.models == 2
    assert report.replayed == 0
    assert report.costs == ()
    assert report.positions == sum(i.positions for i in ingests) > 0
    assert report.links == sum(i.links for i in ingests)
    assert report.anchors == sum(i.anchors for i in ingests) > 0
    assert {row[0] for row in conn.execute("SELECT model_id FROM model_anchors")} == {
        TINY,
        OBSERVED,
    }
    assert {row[0] for row in conn.execute("SELECT model_id FROM models")} == {
        TINY,
        OBSERVED,
    }
    assert report.cells == sum(i.cells for i in ingests)
    assert report.metadata == sum(i.metadata for i in ingests) > 0
    assert report.held == sum(i.held for i in ingests)
    assert report.retractions == sum(i.retractions for i in ingests)


def test_a_repeated_line_in_one_run_is_skipped_and_a_second_run_over_the_same_lines_is_a_no_op() -> (
    None
):
    lines = [_record_line(TINY), _record_line(OBSERVED)]
    once = _fresh_conn()
    first = nodes.apply_report(iter(lines), once)

    twice = _fresh_conn()
    repeated = nodes.apply_report(iter(lines + lines), twice)
    assert repeated.models == 2
    assert repeated.replayed == 2
    assert repeated.positions == first.positions
    assert _dump(twice) == _dump(once)

    before = _dump(once)
    again = nodes.apply_report(iter(lines), once)
    assert again.models == 2
    assert again.replayed == 0
    assert again.retractions == 0
    assert _dump(once) == before


def test_a_cost_line_is_carried_into_the_report_and_writes_nothing() -> None:
    conn = _fresh_conn()
    cost = _cost_line(TINY, 12.5, 310.0)
    report = nodes.apply_report(iter([cost]), conn)
    assert report.models == 0
    assert report.replayed == 0
    assert report.costs == (
        {
            "schema": "fleet.schedule.record/1",
            "id": TINY,
            "node": "m1max",
            "attempt": 1,
            "wall_s": 12.5,
            "peak_rss_mb": 310.0,
        },
    )
    assert _dump(conn) == _dump(_fresh_conn())


def test_a_line_with_an_unknown_schema_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown emitted schema"):
        nodes.apply_report(iter([json.dumps({"schema": "other/1"})]), _fresh_conn())


def test_a_complete_ledger_derives_over_the_full_set_and_the_report_carries_the_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed = DeriveReport(
        quality_written=2, quality_absent=0, coherence_written=2, quality_errors=()
    )
    seen: list[int] = []

    def spy(conn: sqlite3.Connection, **_kwargs: Any) -> DeriveReport:
        seen.append(conn.execute("SELECT COUNT(*) FROM models").fetchone()[0])
        return fixed

    monkeypatch.setattr(derive_module, "derive_evidence", spy)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED, "acme/unavailable", "acme/excluded"})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    ledger.record("acme/unavailable", Disposition.UNAVAILABLE)
    ledger.record("acme/excluded", Disposition.EXCLUDED)
    given: list[list[str]] = []
    lines = [_record_line(TINY), _record_line(OBSERVED), _cost_line(TINY, 1.0, 100.0)]
    report = run_interpretation(
        _fresh_conn(),
        ledger=ledger,
        membership=membership,
        dispatcher=_stub_dispatcher(lines, given),
        shard_size=10,
    )
    assert given == [[OBSERVED, TINY]]
    assert seen == [2]
    assert isinstance(report, RereadReport)
    assert report.derive == fixed
    assert isinstance(report.coverage, CoverageReport)
    assert report.coverage == ledger.coverage(membership)
    assert report.coverage.complete is True
    assert report.coverage.uncovered == ()
    assert report.apply.models == 2
    assert len(report.apply.costs) == 1


def test_derive_runs_once_and_only_after_every_line_is_applied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    def spy(conn: sqlite3.Connection, **_kwargs: Any) -> DeriveReport:
        seen.append(conn.execute("SELECT COUNT(*) FROM model_positions").fetchone()[0])
        return DeriveReport(quality_written=0, quality_absent=0, coherence_written=0)

    monkeypatch.setattr(derive_module, "derive_evidence", spy)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    run_interpretation(
        _fresh_conn(),
        ledger=ledger,
        membership=membership,
        dispatcher=_records_for(),
        shard_size=1,
    )
    assert len(seen) == 1
    assert seen[0] > 0


def test_run_interpretation_merges_the_apply_derive_coverage_and_costs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixed = DeriveReport(
        quality_written=2, quality_absent=0, coherence_written=2, quality_errors=()
    )
    _fixed_derive(monkeypatch, fixed)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    lines = [_record_line(TINY), _record_line(OBSERVED), _cost_line(TINY, 1.0, 100.0)]
    report = run_interpretation(
        _fresh_conn(),
        ledger=ledger,
        membership=membership,
        dispatcher=_stub_dispatcher(lines),
        shard_size=2,
    )
    assert isinstance(report, RereadReport)
    assert report.derive == fixed
    assert report.coverage == ledger.coverage(membership)
    assert report.apply.models == 2
    assert len(report.apply.costs) == 1
    assert report.apply.positions > 0


def test_run_interpretation_runs_the_real_derive_pass_over_the_applied_graph(
    tmp_path: Path,
) -> None:
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    report = run_interpretation(
        _fresh_conn(),
        ledger=ledger,
        membership=membership,
        dispatcher=_records_for(),
        shard_size=1,
    )
    assert isinstance(report.derive, DeriveReport)
    assert report.apply.models == 2
    assert report.coverage.complete is True


@pytest.mark.parametrize("bad", [0, -1])
def test_shard_size_below_one_is_refused_before_anything_runs(
    bad: int, tmp_path: Path
) -> None:
    given: list[list[str]] = []
    with pytest.raises(ValueError, match="shard_size"):
        run_interpretation(
            _fresh_conn(),
            ledger=_ledger(tmp_path),
            membership=frozenset(),
            dispatcher=_stub_dispatcher([], given),
            shard_size=bad,
        )
    assert given == []


def test_a_planned_member_blocks_derive_and_derive_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_derive(monkeypatch)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    with pytest.raises(CorpusIncompleteError) as excinfo:
        run_interpretation(
            _fresh_conn(),
            ledger=ledger,
            membership=membership,
            dispatcher=_records_for(),
            shard_size=1,
        )
    assert calls == []
    assert OBSERVED in str(excinfo.value)


def test_an_unresolved_member_blocks_derive_and_derive_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_derive(monkeypatch)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.UNRESOLVED)
    with pytest.raises(CorpusIncompleteError) as excinfo:
        run_interpretation(
            _fresh_conn(),
            ledger=ledger,
            membership=membership,
            dispatcher=_records_for(),
            shard_size=1,
        )
    assert calls == []
    assert OBSERVED in str(excinfo.value)


def test_an_admitted_id_absent_from_the_ledger_blocks_derive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_derive(monkeypatch)
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED, "acme/absent"})
    ledger.plan([TINY, OBSERVED])
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    with pytest.raises(CorpusIncompleteError) as excinfo:
        run_interpretation(
            _fresh_conn(),
            ledger=ledger,
            membership=membership,
            dispatcher=_records_for(),
            shard_size=1,
        )
    assert calls == []
    assert "acme/absent" in str(excinfo.value)


def test_a_planned_row_outside_the_membership_still_blocks_derive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _spy_derive(monkeypatch)
    ledger = _ledger(tmp_path)
    ledger.plan([TINY, "acme/outside"])
    ledger.record(TINY, Disposition.ACQUIRED)
    with pytest.raises(CorpusIncompleteError):
        run_interpretation(
            _fresh_conn(),
            ledger=ledger,
            membership=frozenset({TINY}),
            dispatcher=_records_for(),
            shard_size=1,
        )
    assert calls == []


def test_shard_size_binds_the_dispatch_across_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixed_derive(
        monkeypatch,
        DeriveReport(quality_written=0, quality_absent=0, coherence_written=0),
    )
    ledger = _ledger(tmp_path)
    ids = ["acme/m1", "acme/m2", "acme/m3"]
    ledger.plan(ids)
    for model_id in ids:
        ledger.record(model_id, Disposition.ACQUIRED)
    given: list[list[str]] = []
    with pytest.raises(CorpusIncompleteError, match="3 acquired, 0 applied"):
        run_interpretation(
            _fresh_conn(),
            ledger=ledger,
            membership=frozenset(ids),
            dispatcher=_stub_dispatcher([], given),
            shard_size=2,
        )
    assert given == [["acme/m1", "acme/m2"], ["acme/m3"]]


@pytest.mark.parametrize(("expected", "emitted"), [
    ([TINY, OBSERVED, "acme/missing"], [TINY]),
    ([TINY, OBSERVED], []),
    ([TINY, "acme/missing"], [TINY, OBSERVED]),
    ([TINY, OBSERVED], [TINY, TINY]),
    ([], []),
])
def test_derive_requires_exact_nonempty_applied_ids(tmp_path, monkeypatch, expected, emitted):
    calls = _spy_derive(monkeypatch)
    ledger = _ledger(tmp_path)
    for mid in expected:
        ledger.record(mid, Disposition.ACQUIRED)
    lines = [_record_line(mid) for mid in emitted] + [_cost_line(mid, 1, 1) for mid in expected]
    with pytest.raises(CorpusIncompleteError):
        run_interpretation(
            _fresh_conn(), ledger=ledger, membership=frozenset(expected),
            dispatcher=_stub_dispatcher(lines), shard_size=10,
        )
    assert calls == []


def test_the_run_writes_into_the_fresh_staging_connection_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fixed_derive(
        monkeypatch,
        DeriveReport(quality_written=0, quality_absent=0, coherence_written=0),
    )
    ledger = _ledger(tmp_path)
    membership = frozenset({TINY, OBSERVED})
    ledger.plan(membership)
    ledger.record(TINY, Disposition.ACQUIRED)
    ledger.record(OBSERVED, Disposition.ACQUIRED)
    staging = _fresh_conn()
    run_interpretation(
        staging,
        ledger=ledger,
        membership=membership,
        dispatcher=_records_for(),
        shard_size=2,
    )
    # The run applies the acquired ids in planned order, OBSERVED before TINY.
    expected = _fresh_conn()
    for model_id in (OBSERVED, TINY):
        apply_record(expected, from_jsonl(_record_line(model_id)))
    assert _dump(staging) == _dump(expected)


def test_the_dag_has_exactly_the_six_nodes_and_nothing_dangles(tmp_path: Path) -> None:
    dag = hamilton_driver.Builder().with_modules(nodes).build()
    names = {variable.name for variable in dag.list_available_variables()}
    assert names == DAG_NODES | DAG_INPUTS
    upstream = {node.name for node in dag.what_is_upstream_of("run_report")}
    assert upstream == DAG_NODES | DAG_INPUTS
    # Hamilton's own validation: it raises on a missing input, a type mismatch or an unresolved node.
    dag.validate_execution(
        final_vars=["run_report"],
        inputs={
            "conn": _fresh_conn(),
            "ledger": _ledger(tmp_path),
            "membership": frozenset(),
            "dispatcher": _stub_dispatcher([]),
            "shard_size": 1,
        },
    )


def test_derive_report_waits_for_the_apply_barrier_and_the_completion_check() -> None:
    dag = hamilton_driver.Builder().with_modules(nodes).build()
    downstream = {node.name for node in dag.what_is_downstream_of("apply_report")}
    assert {"derive_report", "run_report"} <= downstream
    upstream = {node.name for node in dag.what_is_upstream_of("derive_report")}
    assert {"apply_report", "coverage", "ledger", "membership"} <= upstream


def test_nodes_publishes_only_its_six_node_functions() -> None:
    public = sorted(
        name
        for name, value in vars(nodes).items()
        if inspect.isfunction(value)
        and value.__module__ == nodes.__name__
        and not name.startswith("_")
    )
    assert public == sorted(DAG_NODES)
