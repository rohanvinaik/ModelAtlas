"""Generation lifecycle, using the recorded Wave 5 Hub and the actual batch worker offline."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pytest

from model_atlas import db, derive
from model_atlas.acquisition import acquire, observation
from model_atlas.acquisition.discovery import MembershipPolicy
from model_atlas.acquisition.store import StoreIntegrityError
from model_atlas.dynamism import dynamism_of
from model_atlas.reread import generation, worker
from model_atlas.reread.acquisition import LocalAcquisitionDispatcher
from model_atlas.reread.fleet import FleetDispatcher
from model_atlas.reread.generation import Generation
from model_atlas.reread.ledger import CorpusIncompleteError
from tests.test_acceptance_gates import _BASE, _DOWN, _GONE, _healthy, _sample


def _acquire(g, hub, dispatcher=None):
    return g.acquire(
        hub,
        MembershipPolicy(5),
        dispatcher or LocalAcquisitionDispatcher(hub, g.store),
        shard_size=2,
        halt_unreachable_rate=0.75,
        filters={"author": "acme"},
    )


def test_inventory_frozen_before_dispatch_and_only_pending_retried(tmp_path):
    g = Generation(tmp_path, "first")
    hub = _sample()
    hub.models["acme/below"] = _healthy("acme/below", 1)
    with pytest.raises(CorpusIncompleteError):
        _acquire(g, hub)
    assert not (g.directory / "release.json").exists()
    rows = [json.loads(line) for line in (g.directory / "inventory.jsonl").read_text().splitlines()]
    assert {r["model_id"] for r in rows} == set(hub.models)
    assert rows[-1]["likes"] == 1 and all(r["discovered_at"] for r in rows)
    resumed = _sample(True)
    resumed.list_inventory = lambda **kw: pytest.fail("listed again")
    with pytest.raises(ValueError, match="policy"):
        g.acquire(
            resumed,
            MembershipPolicy(1),
            LocalAcquisitionDispatcher(resumed, g.store),
            shard_size=1,
            halt_unreachable_rate=0.5,
        )
    release = _acquire(g, resumed)
    assert resumed.metadata_calls == [_DOWN]
    data = json.loads((g.directory / "release.json").read_text())
    assert data["membership"]["policy"] == {"min_likes": 5}
    assert data["membership"]["filters"] == {"author": "acme"}
    assert set(data["admitted"]) == set(hub.models) - {"acme/below"}
    assert set(data["admitted"]) == release.entries.keys()
    assert release.unavailable == {_GONE: "RepositoryNotFoundError"}
    assert all(entry.sealed for entry in release.entries.values())
    with pytest.raises(LookupError):
        release.read(_GONE)
    with pytest.raises(FileExistsError):
        _acquire(g, resumed)


def test_new_db_carries_metrics_only_and_frozen_history_replays_without_prior(tmp_path, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 12, 20, microsecond=micros, tzinfo=tz)

    monkeypatch.setattr(acquire, "datetime", Clock)
    micros = 100
    old = Generation(tmp_path, "old")
    _acquire(old, _sample(True))
    old.rebuild(shard_size=2, min_score=0)
    with closing(sqlite3.connect(old.network)) as conn:
        db.record_metric_snapshot(
            conn,
            _BASE,
            {
                "downloads": {"value": 1, "window": "rolling-30d"},
                "likes": {"value": None, "window": "cumulative"},
            },
            "2020-01-01T00:00:00Z",
        )
        conn.commit()
    new = Generation(tmp_path, "new")
    hub = _sample(True)
    del hub.models[_DOWN]
    micros = 200
    hub.models[_BASE].info.likes = 550
    _acquire(new, hub)
    old.network.unlink()
    for _ in range(2):
        new.rebuild(shard_size=1, min_score=0)
        with closing(sqlite3.connect(new.network)) as conn:
            assert conn.execute("SELECT 1 FROM models WHERE model_id=?", (_DOWN,)).fetchone() is None
            history = db.fetch_metric_history(conn, _BASE, "likes")
            assert history == [
                ("2020-01-01T00:00:00Z", None, "cumulative"),
                ("2026-12-20T00:00:00.000100Z", 500, "cumulative"),
                ("2026-12-20T00:00:00.000200Z", 550, "cumulative"),
            ]
            assert dynamism_of(conn, _BASE, ("likes",)) == "trending"


def test_partial_job_preserves_finished_selection_and_resumes_only_pending(tmp_path, monkeypatch):
    g = Generation(tmp_path, "partial")
    hub = _sample(True)
    fleet = FleetDispatcher(g.store, g.directory, Path.cwd(), "a" * 40)

    def interrupted(cmd, check):
        job = json.loads(Path(cmd[3]).read_text())
        mid = job["items"][0]["id"]
        payload = observation.to_jsonl(acquire.acquire_one(mid, client=hub, root=None))
        records = Path(cmd[5]) / "records"
        records.mkdir(parents=True)
        (records / "first.json").write_text(
            json.dumps(
                {
                    "schema": "fleet.schedule.record/1",
                    "id": mid,
                    "status": "done",
                    "record": payload,
                }
            )
        )
        return subprocess.CompletedProcess(cmd, 1)

    monkeypatch.setattr(subprocess, "run", interrupted)
    with pytest.raises(CorpusIncompleteError, match="missing 1"):
        _acquire(g, hub, fleet)
    assert hub.metadata_calls == [_BASE]
    assert not (g.directory / "release.json").exists()
    release = _acquire(g, hub)
    assert sorted(hub.metadata_calls) == sorted(hub.models)
    assert release.read(_BASE).model_id == _BASE


def test_ranking_changes_require_explanation_before_publish(tmp_path):
    g = Generation(tmp_path, "rankings")
    _acquire(g, _sample(True))
    g.rebuild(shard_size=2, min_score=0)
    prior = g.network.resolve()
    baseline = tmp_path / "baseline.json"
    data = json.loads(prior.with_name("evaluation.json").read_text())
    case = next(iter(data["cases"]))
    data["cases"][case]["returned"] = ["prior/model"]
    baseline.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unexplained ranking changes"):
        g.rebuild(shard_size=2, min_score=0, baseline=baseline)
    assert g.network.resolve() == prior
    reason = "The new membership excludes prior/model"
    g.rebuild(shard_size=2, min_score=0, baseline=baseline, explanation=reason)
    result = json.loads(g.network.resolve().with_name("evaluation.json").read_text())
    assert result["explanation"] == reason
    assert result["ranking_changes"] == {case: ["prior/model"]}


def test_first_publication_compares_existing_standalone_network(tmp_path):
    g = Generation(tmp_path, "first")
    _acquire(g, _sample(True))
    g.rebuild(shard_size=2, min_score=0)
    prior = g.network.resolve()
    g.network.unlink()
    shutil.copyfile(prior, g.network)
    g.rebuild(shard_size=2, min_score=0)
    build = g.network.resolve().parent
    assert json.loads((build / "baseline.json").read_text())["corpus_models"] == 3
    assert json.loads((build / "evaluation.json").read_text())["ranking_changes"] == {}


def test_no_sha_is_unresolved_and_only_retried_after_resolution(tmp_path):
    g = Generation(tmp_path, "no-sha")
    hub = _sample(True)
    hub.models[_BASE].info.sha = None
    with pytest.raises(CorpusIncompleteError):
        _acquire(g, hub)
    with closing(sqlite3.connect(g.directory / "ledger.db")) as conn:
        assert conn.execute(
            "SELECT disposition, error_class FROM dispositions WHERE model_id=?", (_BASE,)
        ).fetchone() == ("UNRESOLVED", "MissingRevision")
    assert not any(call.startswith(_BASE + "/") for call in hub.artifact_calls)
    resumed = _sample(True)
    release = _acquire(g, resumed)
    assert resumed.metadata_calls == [_BASE]
    assert release.read(_BASE).sha == resumed.models[_BASE].info.sha


@pytest.mark.parametrize("failure", ["derive", "acceptance", "publish", "unsealed", "short", "corrupt"])
def test_failed_build_leaves_serving_generation_usable(tmp_path, monkeypatch, failure):
    g = Generation(tmp_path, "one")
    release = _acquire(g, _sample(True))
    g.rebuild(shard_size=2, min_score=0)
    prior = g.network.resolve()
    assert (prior.parent / "patches.jsonl").stat().st_size
    assert (prior.parent / "build.json").is_file()

    def fail(*args, **kwargs):
        raise RuntimeError(failure)

    if failure == "derive":
        monkeypatch.setattr(derive, "derive_evidence", fail)
    elif failure == "publish":
        monkeypatch.setattr(generation, "_publish", fail)
    elif failure == "unsealed":
        manifest = g.directory / "release.json"
        bad = json.loads(manifest.read_text())
        bad["entries"][_BASE]["sealed"] = False
        manifest.write_text(json.dumps(bad))
    elif failure == "corrupt":
        import gzip

        path = g.store / release.entries[_BASE].record_path
        payload = json.loads(gzip.decompress(path.read_bytes()))
        payload["endpoint"] = "changed"
        path.write_bytes(gzip.compress(json.dumps(payload).encode()))
    dispatch = (lambda observations: iter(())) if failure == "short" else generation.local_records
    with pytest.raises((RuntimeError, ValueError, StoreIntegrityError, CorpusIncompleteError)):
        g.rebuild(shard_size=2, min_score=1 if failure == "acceptance" else 0, dispatch=dispatch)
    assert prior == g.network.resolve()
    with closing(sqlite3.connect(g.network)) as conn:
        assert conn.execute("SELECT 1 FROM models WHERE model_id=?", (_BASE,)).fetchone()


def test_real_batch_worker_and_coordinator_against_stub_scheduler(tmp_path, monkeypatch):
    g = Generation(tmp_path, "fleet")
    hub = _sample(True)
    monkeypatch.setattr(worker, "HuggingFaceAdapter", lambda: hub)
    dispatcher = FleetDispatcher(g.store, g.directory, Path.cwd(), "a" * 40)
    submitted = []

    def submit(cmd, check):
        assert cmd[:3] == ["squishos-fleet", "schedule", "run"]
        assert cmd[4] == "--out" and not check
        job = json.loads(Path(cmd[3]).read_text())
        assert job["schema"] == "fleet.schedule.job/1"
        assert job["staging"]["repos"][0]["commit"] == "a" * 40
        assert job["worker"]["argv"][2] == "model_atlas.reread.worker"
        assert 0 < len(job["items"]) <= 2
        op = job["params"]["operation"]
        submitted.append(op)
        if op == "interpret":
            assert job["env"]["HF_HUB_OFFLINE"] == "1"
        records = Path(cmd[5]) / "records"
        records.mkdir(parents=True)
        batch = records.parent / "batch.json"
        out = records.parent / "lines"
        batch.write_text(
            json.dumps({"schema": "fleet.schedule.batch/1", "params": job["params"], "items": job["items"]})
        )
        worker.run_batch(batch, out)
        for i, line in enumerate(out.read_text().splitlines()):
            item = json.loads(line)
            assert item.pop("schema") == "fleet.schedule.line/1"
            assert item.pop("outcome") == "done"
            item.update(schema="fleet.schedule.record/1", status="done", node="fixture", attempt=1)
            (records / f"{i}.json").write_text(json.dumps(item))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", submit)
    _acquire(g, hub, dispatcher)
    monkeypatch.setattr(worker, "HuggingFaceAdapter", lambda: pytest.fail("interpretation opened a client"))
    report = g.rebuild(shard_size=2, min_score=0, dispatch=dispatcher.interpret)
    assert submitted == ["acquire", "acquire", "interpret", "interpret"]
    assert len(report.apply.costs) == 3
    for op, count in [("acquire", 4), ("interpret", 3)]:
        costs = [json.loads(s) for s in (g.directory / f"{op}.costs.jsonl").read_text().splitlines()]
        assert len(costs) == count
        assert all(c["schema"] == "fleet.schedule.record/1" and "record" not in c for c in costs)
        assert all(c["peak_rss_mb"] > 0 and c["wall_s"] >= 0 for c in costs)
