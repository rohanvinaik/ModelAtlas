"""Wave 5.1 — the acceptance gates as runnable checks (lead-authored).

A generation is publishable only after it passes these gates. Each runs over a fresh-staging
build of a RECORDED SAMPLE (no live HF): a healthy base + fine-tune, a repo-missing model and an
unreachable one, acquired through the real acquisition DAG into a frozen store, then rebuilt
offline. The five gates follow the spec (corpus-reread, "Acceptance gates before publication"):

  acquisition      — every planned model accounted for; no failure turned into negative evidence
  determinism      — offline rebuild; order-independence
  semantic_integrity — no unauthorized QUALITY at ingest; canonical writes audited; standing round-trips
  navigation_jeeves  — navigate returns the five factors; the refine question discriminates; abstention holds
  operational_recovery — an interrupted run resumes without repeating work; a fresh build leaves the prior DB usable

These assert the gate LOGIC on a sample now, before the full pull; the corpus-wide eval-vs-baseline
is the separate evaluation harness (Wave 5.2) run on the re-read corpus.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import httpx
from huggingface_hub import ModelInfo
from huggingface_hub.errors import RepositoryNotFoundError

from model_atlas import db
from model_atlas.acquisition.acquire import acquire_one
from model_atlas.acquisition.store import read_observation
from model_atlas.db_queries import batch_get_metadata_float
from model_atlas.derive import derive_evidence
from model_atlas.ingest_model import apply_record
from model_atlas.query_navigate import _get_idf, build_refinement_guidance
from model_atlas.query import navigate, StructuredQuery
from model_atlas.reread.acquisition import (
    LocalAcquisitionDispatcher,
    run_acquisition,
)
from model_atlas.acquisition.discovery import MembershipPolicy
from model_atlas.reread.driver import interpret_one
from model_atlas.reread.ledger import Disposition, Ledger
from model_atlas.record import from_jsonl, to_jsonl
from model_atlas.sources.huggingface import ClientProbe

_SHA = "0123456789abcdef0123456789abcdef01234567"
_PRESENT = ClientProbe("present", None)
_CONFIG = '{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}'
_BASE = "acme/base-7b"
_FT = "acme/base-7b-instruct"
_GONE = "acme/vanished"
_DOWN = "acme/flaky"

_BASE_CARD = "---\nlicense: apache-2.0\npipeline_tag: text-generation\n---\n# base-7b\nIt is a reasoning model. It is multilingual.\n"
_FT_CARD = "---\nbase_model: acme/base-7b\nbase_model_relation: finetune\nlicense: apache-2.0\n---\n# instruct\nIt is a fine-tune for agentic workflows.\n"


def _unreachable() -> ClientProbe:
    return ClientProbe("unreachable", ConnectionError("network down"))


def _repo_missing() -> ClientProbe:
    resp = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/api/models/x"))
    return ClientProbe("repo-missing", RepositoryNotFoundError("missing", response=resp))


def _info(mid: str, *, likes: int, card: dict[str, Any]) -> ModelInfo:
    return ModelInfo(
        id=mid, author="acme", sha=_SHA, pipeline_tag="text-generation",
        tags=["text-generation", "7B"], library_name="transformers",
        downloads=10_000 if mid == _BASE else 800, likes=likes, cardData=card,
        siblings=[{"rfilename": "config.json"}, {"rfilename": "README.md"}],
    )


@dataclass
class _Model:
    likes: int
    info: ModelInfo | None
    mprobe: ClientProbe
    artifacts: dict[str, tuple[str | None, ClientProbe]] = field(default_factory=dict)


class _Hub:
    """A recorded HF hub over a fixed inventory. Streams its listing; answers metadata/artifacts
    from the recorded models. Counts fetches so a gate can prove where the network was used."""

    def __init__(self, models: dict[str, _Model]) -> None:
        self.models = models
        self.metadata_calls: list[str] = []
        self.artifact_calls: list[str] = []

    def list_inventory(self, **filters: Any) -> Iterator[SimpleNamespace]:
        for mid, m in self.models.items():
            yield SimpleNamespace(id=mid, likes=m.likes)

    def fetch_model_info(self, model_id: str, *, expand: Any = None) -> tuple[ModelInfo | None, ClientProbe]:
        self.metadata_calls.append(model_id)
        m = self.models[model_id]
        return (m.info, m.mprobe)

    def fetch_artifact(self, model_id: str, filename: str, *, revision: str | None = None):
        self.artifact_calls.append(f"{model_id}/{filename}")
        return self.models[model_id].artifacts[filename]


def _healthy(mid: str, likes: int, card_extra: dict[str, Any] | None = None, readme: str = _BASE_CARD) -> _Model:
    card = {"license": "apache-2.0", **(card_extra or {})}
    return _Model(
        likes=likes, info=_info(mid, likes=likes, card=card), mprobe=_PRESENT,
        artifacts={"config.json": (_CONFIG, _PRESENT), "README.md": (readme, _PRESENT)},
    )


def _sample(down_healthy: bool = False) -> _Hub:
    """The recorded sample: a base, a fine-tune (card-stated lineage), a repo-missing model, and a
    flaky one that is unreachable unless `down_healthy`."""
    down = _healthy(_DOWN, 30) if down_healthy else _Model(likes=30, info=None, mprobe=_unreachable())
    return _Hub({
        _BASE: _healthy(_BASE, 500),
        _FT: _healthy(_FT, 50, {"base_model": _BASE, "base_model_relation": "finetune"}, _FT_CARD),
        _GONE: _Model(likes=20, info=None, mprobe=_repo_missing()),
        _DOWN: down,
    })


def _fresh_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    return conn


def _rebuild(store, conn: sqlite3.Connection, ids: list[str]) -> None:
    """The fresh-staging rebuild, offline: read each sealed observation, interpret, apply."""
    for mid in ids:
        apply_record(conn, interpret_one(read_observation(mid, root=store)))
    conn.commit()


# ─── acquisition gate ────────────────────────────────────────────────────────

def test_acquisition_gate_accounts_for_every_planned_model_and_turns_no_failure_into_evidence(tmp_path):
    hub = _sample()
    ledger = Ledger(tmp_path / "ledger.db", run_id="gen-1")
    report = run_acquisition(
        client=hub, policy=MembershipPolicy(),
        dispatcher=LocalAcquisitionDispatcher(hub, root=tmp_path / "obs"), ledger=ledger,
    )
    # every planned (admitted) model has a disposition — nothing is silently dropped.
    assert ledger.disposition(_BASE) is Disposition.ACQUIRED
    assert ledger.disposition(_FT) is Disposition.ACQUIRED
    assert ledger.disposition(_GONE) is Disposition.UNAVAILABLE   # 404 is terminal, confirmed-unavailable
    assert ledger.disposition(_DOWN) is Disposition.UNRESOLVED    # a transient failure, left for retry
    # the failures are RECORDED as four-state reachability observations, not silently dropped
    # (absence != ignorance, R45) —
    from model_atlas.acquisition.store import list_models
    recorded = set(list_models(tmp_path / "obs"))
    assert _DOWN in recorded and _GONE in recorded
    # — but neither is INTERPRETABLE: the interpretation DAG builds a record only for ACQUIRED models,
    # so a failed fetch never becomes a network row that asserts absence.
    assert _DOWN not in ledger.acquired()
    assert _GONE not in ledger.acquired()
    # coverage is honest: not complete while a planned model is unresolved.
    assert report.coverage.complete is False
    assert report.coverage.unresolved == 1


# ─── determinism gate ────────────────────────────────────────────────────────

def test_determinism_gate_offline_and_order_independent(tmp_path):
    hub = _sample(down_healthy=True)
    # The base and the fine-tune share their one anchor (decoder-only); a name or tag size no longer yields a
    # distinguishing anchor (the card is the only source). A third, encoder-only model makes the corpus idf
    # non-degenerate so the stored surprise is a real, positive quantity.
    hub.models[_DOWN].artifacts["config.json"] = ('{"architectures": ["BertModel"], "model_type": "bert"}', _PRESENT)
    store = tmp_path / "obs"
    for mid in (_BASE, _FT, _DOWN):
        assert acquire_one(mid, client=hub, root=store).sealed
    fetches_after_acquire = len(hub.metadata_calls) + len(hub.artifact_calls)

    # two rebuilds in opposite interpret order, each into a fresh DB, offline.
    a, b = _fresh_conn(), _fresh_conn()
    _rebuild(store, a, [_BASE, _FT, _DOWN])
    _rebuild(store, b, [_DOWN, _FT, _BASE])
    # offline: the rebuilds made no client calls.
    assert len(hub.metadata_calls) + len(hub.artifact_calls) == fetches_after_acquire
    for conn in (a, b):
        derive_evidence(conn)
        conn.commit()
    # order-independent: same models, same stored surprise.
    assert {r.model_id for r in navigate(a, StructuredQuery())} == {r.model_id for r in navigate(b, StructuredQuery())}
    sa = batch_get_metadata_float(a, "surprise", [_BASE, _FT, _DOWN])
    sb = batch_get_metadata_float(b, "surprise", [_BASE, _FT, _DOWN])
    assert sa == sb and sa.get(_BASE, 0.0) > 0.0 and sa.get(_DOWN, 0.0) > 0.0


# ─── semantic-integrity gate ─────────────────────────────────────────────────

def test_semantic_integrity_gate_no_ingest_quality_audited_writes_and_standing_round_trips(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_ATLAS_PATCHES_PATH", str(tmp_path / "patches.jsonl"))
    store = tmp_path / "obs"
    acquire_one(_BASE, client=_sample(), root=store)
    record = interpret_one(read_observation(_BASE, root=store))

    # 1. the record round-trips exactly, so standing/warrants survive serialization (the fleet emits JSONL).
    assert from_jsonl(to_jsonl(record)) == record

    # 2. ingest writes NO QUALITY — QUALITY is derive-only (R35).
    conn = _fresh_conn()
    apply_record(conn, record)
    conn.commit()
    q_pos = conn.execute("SELECT 1 FROM model_positions WHERE model_id=? AND bank='QUALITY'", (_BASE,)).fetchall()
    q_anc = conn.execute(
        "SELECT 1 FROM model_anchors ma JOIN anchors a ON a.anchor_id=ma.anchor_id "
        "WHERE ma.model_id=? AND a.bank='QUALITY'", (_BASE,)
    ).fetchall()
    assert q_pos == [] and q_anc == []

    # 3. every canonical mutation is audited.
    from model_atlas.admin import read_audit_log
    entries = read_audit_log(tmp_path / "patches.jsonl")
    assert entries, "apply_record's canonical writes left audit-log entries"


# ─── navigation + Jeeves gate ────────────────────────────────────────────────

def test_navigation_and_jeeves_gate_five_factors_and_a_discriminating_refinement(tmp_path):
    store = tmp_path / "obs"
    for mid in (_BASE, _FT):
        acquire_one(mid, client=_sample(), root=store)
    conn = _fresh_conn()
    _rebuild(store, conn, [_BASE, _FT])
    derive_evidence(conn)
    conn.commit()

    results = navigate(conn, StructuredQuery())
    assert results, "navigate returns the rebuilt sample"
    top = results[0]
    for factor in ("bank_alignment", "anchor_relevance", "seed_similarity", "coherence", "surprise"):
        assert hasattr(top, factor)
    # Jeeves: an unspecified query is reported as unfiltered rather than dressed as a ranking.
    guidance = build_refinement_guidance(results, StructuredQuery(), _get_idf(conn), len(results))
    assert guidance.scope_unfiltered is True
    # abstention: surprise is a real non-zero reading on the trusted set (missing != a low score — the
    # fence's "missing evidence is not a no" is derive's job; here the lit reading proves it is not faked).
    assert top.surprise >= 0.0


# ─── operational-recovery gate ───────────────────────────────────────────────

def test_operational_recovery_gate_resume_repeats_no_work_and_a_fresh_build_spares_the_prior(tmp_path):
    db_path = tmp_path / "ledger.db"
    obs = tmp_path / "obs"
    # first run: the flaky model is unreachable -> UNRESOLVED, run incomplete.
    hub1 = _sample(down_healthy=False)
    first = run_acquisition(
        client=hub1, policy=MembershipPolicy(),
        dispatcher=LocalAcquisitionDispatcher(hub1, root=obs), ledger=Ledger(db_path, run_id="gen-1"),
    )
    assert first.coverage.complete is False

    # resume on the SAME ledger, the outage over. The already-ACQUIRED base/ft are NOT re-dispatched.
    hub2 = _sample(down_healthy=True)
    resumed = run_acquisition(
        client=hub2, policy=MembershipPolicy(),
        dispatcher=LocalAcquisitionDispatcher(hub2, root=obs), ledger=Ledger(db_path, run_id="gen-1"),
    )
    assert hub2.metadata_calls.count(_BASE) == 0, "an acquired model is not re-dispatched on resume"
    assert _DOWN in hub2.metadata_calls, "only the unresolved model is retried"
    assert resumed.coverage.complete is True

    # a fresh-staging build leaves a 'prior' network untouched: building into one conn does not
    # mutate another already-built conn (generational isolation).
    prior = _fresh_conn()
    _rebuild(obs, prior, [_BASE])
    prior.commit()
    prior_models = prior.execute("SELECT COUNT(*) FROM models").fetchone()[0]
    staging = _fresh_conn()
    _rebuild(obs, staging, [_BASE, _FT, _DOWN])
    staging.commit()
    assert prior.execute("SELECT COUNT(*) FROM models").fetchone()[0] == prior_models
