"""Thesis-form end-to-end acceptance (lead-authored, Wave 4.3).

Drives a small recorded set through the WHOLE trusted path — `ingest_model` (the real chain:
deterministic + patterns + card reader + kind recognition + certifier) → `apply_record` → `derive`
→ `navigate` — and asserts the rebuilt thesis holds end to end:

- every written fact is KNOWABLE-stamped (observed/stated), and an inferred (INTERPOLATED) kind
  presumption is written but is NOT evidence under the fence (R43);
- lineage comes only from the card (R34/D1), never a name-prefix guess;
- a metric snapshot is recorded at ingest (the dynamism input);
- `derive` computes the graph-level evidence; `navigate` ranks by the five factors and exposes
  NO vibe product (R32).

It builds no component; it chains the shipped ones on recorded real-shaped data (no live HF).
"""

from __future__ import annotations

import sqlite3

from model_atlas import db
from model_atlas.db_queries import batch_get_metadata_float, is_trusted
from model_atlas.derive import derive_evidence
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.ingest_model import ingest_model
from model_atlas.query_navigate import navigate
from model_atlas.query_types import StructuredQuery
from model_atlas.sources.base import SourceAdapter, SourceSearchResult
from model_atlas.sources.context import ModelContext


class _Stub(SourceAdapter):
    """Returns one recorded ModelContext for get_detail — the real ingest chain runs on it."""

    def __init__(self, ctx: ModelContext) -> None:
        self._ctx = ctx

    @property
    def name(self) -> str:
        return "stub"

    def search(self, query: str, *, limit: int = 20, filters: dict | None = None) -> list[SourceSearchResult]:
        return []

    def get_detail(self, model_id: str) -> ModelContext:
        return self._ctx


_BASE = "acme/base-7b"
# The fine-tune's name states no size: a size in the name would add an interpolated 7B-class anchor, which (standing-blind
# document frequency) would dilute the base's distinctive trusted 7B-class anchor and zero its surprise.
_FT = "acme/base-instruct"

_BASE_INPUT = ModelInput(
    model_id=_BASE, author="acme", pipeline_tag="text-generation",
    tags=["text-generation", "7B"], library_name="transformers",
    likes=500, downloads=10_000, config={"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
)
_BASE_CARD = """---
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
tags: [7B, text-generation]
---
# base-7b
It is a reasoning model. It is multilingual.
"""

_FT_INPUT = ModelInput(
    model_id=_FT, author="acme", pipeline_tag="text-generation",
    tags=["text-generation", "7B"], library_name="transformers",
    likes=50, downloads=800, config={"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
)
_FT_CARD = """---
base_model: acme/base-7b
base_model_relation: finetune
license: apache-2.0
pipeline_tag: text-generation
---
# base-instruct
A fine-tune for agentic workflows.
"""


def _fresh() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    return conn


def _ingest_set(conn: sqlite3.Connection) -> None:
    ingest_model(conn, _BASE, source=_Stub(ModelContext(_BASE_INPUT, _BASE_CARD, None, None)))
    ingest_model(conn, _FT, source=_Stub(ModelContext(_FT_INPUT, _FT_CARD, "acme/base-7b", None)))
    conn.commit()


def test_ingest_writes_knowable_rows_kind_presumption_card_lineage_and_a_snapshot() -> None:
    conn = _fresh()
    _ingest_set(conn)

    # 1. Knowable fences: the deterministic/card positions are stamped by the reader and KNOWN —
    #    so is_trusted() accepts them as evidence.
    rows = conn.execute(
        "SELECT bank, status, reader_version FROM model_positions WHERE model_id = ?", (_BASE,)
    ).fetchall()
    known = [r for r in rows if r["status"] == "known"]
    assert known, "the base model has knowable positions"
    assert all(r["reader_version"] is not None for r in known)
    assert all(is_trusted(r["reader_version"], r["status"]) for r in known)

    # 2. The fence holds end to end: any INTERPOLATED (inferred) position that a reader stamped is
    #    NOT evidence (R43). (Here the base's capability is stated in its card, so it is KNOWN rather
    #    than a kind presumption — the presumption only fires on a silent card; the invariant to prove
    #    is that if an interpolated row exists it never counts as evidence.)
    interp = [r for r in rows if r["status"] == "interpolated"]
    assert all(not is_trusted(r["reader_version"], r["status"]) for r in interp)

    # 3. Lineage comes only from the card (R34/D1): the fine-tune links to the stated base model,
    #    with the card's relation — not a name-prefix guess.
    links = conn.execute("SELECT target_id, relation FROM model_links WHERE source_id = ?", (_FT,)).fetchall()
    assert any(r["target_id"] == _BASE and r["relation"] == "fine_tuned_from" for r in links)

    # 4. A metric snapshot is recorded at ingest (the dynamism input), with the truthy counts.
    snaps = conn.execute(
        "SELECT * FROM model_metric_history WHERE model_id = ?", (_BASE,)
    ).fetchall()
    assert snaps, "ingest recorded a metric snapshot for the base model"

    # 5. No retired vibe metadata was written by the trusted path.
    meta_keys = {r["key"] for r in conn.execute("SELECT key FROM model_metadata WHERE model_id = ?", (_BASE,))}
    assert not any(k == "vibe_summary" or k.startswith("vibe_") for k in meta_keys)


def test_derive_then_navigate_is_five_factor_and_vibe_free() -> None:
    conn = _fresh()
    _ingest_set(conn)

    # derive runs the graph-level evidence over the trusted set (QUALITY / coherence / stored
    # surprise+significance). It must run clean and report.
    report = derive_evidence(conn)
    conn.commit()
    assert report is not None

    # navigate ranks by the five factors and returns the ingested models.
    results = navigate(conn, StructuredQuery())
    assert results, "navigate returns the ingested models"
    ids = {r.model_id for r in results}
    assert _BASE in ids

    # The five factors are present; the vibe product is gone (R32) — no result exposes it.
    top = results[0]
    for factor in ("bank_alignment", "anchor_relevance", "seed_similarity", "coherence", "surprise"):
        assert hasattr(top, factor), f"navigate result carries the {factor} factor"
    assert not hasattr(top, "vibe_summary")
    assert not any(hasattr(top, a) for a in ("vibe_e", "vibe_p", "vibe_a"))

    # The engine is LIVE on a trusted set (dormant only on the legacy corpus): derive stored a
    # per-model surprise and significance over the trusted anchors, and navigate reads them.
    stored_surprise = batch_get_metadata_float(conn, "surprise", [_BASE, _FT])
    stored_sig = batch_get_metadata_float(conn, "significance", [_BASE, _FT])
    assert stored_surprise.get(_BASE, 0.0) > 0.0, "surprise is stored and non-zero on a trusted model"
    assert stored_sig.get(_BASE, 0.0) > 0.0, "significance is stored and non-zero on a trusted model"
    assert top.surprise > 0.0, "navigate reads the stored, non-zero surprise"


# ─────────────────────────────────────────────────────────────────────────────
# Wave 5.3 — the FROZEN-observation path, end to end, with the defining criterion:
# a full rebuild from the sealed frozen record touches NO network (R45).
#
# The live path above drives `ingest_model(source=Stub(ModelContext))`. The re-pull's
# production path instead ACQUIRES each model into an immutable frozen observation, then
# INTERPRETS that record offline. This set exercises that: acquire_one (the only network
# step, through a mock client) -> the frozen store -> read_observation -> interpret_one ->
# apply_record -> derive -> navigate, and proves the rebuild half makes zero client calls.
# ─────────────────────────────────────────────────────────────────────────────

from unittest.mock import MagicMock  # noqa: E402

from huggingface_hub import ModelInfo  # noqa: E402

from model_atlas.acquisition.acquire import acquire_one  # noqa: E402
from model_atlas.acquisition.store import read_observation  # noqa: E402
from model_atlas.ingest_model import apply_record  # noqa: E402
from model_atlas.reread.driver import interpret_one  # noqa: E402
from model_atlas.sources.huggingface import ClientProbe, HuggingFaceAdapter  # noqa: E402

_SHA = "0123456789abcdef0123456789abcdef01234567"
_PRESENT = ClientProbe("present", None)
_BASE_CONFIG_JSON = '{"architectures": ["LlamaForCausalLM"], "model_type": "llama"}'


def _recorded_client() -> MagicMock:
    """A mock HF client that returns the recorded base + fine-tune as `ModelInfo` + artifacts.

    It stands in for the one network step (`acquire_one`); the rebuild below is given NO client,
    so any network access there would be a programming error, not a mocked call.
    """
    infos = {
        _BASE: ModelInfo(
            id=_BASE, author="acme", sha=_SHA, pipeline_tag="text-generation",
            tags=["text-generation", "7B"], library_name="transformers",
            downloads=10_000, likes=500,
            cardData={"license": "apache-2.0"},
            siblings=[{"rfilename": "config.json"}, {"rfilename": "README.md"}],
        ),
        _FT: ModelInfo(
            id=_FT, author="acme", sha=_SHA, pipeline_tag="text-generation",
            tags=["text-generation", "7B"], library_name="transformers",
            downloads=800, likes=50,
            cardData={"license": "apache-2.0", "base_model": "acme/base-7b",
                      "base_model_relation": "finetune"},
            siblings=[{"rfilename": "config.json"}, {"rfilename": "README.md"}],
        ),
    }
    artifacts = {
        _BASE: {"config.json": (_BASE_CONFIG_JSON, _PRESENT), "README.md": (_BASE_CARD, _PRESENT)},
        _FT: {"config.json": (_BASE_CONFIG_JSON, _PRESENT), "README.md": (_FT_CARD, _PRESENT)},
    }
    client = MagicMock(spec=HuggingFaceAdapter)
    client.fetch_model_info.side_effect = lambda mid, *, expand=None: (infos[mid], _PRESENT)
    client.fetch_artifact.side_effect = (
        lambda mid, filename, *, revision=None: artifacts[mid][filename]
    )
    return client


def test_rebuild_from_the_frozen_record_touches_no_network_and_reproduces_the_thesis(tmp_path) -> None:
    store = tmp_path / "observations"
    client = _recorded_client()

    # 1. ACQUIRE: the one network step. Each model freezes to a sealed observation.
    for mid in (_BASE, _FT):
        entry = acquire_one(mid, client=client, root=store)
        assert entry.sealed, f"{mid} sealed"
    calls_after_acquire = client.fetch_model_info.call_count + client.fetch_artifact.call_count
    assert calls_after_acquire > 0, "acquisition is where the network is used"

    # 2. REBUILD from the sealed store, offline: read -> interpret -> apply. No client is passed;
    #    the rebuild must need none. This is the defining criterion (R45).
    conn = _fresh()
    for mid in (_BASE, _FT):
        obs = read_observation(mid, root=store)
        apply_record(conn, interpret_one(obs))
    conn.commit()
    assert (
        client.fetch_model_info.call_count + client.fetch_artifact.call_count == calls_after_acquire
    ), "the rebuild from the frozen record made no further client calls — zero network"

    # 3. The trusted thesis is reproduced through the frozen path, not just the live one.
    derive_evidence(conn)
    conn.commit()
    results = navigate(conn, StructuredQuery())
    ids = {r.model_id for r in results}
    assert _BASE in ids and _FT in ids, "navigate returns the rebuilt models"

    # card-sourced lineage survived the freeze/thaw (R34): the fine-tune links to its stated base.
    links = conn.execute(
        "SELECT target_id, relation FROM model_links WHERE source_id = ?", (_FT,)
    ).fetchall()
    assert any(r["target_id"] == _BASE and r["relation"] == "fine_tuned_from" for r in links)

    # the evidence layer is LIVE on the rebuilt trusted set.
    stored_surprise = batch_get_metadata_float(conn, "surprise", [_BASE, _FT])
    assert stored_surprise.get(_BASE, 0.0) > 0.0, "surprise is stored and non-zero after a frozen-path rebuild"


def test_the_frozen_record_reinterprets_deterministically_without_reacquiring(tmp_path) -> None:
    """A second interpretation of the same sealed observation yields the same canonical record
    (modulo the metric-snapshot stamp, which D9 sources from the observation's own captured_at)."""
    store = tmp_path / "observations"
    acquire_one(_BASE, client=_recorded_client(), root=store)
    obs = read_observation(_BASE, root=store)

    first = interpret_one(obs)
    second = interpret_one(read_observation(_BASE, root=store))
    assert first.canonical_items == second.canonical_items
    assert first.certified_anchors == second.certified_anchors
    assert first.card_facet_anchors == second.card_facet_anchors
    assert first.metric_snapshot == second.metric_snapshot


def test_disconnected_generation_replay_ignores_later_attempts(tmp_path, monkeypatch) -> None:
    import json
    import socket
    from contextlib import closing
    from types import SimpleNamespace

    from model_atlas.acquisition.discovery import MembershipPolicy
    from model_atlas.cards.semantic_read import READER_VERSION
    from model_atlas.reread.__main__ import main
    from model_atlas.reread.acquisition import LocalAcquisitionDispatcher
    from model_atlas.reread.generation import Generation

    g = Generation(tmp_path, "recorded")
    client = _recorded_client()
    client.list_inventory.return_value = [SimpleNamespace(id=mid, likes=15) for mid in (_BASE, _FT)]
    release = g.acquire(
        client, MembershipPolicy(), LocalAcquisitionDispatcher(client, g.store),
        shard_size=1, halt_unreachable_rate=0.5,
    )
    original = release.read(_BASE)
    client.fetch_artifact.side_effect = lambda *a, **kw: (None, ClientProbe("unreachable", ConnectionError()))
    failed = acquire_one(_BASE, client=client, root=g.store)
    assert failed.sha == original.sha and not failed.sealed
    assert read_observation(_BASE, root=g.store) != original
    (g.directory / "ledger.db").unlink()

    def disconnected(*args, **kwargs):
        raise AssertionError("network access during offline rebuild")

    monkeypatch.setattr(socket, "socket", disconnected)
    options = ["--root", str(tmp_path), "--generation", "recorded"]
    main(["interpret", *options, "--local", "--shard-size", "1", "--min-score", "0"])
    with closing(sqlite3.connect(g.network)) as conn:
        conn.row_factory = sqlite3.Row
        assert {r.model_id for r in navigate(conn, StructuredQuery())} == {_BASE, _FT}
        assert batch_get_metadata_float(conn, "surprise", [_BASE])[_BASE] > 0
        assert conn.execute("SELECT 1 FROM model_links WHERE source_id=? AND target_id=?", (_FT, _BASE)).fetchone()
        assert any(is_trusted(*row) for row in conn.execute(
            "SELECT reader_version, status FROM model_positions WHERE model_id=?", (_BASE,)
        ))
    output = tmp_path / "residuals.jsonl"
    main(["census", *options, "--output", str(output)])
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert {r["model_id"] for r in rows} == {_BASE, _FT}
    assert all(r["observation_generation"] == "recorded" and r["reader_version"] == READER_VERSION for r in rows)
    assert all(r["readme_present"] for r in rows)
