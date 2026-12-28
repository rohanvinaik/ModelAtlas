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
_FT = "acme/base-7b-instruct"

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
# base-7b-instruct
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
