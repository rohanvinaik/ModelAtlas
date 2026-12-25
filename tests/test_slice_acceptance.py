"""Vertical-slice acceptance test (lead-authored).

One card, driven through the REAL chain — front matter → `read_frontmatter` statements →
`encode` canonical items → applied to a fresh DB via the sanctioned paths (`reconcile_items`
for the canonical tables, `db.set_metadata` for Mode-2 held content) → read back. It builds no
new component; it chains the shipped ones to prove the spine and, above all, the knowable
**position vs held-content admission split**: `base_model` becomes a LINEAGE position + link,
`license` becomes recorded metadata and NEVER a bank position (R11).
"""

from __future__ import annotations

import sqlite3

from model_atlas import db
from model_atlas.admin import ensure_anchor
from model_atlas.cards.claims import read_claims
from model_atlas.cards.encode import encode
from model_atlas.cards.frontmatter import read_frontmatter
from model_atlas.reconciler import reconcile_items

_CARD = """---
base_model: meta-llama/Llama-3.1-8B
base_model_relation: finetune
license: apache-2.0
pipeline_tag: text-generation
library_name: transformers
tags:
  - 7B
  - text-generation
---
# My Model

A fine-tune of Llama for general text generation.
"""

_MODEL_ID = "me/my-model"


def _apply(conn: sqlite3.Connection, items: list[dict]) -> None:
    """Route items the way the real caller must: canonical → reconciler, model_metadata → Mode-2
    set_metadata, model_anchors → ensure_anchor (label→id) then the standing-carrying link_anchor."""
    mode2 = {"model_metadata", "model_anchors"}
    reconcile_items([i for i in items if i["table"] not in mode2], conn, apply=True)
    for i in items:
        if i["table"] == "model_metadata":
            db.set_metadata(
                conn, i["key"]["model_id"], i["key"]["key"], i["row"]["value"], i["row"]["value_type"]
            )
        elif i["table"] == "model_anchors":
            anchor_id = ensure_anchor(
                conn, i["key"]["anchor_label"], i["key"]["bank"],
                source="card_encode", reason="prose facet claim",
            )
            db.link_anchor(
                conn, i["key"]["model_id"], anchor_id,
                weight=i["row"]["weight"], status=i["row"]["status"],
                resolution=i["row"]["resolution"], warrant=i["row"]["warrant"],
                reader_version=i["row"]["reader_version"],
            )


def _fresh_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    db.init_db(conn)
    # The primary model entity (what the real ingest inserts first) — the encode emits only the
    # card's facts, not this model's own row.
    reconcile_items(
        [
            {
                "op": "upsert",
                "table": "models",
                "key": {"model_id": _MODEL_ID},
                "row": {"source": "test", "author": "me", "display_name": "my-model"},
                "host": "test",
                "captured_at": "",
            }
        ],
        conn,
        apply=True,
    )
    return conn


def test_slice_front_matter_to_positions_and_the_admission_split() -> None:
    conn = _fresh_db()
    statements = read_frontmatter(_CARD)
    items = encode(_MODEL_ID, statements)
    _apply(conn, items)

    positions = {
        r["bank"]: r
        for r in conn.execute("SELECT * FROM model_positions WHERE model_id = ?", (_MODEL_ID,))
    }
    # Knowable positions, each from a front-matter fact, with the signs the deterministic/authored
    # tables give: a fine-tune is a LINEAGE derivative (+1); 7B is the EFFICIENCY origin (0);
    # text-generation is the CAPABILITY origin (0); transformers is the COMPATIBILITY origin (0).
    assert positions["LINEAGE"]["path_sign"] == 1
    assert positions["EFFICIENCY"]["path_sign"] == 0
    assert positions["CAPABILITY"]["path_sign"] == 0
    assert positions["COMPATIBILITY"]["path_sign"] == 0
    assert all(positions[b]["status"] == "known" for b in positions)

    # THE ADMISSION SPLIT: license is held content, never a position. There is no LICENSE bank, and
    # nothing license-shaped slipped into a position.
    assert "LICENSE" not in positions
    metadata = {
        r["key"]: r["value"]
        for r in conn.execute("SELECT * FROM model_metadata WHERE model_id = ?", (_MODEL_ID,))
    }
    assert metadata["license"] == "apache-2.0"

    # base_model is kept as BOTH a bank position (above) and a link (R12 — lineage keeps both).
    links = conn.execute("SELECT * FROM model_links WHERE source_id = ?", (_MODEL_ID,)).fetchall()
    assert any(
        row["relation"] == "fine_tuned_from" and row["target_id"] == "meta-llama/Llama-3.1-8B"
        for row in links
    )

    # The cell is the source of truth: a warranted ZERO for the 7B origin, POS for the derivative.
    cells = {
        r["bank"]: r
        for r in conn.execute(
            "SELECT * FROM model_position_cells WHERE model_id = ? AND layer = 'known'", (_MODEL_ID,)
        )
    }
    assert cells["EFFICIENCY"]["mask"] == "4"  # ZERO — a measured origin, not "couldn't tell"
    assert cells["LINEAGE"]["mask"] == "1"  # POS
    assert cells["EFFICIENCY"]["warrant"]  # a non-empty JSON warrant (the front-matter provenance)


def test_slice_abstains_when_nothing_is_stated() -> None:
    """A card with no readable front matter writes no positions, cells, links or metadata — the
    abstention that is the rigor, not a wall of default zeros."""
    conn = _fresh_db()
    items = encode(_MODEL_ID, read_frontmatter("# Just a title, no front matter\n"))
    _apply(conn, items)
    assert conn.execute(
        "SELECT COUNT(*) FROM model_positions WHERE model_id = ?", (_MODEL_ID,)
    ).fetchone()[0] == 0
    assert conn.execute(
        "SELECT COUNT(*) FROM model_metadata WHERE model_id = ?", (_MODEL_ID,)
    ).fetchone()[0] == 0


_PROSE_CARD = """---
base_model: meta-llama/Llama-3.1-8B
license: apache-2.0
---
# About

It is a reasoning model. It is multilingual. It is designed for agentic workflows.
It is not quantized. It supports long-context inference.
"""


def test_slice_prose_facets_become_anchors() -> None:
    """The prose capability reader's fits land on the anchor layer: each facet an anchor in its
    bank, weight carrying polarity — a stated facet +1, an explicitly-negated facet -1 — and
    every anchor carrying the prose claim's KNOWN standing and warrant."""
    conn = _fresh_db()
    statements = read_frontmatter(_PROSE_CARD) + read_claims(_PROSE_CARD)[0]
    _apply(conn, encode(_MODEL_ID, statements))

    anchors = {
        (r["label"], r["bank"]): r
        for r in conn.execute(
            "SELECT a.label, a.bank, ma.weight, ma.status, ma.warrant "
            "FROM model_anchors ma JOIN anchors a ON a.anchor_id = ma.anchor_id "
            "WHERE ma.model_id = ?",
            (_MODEL_ID,),
        )
    }
    # Each prose facet is an anchor in ITS bank (aligned to the established vocabulary — multilingual
    # is a DOMAIN anchor, quantized an EFFICIENCY one); a model now carries several, the enrichment.
    assert anchors[("reasoning", "CAPABILITY")]["weight"] == 1.0
    assert anchors[("multilingual", "DOMAIN")]["weight"] == 1.0
    assert anchors[("agentic", "CAPABILITY")]["weight"] == 1.0
    assert anchors[("long-context", "CAPABILITY")]["weight"] == 1.0
    # "It is not quantized." → the facet is kept, weight -1: explicitly lacks it, not absent.
    assert anchors[("quantized", "EFFICIENCY")]["weight"] == -1.0
    # The anchors are warranted KNOWN facts (the author stated them), not guesses.
    assert anchors[("reasoning", "CAPABILITY")]["status"] == "known"
    assert anchors[("reasoning", "CAPABILITY")]["warrant"]
