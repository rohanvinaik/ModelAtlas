"""A bank position carries a `status` and a `resolution`.

Step T-A1 of the ModelAtlas refactor. `status` and `resolution` are the string
carriers for `standing.Status` and `standing.Resolution`. They sit next to
`confidence` and `evidence` and follow the same write and migration path.
"""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas import db
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.extraction.pipeline import _build_canonical_items, build_placement
from model_atlas.extraction.primitives import BankPosition
from model_atlas.sources.context import ModelContext
from model_atlas.standing import Resolution, Status


@pytest.fixture
def legacy(tmp_path):
    """A DB carrying model_positions as it stood before `status` and `resolution`."""
    conn = sqlite3.connect(tmp_path / "legacy.db")
    conn.row_factory = sqlite3.Row
    conn.executescript(
        """
        CREATE TABLE models (model_id TEXT PRIMARY KEY, author TEXT,
                             source TEXT, display_name TEXT);
        CREATE TABLE model_positions (
            model_id TEXT, bank TEXT, path_sign INTEGER, path_depth INTEGER,
            path_nodes TEXT, zero_state TEXT,
            confidence REAL DEFAULT 1.0, evidence TEXT DEFAULT '',
            PRIMARY KEY (model_id, bank));
        CREATE TABLE anchors (anchor_id INTEGER PRIMARY KEY AUTOINCREMENT,
                              label TEXT UNIQUE, bank TEXT, category TEXT,
                              source TEXT DEFAULT 'bootstrap');
        CREATE TABLE model_anchors (model_id TEXT, anchor_id INTEGER,
                                    weight REAL DEFAULT 1.0,
                                    confidence REAL DEFAULT 1.0,
                                    PRIMARY KEY (model_id, anchor_id));
        CREATE TABLE model_links (source_id TEXT, target_id TEXT, relation TEXT,
                                  weight REAL DEFAULT 1.0,
                                  PRIMARY KEY (source_id, target_id, relation));
        INSERT INTO models VALUES ('old/model', 'o', 'huggingface', '');
        INSERT INTO model_positions (model_id, bank, path_sign, path_depth, zero_state)
            VALUES ('old/model', 'EFFICIENCY', 0, 0, '~7B mainstream');
        """
    )
    conn.commit()
    yield conn
    conn.close()


# ── The carrier ───────────────────────────────────────────────────────


def test_positions_carry_status_and_resolution(conn):
    info = {r[1]: r[4] for r in conn.execute("PRAGMA table_info(model_positions)")}
    assert {"status", "resolution"} <= set(info)
    assert info["status"] == "'known'"
    assert info["resolution"] == "'resolved'"


# ── Migration ─────────────────────────────────────────────────────────


def test_migration_defaults_existing_rows_to_known_and_resolved(legacy):
    before = {r[1] for r in legacy.execute("PRAGMA table_info(model_positions)")}
    assert "status" not in before
    assert "resolution" not in before
    db._migrate_schema(legacy)
    row = legacy.execute(
        "SELECT status, resolution FROM model_positions WHERE model_id='old/model'"
    ).fetchone()
    assert row["status"] == "known"
    assert row["resolution"] == "resolved"


# ── Extraction labels its positions (T-A2) ───────────────────────────


def test_bank_position_defaults_to_known_and_resolved():
    pos = BankPosition()
    assert pos.status is Status.KNOWN
    assert pos.resolution is Resolution.RESOLVED


def test_pipeline_writes_known_statuses_through_placement():
    inp = ModelInput(
        model_id="org/Model-7B-Instruct",
        author="org",
        pipeline_tag="text-generation",
        tags=["base_model:finetune:org/Model-7B-Base", "code"],
        safetensors_info={"parameters": {"BF16": 7_000_000_000}},
        config={"architectures": ["LlamaForCausalLM"]},
    )
    captured_at = "2026-12-24T00:00:00Z"
    # Every position comes through placement; the canonical-items helper writes only the model entity.
    assert [item["table"] for item in _build_canonical_items(inp, captured_at)] == ["models"]
    ctx = ModelContext(model_input=inp, card_text="", base_model=None, last_modified=None)
    items = build_placement(ctx, captured_at).items
    rows = {
        item["key"]["bank"]: item["row"]
        for item in items
        if item["table"] == "model_positions"
    }
    # No QUALITY position (derive-only, R35) and no LINEAGE position (the card is the only lineage source, R34).
    assert {bank: row["status"] for bank, row in rows.items()} == {
        "ARCHITECTURE": "known",
        "CAPABILITY": "known",
        "EFFICIENCY": "known",
    }
    assert {row["resolution"] for row in rows.values()} == {"resolved"}
