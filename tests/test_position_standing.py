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
from model_atlas.extraction.primitives import BankPosition
from model_atlas.extraction.deterministic import extract as extract_deterministic
from model_atlas.extraction.patterns import extract as extract_patterns
from model_atlas.extraction.pipeline import _build_canonical_items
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


def test_set_position_stores_status_and_resolution(conn):
    db.insert_model(conn, "m")
    db.set_position(conn, "m", "EFFICIENCY", 1, 2, status="proposed", resolution="partial")
    row = conn.execute(
        "SELECT status, resolution FROM model_positions WHERE model_id='m'"
    ).fetchone()
    assert row["status"] == "proposed"
    assert row["resolution"] == "partial"


def test_set_position_defaults_to_known_and_resolved(conn):
    db.insert_model(conn, "m2")
    db.set_position(conn, "m2", "EFFICIENCY", 0, 0)
    row = conn.execute(
        "SELECT status, resolution FROM model_positions WHERE model_id='m2'"
    ).fetchone()
    assert row["status"] == "known"
    assert row["resolution"] == "resolved"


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


# One case per return site of patterns._detect_lineage: quantized, merge,
# lora/dpo/rlhf/sft, instruct/chat, fine-tune, base-model, and the name-only
# fallback. Every position the extractor returns must be PROPOSED on each.
_LINEAGE_BRANCH_CASES = [
    ("org/model-gguf", ["base_model:quantized:org/base"]),
    ("org/model-merge", ["base_model:merge:org/base"]),
    ("org/model-lora", ["base_model:adapter:org/base"]),
    ("org/model-instruct", ["base_model:finetune:org/base"]),
    ("org/model-x", ["base_model:finetune:org/base"]),
    ("org/model-base", []),
    ("org/model-chat", []),
]


@pytest.mark.parametrize(("model_id", "tags"), _LINEAGE_BRANCH_CASES)
def test_every_pattern_position_is_proposed(model_id, tags):
    pat = extract_patterns(model_id=model_id, tags=tags)
    for bank in ("capability", "compatibility", "lineage", "domain", "training"):
        pos = getattr(pat, bank)
        assert pos.status is Status.PROPOSED, bank
        assert pos.resolution is Resolution.RESOLVED, bank


def test_pipeline_writes_known_and_proposed_statuses():
    inp = ModelInput(
        model_id="org/Model-7B-Instruct",
        author="org",
        pipeline_tag="text-generation",
        tags=["base_model:finetune:org/Model-7B-Base", "code"],
        safetensors_info={"parameters": {"BF16": 7_000_000_000}},
        config={"architectures": ["LlamaForCausalLM"]},
    )
    det = extract_deterministic(inp)
    pat = extract_patterns(
        model_id=inp.model_id,
        author=inp.author,
        tags=inp.tags,
        library_name=inp.library_name,
        pipeline_tag=inp.pipeline_tag,
    )
    items = _build_canonical_items(inp, det, pat, "2026-12-24T00:00:00Z")
    rows = {
        item["key"]["bank"]: item["row"]
        for item in items
        if item["table"] == "model_positions"
    }
    assert {bank: row["status"] for bank, row in rows.items()} == {
        "ARCHITECTURE": "known",
        "EFFICIENCY": "known",
        "QUALITY": "known",
        "CAPABILITY": "proposed",
        "COMPATIBILITY": "proposed",
        "LINEAGE": "proposed",
        "DOMAIN": "proposed",
        "TRAINING": "proposed",
    }
    assert {row["resolution"] for row in rows.values()} == {"resolved"}
