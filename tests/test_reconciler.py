"""Tests for the JSONL reconciler primitive."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas.admin import PatchError, read_audit_log
from model_atlas.cell import POS
from model_atlas.cross_bank_coherence import decompose, present_by_bank
from model_atlas.db_queries import is_trusted
from model_atlas.graph import load_graph
from model_atlas.reconciler import (
    ReconcileStats,
    RetractStats,
    ensure_reconciler_schema,
    is_card_sourced,
    reconcile_file,
    reconcile_items,
    retract_absent_card_rows,
)


@pytest.fixture
def file_conn(tmp_path: Path):
    db_path = tmp_path / "test_network.db"
    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    db.init_db(connection)
    # Direct SQL setup: the fixture writes no audit line.
    connection.execute(
        "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
        (
            "meta-llama/Llama-3.1-8B-Instruct",
            "meta-llama",
            "huggingface",
            "Llama-3.1-8B-Instruct",
        ),
    )
    connection.commit()
    yield connection
    connection.close()


@pytest.fixture
def audit_log(tmp_path: Path) -> Path:
    return tmp_path / "patches.jsonl"


def _write_jsonl(path: Path, items: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")


# --- Schema bootstrap ---


def test_ensure_schema_creates_table(file_conn):
    ensure_reconciler_schema(file_conn)
    row = file_conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='reconciler_processed'"
    ).fetchone()
    assert row is not None


def test_ensure_schema_idempotent(file_conn):
    ensure_reconciler_schema(file_conn)
    ensure_reconciler_schema(file_conn)
    # No error; table still has expected shape
    cols = {row[1] for row in file_conn.execute("PRAGMA table_info(reconciler_processed)")}
    assert {"line_hash", "source_file", "processed_at"} <= cols


# --- Insert path ---


def test_reconcile_inserts_new_row(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "new_models.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen", "source": "huggingface", "display_name": "Qwen2.5-Coder-1.5B"},
            "host": "macpro",
            "source_url": "https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B",
            "captured_at": "2026-05-16T10:00:00Z",
        },
    ])

    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()

    assert stats.lines_seen == 1
    assert stats.inserts == 1
    assert stats.patches == 0
    assert stats.errors == []

    row = file_conn.execute(
        "SELECT author FROM models WHERE model_id = ?", ("Qwen/Qwen2.5-Coder-1.5B",)
    ).fetchone()
    assert row["author"] == "Qwen"

    entries = read_audit_log(audit_log)
    assert len(entries) == 1
    assert entries[0]["op"] == "insert"
    assert "host=macpro" in entries[0]["reason"]
    assert "captured_at=2026-05-16T10:00:00Z" in entries[0]["reason"]


# --- Patch path ---


def test_reconcile_patches_existing_row(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "patch.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "meta-llama/Llama-3.1-8B-Instruct"},
            "row": {"author": "Meta", "display_name": "Llama 3.1 8B Instruct"},
            "host": "macpro",
            "source_url": "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct",
            "captured_at": "2026-05-16T10:00:00Z",
        },
    ])

    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()

    assert stats.inserts == 0
    assert stats.patches == 1
    assert stats.unchanged == 0

    row = file_conn.execute(
        "SELECT author, display_name FROM models WHERE model_id = ?",
        ("meta-llama/Llama-3.1-8B-Instruct",),
    ).fetchone()
    assert row["author"] == "Meta"
    assert row["display_name"] == "Llama 3.1 8B Instruct"

    entries = read_audit_log(audit_log)
    # Two patches: author, display_name. Both share the reconciler reason.
    assert len(entries) == 2
    assert {e["field"] for e in entries} == {"author", "display_name"}


def test_reconcile_unchanged_no_patch(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "unchanged.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "meta-llama/Llama-3.1-8B-Instruct"},
            "row": {"author": "meta-llama"},  # same as current
            "host": "macpro",
            "source_url": "https://huggingface.co/...",
            "captured_at": "2026-05-16T10:00:00Z",
        },
    ])

    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()

    assert stats.patches == 0
    assert stats.unchanged == 1
    # No audit entries written
    assert not audit_log.exists() or read_audit_log(audit_log) == []


# --- Idempotency ---


def test_replay_same_file_is_noop(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "data.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen"},
            "captured_at": "2026-05-16T10:00:00Z",
        },
    ])
    stats1 = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    assert stats1.inserts == 1

    stats2 = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    assert stats2.lines_skipped_processed == 1
    assert stats2.inserts == 0
    assert stats2.patches == 0
    # Only the first run's audit entry should exist
    assert len(read_audit_log(audit_log)) == 1


def test_different_captured_at_is_new_hash(tmp_path, file_conn, audit_log):
    """Different captured_at on otherwise-identical content yields a different
    line-hash, but the reconciler should produce no diffs (unchanged)."""
    item1 = {
        "op": "upsert",
        "table": "models",
        "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
        "row": {"author": "Qwen"},
        "captured_at": "2026-05-16T10:00:00Z",
    }
    item2 = dict(item1, captured_at="2026-05-17T10:00:00Z")
    jsonl = tmp_path / "tick.jsonl"
    _write_jsonl(jsonl, [item1, item2])

    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    assert stats.lines_seen == 2
    assert stats.lines_skipped_processed == 0
    assert stats.inserts == 1   # first one creates the row
    assert stats.unchanged == 1  # second sees the row exists, no field diff


# --- Dry-run ---


def test_dry_run_no_writes(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "plan.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen"},
            "captured_at": "2026-05-16T10:00:00Z",
        },
    ])
    stats = reconcile_file(jsonl, file_conn, apply=False, audit_log_path=audit_log)
    assert stats.inserts == 1  # would insert
    # No row written
    assert (
        file_conn.execute(
            "SELECT 1 FROM models WHERE model_id = ?", ("Qwen/Qwen2.5-Coder-1.5B",)
        ).fetchone()
        is None
    )
    # No processed-marking either (replay would re-plan)
    assert (
        file_conn.execute("SELECT COUNT(*) FROM reconciler_processed").fetchone()[0]
        == 0
    )


# --- Validation / error paths ---


def test_non_canonical_table_rejected(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "bad.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "upsert",
            "table": "model_metadata",
            "key": {"model_id": "x", "key": "y"},
            "row": {"value": "z"},
        },
    ])
    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    assert stats.inserts == 0
    assert stats.lines_skipped_malformed == 1
    assert any("not canonical" in e for e in stats.errors)


def test_malformed_json_skipped(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "broken.jsonl"
    jsonl.write_text("not json at all\n", encoding="utf-8")
    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    assert stats.lines_skipped_malformed == 1
    assert any("JSON decode" in e for e in stats.errors)


def test_patch_op_against_missing_row_errors(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "patch_missing.jsonl"
    _write_jsonl(jsonl, [
        {
            "op": "patch",
            "table": "models",
            "key": {"model_id": "missing/model"},
            "row": {"author": "x"},
        },
    ])
    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    assert stats.errors
    assert any("no row" in e for e in stats.errors)


def test_empty_lines_skipped(tmp_path, file_conn, audit_log):
    jsonl = tmp_path / "blanks.jsonl"
    jsonl.write_text("\n\n\n", encoding="utf-8")
    stats = reconcile_file(jsonl, file_conn, apply=True, audit_log_path=audit_log)
    assert stats.lines_seen == 0


# --- ReconcileStats shape ---


def test_stats_is_a_dataclass():
    s = ReconcileStats(file="x")
    assert s.file == "x"
    assert s.lines_seen == 0
    assert s.errors == []


# --- reconcile_items (in-memory) ---


def test_reconcile_items_inserts(file_conn, audit_log):
    items = [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen", "source": "huggingface", "display_name": "Q"},
        }
    ]
    stats = reconcile_items(items, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    assert stats.inserts == 1
    assert stats.errors == []
    row = file_conn.execute(
        "SELECT author FROM models WHERE model_id = ?", ("Qwen/Qwen2.5-Coder-1.5B",)
    ).fetchone()
    assert row["author"] == "Qwen"


def test_reconcile_items_no_line_hash_tracking(file_conn, audit_log):
    """Replaying the same items should re-do the work (no file means no dedup).

    For in-memory flows, idempotency is the caller's responsibility — the
    typical pattern is "build items once, apply once."
    """
    items = [
        {
            "op": "upsert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen"},
        }
    ]
    reconcile_items(items, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    stats2 = reconcile_items(items, file_conn, apply=True, audit_log_path=audit_log)
    file_conn.commit()
    # Second pass: row exists, no field diff → unchanged
    assert stats2.inserts == 0
    assert stats2.unchanged == 1


def test_reconcile_items_uses_source_label(file_conn, audit_log):
    items = [
        {
            "op": "insert",
            "table": "models",
            "key": {"model_id": "Qwen/Qwen2.5-Coder-1.5B"},
            "row": {"author": "Qwen"},
        }
    ]
    stats = reconcile_items(
        items, file_conn, apply=True, audit_log_path=audit_log,
        source_label="extract_and_store",
    )
    file_conn.commit()
    assert stats.file == "extract_and_store"
    from model_atlas.admin import read_audit_log
    entries = read_audit_log(audit_log)
    assert any("extract_and_store" in e["reason"] for e in entries)


def test_reconcile_items_validates_each(file_conn, audit_log):
    items = [
        {"op": "insert", "table": "models", "key": {"model_id": "a/b"}, "row": {"author": "a"}},
        {"op": "insert", "table": "model_metadata", "key": {"x": 1}, "row": {"v": 1}},  # not canonical
    ]
    stats = reconcile_items(items, file_conn, apply=True, audit_log_path=audit_log)
    assert stats.inserts == 1
    assert stats.lines_skipped_malformed == 1
    assert any("not canonical" in e for e in stats.errors)


# --- T-Enc2: retraction on re-read (R36) -------------------------------------------------
#
# A re-read card's items are built here as `cards.encode` shapes them. Positions, links and cells
# go through `reconcile_items`; card anchors go through `admin.ensure_anchor` and `link_anchor`,
# because `model_anchors` is not a canonical table.

MODEL = "org/child"
BASE = "org/base"
CAPTURED = "2026-12-27T00:00:00Z"


@pytest.fixture
def retract_conn(conn):
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "org", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": BASE, "author": "org", "source": "huggingface", "display_name": BASE.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    return conn


def _position(bank, *, sign=1, depth=1, status="known", reader_version="frontmatter:1"):
    return {
        "op": "upsert",
        "table": "model_positions",
        "key": {"model_id": MODEL, "bank": bank},
        "row": {
            "path_sign": sign,
            "path_depth": depth,
            "path_nodes": "[]",
            "zero_state": "",
            "confidence": 1.0,
            "evidence": f"card:{bank}",
            "status": status,
            "resolution": "resolved",
            "reader_version": reader_version,
        },
        "host": "card_encode",
        "captured_at": CAPTURED,
    }


def _cell(bank, *, layer="known", mask=format(POS, "x"), reader_version="frontmatter:1"):
    return {
        "op": "upsert",
        "table": "model_position_cells",
        "key": {"model_id": MODEL, "bank": bank, "layer": layer},
        "row": {"mask": mask, "warrant": "[]", "reader_version": reader_version},
        "host": "card_encode",
        "captured_at": CAPTURED,
    }


def _link(target, *, relation="fine_tuned_from", source=MODEL, reader_version="frontmatter:1"):
    return {
        "op": "upsert",
        "table": "model_links",
        "key": {"source_id": source, "target_id": target, "relation": relation},
        "row": {
            "weight": 1.0,
            "reader_version": reader_version,
            "status": "known",
            "resolution": "resolved",
            "warrant": "[]",
        },
        "host": "card_encode",
        "captured_at": CAPTURED,
    }


def _anchor_item(label):
    return {
        "op": "upsert",
        "table": "model_anchors",
        "key": {"model_id": MODEL, "anchor_label": label, "bank": "CAPABILITY"},
        "row": {"weight": 1.0, "status": "known", "resolution": "resolved", "warrant": "[]"},
        "host": "card_encode",
        "captured_at": CAPTURED,
    }


def _link_anchor(conn, label, *, status="known", reader_version="frontmatter:1"):
    aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, MODEL, aid, status=status, reader_version=reader_version)
    return aid


def _apply(conn, items, log):
    stats = reconcile_items(items, conn, apply=True, audit_log_path=log)
    assert stats.errors == []
    return stats


def _position_status(conn, bank):
    row = conn.execute(
        "SELECT status, reader_version FROM model_positions WHERE model_id = ? AND bank = ?",
        (MODEL, bank),
    ).fetchone()
    return row["status"], row["reader_version"]


def _superseded_entries(log):
    return [e for e in read_audit_log(log) if e.get("new_value") == "superseded"]


def test_a_dropped_card_position_is_superseded_kept_and_audited(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(retract_conn, [_position("EFFICIENCY"), _position("ARCHITECTURE")], log)

    stats = retract_absent_card_rows(
        retract_conn, MODEL, [_position("ARCHITECTURE")], audit_log_path=log
    )

    assert stats == RetractStats(positions=1)
    assert _position_status(retract_conn, "EFFICIENCY") == ("superseded", "frontmatter:1")
    assert _position_status(retract_conn, "ARCHITECTURE") == ("known", "frontmatter:1")
    entries = _superseded_entries(log)
    assert len(entries) == 1
    assert entries[0]["table"] == "model_positions"
    assert entries[0]["field"] == "status"
    assert entries[0]["key"] == {"model_id": MODEL, "bank": "EFFICIENCY"}
    assert entries[0]["old_value"] == "known"


def test_the_retraction_commits_nothing_itself(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(retract_conn, [_position("EFFICIENCY")], log)
    retract_conn.commit()

    retract_absent_card_rows(retract_conn, MODEL, [], audit_log_path=log)
    retract_conn.rollback()

    assert _position_status(retract_conn, "EFFICIENCY") == ("known", "frontmatter:1")


def test_a_second_retraction_of_the_same_absence_changes_and_audits_nothing(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(retract_conn, [_position("EFFICIENCY")], log)

    first = retract_absent_card_rows(retract_conn, MODEL, [], audit_log_path=log)
    audited_after_first = len(_superseded_entries(log))
    second = retract_absent_card_rows(retract_conn, MODEL, [], audit_log_path=log)

    assert first == RetractStats(positions=1)
    assert second == RetractStats()
    assert len(_superseded_entries(log)) == audited_after_first == 1


def test_the_same_card_ingested_twice_retracts_nothing_and_keeps_one_fact_per_key(
    retract_conn, tmp_path
):
    log = tmp_path / "patches.jsonl"
    card = [_position("EFFICIENCY"), _position("ARCHITECTURE"), _link(BASE), _cell("EFFICIENCY")]
    _apply(retract_conn, card, log)
    _apply(retract_conn, card, log)

    assert retract_absent_card_rows(retract_conn, MODEL, card, audit_log_path=log) == RetractStats()
    assert _superseded_entries(log) == []
    count = retract_conn.execute(
        "SELECT COUNT(*) FROM model_positions WHERE model_id = ?", (MODEL,)
    ).fetchone()[0]
    assert count == 2


def test_a_changed_value_upserts_to_one_live_fact(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(retract_conn, [_position("EFFICIENCY", sign=-1)], log)
    corrected = [_position("EFFICIENCY", sign=1)]

    _apply(retract_conn, corrected, log)

    assert retract_absent_card_rows(retract_conn, MODEL, corrected, audit_log_path=log) == RetractStats()
    rows = retract_conn.execute(
        "SELECT path_sign, status FROM model_positions WHERE model_id = ? AND bank = 'EFFICIENCY'",
        (MODEL,),
    ).fetchall()
    assert [(r["path_sign"], r["status"]) for r in rows] == [(1, "known")]


def test_a_restated_superseded_fact_is_live_again_through_the_normal_upsert(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(retract_conn, [_position("EFFICIENCY")], log)
    retract_absent_card_rows(retract_conn, MODEL, [], audit_log_path=log)
    assert _position_status(retract_conn, "EFFICIENCY")[0] == "superseded"

    restated = [_position("EFFICIENCY")]
    _apply(retract_conn, restated, log)

    assert retract_absent_card_rows(retract_conn, MODEL, restated, audit_log_path=log) == RetractStats()
    assert _position_status(retract_conn, "EFFICIENCY")[0] == "known"


def test_rows_that_no_card_stamped_are_never_superseded(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    admin.insert_canonical(
        "models",
        {"model_id": "org/other", "author": "org", "source": "huggingface", "display_name": "other"},
        reason="test fixture",
        apply=True,
        conn=retract_conn,
    )
    _apply(
        retract_conn,
        [
            _position("DOMAIN", reader_version="deterministic:1"),
            _position("QUALITY", reader_version="compute_quality:1"),
            _position("TRAINING", reader_version="certifier:1"),
            _position("EFFICIENCY", reader_version="frontmatter:1"),
            _link(BASE, relation="quantized_from", reader_version="deterministic:1"),
            _link("org/other", relation="merged_from", reader_version=None),
            _link(MODEL, source=BASE),  # another model's link into this one: not this model's to retract
        ],
        log,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": MODEL,
            "bank": "CAPABILITY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=retract_conn,
    )  # legacy: no reader_version
    _link_anchor(retract_conn, "deterministic-label", reader_version="deterministic:1")

    stats = retract_absent_card_rows(retract_conn, MODEL, [], audit_log_path=log)

    assert stats == RetractStats(positions=1, links=0, anchors=0)
    assert _position_status(retract_conn, "EFFICIENCY") == ("superseded", "frontmatter:1")
    for bank, reader in (
        ("DOMAIN", "deterministic:1"),
        ("QUALITY", "compute_quality:1"),
        ("TRAINING", "certifier:1"),
        ("CAPABILITY", None),
    ):
        assert _position_status(retract_conn, bank) == ("known", reader)
    links = {
        (r["source_id"], r["target_id"], r["relation"]): r["status"]
        for r in retract_conn.execute("SELECT source_id, target_id, relation, status FROM model_links")
    }
    assert links[(MODEL, BASE, "quantized_from")] == "known"
    assert links[(MODEL, "org/other", "merged_from")] == "known"
    assert links[(BASE, MODEL, "fine_tuned_from")] == "known"
    anchor_status = retract_conn.execute(
        "SELECT status FROM model_anchors WHERE model_id = ?", (MODEL,)
    ).fetchone()[0]
    assert anchor_status == "known"


def test_a_dropped_card_link_is_superseded_keyed_by_target_and_relation(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    admin.insert_canonical(
        "models",
        {"model_id": "org/quant", "author": "org", "source": "huggingface", "display_name": "quant"},
        reason="test fixture",
        apply=True,
        conn=retract_conn,
    )
    _apply(
        retract_conn,
        [_link(BASE, relation="fine_tuned_from"), _link("org/quant", relation="quantized_from")],
        log,
    )

    stats = retract_absent_card_rows(
        retract_conn, MODEL, [_link(BASE, relation="fine_tuned_from")], audit_log_path=log
    )

    assert stats == RetractStats(links=1)
    statuses = {
        (r["target_id"], r["relation"]): r["status"]
        for r in retract_conn.execute(
            "SELECT target_id, relation, status FROM model_links WHERE source_id = ?", (MODEL,)
        )
    }
    assert statuses == {
        (BASE, "fine_tuned_from"): "known",
        ("org/quant", "quantized_from"): "superseded",
    }


def test_a_dropped_card_anchor_is_superseded_through_the_db_writer_and_audited(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    dropped = _link_anchor(retract_conn, "dropped-label")
    stated = _link_anchor(retract_conn, "stated-label")

    stats = retract_absent_card_rows(
        retract_conn, MODEL, [_anchor_item("stated-label")], audit_log_path=log
    )

    assert stats == RetractStats(anchors=1)
    statuses = dict(
        retract_conn.execute(
            "SELECT anchor_id, status FROM model_anchors WHERE model_id = ?", (MODEL,)
        ).fetchall()
    )
    assert statuses == {dropped: "superseded", stated: "known"}
    entries = [e for e in read_audit_log(log) if e.get("table") == "model_anchors"]
    assert len(entries) == 1
    assert entries[0]["field"] == "status"
    assert entries[0]["key"] == {"model_id": MODEL, "anchor_id": dropped}
    assert (entries[0]["old_value"], entries[0]["new_value"]) == ("known", "superseded")


def test_supersede_model_anchor_refuses_a_missing_link_and_answers_false_when_repeated(
    retract_conn, tmp_path
):
    log = tmp_path / "patches.jsonl"
    aid = _link_anchor(retract_conn, "label-x")

    assert db.supersede_model_anchor(retract_conn, MODEL, aid, reason="r", audit_log_path=log) is True
    assert db.supersede_model_anchor(retract_conn, MODEL, aid, reason="r", audit_log_path=log) is False
    with pytest.raises(PatchError):
        db.supersede_model_anchor(retract_conn, BASE, aid, reason="r", audit_log_path=log)
    with pytest.raises(PatchError):
        db.supersede_model_anchor(retract_conn, MODEL, aid, reason="   ", audit_log_path=log)


@pytest.mark.parametrize("reader_version", ["frontmatter:1", "prose_claim:1", "kind_presumed:1"])
def test_each_card_rule_family_is_card_sourced(reader_version):
    assert is_card_sourced(reader_version)


@pytest.mark.parametrize(
    "reader_version",
    [
        None,
        "",
        "deterministic:1",
        "compute_quality:1",
        "certifier:1",
        "frontmatter",
        "frontmatterx:1",
        "prose_claimed:1",
        # The card reader's own version label. `encode` never stamps it on a row.
        "card_reader:1",
    ],
)
def test_no_other_reader_version_is_card_sourced(reader_version):
    assert not is_card_sourced(reader_version)


def test_a_retracted_card_fact_stops_counting_as_evidence_in_every_reader(retract_conn, tmp_path):
    log = tmp_path / "patches.jsonl"
    _apply(
        retract_conn,
        [_position("EFFICIENCY"), _cell("EFFICIENCY"), _position("ARCHITECTURE"), _link(BASE)],
        log,
    )
    _link_anchor(retract_conn, "chat")
    # Before the re-read the EFFICIENCY fact counts, and so do the lineage edge and the anchor.
    assert decompose(retract_conn, MODEL).cells["EFFICIENCY"].presence == "known"
    assert BASE in load_graph(retract_conn).neighbors(MODEL)
    assert "anchor:chat" in load_graph(retract_conn).neighbors(MODEL)

    # The re-read card states only ARCHITECTURE: no EFFICIENCY, no base model, no chat facet.
    stats = retract_absent_card_rows(
        retract_conn, MODEL, [_position("ARCHITECTURE")], audit_log_path=log
    )

    # The dropped EFFICIENCY fact's symbolic cell is retracted with it (the cell is part of the fact).
    assert stats == RetractStats(positions=1, links=1, anchors=1, cells=1)
    cell_row = retract_conn.execute(
        "SELECT mask, reader_version FROM model_position_cells WHERE model_id = ? AND bank = 'EFFICIENCY'",
        (MODEL,),
    ).fetchone()
    assert cell_row["mask"] is None and cell_row["reader_version"] == "superseded:card"
    assert not is_card_sourced(cell_row["reader_version"])
    status, reader = _position_status(retract_conn, "EFFICIENCY")
    assert is_trusted(reader, status) is False
    assert decompose(retract_conn, MODEL).cells["EFFICIENCY"].presence == "absent"
    assert "EFFICIENCY" not in present_by_bank({MODEL: decompose(retract_conn, MODEL)})
    graph = load_graph(retract_conn)
    assert BASE not in graph.neighbors(MODEL)
    assert "anchor:chat" not in graph.neighbors(MODEL)
