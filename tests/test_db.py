"""Tests for the SQLite database layer."""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas import admin
from model_atlas import db


def test_init_creates_tables(conn):
    """Schema creation produces all 6 tables."""
    tables = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    names = {t["name"] for t in tables}
    assert "models" in names
    assert "model_positions" in names
    assert "model_links" in names
    assert "anchors" in names
    assert "model_anchors" in names
    assert "model_metadata" in names


def test_bootstrap_anchors(conn):
    """Bootstrap populates the anchor dictionary."""
    count = conn.execute("SELECT COUNT(*) FROM anchors").fetchone()[0]
    assert count > 50  # We bootstrap ~90 anchors


def test_insert_and_get_model(conn):
    """Insert a model and retrieve it with full profile."""
    # Direct SQL setup: the raw writers are retired, so the rows are written as the schema holds them.
    conn.execute(
        "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
        ("test/Model-7B", "test", "huggingface", "Model-7B"),
    )
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, ?, ?, 1.0, '', 'known', 'resolved')""",
        ("test/Model-7B", "ARCHITECTURE", 0, 0, '["decoder-only"]', db.ZERO_STATES["ARCHITECTURE"]),
    )
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, NULL, ?, 1.0, '', 'known', 'resolved')""",
        ("test/Model-7B", "EFFICIENCY", 0, 0, db.ZERO_STATES["EFFICIENCY"]),
    )
    db.set_metadata(conn, "test/Model-7B", "license", "apache-2.0", "str")
    conn.commit()

    model = db.get_model(conn, "test/Model-7B")
    assert model is not None
    assert model["model_id"] == "test/Model-7B"
    assert model["author"] == "test"
    assert "ARCHITECTURE" in model["positions"]
    assert model["positions"]["ARCHITECTURE"]["sign"] == 0
    assert model["metadata"]["license"]["value"] == "apache-2.0"


def test_anchor_linking(conn):
    """Models can be linked to anchors and queried back."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/Model-A", "author": "test", "source": "huggingface", "display_name": "Model-A"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    aid = admin.ensure_anchor(conn, "code-generation", "CAPABILITY", source="bootstrap", reason="test fixture", category="skill")
    db.link_anchor(conn, "test/Model-A", aid)
    conn.commit()

    anchors = db.get_anchor_set(conn, "test/Model-A")
    assert "code-generation" in anchors

    models = db.find_models_by_anchor(conn, "code-generation")
    assert "test/Model-A" in models


def test_model_links(conn):
    """Explicit relationships between models."""
    admin.insert_canonical(
        "models",
        {"model_id": "base/Model", "author": "base", "source": "huggingface", "display_name": "Model"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "derived/Model-FT", "author": "derived", "source": "huggingface", "display_name": "Model-FT"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_links",
        {"source_id": "derived/Model-FT", "target_id": "base/Model", "relation": "fine_tuned_from", "weight": 1.0},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.commit()

    model = db.get_model(conn, "derived/Model-FT")
    assert model is not None
    outgoing = model["links"]["outgoing"]
    assert len(outgoing) == 1
    assert outgoing[0]["target_id"] == "base/Model"
    assert outgoing[0]["relation"] == "fine_tuned_from"


def test_bank_range_query(conn):
    """Find models within a bank position range."""
    admin.insert_canonical(
        "models",
        {"model_id": "small/Model-1B", "author": "test", "source": "huggingface", "display_name": "Model-1B"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "small/Model-1B",
            "bank": "EFFICIENCY",
            "path_sign": -1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "big/Model-70B", "author": "test", "source": "huggingface", "display_name": "Model-70B"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "big/Model-70B",
            "bank": "EFFICIENCY",
            "path_sign": 1,
            "path_depth": 3,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.commit()

    small = db.find_models_by_bank_range(conn, "EFFICIENCY", max_signed=-1)
    assert any(m["model_id"] == "small/Model-1B" for m in small)
    assert not any(m["model_id"] == "big/Model-70B" for m in small)


def test_network_stats(conn):
    """Stats reflect the network state."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "test/Model",
            "bank": "ARCHITECTURE",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("ARCHITECTURE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.commit()

    stats = db.network_stats(conn)
    assert stats["total_models"] == 1
    assert stats["total_anchors"] > 0
    assert stats["models_per_bank"]["ARCHITECTURE"] == 1


def test_transaction_rollback_on_error(conn):
    """Transaction rolls back on exception."""
    conn.execute(
        "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
        ("test/Rollback", "test", "huggingface", "Rollback"),
    )
    conn.commit()

    try:
        with db.transaction(conn) as c:
            c.execute(
                "UPDATE models SET author = ?, source = ?, display_name = ? WHERE model_id = ?",
                ("changed", "huggingface", "Rollback", "test/Rollback"),
            )
            raise ValueError("simulated error")
    except ValueError:
        pass

    model = db.get_model(conn, "test/Rollback")
    assert model is not None
    assert model["author"] == "test"  # rolled back to original


def test_link_anchor_with_confidence(conn):
    """Anchors can be linked with custom weight and confidence."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    aid = admin.ensure_anchor(conn, "test-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "test/Model", aid, weight=0.8, confidence=0.6)
    conn.commit()

    row = conn.execute(
        "SELECT weight, confidence FROM model_anchors WHERE model_id = ? AND anchor_id = ?",
        ("test/Model", aid),
    ).fetchone()
    assert abs(row["weight"] - 0.8) < 0.001
    assert abs(row["confidence"] - 0.6) < 0.001


def test_link_anchor_writes_the_standing_columns(conn):
    """The direct writer carries status, resolution, warrant and reader_version onto the link."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    aid = admin.ensure_anchor(conn, "test-facet-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(
        conn,
        "test/Model",
        aid,
        weight=-1.0,
        status="interpolated",
        resolution="partial",
        warrant='[{"class":"Provenance"}]',
        reader_version="prose_claim:1",
    )
    conn.commit()

    row = conn.execute(
        "SELECT weight, status, resolution, warrant, reader_version FROM model_anchors "
        "WHERE model_id = ? AND anchor_id = ?",
        ("test/Model", aid),
    ).fetchone()
    assert row["weight"] == -1.0
    assert row["status"] == "interpolated"
    assert row["resolution"] == "partial"
    assert row["warrant"] == '[{"class":"Provenance"}]'
    assert row["reader_version"] == "prose_claim:1"


def test_link_anchor_standing_defaults_to_known_resolved_unwarranted(conn):
    """A caller that passes no standing gets the column defaults: KNOWN, RESOLVED, no warrant."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    aid = admin.ensure_anchor(conn, "test-default-standing", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "test/Model", aid)
    conn.commit()

    row = conn.execute(
        "SELECT status, resolution, warrant, reader_version FROM model_anchors "
        "WHERE model_id = ? AND anchor_id = ?",
        ("test/Model", aid),
    ).fetchone()
    assert row["status"] == "known"
    assert row["resolution"] == "resolved"
    assert row["warrant"] is None
    assert row["reader_version"] is None


def test_batch_get_positions(conn):
    """Batch position retrieval returns data for multiple models."""
    for mid in ["test/A", "test/B"]:
        admin.insert_canonical(
            "models",
            {"model_id": mid, "author": "test", "source": "huggingface", "display_name": mid.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        admin.insert_canonical(
            "model_positions",
            {
                "model_id": mid,
                "bank": "EFFICIENCY",
                "path_sign": 0,
                "path_depth": 0,
                "path_nodes": None,
                "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
                "confidence": 1.0,
                "evidence": "",
                "status": "known",
                "resolution": "resolved",
            },
            reason="test fixture",
            apply=True,
            conn=conn,
        )
    conn.commit()

    positions = db.batch_get_positions(conn, ["test/A", "test/B"])
    assert "test/A" in positions
    assert "test/B" in positions
    assert "EFFICIENCY" in positions["test/A"]


def test_batch_get_anchor_sets(conn):
    """Batch anchor set retrieval works for multiple models."""
    for mid in ["test/A", "test/B"]:
        admin.insert_canonical(
            "models",
            {"model_id": mid, "author": "test", "source": "huggingface", "display_name": mid.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        aid = admin.ensure_anchor(conn, f"{mid}-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, mid, aid)
    conn.commit()

    anchor_sets = db.batch_get_anchor_sets(conn, ["test/A", "test/B"])
    assert "test/A-anchor" in anchor_sets["test/A"]
    assert "test/B-anchor" in anchor_sets["test/B"]


def test_compute_anchor_idf(conn):
    """IDF computation returns positive values for rare anchors."""
    admin.insert_canonical(
        "models",
        {"model_id": "test/A", "author": "test", "source": "huggingface", "display_name": "A"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "test/B", "author": "test", "source": "huggingface", "display_name": "B"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    rare = admin.ensure_anchor(conn, "rare-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    common = admin.ensure_anchor(conn, "common-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "test/A", rare)
    db.link_anchor(conn, "test/A", common)
    db.link_anchor(conn, "test/B", common)
    conn.commit()

    idf = db.compute_anchor_idf(conn)
    # rare-anchor appears in 1 of 2 models → IDF > 0
    assert "rare-anchor" in idf
    assert idf["rare-anchor"] > 0
    # common-anchor appears in all models → IDF = 0
    assert idf["common-anchor"] == 0.0
    # Rare anchor has higher IDF than common
    assert idf["rare-anchor"] > idf["common-anchor"]


def test_get_connection(tmp_path, monkeypatch):
    """get_connection returns a configured SQLite connection."""
    db_path = tmp_path / "data" / "network.db"
    monkeypatch.setattr("model_atlas.db.NETWORK_DB_PATH", db_path)
    conn = db.get_connection()
    assert isinstance(conn, sqlite3.Connection)
    assert conn.row_factory == sqlite3.Row
    # WAL mode enabled
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"
    # Foreign keys enabled
    fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
    assert fk == 1
    conn.close()
    # Parent dir was created
    assert db_path.parent.exists()


# ---------------------------------------------------------------------------
# Phase D: audit/correction lifecycle
# ---------------------------------------------------------------------------


class TestCreatePhaseDRun:
    """Tests for create_phase_d_run."""

    def test_returns_uuid_string(self, conn):
        run_id = db.create_phase_d_run(conn, "d1", config={"phase": "audit"})
        assert isinstance(run_id, str)
        assert len(run_id) == 36  # UUID format

    def test_persists_to_database(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        row = conn.execute(
            "SELECT phase, status FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert row is not None
        assert row["phase"] == "d1"
        assert row["status"] == "running"

    def test_config_stored_as_json(self, conn):
        config = {"top_k": 10, "threshold": 0.5}
        run_id = db.create_phase_d_run(conn, "d3", config=config)
        import json

        row = conn.execute(
            "SELECT config FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert json.loads(row["config"]) == config

    def test_null_config(self, conn):
        run_id = db.create_phase_d_run(conn, "d1", config=None)
        row = conn.execute(
            "SELECT config FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert row["config"] is None


class TestFinishPhaseDRun:
    """Tests for finish_phase_d_run."""

    def test_updates_status(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        db.finish_phase_d_run(conn, run_id, "completed")
        row = conn.execute(
            "SELECT status, finished_at FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert row["status"] == "completed"
        assert row["finished_at"] is not None

    def test_stores_summary_as_json(self, conn):
        import json

        run_id = db.create_phase_d_run(conn, "d1")
        summary = {"total": 100, "mismatches": 5}
        db.finish_phase_d_run(conn, run_id, "completed", summary=summary)
        row = conn.execute(
            "SELECT summary FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert json.loads(row["summary"]) == summary

    def test_null_summary(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        db.finish_phase_d_run(conn, run_id, "failed")
        row = conn.execute(
            "SELECT summary, status FROM phase_d_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        assert row["summary"] is None
        assert row["status"] == "failed"


class TestInsertAuditFinding:
    """Tests for insert_audit_finding — the highest-gamma composition hub."""

    def test_returns_finding_id(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        finding_id = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/Model",
            mismatch_type="contradiction",
            bank="CAPABILITY",
        )
        assert isinstance(finding_id, int)
        assert finding_id > 0

    def test_persists_all_fields(self, conn):
        import json

        run_id = db.create_phase_d_run(conn, "d1")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        detail = {"pipeline_tag": "text-generation", "det_found": ["code-gen"]}
        finding_id = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/Model",
            mismatch_type="contradiction",
            bank="CAPABILITY",
            c2_anchor="chat",
            det_anchor=None,
            severity=0.7,
            detail=detail,
        )
        row = conn.execute(
            "SELECT * FROM audit_findings WHERE finding_id = ?", (finding_id,)
        ).fetchone()
        assert row["run_id"] == run_id
        assert row["model_id"] == "test/Model"
        assert row["mismatch_type"] == "contradiction"
        assert row["bank"] == "CAPABILITY"
        assert row["c2_anchor"] == "chat"
        assert row["det_anchor"] is None
        assert abs(row["severity"] - 0.7) < 0.001
        assert json.loads(row["detail"]) == detail

    def test_nullable_fields_default_to_none(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        finding_id = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/Model",
            mismatch_type="gap",
        )
        row = conn.execute(
            "SELECT bank, c2_anchor, det_anchor, detail FROM audit_findings WHERE finding_id = ?",
            (finding_id,),
        ).fetchone()
        assert row["bank"] is None
        assert row["c2_anchor"] is None
        assert row["det_anchor"] is None
        assert row["detail"] is None

    def test_default_severity(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        finding_id = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/Model",
            mismatch_type="unsupported",
        )
        row = conn.execute(
            "SELECT severity FROM audit_findings WHERE finding_id = ?", (finding_id,)
        ).fetchone()
        assert abs(row["severity"] - 0.5) < 0.001

    def test_multiple_findings_same_run(self, conn):
        run_id = db.create_phase_d_run(conn, "d1")
        admin.insert_canonical(
            "models",
            {"model_id": "test/A", "author": "test", "source": "huggingface", "display_name": "A"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        admin.insert_canonical(
            "models",
            {"model_id": "test/B", "author": "test", "source": "huggingface", "display_name": "B"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        id1 = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/A",
            mismatch_type="gap",
        )
        id2 = db.insert_audit_finding(
            conn,
            run_id=run_id,
            model_id="test/B",
            mismatch_type="contradiction",
        )
        assert id1 != id2
        count = conn.execute(
            "SELECT COUNT(*) FROM audit_findings WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        assert count == 2


class TestInsertCorrectionEvent:
    """Tests for insert_correction_event — the other high-gamma hub."""

    def test_returns_event_id(self, conn):
        run_id = db.create_phase_d_run(conn, "d3")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        event_id = db.insert_correction_event(
            conn,
            run_id=run_id,
            model_id="test/Model",
            tier="d3_heal",
        )
        assert isinstance(event_id, int)
        assert event_id > 0

    def test_persists_all_fields(self, conn):
        import json

        run_id = db.create_phase_d_run(conn, "d3")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        event_id = db.insert_correction_event(
            conn,
            run_id=run_id,
            model_id="test/Model",
            tier="d3_heal",
            original_prompt="Classify this model",
            original_response='{"anchors": ["chat"]}',
            healed_response='{"anchors": ["chat", "code-gen"]}',
            anchors_added=["code-gen"],
            anchors_removed=[],
            rationale="Model card mentions code generation",
        )
        row = conn.execute(
            "SELECT * FROM correction_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        assert row["run_id"] == run_id
        assert row["model_id"] == "test/Model"
        assert row["tier"] == "d3_heal"
        assert row["original_prompt"] == "Classify this model"
        assert json.loads(row["anchors_added"]) == ["code-gen"]
        # Empty list is falsy → stored as NULL by the current serialization logic
        assert row["anchors_removed"] is None
        assert row["rationale"] == "Model card mentions code generation"
        assert row["created_at"] is not None

    def test_nullable_fields_default_to_none(self, conn):
        run_id = db.create_phase_d_run(conn, "d3")
        admin.insert_canonical(
            "models",
            {"model_id": "test/Model", "author": "test", "source": "huggingface", "display_name": "Model"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        event_id = db.insert_correction_event(
            conn,
            run_id=run_id,
            model_id="test/Model",
            tier="d3_heal",
        )
        row = conn.execute(
            "SELECT original_prompt, original_response, healed_response, "
            "anchors_added, anchors_removed, rationale "
            "FROM correction_events WHERE event_id = ?",
            (event_id,),
        ).fetchone()
        assert row["original_prompt"] is None
        assert row["original_response"] is None
        assert row["healed_response"] is None
        assert row["anchors_added"] is None
        assert row["anchors_removed"] is None
        assert row["rationale"] is None

    def test_multiple_events_same_run(self, conn):
        run_id = db.create_phase_d_run(conn, "d3")
        admin.insert_canonical(
            "models",
            {"model_id": "test/A", "author": "test", "source": "huggingface", "display_name": "A"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        admin.insert_canonical(
            "models",
            {"model_id": "test/B", "author": "test", "source": "huggingface", "display_name": "B"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        id1 = db.insert_correction_event(
            conn,
            run_id=run_id,
            model_id="test/A",
            tier="d3_heal",
        )
        id2 = db.insert_correction_event(
            conn,
            run_id=run_id,
            model_id="test/B",
            tier="d3_heal",
        )
        assert id1 != id2
        count = conn.execute(
            "SELECT COUNT(*) FROM correction_events WHERE run_id = ?", (run_id,)
        ).fetchone()[0]
        assert count == 2


# ---------------------------------------------------------------------------
# T-G3b: the stored coherence relations (R27). Written by the re-read, read by navigate.
# ---------------------------------------------------------------------------


class TestCoherenceRelations:
    def test_round_trip(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/m1", "author": "org", "source": "huggingface", "display_name": "m1"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        db.record_coherence_reading(conn, "org/m1", {"EFFICIENCY": "additive", "DOMAIN": "agree"})
        assert db.fetch_coherence_relations(conn, ["org/m1"]) == {
            "org/m1": {"EFFICIENCY": "additive", "DOMAIN": "agree"}
        }

    def test_none_relation_is_not_stored(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/m2", "author": "org", "source": "huggingface", "display_name": "m2"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        db.record_coherence_reading(conn, "org/m2", {"EFFICIENCY": "none", "DOMAIN": "agree"})
        assert db.fetch_coherence_relations(conn, ["org/m2"]) == {"org/m2": {"DOMAIN": "agree"}}

    def test_the_same_model_and_bank_is_replaced(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/m3", "author": "org", "source": "huggingface", "display_name": "m3"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        db.record_coherence_reading(conn, "org/m3", {"EFFICIENCY": "additive"})
        db.record_coherence_reading(conn, "org/m3", {"EFFICIENCY": "overruled"})
        assert db.fetch_coherence_relations(conn, ["org/m3"]) == {"org/m3": {"EFFICIENCY": "overruled"}}

    def test_empty_or_unknown_input_is_empty(self, conn):
        assert db.fetch_coherence_relations(conn, []) == {}
        assert db.fetch_coherence_relations(conn, ["no/such-model"]) == {}

    def test_a_new_reading_replaces_the_whole_set(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/m4", "author": "org", "source": "huggingface", "display_name": "m4"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        db.record_coherence_reading(conn, "org/m4", {"EFFICIENCY": "additive"})
        db.record_coherence_reading(conn, "org/m4", {"EFFICIENCY": "none", "DOMAIN": "additive"})
        assert db.fetch_coherence_relations(conn, ["org/m4"]) == {"org/m4": {"DOMAIN": "additive"}}

    def test_a_reading_replaces_only_its_own_model(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/m5", "author": "org", "source": "huggingface", "display_name": "m5"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        admin.insert_canonical(
            "models",
            {"model_id": "org/m6", "author": "org", "source": "huggingface", "display_name": "m6"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        db.record_coherence_reading(conn, "org/m5", {"EFFICIENCY": "additive"})
        db.record_coherence_reading(conn, "org/m6", {"DOMAIN": "overruled"})
        db.record_coherence_reading(conn, "org/m5", {"QUALITY": "unsettled"})
        assert db.fetch_coherence_relations(conn, ["org/m5", "org/m6"]) == {
            "org/m5": {"QUALITY": "unsettled"},
            "org/m6": {"DOMAIN": "overruled"},
        }

    def test_a_database_without_the_table_reads_as_empty(self):
        """A snapshot that predates model_coherence (not yet migrated) reads as neutral, not an error."""
        bare = sqlite3.connect(":memory:")
        try:
            assert db.fetch_coherence_relations(bare, ["org/m1"]) == {}
        finally:
            bare.close()

    def test_other_operational_errors_still_propagate(self):
        """Only a missing table is tolerated: a model_coherence without its `relation` column is an error."""
        broken = sqlite3.connect(":memory:")
        broken.execute("CREATE TABLE model_coherence (model_id TEXT, bank TEXT)")
        try:
            with pytest.raises(sqlite3.OperationalError, match="no such column"):
                db.fetch_coherence_relations(broken, ["org/m1"])
        finally:
            broken.close()


# --- the window-labelled, null-preserving metric history (W4.3) ---

_METRIC_MODEL = "test/Model-Metric"
_T1 = "2026-01-01T00:00:00Z"
_T2 = "2026-01-02T00:00:00Z"
_ROLL = "rolling-30d"
_CUM = "cumulative"


def _insert_metric_model(conn: sqlite3.Connection) -> None:
    admin.insert_canonical(
        "models",
        {"model_id": _METRIC_MODEL, "author": "", "source": "huggingface", "display_name": "Model-Metric"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )


def test_a_null_metric_is_a_row_with_a_null_value_and_its_window(conn):
    """A metric HuggingFace did not supply is stored as a row: value NULL, its window kept. It is not dropped, and it is
    not 0.0 (float(None) would raise)."""
    _insert_metric_model(conn)
    db.record_metric_snapshot(conn, _METRIC_MODEL, {"downloads_all_time": {"value": None, "window": _CUM}}, _T1)

    row = conn.execute(
        "SELECT value, window FROM model_metric_history WHERE model_id = ? AND metric = ?",
        (_METRIC_MODEL, "downloads_all_time"),
    ).fetchone()
    assert row["value"] is None
    assert row["window"] == _CUM
    assert db.fetch_metric_history(conn, _METRIC_MODEL, "downloads_all_time") == [(_T1, None, _CUM)]


def test_a_true_zero_is_stored_as_zero_not_as_null(conn):
    """A count HuggingFace supplied as 0 is a real reading: 0.0, distinct from the null of a missing count."""
    _insert_metric_model(conn)
    db.record_metric_snapshot(conn, _METRIC_MODEL, {"likes": {"value": 0.0, "window": _CUM}}, _T1)

    assert db.fetch_metric_history(conn, _METRIC_MODEL, "likes") == [(_T1, 0.0, _CUM)]


def test_values_round_trip_with_their_windows(conn):
    """Each metric is stored with the window it covers; fetch returns that window beside the value, oldest first."""
    _insert_metric_model(conn)
    db.record_metric_snapshot(
        conn,
        _METRIC_MODEL,
        {"downloads": {"value": 40.0, "window": _ROLL}, "likes": {"value": 5.0, "window": _CUM}},
        _T1,
    )
    db.record_metric_snapshot(conn, _METRIC_MODEL, {"downloads": {"value": None, "window": _ROLL}}, _T2)

    assert db.fetch_metric_history(conn, _METRIC_MODEL, "downloads") == [(_T1, 40.0, _ROLL), (_T2, None, _ROLL)]
    assert db.fetch_metric_history(conn, _METRIC_MODEL, "likes") == [(_T1, 5.0, _CUM)]


def test_migrate_adds_the_window_column_once_to_a_table_created_without_it(conn):
    """A metric-history table created before the window column gets it from _migrate_schema, and a second run adds
    nothing. A row that predates the column reads window NULL."""
    _insert_metric_model(conn)
    conn.execute("DROP TABLE model_metric_history")
    conn.execute(
        "CREATE TABLE model_metric_history (model_id TEXT REFERENCES models(model_id), metric TEXT, value REAL, "
        "captured_at TEXT, PRIMARY KEY (model_id, metric, captured_at))"
    )
    conn.execute(
        "INSERT INTO model_metric_history (model_id, metric, value, captured_at) VALUES (?, ?, ?, ?)",
        (_METRIC_MODEL, "downloads", 7.0, _T1),
    )

    db._migrate_schema(conn)
    db._migrate_schema(conn)

    columns = [r[1] for r in conn.execute("PRAGMA table_info(model_metric_history)")]
    assert columns == ["model_id", "metric", "value", "captured_at", "window"]
    assert db.fetch_metric_history(conn, _METRIC_MODEL, "downloads") == [(_T1, 7.0, None)]
