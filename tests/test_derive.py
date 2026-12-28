"""Hand tests for the derive pass (D6, R27, R32): QUALITY and the coherence store, with its dry-run,
explain and CLI modes, over a small trusted fixture database. No live corpus and no Detective.

The graph is the chain-under-a-hub that test_quality.py pins, built here as trusted rows: A -> B -> C
are lineage links stamped with a reader_version, A, B and C share the publisher "acme", and D is
blank-authored with no edges. A model has basis when it has a trusted position (the trust fence, R9).
"""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas import derive as derive_module
from model_atlas.derive import DeriveReport, derive_evidence, main
from model_atlas.graph import ModelGraph, load_graph
from model_atlas.quality import QUALITY_READER_VERSION
from model_atlas.significance import measure_significance

TRUST = "card_reader:1"
T1 = "2026-01-01T00:00:00Z"
T2 = "2026-01-02T00:00:00Z"


def _chain(conn: sqlite3.Connection) -> None:
    # Direct SQL setup: the retired raw writers are not used, and the audited primitives would
    # append audit lines that these tests count.
    for model_id, author in (("A", "acme"), ("B", "acme"), ("C", "acme"), ("D", "")):
        conn.execute(
            "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
            (model_id, author, "huggingface", model_id.split("/")[-1]),
        )
    for source, target in (("A", "B"), ("B", "C")):
        conn.execute(
            "INSERT OR REPLACE INTO model_links (source_id, target_id, relation, weight) "
            "VALUES (?, ?, ?, ?)",
            (source, target, "fine_tuned_from", 1.0),
        )
        conn.execute(
            "UPDATE model_links SET reader_version = ? WHERE source_id = ? AND target_id = ?",
            (TRUST, source, target),
        )


def _put_position(
    conn: sqlite3.Connection,
    model_id: str,
    bank: str,
    sign: int,
    depth: int,
    status: str = "known",
) -> None:
    """Direct SQL for one position row: an upsert on (model_id, bank) with no path nodes, full
    confidence, no evidence and resolved status, the row the retired raw position writer used to write."""
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, NULL, ?, 1.0, '', ?, 'resolved')
           ON CONFLICT(model_id, bank) DO UPDATE SET
               path_sign=excluded.path_sign,
               path_depth=excluded.path_depth,
               path_nodes=excluded.path_nodes,
               confidence=excluded.confidence,
               evidence=excluded.evidence,
               status=excluded.status,
               resolution=excluded.resolution""",
        (model_id, bank, sign, depth, db.ZERO_STATES.get(bank, ""), status),
    )


def _trust(
    conn: sqlite3.Connection,
    model_id: str,
    bank: str = "EFFICIENCY",
    sign: int = 0,
    depth: int = 0,
    status: str = "known",
) -> None:
    """Give a model a trusted position: a row stamped with a non-null reader_version."""
    _put_position(conn, model_id, bank, sign, depth, status=status)
    conn.execute(
        "UPDATE model_positions SET reader_version = ? WHERE model_id = ? AND bank = ?",
        (TRUST, model_id, bank),
    )


def _quality(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    rows = conn.execute(
        "SELECT model_id, path_sign, path_depth, status, resolution, reader_version "
        "FROM model_positions WHERE bank = 'QUALITY' ORDER BY model_id"
    ).fetchall()
    return {row["model_id"]: dict(row) for row in rows}


def _stored_relations(conn: sqlite3.Connection) -> set[tuple[str, str, str]]:
    rows = conn.execute("SELECT model_id, bank, relation FROM model_coherence").fetchall()
    return {(row["model_id"], row["bank"], row["relation"]) for row in rows}


def _snapshot(conn: sqlite3.Connection) -> list[str]:
    """The whole database as sorted SQL, so a write to any row shows up as a difference."""
    return sorted(conn.iterdump())


def _audit_lines() -> int:
    path = Path(os.environ["MODEL_ATLAS_PATCHES_PATH"])
    return len(path.read_text().splitlines()) if path.exists() else 0


# --- QUALITY: basis gives a position, no basis gives none (R9) ----------------------


def test_an_all_legacy_corpus_derives_nothing(conn):
    """The dormant case: no model has a trusted position, so every model is absent and nothing is
    written, QUALITY or coherence. The report is the counts of absence only."""
    _chain(conn)
    before = _snapshot(conn)

    report = derive_evidence(conn)

    assert report == DeriveReport(quality_written=0, quality_absent=4, coherence_written=0)
    assert _snapshot(conn) == before
    assert _audit_lines() == 0


def test_an_empty_database_derives_nothing_and_explains_nothing(conn):
    assert derive_evidence(conn) == DeriveReport(quality_written=0, quality_absent=0, coherence_written=0)
    with pytest.raises(ValueError, match="not a model"):
        derive_evidence(conn, explain="anything")


def test_a_model_with_basis_gets_its_quality_and_one_without_gets_none(conn):
    """D has a trusted position, so it has basis. It is isolated, so its band is dead, read as low
    (R9), and it has no dynamism history, so its sign is unresolved. A, B and C have no basis."""
    _chain(conn)
    _trust(conn, "D")

    report = derive_evidence(conn)

    assert report.quality_written == 1
    assert report.quality_absent == 3
    assert report.quality_errors == ()
    quality = _quality(conn)
    assert set(quality) == {"D"}
    assert quality["D"]["path_depth"] == 1
    assert quality["D"]["path_sign"] == 0
    assert quality["D"]["resolution"] == "unresolved"
    assert quality["D"]["status"] == "known"
    assert quality["D"]["reader_version"] == QUALITY_READER_VERSION


def test_a_bridge_with_basis_is_high_and_known(conn):
    """B is the cut vertex of the lineage chain. Trusted, it is high and known (a bridge, R18)."""
    _chain(conn)
    _trust(conn, "B")
    _trust(conn, "D")

    report = derive_evidence(conn)

    assert report.quality_written == 2
    assert report.quality_absent == 2
    quality = _quality(conn)
    assert quality["B"]["path_depth"] == 3
    assert quality["B"]["status"] == "known"
    assert quality["D"]["path_depth"] == 1


def test_a_growing_model_is_trending_and_its_depth_is_interpolated(conn):
    """A has two snapshots with downloads rising, so its sign is resolved trending. Its band is mid,
    raised above its reach by activation, so its depth is interpolated (R18)."""
    _chain(conn)
    _trust(conn, "A")
    db.record_metric_snapshot(conn, "A", {"downloads": {"value": 10.0, "window": "rolling-30d"}}, T1)
    db.record_metric_snapshot(conn, "A", {"downloads": {"value": 20.0, "window": "rolling-30d"}}, T2)

    derive_evidence(conn)

    quality = _quality(conn)
    assert quality["A"]["path_sign"] == 1
    assert quality["A"]["resolution"] == "resolved"
    assert quality["A"]["path_depth"] == 2
    assert quality["A"]["status"] == "interpolated"


def test_a_later_trusted_position_adds_its_quality_and_leaves_the_others_unchanged(conn):
    """Re-running after a canonical write recomputes the affected model. D is unchanged, and only
    B's two rows (its position and its cell) are appended to the audit log."""
    _chain(conn)
    _trust(conn, "D")
    derive_evidence(conn)
    d_before = _quality(conn)["D"]
    audit_before = _audit_lines()

    _trust(conn, "B")
    report = derive_evidence(conn)

    assert report.quality_written == 2
    assert set(_quality(conn)) == {"B", "D"}
    assert _quality(conn)["D"] == d_before
    assert _quality(conn)["B"]["path_depth"] == 3
    assert _audit_lines() - audit_before == 2


# --- apply, dry run and re-run ------------------------------------------------------


def test_a_dry_run_writes_nothing_and_reports_what_an_apply_writes(conn):
    _chain(conn)
    _trust(conn, "B")
    _trust(conn, "D")
    before = _snapshot(conn)

    dry = derive_evidence(conn, apply=False)

    assert _snapshot(conn) == before
    assert _audit_lines() == 0
    assert dry == DeriveReport(quality_written=2, quality_absent=2, coherence_written=2)
    assert derive_evidence(conn) == dry


def test_a_rerun_recomputes_the_same_rows_and_appends_no_audit_lines(conn):
    _chain(conn)
    _trust(conn, "B")
    _trust(conn, "D")
    first = derive_evidence(conn)
    after_first = _snapshot(conn)
    audit_after_first = _audit_lines()

    second = derive_evidence(conn)

    assert audit_after_first == 4  # B's position and cell, D's position and cell
    assert second == first
    assert _snapshot(conn) == after_first
    assert _audit_lines() == audit_after_first


# --- explain: the inputs of one model's QUALITY, no writes --------------------------


def test_explain_names_the_band_sign_and_code_and_writes_nothing(conn):
    """D has basis and its code is low:unresolved. B is a bridge, so its band is high, but with no
    basis its code is absent. Explain reports the band and sign either way."""
    _chain(conn)
    _trust(conn, "D")
    before = _snapshot(conn)

    explained_d = derive_evidence(conn, explain="D").explain
    explained_b = derive_evidence(conn, explain="B").explain

    assert explained_d == {
        "model_id": "D",
        "significance_band": "dead",
        "dynamism_sign": "unresolved",
        "has_basis": True,
        "quality_code": "low:unresolved",
    }
    assert explained_b == {
        "model_id": "B",
        "significance_band": "high",
        "dynamism_sign": "unresolved",
        "has_basis": False,
        "quality_code": "absent",
    }
    assert _snapshot(conn) == before
    assert _audit_lines() == 0


def test_explain_of_a_model_not_in_the_graph_is_an_error(conn):
    _chain(conn)

    with pytest.raises(ValueError, match="not a model"):
        derive_evidence(conn, explain="nobody")


def test_the_whole_graph_significance_pass_runs_once_per_derive(conn, monkeypatch):
    """The derive pass measures significance once and shares that pass with the QUALITY step and the
    surprise and significance stores: the pin is on the derive-side call."""
    _chain(conn)
    _trust(conn, "B")
    calls: list[ModelGraph] = []
    original = derive_module.measure_significance

    def counted(graph: ModelGraph):
        calls.append(graph)
        return original(graph)

    monkeypatch.setattr(derive_module, "measure_significance", counted)
    derive_evidence(conn)

    assert len(calls) == 1


def _metadata(conn: sqlite3.Connection, key: str) -> dict[str, float]:
    """{model_id: value} for one model_metadata key; every stored row must be a float."""
    rows = conn.execute(
        "SELECT model_id, value, value_type FROM model_metadata WHERE key = ? ORDER BY model_id",
        (key,),
    ).fetchall()
    assert all(row[2] == "float" for row in rows)
    return {row[0]: float(row[1]) for row in rows}


def _surprise_fixture(conn: sqlite3.Connection) -> None:
    """Five models. A, B and C carry trusted basis and the common anchor; A alone carries the rare anchor,
    and D carries the common anchor too. E carries trusted basis but no anchor, so it abstains; D has a
    trusted anchor but no basis, so it abstains."""
    _chain(conn)
    admin.insert_canonical(
        "models",
        {"model_id": "E", "author": "", "source": "huggingface", "display_name": "E"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    for model_id in ("A", "B", "C", "E"):
        _trust(conn, model_id)
    common = admin.ensure_anchor(conn, "common", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    rare = admin.ensure_anchor(conn, "rare", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    for model_id in ("A", "B", "C", "D"):
        db.link_anchor(conn, model_id, common, reader_version=TRUST)
    db.link_anchor(conn, "A", rare, reader_version=TRUST)


def test_derive_stores_surprise_and_significance_for_each_model_with_basis_and_warranted_anchors(conn):
    _surprise_fixture(conn)
    report = derive_evidence(conn)
    idf = db.compute_anchor_idf(conn)
    channels, _stats, _seed = measure_significance(load_graph(conn))
    assert report.surprise_written == 3
    assert report.significance_written == 3
    assert _metadata(conn, "surprise") == {
        "A": pytest.approx(idf["common"] + idf["rare"]),
        "B": pytest.approx(idf["common"]),
        "C": pytest.approx(idf["common"]),
    }
    assert _metadata(conn, "significance") == {m: float(channels[m].reach) for m in ("A", "B", "C")}


def test_a_rarer_warranted_anchor_stores_a_higher_surprise(conn):
    _surprise_fixture(conn)
    derive_evidence(conn)
    stored = _metadata(conn, "surprise")
    assert stored["A"] > stored["B"]


def test_a_model_without_warranted_anchors_or_without_basis_stores_neither_value(conn):
    _surprise_fixture(conn)
    derive_evidence(conn)
    assert "D" not in _metadata(conn, "surprise") and "E" not in _metadata(conn, "surprise")
    assert "D" not in _metadata(conn, "significance") and "E" not in _metadata(conn, "significance")


def test_a_dry_run_reports_the_surprise_and_significance_counts_and_writes_neither(conn):
    _surprise_fixture(conn)
    dry = derive_evidence(conn, apply=False)
    assert dry.surprise_written == 3 and dry.significance_written == 3
    assert _metadata(conn, "surprise") == {} and _metadata(conn, "significance") == {}


# --- coherence: stored for models with basis, replaced whole on a re-run ------------


def _coherence_fixture(conn: sqlite3.Connection) -> None:
    """m1 and n1 are known and positive on LINEAGE, linked both ways, so each agrees with the other.
    lone is known and negative on CAPABILITY with no neighbour, so it is additive. z has no trusted
    position at all, so it has no basis and no reading is stored for it (R27, abstain)."""
    for model_id in ("m1", "n1", "lone", "z"):
        admin.insert_canonical(
            "models",
            {"model_id": model_id, "author": "", "source": "huggingface", "display_name": model_id.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
    for source, target in (("m1", "n1"), ("n1", "m1")):
        admin.insert_canonical(
            "model_links",
            {"source_id": source, "target_id": target, "relation": "fine_tuned_from", "weight": 1.0},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        conn.execute(
            "UPDATE model_links SET reader_version = ? WHERE source_id = ? AND target_id = ?",
            (TRUST, source, target),
        )
    _trust(conn, "m1", bank="LINEAGE", sign=1, depth=1)
    _trust(conn, "n1", bank="LINEAGE", sign=1, depth=1)
    _trust(conn, "lone", bank="CAPABILITY", sign=-1, depth=2)


def test_coherence_is_stored_for_models_with_basis_and_only_for_them(conn):
    _coherence_fixture(conn)

    report = derive_evidence(conn)

    assert report.coherence_written == 3
    assert _stored_relations(conn) == {
        ("m1", "LINEAGE", "agree"),
        ("n1", "LINEAGE", "agree"),
        ("lone", "CAPABILITY", "additive"),
    }


def test_a_coherence_rerun_replaces_the_whole_reading_and_does_not_duplicate(conn):
    """After n1 flips to negative on LINEAGE, both models oppose each other and read unsettled. The
    old agree rows must be gone, not left beside the new ones."""
    _coherence_fixture(conn)
    derive_evidence(conn)
    _put_position(conn, "n1", "LINEAGE", -1, 1, status="known")

    report = derive_evidence(conn)

    assert report.coherence_written == 3
    assert _stored_relations(conn) == {
        ("m1", "LINEAGE", "unsettled"),
        ("n1", "LINEAGE", "unsettled"),
        ("lone", "CAPABILITY", "additive"),
    }


# --- the CLI: dry run, apply with commit, explain -----------------------------------


def test_the_cli_dry_run_leaves_the_file_unchanged_and_apply_commits(tmp_path, monkeypatch, capsys):
    path = tmp_path / "network.db"

    def open_file() -> sqlite3.Connection:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    setup = open_file()
    db.init_db(setup)
    _chain(setup)
    _trust(setup, "D")
    setup.commit()
    setup.close()
    monkeypatch.setattr(derive_module, "get_connection", open_file)

    assert main(["--dry-run"]) == 0
    check = open_file()
    assert _quality(check) == {}
    check.close()
    assert "quality_written: 1" in capsys.readouterr().out

    assert main([]) == 0
    check = open_file()
    assert set(_quality(check)) == {"D"}
    check.close()

    assert main(["--explain", "D"]) == 0
    assert "quality_code: low:unresolved" in capsys.readouterr().out
