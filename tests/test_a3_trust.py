"""Legacy standing is not trusted as evidence (T-A3).

Step T-A3 of the ModelAtlas refactor. `model_positions` gains a `reader_version`
column with no DEFAULT, so a legacy row reads NULL. `is_trusted` is the fence: only
a row stamped by the new reader (non-NULL `reader_version`) is trusted. The column
is added to the fresh schema and migrated onto legacy tables by `_migrate_schema`.
"""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas.db_queries import batch_get_warranted_anchor_sets, is_trusted


@pytest.fixture
def legacy(tmp_path):
    """A DB whose model_positions is at its HEAD columns, minus `reader_version`.

    The other tables are the ones `_migrate_schema` touches. Foreign-key clauses are
    omitted, as in the other legacy fixtures.
    """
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
            status TEXT DEFAULT 'known', resolution TEXT DEFAULT 'resolved',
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


# ── The fence ─────────────────────────────────────────────────────────


def test_a_missing_reader_version_is_not_trusted():
    assert is_trusted(None) is False


def test_a_stamped_reader_version_is_trusted():
    assert is_trusted("card_reader:1") is True


def test_an_empty_string_is_a_stamp_not_a_null():
    assert is_trusted("") is True


# ── The fresh schema ──────────────────────────────────────────────────


def test_fresh_schema_has_reader_version_on_positions_with_no_default(conn):
    cols = {r[1]: (r[2], r[4]) for r in conn.execute("PRAGMA table_info(model_positions)")}
    assert cols["reader_version"] == ("TEXT", None)


def test_a_position_inserted_without_a_stamp_reads_null(conn):
    conn.execute(
        "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
        ("m", "", "huggingface", "m"),
    )
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, NULL, ?, 1.0, '', 'known', 'resolved')""",
        ("m", "EFFICIENCY", 0, 0, db.ZERO_STATES["EFFICIENCY"]),
    )
    row = conn.execute(
        "SELECT reader_version FROM model_positions WHERE model_id = 'm'"
    ).fetchone()
    assert row["reader_version"] is None
    assert is_trusted(row["reader_version"]) is False


def test_a_stamped_position_reads_back_and_is_trusted(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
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
    conn.execute("UPDATE model_positions SET reader_version = 'card_reader:1' WHERE model_id = 'm'")
    row = conn.execute(
        "SELECT reader_version FROM model_positions WHERE model_id = 'm'"
    ).fetchone()
    assert row["reader_version"] == "card_reader:1"
    assert is_trusted(row["reader_version"]) is True


# ── Migration ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "migrate", [db._migrate_schema, db.init_db], ids=["_migrate_schema", "init_db"]
)
def test_a_legacy_positions_table_gains_the_column_and_its_rows_read_null(legacy, migrate):
    before = {r[1] for r in legacy.execute("PRAGMA table_info(model_positions)")}
    assert "reader_version" not in before
    migrate(legacy)
    cols = {r[1]: (r[2], r[4]) for r in legacy.execute("PRAGMA table_info(model_positions)")}
    assert cols["reader_version"] == ("TEXT", None)
    row = legacy.execute(
        "SELECT reader_version, status, resolution FROM model_positions "
        "WHERE model_id = 'old/model'"
    ).fetchone()
    assert row["reader_version"] is None
    assert is_trusted(row["reader_version"]) is False
    # The migration adds the stamp column only; the T-A1 standing columns keep their values.
    assert row["status"] == "known"
    assert row["resolution"] == "resolved"


def test_the_migration_is_idempotent(legacy):
    db._migrate_schema(legacy)
    db._migrate_schema(legacy)  # must not raise on the second ALTER
    names = [r[1] for r in legacy.execute("PRAGMA table_info(model_positions)")]
    assert names.count("reader_version") == 1


# ── The composite gate (R36, R43, T-Enc2): only a KNOWN stamped row is evidence ──


def test_the_one_argument_answer_is_known_for_a_stamped_row():
    assert is_trusted("card_reader:1") is True
    assert is_trusted("frontmatter:1", "known") is True


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        ("known", True),
        ("interpolated", False),
        ("proposed", False),
        ("superseded", False),
        (None, False),
    ],
)
def test_a_stamped_row_is_trusted_only_when_its_status_is_known(status, expected):
    assert is_trusted("frontmatter:1", status) is expected


def test_an_interpolated_row_is_not_trusted_even_though_a_reader_stamped_it():
    assert is_trusted("frontmatter:1", "interpolated") is False


def test_a_superseded_row_is_not_trusted_even_though_a_reader_stamped_it():
    assert is_trusted("frontmatter:1", "superseded") is False


def test_a_legacy_row_is_not_trusted_whatever_its_status():
    assert is_trusted(None, "known") is False
    assert is_trusted(None, "superseded") is False


def test_a_superseded_anchor_drops_out_of_the_warranted_set_that_surprise_reads(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    kept = admin.ensure_anchor(conn, "kept-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    retracted = admin.ensure_anchor(conn, "retracted-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "org/m", kept, reader_version="frontmatter:1")
    db.link_anchor(
        conn, "org/m", retracted, reader_version="frontmatter:1", status="superseded"
    )
    assert batch_get_warranted_anchor_sets(conn, ["org/m"]) == {"org/m": {"kept-label"}}


def test_an_interpolated_anchor_drops_out_of_the_warranted_set_too(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    kept = admin.ensure_anchor(conn, "kept-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    inferred = admin.ensure_anchor(conn, "inferred-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "org/m", kept, reader_version="frontmatter:1")
    db.link_anchor(conn, "org/m", inferred, reader_version="frontmatter:1", status="interpolated")
    assert batch_get_warranted_anchor_sets(conn, ["org/m"]) == {"org/m": {"kept-label"}}
