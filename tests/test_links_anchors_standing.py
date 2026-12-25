"""`model_links` and `model_anchors` carry the standing columns.

Step T-A1b of the ModelAtlas refactor. Both tables gain `status`, `resolution`,
`warrant` and `reader_version`. They are added to the fresh schema and migrated
onto legacy tables by `_migrate_schema`, as `model_positions` was in T-A1.
"""

from __future__ import annotations

import sqlite3

import pytest

from model_atlas import db

_STANDING = ("status", "resolution", "warrant", "reader_version")


@pytest.fixture
def legacy(tmp_path):
    """The tables `_migrate_schema` touches, at their HEAD columns, plus `models`.

    `models` is the FK parent of the rows inserted below. Foreign-key clauses
    are omitted, as in the other legacy fixtures.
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
        INSERT INTO models VALUES ('old/a', 'o', 'huggingface', '');
        INSERT INTO models VALUES ('old/b', 'o', 'huggingface', '');
        INSERT INTO anchors (label, bank, category, source)
            VALUES ('old-anchor', 'CAPABILITY', 'skill', 'bootstrap');
        INSERT INTO model_anchors (model_id, anchor_id, weight, confidence)
            VALUES ('old/a', 1, 1.0, 1.0);
        INSERT INTO model_links (source_id, target_id, relation, weight)
            VALUES ('old/a', 'old/b', 'fine_tuned_from', 1.0);
        """
    )
    conn.commit()
    yield conn
    conn.close()


def test_fresh_schema_has_the_standing_columns_on_links_and_anchors(conn):
    for table in ("model_links", "model_anchors"):
        info = {r[1]: r[4] for r in conn.execute(f"PRAGMA table_info({table})")}
        assert set(_STANDING) <= set(info), table
        assert info["status"] == "'known'", table
        assert info["resolution"] == "'resolved'", table
        assert info["warrant"] is None, table
        assert info["reader_version"] is None, table


def test_migration_defaults_existing_link_and_anchor_rows(legacy):
    for table in ("model_links", "model_anchors"):
        before = {r[1] for r in legacy.execute(f"PRAGMA table_info({table})")}
        assert not set(_STANDING) & before, table
    db._migrate_schema(legacy)
    link = legacy.execute(
        "SELECT status, resolution, warrant, reader_version FROM model_links "
        "WHERE source_id = 'old/a' AND target_id = 'old/b'"
    ).fetchone()
    anchor = legacy.execute(
        "SELECT status, resolution, warrant, reader_version FROM model_anchors "
        "WHERE model_id = 'old/a' AND anchor_id = 1"
    ).fetchone()
    for row in (link, anchor):
        assert row["status"] == "known"
        assert row["resolution"] == "resolved"
        assert row["warrant"] is None
        assert row["reader_version"] is None
