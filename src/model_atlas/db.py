"""SQLite database for the semantic network.

Stores models positioned across 8 orthogonal semantic banks, connected
through a shared anchor dictionary. This is the primary storage — the
model_metadata table is overflow for data that doesn't decompose into
the network.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .admin import PatchError, _audit_log_path_for, _utc_iso_z
from .aliases import _ALIAS_SCHEMA, seed_anchor_aliases
from .config import NETWORK_DB_PATH
from .db_bootstrap import BOOTSTRAP_ANCHORS, ZERO_STATES

# The eight semantic banks
BANKS = (
    "ARCHITECTURE",
    "CAPABILITY",
    "EFFICIENCY",
    "COMPATIBILITY",
    "LINEAGE",
    "DOMAIN",
    "QUALITY",
    "TRAINING",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS models (
    model_id    TEXT PRIMARY KEY,
    author      TEXT,
    source      TEXT DEFAULT 'huggingface',
    display_name TEXT
);

CREATE TABLE IF NOT EXISTS model_positions (
    model_id    TEXT REFERENCES models(model_id),
    bank        TEXT,
    path_sign   INTEGER,
    path_depth  INTEGER,
    path_nodes  TEXT,
    zero_state  TEXT,
    -- A bank emits a SIGNAL, not a bare coordinate. `confidence` separates
    -- "we know this sits at the zero state" from "we could not tell and wrote
    -- the default anyway"; `evidence` records WHICH fact produced the
    -- position, so an anchor scraped from card boilerplate is distinguishable
    -- from one derived from pipeline_tag. See docs/architecture-upgrade.md.
    confidence  REAL DEFAULT 1.0,
    evidence    TEXT DEFAULT '',
    status      TEXT DEFAULT 'known',
    resolution  TEXT DEFAULT 'resolved',
    reader_version TEXT,
    PRIMARY KEY (model_id, bank)
);

CREATE TABLE IF NOT EXISTS model_position_cells (
    model_id       TEXT REFERENCES models(model_id),
    bank           TEXT,
    layer          TEXT,   -- 'known' | 'interpolated'
    mask           TEXT,   -- hex of the int four-state mask (cell.py)
    warrant        TEXT,   -- canonical-JSON of a tuple[Provenance, ...]; never free text (T-0.1)
    reader_version TEXT,
    PRIMARY KEY (model_id, bank, layer)
);

CREATE TABLE IF NOT EXISTS model_links (
    source_id   TEXT REFERENCES models(model_id),
    target_id   TEXT REFERENCES models(model_id),
    relation    TEXT,
    weight      REAL DEFAULT 1.0,
    status      TEXT DEFAULT 'known',
    resolution  TEXT DEFAULT 'resolved',
    warrant     TEXT,
    reader_version TEXT,
    PRIMARY KEY (source_id, target_id, relation)
);

CREATE TABLE IF NOT EXISTS anchors (
    anchor_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    label       TEXT UNIQUE,
    bank        TEXT,
    category    TEXT,
    source      TEXT DEFAULT 'bootstrap'
);

CREATE TABLE IF NOT EXISTS model_anchors (
    model_id    TEXT REFERENCES models(model_id),
    anchor_id   INTEGER REFERENCES anchors(anchor_id),
    weight      REAL DEFAULT 1.0,
    confidence  REAL DEFAULT 1.0,
    status      TEXT DEFAULT 'known',
    resolution  TEXT DEFAULT 'resolved',
    warrant     TEXT,
    reader_version TEXT,
    PRIMARY KEY (model_id, anchor_id)
);

CREATE TABLE IF NOT EXISTS model_metadata (
    model_id    TEXT REFERENCES models(model_id),
    key         TEXT,
    value       TEXT,
    value_type  TEXT,
    PRIMARY KEY (model_id, key)
);

CREATE TABLE IF NOT EXISTS model_metric_history (
    model_id    TEXT REFERENCES models(model_id),
    metric      TEXT,
    value       REAL,
    captured_at TEXT,
    window      TEXT,
    PRIMARY KEY (model_id, metric, captured_at)
);

CREATE TABLE IF NOT EXISTS model_coherence (
    model_id TEXT REFERENCES models(model_id),
    bank     TEXT,
    relation TEXT,
    PRIMARY KEY (model_id, bank)
);

CREATE INDEX IF NOT EXISTS idx_positions_bank ON model_positions(bank);
CREATE INDEX IF NOT EXISTS idx_links_source ON model_links(source_id);
CREATE INDEX IF NOT EXISTS idx_links_target ON model_links(target_id);
CREATE INDEX IF NOT EXISTS idx_model_anchors_model ON model_anchors(model_id);
CREATE INDEX IF NOT EXISTS idx_model_anchors_anchor ON model_anchors(anchor_id);
CREATE INDEX IF NOT EXISTS idx_metadata_key ON model_metadata(key);
"""


def _ensure_db_dir() -> None:
    NETWORK_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def get_connection() -> sqlite3.Connection:
    """Get a connection to the network database."""
    _ensure_db_dir()
    conn = sqlite3.connect(str(NETWORK_DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager for database transactions."""
    own_conn = conn is None
    c = conn if conn is not None else get_connection()
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        if own_conn:  # pragma: no cover — only when no conn passed
            c.close()


def _migrate_schema(conn: sqlite3.Connection) -> None:
    """Add columns introduced after initial schema (safe to re-run)."""
    # anchors.source (added for anchor provenance)
    try:
        conn.execute("SELECT source FROM anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE anchors ADD COLUMN source TEXT DEFAULT 'bootstrap'")

    # model_anchors.confidence (added for confidence-weighted scoring)
    try:
        conn.execute("SELECT confidence FROM model_anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_anchors ADD COLUMN confidence REAL DEFAULT 1.0")

    # model_positions.confidence / .evidence — a bank signal, not a coordinate.
    # Existing rows default to confidence 1.0, which is deliberately WRONG for
    # the 23,352 unknown-size rows the corpus carries; it is the only default
    # that leaves current behaviour unchanged, and correcting them is a
    # migration with its own audit trail, not a schema default.
    try:
        conn.execute("SELECT confidence FROM model_positions LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_positions ADD COLUMN confidence REAL DEFAULT 1.0")
    try:
        conn.execute("SELECT evidence FROM model_positions LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_positions ADD COLUMN evidence TEXT DEFAULT ''")
    try:
        conn.execute("SELECT status FROM model_positions LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_positions ADD COLUMN status TEXT DEFAULT 'known'")
    try:
        conn.execute("SELECT resolution FROM model_positions LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_positions ADD COLUMN resolution TEXT DEFAULT 'resolved'")
    try:
        conn.execute("SELECT reader_version FROM model_positions LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_positions ADD COLUMN reader_version TEXT")
    # model_links / model_anchors standing columns. `warrant` and `reader_version`
    # have no default, so legacy rows read NULL.
    try:
        conn.execute("SELECT status FROM model_links LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_links ADD COLUMN status TEXT DEFAULT 'known'")
    try:
        conn.execute("SELECT resolution FROM model_links LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_links ADD COLUMN resolution TEXT DEFAULT 'resolved'")
    try:
        conn.execute("SELECT warrant FROM model_links LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_links ADD COLUMN warrant TEXT")
    try:
        conn.execute("SELECT reader_version FROM model_links LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_links ADD COLUMN reader_version TEXT")
    try:
        conn.execute("SELECT status FROM model_anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_anchors ADD COLUMN status TEXT DEFAULT 'known'")
    try:
        conn.execute("SELECT resolution FROM model_anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_anchors ADD COLUMN resolution TEXT DEFAULT 'resolved'")
    try:
        conn.execute("SELECT warrant FROM model_anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_anchors ADD COLUMN warrant TEXT")
    try:
        conn.execute("SELECT reader_version FROM model_anchors LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_anchors ADD COLUMN reader_version TEXT")
    # model_metric_history (T-Q3): the same DDL as the _SCHEMA entry.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS model_metric_history (
               model_id    TEXT REFERENCES models(model_id),
               metric      TEXT,
               value       REAL,
               captured_at TEXT,
               window      TEXT,
               PRIMARY KEY (model_id, metric, captured_at)
           )"""
    )
    # model_metric_history.window (W4.3): the window each value covers. A table created before the column existed lacks
    # it, so the ALTER adds it; a row that predates the column reads window NULL.
    try:
        conn.execute("SELECT window FROM model_metric_history LIMIT 1")
    except sqlite3.OperationalError:  # pragma: no cover — legacy schema only
        conn.execute("ALTER TABLE model_metric_history ADD COLUMN window TEXT")
    # model_coherence (T-G3b): the same DDL as the _SCHEMA entry.
    conn.execute(
        """CREATE TABLE IF NOT EXISTS model_coherence (
               model_id TEXT REFERENCES models(model_id),
               bank     TEXT,
               relation TEXT,
               PRIMARY KEY (model_id, bank)
           )"""
    )


def init_db(conn: sqlite3.Connection | None = None) -> None:
    """Create tables, bootstrap anchor dictionary, and seed its alias table."""
    with transaction(conn) as c:
        c.executescript(_SCHEMA)
        # Alias tables. All CREATE ... IF NOT EXISTS, so this is idempotent and
        # a no-op on the shipped corpus (which already carries them). Without
        # it a freshly-initialised DB has no `anchor_aliases` at all and every
        # alias lookup has to be written defensively around a missing table.
        c.executescript(_ALIAS_SCHEMA)
        _migrate_schema(c)
        # Bootstrap anchors (skip duplicates)
        c.executemany(
            "INSERT OR IGNORE INTO anchors (label, bank, category, source) VALUES (?, ?, ?, 'bootstrap')",
            BOOTSTRAP_ANCHORS,
        )
        # Alias seeds. Each seed resolves its canonical label against `anchors`,
        # so this runs after the bootstrap insert above. Idempotent: a re-run
        # inserts nothing (INSERT OR IGNORE on the (alias, anchor_id) key).
        seed_anchor_aliases(c)


# --- CRUD Operations ---


def link_anchor(
    conn: sqlite3.Connection,
    model_id: str,
    anchor_id: int,
    weight: float = 1.0,
    confidence: float = 1.0,
    status: str = "known",
    resolution: str = "resolved",
    warrant: str | None = None,
    reader_version: str | None = None,
) -> None:
    """Link a model to an anchor with optional confidence score and standing.

    `status`, `resolution`, `warrant` and `reader_version` are written onto the link as the
    model_anchors standing columns. Their defaults match the column defaults: KNOWN and
    RESOLVED, with no warrant and no reader version.
    """
    conn.execute(
        """INSERT OR REPLACE INTO model_anchors
               (model_id, anchor_id, weight, confidence,
                status, resolution, warrant, reader_version)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (model_id, anchor_id, weight, confidence, status, resolution, warrant, reader_version),
    )


def supersede_model_anchor(
    conn: sqlite3.Connection,
    model_id: str,
    anchor_id: int,
    *,
    reason: str,
    audit_log_path: Path | None = None,
) -> bool:
    """Mark one model's anchor link `status='superseded'` (T-Enc2), with an audit entry.

    `model_anchors` is not a canonical table, so `admin.patch_field` cannot write it; this is the
    db-level writer for the anchor retraction. It changes only `status` (no DELETE) and appends a
    JSONL line of the same shape `patch_field` writes, to the same audit log. Returns True when it
    changed the row, False when the row is already superseded. Raises PatchError when the link does
    not exist. The caller commits.
    """
    if not reason.strip():
        raise PatchError("reason must be a non-empty string")
    row = conn.execute(
        "SELECT status FROM model_anchors WHERE model_id = ? AND anchor_id = ?",
        (model_id, anchor_id),
    ).fetchone()
    if row is None:
        raise PatchError(f"no model_anchors row for model {model_id!r} and anchor_id {anchor_id}")
    old_status = row[0]
    if old_status == "superseded":
        return False
    conn.execute(
        "UPDATE model_anchors SET status = 'superseded' WHERE model_id = ? AND anchor_id = ?",
        (model_id, anchor_id),
    )
    entry = {
        "ts": _utc_iso_z(),
        "table": "model_anchors",
        "field": "status",
        "key": {"model_id": model_id, "anchor_id": anchor_id},
        "old_value": old_status,
        "new_value": "superseded",
        "reason": reason.strip(),
    }
    log_path = audit_log_path or _audit_log_path_for(conn)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str, ensure_ascii=False) + "\n")
    return True


def set_metadata(
    conn: sqlite3.Connection,
    model_id: str,
    key: str,
    value: str,
    value_type: str = "str",
) -> None:
    """Set overflow metadata for a model."""
    conn.execute(
        """INSERT OR REPLACE INTO model_metadata (model_id, key, value, value_type)
           VALUES (?, ?, ?, ?)""",
        (model_id, key, value, value_type),
    )


def clear_size_metadata(conn: sqlite3.Connection, model_id: str) -> None:
    """A replacement without a settled total also retires both cached size projections."""
    conn.execute(
        "DELETE FROM model_metadata WHERE model_id = ? AND key IN ('parameter_count_b', 'inference_hardware_req')",
        (model_id,),
    )


def clear_active_metadata(conn: sqlite3.Connection, model_id: str) -> None:
    """A replacement that states no active parameter count retires the cached one."""
    conn.execute(
        "DELETE FROM model_metadata WHERE model_id = ? AND key = 'active_parameters_b'",
        (model_id,),
    )


def record_metric_snapshot(
    conn: sqlite3.Connection, model_id: str, metrics: dict[str, dict[str, Any]], captured_at: str
) -> None:
    """Record one time-stamped snapshot of a model's shifting metrics (downloads/likes/...), each with its window.

    `metrics` maps a metric name to {"value": float | None, "window": str}. Every metric gets a row. A None value (the
    metric was not supplied) is stored as SQL NULL, never as 0.0. Telemetry for velocity (T-Q3), not a canonical
    standing claim."""
    for metric, entry in metrics.items():
        value = entry["value"]
        conn.execute(
            "INSERT OR REPLACE INTO model_metric_history (model_id, metric, value, captured_at, window) "
            "VALUES (?, ?, ?, ?, ?)",
            (model_id, metric, None if value is None else float(value), captured_at, entry["window"]),
        )


def fetch_metric_history(
    conn: sqlite3.Connection, model_id: str, metric: str
) -> list[tuple[str, float | None, str]]:
    """A model's (captured_at, value, window) snapshots for one metric, oldest first. value is None where the metric
    was not supplied."""
    rows = conn.execute(
        "SELECT captured_at, value, window FROM model_metric_history WHERE model_id = ? AND metric = ? "
        "ORDER BY captured_at",
        (model_id, metric),
    ).fetchall()
    return [(r[0], r[1], r[2]) for r in rows]


def record_coherence_reading(
    conn: sqlite3.Connection, model_id: str, relations: dict[str, str]
) -> None:
    """Store one model's per-bank coherence relations (T-G3b/R27). Element P calls this from the
    re-read's `coherence_readings`; `navigate` reads it back. A relation of 'none' is not stored.
    The reading replaces the model's whole set: the model's earlier rows are cleared first, so a
    bank the new reading no longer relates is not left holding its old relation."""
    conn.execute("DELETE FROM model_coherence WHERE model_id = ?", (model_id,))
    for bank, relation in relations.items():
        if relation == "none":
            continue
        conn.execute(
            "INSERT OR REPLACE INTO model_coherence (model_id, bank, relation) VALUES (?, ?, ?)",
            (model_id, bank, relation),
        )


# --- Re-exports for backward compatibility ---
from .db_queries import (  # noqa: E402
    SQL_VAR_CHUNK,
    batch_get_anchor_sets,
    batch_get_positions,
    batch_get_warranted_anchor_sets,
    chunked,
    compute_anchor_idf,
    fetch_coherence_relations,
    find_models_by_anchor,
    find_models_by_bank_range,
    get_anchor_set,
    get_model,
    network_stats,
)

__all__ = [
    "BANKS",
    "ZERO_STATES",
    "get_connection",
    "transaction",
    "init_db",
    "link_anchor",
    "supersede_model_anchor",
    "set_metadata",
    "record_metric_snapshot",
    "fetch_metric_history",
    "record_coherence_reading",
    "get_model",
    "get_anchor_set",
    "find_models_by_anchor",
    "find_models_by_bank_range",
    "compute_anchor_idf",
    "fetch_coherence_relations",
    "batch_get_positions",
    "batch_get_anchor_sets",
    "batch_get_warranted_anchor_sets",
    "chunked",
    "SQL_VAR_CHUNK",
    "network_stats",
]
