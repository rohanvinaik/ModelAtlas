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
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from .admin import PatchError, _audit_log_path_for, _utc_iso_z
from .aliases import _ALIAS_SCHEMA, seed_anchor_aliases
from .config import NETWORK_DB_PATH
from .db_bootstrap import BOOTSTRAP_ANCHORS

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

# Zero states for each bank (the semantic origin)
ZERO_STATES = {
    "ARCHITECTURE": "standard transformer decoder",
    "CAPABILITY": "general language model",
    "EFFICIENCY": "~7B mainstream",
    "COMPATIBILITY": "standard transformers + PyTorch",
    "LINEAGE": "base/foundational model",
    "DOMAIN": "general knowledge",
    "QUALITY": "established, mainstream adoption",
    "TRAINING": "standard supervised fine-tuning",
}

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

_PHASE_D_SCHEMA = """
CREATE TABLE IF NOT EXISTS phase_d_runs (
    run_id      TEXT PRIMARY KEY,
    phase       TEXT NOT NULL,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    config      TEXT,
    status      TEXT DEFAULT 'running',
    summary     TEXT
);

CREATE TABLE IF NOT EXISTS audit_findings (
    finding_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id        TEXT REFERENCES phase_d_runs(run_id),
    model_id      TEXT REFERENCES models(model_id),
    mismatch_type TEXT NOT NULL,
    bank          TEXT,
    c2_anchor     TEXT,
    det_anchor    TEXT,
    severity      REAL DEFAULT 0.5,
    detail        TEXT
);

CREATE TABLE IF NOT EXISTS correction_events (
    event_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            TEXT REFERENCES phase_d_runs(run_id),
    model_id          TEXT REFERENCES models(model_id),
    tier              TEXT NOT NULL,
    original_prompt   TEXT,
    original_response TEXT,
    healed_response   TEXT,
    anchors_added     TEXT,
    anchors_removed   TEXT,
    rationale         TEXT,
    created_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_model ON audit_findings(model_id);
CREATE INDEX IF NOT EXISTS idx_audit_run ON audit_findings(run_id);
CREATE INDEX IF NOT EXISTS idx_correction_model ON correction_events(model_id);
CREATE INDEX IF NOT EXISTS idx_correction_run ON correction_events(run_id);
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
               PRIMARY KEY (model_id, metric, captured_at)
           )"""
    )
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
        c.executescript(_PHASE_D_SCHEMA)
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


def insert_model(
    conn: sqlite3.Connection,
    model_id: str,
    author: str = "",
    source: str = "huggingface",
    display_name: str = "",
) -> None:
    """Insert or update a model entity."""
    conn.execute(
        """INSERT INTO models (model_id, author, source, display_name)
           VALUES (?, ?, ?, ?)
           ON CONFLICT(model_id) DO UPDATE SET
               author=excluded.author,
               source=excluded.source,
               display_name=excluded.display_name""",
        (model_id, author, source, display_name or model_id.split("/")[-1]),
    )


def set_position(
    conn: sqlite3.Connection,
    model_id: str,
    bank: str,
    path_sign: int,
    path_depth: int,
    path_nodes: list[str] | None = None,
    confidence: float = 1.0,
    evidence: str = "",
    status: str = "known",
    resolution: str = "resolved",
) -> None:
    """Set a model's position in a semantic bank.

    `confidence` and `evidence` make the row a SIGNAL rather than a bare
    coordinate — see docs/architecture-upgrade.md. Both default to the
    pre-existing behaviour (fully confident, unsourced) so callers that have
    not been taught to supply them keep working.
    """
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
           ON CONFLICT(model_id, bank) DO UPDATE SET
               path_sign=excluded.path_sign,
               path_depth=excluded.path_depth,
               path_nodes=excluded.path_nodes,
               confidence=excluded.confidence,
               evidence=excluded.evidence,
               status=excluded.status,
               resolution=excluded.resolution""",
        (
            model_id,
            bank,
            path_sign,
            path_depth,
            json.dumps(path_nodes) if path_nodes else None,
            ZERO_STATES.get(bank, ""),
            confidence,
            evidence,
            status,
            resolution,
        ),
    )


def add_link(
    conn: sqlite3.Connection,
    source_id: str,
    target_id: str,
    relation: str,
    weight: float = 1.0,
) -> None:
    """Add an explicit relationship between two models."""
    conn.execute(
        """INSERT OR REPLACE INTO model_links (source_id, target_id, relation, weight)
           VALUES (?, ?, ?, ?)""",
        (source_id, target_id, relation, weight),
    )


def get_or_create_anchor(
    conn: sqlite3.Connection,
    label: str,
    bank: str,
    category: str = "",
    source: str = "bootstrap",
) -> int:
    """Get an anchor's ID, creating it if it doesn't exist.

    If the anchor exists with a different bank, logs a warning and keeps
    the original bank assignment to avoid semantic drift.
    """
    row = conn.execute(
        "SELECT anchor_id, bank FROM anchors WHERE label = ?", (label,)
    ).fetchone()
    if row:
        if row["bank"] != bank:
            import logging

            logging.getLogger(__name__).warning(
                "Anchor '%s' already assigned to bank '%s', ignoring reassignment to '%s'",
                label,
                row["bank"],
                bank,
            )
        return row["anchor_id"]
    cursor = conn.execute(
        "INSERT INTO anchors (label, bank, category, source) VALUES (?, ?, ?, ?)",
        (label, bank, category, source),
    )
    row_id = cursor.lastrowid
    if row_id is None:  # pragma: no cover — always set after INSERT
        raise RuntimeError("INSERT did not return a lastrowid")
    return int(row_id)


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


def record_metric_snapshot(
    conn: sqlite3.Connection, model_id: str, metrics: dict[str, float], captured_at: str
) -> None:
    """Record one time-stamped snapshot of a model's shifting metrics (downloads/likes/...).
    Telemetry for velocity (T-Q3), not a canonical standing claim."""
    for metric, value in metrics.items():
        conn.execute(
            "INSERT OR REPLACE INTO model_metric_history (model_id, metric, value, captured_at) "
            "VALUES (?, ?, ?, ?)",
            (model_id, metric, float(value), captured_at),
        )


def fetch_metric_history(conn: sqlite3.Connection, model_id: str, metric: str) -> list[tuple[str, float]]:
    """A model's (captured_at, value) snapshots for one metric, oldest first."""
    rows = conn.execute(
        "SELECT captured_at, value FROM model_metric_history WHERE model_id = ? AND metric = ? "
        "ORDER BY captured_at",
        (model_id, metric),
    ).fetchall()
    return [(r[0], r[1]) for r in rows]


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


# --- Phase D Helpers ---


def create_phase_d_run(
    conn: sqlite3.Connection,
    phase: str,
    config: dict | None = None,
) -> str:
    """Create a new Phase D run record. Returns run_id (UUID)."""
    import uuid
    from datetime import datetime, timezone

    run_id = str(uuid.uuid4())
    conn.execute(
        """INSERT INTO phase_d_runs (run_id, phase, started_at, config, status)
           VALUES (?, ?, ?, ?, 'running')""",
        (
            run_id,
            phase,
            datetime.now(timezone.utc).isoformat(),
            json.dumps(config) if config else None,
        ),
    )
    return run_id


def finish_phase_d_run(
    conn: sqlite3.Connection,
    run_id: str,
    status: str,
    summary: dict | None = None,
) -> None:
    """Update a Phase D run with completion status."""
    from datetime import datetime, timezone

    conn.execute(
        """UPDATE phase_d_runs
           SET finished_at = ?, status = ?, summary = ?
           WHERE run_id = ?""",
        (
            datetime.now(timezone.utc).isoformat(),
            status,
            json.dumps(summary) if summary else None,
            run_id,
        ),
    )


@dataclass
class AuditFinding:
    """Data for one audit finding row."""

    run_id: str
    model_id: str
    mismatch_type: str
    bank: str | None = None
    c2_anchor: str | None = None
    det_anchor: str | None = None
    severity: float = 0.5
    detail: dict | None = None


def insert_audit_finding(
    conn: sqlite3.Connection,
    finding: AuditFinding | None = None,
    /,
    **kwargs: Any,
) -> int:
    """Insert an audit finding. Returns finding_id.

    Accepts either an AuditFinding dataclass or keyword arguments
    (backward-compatible with the old positional signature).
    """
    if finding is None:
        finding = AuditFinding(**kwargs)
    cursor = conn.execute(
        """INSERT INTO audit_findings
           (run_id, model_id, mismatch_type, bank, c2_anchor, det_anchor, severity, detail)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            finding.run_id,
            finding.model_id,
            finding.mismatch_type,
            finding.bank,
            finding.c2_anchor,
            finding.det_anchor,
            finding.severity,
            json.dumps(finding.detail) if finding.detail else None,
        ),
    )
    return cursor.lastrowid or 0


@dataclass
class CorrectionEvent:
    """Data for one correction event row."""

    run_id: str
    model_id: str
    tier: str
    original_prompt: str | None = None
    original_response: str | None = None
    healed_response: str | None = None
    anchors_added: list[str] | None = None
    anchors_removed: list[str] | None = None
    rationale: str | None = None


def insert_correction_event(
    conn: sqlite3.Connection,
    event: CorrectionEvent | None = None,
    /,
    **kwargs: Any,
) -> int:
    """Insert a correction event. Returns event_id.

    Accepts either a CorrectionEvent dataclass or keyword arguments.
    """
    from datetime import datetime, timezone

    if event is None:
        event = CorrectionEvent(**kwargs)
    cursor = conn.execute(
        """INSERT INTO correction_events
           (run_id, model_id, tier, original_prompt, original_response,
            healed_response, anchors_added, anchors_removed, rationale, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            event.run_id,
            event.model_id,
            event.tier,
            event.original_prompt,
            event.original_response,
            event.healed_response,
            json.dumps(event.anchors_added) if event.anchors_added else None,
            json.dumps(event.anchors_removed) if event.anchors_removed else None,
            event.rationale,
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    return cursor.lastrowid or 0


# --- Re-exports for backward compatibility ---
from .db_ingest import (  # noqa: E402
    get_connection as get_ingest_connection,
)
from .db_ingest import (  # noqa: E402
    init_db as init_ingest_db,
)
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
    "insert_model",
    "set_position",
    "add_link",
    "get_or_create_anchor",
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
    "get_ingest_connection",
    "init_ingest_db",
    "create_phase_d_run",
    "finish_phase_d_run",
    "insert_audit_finding",
    "insert_correction_event",
]
