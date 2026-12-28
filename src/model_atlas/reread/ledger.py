"""The durable completion ledger of a re-read run (OpenSpec frozen-observation-repull, W3.1; design D5).

Each planned item of a run has one disposition: PLANNED, ACQUIRED, UNAVAILABLE, EXCLUDED or UNRESOLVED. ACQUIRED,
UNAVAILABLE and EXCLUDED are terminal and sticky: once an item holds one, a later record of a different disposition is
ignored for that run. PLANNED and UNRESOLVED may move to any disposition, so a retry can move UNRESOLVED to ACQUIRED.
`Ledger.is_complete` is the derive gate: derive runs only when no item is PLANNED or UNRESOLVED.

The ledger holds item ids and dispositions only. It reads no observation, no store and no network. Rows are keyed by
(run_id, model_id), so two runs that share one file do not see each other. Single-writer is assumed: the local
reconciler is the only writer (design D4), so there is no locking.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from ..config import LEDGER_DB_PATH


class Disposition(str, Enum):
    """The state of one planned item within one run. Stored by value."""

    PLANNED = "PLANNED"
    ACQUIRED = "ACQUIRED"  # a sealed observation was written
    UNAVAILABLE = "UNAVAILABLE"  # the repository is definitively gone (repo-missing)
    EXCLUDED = "EXCLUDED"  # not admitted by the membership policy
    UNRESOLVED = "UNRESOLVED"  # a transient failure (unreachable); needs a retry


_TERMINAL = frozenset({Disposition.ACQUIRED, Disposition.UNAVAILABLE, Disposition.EXCLUDED})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS dispositions (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    disposition TEXT NOT NULL,
    error_class TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, model_id)
)
"""


class Ledger:
    """One run's dispositions in a SQLite file. Reopening the same path with the same run_id sees every prior record."""

    def __init__(self, path: Path = LEDGER_DB_PATH, *, run_id: str) -> None:
        self._run_id = run_id
        db_path = Path(path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_SCHEMA)

    def plan(self, model_ids: Iterable[str]) -> None:
        """Insert each id as PLANNED. An id this run already holds keeps its disposition, so a re-plan never downgrades."""
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        with self._conn:
            self._conn.executemany(
                "INSERT INTO dispositions (run_id, model_id, disposition, error_class, updated_at) "
                "VALUES (?, ?, ?, NULL, ?) ON CONFLICT (run_id, model_id) DO NOTHING",
                [(self._run_id, model_id, Disposition.PLANNED.value, stamp) for model_id in model_ids],
            )

    def record(self, model_id: str, disposition: Disposition, *, error_class: str | None = None) -> None:
        """Set an item's disposition. A record is ignored when the item already holds a terminal disposition.

        That covers both a different disposition and the same one, so a terminal item is never written again. For a
        PLANNED or UNRESOLVED item the new disposition, error_class and stamp are written. An id this run has not
        planned is inserted (an upsert).
        """
        if self.disposition(model_id) in _TERMINAL:
            return
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        with self._conn:
            self._conn.execute(
                "INSERT INTO dispositions (run_id, model_id, disposition, error_class, updated_at) "
                "VALUES (?, ?, ?, ?, ?) ON CONFLICT (run_id, model_id) DO UPDATE SET "
                "disposition = excluded.disposition, error_class = excluded.error_class, "
                "updated_at = excluded.updated_at",
                (self._run_id, model_id, disposition.value, error_class, stamp),
            )

    def disposition(self, model_id: str) -> Disposition | None:
        """The item's disposition in this run, or None if this run has no record of it."""
        row = self._conn.execute(
            "SELECT disposition FROM dispositions WHERE run_id = ? AND model_id = ?",
            (self._run_id, model_id),
        ).fetchone()
        return None if row is None else Disposition(row[0])

    def counts(self) -> dict[Disposition, int]:
        """How many of this run's items hold each disposition. Every disposition is a key; an absent one counts 0."""
        tally = {member: 0 for member in Disposition}
        rows = self._conn.execute(
            "SELECT disposition, COUNT(*) FROM dispositions WHERE run_id = ? GROUP BY disposition",
            (self._run_id,),
        )
        for value, count in rows:
            tally[Disposition(value)] = count
        return tally

    def unresolved(self) -> list[str]:
        """The ids of this run's PLANNED and UNRESOLVED items, sorted by id: the work still to do."""
        rows = self._conn.execute(
            "SELECT model_id FROM dispositions WHERE run_id = ? AND disposition IN (?, ?) ORDER BY model_id",
            (self._run_id, Disposition.PLANNED.value, Disposition.UNRESOLVED.value),
        ).fetchall()
        return [row[0] for row in rows]

    def is_complete(self) -> bool:
        """True iff no item of this run is PLANNED or UNRESOLVED: every planned item reached a terminal disposition.

        This is the derive gate (design D5). The predicate reads only this run's rows, so it cannot know the planned
        membership: a run with no items is complete by this rule, and coverage against the membership is the caller's.
        """
        row = self._conn.execute(
            "SELECT EXISTS (SELECT 1 FROM dispositions WHERE run_id = ? AND disposition IN (?, ?))",
            (self._run_id, Disposition.PLANNED.value, Disposition.UNRESOLVED.value),
        ).fetchone()
        return not row[0]
