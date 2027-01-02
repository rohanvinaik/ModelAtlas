"""The durable completion ledger of a re-read run (OpenSpec frozen-observation-repull, W3.1; design D5).

Each planned item of a run has one disposition: PLANNED, ACQUIRED, UNAVAILABLE, EXCLUDED or UNRESOLVED. ACQUIRED,
UNAVAILABLE and EXCLUDED are terminal and sticky: once an item holds one, a later record of a different disposition is
ignored for that run. PLANNED and UNRESOLVED may move to any disposition, so a retry can move UNRESOLVED to ACQUIRED.
Derive requires coverage of the admitted membership and exact agreement between acquired and applied ids.

The ledger holds item ids, dispositions and observation keys. It reads no observation, no store and no network. Rows are keyed by
(run_id, model_id), so two runs that share one file do not see each other. Single-writer is assumed: the local
reconciler is the only writer (design D4), so there is no locking.
"""

from __future__ import annotations

import sqlite3
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from ..config import LEDGER_DB_PATH


class Disposition(str, Enum):
    """The state of one planned item within one run. Stored by value."""

    PLANNED = "PLANNED"
    ACQUIRED = "ACQUIRED"  # a sealed observation was written
    UNAVAILABLE = "UNAVAILABLE"  # missing, disabled or private to the credentials of this run
    # EXCLUDED is a RESERVED terminal disposition for a planned member later excluded by a post-fetch policy. The
    # acquisition flow in this change does not emit it: the corpus boundary (discovered vs admitted) lives in the
    # membership manifest, not the ledger. coverage() still counts EXCLUDED for completeness.
    EXCLUDED = "EXCLUDED"
    UNRESOLVED = "UNRESOLVED"  # a transient failure (unreachable); needs a retry


_TERMINAL = frozenset({Disposition.ACQUIRED, Disposition.UNAVAILABLE, Disposition.EXCLUDED})

_SCHEMA = """
CREATE TABLE IF NOT EXISTS dispositions (
    run_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    disposition TEXT NOT NULL,
    error_class TEXT,
    sha TEXT,
    captured_at TEXT,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (run_id, model_id)
)
"""


class CorpusIncompleteError(Exception):
    """Raised by a caller that asks for derive over an incomplete corpus. Defined here; the derive DAG raises it."""


@dataclass(frozen=True)
class CoverageReport:
    """One run's completion measured against an admitted membership: the shared check of design D5.

    ``members`` is the size of the membership. ``uncovered`` lists, sorted, the admitted ids with no terminal disposition
    (absent, PLANNED or UNRESOLVED). The five counts tally every row of the run, including rows outside the
    membership. Completion requires nonempty membership, terminal rows and no uncovered members.
    """

    members: int
    acquired: int
    unavailable: int
    excluded: int
    unresolved: int
    planned: int
    uncovered: tuple[str, ...]
    complete: bool


class LedgerView(ABC):
    """The read side of a run, available from either its live ledger or its immutable release."""

    @abstractmethod
    def acquired(self) -> list[str]: ...

    @abstractmethod
    def coverage(self, membership: frozenset[str]) -> CoverageReport: ...


def measure_coverage(membership: frozenset[str], rows: Iterable[tuple[str, Disposition]]) -> CoverageReport:
    """Require a nonempty boundary, all members covered and no pending work anywhere in the run."""
    missing = set(membership)
    tally = {member: 0 for member in Disposition}
    for mid, state in rows:
        tally[state] += 1
        if state in _TERMINAL:
            missing.discard(mid)
    return CoverageReport(
        members=len(membership),
        acquired=tally[Disposition.ACQUIRED],
        unavailable=tally[Disposition.UNAVAILABLE],
        excluded=tally[Disposition.EXCLUDED],
        unresolved=tally[Disposition.UNRESOLVED],
        planned=tally[Disposition.PLANNED],
        uncovered=tuple(sorted(missing)),
        complete=bool(membership) and not missing and not (tally[Disposition.PLANNED] or tally[Disposition.UNRESOLVED]),
    )


class Ledger(LedgerView):
    """One run's dispositions in a SQLite file. Reopening the same path with the same run_id sees every prior record."""

    def __init__(self, path: Path = LEDGER_DB_PATH, *, run_id: str) -> None:
        self._run_id = run_id
        db_path = Path(path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        with self._conn:
            self._conn.execute(_SCHEMA)
            columns = {row[1] for row in self._conn.execute("PRAGMA table_info(dispositions)")}
            for column in ("sha", "captured_at"):
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE dispositions ADD COLUMN {column} TEXT")

    def close(self) -> None:
        self._conn.close()

    def plan(self, model_ids: Iterable[str]) -> None:
        """Insert each id as PLANNED. An id this run already holds keeps its disposition, so a re-plan never downgrades."""
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        with self._conn:
            self._conn.executemany(
                "INSERT INTO dispositions (run_id, model_id, disposition, error_class, updated_at) "
                "VALUES (?, ?, ?, NULL, ?) ON CONFLICT (run_id, model_id) DO NOTHING",
                ((self._run_id, model_id, Disposition.PLANNED.value, stamp) for model_id in model_ids),
            )

    def record(
        self, model_id: str, disposition: Disposition, *, error_class: str | None = None,
        sha: str | None = None, captured_at: str | None = None,
    ) -> None:
        """Set an item's disposition. A record is ignored when the item already holds a terminal disposition.

        That covers both a different disposition and the same one, so a terminal item is never written again. For a
        PLANNED or UNRESOLVED item the new disposition, error_class and stamp are written. An id this run has not
        planned is inserted (an upsert).
        """
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        with self._conn:
            self._conn.execute(
                "INSERT INTO dispositions (run_id, model_id, disposition, error_class, updated_at, sha, captured_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT (run_id, model_id) DO UPDATE SET "
                "disposition = excluded.disposition, error_class = excluded.error_class, "
                "updated_at = excluded.updated_at, sha = excluded.sha, captured_at = excluded.captured_at "
                "WHERE dispositions.disposition IN (?, ?)",
                (self._run_id, model_id, disposition.value, error_class, stamp, sha, captured_at,
                 Disposition.PLANNED.value, Disposition.UNRESOLVED.value),
            )

    def selections(self) -> Iterator[tuple[str, Disposition, str | None, str | None, str | None]]:
        """Exact attempt recorded atomically with each disposition. Older rows have no capture time."""
        for mid, state, sha, captured, error in self._conn.execute(
            "SELECT model_id, disposition, sha, captured_at, error_class FROM dispositions "
            "WHERE run_id = ? ORDER BY model_id", (self._run_id,),
        ):
            yield mid, Disposition(state), sha, captured, error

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

    def acquired(self) -> list[str]:
        """The ids of this run's ACQUIRED items, sorted by id: the items whose sealed observation was written."""
        rows = self._conn.execute(
            "SELECT model_id FROM dispositions WHERE run_id = ? AND disposition = ? ORDER BY model_id",
            (self._run_id, Disposition.ACQUIRED.value),
        ).fetchall()
        return [row[0] for row in rows]

    def is_complete(self) -> bool:
        """True iff no item of this run is PLANNED or UNRESOLVED: every planned item reached a terminal disposition.

        This checks pending work alone. The derive gate also requires nonempty membership and exact applied ids.
        """
        row = self._conn.execute(
            "SELECT EXISTS (SELECT 1 FROM dispositions WHERE run_id = ? AND disposition IN (?, ?))",
            (self._run_id, Disposition.PLANNED.value, Disposition.UNRESOLVED.value),
        ).fetchone()
        return not row[0]

    def coverage(self, membership: frozenset[str]) -> CoverageReport:
        """Measure this run's completion against an admitted membership. Coverage is by membership, not by row count.

        An admitted id with no terminal disposition (absent, PLANNED or UNRESOLVED) is uncovered, so an admitted id that
        was never recorded is uncovered. Rows outside the membership never appear in ``uncovered``, but ``is_complete``
        reads every row of the run, so a PLANNED or UNRESOLVED row outside the membership still makes the run incomplete.
        """
        rows = self._conn.execute(
            "SELECT model_id, disposition FROM dispositions WHERE run_id = ?", (self._run_id,)
        )
        return measure_coverage(membership, ((mid, Disposition(value)) for mid, value in rows))
