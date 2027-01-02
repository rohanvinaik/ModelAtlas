"""The immutable observation selection and metric prehistory needed to replay a generation."""

from __future__ import annotations

import gzip
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..acquisition.acquire import sealable
from ..acquisition.observation import Observation, Reachability
from ..acquisition.store import ManifestEntry, StoreIntegrityError, manifest_entry, read_entry
from ..db_queries import chunked
from .acquisition import AcquisitionReport
from .ledger import CorpusIncompleteError, CoverageReport, Disposition, Ledger, LedgerView, measure_coverage

SCHEMA = "model-atlas.observation-release/1"


def _freeze_history(previous: Path, output: Path, acquired: set[str]) -> None:
    """Keep the inputs to velocity independent of the lifetime of any serving database."""
    with gzip.open(output, "wt", encoding="utf-8") as stream:
        if not previous.exists():
            return
        uri = previous.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            columns = {r[1] for r in conn.execute("PRAGMA table_info(model_metric_history)")}
            if not columns:
                return
            window = "window" if "window" in columns else "NULL"
            for group in chunked(sorted(acquired)):
                placeholders = ",".join("?" for _ in group)
                rows = conn.execute(
                    f"SELECT model_id, metric, value, captured_at, {window} FROM model_metric_history "
                    f"WHERE model_id IN ({placeholders})",
                    group,
                )
                for row in rows:
                    stream.write(json.dumps(row) + "\n")


@dataclass(frozen=True)
class Release(LedgerView):
    generation: str
    store: Path
    directory: Path
    entries: dict[str, ManifestEntry]
    unavailable: dict[str, str | None]

    def acquired(self) -> list[str]:
        return sorted(self.entries.keys() - self.unavailable.keys())

    def coverage(self, membership: frozenset[str]) -> CoverageReport:
        return measure_coverage(
            membership,
            (
                (mid, Disposition.UNAVAILABLE if mid in self.unavailable else Disposition.ACQUIRED)
                for mid in self.entries
            ),
        )

    def read(self, mid: str) -> Observation:
        if mid in self.unavailable:
            raise LookupError(f"{mid} was unavailable to this acquisition")
        entry = self.entries[mid]
        obs = read_entry(entry, root=self.store)
        if (
            not entry.sealed
            or obs.reachability.metadata.state is not Reachability.PRESENT
            or not sealable(obs)
        ):
            raise StoreIntegrityError(f"cannot interpret {mid} without a sealed, pinned observation")
        return obs

    def seed_history(self, conn: sqlite3.Connection) -> None:
        """Model rows arrive through apply_record in the same transaction. Its current snapshots win ties."""
        conn.execute("BEGIN")
        conn.execute("PRAGMA defer_foreign_keys=ON")
        with gzip.open(self.directory / "history.jsonl.gz", "rt", encoding="utf-8") as stream:
            conn.executemany(
                "INSERT INTO model_metric_history (model_id, metric, value, captured_at, window) VALUES (?, ?, ?, ?, ?)",
                (json.loads(line) for line in stream),
            )


def open_release(directory: Path, store: Path) -> Release:
    data = json.loads((directory / "release.json").read_text(encoding="utf-8"))
    if data["schema"] != SCHEMA or data["generation"] != directory.name:
        raise StoreIntegrityError("wrong release schema or generation")
    entries = {mid: ManifestEntry(**item) for mid, item in data["entries"].items()}
    unavailable = data["unavailable"]
    if (
        not entries
        or set(entries) != set(data["admitted"])
        or len(entries) != data["membership"]["n_admitted"]
        or not unavailable.keys() <= entries.keys()
    ):
        raise CorpusIncompleteError("release does not cover its admitted membership")
    for mid, entry in entries.items():
        if mid != entry.model_id or not entry.sealed or bool(entry.sha) == (mid in unavailable):
            raise StoreIntegrityError(f"invalid sealed selection for {mid}")
    return Release(directory.name, store, directory, entries, unavailable)


def seal_release(
    directory: Path,
    store: Path,
    report: AcquisitionReport,
    ledger: Ledger,
    previous: Path,
) -> Release:
    """Commit one exact key per admitted id, including terminal access observations, after coverage."""
    if not report.coverage.complete:
        raise CorpusIncompleteError(
            f"acquisition incomplete: {report.coverage.members} admitted, "
            f"{len(report.coverage.uncovered)} uncovered: {report.coverage.uncovered[:10]}"
        )
    entries: dict[str, ManifestEntry] = {}
    unavailable: dict[str, str | None] = {}
    for mid, state, sha, captured, error in ledger.selections():
        if not captured or state not in (Disposition.ACQUIRED, Disposition.UNAVAILABLE):
            raise CorpusIncompleteError(f"no observation key for {mid}")
        entry = manifest_entry(mid, sha, captured, root=store)
        if not entry.sealed or bool(entry.sha) != (state is Disposition.ACQUIRED):
            raise StoreIntegrityError(f"no sealed observation for {mid}")
        entries[mid] = entry
        if state is Disposition.UNAVAILABLE:
            unavailable[mid] = error
    if entries.keys() != set(report.admitted) or len(entries) != report.membership.n_admitted:
        raise CorpusIncompleteError("ledger and frozen membership differ")
    _freeze_history(previous, directory / "history.jsonl.gz", entries.keys() - unavailable.keys())
    data: dict[str, Any] = {
        "schema": SCHEMA,
        "generation": directory.name,
        "membership": report.membership.to_dict(),
        "admitted": report.admitted,
        "unavailable": unavailable,
        "coverage": asdict(report.coverage),
        "entries": {mid: asdict(entry) for mid, entry in entries.items()},
        "acquisition_start": report.membership.time.isoformat(),
        "sealed_at": datetime.now(timezone.utc).isoformat(),
    }
    tmp = directory / "release.partial"
    tmp.write_text(json.dumps(data, sort_keys=True), encoding="utf-8")
    tmp.replace(directory / "release.json")
    return Release(directory.name, store, directory, entries, unavailable)
