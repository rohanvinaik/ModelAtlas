"""Local owner of inventory, observation releases, audited network builds and atomic publication."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

from .. import db, record
from ..acquisition.discovery import InventoryClient, MembershipPolicy
from ..acquisition.observation import Observation
from ..admin import staging_audit
from ..cards.semantic_read import READER_VERSION
from ..census import write_census
from ..evaluation import run_eval
from ..evaluation.harness import diff_reports
from ..health_audit import run_audit
from ..query_navigate import invalidate_idf_cache
from . import RereadReport
from .acquisition import AcquisitionDispatcher, run_acquisition
from .driver import interpret_one, run_interpretation
from .ledger import Ledger
from .release import Release, open_release, seal_release


def local_records(observations: Iterable[Observation]) -> Iterator[str]:
    """The disconnected interpretation dispatcher."""
    for obs in observations:
        yield record.to_jsonl(interpret_one(obs))


def _publish(network: Path, target: Path) -> None:
    """One rename selects a closed database and its adjacent audit and build manifest."""
    link = target.with_name(f".{network.parent.name}.link")
    link.symlink_to(os.path.relpath(network, target.parent))
    try:
        link.replace(target)
    finally:
        link.unlink(missing_ok=True)


def _prior_evaluation(network: Path, build: Path) -> Path | None:
    """Reuse the serving report, or measure the previous stand-alone database once, read-only."""
    if not network.exists():
        return None
    report = network.resolve().with_name("evaluation.json")
    if network.is_symlink() and report.is_file():
        return report
    with closing(sqlite3.connect(network.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        prior = run_eval(conn).to_dict()
    baseline = build / "baseline.json"
    baseline.write_text(json.dumps(prior), encoding="utf-8")
    return baseline


def _accept(
    conn: sqlite3.Connection,
    build: Path,
    report: RereadReport,
    min_score: float,
    baseline: Path | None,
    explanation: str | None,
) -> None:
    if report.derive.quality_errors:
        raise ValueError(f"derive failed: {report.derive.quality_errors}")
    log = build / "patches.jsonl"
    audit = run_audit(conn, audit_log_path=log)
    (build / "audit.json").write_text(json.dumps(audit.to_dict()), encoding="utf-8")
    if not log.stat().st_size or audit.uncited_canonical_writes:
        raise ValueError("missing or uncited canonical audit")
    try:
        evaluation = run_eval(conn)
    finally:
        invalidate_idf_cache()
    result = evaluation.to_dict()
    if baseline is not None:
        prior = json.loads(baseline.read_text(encoding="utf-8"))
        result["movement"] = diff_reports(prior, result)
        result["ranking_changes"] = {
            name: previous["returned"]
            for name, previous in prior["cases"].items()
            if name in result["cases"] and previous["returned"] != result["cases"][name]["returned"]
        }
        result["explanation"] = explanation
    (build / "evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if False in evaluation.thesis.values():
        raise ValueError(f"evidence checks failed: {evaluation.thesis}")
    if result.get("ranking_changes") and not (explanation or "").strip():
        raise ValueError(f"unexplained ranking changes in {build / 'evaluation.json'}")
    if evaluation.score < min_score:
        raise ValueError(f"evaluation {evaluation.score:.1%} below {min_score:.1%}")


@dataclass(frozen=True)
class Generation:
    root: Path
    name: str

    def __post_init__(self) -> None:
        if not self.name or self.name in (".", "..") or Path(self.name).name != self.name:
            raise ValueError("generation must be a single directory name")

    @property
    def directory(self) -> Path:
        return self.root / "runs" / self.name

    @property
    def store(self) -> Path:
        return self.root / "observations"

    @property
    def network(self) -> Path:
        return self.root / "network.db"

    def acquire(
        self,
        client: InventoryClient,
        policy: MembershipPolicy,
        dispatcher: AcquisitionDispatcher,
        *,
        shard_size: int,
        halt_unreachable_rate: float,
        halt_min_n: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> Release:
        """Resume using the original inventory, or start a new generation. Only complete runs get a release."""
        if (self.directory / "release.json").exists():
            raise FileExistsError(f"{self.name} is sealed, use interpret or choose a new generation")
        with closing(Ledger(self.directory / "ledger.db", run_id=self.name)) as ledger:
            report = run_acquisition(
                client=client,
                filters=filters,
                policy=policy,
                ledger=ledger,
                dispatcher=dispatcher,
                inventory_dir=self.directory,
                shard_size=shard_size,
                halt_min_n=halt_min_n,
                halt_unreachable_rate=halt_unreachable_rate,
            )
            return seal_release(self.directory, self.store, report, ledger, self.network)

    def rebuild(
        self,
        *,
        shard_size: int,
        min_score: float,
        dispatch: Callable[[Iterable[Observation]], Iterator[str]] = local_records,
        baseline: Path | None = None,
        explanation: str | None = None,
    ) -> RereadReport:
        """Build solely from the frozen selection and its metric inputs. Only the final rename changes serving."""
        if not 0 <= min_score <= 1:
            raise ValueError("min_score must be between zero and one")
        release = open_release(self.directory, self.store)
        build = Path(mkdtemp(prefix="build-", dir=self.directory))
        staging = build / "network.db"
        if baseline is None:
            baseline = _prior_evaluation(self.network, build)

        def emit(ids: list[str]) -> Iterator[str]:
            yield from dispatch(release.read(mid) for mid in ids)

        with (
            closing(sqlite3.connect(staging)) as conn,
            staging_audit(build / "patches.jsonl"),
        ):
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            db.init_db(conn)
            release.seed_history(conn)
            report = run_interpretation(
                conn,
                ledger=release,
                membership=frozenset(release.entries),
                dispatcher=emit,
                shard_size=shard_size,
            )
            conn.commit()
            _accept(conn, build, report, min_score, baseline, explanation)

        manifest = {
            "generation": self.name,
            "reader_version": READER_VERSION,
            "source": "../release.json",
            "applied": report.apply.models,
            "derive": asdict(report.derive),
        }
        (build / "build.json").write_text(json.dumps(manifest), encoding="utf-8")
        _publish(staging, self.network)
        return report

    def export_census(self, output: Path) -> None:
        """Regenerate residuals on demand from the exact sealed observations used by this generation."""
        release = open_release(self.directory, self.store)
        observations = (release.read(mid) for mid in release.acquired())
        write_census(observations, self.store, output, generation=self.name)
