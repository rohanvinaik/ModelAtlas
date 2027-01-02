"""Tests for the acquisition DAG (`model_atlas.reread.acquisition`, OpenSpec frozen-observation-repull, W3.2).

The Hugging Face client is a fake that answers from a dict, and its listing is a generator, so discovery is lazy. The store
and the ledger are real and live under `tmp_path`. Nothing reaches the network.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]
from huggingface_hub import ModelInfo
from huggingface_hub.errors import RepositoryNotFoundError

from model_atlas.acquisition.discovery import MembershipManifest, MembershipPolicy
from model_atlas.reread import acquisition as acq
from model_atlas.reread.acquisition import (
    AcquireOutcome,
    LocalAcquisitionDispatcher,
    SystemicUnreachabilityError,
    coverage,
    run_acquisition,
)
from model_atlas.reread.ledger import Disposition, Ledger
from model_atlas.sources.huggingface import ClientProbe, HuggingFaceAdapter

SHA = "0123456789abcdef0123456789abcdef01234567"
CONFIG = '{"model_type": "llama"}\n'
README = "# Card\n"
PRESENT = ClientProbe("present", None)
ABSENT = ClientProbe("absent", None)
RUN = "run-1"


def _unreachable() -> ClientProbe:
    return ClientProbe("unreachable", ConnectionError("network down"))


def _repo_missing() -> ClientProbe:
    response = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/api/models/acme/gone"))
    return ClientProbe("repo-missing", RepositoryNotFoundError("missing", response=response))


@dataclass
class Remote:
    """What the fake Hub answers for one model: its listing likes, its metadata call and its artifact calls."""

    likes: int | None
    metadata: tuple[ModelInfo | None, ClientProbe]
    artifacts: dict[str, tuple[str | None, ClientProbe]] = field(default_factory=dict)


def healthy(model_id: str, likes: int | None = 10) -> Remote:
    """A model whose metadata is present and whose mandatory files are present."""
    return Remote(
        likes=likes,
        metadata=(ModelInfo(id=model_id, sha=SHA), PRESENT),
        artifacts={"config.json": (CONFIG, PRESENT), "README.md": (README, PRESENT)},
    )


def repo_missing(likes: int | None = 10) -> Remote:
    """A model whose repository is gone: the metadata call is repo-missing and no file is fetched."""
    return Remote(likes=likes, metadata=(None, _repo_missing()))


def unreachable(likes: int | None = 10) -> Remote:
    """A model whose metadata call fails transiently."""
    return Remote(likes=likes, metadata=(None, _unreachable()))


class FakeHub:
    """A fake Hugging Face client. `list_inventory` streams its rows lazily; the fetch calls answer from `remotes`."""

    def __init__(self, remotes: dict[str, Remote]) -> None:
        self.remotes = remotes
        self.rows_yielded = 0
        self.metadata_calls: list[str] = []

    def list_inventory(self, **filters: Any) -> Iterator[SimpleNamespace]:
        for model_id, remote in self.remotes.items():
            self.rows_yielded += 1
            yield SimpleNamespace(id=model_id, likes=remote.likes)

    def fetch_model_info(self, model_id: str, *, expand: Any = None) -> tuple[ModelInfo | None, ClientProbe]:
        self.metadata_calls.append(model_id)
        return self.remotes[model_id].metadata

    def fetch_artifact(
        self, model_id: str, filename: str, *, revision: str | None = None
    ) -> tuple[str | None, ClientProbe]:
        return self.remotes[model_id].artifacts[filename]


class OneOutcome:
    """A dispatcher that answers the first pending id only, so every other pending id stays PLANNED."""

    def run(self, model_ids: list[str]) -> Iterator[AcquireOutcome]:
        yield AcquireOutcome(model_ids[0], Disposition.ACQUIRED, None)


def _dispatcher(hub: FakeHub, root: Path) -> LocalAcquisitionDispatcher:
    return LocalAcquisitionDispatcher(cast(HuggingFaceAdapter, hub), root=root)


def _manifest_lines(root: Path, model_id: str) -> int:
    """How many manifest lines the store holds for one model."""
    lines = (root / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    return sum(1 for line in lines if json.loads(line)["model_id"] == model_id)


def _error_classes(db: Path) -> dict[str, str | None]:
    """Each model's error_class as the ledger stored it, for this run."""
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT model_id, error_class FROM dispositions WHERE run_id = ?", (RUN,)).fetchall()
    return dict(rows)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return tmp_path / "store"


@pytest.fixture
def db(tmp_path: Path) -> Path:
    return tmp_path / "ledger.db"


def test_discovery_is_lazy_and_nothing_is_listed_until_it_is_consumed() -> None:
    hub = FakeHub({"acme/a": healthy("acme/a")})
    stream = acq.discovered(hub, None)
    assert hub.rows_yielded == 0
    assert next(stream).model_id == "acme/a"
    assert hub.rows_yielded == 1


def test_a_below_floor_model_is_not_admitted_planned_or_given_a_ledger_row(db: Path, root: Path) -> None:
    hub = FakeHub(
        {
            "acme/above": healthy("acme/above", likes=10),
            "acme/below": healthy("acme/below", likes=2),
            "acme/floor": healthy("acme/floor", likes=5),
            "acme/unliked": healthy("acme/unliked", likes=None),
        }
    )
    ledger = Ledger(db, run_id=RUN)
    report = run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=ledger)
    assert report.membership.n_discovered == 4
    assert report.membership.n_admitted == 2
    assert hub.metadata_calls == ["acme/above", "acme/floor"]
    assert ledger.disposition("acme/below") is None
    assert ledger.disposition("acme/unliked") is None
    assert ledger.counts()[Disposition.EXCLUDED] == 0
    assert report.coverage.members == 2
    assert report.coverage.complete is True


def test_each_disposition_is_recorded_with_its_error_class(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/ok": healthy("acme/ok"), "acme/gone": repo_missing(), "acme/down": unreachable()})
    ledger = Ledger(db, run_id=RUN)
    run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=ledger)
    assert ledger.disposition("acme/ok") is Disposition.ACQUIRED
    assert ledger.disposition("acme/gone") is Disposition.UNAVAILABLE
    assert ledger.disposition("acme/down") is Disposition.UNRESOLVED
    assert _error_classes(db) == {
        "acme/ok": None,
        "acme/gone": "RepositoryNotFoundError",
        "acme/down": "ConnectionError",
    }


def test_an_unreachable_model_is_unresolved_and_the_run_is_incomplete_with_no_halt(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/ok": healthy("acme/ok"), "acme/down": unreachable()})
    ledger = Ledger(db, run_id=RUN)
    report = run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=ledger)
    assert ledger.disposition("acme/down") is Disposition.UNRESOLVED
    assert report.coverage.complete is False
    assert report.coverage.uncovered == ("acme/down",)
    assert report.coverage.unresolved == 1


def test_three_unreachable_models_do_not_halt_while_the_halt_is_off(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/a": unreachable(), "acme/b": unreachable(), "acme/c": unreachable()})
    report = run_acquisition(
        client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=Ledger(db, run_id=RUN)
    )
    assert report.coverage.unresolved == 3
    assert report.coverage.complete is False


def test_a_resumed_run_dispatches_only_the_pending_ids_and_writes_no_second_observation(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/ok": healthy("acme/ok"), "acme/down": unreachable()})
    first = run_acquisition(
        client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=Ledger(db, run_id=RUN)
    )
    assert first.coverage.complete is False
    hub.remotes["acme/down"] = healthy("acme/down")  # the outage ends
    # A fresh handle on the same ledger file and the same store, as after a restart.
    ledger = Ledger(db, run_id=RUN)
    resumed = run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=ledger)
    assert hub.metadata_calls.count("acme/ok") == 1  # acquired in the first run, never dispatched again
    assert hub.metadata_calls.count("acme/down") == 2  # unreachable in the first run, retried in the second
    assert _manifest_lines(root, "acme/ok") == 1
    assert _manifest_lines(root, "acme/down") == 2  # the unsealed first attempt, then the retry
    assert ledger.disposition("acme/down") is Disposition.ACQUIRED
    assert resumed.coverage.complete is True
    assert resumed.coverage.acquired == 2


def test_a_repo_missing_model_is_unavailable_and_counts_toward_completion(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/ok": healthy("acme/ok"), "acme/gone": repo_missing()})
    ledger = Ledger(db, run_id=RUN)
    report = run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root), ledger=ledger)
    assert ledger.disposition("acme/gone") is Disposition.UNAVAILABLE
    assert report.coverage.unavailable == 1
    assert report.coverage.uncovered == ()
    assert report.coverage.complete is True


def test_coverage_is_the_ledgers_check_against_the_admitted_membership(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/a": healthy("acme/a"), "acme/b": healthy("acme/b")})
    ledger = Ledger(db, run_id=RUN)
    report = run_acquisition(client=hub, policy=MembershipPolicy(), dispatcher=OneOutcome(), ledger=ledger)
    assert report.coverage == ledger.coverage(frozenset({"acme/a", "acme/b"}))
    assert report.coverage.uncovered == ("acme/b",)
    assert report.coverage.complete is False


def test_an_admitted_id_with_no_ledger_row_is_uncovered(db: Path) -> None:
    manifest = MembershipManifest(
        policy=MembershipPolicy(), filters={}, n_discovered=1, n_admitted=1, time=datetime.now(timezone.utc)
    )
    report = coverage(0, (["acme/never-planned"], manifest), Ledger(db, run_id=RUN))
    assert report.uncovered == ("acme/never-planned",)
    assert report.complete is False


def test_the_systemic_halt_fires_above_the_rate_once_the_minimum_count_is_dispatched(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/a": unreachable(), "acme/b": unreachable(), "acme/c": unreachable()})
    ledger = Ledger(db, run_id=RUN)
    with pytest.raises(SystemicUnreachabilityError, match="3 of 3 dispatched items ended UNRESOLVED"):
        run_acquisition(
            client=hub,
            policy=MembershipPolicy(),
            dispatcher=_dispatcher(hub, root),
            ledger=ledger,
            halt_unreachable_rate=0.5,
            halt_min_n=3,
        )
    # The outcomes were recorded before the halt was raised.
    assert [ledger.disposition(model_id) for model_id in ("acme/a", "acme/b", "acme/c")] == [
        Disposition.UNRESOLVED
    ] * 3


def test_the_systemic_halt_waits_for_the_minimum_count(db: Path, root: Path) -> None:
    hub = FakeHub({"acme/a": unreachable(), "acme/b": unreachable(), "acme/c": unreachable()})
    report = run_acquisition(
        client=hub,
        policy=MembershipPolicy(),
        dispatcher=_dispatcher(hub, root),
        ledger=Ledger(db, run_id=RUN),
        halt_unreachable_rate=0.5,
        halt_min_n=4,
    )
    assert report.coverage.unresolved == 3
    assert report.coverage.complete is False


@pytest.mark.parametrize("rate", [2 / 3, 0.9])
def test_the_systemic_halt_does_not_fire_at_or_below_the_rate(tmp_path: Path, rate: float) -> None:
    # Two of three dispatched items end UNRESOLVED. 2/3 is not above 2/3, and 2/3 is below 0.9.
    hub = FakeHub({"acme/a": unreachable(), "acme/b": unreachable(), "acme/c": healthy("acme/c")})
    report = run_acquisition(
        client=hub,
        policy=MembershipPolicy(),
        dispatcher=_dispatcher(hub, tmp_path / "store"),
        ledger=Ledger(tmp_path / "ledger.db", run_id=RUN),
        halt_unreachable_rate=rate,
        halt_min_n=3,
    )
    assert report.coverage.unresolved == 2
    assert report.coverage.complete is False


def test_the_local_dispatcher_classifies_sealed_present_repo_missing_and_unsealed(root: Path) -> None:
    hub = FakeHub(
        {
            "acme/a-sealed": healthy("acme/a-sealed"),
            "acme/b-no-readme": Remote(
                likes=10,
                metadata=(ModelInfo(id="acme/b-no-readme", sha=SHA), PRESENT),
                artifacts={"config.json": (CONFIG, PRESENT), "README.md": (None, ABSENT)},
            ),
            "acme/c-gone": repo_missing(),
            "acme/d-unreachable": unreachable(),
            "acme/e-config-down": Remote(
                likes=10,
                metadata=(ModelInfo(id="acme/e-config-down", sha=SHA), PRESENT),
                artifacts={"config.json": (None, _unreachable()), "README.md": (README, PRESENT)},
            ),
        }
    )
    outcomes = {outcome.model_id: outcome for outcome in _dispatcher(hub, root).run(sorted(hub.remotes))}
    assert outcomes["acme/a-sealed"] == AcquireOutcome("acme/a-sealed", Disposition.ACQUIRED, None)
    assert outcomes["acme/b-no-readme"] == AcquireOutcome("acme/b-no-readme", Disposition.ACQUIRED, None)
    assert outcomes["acme/c-gone"] == AcquireOutcome("acme/c-gone", Disposition.UNAVAILABLE, "RepositoryNotFoundError")
    assert outcomes["acme/d-unreachable"] == AcquireOutcome(
        "acme/d-unreachable", Disposition.UNRESOLVED, "ConnectionError"
    )
    assert outcomes["acme/e-config-down"] == AcquireOutcome(
        "acme/e-config-down", Disposition.UNRESOLVED, "ConnectionError"
    )


def test_the_dag_has_exactly_its_six_nodes_and_run_acquisition_is_not_one() -> None:
    dag = hamilton_driver.Builder().with_modules(acq._NODES).build()
    names = {variable.name for variable in dag.list_available_variables()}
    nodes = {"discovered", "membership", "planned", "dispatched", "coverage", "snapshot"}
    inputs = {"client", "policy", "dispatcher", "ledger", "filters", "halt_unreachable_rate", "halt_min_n"}
    assert names == nodes | inputs | {"inventory_dir", "shard_size"}


def test_halt_prevents_submission_of_the_remaining_five(db: Path, root: Path) -> None:
    hub = FakeHub({f"acme/{i}": unreachable() for i in range(7)})
    ledger = Ledger(db, run_id=RUN)
    with pytest.raises(SystemicUnreachabilityError, match="2 of 2.*ConnectionError"):
        run_acquisition(
            client=hub, policy=MembershipPolicy(), dispatcher=_dispatcher(hub, root),
            ledger=ledger, halt_min_n=2, halt_unreachable_rate=0.5,
        )
    assert hub.metadata_calls == ["acme/0", "acme/1"]
    assert ledger.counts()[Disposition.PLANNED] == 5
    assert ledger.counts()[Disposition.UNRESOLVED] == 2
