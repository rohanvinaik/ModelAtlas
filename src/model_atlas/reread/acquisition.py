"""The acquisition DAG (OpenSpec frozen-observation-repull, W3.2; designs D4 to D7).

Hamilton wires the six nodes by parameter name, in dependency order:

    discovered -> membership -> planned -> dispatched -> coverage -> snapshot

`discovered` is the lazy inventory of `discovery.discover`. `membership` admits the models the policy selects. A model the
policy does not admit is not planned and has no ledger row; the manifest records the boundary (D6). `planned` writes each
admitted id as PLANNED. `dispatched` runs the pending admitted ids through the dispatcher and records each outcome. The
pending set is the ledger's PLANNED and UNRESOLVED ids that are admitted, so a resumed run never dispatches an id that is
already ACQUIRED: `acquire_one` stamps a new capture time into the store key, so a second acquisition would write a second
observation. `coverage` calls the ledger's shared completion check, `Ledger.coverage`, against the admitted membership (D5);
the `CoverageReport` it returns is imported from `reread.ledger`. The coordinator uses `snapshot` to seal the release.

`LocalAcquisitionDispatcher` and the SquishOS dispatcher in `fleet` both use the same local store writer.

`run_acquisition` is not a node. Hamilton collects every public function defined in the module it is given, so the driver
is built over `_NODES`, a module object that holds exactly the six node functions (see the comment above it).
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from hamilton import driver as hamilton_driver  # type: ignore[import-untyped]

from ..acquisition import discovery
from ..acquisition.acquire import MANDATORY_FILES, acquire_one, sealable
from ..acquisition.discovery import DiscoveredModel, InventoryClient, MembershipManifest, MembershipPolicy
from ..acquisition.inventory import inventory
from ..acquisition.observation import Observation, Reachability
from ..acquisition.store import ManifestEntry, write_observation
from ..config import OBSERVATION_STORE_DIR
from ..sources.huggingface import HuggingFaceAdapter
from .ledger import CoverageReport, Disposition, Ledger

# The probe states that count as a failure. Their error class is recorded; the other states have none.
_FAILED = frozenset({Reachability.UNREACHABLE, Reachability.REPO_MISSING})


class SystemicUnreachabilityError(Exception):
    """A dispatch in which the share of its pending items that ended UNRESOLVED exceeds the halt rate (design D6)."""


@dataclass(frozen=True)
class AcquireOutcome:
    """One dispatched item's result: its id, its ledger disposition, and the error class when it failed."""

    model_id: str
    disposition: Disposition
    error_class: str | None
    entry: ManifestEntry | None = field(default=None, compare=False)


class AcquisitionDispatcher(Protocol):
    """Runs acquisition for a list of model ids and yields one outcome per id."""

    def run(self, model_ids: list[str]) -> Iterator[AcquireOutcome]: ...


def _error_class(observation: Observation) -> str | None:
    """The error class of the first failing probe, in the order metadata, config.json, README.md. None when none failed."""
    block = observation.reachability
    probes = [block.metadata, *(block.artifacts.get(name) for name in MANDATORY_FILES)]
    for probe in probes:
        if probe is not None and probe.state in _FAILED:
            return probe.error_class
    return None


def persist(observation: Observation, root: Path) -> AcquireOutcome:
    """Only the coordinator writes the store. A repo-missing response describes access with this run's credentials."""
    model_id = observation.model_id
    entry = write_observation(observation, root=root, sealed=sealable(observation))
    metadata = observation.reachability.metadata.state
    if entry.sealed and metadata is Reachability.PRESENT:
        return AcquireOutcome(model_id, Disposition.ACQUIRED, None, entry)
    if entry.sealed and metadata is Reachability.REPO_MISSING:
        return AcquireOutcome(model_id, Disposition.UNAVAILABLE, _error_class(observation), entry)
    error = "MissingRevision" if metadata is Reachability.PRESENT and not entry.sha else _error_class(observation)
    return AcquireOutcome(model_id, Disposition.UNRESOLVED, error, entry)


class LocalAcquisitionDispatcher:
    """The in-process dispatcher: `acquire_one` for each id, then the disposition of the observation it wrote.

    The manifest entry's `sealed` flag and the observation's metadata probe decide the disposition.
    """

    def __init__(self, client: HuggingFaceAdapter, root: Path = OBSERVATION_STORE_DIR) -> None:
        self.client = client
        self.root = root

    def run(self, model_ids: list[str]) -> Iterator[AcquireOutcome]:
        for model_id in model_ids:
            yield persist(acquire_one(model_id, client=self.client, root=None), self.root)


@dataclass(frozen=True)
class AcquisitionReport:
    """The run-level report: the recorded membership boundary and the ledger's coverage of it. It is returned, not written."""

    membership: MembershipManifest
    coverage: CoverageReport
    admitted: tuple[str, ...]


def discovered(client: Any, filters: dict[str, Any] | None) -> Iterator[DiscoveredModel]:
    """The inventory as a lazy stream. Nothing is listed until `membership` consumes it.

    `client` is annotated Any because Hamilton checks each runtime input against its annotation with isinstance, which
    cannot check the InventoryClient protocol (nodes.py annotates its dispatcher the same way).
    """
    return discovery.discover(client, filters=filters)


def membership(
    discovered: Iterator[DiscoveredModel],
    policy: MembershipPolicy,
    filters: dict[str, Any] | None,
    inventory_dir: Path | None = None,
) -> tuple[list[str], MembershipManifest]:
    """The admitted model ids, in stream order, and the manifest. A model the policy does not admit gets no ledger row."""
    if inventory_dir is not None:
        return inventory(inventory_dir, discovered, policy, filters)
    return discovery.resolve_membership(discovered, policy, filters=filters)


def planned(membership: tuple[list[str], MembershipManifest], ledger: Ledger) -> int:
    """Write each admitted id as PLANNED and return how many there are. A re-plan keeps the dispositions already recorded."""
    admitted, _manifest = membership
    ledger.plan(admitted)
    return len(admitted)


def dispatched(
    planned: int,
    membership: tuple[list[str], MembershipManifest],
    dispatcher: Any,
    ledger: Ledger,
    halt_unreachable_rate: float | None,
    halt_min_n: int,
    shard_size: int,
) -> int:
    """Finish and durably account for each bounded shard before submitting any further work."""
    admitted, _manifest = membership
    admitted_ids = frozenset(admitted)
    pending = [model_id for model_id in ledger.unresolved() if model_id in admitted_ids]
    attempted = unresolved = 0
    causes: set[str] = set()
    while attempted < len(pending):
        # Hit the first decision point exactly. Thereafter use the configured fleet shard size.
        stop = attempted + shard_size
        if halt_unreachable_rate is not None and attempted < halt_min_n:
            stop = min(stop, halt_min_n)
        shard = pending[attempted:stop]
        remaining = set(shard)
        for outcome in dispatcher.run(shard):
            if outcome.model_id not in remaining:
                raise ValueError(f"duplicate or unrequested acquisition: {outcome.model_id}")
            remaining.remove(outcome.model_id)
            entry = outcome.entry
            if entry and entry.model_id != outcome.model_id:
                raise ValueError(f"observation key belongs to another model: {outcome.model_id}")
            ledger.record(
                outcome.model_id, outcome.disposition, error_class=outcome.error_class,
                sha=entry.sha if entry else None, captured_at=entry.captured_at if entry else None,
            )
            if outcome.disposition is Disposition.UNRESOLVED:
                unresolved += 1
                causes.add(outcome.error_class or "unknown")
        attempted += len(shard)
        if remaining:
            unresolved += len(remaining)
            causes.add("missing outcome")
        if halt_unreachable_rate is not None and attempted >= halt_min_n and unresolved / attempted > halt_unreachable_rate:
            raise SystemicUnreachabilityError(
                f"{unresolved} of {attempted} dispatched items ended UNRESOLVED ({unresolved / attempted:.1%}), "
                f"above the halt rate {halt_unreachable_rate:.1%}: {sorted(causes)}"
            )
    return len(pending)


def coverage(
    dispatched: int,
    membership: tuple[list[str], MembershipManifest],
    ledger: Ledger,
) -> CoverageReport:
    """The ledger's shared completion check against the admitted membership (D5)."""
    admitted, _manifest = membership
    return ledger.coverage(frozenset(admitted))


def snapshot(
    coverage: CoverageReport,
    membership: tuple[list[str], MembershipManifest],
) -> AcquisitionReport:
    """The membership boundary and coverage the coordinator needs to seal this run."""
    admitted, manifest = membership
    return AcquisitionReport(membership=manifest, coverage=coverage, admitted=tuple(admitted))


# Hamilton collects every public function defined in the module it is given (hamilton.graph_utils.find_functions), so the
# module itself would also make `run_acquisition` a node. The driver is built over this module object instead. It holds the
# six node functions and nothing else, and it carries this module's name, so Hamilton's submodule check accepts them. It is
# not registered in sys.modules.
_NODES = types.ModuleType(__name__)
vars(_NODES).update(
    discovered=discovered,
    membership=membership,
    planned=planned,
    dispatched=dispatched,
    coverage=coverage,
    snapshot=snapshot,
)


def run_acquisition(
    *,
    client: InventoryClient,
    policy: MembershipPolicy,
    dispatcher: AcquisitionDispatcher,
    ledger: Ledger,
    filters: dict[str, Any] | None = None,
    halt_unreachable_rate: float | None = None,
    halt_min_n: int = 50,
    shard_size: int = 100,
    inventory_dir: Path | None = None,
) -> AcquisitionReport:
    """Build the acquisition DAG over its six nodes and execute `snapshot`.

    A model that cannot be reached or is repo-missing is recorded in the ledger and shows in the coverage; it is not raised.
    The systemic halt is off unless `halt_unreachable_rate` is given (D6).
    """
    if shard_size < 1 or halt_min_n < 1:
        raise ValueError("shard_size and halt_min_n must be positive")
    if halt_unreachable_rate is not None and not 0 <= halt_unreachable_rate <= 1:
        raise ValueError("halt_unreachable_rate must be between zero and one")
    dag = hamilton_driver.Builder().with_modules(_NODES).build()
    result = dag.execute(
        ["snapshot"],
        inputs={
            "client": client,
            "policy": policy,
            "dispatcher": dispatcher,
            "ledger": ledger,
            "filters": filters,
            "halt_unreachable_rate": halt_unreachable_rate,
            "halt_min_n": halt_min_n,
            "shard_size": shard_size,
            "inventory_dir": inventory_dir,
        },
    )
    report: AcquisitionReport = result["snapshot"]
    return report
