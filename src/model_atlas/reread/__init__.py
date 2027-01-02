"""The fleet re-read runner (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

`driver.interpret_one` is the remote unit a fleet item runs: it builds one model's record and writes nothing.
`driver.run_interpretation` is the local side: the emitted lines are applied, the run's completion is verified, and the
derive pass runs only on a verified complete corpus, as the Hamilton DAG in `nodes` wires them. The report types are
plain data and are defined here, so that `nodes` keeps only its six node functions public. `CoverageReport` is defined in
`ledger`, the one completion check both DAGs share, and is imported here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..derive import DeriveReport
from .ledger import CoverageReport


@dataclass(frozen=True)
class ApplyReport:
    """What the local apply wrote, summed over the emitted lines of one run.

    applied_ids holds the exact successful model ids. models counts them. replayed counts repeated lines. positions to retractions:
    the sums of each applied record's IngestReport, by category. costs: the cost lines, in stream order, as emitted.
    """

    models: int
    replayed: int
    positions: int
    links: int
    anchors: int
    cells: int
    metadata: int
    held: int
    retractions: int
    costs: tuple[dict[str, Any], ...]
    applied_ids: frozenset[str]


@dataclass(frozen=True)
class RereadReport:
    """One corpus re-read: the apply's counts and costs, the derive pass's report, and the coverage the derive gate verified."""

    apply: ApplyReport
    derive: DeriveReport
    coverage: CoverageReport
