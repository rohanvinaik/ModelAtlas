"""The fleet re-read runner (OpenSpec trusted-reextraction-pipeline, P3b; R37, R38).

`driver.reread_one` is the remote unit a fleet item runs: it builds one model's record and writes nothing.
`driver.run_reread` is the local side: the emitted lines are applied and the derive pass runs, as the Hamilton DAG in
`nodes` wires them. The report types are plain data and are defined here, so that `nodes` keeps only its five node
functions public.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..derive import DeriveReport


@dataclass(frozen=True)
class ApplyReport:
    """What the local apply wrote, summed over the emitted lines of one run.

    models: ModelRecord lines applied. replayed: lines skipped as repeats within the run. positions to retractions:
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


@dataclass(frozen=True)
class RereadReport:
    """One corpus re-read: the apply's counts and costs, with the derive pass's report."""

    apply: ApplyReport
    derive: DeriveReport
