"""Standing: the pure types and decisions for how a claim is held.

`Status` and `Resolution` are string enums. `Standing` pairs one of each with the
`Provenance` that warrants it. `weakest` and `accepts` are pure decisions over them.

This module is pure: no I/O, no DB import, no side effects. `Provenance` comes from
`contract`, the pure type layer.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

from .contract import Provenance


class Status(str, Enum):
    KNOWN = "known"
    INTERPOLATED = "interpolated"
    PROPOSED = "proposed"


STATUS_RANK: dict[Status, int] = {
    Status.PROPOSED: 0,
    Status.INTERPOLATED: 1,
    Status.KNOWN: 2,
}


class Resolution(str, Enum):
    RESOLVED = "resolved"
    PARTIAL = "partial"
    UNRESOLVED = "unresolved"
    CONFLICTING = "conflicting"


@dataclass(frozen=True)
class Standing:
    status: Status
    resolution: Resolution
    warrant: tuple[Provenance, ...] = ()


def weakest(statuses: Iterable[Status]) -> Status:
    """The member of `statuses` with the minimum STATUS_RANK.

    Returns KNOWN for an empty iterable. Raises ValueError if any item is not a Status.
    """
    items = list(statuses)
    for status in items:
        if not isinstance(status, Status):
            raise ValueError(f"weakest: not a Status: {status!r}")
    if not items:
        return Status.KNOWN
    return min(items, key=lambda status: STATUS_RANK[status])


def accepts(
    s: Standing,
    allow: frozenset[Status],
    *,
    require_resolved: bool = True,
) -> bool:
    """False if the status is PROPOSED; False if require_resolved and the resolution
    is not RESOLVED; otherwise whether the status is in `allow`.
    """
    if s.status is Status.PROPOSED:
        return False
    if require_resolved and s.resolution is not Resolution.RESOLVED:
        return False
    return s.status in allow
