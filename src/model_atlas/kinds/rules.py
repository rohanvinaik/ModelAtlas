"""Kind rules: presumptions and censors for one recognized kind.

A kind brings presumptions, which are defeasible priors over (predicate, value)
facts, and censors, which forbid a value outright. ``apply_kind`` reads one kind's
rules against one model's stated facts. No I/O and no DB.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..standing import Resolution, Status


@dataclass(frozen=True)
class Presumption:
    """By default, a model of this kind has ``predicate = value``. Defeasible."""

    predicate: str
    value: str
    provenance: str


@dataclass(frozen=True)
class Censor:
    """A model of this kind cannot have ``predicate = forbidden``. Hard."""

    predicate: str
    forbidden: str
    provenance: str


@dataclass(frozen=True)
class Fact:
    value: str
    status: Status
    resolution: Resolution
    provenance: str


@dataclass(frozen=True)
class Conflict:
    predicate: str
    value: str
    censor_provenance: str


@dataclass(frozen=True)
class KindReading:
    facts: dict[str, Fact]
    conflicts: tuple[Conflict, ...]


def classify_predicate(
    has_stated: bool,
    stated_forbidden: bool,
    has_presumed: bool,
    presumed_forbidden: bool,
) -> str:
    """Name the standing of one predicate as a string code.

    A stated value takes precedence over a presumed one. Returns "stated_censored"
    or "stated" when a value is stated, "presumed_censored" or "presumed" when only
    a presumed value exists, and "absent" when neither exists.
    """
    if has_stated:
        return "stated_censored" if stated_forbidden else "stated"
    if has_presumed:
        return "presumed_censored" if presumed_forbidden else "presumed"
    return "absent"


def _presumed_map(presumptions: Sequence[Presumption]) -> dict[str, tuple[str, str]]:
    """One (value, provenance) per predicate; raises ValueError if the kind is malformed.

    Presumptions that agree on predicate and value are one presumption: their
    provenances are kept together, sorted and joined with "; ". Two different values
    for one predicate is a kind-authoring bug. The error names the smallest such
    predicate with its sorted values, so the message does not depend on input order.
    """
    values: dict[str, set[str]] = {}
    provenances: dict[str, set[str]] = {}
    for presumption in presumptions:
        values.setdefault(presumption.predicate, set()).add(presumption.value)
        provenances.setdefault(presumption.predicate, set()).add(
            presumption.provenance
        )
    for predicate in sorted(values):
        distinct_values = values[predicate]
        if len(distinct_values) > 1:
            raise ValueError(
                f"malformed kind: predicate {predicate!r} "
                f"has conflicting presumed values {sorted(distinct_values)!r}"
            )
    return {
        predicate: (
            next(iter(values[predicate])),
            "; ".join(sorted(provenances[predicate])),
        )
        for predicate in sorted(values)
    }


def apply_kind(
    stated: dict[str, str],
    presumptions: Sequence[Presumption],
    censors: Sequence[Censor],
) -> KindReading:
    """Read one kind's presumptions and censors against one model's stated facts."""
    presumed = _presumed_map(presumptions)
    censored: dict[tuple[str, str], list[Censor]] = {}
    for censor in censors:
        censored.setdefault((censor.predicate, censor.forbidden), []).append(censor)
    facts: dict[str, Fact] = {}
    conflicts: set[Conflict] = set()
    for predicate in sorted(set(stated) | set(presumed)):
        has_stated = predicate in stated
        has_presumed = predicate in presumed
        stated_value = stated.get(predicate, "")
        presumed_value, presumed_provenance = presumed.get(predicate, ("", ""))
        stated_hits = censored.get((predicate, stated_value), []) if has_stated else []
        presumed_hits = (
            censored.get((predicate, presumed_value), []) if has_presumed else []
        )
        code = classify_predicate(
            has_stated, bool(stated_hits), has_presumed, bool(presumed_hits)
        )
        if code == "stated":
            facts[predicate] = Fact(
                stated_value, Status.KNOWN, Resolution.RESOLVED, "stated"
            )
        elif code == "stated_censored":
            facts[predicate] = Fact(
                stated_value, Status.PROPOSED, Resolution.CONFLICTING, "stated"
            )
            conflicts.update(
                Conflict(predicate, stated_value, hit.provenance) for hit in stated_hits
            )
        elif code == "presumed":
            facts[predicate] = Fact(
                presumed_value,
                Status.INTERPOLATED,
                Resolution.RESOLVED,
                presumed_provenance,
            )
        elif code == "presumed_censored":
            conflicts.update(
                Conflict(predicate, presumed_value, hit.provenance)
                for hit in presumed_hits
            )
    ordered = sorted(
        conflicts, key=lambda c: (c.predicate, c.value, c.censor_provenance)
    )
    return KindReading(facts=facts, conflicts=tuple(ordered))
