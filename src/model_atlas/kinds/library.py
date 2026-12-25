"""Exemplars and graded resemblance: the library side of kind recognition.

A fingerprint recalls the kinds it most resembles. Resemblance is graded Jaccard
over two feature sets. import_set keeps the top k exemplars that clear the floor
and returns their rule roots, deduplicated in ranked order. Pure: stdlib only,
no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Exemplar:
    name: str
    features: frozenset[str]
    rule_root: str


def resemblance(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def import_set(
    fp: frozenset[str],
    exemplars: Sequence[Exemplar],
    k: int = 3,
    floor: float = 0.3,
) -> list[str]:
    scored = [(resemblance(fp, ex.features), ex) for ex in exemplars]
    scored.sort(key=lambda pair: (-pair[0], pair[1].name))
    roots: list[str] = []
    seen: set[str] = set()
    for score, ex in scored[:k]:
        if score >= floor and ex.rule_root not in seen:
            seen.add(ex.rule_root)
            roots.append(ex.rule_root)
    return roots
