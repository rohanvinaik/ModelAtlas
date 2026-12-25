"""Cell: the four-state mask for one bank's position on one entity.

A cell's state is an int mask OR-ing the states still legal:

- `POS`: the bank is positive (+1).
- `NEG`: the bank is negative (-1).
- `ZERO`: a warranted neutral, explicitly 0 and orthogonal.
- `SILENT`: the bank does not apply to this entity at all.

ZERO and SILENT are different bits and neither stands in for the other: 0 is explicit
absence; empty is silence.

`start` opens a cell before any evidence. `intersect` narrows it by an assertion. The
predicates and `sign_of` read it. `entropy_bits` measures the specification bits left
in a set of cells. The mechanism follows GSE `curation/lexicon_builder/cells.py`.

This module is pure: no I/O, no DB import, no side effects, stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

POS = 1
NEG = 2
ZERO = 4
SILENT = 8


def start(bipolar: bool) -> int:
    """The opening mask before any evidence.

    A bipolar bank starts with all four states. A unipolar bank has no declared
    negative pole, so it starts without NEG and can never be -1 (Rohan's rule F040).
    """
    if bipolar:
        return POS | NEG | ZERO | SILENT
    return POS | ZERO | SILENT


def intersect(mask: int, allowed: int) -> int:
    """Narrow a cell by an assertion: the states present in both. Narrowing only."""
    return mask & allowed


def is_decided(mask: int) -> bool:
    """True when exactly one state remains (popcount == 1)."""
    return mask.bit_count() == 1


def is_residual(mask: int) -> bool:
    """True when two or more states remain (popcount >= 2): open degrees of freedom."""
    return mask.bit_count() >= 2


def is_conflict(mask: int) -> bool:
    """True when no state remains (mask == 0)."""
    return mask == 0


def sign_of(mask: int) -> int | None:
    """The sign of a cell decided to POS (+1), NEG (-1) or ZERO (0).

    None for a cell proved SILENT (it has no sign), and for a residual or a conflict
    (no single sign).
    """
    if mask == POS:
        return 1
    if mask == NEG:
        return -1
    if mask == ZERO:
        return 0
    return None


def entropy_bits(masks: Iterable[int]) -> float:
    """The specification bits: the sum of log2(popcount(m)) over the masks.

    A conflict (popcount 0) and a decided cell (popcount 1) each contribute 0.0.
    """
    total = 0.0
    for mask in masks:
        count = mask.bit_count()
        if count >= 2:
            total += math.log2(count)
    return total
