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

The four-state mask is the magnitude/sign special case. Alongside it sits the
CONFIGURATION-CELL (`PositionCell`): a possibility set over a bank geometry's admissible
configurations `X_B`, held SYMBOLICALLY as a `geometry.Region` (a union of boxes: masks for
magnitudes and paths, required/excluded set pairs for memberships, witnesses and a distance
range for graphs), never enumerated. `start`, `intersect` and `sign_of` accept either form
(a bool / int mask, or a `BankGeometry` / `PositionCell`) and the mask forms behave exactly as
before. The only mutation of a configuration-cell is `intersect(cell, region)`; it never widens.
`union`, `empty`, `entails` and `possible` read and combine cells; `sign_of`, `depth_of`,
`path_of` and `navigation` are the lossy navigation projections; `cell_bits` is log2|C|.

This module is pure: no I/O, no DB import, no side effects. It imports the stdlib and the
content-free `cards.geometry` algebra.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple, overload

from .cards.geometry import (
    BEYOND_HIGH,
    BEYOND_LOW,
    BankGeometry,
    Box,
    Constituent,
    GeometryError,
    Graph,
    GraphPart,
    Magnitude,
    Mask,
    Membership,
    Part,
    Path,
    Region,
    SetPart,
    _meet,  # part-level meet, shared with `intersect_regions`
    _part_empty,
    admissible,
    admits_silence,
    intersect_regions,
    is_empty,
    union_regions,
)

POS = 1
NEG = 2
ZERO = 4
SILENT = 8


@overload
def start(bipolar: bool) -> int: ...
@overload
def start(bipolar: BankGeometry) -> PositionCell: ...
def start(bipolar: bool | BankGeometry) -> int | PositionCell:
    """The opening cell before any evidence.

    Given a bool: the four-state mask. A bipolar bank starts with all four states. A unipolar
    bank has no declared negative pole, so it starts without NEG and can never be -1 (the maintainer's
    rule F040).

    Given a `BankGeometry`: the configuration-cell holding the whole admissible space `X_B`
    (every configuration the geometry admits plus the SILENT one), respecting the geometry's
    polarity and open regions.
    """
    if isinstance(bipolar, BankGeometry):
        return PositionCell(bipolar, admissible(bipolar))
    if bipolar:
        return POS | NEG | ZERO | SILENT
    return POS | ZERO | SILENT


@overload
def intersect(mask: int, allowed: int) -> int: ...
@overload
def intersect(mask: PositionCell, allowed: Region) -> PositionCell: ...
def intersect(
    mask: int | PositionCell, allowed: int | Region
) -> int | PositionCell:
    """Narrow a cell by an assertion: the states present in both. Narrowing only.

    On masks, the bitwise AND. On a configuration-cell and a `Region` (a compiled
    restriction), the cell narrowed to the configurations in both: the only mutation of a
    configuration-cell, which never widens it. A region of another geometry version raises
    `GeometryError("version_mismatch")`.
    """
    if isinstance(mask, PositionCell) and isinstance(allowed, Region):
        return PositionCell(mask.geometry, intersect_regions(mask.region, allowed))
    if isinstance(mask, int) and isinstance(allowed, int):
        return mask & allowed
    raise GeometryError("cell_mismatch")


def is_decided(mask: int) -> bool:
    """True when exactly one state remains (popcount == 1)."""
    return mask.bit_count() == 1


def is_residual(mask: int) -> bool:
    """True when two or more states remain (popcount >= 2): open degrees of freedom."""
    return mask.bit_count() >= 2


def is_conflict(mask: int) -> bool:
    """True when no state remains (mask == 0)."""
    return mask == 0


@overload
def sign_of(mask: int) -> int | None: ...
@overload
def sign_of(mask: PositionCell, constituent: str = "") -> int | None: ...
def sign_of(mask: int | PositionCell, constituent: str = "") -> int | None:
    """The sign of a cell decided to POS (+1), NEG (-1) or ZERO (0).

    None for a cell proved SILENT (it has no sign), and for a residual or a conflict
    (no single sign).

    Given a configuration-cell: the sign of its navigation magnitude (`constituent`, else the
    geometry's authored rule with first-magnitude fallback), decided only when the cell cannot be SILENT and every
    admitted point, and every unnamed position past an open end, lies on one side of the
    reference (+1, -1, or 0 for the reference alone). On a pure-magnitude cell this agrees
    with the mask form.
    """
    if isinstance(mask, PositionCell):
        if not constituent and mask.geometry.navigation is not None:
            return navigation(mask).sign
        return _cell_sign(mask, constituent)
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


# ------------------------------------------------------------ configuration-cell


@dataclass(frozen=True)
class PositionCell:
    """The configurations of a bank geometry still possible: a symbolic subset of `X_B`.

    `region` is a union of boxes over the geometry's constituents (never an enumeration); an
    empty region is an inconsistent cell. Build one with `start(geometry)`, narrow it with
    `intersect(cell, region)`.
    """

    geometry: BankGeometry
    region: Region

    def __post_init__(self) -> None:
        if self.region.geometry_version != self.geometry.geometry_version:
            raise GeometryError("version_mismatch")


def _as_region(other: Region | PositionCell) -> Region:
    return other.region if isinstance(other, PositionCell) else other


def union(cells: Iterable[PositionCell]) -> PositionCell:
    """The configurations possible in any of the cells; every surviving configuration is kept.

    Disjunctions stay as separate boxes. No cells, or cells of different geometries, raise
    `GeometryError`.
    """
    items = list(cells)
    if not items:
        raise GeometryError("empty_union")
    first = items[0]
    region = first.region
    for cell in items[1:]:
        if cell.geometry != first.geometry:
            raise GeometryError("version_mismatch")
        region = union_regions(region, cell.region)
    return PositionCell(first.geometry, region)


def empty(cell: PositionCell) -> bool:
    """True when no configuration remains (not even SILENT): the cell is inconsistent."""
    return is_empty(cell.region)


def possible(cell: PositionCell, region: Region | PositionCell) -> bool:
    """True when the cell and the region share a configuration (cell ∩ region is not empty)."""
    return not is_empty(intersect_regions(cell.region, _as_region(region)))


def entails(cell: PositionCell, region: Region | PositionCell) -> bool:
    """True when every configuration of the cell is in the region (cell ⊆ region).

    An empty cell entails every region. Exact: the cell's boxes minus the region's boxes are
    taken symbolically and must leave nothing.
    """
    other = _as_region(region)
    if cell.region.geometry_version != other.geometry_version:
        raise GeometryError("version_mismatch")
    pieces = list(cell.region.boxes)
    for box in other.boxes:
        pieces = _subtract(pieces, box)
        if not pieces:
            return True
    return not pieces


# ------------------------------------------------------- symbolic difference


def _conditions(b: Part) -> list[tuple[Part, list[Part]]]:
    """`b` as an ordered conjunction of conditions, each with disjoint pieces of its negation."""
    if isinstance(b, SetPart):
        held: list[tuple[Part, list[Part]]] = [
            (SetPart(required=frozenset({x})), [SetPart(excluded=frozenset({x}))]) for x in sorted(b.required)
        ]
        absent: list[tuple[Part, list[Part]]] = [
            (SetPart(excluded=frozenset({y})), [SetPart(required=frozenset({y}))]) for y in sorted(b.excluded)
        ]
        return held + absent
    if isinstance(b, GraphPart):
        conds: list[tuple[Part, list[Part]]] = [
            (GraphPart(witnesses=frozenset({w})), [GraphPart(excluded=frozenset({w}))]) for w in sorted(b.witnesses)
        ]
        conds += [
            (GraphPart(excluded=frozenset({w})), [GraphPart(witnesses=frozenset({w}))]) for w in sorted(b.excluded)
        ]
        outside: list[Part] = []
        if b.lo > 0:
            outside.append(GraphPart(hi=b.lo - 1))
        if b.hi is not None:
            outside.append(GraphPart(lo=b.hi + 1))
        conds.append((GraphPart(lo=b.lo, hi=b.hi), outside))
        return conds
    raise GeometryError("part_mismatch")


def _diff(a: Part, b: Part) -> list[Part]:
    """The parts, pairwise disjoint, whose union is `a` minus `b`; empty ones dropped."""
    if isinstance(a, Mask) and isinstance(b, Mask):
        rest = Mask(a.points - b.points, a.beyond - b.beyond)
        return [] if _part_empty(rest) else [rest]
    out: list[Part] = []
    current = a
    for condition, negations in _conditions(b):
        for negation in negations:
            piece = _meet(current, negation)
            if not _part_empty(piece):
                out.append(piece)
        current = _meet(current, condition)
        if _part_empty(current):
            break
    return out


def _subtract_box(a: Box, b: Box) -> list[Box]:
    """Boxes, pairwise disjoint, whose union is box `a` minus box `b`."""
    if a.silent:
        return [] if b.silent else [a]
    if b.silent:
        return [a]
    pieces: list[Box] = []
    head: list[tuple[str, Part]] = []
    for i, ((cid, pa), (_, pb)) in enumerate(zip(a.parts, b.parts)):
        pieces.extend(Box((*head, (cid, d), *a.parts[i + 1 :])) for d in _diff(pa, pb))
        met = _meet(pa, pb)
        if _part_empty(met):
            break
        head.append((cid, met))
    return pieces


def _subtract(boxes: list[Box], b: Box) -> list[Box]:
    return [piece for a in boxes for piece in _subtract_box(a, b)]


# ------------------------------------------------------------------ projections


def _first(geometry: BankGeometry, kinds: tuple[type, ...]) -> Constituent | None:
    return next((c for c in geometry.constituents if isinstance(c, kinds)), None)


def _target(cell: PositionCell, constituent: str, kinds: tuple[type, ...]) -> Constituent | None:
    """The projection's constituent: the named one, else the geometry's first of `kinds`."""
    if not constituent:
        return _first(cell.geometry, kinds)
    chosen = cell.geometry.constituent(constituent)
    if not isinstance(chosen, kinds):
        raise GeometryError("inapplicable_projection")
    return chosen


def _reach(cell: PositionCell, cid: str) -> tuple[frozenset[str], frozenset[str]] | None:
    """The named points and `beyond` anchors the cell admits for a constituent, across all boxes.

    None when the cell is empty or admits SILENT: nothing is then decided about the position.
    """
    if empty(cell) or admits_silence(cell.region):
        return None
    points: set[str] = set()
    beyond: set[str] = set()
    for box in cell.region.boxes:
        part = dict(box.parts)[cid]
        if not isinstance(part, Mask):
            return None
        points |= part.points
        beyond |= part.beyond
    return frozenset(points), frozenset(beyond)


def _cell_sign(cell: PositionCell, constituent: str) -> int | None:
    c = _target(cell, constituent, (Magnitude,))
    if not isinstance(c, Magnitude):
        return None
    reach = _reach(cell, c.id)
    if reach is None:
        return None
    points, beyond = reach
    signs = {c.position(p)[0] for p in points}
    if BEYOND_HIGH in beyond:
        signs.add(1)
    if BEYOND_LOW in beyond:
        signs.add(-1)
    return next(iter(signs)) if len(signs) == 1 else None


def depth_of(cell: PositionCell, constituent: str = "") -> int | None:
    """The depth of a configuration-cell: distance from the magnitude's reference, or the path
    depth from its root (`constituent`, else the first magnitude, else the first path).

    Decided only when the cell cannot be SILENT, no open end is reached, and every admitted
    point has the one depth; None otherwise.
    """
    if not constituent and cell.geometry.navigation is not None:
        return navigation(cell).depth
    c = _target(cell, constituent, (Magnitude, Path))
    if c is None:
        return None
    reach = _reach(cell, c.id)
    if reach is None or reach[1]:
        return None
    depths = {c.position(p)[1] if isinstance(c, Magnitude) else _path_depth(c, p) for p in reach[0]}
    return next(iter(depths)) if len(depths) == 1 else None


def _path_depth(c: Constituent, node: str) -> int:
    if not isinstance(c, Path):
        raise GeometryError("inapplicable_projection")
    return c.depth(node)


def path_of(cell: PositionCell, constituent: str = "") -> tuple[str, ...] | None:
    """The nodes every admitted position of a path shares, from the root down.

    The decided prefix of the path (`constituent`, else the first path): the longest chain
    common to all admitted nodes, including the leaves an open end reaches past. None when no
    path exists, or the cell is empty or can be SILENT.
    """
    if not constituent and cell.geometry.navigation is not None:
        return navigation(cell).path
    c = _target(cell, constituent, (Path,))
    if not isinstance(c, Path):
        return None
    reach = _reach(cell, c.id)
    if reach is None or not (reach[0] | reach[1]):
        return None
    nodes = sorted(reach[0] | reach[1])
    prefix = c.ancestors(nodes[0])
    for node in nodes[1:]:
        prefix = c.common_prefix(prefix[-1], node)
    return prefix


class Navigation(NamedTuple):
    """The lossy navigation view of a cell: `(sign, depth, path)`, each None when undecided."""

    sign: int | None
    depth: int | None
    path: tuple[str, ...] | None


def _box_navigation(cell: PositionCell, box: Box) -> Navigation:
    rule = cell.geometry.navigation
    if box.silent:
        return Navigation(None, None, None)
    one = PositionCell(cell.geometry, Region(cell.geometry.geometry_version, frozenset({box})))
    if rule is None:
        return Navigation(_cell_sign(one, ""), depth_of(one), path_of(one))
    parts = dict(box.parts)
    if rule.kind == "scale":
        key = rule.targets[0]
        part = parts[key]
        assert isinstance(part, Mask)
        path = tuple(part.points) if len(part.points) == 1 and not part.beyond else None
        return Navigation(_cell_sign(one, key), depth_of(one, key), path)
    if rule.kind == "graph":
        graph = parts[rule.targets[0]]
        assert isinstance(graph, GraphPart)
        if graph.witnesses:
            # Depth counts witnessed generations. The true upper bound remains open.
            return Navigation(1, max(1, graph.lo), tuple(sorted({k for k, _ in graph.witnesses})))
        if graph.hi == 0:
            return Navigation(0, 0, ())
        return Navigation(None, None, None)
    candidates: list[Navigation] = []
    required: set[str] = set()
    for target in rule.targets:
        axis, p = cell.geometry.constituent(target), parts[target]
        if isinstance(p, SetPart):
            required.update(p.required)
        elif isinstance(axis, Path) and isinstance(p, Mask) and not p.beyond and len(p.points) == 1:
            node = next(iter(p.points))
            ref = rule.reference if rule.reference in {n.name for n in axis.nodes} else axis.root
            depth = abs(axis.depth(node) - axis.depth(ref))
            candidates.append(Navigation(int(depth > 0), depth, axis.ancestors(node)))
    if required:
        different = required - {rule.reference}
        candidates.append(Navigation(int(bool(different)), int(bool(different)), tuple(sorted(required))))
    # Ties use the authored component order. Multiple confirmed paths still coexist.
    return max(candidates, key=lambda n: n.depth or 0, default=Navigation(None, None, None))


def navigation(cell: PositionCell) -> Navigation:
    """Materialize only coordinates on which all surviving alternatives agree."""
    if cell.geometry.navigation is None:
        return Navigation(_cell_sign(cell, ""), depth_of(cell), path_of(cell))
    choices = [_box_navigation(cell, box) for box in cell.region.boxes]
    signs, depths, paths = ({v.sign for v in choices}, {v.depth for v in choices}, {v.path for v in choices})
    return Navigation(
        next(iter(signs)) if len(signs) == 1 else None,
        next(iter(depths)) if len(depths) == 1 else None,
        next(iter(paths)) if len(paths) == 1 else None,
    )


def compatibility_mask(cell: PositionCell) -> int:
    """The union of possible navigation signs, retaining silence only where admissible."""
    mask = 0
    rule = cell.geometry.navigation
    for box in cell.region.boxes:
        if box.silent:
            mask |= SILENT
            continue
        sign = _box_navigation(cell, box).sign
        if sign is not None:
            mask |= {1: POS, -1: NEG, 0: ZERO}[sign]
            continue
        axis = _target(cell, rule.targets[0] if rule and rule.kind == "scale" else "", (Magnitude,))
        if isinstance(axis, Magnitude) and (rule is None or rule.kind == "scale"):
            p = dict(box.parts)[axis.id]
            assert isinstance(p, Mask)
            for point in p.points:
                mask |= {1: POS, -1: NEG, 0: ZERO}[axis.position(point)[0]]
            if BEYOND_HIGH in p.beyond:
                mask |= POS
            if BEYOND_LOW in p.beyond:
                mask |= NEG
        else:
            mask |= start(cell.geometry.bipolar) & ~SILENT
    return mask


# ------------------------------------------------------------------------- bits


@dataclass(frozen=True)
class CellBits:
    """log2 of the number of configurations in a cell: exact (`lo == hi`) or bounded.

    `hi` is None when the count is unbounded (an open end, an open membership, a graph) and `lo`
    then counts only the named positions. An empty cell reads `0.0, 0.0` like a conflict mask.
    """

    lo: float
    hi: float | None

    @property
    def exact(self) -> bool:
        return self.hi is not None and self.hi == self.lo


_MAX_PIECES = 256


def _part_count(c: Constituent, part: Part) -> tuple[int, bool]:
    """`(named count, finite)` of one part: the configurations over named positions, and whether
    no unnamed position can add more."""
    if isinstance(part, Mask):
        return max(1, len(part.points)), not part.beyond
    if isinstance(part, SetPart) and isinstance(c, Membership):
        free = len(frozenset(c.names) - part.required - part.excluded)
        return 2**free, not c.open
    if isinstance(part, GraphPart) and isinstance(c, Graph):
        return (1 if part.hi is None else part.hi - part.lo + 1), False
    raise GeometryError("part_mismatch")


def _box_count(geometry: BankGeometry, box: Box) -> tuple[int, bool]:
    if box.silent:
        return 1, True
    count, finite = 1, True
    for cid, part in box.parts:
        n, f = _part_count(geometry.constituent(cid), part)
        count, finite = count * n, finite and f
    return count, finite


def _disjoint(boxes: list[Box]) -> list[Box] | None:
    """The boxes cut into pairwise-disjoint pieces, or None when that takes too many pieces."""
    seen: list[Box] = []
    out: list[Box] = []
    for box in boxes:
        pieces = [box]
        for earlier in seen:
            pieces = _subtract(pieces, earlier)
            if len(pieces) > _MAX_PIECES:
                return None
        seen.append(box)
        out.extend(pieces)
        if len(out) > _MAX_PIECES:
            return None
    return out


def cell_bits(cell: PositionCell) -> CellBits:
    """H(C) = log2|C|, exact where every constituent is finite and the boxes are cut disjoint.

    Otherwise honest bounds: `lo` counts the named configurations (a true lower bound; overlapping
    boxes past the piece cap fall back to the largest single box), `hi` is None while any part is
    unbounded. A second membership narrows the cell and never raises either bound.
    """
    if empty(cell):
        return CellBits(0.0, 0.0)
    boxes = sorted(cell.region.boxes, key=repr)
    pieces = _disjoint(boxes)
    counts = [_box_count(cell.geometry, b) for b in (pieces if pieces is not None else boxes)]
    lo = sum(n for n, _ in counts) if pieces is not None else max(n for n, _ in counts)
    bounded = all(f for _, f in counts)
    return CellBits(math.log2(lo), math.log2(sum(n for n, _ in counts)) if bounded else None)
