"""Geometry: the bank-geometry algebra, content-free.

A bank's possibility space is built from four structure kinds, composed:

- `Magnitude`: ordered points around an identified reference. A point's sign is its side of the
  reference, its depth the distance from it; either end may be open (unnamed points beyond).
- `Path`: ordered, possibly branching nodes with one root. Depth is the position along a path;
  the deep end may be open (unnamed nodes below a leaf).
- `Membership`: an open set of coexisting named properties. A position is the SET held; the
  enumeration is flagged open or closed. Depth is weak or absent.
- `Graph`: a relationship vocabulary and a distance definition. Nodes and edges are supplied at
  read time (`graph_distance`), never authored here.

A `BankGeometry` composes constituents into the bank's space of admissible CONFIGURATIONS
`X_B`: a configuration gives a position in each constituent and the constituents vary
independently. `X_B` also holds one SILENT configuration (the bank does not apply), which is
distinct from every position, the reference included.

A restriction (`Restriction`: direction / exact / depth_bound / depth_interval / path_prefix /
node_membership / exclusion / neutrality / silence) compiles through `region` to a `Region`, a
SYMBOLIC subset of `X_B`, never an enumeration: a union of boxes, each box one part per
constituent (a point mask, a required/excluded set pair, or a graph constraint). A mask carries
`beyond` anchors for unnamed positions past an open end, so a `>= depth k` restriction on an open
end stays indeterminate (`settled_configuration` is None) while k+1 is unnamed. A unipolar bank
(`BANK_BIPOLARITY`) opens its magnitudes without a negative side, so a negative restriction
compiles to the empty region.

This module is the algebra only. It names no real bank's nodes, boundaries or cutoffs: those are
the authored geometry seed. The one concrete geometry is `fixture_geometry`, a generic
composition for tests, labelled as such.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and
`contract`.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias

from ..contract import BANK_BIPOLARITY, Bank

DIRECTION = "direction"
EXACT = "exact"
DEPTH_BOUND = "depth_bound"
DEPTH_INTERVAL = "depth_interval"
PATH_PREFIX = "path_prefix"
NODE_MEMBERSHIP = "node_membership"
EXCLUSION = "exclusion"
NEUTRALITY = "neutrality"
SILENCE = "silence"

RESTRICTION_KINDS: frozenset[str] = frozenset(
    {
        DIRECTION,
        EXACT,
        DEPTH_BOUND,
        DEPTH_INTERVAL,
        PATH_PREFIX,
        NODE_MEMBERSHIP,
        EXCLUSION,
        NEUTRALITY,
        SILENCE,
    }
)
"""The nine restriction kinds `region` compiles."""

POS = "POS"
NEG = "NEG"
SIDES: frozenset[str] = frozenset({POS, NEG})

BEYOND_LOW = "<"
BEYOND_HIGH = ">"
"""The `beyond` anchors of a magnitude: unnamed points past its low / high end."""

GRAPH_DISTANCES: frozenset[str] = frozenset(
    {"nearest_root", "named_ancestor", "max_generational"}
)
"""The distance definitions a graph may carry (what its distance is measured from)."""


class GeometryError(Exception):
    """Raised with a short code string as its only argument, e.g. "unknown_node"."""


def _names(values: Sequence[str], code: str) -> None:
    if len(set(values)) != len(values) or any(not v for v in values):
        raise GeometryError(code)


# ---------------------------------------------------------------- structure kinds


@dataclass(frozen=True)
class Magnitude:
    """Ordered points (ascending) around `reference`. Sign is the side, depth the distance.

    `boundaries` are the authored cutoffs between consecutive points, which let a parsed quantity
    be resolved to a point (`point_for_quantity`). Empty (the default) means the magnitude resolves
    no quantity; otherwise they are finite, strictly ascending, and `len(points) - 1` long.
    """

    id: str
    points: tuple[str, ...]
    reference: str
    open_low: bool = False
    open_high: bool = False
    boundaries: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not self.id or not self.points:
            raise GeometryError("bad_magnitude")
        _names(self.points, "bad_magnitude")
        if self.reference not in self.points:
            raise GeometryError("bad_magnitude")
        if self.boundaries:
            if len(self.boundaries) != len(self.points) - 1 or not all(
                isinstance(b, (int, float))
                and not isinstance(b, bool)
                and math.isfinite(b)
                for b in self.boundaries
            ):
                raise GeometryError("bad_boundaries")
            if any(a >= b for a, b in zip(self.boundaries, self.boundaries[1:])):
                raise GeometryError("bad_boundaries")

    def index(self, point: str) -> int:
        """The index of a named point; `unknown_node` otherwise."""
        if point not in self.points:
            raise GeometryError("unknown_node")
        return self.points.index(point)

    def position(self, point: str) -> tuple[int, int]:
        """`(sign, depth)` of a point: sign -1/0/+1 by side of the reference, depth the distance."""
        d = self.index(point) - self.points.index(self.reference)
        return ((d > 0) - (d < 0), abs(d))


def point_for_quantity(magnitude: Magnitude, q: float) -> str:
    """The point of `magnitude` whose band holds the quantity `q`.

    Band `i` is `[boundaries[i-1], boundaries[i])`: a value equal to a cutoff belongs to the band
    above it. A value below the lowest cutoff is the first point and a value at or above the highest
    is the last, whether or not that end is open (`open_low` / `open_high` say only that unnamed
    points lie beyond it, and the named end point is still the answer). A magnitude with no
    `boundaries` raises `GeometryError("no_boundaries")`; a non-finite or non-numeric `q` raises
    `GeometryError("bad_quantity")`.
    """
    if not magnitude.boundaries:
        raise GeometryError("no_boundaries")
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q):
        raise GeometryError("bad_quantity")
    return magnitude.points[bisect_right(magnitude.boundaries, q)]


@dataclass(frozen=True)
class PathNode:
    """A node of a path; `parent` is "" for the root."""

    name: str
    parent: str = ""


@dataclass(frozen=True)
class Path:
    """Ordered, possibly branching nodes with one root; parents are listed before children.

    `open` says the deep end is open: unnamed nodes may lie below any leaf.
    """

    id: str
    nodes: tuple[PathNode, ...]
    open: bool = True

    def __post_init__(self) -> None:
        if not self.id or not self.nodes:
            raise GeometryError("bad_path")
        _names([n.name for n in self.nodes], "bad_path")
        seen: set[str] = set()
        roots = 0
        for n in self.nodes:
            if n.parent == "":
                roots += 1
            elif n.parent not in seen:
                raise GeometryError("bad_path")
            seen.add(n.name)
        if roots != 1 or self.nodes[0].parent != "":
            raise GeometryError("bad_path")

    def _parent(self) -> dict[str, str]:
        return {n.name: n.parent for n in self.nodes}

    @property
    def root(self) -> str:
        return self.nodes[0].name

    def ancestors(self, name: str) -> tuple[str, ...]:
        """The nodes from the root down to `name` inclusive."""
        parent = self._parent()
        if name not in parent:
            raise GeometryError("unknown_node")
        chain = [name]
        while parent[chain[-1]]:
            chain.append(parent[chain[-1]])
        return tuple(reversed(chain))

    def depth(self, name: str) -> int:
        """Edges from the root: the root is 0."""
        return len(self.ancestors(name)) - 1

    def common_prefix(self, a: str, b: str) -> tuple[str, ...]:
        """The shared root-ward chain of two nodes (empty only never: the root is shared)."""
        out: list[str] = []
        for x, y in zip(self.ancestors(a), self.ancestors(b)):
            if x != y:
                break
            out.append(x)
        return tuple(out)

    def descendants(self, name: str) -> frozenset[str]:
        """`name` and every node below it."""
        self.ancestors(name)
        return frozenset(n.name for n in self.nodes if name in self.ancestors(n.name))

    def leaves(self) -> frozenset[str]:
        parents = {n.parent for n in self.nodes}
        return frozenset(n.name for n in self.nodes if n.name not in parents)


@dataclass(frozen=True)
class Membership:
    """Coexisting named properties; a position is the set held. `open` says more may exist unnamed."""

    id: str
    names: tuple[str, ...]
    open: bool = True

    def __post_init__(self) -> None:
        if not self.id or not self.names:
            raise GeometryError("bad_membership")
        _names(self.names, "bad_membership")


@dataclass(frozen=True)
class Graph:
    """A relationship vocabulary and a distance definition; nodes and edges come at read time."""

    id: str
    relations: tuple[str, ...]
    distance: str

    def __post_init__(self) -> None:
        if not self.id or not self.relations or self.distance not in GRAPH_DISTANCES:
            raise GeometryError("bad_graph")
        _names(self.relations, "bad_graph")


Constituent: TypeAlias = Magnitude | Path | Membership | Graph


def graph_distance(
    graph: Graph, edges: Iterable[tuple[str, str, str]], node: str, *, anchor: str = ""
) -> int | None:
    """A node's distance under the graph's definition, over `(child, relation, parent)` edges.

    Edges whose relation is outside the vocabulary are ignored. `nearest_root`: fewest hops to a
    node with no parent. `max_generational`: the longest chain to a parentless node.
    `named_ancestor`: fewest hops to `anchor` (None when unreachable or no anchor is given).
    """
    parents: dict[str, list[str]] = {}
    for child, relation, parent in edges:
        if relation in graph.relations:
            parents.setdefault(child, []).append(parent)
    if graph.distance == "max_generational":
        return _longest(parents, node, ())
    if graph.distance == "named_ancestor" and not anchor:
        return None
    seen = {node}
    frontier = deque([(node, 0)])
    while frontier:
        current, hops = frontier.popleft()
        above = parents.get(current, [])
        if graph.distance == "named_ancestor":
            if current == anchor:
                return hops
        elif not above:
            return hops
        for p in above:
            if p not in seen:
                seen.add(p)
                frontier.append((p, hops + 1))
    return None


def _longest(
    parents: Mapping[str, list[str]], node: str, stack: tuple[str, ...]
) -> int:
    if node in stack:
        raise GeometryError("cyclic_graph")
    above = parents.get(node, [])
    if not above:
        return 0
    return 1 + max(_longest(parents, p, (*stack, node)) for p in above)


# ---------------------------------------------------------------- composition


@dataclass(frozen=True)
class NavigationRule:
    """Authored reading of one or more coordinates as a legacy navigation triple."""

    kind: str
    targets: tuple[str, ...]
    reference: str = ""


@dataclass(frozen=True)
class BankGeometry:
    """A composition of constituents into a bank's space of admissible configurations `X_B`."""

    geometry_version: str
    constituents: tuple[Constituent, ...]
    bipolar: bool = True
    bank: Bank | None = None
    navigation: NavigationRule | None = None

    def __post_init__(self) -> None:
        if not self.geometry_version or not self.constituents:
            raise GeometryError("bad_geometry")
        _names([c.id for c in self.constituents], "duplicate_constituent")
        if self.bank is not None and BANK_BIPOLARITY[self.bank] != self.bipolar:
            raise GeometryError("bipolarity_mismatch")
        if self.navigation:
            if not self.navigation.targets or self.navigation.kind not in {
                "scale", "paths", "membership", "graph",
            }:
                raise GeometryError("bad_navigation")
            expected = {
                "scale": (Magnitude,), "paths": (Path, Membership),
                "membership": (Membership,), "graph": (Graph,),
            }
            if self.navigation.kind in {"scale", "graph"} and len(self.navigation.targets) != 1:
                raise GeometryError("bad_navigation")
            for target in self.navigation.targets:
                if not isinstance(self.constituent(target), expected[self.navigation.kind]):
                    raise GeometryError("bad_navigation")

    def constituent(self, cid: str) -> Constituent:
        for c in self.constituents:
            if c.id == cid:
                return c
        raise GeometryError("unknown_target")


def bank_geometries(geometry: Mapping[Bank, BankGeometry]) -> dict[Bank, BankGeometry]:
    """Bind anonymous fixtures to the bank's polarity at the compute boundary."""
    result = {}
    for bank, g in geometry.items():
        if g.bank is not None and g.bank != bank:
            raise GeometryError("bank_mismatch")
        if not BANK_BIPOLARITY[bank] and g.bipolar:
            g = BankGeometry(g.geometry_version, g.constituents, False, bank, g.navigation)
        result[bank] = g
    return result


def compose_for_bank(
    bank: Bank, constituents: Sequence[Constituent], geometry_version: str,
    navigation: NavigationRule | None = None,
) -> BankGeometry:
    """A bank's geometry, its polarity taken from `BANK_BIPOLARITY`."""
    return BankGeometry(
        geometry_version, tuple(constituents), BANK_BIPOLARITY[bank], bank, navigation
    )


# ---------------------------------------------------------------- regions (symbolic)


@dataclass(frozen=True)
class Mask:
    """Admissible named points of a magnitude or path, plus `beyond` anchors.

    `beyond` names open ends the region reaches past: `BEYOND_LOW`/`BEYOND_HIGH` for a magnitude,
    a leaf node for a path (unnamed positions below that leaf).
    """

    points: frozenset[str]
    beyond: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SetPart:
    """A membership region: properties required held and properties required not held."""

    required: frozenset[str] = frozenset()
    excluded: frozenset[str] = frozenset()


GraphWitness: TypeAlias = tuple[str, str]
"""A `(relation, entity)` pair a graph position must (or must not) have."""


@dataclass(frozen=True)
class GraphPart:
    """A graph region: witnesses required and excluded, and a distance range (`hi` None: unbounded)."""

    witnesses: frozenset[GraphWitness] = frozenset()
    excluded: frozenset[GraphWitness] = frozenset()
    lo: int = 0
    hi: int | None = None


Part: TypeAlias = Mask | SetPart | GraphPart


@dataclass(frozen=True)
class Box:
    """A product region: one part per constituent in composition order, or the SILENT configuration."""

    parts: tuple[tuple[str, Part], ...] = ()
    silent: bool = False


@dataclass(frozen=True)
class Region:
    """A symbolic subset of `X_B`: the union of its boxes. No boxes is the empty region."""

    geometry_version: str
    boxes: frozenset[Box]


@dataclass(frozen=True)
class GraphPosition:
    """A graph constituent's position in a configuration: its distance and witnesses held."""

    distance: int
    witnesses: frozenset[GraphWitness] = frozenset()


Position: TypeAlias = str | frozenset[str] | GraphPosition
"""A configuration's position in one constituent: a point/node name, the set held, or a graph position."""


def _part_empty(part: Part) -> bool:
    if isinstance(part, Mask):
        return not part.points and not part.beyond
    if isinstance(part, SetPart):
        return bool(part.required & part.excluded)
    return bool(part.witnesses & part.excluded) or (
        part.hi is not None and part.lo > part.hi
    )


def _meet(a: Part, b: Part) -> Part:
    """The intersection of two parts of the same constituent."""
    if isinstance(a, Mask) and isinstance(b, Mask):
        return Mask(a.points & b.points, a.beyond & b.beyond)
    if isinstance(a, SetPart) and isinstance(b, SetPart):
        return SetPart(a.required | b.required, a.excluded | b.excluded)
    if isinstance(a, GraphPart) and isinstance(b, GraphPart):
        his = [h for h in (a.hi, b.hi) if h is not None]
        return GraphPart(
            a.witnesses | b.witnesses,
            a.excluded | b.excluded,
            max(a.lo, b.lo),
            min(his) if his else None,
        )
    raise GeometryError("part_mismatch")


def _full_part(c: Constituent, bipolar: bool) -> Part:
    """The whole admissible space of one constituent under the bank's polarity."""
    if isinstance(c, Magnitude):
        ref = c.points.index(c.reference)
        points = c.points if bipolar else c.points[ref:]
        beyond = {BEYOND_HIGH} if c.open_high else set()
        if c.open_low and bipolar:
            beyond.add(BEYOND_LOW)
        return Mask(frozenset(points), frozenset(beyond))
    if isinstance(c, Path):
        return Mask(
            frozenset(n.name for n in c.nodes), c.leaves() if c.open else frozenset()
        )
    if isinstance(c, Membership):
        return SetPart()
    return GraphPart()


def _box(geometry: BankGeometry, parts: Mapping[str, Part]) -> Box | None:
    """A box over the geometry's constituents, or None when any part is empty."""
    if any(_part_empty(p) for p in parts.values()):
        return None
    return Box(tuple((c.id, parts[c.id]) for c in geometry.constituents))


def _full_parts(geometry: BankGeometry) -> dict[str, Part]:
    return {c.id: _full_part(c, geometry.bipolar) for c in geometry.constituents}


def admissible(geometry: BankGeometry) -> Region:
    """`X_B`: every configuration the geometry admits, plus the SILENT configuration."""
    box = _box(geometry, _full_parts(geometry))
    boxes = {Box((), True)}
    if box is not None:
        boxes.add(box)
    return Region(geometry.geometry_version, frozenset(boxes))


def is_empty(region: Region) -> bool:
    """True when the region holds no configuration (not even SILENT)."""
    return not region.boxes


def admits_silence(region: Region) -> bool:
    """True when the SILENT configuration is in the region."""
    return any(b.silent for b in region.boxes)


def _same_version(a: Region, b: Region) -> None:
    if a.geometry_version != b.geometry_version:
        raise GeometryError("version_mismatch")


def _meet_boxes(a: Box, b: Box) -> Box | None:
    if a.silent or b.silent:
        return Box((), True) if a.silent and b.silent else None
    parts: list[tuple[str, Part]] = []
    for (cid, pa), (_, pb) in zip(a.parts, b.parts):
        met = _meet(pa, pb)
        if _part_empty(met):
            return None
        parts.append((cid, met))
    return Box(tuple(parts))


def intersect_regions(a: Region, b: Region) -> Region:
    """The configurations in both regions. Narrowing only."""
    _same_version(a, b)
    out = {m for x in a.boxes for y in b.boxes if (m := _meet_boxes(x, y)) is not None}
    return Region(a.geometry_version, frozenset(out))


def union_regions(a: Region, b: Region) -> Region:
    """The configurations in either region; disjunctions are kept as separate boxes."""
    _same_version(a, b)
    return Region(a.geometry_version, a.boxes | b.boxes)


def _part_holds(part: Part, position: Position) -> bool:
    if isinstance(part, Mask):
        return isinstance(position, str) and position in part.points
    if isinstance(part, SetPart):
        return (
            isinstance(position, frozenset)
            and part.required <= position
            and not part.excluded & position
        )
    if not isinstance(position, GraphPosition):
        return False
    in_range = position.distance >= part.lo and (
        part.hi is None or position.distance <= part.hi
    )
    return (
        in_range
        and part.witnesses <= position.witnesses
        and not part.excluded & position.witnesses
    )


def contains(region: Region, configuration: Mapping[str, Position]) -> bool:
    """True when the (non-silent) configuration, one position per constituent, lies in the region."""
    for box in region.boxes:
        if box.silent:
            continue
        if any(cid not in configuration for cid, _ in box.parts):
            raise GeometryError("incomplete_configuration")
        if all(_part_holds(part, configuration[cid]) for cid, part in box.parts):
            return True
    return False


def _settled_position(c: Constituent, part: Part) -> Position | None:
    """The single position a part pins its constituent to, or None while it is not settled."""
    if isinstance(part, Mask) and isinstance(c, (Magnitude, Path)):
        if len(part.points) == 1 and not part.beyond:
            return next(iter(part.points))
        return None
    if isinstance(part, SetPart) and isinstance(c, Membership):
        closed_and_decided = not c.open and (
            part.required | part.excluded
        ) >= frozenset(c.names)
        return part.required if closed_and_decided else None
    if (
        isinstance(part, GraphPart)
        and part.hi is not None
        and part.lo == part.hi
        and not part.excluded
    ):
        return GraphPosition(part.lo, part.witnesses)
    return None


def settled_configuration(
    geometry: BankGeometry, region: Region
) -> dict[str, Position] | None:
    """The one configuration the region pins down, or None.

    None when the region is empty, SILENT, a disjunction, or any constituent is left open: a
    `>= depth k` on an open end, or an open enumeration, never settles.
    """
    if len(region.boxes) != 1:
        return None
    (box,) = region.boxes
    if box.silent:
        return None
    out: dict[str, Position] = {}
    for cid, part in box.parts:
        position = _settled_position(geometry.constituent(cid), part)
        if position is None:
            return None
        out[cid] = position
    return out


# ---------------------------------------------------------------- restrictions


@dataclass(frozen=True)
class Restriction:
    """One restriction on admissible positions, aimed at one constituent.

    `target` names the constituent ("" for `silence`, and for `neutrality` of every constituent).
    `sign` is "POS"/"NEG" (direction, and the side of a magnitude depth bound); `values` the
    named points/nodes/properties/entities; `lo`/`hi` depth bounds; `relation` a graph relation.
    """

    kind: str
    target: str = ""
    sign: str = ""
    values: tuple[str, ...] = ()
    lo: int | None = None
    hi: int | None = None
    relation: str = ""

    def __post_init__(self) -> None:
        if self.kind not in RESTRICTION_KINDS:
            raise GeometryError("bad_restriction_kind")
        if self.sign != "" and self.sign not in SIDES:
            raise GeometryError("bad_sign")
        if (self.lo is not None and self.lo < 0) or (
            self.hi is not None and self.hi < 0
        ):
            raise GeometryError("bad_bounds")
        if self.kind == SILENCE and self.target != "":
            raise GeometryError("bad_target")
        if self.kind not in (SILENCE, NEUTRALITY) and not self.target:
            raise GeometryError("missing_target")


def _bounds(r: Restriction) -> tuple[int, int | None]:
    if r.kind == DEPTH_BOUND:
        if (r.lo is None) == (r.hi is None):
            raise GeometryError("bad_bounds")
        return (r.lo if r.lo is not None else 0, r.hi)
    if r.lo is None or r.hi is None or r.lo > r.hi:
        raise GeometryError("bad_bounds")
    return (r.lo, r.hi)


def _in_range(depth: int, lo: int, hi: int | None) -> bool:
    return depth >= lo and (hi is None or depth <= hi)


def _need_values(r: Restriction, *, exactly_one: bool = False) -> frozenset[str]:
    if not r.values or (exactly_one and len(r.values) != 1):
        raise GeometryError("bad_values")
    return frozenset(r.values)


def _inapplicable() -> GeometryError:
    return GeometryError("inapplicable_restriction")


def _magnitude_part(c: Magnitude, full: Mask, r: Restriction) -> Mask:
    ref = c.points.index(c.reference)
    last = len(c.points) - 1
    if r.kind == DIRECTION:
        if r.sign == POS:
            return Mask(
                frozenset(c.points[ref + 1 :]),
                frozenset({BEYOND_HIGH}) if c.open_high else frozenset(),
            )
        if r.sign == NEG:
            return Mask(
                frozenset(c.points[:ref]),
                frozenset({BEYOND_LOW}) if c.open_low else frozenset(),
            )
        raise GeometryError("bad_sign")
    if r.kind in (EXACT, NODE_MEMBERSHIP):
        vals = _need_values(r, exactly_one=r.kind == EXACT)
        for v in vals:
            c.index(v)
        extension: set[str] = set()
        if c.open_high and c.points[-1] in vals:
            extension.add(BEYOND_HIGH)
        if c.open_low and c.points[0] in vals:
            extension.add(BEYOND_LOW)
        return Mask(vals, frozenset(extension))
    if r.kind == EXCLUSION:
        vals = _need_values(r)
        for v in vals:
            c.index(v)
        return Mask(full.points - vals, full.beyond)
    if r.kind == NEUTRALITY:
        return Mask(frozenset({c.reference}), frozenset())
    if r.kind in (DEPTH_BOUND, DEPTH_INTERVAL):
        lo, hi = _bounds(r)
        sides = (POS, NEG) if r.sign == "" else (r.sign,)
        points: set[str] = set()
        for i, p in enumerate(c.points):
            d = i - ref
            side = POS if d > 0 else NEG if d < 0 else ""
            if (side in sides or (side == "" and r.sign == "")) and _in_range(
                abs(d), lo, hi
            ):
                points.add(p)
        beyond: set[str] = set()
        if POS in sides and c.open_high and (hi is None or hi > last - ref):
            beyond.add(BEYOND_HIGH)
        if NEG in sides and c.open_low and (hi is None or hi > ref):
            beyond.add(BEYOND_LOW)
        return Mask(frozenset(points), frozenset(beyond))
    raise _inapplicable()


def _path_part(c: Path, full: Mask, r: Restriction) -> Mask:
    if r.kind in (EXACT, NODE_MEMBERSHIP):
        vals = _need_values(r, exactly_one=r.kind == EXACT)
        for v in vals:
            c.ancestors(v)
        return Mask(vals, frozenset())
    if r.kind == EXCLUSION:
        vals = _need_values(r)
        for v in vals:
            c.ancestors(v)
        return Mask(full.points - vals, full.beyond)
    if r.kind == PATH_PREFIX:
        below = c.descendants(next(iter(_need_values(r, exactly_one=True))))
        return Mask(below, below & c.leaves() if c.open else frozenset())
    if r.kind == NEUTRALITY:
        return Mask(frozenset({c.root}), frozenset())
    if r.kind in (DEPTH_BOUND, DEPTH_INTERVAL) and r.sign == "":
        lo, hi = _bounds(r)
        points = frozenset(
            n.name for n in c.nodes if _in_range(c.depth(n.name), lo, hi)
        )
        beyond = frozenset(
            leaf for leaf in c.leaves() if c.open and (hi is None or hi > c.depth(leaf))
        )
        return Mask(points, beyond)
    raise _inapplicable()


def _membership_part(c: Membership, r: Restriction) -> SetPart:
    names = frozenset(c.names)
    vals = frozenset(r.values)
    if not c.open and not vals <= names:
        raise GeometryError("unknown_node")
    if r.kind == EXACT:
        return SetPart(vals, names - vals)
    if r.kind == NODE_MEMBERSHIP:
        return SetPart(_need_values(r))
    if r.kind == EXCLUSION:
        return SetPart(excluded=_need_values(r))
    if r.kind == NEUTRALITY:
        return SetPart(excluded=names)
    raise _inapplicable()


def _graph_part(c: Graph, r: Restriction) -> GraphPart:
    if r.kind in (NODE_MEMBERSHIP, EXCLUSION):
        if r.relation not in c.relations:
            raise GeometryError("unknown_relation")
        found = frozenset((r.relation, v) for v in _need_values(r))
        return (
            GraphPart(witnesses=found)
            if r.kind == NODE_MEMBERSHIP
            else GraphPart(excluded=found)
        )
    if r.kind in (DEPTH_BOUND, DEPTH_INTERVAL) and r.sign == "":
        lo, hi = _bounds(r)
        return GraphPart(lo=lo, hi=hi)
    if r.kind == NEUTRALITY:
        return GraphPart(lo=0, hi=0)
    raise _inapplicable()


def _restricted_part(c: Constituent, full: Part, r: Restriction) -> Part:
    """One constituent's part under one restriction, kept inside the constituent's admissible space."""
    if isinstance(c, Magnitude) and isinstance(full, Mask):
        part: Part = _magnitude_part(c, full, r)
    elif isinstance(c, Path) and isinstance(full, Mask):
        part = _path_part(c, full, r)
    elif isinstance(c, Membership):
        part = _membership_part(c, r)
    elif isinstance(c, Graph):
        part = _graph_part(c, r)
    else:
        raise GeometryError("part_mismatch")
    return _meet(part, full)


def region(geometry: BankGeometry, restriction: Restriction) -> Region:
    """Compile a restriction to a region of `X_B`. Pure, and total over the nine restriction kinds.

    A well-formed restriction always yields a region (possibly empty: a negative direction on a
    unipolar bank, an exclusion of everything). One that names an unknown constituent, node or
    relation, or whose kind does not apply to the target's structure kind (a direction on a path,
    a depth on a membership), raises `GeometryError` rather than guessing. Every kind except
    `silence` excludes the SILENT configuration: asserting a position says the bank applies.
    """
    v = geometry.geometry_version
    if restriction.kind == SILENCE:
        return Region(v, frozenset({Box((), True)}))
    if not geometry.bipolar and restriction.sign == NEG:
        # The polarity contradiction is decided even on a non-magnitude axis.
        return Region(v, frozenset())
    parts = _full_parts(geometry)
    if restriction.kind == NEUTRALITY and restriction.target == "":
        targets = list(geometry.constituents)
    else:
        targets = [geometry.constituent(restriction.target)]
    for c in targets:
        aimed = (
            Restriction(NEUTRALITY, c.id)
            if restriction.kind == NEUTRALITY
            else restriction
        )
        parts[c.id] = _restricted_part(c, parts[c.id], aimed)
    box = _box(geometry, parts)
    return Region(v, frozenset({box} if box is not None else ()))


# ---------------------------------------------------------------- fixture


def fixture_geometry(*, bipolar: bool = True) -> BankGeometry:
    """A deliberately generic composition for tests: a magnitude, a path, an open membership, a graph.

    Every id is `fixture-` prefixed and stands for no real bank, node or boundary. NOT a seed.
    """
    return BankGeometry(
        geometry_version="fixture-geometry-1",
        bipolar=bipolar,
        constituents=(
            Magnitude(
                id="fixture-magnitude",
                points=(
                    "fixture-mag-n2",
                    "fixture-mag-n1",
                    "fixture-mag-ref",
                    "fixture-mag-p1",
                    "fixture-mag-p2",
                ),
                reference="fixture-mag-ref",
                open_low=False,
                open_high=True,
                boundaries=(1.0, 10.0, 100.0, 1000.0),
            ),
            Path(
                id="fixture-path",
                nodes=(
                    PathNode("fixture-path-root"),
                    PathNode("fixture-path-a", "fixture-path-root"),
                    PathNode("fixture-path-a1", "fixture-path-a"),
                    PathNode("fixture-path-a2", "fixture-path-a"),
                    PathNode("fixture-path-b", "fixture-path-root"),
                ),
                open=True,
            ),
            Membership(
                id="fixture-membership",
                names=("fixture-prop-x", "fixture-prop-y", "fixture-prop-z"),
                open=True,
            ),
            Graph(
                id="fixture-graph",
                relations=("fixture-rel-from",),
                distance="nearest_root",
            ),
        ),
    )
