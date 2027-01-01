"""Tests for model_atlas.cell: the GSE four-state truth table."""

from __future__ import annotations

import itertools
import math

import pytest

from model_atlas.cards import geometry as geo
from model_atlas.cell import (
    NEG,
    POS,
    SILENT,
    ZERO,
    PositionCell,
    cell_bits,
    depth_of,
    empty,
    entails,
    entropy_bits,
    intersect,
    is_conflict,
    is_decided,
    is_residual,
    navigation,
    path_of,
    possible,
    sign_of,
    start,
    union,
)


def test_start_bipolar_is_all_four_states() -> None:
    assert start(True) == 15


def test_start_unipolar_has_no_negative_pole() -> None:
    assert start(False) == 13


def test_bipolar_narrowed_to_pos_is_decided_plus_one() -> None:
    cell = intersect(start(True), POS)
    assert cell == POS
    assert is_decided(cell) is True
    assert sign_of(cell) == 1


def test_bipolar_narrowed_to_neg_is_decided_minus_one() -> None:
    cell = intersect(start(True), NEG)
    assert is_decided(cell) is True
    assert sign_of(cell) == -1


def test_bipolar_narrowed_to_zero_is_decided_zero() -> None:
    cell = intersect(start(True), ZERO)
    assert is_decided(cell) is True
    assert sign_of(cell) == 0


def test_unipolar_narrowed_to_neg_is_a_conflict() -> None:
    cell = intersect(start(False), NEG)
    assert cell == 0
    assert is_conflict(cell) is True
    assert sign_of(cell) is None


def test_two_states_remaining_is_residual() -> None:
    cell = POS | ZERO
    assert is_residual(cell) is True
    assert is_decided(cell) is False
    assert sign_of(cell) is None


def test_silent_alone_is_decided_with_no_sign() -> None:
    assert is_decided(SILENT) is True
    assert sign_of(SILENT) is None


def test_entropy_bits_sums_log2_of_popcount() -> None:
    assert entropy_bits([POS, POS | ZERO, 15]) == 0.0 + 1.0 + 2.0


def test_entropy_bits_of_nothing_is_zero() -> None:
    assert entropy_bits([]) == 0.0


def test_entropy_bits_conflict_contributes_zero() -> None:
    assert entropy_bits([0]) == 0.0


# ------------------------------------------------------------ configuration-cell

R = geo.Restriction
MAG = "fixture-magnitude"
PATH = "fixture-path"
MEM = "fixture-membership"


def _magnitude_only(bipolar: bool = True) -> geo.BankGeometry:
    return geo.BankGeometry(
        "mag-only-1",
        (
            geo.Magnitude(
                id="m",
                points=("n2", "n1", "ref", "p1", "p2"),
                reference="ref",
                open_low=True,
                open_high=True,
            ),
        ),
        bipolar=bipolar,
    )


def _closed_membership() -> geo.BankGeometry:
    return geo.BankGeometry("mem-1", (geo.Membership("m", ("x", "y", "z"), open=False),))


def _narrow(cell: PositionCell, g: geo.BankGeometry, *rs: geo.Restriction) -> PositionCell:
    for r in rs:
        cell = intersect(cell, geo.region(g, r))
    return cell


def test_start_geometry_is_the_whole_admissible_space() -> None:
    g = geo.fixture_geometry()
    cell = start(g)
    assert isinstance(cell, PositionCell)
    assert cell.region == geo.admissible(g)
    assert not empty(cell)
    assert geo.admits_silence(cell.region)


def test_start_geometry_respects_unipolar_bank() -> None:
    cell = start(_magnitude_only(bipolar=False))
    assert not possible(cell, geo.region(cell.geometry, R(geo.DIRECTION, "m", "NEG")))
    assert possible(cell, geo.region(cell.geometry, R(geo.DIRECTION, "m", "POS")))


def test_cell_geometry_version_must_match_region() -> None:
    with pytest.raises(geo.GeometryError):
        PositionCell(geo.fixture_geometry(), geo.admissible(_closed_membership()))


def test_two_memberships_narrow_to_both_and_do_not_add_uncertainty() -> None:
    g = _closed_membership()
    c0 = start(g)
    c1 = _narrow(c0, g, R(geo.NODE_MEMBERSHIP, "m", values=("x",)))
    c2 = _narrow(c1, g, R(geo.NODE_MEMBERSHIP, "m", values=("y",)))
    assert not empty(c2)
    assert entails(c2, geo.region(g, R(geo.NODE_MEMBERSHIP, "m", values=("x", "y"))))
    assert entails(c2, c1)
    # 8 subsets of {x,y,z} plus the SILENT configuration, then 4, then 2.
    bits = [cell_bits(c) for c in (c0, c1, c2)]
    assert all(b.exact for b in bits)
    assert [b.lo for b in bits] == [math.log2(9), 2.0, 1.0]
    assert bits[2].lo <= bits[1].lo <= bits[0].lo


def test_two_memberships_on_an_open_enumeration_never_raise_the_bounds() -> None:
    g = geo.fixture_geometry()
    c1 = _narrow(start(g), g, R(geo.NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)))
    c2 = _narrow(c1, g, R(geo.NODE_MEMBERSHIP, MEM, values=("fixture-prop-y",)))
    b1, b2 = cell_bits(c1), cell_bits(c2)
    assert not empty(c2)
    assert b2.lo <= b1.lo
    assert b1.hi is None and b2.hi is None
    assert not b2.exact


def test_required_meets_excluded_is_empty() -> None:
    g = _closed_membership()
    cell = _narrow(
        start(g),
        g,
        R(geo.NODE_MEMBERSHIP, "m", values=("x",)),
        R(geo.EXCLUSION, "m", values=("x",)),
    )
    assert empty(cell)
    assert cell_bits(cell).lo == 0.0
    assert not possible(cell, geo.admissible(g))
    assert entails(cell, geo.region(g, R(geo.EXCLUSION, "m", values=("x",))))


def test_intersect_never_widens() -> None:
    g = geo.fixture_geometry()
    restrictions = [
        R(geo.DIRECTION, MAG, "POS"),
        R(geo.PATH_PREFIX, PATH, values=("fixture-path-a",)),
        R(geo.NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)),
        R(geo.DEPTH_BOUND, "fixture-graph", lo=1),
    ]
    cell = start(g)
    for r in restrictions:
        narrowed = intersect(cell, geo.region(g, r))
        assert entails(narrowed, cell)
        assert cell_bits(narrowed).lo <= cell_bits(cell).lo
        cell = narrowed
    assert not empty(cell)


def test_intersect_is_commutative_and_idempotent() -> None:
    g = geo.fixture_geometry()
    ra = geo.region(g, R(geo.DIRECTION, MAG, "POS"))
    rb = geo.region(g, R(geo.NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)))
    ab = intersect(intersect(start(g), ra), rb)
    ba = intersect(intersect(start(g), rb), ra)
    assert entails(ab, ba) and entails(ba, ab)
    assert intersect(ab, ra).region == ab.region


def test_intersect_rejects_a_region_of_another_geometry() -> None:
    with pytest.raises(geo.GeometryError):
        intersect(start(geo.fixture_geometry()), geo.admissible(_closed_membership()))


def test_entails_and_possible_match_set_inclusion_and_overlap() -> None:
    g = geo.fixture_geometry()
    pos = _narrow(start(g), g, R(geo.DIRECTION, MAG, "POS"))
    p1 = _narrow(start(g), g, R(geo.EXACT, MAG, values=("fixture-mag-p1",)))
    neg = _narrow(start(g), g, R(geo.DIRECTION, MAG, "NEG"))
    assert entails(p1, pos) and not entails(pos, p1)
    assert possible(pos, p1) and possible(p1, pos)
    assert not possible(pos, neg) and not possible(neg, pos)
    assert entails(p1, geo.admissible(g))
    assert not entails(start(g), pos)
    silent = intersect(start(g), geo.region(g, R(geo.SILENCE)))
    assert not possible(silent, pos)
    assert entails(silent, start(g))
    assert not entails(silent, pos)


def test_entails_is_exact_for_a_disjunctive_region() -> None:
    g = _closed_membership()
    holds_x = geo.region(g, R(geo.NODE_MEMBERSHIP, "m", values=("x",)))
    lacks_x = geo.region(g, R(geo.EXCLUSION, "m", values=("x",)))
    both = geo.union_regions(holds_x, lacks_x)
    everything_applicable = _narrow(start(g), g, R(geo.NODE_MEMBERSHIP, "m", values=("x",)))
    assert entails(everything_applicable, holds_x)
    assert not entails(everything_applicable, lacks_x)
    # the applicable (non-silent) space is covered by holds-x or lacks-x, though neither alone covers it
    applicable = geo.Region(g.geometry_version, frozenset(b for b in geo.admissible(g).boxes if not b.silent))
    assert entails(PositionCell(g, applicable), both)
    assert not entails(PositionCell(g, applicable), holds_x)
    assert not entails(start(g), both)


def test_union_preserves_every_surviving_configuration() -> None:
    g = geo.fixture_geometry()
    a = _narrow(start(g), g, R(geo.EXACT, MAG, values=("fixture-mag-p1",)))
    b = _narrow(start(g), g, R(geo.EXACT, MAG, values=("fixture-mag-n1",)))
    u = union([a, b])
    assert entails(a, u) and entails(b, u)
    assert possible(u, a) and possible(u, b)
    assert not entails(u, a) and not entails(u, b)
    assert sign_of(u) is None
    assert union([a]).region == a.region
    assert union([a, a]).region == a.region


def test_union_keeps_a_disjunction_without_cross_terms() -> None:
    g = geo.BankGeometry(
        "two-mem-1",
        (geo.Membership("l", ("py", "rust", "go", "java"), open=False),),
    )
    py_rust = _narrow(start(g), g, R(geo.EXACT, "l", values=("py", "rust")))
    go_java = _narrow(start(g), g, R(geo.EXACT, "l", values=("go", "java")))
    u = union([py_rust, go_java])
    assert geo.contains(u.region, {"l": frozenset({"py", "rust"})})
    assert geo.contains(u.region, {"l": frozenset({"go", "java"})})
    assert not geo.contains(u.region, {"l": frozenset({"py", "go"})})
    assert cell_bits(u).exact and cell_bits(u).lo == 1.0


def test_union_of_nothing_or_of_other_geometries_raises() -> None:
    with pytest.raises(geo.GeometryError):
        union([])
    with pytest.raises(geo.GeometryError):
        union([start(geo.fixture_geometry()), start(_closed_membership())])


def test_empty_cell_is_a_conflict() -> None:
    g = _magnitude_only(bipolar=False)
    cell = _narrow(start(g), g, R(geo.DIRECTION, "m", "NEG"))
    assert empty(cell)
    assert sign_of(cell) is None
    assert depth_of(cell) is None
    assert navigation(cell) == (None, None, None)


# --- sign_of over a pure-magnitude cell agrees with the four-state mask, on all 16 masks


_STATE_RESTRICTION = {
    POS: R(geo.DIRECTION, "m", "POS"),
    NEG: R(geo.DIRECTION, "m", "NEG"),
    ZERO: R(geo.NEUTRALITY, "m"),
    SILENT: R(geo.SILENCE),
}


def _cell_of_mask(g: geo.BankGeometry, mask: int) -> PositionCell:
    states = [s for s in (POS, NEG, ZERO, SILENT) if mask & s]
    if not states:
        return _narrow(start(g), g, _STATE_RESTRICTION[POS], _STATE_RESTRICTION[NEG])
    return union([_narrow(start(g), g, _STATE_RESTRICTION[s]) for s in states])


@pytest.mark.parametrize("bipolar", [True, False])
@pytest.mark.parametrize("mask", range(16))
def test_cell_sign_agrees_with_mask_sign(mask: int, bipolar: bool) -> None:
    g = _magnitude_only(bipolar)
    effective = intersect(mask, start(bipolar))
    assert sign_of(_cell_of_mask(g, mask)) == sign_of(effective)
    assert empty(_cell_of_mask(g, mask)) == is_conflict(effective)


def test_start_cell_sign_matches_start_mask() -> None:
    assert sign_of(start(_magnitude_only())) == sign_of(start(True)) is None
    assert sign_of(start(_magnitude_only(bipolar=False))) == sign_of(start(False)) is None


def test_depth_and_sign_on_a_magnitude_cell() -> None:
    g = _magnitude_only()
    p2 = _narrow(start(g), g, R(geo.EXACT, "m", values=("p2",)))
    # p2 is the open-high endpoint: EXACT there admits the unnamed extension past it, so the sign is decided
    # (+) but the depth is unresolved (None), not 2 (Repair E).
    assert (sign_of(p2), depth_of(p2)) == (1, None)
    p1 = _narrow(start(g), g, R(geo.EXACT, "m", values=("p1",)))
    assert (sign_of(p1), depth_of(p1)) == (1, 1)  # a non-endpoint point keeps its exact depth
    n1 = _narrow(start(g), g, R(geo.EXACT, "m", values=("n1",)))
    assert (sign_of(n1), depth_of(n1)) == (-1, 1)
    ref = _narrow(start(g), g, R(geo.NEUTRALITY, "m"))
    assert (sign_of(ref), depth_of(ref)) == (0, 0)
    both = union([p2, n1])
    assert sign_of(both) is None and depth_of(both) is None
    pair = union([_narrow(start(g), g, R(geo.EXACT, "m", values=("p1",))), n1])
    assert sign_of(pair) is None and depth_of(pair) == 1


def test_open_end_keeps_depth_open_but_sign_decided() -> None:
    g = _magnitude_only()
    deep = _narrow(start(g), g, R(geo.DEPTH_BOUND, "m", "POS", lo=3))
    assert sign_of(deep) == 1
    assert depth_of(deep) is None
    assert cell_bits(deep).hi is None


def test_silence_blocks_every_projection() -> None:
    g = geo.fixture_geometry()
    maybe_silent = start(g)
    assert navigation(maybe_silent) == (None, None, None)
    silent = intersect(start(g), geo.region(g, R(geo.SILENCE)))
    assert navigation(silent) == (None, None, None)
    assert cell_bits(silent).exact and cell_bits(silent).lo == 0.0


def test_path_projection_is_the_shared_chain() -> None:
    g = geo.fixture_geometry()
    a1 = _narrow(start(g), g, R(geo.EXACT, PATH, values=("fixture-path-a1",)))
    assert path_of(a1) == ("fixture-path-root", "fixture-path-a", "fixture-path-a1")
    assert depth_of(a1, PATH) == 2
    below_a = _narrow(start(g), g, R(geo.PATH_PREFIX, PATH, values=("fixture-path-a",)))
    assert path_of(below_a) == ("fixture-path-root", "fixture-path-a")
    assert depth_of(below_a, PATH) is None
    either = union([a1, _narrow(start(g), g, R(geo.EXACT, PATH, values=("fixture-path-b",)))])
    assert path_of(either) == ("fixture-path-root",)


def test_navigation_triple_reads_sign_depth_and_path() -> None:
    g = geo.fixture_geometry()
    cell = _narrow(
        start(g),
        g,
        R(geo.EXACT, MAG, values=("fixture-mag-n2",)),
        R(geo.EXACT, PATH, values=("fixture-path-a",)),
    )
    assert navigation(cell) == (-1, 2, ("fixture-path-root", "fixture-path-a"))


def test_projection_on_the_wrong_kind_raises() -> None:
    g = geo.fixture_geometry()
    cell = _narrow(start(g), g, R(geo.NEUTRALITY))
    with pytest.raises(geo.GeometryError):
        sign_of(cell, MEM)
    with pytest.raises(geo.GeometryError):
        path_of(cell, MAG)
    with pytest.raises(geo.GeometryError):
        depth_of(cell, "no-such-constituent")


def test_cell_bits_exact_on_overlapping_boxes() -> None:
    g = _closed_membership()
    holds_x = _narrow(start(g), g, R(geo.NODE_MEMBERSHIP, "m", values=("x",)))
    holds_y = _narrow(start(g), g, R(geo.NODE_MEMBERSHIP, "m", values=("y",)))
    u = union([holds_x, holds_y])
    # subsets holding x or y: 4 + 4 - 2 = 6
    assert cell_bits(u).exact
    assert cell_bits(u).lo == math.log2(6)


def test_cell_bits_matches_brute_force_count() -> None:
    g = _closed_membership()
    names = ("x", "y", "z")
    pairs = [
        (R(geo.NODE_MEMBERSHIP, "m", values=("x",)), R(geo.EXCLUSION, "m", values=("y",))),
        (R(geo.NODE_MEMBERSHIP, "m", values=("y", "z")), R(geo.EXCLUSION, "m", values=("x",))),
    ]
    cell = union([_narrow(start(g), g, r) for r in (pairs[0][0], pairs[1][0])])
    cell = intersect(cell, geo.union_regions(geo.region(g, pairs[0][1]), geo.region(g, pairs[1][1])))
    subsets = [
        frozenset(c) for n in range(4) for c in itertools.combinations(names, n)
    ]
    count = sum(geo.contains(cell.region, {"m": s}) for s in subsets)
    assert cell_bits(cell).exact
    assert cell_bits(cell).lo == (math.log2(count) if count else 0.0)


def test_graph_distance_range_bounds_the_bits() -> None:
    g = geo.fixture_geometry()
    ranged = _narrow(start(g), g, R(geo.DEPTH_INTERVAL, "fixture-graph", lo=1, hi=2))
    bits = cell_bits(ranged)
    assert bits.hi is None and bits.lo >= 1.0
    assert entails(ranged, _narrow(start(g), g, R(geo.DEPTH_BOUND, "fixture-graph", lo=1)))
