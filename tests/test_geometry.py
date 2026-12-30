"""Tests for model_atlas.cards.geometry: the content-free bank-geometry algebra.

All geometry here is the module's generic `fixture-` geometry or a local test construction; no
real bank's nodes or boundaries exist in the module or are referenced.
"""

from __future__ import annotations

import itertools
from pathlib import Path as FsPath

import pytest

import model_atlas.cards.geometry as g
from model_atlas.cards.geometry import (
    DEPTH_BOUND,
    DEPTH_INTERVAL,
    DIRECTION,
    EXACT,
    EXCLUSION,
    NEUTRALITY,
    NODE_MEMBERSHIP,
    PATH_PREFIX,
    RESTRICTION_KINDS,
    SILENCE,
    BankGeometry,
    GeometryError,
    Graph,
    GraphPosition,
    Magnitude,
    Membership,
    Path,
    PathNode,
    Restriction,
    admissible,
    admits_silence,
    compose_for_bank,
    contains,
    fixture_geometry,
    graph_distance,
    intersect_regions,
    is_empty,
    region,
    settled_configuration,
    union_regions,
)
from model_atlas.contract import Bank

MAG = "fixture-magnitude"
PATH = "fixture-path"
MEM = "fixture-membership"
GRAPH = "fixture-graph"
MAG_POINTS = (
    "fixture-mag-n2",
    "fixture-mag-n1",
    "fixture-mag-ref",
    "fixture-mag-p1",
    "fixture-mag-p2",
)
PATH_NODES = (
    "fixture-path-root",
    "fixture-path-a",
    "fixture-path-a1",
    "fixture-path-a2",
    "fixture-path-b",
)
PROPS = ("fixture-prop-x", "fixture-prop-y", "fixture-prop-z")


def _config(
    mag: str, node: str, held: frozenset[str], dist: int = 0
) -> dict[str, g.Position]:
    return {MAG: mag, PATH: node, MEM: held, GRAPH: GraphPosition(dist)}


def _part(geo: BankGeometry, restriction: Restriction, cid: str) -> g.Part:
    (box,) = region(geo, restriction).boxes
    return dict(box.parts)[cid]


def _subsets(names: tuple[str, ...]) -> list[frozenset[str]]:
    return [
        frozenset(c)
        for n in range(len(names) + 1)
        for c in itertools.combinations(names, n)
    ]


def _all_configs() -> list[dict[str, g.Position]]:
    return [
        _config(m, n, s)
        for m in MAG_POINTS
        for n in PATH_NODES
        for s in _subsets(PROPS)
    ]


# ---------------------------------------------------------------- structure kinds


def test_magnitude_sign_and_depth_follow_distance_to_the_reference() -> None:
    m = Magnitude("fixture-m", MAG_POINTS, "fixture-mag-ref")
    assert [m.position(p) for p in MAG_POINTS] == [
        (-1, 2),
        (-1, 1),
        (0, 0),
        (1, 1),
        (1, 2),
    ]


def test_magnitude_reference_can_sit_off_centre() -> None:
    m = Magnitude("fixture-m", ("fixture-a", "fixture-b", "fixture-c"), "fixture-a")
    assert [m.position(p) for p in ("fixture-a", "fixture-b", "fixture-c")] == [
        (0, 0),
        (1, 1),
        (1, 2),
    ]


def test_magnitude_rejects_bad_construction() -> None:
    for bad in (
        lambda: Magnitude("fixture-m", (), "x"),
        lambda: Magnitude("fixture-m", ("a", "a"), "a"),
        lambda: Magnitude("fixture-m", ("a", "b"), "z"),
        lambda: Magnitude("", ("a",), "a"),
    ):
        with pytest.raises(GeometryError, match="bad_magnitude"):
            bad()
    with pytest.raises(GeometryError, match="unknown_node"):
        Magnitude("fixture-m", ("a",), "a").position("nope")


def test_path_node_yields_depth_and_common_prefix() -> None:
    p = fixture_geometry().constituent(PATH)
    assert isinstance(p, Path)
    assert p.depth("fixture-path-root") == 0
    assert p.depth("fixture-path-a2") == 2
    assert p.ancestors("fixture-path-a1") == (
        "fixture-path-root",
        "fixture-path-a",
        "fixture-path-a1",
    )
    assert p.common_prefix("fixture-path-a1", "fixture-path-a2") == (
        "fixture-path-root",
        "fixture-path-a",
    )
    assert p.common_prefix("fixture-path-a1", "fixture-path-b") == (
        "fixture-path-root",
    )
    assert p.common_prefix("fixture-path-a", "fixture-path-a1") == (
        "fixture-path-root",
        "fixture-path-a",
    )
    assert p.descendants("fixture-path-a") == {
        "fixture-path-a",
        "fixture-path-a1",
        "fixture-path-a2",
    }
    assert p.leaves() == {"fixture-path-a1", "fixture-path-a2", "fixture-path-b"}


def test_path_rejects_bad_construction() -> None:
    root = PathNode("fixture-r")
    for nodes in (
        (),
        (root, PathNode("fixture-r2")),  # two roots
        (PathNode("fixture-c", "fixture-r"), root),  # child before parent
        (root, root),  # duplicate
        (PathNode("fixture-c", "fixture-r"),),  # no root
    ):
        with pytest.raises(GeometryError, match="bad_path"):
            Path("fixture-p", nodes)
    with pytest.raises(GeometryError, match="unknown_node"):
        Path("fixture-p", (root,)).depth("nope")


def test_membership_and_graph_reject_bad_construction() -> None:
    with pytest.raises(GeometryError, match="bad_membership"):
        Membership("fixture-m", ())
    with pytest.raises(GeometryError, match="bad_membership"):
        Membership("fixture-m", ("a", "a"))
    with pytest.raises(GeometryError, match="bad_graph"):
        Graph("fixture-g", ("r",), "not_a_distance")
    with pytest.raises(GeometryError, match="bad_graph"):
        Graph("fixture-g", (), "nearest_root")


def test_graph_distance_definitions_over_read_time_edges() -> None:
    edges = [
        ("c", "rel", "b"),
        ("b", "rel", "a"),
        ("c", "rel", "x"),
        ("x", "other", "q"),
    ]
    nearest = Graph("fixture-g", ("rel",), "nearest_root")
    assert graph_distance(nearest, edges, "a") == 0
    assert graph_distance(nearest, edges, "c") == 1  # c -> x, x has no `rel` parent
    longest = Graph("fixture-g", ("rel",), "max_generational")
    assert graph_distance(longest, edges, "c") == 2
    named = Graph("fixture-g", ("rel",), "named_ancestor")
    assert graph_distance(named, edges, "c", anchor="a") == 2
    assert graph_distance(named, edges, "c", anchor="zzz") is None
    assert graph_distance(named, edges, "c") is None
    cyclic = [("a", "rel", "b"), ("b", "rel", "a")]
    with pytest.raises(GeometryError, match="cyclic_graph"):
        graph_distance(longest, cyclic, "a")
    assert graph_distance(nearest, cyclic, "a") is None


# ---------------------------------------------------------------- composition


def test_composition_validates() -> None:
    mag = Magnitude("fixture-x", ("a",), "a")
    with pytest.raises(GeometryError, match="bad_geometry"):
        BankGeometry("", (mag,))
    with pytest.raises(GeometryError, match="bad_geometry"):
        BankGeometry("fixture-v", ())
    with pytest.raises(GeometryError, match="duplicate_constituent"):
        BankGeometry("fixture-v", (mag, mag))
    with pytest.raises(GeometryError, match="bipolarity_mismatch"):
        BankGeometry("fixture-v", (mag,), bipolar=True, bank=Bank.LINEAGE)
    with pytest.raises(GeometryError, match="unknown_target"):
        BankGeometry("fixture-v", (mag,)).constituent("nope")


def test_compose_for_bank_takes_polarity_from_bank_bipolarity() -> None:
    mag = Magnitude("fixture-x", ("a",), "a")
    assert compose_for_bank(Bank.LINEAGE, [mag], "fixture-v").bipolar is False
    assert compose_for_bank(Bank.CAPABILITY, [mag], "fixture-v").bipolar is True


def test_geometry_is_versioned() -> None:
    geo = fixture_geometry()
    assert geo.geometry_version == "fixture-geometry-1"
    assert admissible(geo).geometry_version == geo.geometry_version
    assert region(geo, Restriction(NEUTRALITY)).geometry_version == geo.geometry_version


def test_admissible_space_holds_every_configuration_and_silence() -> None:
    geo = fixture_geometry()
    x_b = admissible(geo)
    assert admits_silence(x_b)
    assert all(contains(x_b, c) for c in _all_configs())


def test_composition_varies_magnitude_and_membership_independently() -> None:
    geo = fixture_geometry()
    pos = region(geo, Restriction(DIRECTION, MAG, sign="POS"))
    needs_x = region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)))
    both = intersect_regions(pos, needs_x)
    assert not is_empty(both)
    for m, n, s in itertools.product(MAG_POINTS, PATH_NODES, _subsets(PROPS)):
        cfg = _config(m, n, s)
        on_positive_side = m in ("fixture-mag-p1", "fixture-mag-p2")
        holds_x = "fixture-prop-x" in s
        assert contains(pos, cfg) is on_positive_side
        assert contains(needs_x, cfg) is holds_x
        assert contains(both, cfg) is (on_positive_side and holds_x)
    assert len(both.boxes) == 1  # a product, not an enumeration


# ---------------------------------------------------------------- region: magnitude


def test_direction_selects_a_side_and_reaches_the_open_end() -> None:
    geo = fixture_geometry()
    pos = region(geo, Restriction(DIRECTION, MAG, sign="POS"))
    (box,) = pos.boxes
    mask = dict(box.parts)[MAG]
    assert isinstance(mask, g.Mask)
    assert mask.points == {"fixture-mag-p1", "fixture-mag-p2"}
    assert mask.beyond == {g.BEYOND_HIGH}
    neg = _part(geo, Restriction(DIRECTION, MAG, sign="NEG"), MAG)
    assert isinstance(neg, g.Mask)
    assert neg.points == {"fixture-mag-n1", "fixture-mag-n2"}
    assert neg.beyond == frozenset()  # the low end is closed in the fixture


def test_exact_neutrality_exclusion_and_membership_on_a_magnitude() -> None:
    geo = fixture_geometry()
    exact = region(geo, Restriction(EXACT, MAG, values=("fixture-mag-p1",)))
    assert not is_empty(
        intersect_regions(exact, region(geo, Restriction(NEUTRALITY, PATH)))
    )
    assert contains(exact, _config("fixture-mag-p1", "fixture-path-b", frozenset()))
    assert not contains(exact, _config("fixture-mag-p2", "fixture-path-b", frozenset()))
    neutral = region(geo, Restriction(NEUTRALITY, MAG))
    assert contains(neutral, _config("fixture-mag-ref", "fixture-path-b", frozenset()))
    assert not contains(
        neutral, _config("fixture-mag-p1", "fixture-path-b", frozenset())
    )
    excl = region(geo, Restriction(EXCLUSION, MAG, values=("fixture-mag-ref",)))
    assert not contains(excl, _config("fixture-mag-ref", "fixture-path-b", frozenset()))
    assert contains(excl, _config("fixture-mag-n1", "fixture-path-b", frozenset()))
    either = region(
        geo,
        Restriction(NODE_MEMBERSHIP, MAG, values=("fixture-mag-n1", "fixture-mag-p1")),
    )
    assert contains(either, _config("fixture-mag-n1", "fixture-path-b", frozenset()))
    assert contains(either, _config("fixture-mag-p1", "fixture-path-b", frozenset()))
    assert not contains(
        either, _config("fixture-mag-p2", "fixture-path-b", frozenset())
    )


def test_magnitude_depth_bound_and_interval_by_side() -> None:
    geo = fixture_geometry()
    both_sides = region(geo, Restriction(DEPTH_BOUND, MAG, lo=1))
    for m in MAG_POINTS:
        assert contains(both_sides, _config(m, "fixture-path-b", frozenset())) is (
            m != "fixture-mag-ref"
        )
    pos_only = region(geo, Restriction(DEPTH_INTERVAL, MAG, sign="POS", lo=1, hi=1))
    assert contains(pos_only, _config("fixture-mag-p1", "fixture-path-b", frozenset()))
    assert not contains(
        pos_only, _config("fixture-mag-p2", "fixture-path-b", frozenset())
    )
    assert not contains(
        pos_only, _config("fixture-mag-n1", "fixture-path-b", frozenset())
    )
    upto = region(geo, Restriction(DEPTH_BOUND, MAG, hi=0))
    assert contains(upto, _config("fixture-mag-ref", "fixture-path-b", frozenset()))
    assert not contains(upto, _config("fixture-mag-p1", "fixture-path-b", frozenset()))


def test_open_enumeration_keeps_a_depth_lower_bound_indeterminate() -> None:
    geo = fixture_geometry()  # magnitude open at the high end
    at_least_deepest = intersect_regions(
        region(geo, Restriction(DEPTH_BOUND, MAG, sign="POS", lo=2)),
        intersect_regions(
            region(geo, Restriction(NEUTRALITY, PATH)),
            intersect_regions(
                region(geo, Restriction(EXACT, MEM)),
                region(geo, Restriction(NEUTRALITY, GRAPH)),
            ),
        ),
    )
    mask = dict(next(iter(at_least_deepest.boxes)).parts)[MAG]
    assert isinstance(mask, g.Mask)
    assert mask.points == {"fixture-mag-p2"}
    assert mask.beyond == {g.BEYOND_HIGH}  # a deeper, unnamed point is still possible
    assert settled_configuration(geo, at_least_deepest) is None
    # the same restriction against a closed end settles k
    closed = BankGeometry(
        "fixture-v",
        (Magnitude("fixture-m", MAG_POINTS, "fixture-mag-ref", open_high=False),),
    )
    settled = settled_configuration(
        closed, region(closed, Restriction(DEPTH_BOUND, "fixture-m", sign="POS", lo=2))
    )
    assert settled == {"fixture-m": "fixture-mag-p2"}


def test_open_end_keeps_an_upper_bound_open_only_beyond_the_named_range() -> None:
    geo = fixture_geometry()
    within = _part(geo, Restriction(DEPTH_BOUND, MAG, sign="POS", hi=2), MAG)
    assert isinstance(within, g.Mask)
    assert (
        within.beyond == frozenset()
    )  # <= 2 cannot reach an unnamed point past depth 2
    past = _part(geo, Restriction(DEPTH_BOUND, MAG, sign="POS", hi=3), MAG)
    assert isinstance(past, g.Mask)
    assert past.beyond == {g.BEYOND_HIGH}  # an unnamed point at depth 3 may exist


def test_unipolar_magnitude_opens_without_a_negative_side() -> None:
    geo = fixture_geometry(bipolar=False)
    assert is_empty(region(geo, Restriction(DIRECTION, MAG, sign="NEG")))
    assert is_empty(region(geo, Restriction(EXACT, MAG, values=("fixture-mag-n1",))))
    assert not is_empty(region(geo, Restriction(DIRECTION, MAG, sign="POS")))
    assert not contains(
        admissible(geo), _config("fixture-mag-n2", "fixture-path-b", frozenset())
    )
    assert contains(
        admissible(geo), _config("fixture-mag-ref", "fixture-path-b", frozenset())
    )
    open_low = BankGeometry(
        "fixture-v",
        (Magnitude("fixture-m", ("a", "b"), "b", open_low=True),),
        bipolar=False,
    )
    assert is_empty(region(open_low, Restriction(DIRECTION, "fixture-m", sign="NEG")))
    assert not is_empty(
        region(
            BankGeometry("fixture-v", open_low.constituents),
            Restriction(DIRECTION, "fixture-m", sign="NEG"),
        )
    )


# ---------------------------------------------------------------- region: path


def test_path_prefix_region_is_the_node_and_everything_below() -> None:
    geo = fixture_geometry()
    mask = _part(geo, Restriction(PATH_PREFIX, PATH, values=("fixture-path-a",)), PATH)
    assert isinstance(mask, g.Mask)
    assert mask.points == {"fixture-path-a", "fixture-path-a1", "fixture-path-a2"}
    assert mask.beyond == {
        "fixture-path-a1",
        "fixture-path-a2",
    }  # open: unnamed nodes below those leaves
    open_path = fixture_geometry().constituent(PATH)
    assert isinstance(open_path, Path)
    closed = BankGeometry("fixture-v", (Path("fixture-p", open_path.nodes, open=False),))
    cmask = _part(
        closed,
        Restriction(PATH_PREFIX, "fixture-p", values=("fixture-path-a",)),
        "fixture-p",
    )
    assert isinstance(cmask, g.Mask)
    assert cmask.beyond == frozenset()


def test_path_node_exact_exclusion_neutrality_and_depth() -> None:
    geo = fixture_geometry()
    exact = region(geo, Restriction(EXACT, PATH, values=("fixture-path-a1",)))
    assert contains(exact, _config("fixture-mag-ref", "fixture-path-a1", frozenset()))
    assert not contains(
        exact, _config("fixture-mag-ref", "fixture-path-a", frozenset())
    )
    root = region(geo, Restriction(NEUTRALITY, PATH))
    assert contains(root, _config("fixture-mag-ref", "fixture-path-root", frozenset()))
    excl = region(geo, Restriction(EXCLUSION, PATH, values=("fixture-path-a",)))
    assert not contains(excl, _config("fixture-mag-ref", "fixture-path-a", frozenset()))
    assert contains(excl, _config("fixture-mag-ref", "fixture-path-a1", frozenset()))
    deep = region(geo, Restriction(DEPTH_BOUND, PATH, lo=2))
    assert contains(deep, _config("fixture-mag-ref", "fixture-path-a2", frozenset()))
    assert not contains(deep, _config("fixture-mag-ref", "fixture-path-a", frozenset()))
    band = region(geo, Restriction(DEPTH_INTERVAL, PATH, lo=1, hi=1))
    for n, expect in zip(PATH_NODES, (False, True, False, False, True)):
        assert contains(band, _config("fixture-mag-ref", n, frozenset())) is expect


def test_path_open_deep_end_keeps_depth_lower_bound_indeterminate_per_leaf() -> None:
    geo = fixture_geometry()
    mask = _part(geo, Restriction(DEPTH_BOUND, PATH, lo=1), PATH)
    assert isinstance(mask, g.Mask)
    assert mask.beyond == {"fixture-path-a1", "fixture-path-a2", "fixture-path-b"}
    # an upper bound only reaches past leaves shallower than it
    capped = _part(geo, Restriction(DEPTH_BOUND, PATH, hi=2), PATH)
    assert isinstance(capped, g.Mask)
    assert capped.beyond == {"fixture-path-b"}


# ---------------------------------------------------------------- region: membership


def test_membership_region_distinguishes_required_excluded_and_open() -> None:
    geo = fixture_geometry()
    x, y = "fixture-prop-x", "fixture-prop-y"
    req = region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=(x,)))
    exc = region(geo, Restriction(EXCLUSION, MEM, values=(y,)))
    both = intersect_regions(req, exc)
    base: tuple[str, str] = ("fixture-mag-ref", "fixture-path-root")
    assert contains(both, _config(*base, frozenset({x})))
    assert contains(both, _config(*base, frozenset({x, "fixture-prop-z"})))
    assert not contains(both, _config(*base, frozenset({x, y})))  # excluded held
    assert not contains(both, _config(*base, frozenset()))  # required missing
    # neither requirement closes the other properties: z stays open
    assert contains(both, _config(*base, frozenset({x})))
    assert contains(both, _config(*base, frozenset({x, "fixture-prop-z"})))


def test_required_and_excluded_overlap_is_the_empty_region() -> None:
    geo = fixture_geometry()
    x = "fixture-prop-x"
    req = region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=(x,)))
    exc = region(geo, Restriction(EXCLUSION, MEM, values=(x,)))
    assert is_empty(intersect_regions(req, exc))
    assert not admits_silence(intersect_regions(req, exc))


def test_second_membership_narrows_without_contradicting_the_first() -> None:
    geo = fixture_geometry()
    one = region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)))
    two = intersect_regions(
        one, region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-y",)))
    )
    assert not is_empty(two)
    base: tuple[str, str] = ("fixture-mag-ref", "fixture-path-root")
    assert contains(
        two, _config(*base, frozenset({"fixture-prop-x", "fixture-prop-y"}))
    )
    assert not contains(two, _config(*base, frozenset({"fixture-prop-x"})))


def test_membership_exact_and_neutrality_and_open_vs_closed_settling() -> None:
    open_geo = BankGeometry("fixture-v", (Membership("fixture-m", PROPS, open=True),))
    closed_geo = BankGeometry(
        "fixture-v", (Membership("fixture-m", PROPS, open=False),)
    )
    exact = Restriction(EXACT, "fixture-m", values=("fixture-prop-x",))
    assert (
        settled_configuration(open_geo, region(open_geo, exact)) is None
    )  # more may be unnamed
    assert settled_configuration(closed_geo, region(closed_geo, exact)) == {
        "fixture-m": frozenset({"fixture-prop-x"})
    }
    assert settled_configuration(
        closed_geo, region(closed_geo, Restriction(NEUTRALITY, "fixture-m"))
    ) == {"fixture-m": frozenset()}
    # an unnamed property is admissible only on an open enumeration
    unnamed = Restriction(NODE_MEMBERSHIP, "fixture-m", values=("fixture-prop-new",))
    assert not is_empty(region(open_geo, unnamed))
    with pytest.raises(GeometryError, match="unknown_node"):
        region(closed_geo, unnamed)


# ---------------------------------------------------------------- region: graph, silence


def test_graph_witness_exclusion_depth_and_neutrality() -> None:
    geo = fixture_geometry()
    base: tuple[str, str, frozenset[str]] = (
        "fixture-mag-ref",
        "fixture-path-root",
        frozenset(),
    )

    def cfg(
        dist: int, wit: frozenset[tuple[str, str]] = frozenset()
    ) -> dict[str, g.Position]:
        return {
            MAG: base[0],
            PATH: base[1],
            MEM: base[2],
            GRAPH: GraphPosition(dist, wit),
        }

    w = ("fixture-rel-from", "fixture-ent")
    witnessed = region(
        geo,
        Restriction(
            NODE_MEMBERSHIP, GRAPH, values=("fixture-ent",), relation="fixture-rel-from"
        ),
    )
    assert contains(witnessed, cfg(1, frozenset({w})))
    assert not contains(witnessed, cfg(1))
    barred = region(
        geo,
        Restriction(
            EXCLUSION, GRAPH, values=("fixture-ent",), relation="fixture-rel-from"
        ),
    )
    assert not contains(barred, cfg(1, frozenset({w})))
    assert contains(barred, cfg(1))
    atleast = region(
        geo, Restriction(DEPTH_BOUND, GRAPH, lo=2)
    )  # an incomplete chain: >= k, unbounded above
    assert contains(atleast, cfg(5)) and not contains(atleast, cfg(1))
    assert settled_configuration(geo, atleast) is None
    exact_hop = region(geo, Restriction(DEPTH_INTERVAL, GRAPH, lo=2, hi=2))
    assert contains(exact_hop, cfg(2)) and not contains(exact_hop, cfg(3))
    assert contains(region(geo, Restriction(NEUTRALITY, GRAPH)), cfg(0))
    with pytest.raises(GeometryError, match="unknown_relation"):
        region(geo, Restriction(NODE_MEMBERSHIP, GRAPH, values=("e",), relation="nope"))


def test_silence_is_distinct_from_every_position() -> None:
    geo = fixture_geometry()
    silent = region(geo, Restriction(SILENCE))
    assert admits_silence(silent)
    assert not contains(
        silent, _config("fixture-mag-ref", "fixture-path-root", frozenset())
    )
    neutral = region(geo, Restriction(NEUTRALITY))
    assert not admits_silence(neutral)  # the reference configuration is not silence
    assert contains(
        neutral, _config("fixture-mag-ref", "fixture-path-root", frozenset(), 0)
    )
    assert is_empty(intersect_regions(silent, neutral))
    assert admits_silence(union_regions(silent, neutral))
    for r in (
        Restriction(DIRECTION, MAG, sign="POS"),
        Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)),
    ):
        assert not admits_silence(
            region(geo, r)
        )  # asserting a position says the bank applies


def test_bank_wide_neutrality_is_every_constituents_reference() -> None:
    geo = fixture_geometry()
    neutral = region(geo, Restriction(NEUTRALITY))
    assert contains(
        neutral, _config("fixture-mag-ref", "fixture-path-root", frozenset())
    )
    assert not contains(
        neutral,
        _config("fixture-mag-ref", "fixture-path-root", frozenset({"fixture-prop-x"})),
    )
    assert not contains(
        neutral, _config("fixture-mag-p1", "fixture-path-root", frozenset())
    )


# ---------------------------------------------------------------- region: purity, totality, errors


def test_region_is_total_over_the_restriction_kinds_and_pure() -> None:
    geo = fixture_geometry()
    one_each = {
        DIRECTION: Restriction(DIRECTION, MAG, sign="NEG"),
        EXACT: Restriction(EXACT, PATH, values=("fixture-path-b",)),
        DEPTH_BOUND: Restriction(DEPTH_BOUND, MAG, lo=1),
        DEPTH_INTERVAL: Restriction(DEPTH_INTERVAL, GRAPH, lo=0, hi=3),
        PATH_PREFIX: Restriction(PATH_PREFIX, PATH, values=("fixture-path-a",)),
        NODE_MEMBERSHIP: Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-z",)),
        EXCLUSION: Restriction(EXCLUSION, MEM, values=("fixture-prop-z",)),
        NEUTRALITY: Restriction(NEUTRALITY),
        SILENCE: Restriction(SILENCE),
    }
    assert set(one_each) == RESTRICTION_KINDS
    for restriction in one_each.values():
        first = region(geo, restriction)
        assert isinstance(first, g.Region)
        assert region(geo, restriction) == first  # pure: same inputs, equal outputs
        assert region(geo, restriction) is not None
    # the geometry and the restriction are not mutated
    assert geo == fixture_geometry()
    assert one_each[DIRECTION] == Restriction(DIRECTION, MAG, sign="NEG")


def test_every_region_lies_inside_the_admissible_space() -> None:
    geo = fixture_geometry()
    x_b = admissible(geo)
    for r in (
        Restriction(DIRECTION, MAG, sign="POS"),
        Restriction(PATH_PREFIX, PATH, values=("fixture-path-a",)),
        Restriction(NEUTRALITY),
        Restriction(SILENCE),
    ):
        reg = region(geo, r)
        assert intersect_regions(reg, x_b) == reg


def test_intersect_never_widens_and_union_keeps_both() -> None:
    geo = fixture_geometry()
    a = region(geo, Restriction(DIRECTION, MAG, sign="POS"))
    b = region(geo, Restriction(NODE_MEMBERSHIP, MEM, values=("fixture-prop-x",)))
    both = intersect_regions(a, b)
    for cfg in _all_configs():
        if contains(both, cfg):
            assert contains(a, cfg) and contains(b, cfg)
    either = union_regions(a, b)
    for cfg in _all_configs():
        assert contains(either, cfg) is (contains(a, cfg) or contains(b, cfg))
    assert len(either.boxes) == 2  # a disjunction is retained, not collapsed


def test_regions_of_different_versions_do_not_combine() -> None:
    a = admissible(fixture_geometry())
    b = admissible(BankGeometry("fixture-other", fixture_geometry().constituents))
    with pytest.raises(GeometryError, match="version_mismatch"):
        intersect_regions(a, b)
    with pytest.raises(GeometryError, match="version_mismatch"):
        union_regions(a, b)


def test_malformed_restrictions_raise_with_a_code() -> None:
    geo = fixture_geometry()
    cases: list[tuple[Restriction, str]] = [
        (Restriction(EXACT, "nope", values=("x",)), "unknown_target"),
        (Restriction(EXACT, MAG, values=("nope",)), "unknown_node"),
        (Restriction(EXACT, PATH, values=("nope",)), "unknown_node"),
        (
            Restriction(EXACT, MAG, values=("fixture-mag-p1", "fixture-mag-p2")),
            "bad_values",
        ),
        (Restriction(NODE_MEMBERSHIP, MEM), "bad_values"),
        (Restriction(DIRECTION, MAG), "bad_sign"),
        (Restriction(DIRECTION, PATH, sign="POS"), "inapplicable_restriction"),
        (Restriction(DEPTH_BOUND, MEM, lo=1), "inapplicable_restriction"),
        (
            Restriction(PATH_PREFIX, MAG, values=("fixture-mag-p1",)),
            "inapplicable_restriction",
        ),
        (Restriction(EXACT, GRAPH, values=("e",)), "inapplicable_restriction"),
        (Restriction(DEPTH_BOUND, MAG), "bad_bounds"),
        (Restriction(DEPTH_BOUND, MAG, lo=1, hi=2), "bad_bounds"),
        (Restriction(DEPTH_INTERVAL, MAG, lo=1), "bad_bounds"),
        (Restriction(DEPTH_INTERVAL, MAG, lo=3, hi=1), "bad_bounds"),
    ]
    for restriction, code in cases:
        with pytest.raises(GeometryError, match=code):
            region(geo, restriction)


def test_restriction_construction_validates() -> None:
    for bad, code in (
        (lambda: Restriction("nope", MAG), "bad_restriction_kind"),
        (lambda: Restriction(DIRECTION, MAG, sign="UP"), "bad_sign"),
        (lambda: Restriction(DEPTH_BOUND, MAG, lo=-1), "bad_bounds"),
        (lambda: Restriction(SILENCE, MAG), "bad_target"),
        (lambda: Restriction(EXACT), "missing_target"),
    ):
        with pytest.raises(GeometryError, match=code):
            bad()


def test_incomplete_configuration_is_an_error() -> None:
    with pytest.raises(GeometryError, match="incomplete_configuration"):
        contains(admissible(fixture_geometry()), {MAG: "fixture-mag-ref"})


def test_settled_configuration_needs_every_constituent_pinned() -> None:
    geo = fixture_geometry()
    assert settled_configuration(geo, admissible(geo)) is None  # two boxes (SILENT too)
    assert settled_configuration(geo, region(geo, Restriction(SILENCE))) is None
    assert (
        settled_configuration(geo, region(geo, Restriction(NEUTRALITY))) is None
    )  # membership open
    closed = BankGeometry(
        "fixture-v",
        (
            Magnitude("fixture-m", MAG_POINTS, "fixture-mag-ref"),
            Membership("fixture-s", PROPS, open=False),
            Graph("fixture-g", ("fixture-rel-from",), "nearest_root"),
        ),
    )
    assert settled_configuration(closed, region(closed, Restriction(NEUTRALITY))) == {
        "fixture-m": "fixture-mag-ref",
        "fixture-s": frozenset(),
        "fixture-g": GraphPosition(0),
    }


# ---------------------------------------------------------------- content-freedom


def test_module_encodes_no_real_bank_content() -> None:
    source = FsPath(g.__file__).read_text(encoding="utf-8").lower()
    for real in (
        "gptq",
        "awq",
        "gguf",
        "llama",
        "mistral",
        "python",
        "rust",
        "mmlu",
        "transformer",
        "decoder",
        "sft",
        "rlhf",
        "olympiad",
        "quantiz",
        "context length",
        "7b",
        "70b",
        "lora",
    ):
        assert real not in source, real
    geo = fixture_geometry()
    for c in geo.constituents:
        assert c.id.startswith("fixture-")
    mag, path, mem, graph = geo.constituents
    assert isinstance(mag, Magnitude) and all(
        p.startswith("fixture-") for p in mag.points
    )
    assert isinstance(path, Path) and all(
        n.name.startswith("fixture-") for n in path.nodes
    )
    assert isinstance(mem, Membership) and all(
        n.startswith("fixture-") for n in mem.names
    )
    assert isinstance(graph, Graph) and all(
        r.startswith("fixture-") for r in graph.relations
    )
    assert geo.bank is None


def test_module_imports_only_stdlib_and_contract() -> None:
    import ast

    tree = ast.parse(FsPath(g.__file__).read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add(("." * node.level) + (node.module or ""))
    assert roots <= {
        "__future__",
        "bisect",
        "collections.abc",
        "collections",
        "math",
        "dataclasses",
        "typing",
        "..contract",
    }


# --- G2: resolving a magnitude point from a quantity ----------------------------------------------------------------


def _banded(**kw: object) -> Magnitude:
    return Magnitude(
        "m", ("a", "b", "c", "d"), "b", boundaries=(10.0, 20.0, 30.0), **kw  # type: ignore[arg-type]
    )


@pytest.mark.parametrize(
    ("q", "point"),
    [
        (-1e9, "a"),
        (0, "a"),
        (9.999, "a"),
        (10, "b"),  # a cutoff belongs to the band above it
        (15, "b"),
        (20, "c"),
        (29.5, "c"),
        (30, "d"),
        (1e12, "d"),
    ],
)
def test_point_for_quantity_returns_the_band_point_and_the_end_points_beyond_the_cutoffs(
    q: float, point: str
) -> None:
    assert g.point_for_quantity(_banded(), q) == point


def test_point_for_quantity_returns_the_named_end_point_whether_or_not_the_end_is_open() -> None:
    for low, high in itertools.product((False, True), repeat=2):
        m = _banded(open_low=low, open_high=high)
        assert g.point_for_quantity(m, -1e9) == "a"
        assert g.point_for_quantity(m, 1e9) == "d"


def test_point_for_quantity_without_boundaries_or_with_a_bad_quantity_raises() -> None:
    plain = Magnitude("m", ("a", "b"), "a")
    with pytest.raises(GeometryError, match="no_boundaries"):
        g.point_for_quantity(plain, 1.0)
    for bad in (float("nan"), float("inf"), True, "3"):
        with pytest.raises(GeometryError, match="bad_quantity"):
            g.point_for_quantity(_banded(), bad)  # type: ignore[arg-type]


def test_point_for_quantity_is_monotone_over_the_points() -> None:
    m = _banded()
    last = -1
    for q in range(-5, 50):
        index = m.index(g.point_for_quantity(m, q))
        assert index >= last
        last = index


def test_boundaries_default_empty_and_are_validated() -> None:
    assert Magnitude("m", ("a", "b"), "a").boundaries == ()
    assert Magnitude("m", ("a",), "a", boundaries=()).boundaries == ()
    assert Magnitude("m", ("a", "b"), "a", boundaries=(1,)).boundaries == (1,)
    for points, cuts in (
        (("a", "b"), (1.0, 2.0)),  # too many
        (("a", "b", "c"), (1.0,)),  # too few
        (("a", "b", "c"), (2.0, 1.0)),  # descending
        (("a", "b", "c"), (1.0, 1.0)),  # not strictly ascending
        (("a", "b"), (float("nan"),)),
        (("a", "b"), (float("inf"),)),
    ):
        with pytest.raises(GeometryError, match="bad_boundaries"):
            Magnitude("m", points, "a", boundaries=cuts)


def test_the_fixture_magnitude_carries_boundaries_and_places_each_band_at_its_sign_and_depth() -> None:
    geometry = fixture_geometry()
    magnitude = geometry.constituent("fixture-magnitude")
    assert isinstance(magnitude, Magnitude)
    expected = {
        0.5: ("fixture-mag-n2", -1, 2),
        5: ("fixture-mag-n1", -1, 1),
        50: ("fixture-mag-ref", 0, 0),
        500: ("fixture-mag-p1", 1, 1),
        5000: ("fixture-mag-p2", 1, 2),
    }
    for q, (point, sign, depth) in expected.items():
        resolved = g.point_for_quantity(magnitude, q)
        assert resolved == point
        assert magnitude.position(resolved) == (sign, depth)
