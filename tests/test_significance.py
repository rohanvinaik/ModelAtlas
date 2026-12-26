"""Hand tests for the pure reachability measures (T-Q2a).

These return int, set, list and bool, so they are pinned by hand tests, not by Detective.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace

import pytest

from model_atlas import significance
from model_atlas.graph import ModelGraph, build_graph
from model_atlas.significance import (
    GraphStats,
    SignificanceChannels,
    _percentile,
    articulation_points,
    band_of,
    components,
    coverage,
    is_bridge,
    lineage_subgraph,
    live_core_seed,
    marginal_coverage,
    measure_significance,
    pagerank,
    reach_band_of,
    reachable,
    significance_band,
    spread_from_core,
)


# --- reachable ------------------------------------------------------------------


def test_reachable_follows_a_chain_and_excludes_the_start():
    assert reachable({"a": {"b": 1.0}, "b": {"c": 1.0}}, "a") == {"b", "c"}


def test_reachable_of_a_dead_branch_node_is_empty():
    assert reachable({"a": {}}, "a") == set()


def test_reachable_of_a_sink_with_no_out_edges_is_empty():
    assert reachable({"a": {"b": 1.0}}, "b") == set()


def test_reachable_of_an_absent_start_is_empty():
    assert reachable({"a": {"b": 1.0}}, "zzz") == set()


def test_reachable_terminates_on_a_cycle_and_excludes_the_start():
    adj = {"a": {"b": 1}, "b": {"a": 1}}
    assert reachable(adj, "a") == {"b"}
    assert reachable(adj, "b") == {"a"}


def test_a_self_loop_does_not_make_the_start_reachable_from_itself():
    assert reachable({"a": {"a": 1.0}}, "a") == set()


# --- coverage -------------------------------------------------------------------


def test_coverage_is_zero_for_a_sink_and_full_forward_size_for_a_source():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}}
    kappa = coverage(adj)
    assert kappa["c"] == 0
    assert kappa["a"] == 2
    assert kappa == {"a": 2, "b": 1, "c": 0}


def test_a_dead_branch_node_has_kappa_zero():
    assert coverage({"a": {}, "b": {"a": 1.0}}) == {"a": 0, "b": 1}


def test_coverage_includes_a_node_that_only_appears_as_a_target():
    assert coverage({"a": {"b": 1.0}}) == {"a": 1, "b": 0}


def test_a_node_reaching_a_mesh_has_higher_kappa_than_a_node_inside_it():
    adj = {
        "x": {"m1": 1.0},
        "m1": {"m2": 1.0, "m3": 1.0},
        "m2": {"m1": 1.0, "m3": 1.0},
        "m3": {"m1": 1.0, "m2": 1.0},
    }
    kappa = coverage(adj)
    assert kappa["x"] == 3
    assert kappa["m1"] == 2
    assert kappa["x"] > kappa["m1"]


# --- marginal_coverage ----------------------------------------------------------


def test_marginal_coverage_with_an_empty_selection_is_the_full_reach():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}}
    for node in ("a", "b", "c"):
        assert marginal_coverage(adj, node, []) == len(reachable(adj, node))
    assert marginal_coverage(adj, "a", []) == 2


def test_a_selection_that_already_covers_the_reach_leaves_zero():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}}
    assert marginal_coverage(adj, "a", ["b"]) == 0
    assert marginal_coverage(adj, "a", ["b", "c"]) == 0


def test_marginal_coverage_subtracts_the_forward_reach_of_each_selected_node():
    adj = {"a": {"b": 1.0}, "b": {"c": 1.0}, "c": {"d": 1.0}}
    # reach(a) = {b, c, d}; selecting c covers c and reach(c) = {d}, leaving {b}.
    assert marginal_coverage(adj, "a", ["c"]) == 1


def test_a_selected_node_is_covered_even_when_it_has_no_reach():
    adj = {"a": {"b": 1.0, "c": 1.0}}
    # reach(a) = {b, c}; selecting b covers b (reach(b) is empty), leaving {c}.
    assert marginal_coverage(adj, "a", ["b"]) == 1


# --- components -----------------------------------------------------------------


def test_two_clusters_give_two_components():
    comps = components({"a": {"b": 1.0}, "c": {"d": 1.0}})
    assert len(comps) == 2
    assert {frozenset(c) for c in comps} == {frozenset({"a", "b"}), frozenset({"c", "d"})}


def test_edges_are_read_undirected_so_two_sources_of_one_target_share_a_component():
    # No forward path joins a and c; only the undirected reading does.
    assert components({"a": {"b": 1.0}, "c": {"b": 1.0}}) == [{"a", "b", "c"}]


def test_a_target_only_node_belongs_to_its_source_component():
    assert components({"a": {"b": 1.0}}) == [{"a", "b"}]


def test_an_isolated_node_is_a_singleton_component():
    assert components({"a": {}}) == [{"a"}]


def test_an_empty_graph_has_no_components():
    assert components({}) == []


# --- is_bridge ------------------------------------------------------------------


def test_is_bridge_is_true_for_nodes_in_different_clusters():
    adj = {"a": {"b": 1.0}, "c": {"d": 1.0}}
    assert is_bridge(adj, "a", "c") is True
    assert is_bridge(adj, "b", "d") is True


def test_is_bridge_is_false_for_nodes_in_one_cluster():
    adj = {"a": {"b": 1.0}, "c": {"b": 1.0}}
    assert is_bridge(adj, "a", "b") is False
    assert is_bridge(adj, "a", "c") is False
    assert is_bridge(adj, "b", "a") is False


def test_is_bridge_is_false_when_either_node_is_absent():
    adj = {"a": {"b": 1.0}, "c": {"d": 1.0}}
    assert is_bridge(adj, "a", "zzz") is False
    assert is_bridge(adj, "zzz", "c") is False
    assert is_bridge(adj, "zzz", "yyy") is False


def test_a_node_is_not_a_bridge_to_itself():
    assert is_bridge({"a": {"b": 1.0}, "c": {"d": 1.0}}, "a", "a") is False


# --- pagerank -------------------------------------------------------------------


def test_pagerank_of_a_two_cycle_is_uniform_and_sums_to_one():
    pr = pagerank({"a": {"b": 1.0}, "b": {"a": 1.0}})
    assert pr["a"] == pytest.approx(0.5)
    assert pr["b"] == pytest.approx(0.5)
    assert sum(pr.values()) == pytest.approx(1.0)


def test_pagerank_gives_a_hub_pointed_to_by_many_the_highest_value():
    pr = pagerank({"x1": {"hub": 1.0}, "x2": {"hub": 1.0}, "x3": {"hub": 1.0}})
    assert pr["hub"] > max(value for node, value in pr.items() if node != "hub")


def test_pagerank_keeps_total_mass_when_a_node_has_no_out_edges():
    pr = pagerank({"a": {"b": 1.0}})
    assert set(pr) == {"a", "b"}
    assert sum(pr.values()) == pytest.approx(1.0)


def test_pagerank_of_a_zero_out_weight_node_is_dangling_and_does_not_raise():
    pr = pagerank({"a": {"b": 0.0}})
    assert pr["a"] == pytest.approx(0.5)
    assert pr["b"] == pytest.approx(0.5)
    assert sum(pr.values()) == pytest.approx(1.0)


def test_a_zero_out_weight_edge_scores_the_same_as_no_out_edge():
    with_zero_weight = pagerank({"a": {"b": 0.0}, "c": {"a": 1.0}})
    with_no_edge = pagerank({"a": {}, "b": {}, "c": {"a": 1.0}})
    assert with_zero_weight.keys() == with_no_edge.keys()
    for node in with_no_edge:
        assert with_zero_weight[node] == pytest.approx(with_no_edge[node])


def test_pagerank_of_an_empty_graph_is_empty():
    assert pagerank({}) == {}


# --- articulation_points --------------------------------------------------------


def test_two_triangles_sharing_one_node_have_that_node_as_cut_vertex():
    adj = {"a": {"b", "c"}, "b": {"c"}, "c": {"d", "e"}, "d": {"e"}}
    assert articulation_points(adj) == {"c"}


def test_a_cycle_has_no_cut_vertex():
    assert articulation_points({"a": {"b"}, "b": {"c"}, "c": {"a"}}) == set()


def test_a_path_has_its_middle_node_as_cut_vertex():
    assert articulation_points({"a": {"b"}, "b": {"c"}}) == {"b"}


def test_a_pendant_leaf_is_never_a_cut_vertex():
    aps = articulation_points({"a": {"b", "c", "d"}, "b": {"c"}})
    assert "d" not in aps
    assert aps == {"a"}


def test_a_self_loop_does_not_make_a_single_neighbour_node_a_cut_vertex():
    assert articulation_points({"a": {"a", "b"}}) == set()


# A self-loop on a, whose only real neighbour is b, beside two triangles sharing m. The only cut
# vertex is m. Before self-loops were excluded, a was reported under some hash seeds (2, 3, 4, 7).
_HASH_SEED_PROGRAM = """
from model_atlas.significance import articulation_points

adj = {
    "a": {"a", "b"},
    "x": {"y", "m"},
    "y": {"m"},
    "m": {"d", "e"},
    "d": {"e"},
}
print(sorted(articulation_points(adj)))
"""


def _articulation_points_under_hash_seed(seed: str) -> str:
    env = {**os.environ, "PYTHONHASHSEED": seed}
    run = subprocess.run(
        [sys.executable, "-c", _HASH_SEED_PROGRAM],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return run.stdout


def test_articulation_points_are_identical_across_hash_seeds_0_and_2():
    expected = "['m']\n"
    assert _articulation_points_under_hash_seed("0") == expected
    assert _articulation_points_under_hash_seed("2") == expected


# --- spread_from_core -----------------------------------------------------------


def test_spread_decays_by_decay_per_hop_along_a_chain():
    activation = spread_from_core({"s": {"a": 1.0}, "a": {"b": 1.0}}, {"s"})
    assert activation == pytest.approx({"s": 1.0, "a": 0.7, "b": 0.49})


def test_a_seed_is_not_lifted_above_one_by_a_cycle_of_heavy_edges():
    activation = spread_from_core({"s": {"t": 2.0}, "t": {"s": 2.0}}, {"s"})
    assert activation["s"] == 1.0
    assert activation["t"] == pytest.approx(0.7)


def test_a_transfer_below_threshold_drops_its_node():
    # w_max is the graph's largest weight (1.0, on the x edge), so a's transfer is
    # 0.7 * 0.2 = 0.14, below the 0.15 threshold.
    activation = spread_from_core({"s": {"a": 0.2, "x": 1.0}}, {"s"})
    assert "a" not in activation
    assert activation["x"] == pytest.approx(0.7)


def test_a_node_beyond_max_depth_is_dropped_and_within_it_is_kept():
    chain = {"s": {"a": 1.0}, "a": {"b": 1.0}, "b": {"c": 1.0}}
    assert "c" not in spread_from_core(chain, {"s"}, max_depth=2)
    assert spread_from_core(chain, {"s"}, max_depth=3)["c"] == pytest.approx(0.7**3)


def test_two_seeds_reaching_a_node_keep_the_larger_activation():
    activation = spread_from_core({"s1": {"m": 1.0}, "s2": {"m": 0.5}}, {"s1", "s2"})
    assert activation == pytest.approx({"s1": 1.0, "s2": 1.0, "m": 0.7})


# --- T-Q2b2: the ModelGraph assembly, the live-core seed, the channels, the depth rule ---


# --- _percentile ----------------------------------------------------------------


def test_percentile_of_an_empty_list_is_zero():
    assert _percentile([], 0.75) == 0.0


def test_percentile_is_nearest_rank_on_a_sorted_list():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert _percentile(vals, 0.5) == 3.0
    assert _percentile(vals, 0.75) == 4.0


def test_percentile_clamps_the_top_index_to_the_last_element():
    assert _percentile([1.0, 2.0, 3.0], 1.0) == 3.0


# --- reach_band_of --------------------------------------------------------------


def test_zero_reach_is_dead_whatever_the_cuts():
    assert reach_band_of(0, 2, 5) == "dead"
    assert reach_band_of(0, 0, 0) == "dead"


def test_reach_is_low_up_to_and_including_the_lower_cut():
    assert reach_band_of(1, 2, 5) == "low"
    assert reach_band_of(2, 2, 5) == "low"


def test_reach_is_mid_up_to_and_including_the_upper_cut():
    assert reach_band_of(3, 2, 5) == "mid"
    assert reach_band_of(5, 2, 5) == "mid"


def test_reach_above_the_upper_cut_is_high():
    assert reach_band_of(6, 2, 5) == "high"


# --- significance_band (the Detective target: str and bool only) ----------------


def test_a_dead_branch_with_nothing_else_stays_dead():
    assert significance_band("dead", False, False, False, False, False) == "dead"


def test_a_warranted_bridge_is_high_directly():
    assert significance_band("low", True, False, False, False, False) == "high"


def test_non_seed_activation_raises_one_band():
    assert significance_band("low", False, False, True, False, False) == "mid"


def test_a_seed_members_own_activation_does_not_raise_its_band():
    assert significance_band("low", False, True, True, False, False) == "low"


def test_pagerank_raises_one_band_only_with_lineage_corroboration():
    assert significance_band("mid", False, False, False, True, True) == "high"
    assert significance_band("mid", False, False, False, True, False) == "mid"


def test_a_publisher_hub_pagerank_without_lineage_does_not_raise():
    assert significance_band("low", False, False, False, True, False) == "low"
    assert significance_band("dead", False, False, False, True, False) == "dead"


def test_a_seed_own_activation_neither_raises_nor_corroborates_pagerank():
    assert significance_band("dead", False, True, True, True, False) == "dead"


def test_a_seed_with_lineage_still_takes_pagerank_corroboration():
    assert significance_band("dead", False, True, True, True, True) == "low"


def test_raises_are_capped_at_high():
    assert significance_band("high", False, False, True, True, True) == "high"
    assert significance_band("mid", False, False, True, True, True) == "high"


def test_an_unknown_reach_label_falls_to_the_dead_floor_instead_of_raising():
    assert significance_band("bogus", False, False, False, False, False) == "dead"
    assert significance_band("bogus", False, False, True, False, False) == "low"


# --- band_of (the shell: ints and floats in, the str/bool decision out) ----------

# Positive cuts throughout: the zero-cut case has its own tests below.
_STATS = GraphStats(kappa_lo=2, kappa_hi=5, activation_top=0.5, pagerank_top=0.1)


def test_band_of_a_dead_branch_under_positive_cuts_stays_dead():
    chan = SignificanceChannels(
        reach=0, lineage_reach=0, activation=0.0, pagerank=0.0, is_bridge=False
    )
    assert band_of(chan, _STATS, is_seed=False) == "dead"


def test_band_of_activation_at_the_cut_raises_a_non_seed_but_not_a_seed():
    chan = SignificanceChannels(
        reach=1, lineage_reach=0, activation=0.5, pagerank=0.0, is_bridge=False
    )
    assert band_of(chan, _STATS, is_seed=False) == "mid"
    assert band_of(chan, _STATS, is_seed=True) == "low"


def test_band_of_pagerank_at_the_cut_raises_only_with_lineage_reach():
    with_lineage = SignificanceChannels(
        reach=3, lineage_reach=1, activation=0.0, pagerank=0.2, is_bridge=False
    )
    without_lineage = SignificanceChannels(
        reach=3, lineage_reach=0, activation=0.0, pagerank=0.2, is_bridge=False
    )
    assert band_of(with_lineage, _STATS, is_seed=False) == "high"
    assert band_of(without_lineage, _STATS, is_seed=False) == "mid"


def test_band_of_high_pagerank_with_no_lineage_and_no_activation_does_not_raise():
    chan = SignificanceChannels(
        reach=0, lineage_reach=0, activation=0.0, pagerank=0.2, is_bridge=False
    )
    assert band_of(chan, _STATS, is_seed=False) == "dead"


def test_band_of_a_zero_value_is_never_high_even_under_a_zero_cut():
    zero_cuts = GraphStats(kappa_lo=0, kappa_hi=0, activation_top=0.0, pagerank_top=0.0)
    chan = SignificanceChannels(
        reach=0, lineage_reach=0, activation=0.0, pagerank=0.0, is_bridge=False
    )
    assert band_of(chan, zero_cuts, is_seed=False) == "dead"


# --- lineage_subgraph -----------------------------------------------------------


def test_lineage_subgraph_keeps_only_model_to_model_edges():
    graph = build_graph(
        lineage=[("A", "B", "fine_tuned_from")],
        authors={"A": "acme", "B": "acme"},
        anchors_by_model={"A": {"x"}},
        idf={"x": 1.0},
    )
    # A's full neighbourhood is {B, org:acme, anchor:x}; only the lineage edge to B survives.
    assert lineage_subgraph(graph) == {"A": {"B"}}


# --- live_core_seed -------------------------------------------------------------


def _seed_fixture() -> ModelGraph:
    return build_graph(
        lineage=[],
        authors={"M1": "big", "M2": "big", "M3": "big", "M4": "small"},
        anchors_by_model={
            "M1": {"a1", "a2", "common"},
            "M2": {"common"},
            "M3": {"common"},
            "M4": {"common"},
        },
        idf={"a1": 1.0, "a2": 1.0, "common": 1.0},
    )


def test_live_core_seed_at_the_default_percentile_takes_only_the_top_degree_node():
    # Degrees: M1=4, org:big=3, M2=M3=M4=2, org:small=1. anchor:common also has degree 4, but
    # anchors are never seeds, so the only seed is M1.
    assert live_core_seed(_seed_fixture()) == {"M1"}


def test_live_core_seed_at_a_lower_percentile_takes_every_node_at_or_above_the_cut():
    # At percentile 0.5 the cut is degree 2: M1, M2, M3, M4 and org:big are seeded. org:small
    # (degree 1) is not, and no anchor node is, including anchor:common at degree 4.
    assert live_core_seed(_seed_fixture(), 0.5) == {"M1", "M2", "M3", "M4", "org:big"}


def test_live_core_seed_of_an_empty_graph_is_empty():
    empty = build_graph(lineage=[], authors={}, anchors_by_model={}, idf={})
    assert live_core_seed(empty) == set()


def test_live_core_seed_never_seeds_an_anchor():
    anchors_only = ModelGraph(
        nodes=frozenset({"anchor:x"}),
        adjacency={},
        node_kind={"anchor:x": "anchor"},
    )
    assert live_core_seed(anchors_only) == set()


# --- measure_significance -------------------------------------------------------


def _chain_under_a_hub() -> ModelGraph:
    # A -> B -> C is a lineage chain, and A, B, C share the publisher "acme". D is blank-authored
    # and has no edges at all.
    return build_graph(
        lineage=[("A", "B", "fine_tuned_from"), ("B", "C", "fine_tuned_from")],
        authors={"A": "acme", "B": "acme", "C": "acme", "D": ""},
        anchors_by_model={},
        idf={},
    )


def test_measure_significance_reads_the_bridge_off_the_lineage_subgraph():
    graph = _chain_under_a_hub()
    # The publisher hub hides B's cut on the full graph: no node of the full graph is a cut vertex.
    assert articulation_points(graph.adjacency) == set()
    channels, _stats, _seed = measure_significance(graph)
    assert channels["B"].is_bridge is True
    assert channels["A"].is_bridge is False
    assert channels["C"].is_bridge is False
    assert channels["D"].is_bridge is False


def test_measure_significance_gives_a_dead_branch_zero_reach():
    channels, _stats, _seed = measure_significance(_chain_under_a_hub())
    assert channels["D"].reach == 0
    assert channels["A"].reach == 3


def test_measure_significance_returns_model_channels_and_the_seed():
    channels, _stats, seed = measure_significance(_chain_under_a_hub())
    assert set(channels) == {"A", "B", "C", "D"}
    assert seed == {"org:acme"}


def test_measure_significance_runs_each_whole_graph_pass_once(monkeypatch):
    # coverage runs twice on purpose: over the full adjacency (reach) and over the undirected
    # lineage graph (lineage_reach). Each other pass runs once. None runs per model.
    calls = {"coverage": 0, "pagerank": 0, "spread_from_core": 0, "articulation_points": 0}

    def counted(name, fn):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return fn(*args, **kwargs)

        return wrapper

    for name in calls:
        monkeypatch.setattr(significance, name, counted(name, getattr(significance, name)))
    measure_significance(_chain_under_a_hub())
    assert calls == {"coverage": 2, "pagerank": 1, "spread_from_core": 1, "articulation_points": 1}


def test_measure_significance_cuts_are_the_measured_percentiles():
    channels, stats, _seed = measure_significance(_chain_under_a_hub())
    # Positive reaches are [3, 3, 3] (A, B, C); D's zero reach is not a positive reach.
    assert stats.kappa_lo == 3
    assert stats.kappa_hi == 3
    # Positive model activations are [0.7, 0.7, 0.7] (A, B, C), so the 75th percentile is 0.7.
    # The seed (org:acme, activation 1.0) is not a model channel and does not enter the cut.
    assert stats.activation_top == pytest.approx(0.7)
    # Positive model PageRanks are ordered C > B > A (D is 0 and excluded), so the 75th
    # percentile is C's value.
    assert channels["C"].pagerank > channels["B"].pagerank > channels["A"].pagerank > 0.0
    assert channels["D"].pagerank == 0.0
    assert stats.pagerank_top == pytest.approx(channels["C"].pagerank)


def test_lineage_reach_reads_lineage_edges_in_both_directions():
    channels, _stats, _seed = measure_significance(_chain_under_a_hub())
    # The lineage component A-B-C is read both ways, so each member reaches the other two. The
    # publisher hub does not count, so A's lineage reach (2) is below its full reach (3).
    assert channels["A"].lineage_reach == 2
    assert channels["B"].lineage_reach == 2
    assert channels["C"].lineage_reach == 2
    assert channels["D"].lineage_reach == 0


def _two_members_and_eight_edgeless_models() -> ModelGraph:
    authors = {"M1": "acme", "M2": "acme", **{f"X{i}": "" for i in range(8)}}
    return build_graph(lineage=[], authors=authors, anchors_by_model={}, idf={})


def test_zero_activation_models_stay_dead_when_most_models_are_unreached():
    channels, stats, seed = measure_significance(_two_members_and_eight_edgeless_models())
    unreached = [n for n, chan in channels.items() if chan.activation == 0.0]
    # Eight of the ten models are unreached. Read over all models, the 75th-percentile activation
    # would be 0.0; read over the positive activations only, it is the members' 0.7.
    assert len(unreached) >= 0.75 * len(channels)
    assert stats.activation_top == pytest.approx(0.7)
    for n in unreached:
        assert channels[n].reach == 0
        assert band_of(channels[n], stats, n in seed) == "dead"


def _cycle_with_sink() -> ModelGraph:
    # A -> B -> C -> D -> A is a lineage cycle, and each of A..D also points at S, a lineage sink.
    # The lineage subgraph is a wheel with no cut vertex, so no node is a bridge.
    return build_graph(
        lineage=[
            ("A", "B", "fine_tuned_from"),
            ("B", "C", "fine_tuned_from"),
            ("C", "D", "fine_tuned_from"),
            ("D", "A", "fine_tuned_from"),
            ("A", "S", "fine_tuned_from"),
            ("B", "S", "fine_tuned_from"),
            ("C", "S", "fine_tuned_from"),
            ("D", "S", "fine_tuned_from"),
        ],
        authors={"A": "", "B": "", "C": "", "D": "", "S": ""},
        anchors_by_model={},
        idf={},
    )


def test_pagerank_raises_a_base_that_only_receives_lineage():
    channels, stats, seed = measure_significance(_cycle_with_sink())
    # S is a base: it has no out-edge and no publisher, so its forward reach is 0. The lineage
    # edges arrive from A..D, so read both ways S's lineage reach is 4, the same as the cycle's.
    assert not channels["A"].is_bridge
    assert channels["S"].reach == 0
    assert channels["S"].lineage_reach == 4
    assert channels["S"].pagerank >= stats.pagerank_top
    # S is raised from dead to low by its lineage corroboration; with lineage_reach 0 it stays dead.
    assert band_of(channels["S"], stats, "S" in seed) == "low"
    assert band_of(replace(channels["S"], lineage_reach=0), stats, "S" in seed) == "dead"
    # A is raised by its own lineage corroboration; with lineage_reach 0 it stays low.
    assert band_of(channels["A"], stats, "A" in seed) == "mid"
    assert band_of(replace(channels["A"], lineage_reach=0), stats, "A" in seed) == "low"


def _anchor_only_triangle() -> ModelGraph:
    # Three models share one anchor and have no publisher and no lineage edge at all.
    return build_graph(
        lineage=[],
        authors={"M1": "", "M2": "", "M3": ""},
        anchors_by_model={"M1": {"X"}, "M2": {"X"}, "M3": {"X"}},
        idf={"X": 1.0},
    )


def test_pagerank_does_not_raise_a_model_with_no_lineage_edge():
    channels, stats, seed = measure_significance(_anchor_only_triangle())
    for n in ("M1", "M2", "M3"):
        # Each has reach 3 and PageRank at or above the cut, but no lineage edge in either
        # direction, so PageRank does not raise it.
        assert channels[n].lineage_reach == 0
        assert channels[n].reach == 3
        assert channels[n].pagerank >= stats.pagerank_top
        assert band_of(channels[n], stats, n in seed) == "low"
    # The same channels with a lineage edge are raised to mid.
    assert band_of(replace(channels["M1"], lineage_reach=1), stats, "M1" in seed) == "mid"
