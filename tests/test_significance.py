"""Hand tests for the pure reachability measures (T-Q2a).

These return int, set, list and bool, so they are pinned by hand tests, not by Detective.
"""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from model_atlas.significance import (
    articulation_points,
    components,
    coverage,
    is_bridge,
    marginal_coverage,
    pagerank,
    reachable,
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
