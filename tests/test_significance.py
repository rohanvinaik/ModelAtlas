"""Hand tests for the pure reachability measures (T-Q2a).

These return int, set, list and bool, so they are pinned by hand tests, not by Detective.
"""

from __future__ import annotations

from model_atlas.significance import (
    components,
    coverage,
    is_bridge,
    marginal_coverage,
    reachable,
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
