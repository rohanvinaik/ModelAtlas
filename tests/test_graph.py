"""Tests for the model graph (T-Q1): the pure build_graph core and the load_graph shell."""

from __future__ import annotations

import dataclasses

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas.graph import (
    ANCHOR_BASE,
    LINEAGE_ONEWAY,
    LINEAGE_RECIPROCAL,
    MEMBERSHIP,
    ModelGraph,
    build_graph,
    load_graph,
)


def test_module_constants_hold_the_starting_values():
    assert (LINEAGE_RECIPROCAL, LINEAGE_ONEWAY, MEMBERSHIP, ANCHOR_BASE) == (2.0, 1.0, 1.0, 0.4)


# --- build_graph: lineage -------------------------------------------------------


def test_reciprocal_lineage_pair_is_weight_two_in_both_directions():
    graph = build_graph([("A", "B", "fine_tuned_from"), ("B", "A", "quantized_from")], {}, {}, {})
    assert graph.adjacency["A"] == {"B": 2.0}
    assert graph.adjacency["B"] == {"A": 2.0}


def test_self_lineage_is_dropped_and_makes_no_node():
    graph = build_graph([("A", "A", "fine_tuned_from")], {}, {}, {})
    assert graph.nodes == frozenset()
    assert graph.adjacency == {}


def test_self_lineage_adds_no_self_edge_and_leaves_other_edges_alone():
    graph = build_graph(
        [("A", "A", "fine_tuned_from"), ("A", "B", "merged_from")], {"A": ""}, {}, {}
    )
    assert graph.nodes == frozenset({"A", "B"})
    assert graph.adjacency == {"A": {"B": 1.0}}
    listed = build_graph([("A", "A", "fine_tuned_from")], {"A": ""}, {}, {})
    assert listed.nodes == frozenset({"A"})
    assert listed.neighbors("A") == {}
    named = build_graph([("A", "A", "fine_tuned_from")], {"A": "meta"}, {}, {})
    assert named.neighbors("A") == {"org:meta": 1.0}


def test_one_way_lineage_pair_is_weight_one_and_stored_one_way():
    graph = build_graph([("A", "B", "fine_tuned_from")], {}, {}, {})
    assert graph.adjacency["A"] == {"B": 1.0}
    assert graph.neighbors("B") == {}


def test_repeated_lineage_pairs_are_one_edge_with_one_weight():
    graph = build_graph([("A", "B", "fine_tuned_from"), ("A", "B", "merged_from")], {}, {}, {})
    assert graph.adjacency["A"] == {"B": 1.0}
    graph = build_graph(
        [
            ("A", "B", "fine_tuned_from"),
            ("A", "B", "merged_from"),
            ("B", "A", "quantized_from"),
        ],
        {},
        {},
        {},
    )
    assert graph.adjacency["A"] == {"B": 2.0}
    assert graph.adjacency["B"] == {"A": 2.0}


# --- build_graph: membership ----------------------------------------------------


def test_blank_author_adds_no_org_node_or_edge():
    graph = build_graph([], {"m": ""}, {}, {})
    assert "org" not in graph.node_kind.values()
    assert graph.neighbors("m") == {}


def test_named_author_links_model_and_publisher_both_ways_at_weight_one():
    graph = build_graph([], {"m": "meta"}, {}, {})
    assert graph.adjacency["m"] == {"org:meta": 1.0}
    assert graph.adjacency["org:meta"] == {"m": 1.0}
    assert graph.node_kind["org:meta"] == "org"


def test_blank_author_model_is_a_node_with_no_org():
    graph = build_graph([], {"m": ""}, {}, {})
    assert graph.nodes == frozenset({"m"})
    assert graph.node_kind == {"m": "model"}


def test_whitespace_only_author_is_blank():
    graph = build_graph([], {"m": "  "}, {}, {})
    assert graph.nodes == frozenset({"m"})
    assert graph.neighbors("m") == {}


def test_trailing_space_author_joins_the_same_publisher_node():
    graph = build_graph([], {"m1": "meta", "m2": "meta "}, {}, {})
    assert graph.nodes == frozenset({"m1", "m2", "org:meta"})
    assert graph.adjacency["org:meta"] == {"m1": 1.0, "m2": 1.0}
    assert graph.adjacency["m1"] == {"org:meta": 1.0}
    assert graph.adjacency["m2"] == {"org:meta": 1.0}
    assert graph.node_kind["org:meta"] == "org"


# --- build_graph: anchors -------------------------------------------------------


def test_hub_anchor_is_discounted_and_rare_anchor_reaches_anchor_base():
    graph = build_graph([], {}, {"m": {"transformers", "rare"}}, {"transformers": 0.01, "rare": 9.0})
    assert graph.adjacency["m"]["anchor:transformers"] == 0.4 * 0.01 / 9.0
    assert graph.adjacency["anchor:transformers"]["m"] == 0.4 * 0.01 / 9.0
    assert graph.adjacency["m"]["anchor:rare"] == 0.4
    assert graph.adjacency["anchor:rare"]["m"] == 0.4


def test_zero_idf_max_gives_every_anchor_edge_weight_zero_but_keeps_the_edge():
    assert build_graph([], {}, {"m": {"x"}}, {}).adjacency["m"] == {"anchor:x": 0.0}
    no_spread = build_graph([], {}, {"m": {"x"}}, {"x": 0.0, "y": 0.0})
    assert no_spread.adjacency["m"] == {"anchor:x": 0.0}


def test_shared_anchor_never_creates_a_model_to_model_edge():
    graph = build_graph(
        [("A", "B", "fine_tuned_from")],
        {"A": "o1", "B": "o1", "C": "o2"},
        {"A": {"x"}, "B": {"x"}, "C": {"x"}},
        {"x": 1.0, "z": 3.0},
    )
    model_pairs = [
        (u, v)
        for u, row in graph.adjacency.items()
        for v in row
        if graph.node_kind[u] == "model" and graph.node_kind[v] == "model"
    ]
    assert model_pairs == [("A", "B")]
    assert "C" not in graph.adjacency["A"]
    assert "anchor:z" not in graph.node_kind


# --- build_graph: node kinds, nodes, order, access ------------------------------


def test_node_kind_tags_every_node_and_nodes_are_every_appearing_id():
    graph = build_graph(
        [("A", "B", "fine_tuned_from")],
        {"A": "o1", "B": "o1", "C": "o2"},
        {"A": {"x"}, "B": {"x"}, "C": {"x"}},
        {"x": 1.0, "z": 3.0},
    )
    assert graph.node_kind == {
        "A": "model",
        "B": "model",
        "C": "model",
        "org:o1": "org",
        "org:o2": "org",
        "anchor:x": "anchor",
    }
    appearing = set(graph.adjacency) | {v for row in graph.adjacency.values() for v in row}
    assert graph.nodes == frozenset(appearing)
    assert graph.nodes == frozenset(graph.node_kind)


def test_same_inputs_in_another_order_give_an_equal_graph():
    lineage = [
        ("A", "B", "fine_tuned_from"),
        ("B", "A", "quantized_from"),
        ("C", "A", "merged_from"),
    ]
    authors = {"A": "o1", "B": "", "C": "o2"}
    anchors = {"A": {"x", "y"}, "C": {"y"}}
    idf = {"x": 1.0, "y": 2.0}
    first = build_graph(lineage, authors, anchors, idf)
    second = build_graph(
        list(reversed(lineage)),
        dict(reversed(list(authors.items()))),
        {"C": {"y"}, "A": {"y", "x"}},
        {"y": 2.0, "x": 1.0},
    )
    assert first == second


def test_neighbors_returns_the_adjacency_row_or_an_empty_dict():
    graph = build_graph([("A", "B", "fine_tuned_from")], {}, {}, {})
    assert graph.neighbors("A") == {"B": 1.0}
    assert graph.neighbors("missing") == {}


def test_empty_inputs_give_an_empty_graph():
    assert build_graph([], {}, {}, {}) == ModelGraph(nodes=frozenset(), adjacency={}, node_kind={})


def test_model_graph_is_frozen():
    graph = build_graph([], {}, {}, {})
    with pytest.raises(dataclasses.FrozenInstanceError):
        graph.nodes = frozenset({"x"})  # type: ignore[misc]


# --- load_graph: trusted-only lineage and anchors, on a tiny in-memory DB --------


def test_trusted_lineage_link_is_an_edge_and_untrusted_one_is_not(conn):
    for model_id in ("org/child", "org/parent", "org/legacy-child", "org/legacy-parent"):
        admin.insert_canonical(
            "models",
            {"model_id": model_id, "author": "", "source": "huggingface", "display_name": model_id.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('org/child', 'org/parent', 'fine_tuned_from', 'reader-1')"
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('org/legacy-child', 'org/legacy-parent', 'fine_tuned_from', NULL)"
    )
    graph = load_graph(conn)
    assert graph.adjacency["org/child"] == {"org/parent": 1.0}
    assert graph.neighbors("org/legacy-child") == {}
    assert graph.neighbors("org/legacy-parent") == {}


def test_untrusted_reverse_link_does_not_make_a_trusted_link_reciprocal(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/a", "author": "", "source": "huggingface", "display_name": "a"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "org/b", "author": "", "source": "huggingface", "display_name": "b"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('org/a', 'org/b', 'fine_tuned_from', 'reader-1')"
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('org/b', 'org/a', 'quantized_from', NULL)"
    )
    graph = load_graph(conn)
    assert graph.adjacency["org/a"] == {"org/b": 1.0}
    assert graph.neighbors("org/b") == {}


def test_trusted_anchor_row_is_an_edge_and_untrusted_one_is_not(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    trusted = admin.ensure_anchor(conn, "trusted-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    legacy = admin.ensure_anchor(conn, "legacy-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "org/m", trusted, reader_version="reader-1")
    db.link_anchor(conn, "org/m", legacy)
    graph = load_graph(conn)
    assert "anchor:trusted-anchor" in graph.neighbors("org/m")
    assert "anchor:legacy-anchor" not in graph.neighbors("org/m")


def test_all_legacy_database_has_no_lineage_and_no_anchor_edges(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "meta/base", "author": "meta", "source": "huggingface", "display_name": "base"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "meta/tuned", "author": "meta", "source": "huggingface", "display_name": "tuned"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('meta/tuned', 'meta/base', 'fine_tuned_from', NULL)"
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version) "
        "VALUES ('meta/base', 'meta/tuned', 'merged_from', NULL)"
    )
    legacy = admin.ensure_anchor(conn, "legacy-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "meta/base", legacy)
    db.link_anchor(conn, "meta/tuned", legacy)
    graph = load_graph(conn)
    assert graph.neighbors("meta/base") == {"org:meta": 1.0}
    assert graph.neighbors("meta/tuned") == {"org:meta": 1.0}
    assert "anchor" not in graph.node_kind.values()
    model_pairs = [
        (u, v)
        for u, row in graph.adjacency.items()
        for v in row
        if graph.node_kind[u] == "model" and graph.node_kind[v] == "model"
    ]
    assert model_pairs == []


def test_every_model_in_the_database_is_a_node_even_when_isolated(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/isolated", "author": "", "source": "huggingface", "display_name": "isolated"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    graph = load_graph(conn)
    assert graph.node_kind == {"org/isolated": "model"}
    assert graph.neighbors("org/isolated") == {}


def test_null_author_is_blank_and_adds_no_org_node(conn):
    conn.execute("INSERT INTO models (model_id, author) VALUES ('org/no-author', NULL)")
    graph = load_graph(conn)
    assert "org" not in graph.node_kind.values()
    assert graph.neighbors("org/no-author") == {}


# --- T-Enc2: a superseded lineage link or anchor is not an edge (R36) ---------------------


def test_a_superseded_lineage_link_is_not_an_edge(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/child", "author": "", "source": "huggingface", "display_name": "child"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "org/parent", "author": "", "source": "huggingface", "display_name": "parent"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version, status) "
        "VALUES ('org/child', 'org/parent', 'fine_tuned_from', 'frontmatter:1', 'superseded')"
    )
    assert load_graph(conn).neighbors("org/child") == {}


def test_a_superseded_anchor_link_is_not_an_edge(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    dropped = admin.ensure_anchor(conn, "dropped-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "org/m", dropped, reader_version="frontmatter:1", status="superseded")
    assert "anchor:dropped-anchor" not in load_graph(conn).neighbors("org/m")


# --- R43: an inferred (interpolated) lineage link or anchor is not an edge, even when stamped ---


def test_an_interpolated_lineage_link_is_not_an_edge_and_a_known_one_is(conn):
    for model_id in ("org/child", "org/parent", "org/inferred-child", "org/inferred-parent"):
        admin.insert_canonical(
            "models",
            {"model_id": model_id, "author": "", "source": "huggingface", "display_name": model_id.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version, status) "
        "VALUES ('org/child', 'org/parent', 'fine_tuned_from', 'frontmatter:1', 'known')"
    )
    conn.execute(
        "INSERT INTO model_links (source_id, target_id, relation, reader_version, status) "
        "VALUES ('org/inferred-child', 'org/inferred-parent', 'fine_tuned_from', "
        "'frontmatter:1', 'interpolated')"
    )
    graph = load_graph(conn)
    assert graph.adjacency["org/child"] == {"org/parent": 1.0}
    assert graph.neighbors("org/inferred-child") == {}
    assert graph.neighbors("org/inferred-parent") == {}


def test_an_interpolated_anchor_row_is_not_an_edge_and_a_known_one_is(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "org/m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    known = admin.ensure_anchor(conn, "known-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    inferred = admin.ensure_anchor(conn, "inferred-anchor", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, "org/m", known, reader_version="frontmatter:1", status="known")
    db.link_anchor(conn, "org/m", inferred, reader_version="frontmatter:1", status="interpolated")
    graph = load_graph(conn)
    assert "anchor:known-anchor" in graph.neighbors("org/m")
    assert "anchor:inferred-anchor" not in graph.neighbors("org/m")
