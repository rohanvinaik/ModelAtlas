"""The model graph that the significance measures run over (T-Q1).

Three node kinds, each identified by a prefixed string so the kinds cannot collide:
a model node is the ``model_id`` as-is, a publisher node is ``org:<author>``, and an
anchor node is ``anchor:<label>``.

Shared attributes connect models only through their anchor nodes (model -> anchor ->
model). No model-to-model pair is built for a shared anchor, so the edge count grows
with the ``model_anchors`` rows, not with the square of the models. The only
model-to-model edges are lineage links.

``build_graph`` is the pure core. ``load_graph`` is the thin database shell; it feeds
the core only the lineage and anchor rows that pass ``is_trusted`` (T-A3).
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from .db_queries import compute_anchor_idf, is_trusted

# Starting values. They are recalibrated on the model graph, never taken as given.
LINEAGE_RECIPROCAL = 2.0
LINEAGE_ONEWAY = 1.0
MEMBERSHIP = 1.0
ANCHOR_BASE = 0.4


@dataclass(frozen=True)
class ModelGraph:
    """Directed adjacency over model, publisher and anchor nodes.

    An undirected edge is stored in both directions. ``node_kind`` maps each node to
    ``"model"``, ``"org"`` or ``"anchor"``.
    """

    nodes: frozenset[str]
    adjacency: dict[str, dict[str, float]]
    node_kind: dict[str, str]

    def neighbors(self, node: str) -> dict[str, float]:
        return self.adjacency.get(node, {})


def build_graph(
    lineage: list[tuple[str, str, str]],
    authors: dict[str, str],
    anchors_by_model: dict[str, set[str]],
    idf: dict[str, float],
) -> ModelGraph:
    """Build the model graph from its inputs. Pure: no database, no I/O.

    Every model in ``authors`` is a node, with or without edges.
    """
    adjacency: dict[str, dict[str, float]] = {}
    node_kind: dict[str, str] = {}

    # Lineage: a directed edge source -> target, weighted by whether the reciprocal
    # ordered pair appears anywhere in the lineage. A self-link is a data error and is
    # dropped: it makes no edge and no node. Repeated pairs write the same weight to the
    # same slot, so they stay one edge.
    links = [(source, target) for source, target, _relation in lineage if source != target]
    ordered_pairs = set(links)
    for source, target in links:
        reciprocal = (target, source) in ordered_pairs
        weight = LINEAGE_RECIPROCAL if reciprocal else LINEAGE_ONEWAY
        adjacency.setdefault(source, {})[target] = weight
        node_kind[source] = "model"
        node_kind[target] = "model"

    # Membership: every model in authors is a node, with or without edges. An undirected
    # edge joins each model to its publisher. The publisher id is built from the stripped
    # author, so surrounding whitespace cannot split one publisher in two. An author that
    # is empty or whitespace-only is blank: it has no publisher, so no org node and no edge.
    for model_id, author in authors.items():
        node_kind[model_id] = "model"
        publisher = author.strip()
        if publisher:
            org = f"org:{publisher}"
            adjacency.setdefault(model_id, {})[org] = MEMBERSHIP
            adjacency.setdefault(org, {})[model_id] = MEMBERSHIP
            node_kind[org] = "org"

    # Anchor: an undirected bipartite edge from each model to each of its anchors,
    # weighted by the hub-discounted idf. Every weight is 0.0 when idf_max is 0.
    idf_max = max(idf.values()) if idf else 0.0
    for model_id, labels in anchors_by_model.items():
        for label in labels:
            anchor = f"anchor:{label}"
            if idf_max == 0:
                weight = 0.0
            else:
                weight = ANCHOR_BASE * idf.get(label, 0.0) / idf_max
            adjacency.setdefault(model_id, {})[anchor] = weight
            adjacency.setdefault(anchor, {})[model_id] = weight
            node_kind[model_id] = "model"
            node_kind[anchor] = "anchor"

    return ModelGraph(
        nodes=frozenset(node_kind),
        adjacency=adjacency,
        node_kind=node_kind,
    )


def load_graph(conn: sqlite3.Connection) -> ModelGraph:
    """Read the model graph from the database.

    Lineage and anchor rows are kept only where ``is_trusted`` holds (T-A3; a superseded row, T-Enc2,
    is not kept). Authors come from ``models`` in full, because that table carries no reader version,
    so every model in the database is a node. The idf is corpus-wide and trust-agnostic by design.
    """
    lineage = [
        (source_id, target_id, relation)
        for source_id, target_id, relation, reader_version, status in conn.execute(
            "SELECT source_id, target_id, relation, reader_version, status FROM model_links "
            "WHERE relation IN ('derived_from', 'fine_tuned_from', 'quantized_from', 'merged_from')"
        )
        if is_trusted(reader_version, status)
    ]
    authors = {
        model_id: author or ""
        for model_id, author in conn.execute("SELECT model_id, author FROM models")
    }
    anchors_by_model: dict[str, set[str]] = {}
    for model_id, label, reader_version, status in conn.execute(
        "SELECT ma.model_id, a.label, ma.reader_version, ma.status "
        "FROM model_anchors ma JOIN anchors a ON ma.anchor_id = a.anchor_id"
    ):
        if is_trusted(reader_version, status):
            anchors_by_model.setdefault(model_id, set()).add(label)
    idf = compute_anchor_idf(conn)
    return build_graph(lineage, authors, anchors_by_model, idf)
