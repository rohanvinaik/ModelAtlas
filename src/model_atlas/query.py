"""Navigational query engine for the semantic network.

Translates natural language queries into bank-position constraints and
anchor-similarity scores. Queries are navigational — exploring semantic
space, not running WHERE clauses.

Supports compound multi-bank queries, gradient proximity scoring,
and spreading activation from seed models.
"""

from __future__ import annotations

import sqlite3

from . import db
from .query_navigate import (  # noqa: F401
    _bank_score_single,
    invalidate_idf_cache,
    navigate,
)
from .query_types import (  # noqa: F401 — re-exported for backward compat
    BankConstraint,
    ComparisonResult,
    NavigationResult,
    ParsedQuery,
    SearchResult,
    StructuredQuery,
)


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    """Jaccard similarity between two sets."""
    if not set_a and not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union else 0.0


def compare(conn: sqlite3.Connection, model_ids: list[str]) -> ComparisonResult:
    """Compare models via anchor set operations and bank position deltas."""
    anchor_sets: dict[str, set[str]] = {}
    position_maps: dict[str, dict] = {}

    for mid in model_ids:
        anchor_sets[mid] = db.get_anchor_set(conn, mid)
        model_data = db.get_model(conn, mid)
        position_maps[mid] = model_data.get("positions", {}) if model_data else {}

    # Shared anchors (intersection of all)
    if anchor_sets:
        shared = set.intersection(*anchor_sets.values()) if anchor_sets else set()
    else:
        shared = set()

    # Per-model unique anchors
    per_model_unique: dict[str, list[str]] = {}
    for mid, anchors in anchor_sets.items():
        per_model_unique[mid] = sorted(anchors - shared)

    # Jaccard similarity (pairwise average)
    jaccard_sum = 0.0
    pair_count = 0
    ids = list(anchor_sets.keys())
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            jaccard_sum += _jaccard(anchor_sets[ids[i]], anchor_sets[ids[j]])
            pair_count += 1
    avg_jaccard = jaccard_sum / pair_count if pair_count else 0.0

    # Bank position deltas
    bank_deltas: dict[str, dict] = {}
    for bank_name in db.BANKS:
        delta: dict[str, int] = {}
        for mid in model_ids:
            pos = position_maps.get(mid, {}).get(bank_name, {})
            delta[mid] = pos.get("sign", 0) * pos.get("depth", 0)
        bank_deltas[bank_name] = delta

    return ComparisonResult(
        models=model_ids,
        shared_anchors=sorted(shared),
        per_model_unique=per_model_unique,
        jaccard_similarity=round(avg_jaccard, 4),
        bank_deltas=bank_deltas,
    )


def lineage(conn: sqlite3.Connection, model_id: str) -> dict:
    """Traverse lineage relationships for a model.

    Results are ordered by signed LINEAGE position:
    the unipolar depth counts disclosed generations.
    """
    model_data = db.get_model(conn, model_id)
    if not model_data:
        return {"model_id": model_id, "error": "not found in network"}

    links = model_data.get("links", {})
    lineage_pos = model_data.get("positions", {}).get("LINEAGE", {})

    derived_from = [
        link
        for link in links.get("outgoing", [])
        if link["relation"] in ("derived_from", "fine_tuned_from", "quantized_from", "merged_from", "variant_of")
    ]
    derivatives = [
        link
        for link in links.get("incoming", [])
        if link["relation"] in ("derived_from", "fine_tuned_from", "quantized_from", "merged_from", "variant_of")
    ]
    family = [
        link
        for link in links.get("outgoing", []) + links.get("incoming", [])
        if link["relation"] == "same_family"
    ]

    # Enrich with LINEAGE positions and sort
    def _get_lineage_signed(mid: str) -> int:
        pos = conn.execute(
            "SELECT path_sign, path_depth FROM model_positions WHERE model_id = ? AND bank = 'LINEAGE' AND status IS NOT 'superseded'",
            (mid,),
        ).fetchone()
        if pos:
            return pos[0] * pos[1]
        return 0

    def _enrich_link(link: dict) -> dict:
        # Determine which ID is the "other" model
        other_id = link.get("target_id") or link.get("source_id", "")
        return {**link, "lineage_signed": _get_lineage_signed(other_id)}

    derived_from = sorted(
        [_enrich_link(lnk) for lnk in derived_from],
        key=lambda x: x["lineage_signed"],
    )
    derivatives = sorted(
        [_enrich_link(lnk) for lnk in derivatives],
        key=lambda x: x["lineage_signed"],
    )
    family = sorted(
        [_enrich_link(lnk) for lnk in family],
        key=lambda x: x["lineage_signed"],
    )

    return {
        "model_id": model_id,
        "lineage_position": lineage_pos,
        "derived_from": derived_from,
        "derivatives": derivatives,
        "family": family,
    }


# ---------------------------------------------------------------------------
# Structured navigation — the calling LLM fills in StructuredQuery,
# ModelAtlas does deterministic math.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# navigate() scoring helpers — extracted to query_navigate.py
# ---------------------------------------------------------------------------
