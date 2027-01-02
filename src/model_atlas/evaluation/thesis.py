"""Read-only evidence checks on a matched window. None means the corpus supplied no witness."""

from __future__ import annotations

import math
import sqlite3
from collections import defaultdict

from ..db_queries import batch_get_metadata_float, batch_get_warranted_anchor_sets
from ..query_navigate import _get_idf, build_refinement_guidance, kappa_sem, navigate
from ..query_types import NavigationResult, StructuredQuery
from ..significance import SIGNIFICANCE_KEY, SURPRISE_KEY


def _weighted_question(
    results: list[NavigationResult], query: StructuredQuery, idf: dict[str, float]
) -> bool | None:
    """Compare the question's actual options with the information in the available weighted splits."""
    guidance = build_refinement_guidance(results, query, idf)
    mass: dict[str, float] = defaultdict(float)
    total = sum(r.significance for r in results)
    for result in results:
        for anchor in result.anchor_labels:
            if anchor not in query.require_anchors:
                mass[anchor] += result.significance
    gains = {label: kappa_sem(weight, total) for label, weight in mass.items()}
    choices = [(gains[h.anchor], h.options) for h in guidance.splitting_anchors]
    for axis in guidance.unspecified_axes:
        weights = [
            sum(r.significance for r in results if r.positions.get(axis.bank, {}).get("sign") == sign)
            for sign in (-1 if axis.range_low < 0 else 0, 1 if axis.range_high > 0 else 0)
        ]
        choices.append((kappa_sem(weights[0], sum(weights)), axis.options))
    best = max([0.0, *gains.values(), *(gain for gain, _ in choices)])
    if not best:
        return False if guidance.options else None
    return any(math.isclose(gain, best) and options == guidance.options for gain, options in choices)


def thesis_checks(conn: sqlite3.Connection) -> dict[str, bool | None]:
    """Hold the three match factors and coherence constant by requiring and preferring the same shared anchor."""
    checks: dict[str, bool | None] = {
        "stored_surprise_over_popularity": None,
        "significance_weighted_question": None,
        "knowable_evidence": None,
    }
    seed = conn.execute("SELECT model_id FROM model_metadata WHERE key=? LIMIT 1", (SURPRISE_KEY,)).fetchone()
    if seed is None:
        return checks
    idf = _get_idf(conn)
    labels = batch_get_warranted_anchor_sets(conn, [seed[0]]).get(seed[0])
    if not labels:
        checks["knowable_evidence"] = False
        return checks
    common = min(labels, key=lambda label: (idf[label], label))
    query = StructuredQuery(require_anchors=[common], prefer_anchors=[common])
    results = navigate(conn, query)
    ids = [r.model_id for r in results]
    warranted = batch_get_warranted_anchor_sets(conn, ids)
    stored = batch_get_metadata_float(conn, SURPRISE_KEY, ids)
    significance = batch_get_metadata_float(conn, SIGNIFICANCE_KEY, ids)
    downloads = batch_get_metadata_float(conn, "downloads", ids)
    checks["knowable_evidence"] = bool(stored) and all(
        bool(warranted.get(mid)) and math.isclose(value, sum(idf[a] for a in warranted[mid]))
        for mid, value in stored.items()
    )
    # Only score the popularity comparison if the two signals actually disagree.
    ordered = sorted(downloads, key=lambda mid: (downloads[mid], stored.get(mid, 0)))
    if any(
        stored.get(a, 0) > stored.get(b, 0) and downloads[a] < downloads[b]
        for a, b in zip(ordered, ordered[1:])
    ):
        checks["stored_surprise_over_popularity"] = all(
            r.surprise == stored.get(r.model_id, 0) for r in results
        ) and all(
            math.isclose(a.surprise, b.surprise) or (a.surprise > b.surprise and a.score > b.score)
            for a, b in zip(results, results[1:])
        )
    if any(r.significance != significance.get(r.model_id, 1.0) for r in results):
        checks["significance_weighted_question"] = False
    elif len({r.significance for r in results}) > 1:
        checks["significance_weighted_question"] = _weighted_question(results, query, idf)
    return checks
