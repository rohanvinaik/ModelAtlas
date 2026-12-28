"""Dynamism: the QUALITY sign from a model's metric velocity (T-Q3, R9/R13).

The sign is time-series-derived and unresolved until two snapshots exist (cold-start). This module
is pure of graph/encode concerns; it reads the metric history store and decides a sign.
"""

from __future__ import annotations

import sqlite3

from .db import fetch_metric_history


def velocity(history: list[tuple[str, float | None, str]]) -> float | None:
    """Relative change of the latest value vs the mean of the prior snapshots, over one metric's history within one
    window (dynamism_of calls this once per metric; each reading carries its window label).

    A null reading (value None: the record cannot tell) is not a data point, so it is dropped first. None when fewer than
    two non-null readings remain (cold-start) — never a faked 0."""
    values = [v for _, v, _ in history if v is not None]
    if len(values) < 2:
        return None
    prior = values[:-1]
    baseline = sum(prior) / len(prior)
    return (values[-1] - baseline) / (baseline if baseline > 0 else 1.0)


def dynamism_sign(has_history: bool, growing: bool) -> str:
    """The QUALITY sign: 'unresolved' at cold-start; 'trending' if growing; 'legacy' if flat or
    declining (well-connected-but-stale, R9). Pure total over bool -> str (the lead converges it)."""
    if not has_history:
        return "unresolved"
    return "trending" if growing else "legacy"


def dynamism_of(
    conn: sqlite3.Connection, model_id: str, metrics: tuple[str, ...] = ("downloads", "likes")
) -> str:
    """Shell: compute each metric's velocity, combine the resolved ones, and decide the sign.
    Cold-start (no metric has >=2 snapshots) -> 'unresolved'."""
    vels = [velocity(fetch_metric_history(conn, model_id, m)) for m in metrics]
    resolved = [v for v in vels if v is not None]
    if not resolved:
        return dynamism_sign(False, False)
    combined = sum(resolved) / len(resolved)
    return dynamism_sign(True, combined > 0)
