"""QUALITY: the computed bank position — significance depth x dynamism sign (T-Q4, R9/R13/R18).

QUALITY is computed from the significance graph (T-Q2b2) and the dynamism signal (T-Q3), not read
from a card. depth is the significance band; sign is the dynamism signal; they resolve
independently. A model with no basis (not re-read) is absent; a re-read dead branch is low (R9).
Positions are emitted as reconciler items (the card-encode path), never written directly.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any

from .cards.statement import canonical
from .cell import NEG, POS
from .contract import EvidenceType, Provenance
from .db import ZERO_STATES
from .db_queries import is_trusted
from .dynamism import dynamism_of
from .graph import ModelGraph
from .significance import GraphStats, SignificanceChannels, band_of, measure_significance, reach_band_of

QUALITY_READER_VERSION = "compute_quality:1"

_DEPTH = {"low": 1, "mid": 2, "high": 3}
_SIGN = {"trending": 1, "legacy": -1, "unresolved": 0}


def quality_position_codes(significance_band: str, dynamism_sign: str, has_basis: bool) -> str:
    """The QUALITY (depth, sign) as one code, or 'absent'. Pure str, str, bool -> str (R9/R18).

    No basis (not re-read) is 'absent' — the trust fence. With a basis, a dead branch is 'low'
    (R9: a sparse dead-branch model is low quality), low/mid/high keep their band; the sign is the
    dynamism signal, resolving independently (unknown/cold-start -> 'unresolved' even at high depth)."""
    if not has_basis:
        return "absent"
    depth = "low" if significance_band == "dead" else significance_band
    sign = dynamism_sign if dynamism_sign in ("trending", "legacy") else "unresolved"
    return f"{depth}:{sign}"


def quality_depth_layer(reach_band: str, final_band: str, is_bridge: bool) -> str:
    """The depth's standing. Pure str, str, bool -> str (R18).

    'known' when the band is structure-derived — a bridge (a deterministic articulation fact) or the
    reach band itself (a stated connectivity count). 'interpolated' when activation or PageRank RAISED
    the band above reach (resting on the seed heuristic / a centrality estimate — not a stated fact)."""
    if is_bridge or final_band == reach_band:
        return "known"
    return "interpolated"


def _quality_mask(sign_code: str) -> int:
    """trending -> POS, legacy -> NEG, unresolved -> POS|NEG (a residual: the sign poles stay open)."""
    if sign_code == "trending":
        return POS
    if sign_code == "legacy":
        return NEG
    return POS | NEG


def _quality_items(
    model_id: str, depth: str, sign_code: str, layer: str, captured_at: str
) -> list[dict[str, Any]]:
    """The two reconciler items (model_positions + model_position_cells) for one QUALITY position.
    `layer` is the depth's standing (R18); `resolution` tracks the SIGN (unresolved at cold-start).
    The cell warrant carries BOTH provenances — significance (depth) and dynamism (sign)."""
    resolution = "resolved" if sign_code in ("trending", "legacy") else "unresolved"
    warrant = canonical(
        (
            Provenance(EvidenceType.DERIVED, f"significance:{depth}:{layer}", "compute_quality"),
            Provenance(EvidenceType.DERIVED, f"dynamism:{sign_code}", "compute_quality"),
        )
    )
    return [
        {
            "op": "upsert",
            "table": "model_positions",
            "key": {"model_id": model_id, "bank": "QUALITY"},
            "row": {
                "path_sign": _SIGN[sign_code],
                "path_depth": _DEPTH[depth],
                "path_nodes": json.dumps([]),
                "zero_state": ZERO_STATES.get("QUALITY", ""),
                "confidence": 1.0,
                "evidence": f"significance:{depth};dynamism:{sign_code}",
                "status": layer,
                "resolution": resolution,
                "reader_version": QUALITY_READER_VERSION,
            },
            "host": "compute_quality",
            "captured_at": captured_at,
        },
        {
            "op": "upsert",
            "table": "model_position_cells",
            "key": {"model_id": model_id, "bank": "QUALITY", "layer": layer},
            "row": {
                "mask": format(_quality_mask(sign_code), "x"),
                "warrant": warrant,
                "reader_version": QUALITY_READER_VERSION,
            },
            "host": "compute_quality",
            "captured_at": captured_at,
        },
    ]


def _reread_models(conn: sqlite3.Connection) -> set[str]:
    """The models with a basis: at least one trusted position in a reader bank, where trusted is the
    composite gate `is_trusted` (stamped by a reader AND not superseded, R36). QUALITY is excluded:
    compute_quality's own rows are its output, not evidence, so they never confirm the basis they were
    computed from. On the all-legacy corpus this is empty, so QUALITY is absent everywhere until the
    re-read (R15)."""
    rows = conn.execute(
        "SELECT model_id, reader_version, status FROM model_positions WHERE bank != 'QUALITY'"
    ).fetchall()
    return {model_id for model_id, reader_version, status in rows if is_trusted(reader_version, status)}


def quality_items_from_significance(
    channels: dict[str, SignificanceChannels],
    stats: GraphStats,
    seed: set[str],
    conn: sqlite3.Connection,
    captured_at: str = "",
) -> list[dict[str, Any]]:
    """The QUALITY reconciler items for every model with a basis, from one measured significance pass
    (`measure_significance`'s channels, stats and seed); no-basis models are absent. derive runs that pass
    once and shares it with the surprise and significance stores. Dynamism is read per model from its history."""
    has_basis = _reread_models(conn)
    items: list[dict[str, Any]] = []
    for model_id, chan in channels.items():
        final_band = band_of(chan, stats, model_id in seed)
        code = quality_position_codes(final_band, dynamism_of(conn, model_id), model_id in has_basis)
        if code == "absent":
            continue
        depth, sign_code = code.split(":")
        reach_band = reach_band_of(chan.reach, stats.kappa_lo, stats.kappa_hi)
        layer = quality_depth_layer(reach_band, final_band, chan.is_bridge)
        items.extend(_quality_items(model_id, depth, sign_code, layer, captured_at))
    return items


def compute_quality(
    graph: ModelGraph, conn: sqlite3.Connection, captured_at: str = ""
) -> list[dict[str, Any]]:
    """The QUALITY reconciler items for every model with a basis; no-basis models are absent.
    One measure_significance pass over the whole graph; dynamism read per model from its history."""
    channels, stats, seed = measure_significance(graph)
    return quality_items_from_significance(channels, stats, seed, conn, captured_at)
