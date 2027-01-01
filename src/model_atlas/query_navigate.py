"""Extracted from src/model_atlas/query.py."""

from __future__ import annotations

import math as _math
import re as _re
import sqlite3

from . import db
from .aliases import canonicalize_labels
from .config import (
    NAVIGATE_AVOID_DECAY,
    NAVIGATE_MISSING_BANK_PENALTY,
)
from .db_queries import batch_get_metadata_float
from .query_types import (  # noqa: F401 — re-exported for backward compat
    AnchorHint,
    AxisHint,
    BankConstraint,
    ComparisonResult,
    NavigationResult,
    ParsedQuery,
    RefinementGuidance,
    RefinementOption,
    SearchResult,
    StructuredQuery,
)
from .significance import SIGNIFICANCE_KEY, SURPRISE_KEY

# Module-level IDF cache, invalidated by clearing it after index builds.
_idf_cache: dict[str, float] = {}


def _get_idf(conn: sqlite3.Connection) -> dict[str, float]:
    """Return cached IDF dict, computing on first call."""
    global _idf_cache
    if not _idf_cache:
        _idf_cache = db.compute_anchor_idf(conn)
    return _idf_cache


def invalidate_idf_cache() -> None:
    """Clear the IDF cache — call after index builds."""
    global _idf_cache
    _idf_cache = {}


NAVIGATE_OPPOSITION_PENALTY = 0.05
"""Monty Hall sharpening — a model whose position on a bank is DIRECTLY
opposed to the query's stated direction (e.g. model efficiency=+2 vs query
efficiency=-1) is confidently NOT what the user asked for. Old behavior
returned 0.33-0.5 (soft), letting opposed models place in top-N by other
signals. Sharpened: opposition → 0.05, so opposed models effectively drop
out of the top-N unless every other signal saturates. Not literal zero —
they remain visible in longer result sets, and MMR can still redistribute."""


def bank_score_case(has_position: bool, signed_pos: int, query_direction: int) -> str:
    """The bank-alignment case for one queried bank (R26, T-G3a). Pure bool, int, int -> str.

    `signed_pos = sign * depth`. 'absent' — no position row (missing coverage); checked first so an
    absent bank is penalised at every direction, including 0. 'want_zero' — a present position and
    the query wants the zero-state. 'aligned' — the position agrees with the non-zero direction.
    'warranted_zero' — a present position at the zero-state, half-credit against a non-zero
    direction. 'opposed' — the position is on the opposite side."""
    if not has_position:
        return "absent"
    if query_direction == 0:
        return "want_zero"
    if signed_pos * query_direction > 0:
        return "aligned"
    if signed_pos == 0:
        return "warranted_zero"
    return "opposed"


def _bank_score_single(
    has_position: bool, signed_pos: int, query_direction: int, bank_evidenced: bool
) -> float:
    """Score one bank alignment from its case (T-G3a). The absent penalty applies only when the bank
    is evidence-present among the candidates (`bank_evidenced`); absence in a bank no candidate has
    is neutral (1.0), not penalised."""
    case = bank_score_case(has_position, signed_pos, query_direction)
    if case == "absent":
        return NAVIGATE_MISSING_BANK_PENALTY if bank_evidenced else 1.0
    if case == "want_zero":
        return 1.0 / (1.0 + abs(signed_pos))
    if case == "aligned":
        return 1.0
    if case == "warranted_zero":
        return 0.5
    return NAVIGATE_OPPOSITION_PENALTY  # opposed


def _depth_constrained_ids(
    conn: sqlite3.Connection,
    bank: str,
    direction: int,
    min_depth: int,
) -> set[str]:
    """Models at least `min_depth` steps along `direction` on `bank`.

    One leg of the query algebra's set intersection: a bank position is
    `[SIGN][DEPTH]`, so a direction alone says only which way from the zero
    state. This is the "how far" half.
    """
    rows = conn.execute(
        """SELECT model_id FROM model_positions
            WHERE status IS NOT 'superseded' AND bank = ? AND path_sign = ? AND path_depth >= ?""",
        (bank, direction, min_depth),
    ).fetchall()
    return {r["model_id"] for r in rows}


def _depth_bounded_ids(
    conn: sqlite3.Connection,
    bank: str,
    direction: int,
    max_depth: int,
) -> set[str]:
    """Models no further than `max_depth` from the zero state on `bank`.

    At direction 0 this is a BAND around the zero state — either sign, within
    `max_depth` steps — which is the only reading that makes sense there:
    "near the middle" has no side. At ±1 it bounds travel along that side.
    """
    if direction == 0:
        rows = conn.execute(
            "SELECT model_id FROM model_positions WHERE status IS NOT 'superseded' AND bank = ? AND path_depth <= ?",
            (bank, max_depth),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT model_id FROM model_positions
                WHERE status IS NOT 'superseded' AND bank = ? AND path_sign = ? AND path_depth <= ?""",
            (bank, direction, max_depth),
        ).fetchall()
    return {r["model_id"] for r in rows}


def _nav_candidates(
    conn: sqlite3.Connection,
    require_set: set[str],
    directions: dict[str, int] | None = None,
    min_depth: dict[str, int] | None = None,
    max_depth: dict[str, int] | None = None,
) -> list[str] | None:
    """Resolve candidate model IDs by intersecting the query's hard filters.

    Required anchors first, then one set-intersection leg per depth-constrained
    bank — the design's query algebra, where navigation is a filter and the
    ranking that follows is a separate concern.

    Returns None if a required anchor doesn't exist, or if a depth constraint
    admits nothing (→ no results possible, as distinct from "nothing scored
    well").
    """
    if require_set:
        anchor_ids = []
        for label in require_set:
            row = conn.execute(
                "SELECT anchor_id FROM anchors WHERE label = ?", (label,)
            ).fetchone()
            if row:
                anchor_ids.append(row["anchor_id"])
            else:
                return None
        if len(anchor_ids) != len(require_set):
            return None
        placeholders = ",".join("?" for _ in anchor_ids)
        rows = conn.execute(
            f"""SELECT model_id FROM model_anchors
                WHERE status IS NOT 'superseded' AND anchor_id IN ({placeholders})
                GROUP BY model_id
                HAVING COUNT(DISTINCT anchor_id) = ?""",
            [*anchor_ids, len(anchor_ids)],
        ).fetchall()
        base = [r["model_id"] for r in rows] or None
    else:
        rows = conn.execute("SELECT model_id FROM models").fetchall()
        base = [r["model_id"] for r in rows] or None
    if base is None:
        return None

    # Depth legs of the intersection.
    if not min_depth and not max_depth:
        return base
    directions = directions or {}
    admissible = set(base)
    # Floor: a bank at direction 0 is skipped, because the zero state IS
    # depth 0 and "at least N steps from it" is meaningless there.
    for bank, depth in (min_depth or {}).items():
        direction = directions.get(bank)
        if not direction:  # unspecified or 0 — nothing to be N steps along
            continue
        admissible &= _depth_constrained_ids(conn, bank, direction, depth)
        if not admissible:
            return None
    # Ceiling: applies at direction 0 too, as a band around the zero state.
    for bank, depth in (max_depth or {}).items():
        if bank not in directions:
            continue
        admissible &= _depth_bounded_ids(conn, bank, directions[bank], depth)
        if not admissible:
            return None
    # Preserve the base ordering so the candidate list stays deterministic.
    return [m for m in base if m in admissible]


def _nav_bank_alignment(
    positions: dict[str, tuple[int, int]],
    directions: dict[str, int],
    evidenced: set[str],
) -> float:
    """Multiplicative bank alignment score across all queried banks. `evidenced` is the set of
    queried banks some candidate has a position in: absence is penalised only there (T-G3a)."""
    if not directions:
        return 1.0
    result = 1.0
    for bank_name, direction in directions.items():
        has_position = bank_name in positions
        signed_pos = positions[bank_name][0] * positions[bank_name][1] if has_position else 0
        result *= _bank_score_single(has_position, signed_pos, direction, bank_name in evidenced)
    return result


def _nav_anchor_relevance(
    model_anchor_set: set[str],
    prefer_set: set[str],
    avoid_set: set[str],
    idf: dict[str, float],
    prefer_idf_total: float,
    has_constraints: bool,
) -> float:
    """IDF-weighted anchor relevance combining prefer/avoid signals."""
    if not has_constraints:
        return 1.0
    if prefer_set and prefer_idf_total > 0:
        matched = prefer_set & model_anchor_set
        prefer_score = sum(idf.get(a, 0.0) for a in matched) / prefer_idf_total
    else:
        prefer_score = 1.0
    avoided = avoid_set & model_anchor_set
    avoid_penalty = NAVIGATE_AVOID_DECAY ** len(avoided)
    return prefer_score * avoid_penalty



def _nav_seed_similarity(
    model_anchor_set: set[str],
    seed_anchors: set[str],
    idf: dict[str, float],
) -> float:
    """IDF-weighted Jaccard between seed model anchors and candidate."""
    if not seed_anchors:
        return 1.0
    shared = seed_anchors & model_anchor_set
    union = seed_anchors | model_anchor_set
    idf_union = sum(idf.get(a, 0.0) for a in union)
    if not idf_union:
        return 0.0
    return sum(idf.get(a, 0.0) for a in shared) / idf_union


SURPRISE_FACTOR_K = 0.5   # max lift (1 + K); §13-recalibrated on the re-read corpus
SURPRISE_FACTOR_C = 5.0   # half-saturation surprise


def surprise_factor(surprise: float) -> float:
    """The bounded navigate factor from the raw −log P surprise (T-G1/T-G3c). A saturating lift:
    1.0 at surprise 0 (neutral/dormant), rising toward 1+K but never reaching it, so a rare model
    lifts without a probability-near-zero model erasing the other factors. `surprise` is the value
    stored on the NavigationResult by T-G1."""
    if surprise <= 0.0:
        return 1.0
    return 1.0 + SURPRISE_FACTOR_K * surprise / (surprise + SURPRISE_FACTOR_C)


def kappa_sem(present_weight: float, total_weight: float) -> float:
    """The information gain of a binary question over the residual (R25, SIGNIFICANCE_WEIGHTING): the
    binary entropy of the significance-weighted proportion of the residual carrying the anchor,
    `H(p)` with `p = present_weight / total_weight`. Maximal (1 bit) at the balanced split p=0.5, and
    0 for a universal (p=1) or absent (p=0) anchor — no choice, no information. This is what CHOOSES
    the question; surprise (−log P) RANKS the models, a separate quantity (T-G1). v1 callers pass
    uniform weights (counts), so p = c/n; significance-weighting the mass is a refinement."""
    if total_weight <= 0.0:
        return 0.0
    p = present_weight / total_weight
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * _math.log2(p) - (1.0 - p) * _math.log2(1.0 - p)


def kappa_sem_buckets(weights: list[float]) -> float:
    """Information gain of a multi-way split — Σ −p·log2 p over the bucket distribution (R25). The
    binary `kappa_sem(present, total)` is the two-bucket case. Fewer than two non-empty buckets, or
    total ≤ 0, carries no information → 0.0. An axis question passes the two buckets its options
    name (see `_axis_hints`)."""
    total = sum(w for w in weights if w > 0)
    if total <= 0.0:
        return 0.0
    nonempty = [w for w in weights if w > 0]
    if len(nonempty) < 2:
        return 0.0
    gain = 0.0
    for w in nonempty:
        p = w / total
        gain -= p * _math.log2(p)
    return gain


COHERENCE_LIFT_STEP = 0.1
COHERENCE_PENALTY_STEP = 0.1
COHERENCE_FLOOR = 0.5
COHERENCE_CEILING = 1.5


def coherence_contribution(relation: str, query_relevant: bool) -> str:
    """One bank's contribution to the coherence factor (R27). Pure str, bool -> str.
    A query-relevant 'additive' lifts (coherent disagreement raising the model, R13); a query-relevant
    'overruled'/'unsettled' penalises; 'agree', 'none', and anything not query-relevant are neutral."""
    if not query_relevant:
        return "neutral"
    if relation == "additive":
        return "lift"
    if relation in ("overruled", "unsettled"):
        return "penalty"
    return "neutral"


def coherence_factor(relations: dict[str, str], query_banks: set[str]) -> float:
    """The bounded coherence contribution of C2's reading (R27). `relations` is {bank: relation};
    `query_banks` are the banks the query asked about (query-relevant). neutral at 1.0, bounded to
    [COHERENCE_FLOOR, COHERENCE_CEILING]; empty relations → 1.0 (dormant)."""
    n_lift = 0
    n_penalty = 0
    for bank, relation in relations.items():
        c = coherence_contribution(relation, bank in query_banks)
        if c == "lift":
            n_lift += 1
        elif c == "penalty":
            n_penalty += 1
    raw = 1.0 + COHERENCE_LIFT_STEP * n_lift - COHERENCE_PENALTY_STEP * n_penalty
    return max(COHERENCE_FLOOR, min(COHERENCE_CEILING, raw))


def _mark_tie_clusters(
    results: list[NavigationResult],
    epsilon: float = 0.05,
    max_cluster_size: int = 20,
) -> None:
    """Mutate `results` in place: mark contiguous score-runs within `epsilon` as
    tie-clusters, and stamp each cluster member with the discriminating axis.

    Discriminating axis = the position bank with the highest cross-member
    variance in `sign * (1 + depth)`. If a bank splits the cluster (e.g. GGUF
    vs safetensors on COMPATIBILITY), variance is high; if every member shares
    the same sign/depth for that bank, variance is zero. Ties on max variance
    are broken by bank name for determinism. Sparse-wiki's fail-honest
    ordering — the tool cannot invent a tiebreaker the anchors don't already
    encode, so it names the axis that would earn one.

    `max_cluster_size` caps a run because a very long tie-cluster (100
    results all at score 1.0) has no useful "which axis breaks this" answer;
    the top-N is what the caller sees, so only mark within the first N.
    """
    if not results:
        return
    n = len(results)
    cluster_id = 0
    i = 0
    while i < n:
        j = i + 1
        while j < n and j - i < max_cluster_size and results[j - 1].score - results[j].score < epsilon:
            j += 1
        if j - i >= 2:
            axis = _discriminating_axis([results[k].positions for k in range(i, j)])
            for k in range(i, j):
                results[k].tie_cluster_id = cluster_id
                results[k].discriminating_axis = axis
            cluster_id += 1
        i = j


_ALL_BANKS: tuple[str, ...] = (
    "ARCHITECTURE", "CAPABILITY", "EFFICIENCY", "COMPATIBILITY",
    "LINEAGE", "DOMAIN", "QUALITY", "TRAINING",
)

# Plain-language names for the -1 / +1 direction on each bank. These MUST track
# the zero-state semantics documented in the README's dimension table: each
# bank's zero is the default most queries assume, and the two answers are the
# directions away from it.
# The zero state of each bank, in the caller's language — "the thing most
# queries assume by default". Used when the observed window sits wholly on one
# side of zero, where the useful split is "the default" vs "away from it".
_AXIS_ZERO_ANSWERS: dict[str, str] = {
    "ARCHITECTURE": "the usual transformer decoder",
    "CAPABILITY": "a general language model",
    "EFFICIENCY": "the ~7B sweet spot",
    "COMPATIBILITY": "plain PyTorch",
    "LINEAGE": "a base model",
    "DOMAIN": "general knowledge",
    "QUALITY": "established mainstream",
    "TRAINING": "standard supervised fine-tuning",
}

_AXIS_ANSWERS: dict[str, tuple[str, str]] = {
    "ARCHITECTURE": ("conventional (transformer decoder)", "novel (Mamba, MoE)"),
    "CAPABILITY": ("general-purpose", "capability-rich (code, tools, reasoning)"),
    "EFFICIENCY": ("smaller", "larger"),
    "COMPATIBILITY": ("standard PyTorch", "specific runtime (GGUF, MLX)"),
    "LINEAGE": ("base/foundational", "derived (fine-tune, quant)"),
    "DOMAIN": ("general knowledge", "domain-specialized"),
    "QUALITY": ("established/legacy", "trending"),
    "TRAINING": ("simpler (SFT)", "complex (RLHF, DPO)"),
}


def _signed(pos: dict | None) -> float:
    """Signed position as a scalar: sign * (1 + depth). Absent bank → 0.0."""
    if not pos:
        return 0.0
    return float(pos.get("sign", 0)) * (1.0 + float(pos.get("depth", 0)))


def _axis_options(bank: str, lo: int, hi: int) -> list[RefinementOption]:
    """Two answers that actually split the OBSERVED range on this bank.

    Offering a direction no result occupies is worse than saying nothing: the
    caller answers, re-queries, and gets an empty set. So the options are
    derived from the window's own bounds, not from a fixed -1/+1 pair. A
    window sitting entirely at or above zero is split by "at the zero state"
    vs "positive", never by -1.
    """
    low_name, high_name = _AXIS_ANSWERS[bank]
    field = bank.lower()
    if lo < 0 and hi > 0:
        return [
            RefinementOption(low_name, {field: -1}),
            RefinementOption(high_name, {field: +1}),
        ]
    if lo >= 0:
        return [
            RefinementOption(_AXIS_ZERO_ANSWERS[bank], {field: 0}),
            RefinementOption(high_name, {field: +1}),
        ]
    return [
        RefinementOption(low_name, {field: -1}),
        RefinementOption(_AXIS_ZERO_ANSWERS[bank], {field: 0}),
    ]


def _axis_hints(
    results: list[NavigationResult], specified: set[str]
) -> list[AxisHint]:
    """Rank unconstrained banks by the information gain of asking about their direction (R25).

    κ_sem (weighted by each result's significance) over the two direction buckets the bank's question names
    (ruling A), matching
    `_axis_options`: a window straddling zero splits negative from positive; one wholly at or above
    zero splits the zero state from positive; one wholly at or below zero splits negative from the
    zero state. Only results carrying a position on the bank are counted; a result with none is not
    on the axis (ruling 2). A bank with κ = 0 — every counted result in one named bucket, so the
    question gains nothing — is dropped (ruling B). A split that is even across its buckets ranks
    above a lean, even when the lean has the larger variance.
    """
    hints: list[AxisHint] = []
    for bank in _ALL_BANKS:
        if bank in specified:
            continue
        # Present positions only (ruling 2): a result with no position on the bank is not on the axis.
        present = [
            (_signed(r.positions[bank]), r.significance)
            for r in results
            if r.positions.get(bank) is not None
        ]
        if not present:
            continue
        signed_present = [s for s, _ in present]
        # Each bucket carries its results' significance mass (the κ_sem weight, R25); uniform weights give counts.
        neg = sum(w for s, w in present if s < 0)
        zero = sum(w for s, w in present if s == 0)
        pos = sum(w for s, w in present if s > 0)
        lo, hi = int(min(signed_present)), int(max(signed_present))
        # The two buckets the options name (ruling A), matching `_axis_options`:
        if lo < 0 and hi > 0:
            buckets = [neg, pos]
        elif lo >= 0:
            buckets = [zero, pos]
        else:  # hi <= 0
            buckets = [neg, zero]
        ksem = kappa_sem_buckets(buckets)
        if ksem == 0.0:  # ruling B: no information to gain — drop
            continue
        m = sum(signed_present) / len(signed_present)
        var = sum((s - m) ** 2 for s in signed_present) / len(signed_present)  # spread: display only
        hints.append(AxisHint(
            bank=bank,
            spread=var,
            kappa_sem=ksem,
            range_low=lo,
            range_high=hi,
            distinct=len({int(s) for s in signed_present}),
            options=_axis_options(bank, lo, hi),
        ))
    # κ_sem desc (the information gain of the question), then bank name for deterministic ties
    hints.sort(key=lambda h: (-h.kappa_sem, h.bank))
    return hints


def _anchor_hints(
    results: list[NavigationResult],
    idf: dict[str, float],
    already: set[str],
    limit: int = 5,
) -> list[AnchorHint]:
    """Anchors that split the window, ranked by κ_sem — the information gain of
    asking about each (T-G2/R25).

    `kappa_sem = H(W_present / W_total)` is the binary entropy of the split, where each result's
    significance is its weight (uniform weights give `H(c/n)`): maximal at a 50/50 split (most
    information) and 0 when an anchor covers the whole window or none of it (no choice). idf is NO LONGER a ranking factor — it is reported
    on the hint only; surprise (−log P), not idf, ranks the models (T-G1).
    """
    n = len(results)
    if n < 2:
        return []
    total = sum(r.significance for r in results)
    counts: dict[str, int] = {}
    mass: dict[str, float] = {}
    for r in results:
        for a in r.anchor_labels:
            if a not in already:
                counts[a] = counts.get(a, 0) + 1
                mass[a] = mass.get(a, 0.0) + r.significance
    scored: list[tuple[float, AnchorHint]] = []
    for a, c in counts.items():
        if c == n:  # universal — no choice to offer (kappa_sem would be 0 anyway)
            continue
        gain = kappa_sem(mass[a], total)   # the significance-weighted split (uniform weights: c/n)
        if gain <= 0.0:
            continue
        w = idf.get(a, 0.0)   # reported only — NOT in the ranking (idf is surprise's, T-G1)
        scored.append((
            gain,
            AnchorHint(
                anchor=a, present_in=c, out_of=n, idf=round(w, 4), kappa_sem=gain,
                options=[
                    RefinementOption("yes", {"require_anchors": [a]}),
                    RefinementOption("no", {"avoid_anchors": [a]}),
                ],
            ),
        ))
    scored.sort(key=lambda t: (-t[0], t[1].anchor))
    return [h for _, h in scored[:limit]]


# Question skeletons. Declarative data, not code — same discipline as the
# certifier's `Rule.reason_template`. Every gap is a typed slot filled from
# the window; nothing is phrased ad-hoc, so the question set is enumerable and
# a caller can switch on `question_id` instead of parsing prose.
QUESTION_TEMPLATES: dict[str, str] = {
    "unconstrained_query": (
        "Nothing in that query narrows the field, so I scored <scope> and kept "
        "the top <count>. Name one thing a model MUST have and I'll search a "
        "considered field instead of the whole corpus."
    ),
    "ranking_degraded": (
        "All <count> of these match what you asked for, though there's little "
        "to separate them without a sense of what you'd prefer. Name a few "
        "prefer_anchors and I'll put them in a proper order."
    ),
    "unconstrained_axis": (
        "These range from <range_low> to <range_high> on <bank>, which is "
        "rather a wide field. Would you prefer <answer_low>, or <answer_high>?"
    ),
    "splitting_anchor": (
        "<present_in> of the <out_of> carry <anchor>, the rest don't. "
        "Shall I insist on it?"
    ),
}

_SLOT_RE = _re.compile(r"<([a-z_]+)>")


def render_question(template_id: str, slots: dict[str, object]) -> str:
    """Fill a question skeleton's <gaps> from `slots`. Deterministic.

    Raises KeyError naming the slot if the template asks for one the caller
    did not supply — a template gap must never silently render as literal
    `<bank>` text in an MCP payload.
    """
    template = QUESTION_TEMPLATES[template_id]

    def sub(m: "_re.Match[str]") -> str:
        key = m.group(1)
        if key not in slots:
            raise KeyError(f"template '{template_id}' needs slot '{key}'")
        return str(slots[key])

    return _SLOT_RE.sub(sub, template)


def _phrase_question(
    axes: list[AxisHint],
    anchors: list[AnchorHint],
    degraded: bool,
    count: int,
    unfiltered: bool = False,
    corpus_total: int = 0,
) -> tuple[str, str, list[RefinementOption]]:
    """The highest-value refinement as (question_id, question, options).

    Ordering is deliberate, and it follows the pipeline: an unfiltered scope
    is reported first because no amount of ordering repairs a candidate set
    that was never narrowed; then a degraded ranking, because no axis answer
    fixes THAT. Then the discriminating question is the one with the greater
    information gain (R25, T-G4): the top axis (`AxisHint.kappa_sem`, the κ over
    the two buckets its options name) or the top anchor (the binary κ_sem of its
    split), with the axis winning an exact tie.
    Returns ('', '', []) when nothing would help.
    """
    if unfiltered:
        scope = f"all {corpus_total:,} models" if corpus_total else "the entire corpus"
        # Options are the window's own splitting anchors, promoted from a
        # soft `require?` to the answer to "what MUST it have" — so they are
        # guaranteed to name something at least one result actually carries.
        # An anchor universal to the window would narrow nothing and is
        # already dropped by `_anchor_hints`.
        options = [
            RefinementOption(h.anchor, {"require_anchors": [h.anchor]})
            for h in anchors[:3]
        ]
        return (
            "unconstrained_query",
            render_question("unconstrained_query", {"scope": scope, "count": count}),
            options,
        )
    if degraded:
        # The question asks for prefer_anchors, so it must hand back
        # prefer_anchors to answer it with. Returning none made this a dead end
        # for any caller driving the loop mechanically: the documented contract
        # is "merge an option's `apply` and re-call", and there was nothing to
        # merge. Same window-drawn anchors as the unconstrained case, applied
        # as a soft preference rather than a hard filter.
        return (
            "ranking_degraded",
            render_question("ranking_degraded", {"count": count}),
            [
                RefinementOption(h.anchor, {"prefer_anchors": [h.anchor]})
                for h in anchors[:3]
            ],
        )
    best_axis = axes[0] if axes else None
    best_anchor = anchors[0] if anchors else None
    # The greater information gain surfaces; the axis wins an exact tie (T-G4).
    if best_axis is not None and (
        best_anchor is None
        or best_axis.kappa_sem >= best_anchor.kappa_sem
    ):
        a = best_axis
        return (
            "unconstrained_axis",
            render_question("unconstrained_axis", {
                "range_low": f"{a.range_low:+d}",
                "range_high": f"{a.range_high:+d}",
                "bank": a.bank,
                "answer_low": a.options[0].answer,
                "answer_high": a.options[1].answer,
            }),
            a.options,
        )
    if best_anchor is not None:
        h = best_anchor
        return (
            "splitting_anchor",
            render_question("splitting_anchor", {
                "present_in": h.present_in,
                "out_of": h.out_of,
                "anchor": h.anchor,
            }),
            h.options,
        )
    return "", "", []


def build_refinement_guidance(
    results: list[NavigationResult],
    query: StructuredQuery,
    idf: dict[str, float],
    corpus_total: int = 0,
) -> RefinementGuidance:
    """Report what the query left unsaid — see `RefinementGuidance`.

    Pure function of the returned window plus the query. Deterministic: the
    same window and query always produce the same guidance. `corpus_total`
    only sharpens the prose of the `unconstrained_query` question ("all
    50,906 models" vs "the entire corpus"); it never changes which question
    is asked, so callers that cannot cheaply supply it may omit it.
    """
    if not results:
        return RefinementGuidance()
    specified = set(query.bank_directions().keys())
    already = set(query.require_anchors) | set(query.prefer_anchors) | set(query.avoid_anchors)
    axes = _axis_hints(results, specified)
    anchors = _anchor_hints(results, idf, already)
    degraded = not query.prefer_anchors
    # `require_anchors` is the only parameter `_nav_candidates` filters on —
    # everything else scores a set it never shrinks. So its absence, and
    # nothing else, means "the candidate set was the whole corpus".
    unfiltered = not query.require_anchors
    question_id, question, options = _phrase_question(
        axes, anchors, degraded, len(results), unfiltered, corpus_total
    )
    return RefinementGuidance(
        unspecified_axes=axes,
        splitting_anchors=anchors,
        ranking_degraded=degraded,
        scope_unfiltered=unfiltered,
        question_id=question_id,
        question=question,
        options=options,
    )


def _discriminating_axis(positions_list: list[dict[str, dict]]) -> str | None:
    """Bank with highest variance in `sign * (1 + depth)` across members.

    None when no bank varies (every member positions identically — a real
    "we cannot break this" answer). A bank missing on a member counts as
    (0, 0) — an absence IS variance from a present position; without that,
    "some members have COMPATIBILITY, some don't" would silently score zero
    and get missed as a discriminator.
    """
    all_banks: set[str] = set()
    for p in positions_list:
        all_banks.update(p.keys())
    best_bank: str | None = None
    best_var = 0.0
    for bank in sorted(all_banks):  # sorted → deterministic tie-break
        vals = []
        for p in positions_list:
            pos = p.get(bank)
            if pos is None:
                vals.append(0.0)
            else:
                sign = pos.get("sign", 0)
                depth = pos.get("depth", 0)
                vals.append(float(sign) * (1.0 + float(depth)))
        # Variance without stdlib: (mean of squares) - (mean)^2
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        if var > best_var:
            best_var = var
            best_bank = bank
    return best_bank


def _anchor_counts_over(
    conn: sqlite3.Connection, candidate_ids: list[str]
) -> dict[str, int]:
    """`{anchor_label: how many of `candidate_ids` carry it}`.

    Chunked under SQLite's bind-parameter cap. `db.chunked` yields disjoint
    slices, and a model contributes to exactly one of them, so summing the
    per-chunk `COUNT(DISTINCT model_id)` reproduces the single-query total
    exactly — no double-counting to correct for.
    """
    counts: dict[str, int] = {}
    for chunk in db.chunked(candidate_ids):
        ph = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"""SELECT a.label, COUNT(DISTINCT ma.model_id) as n
                  FROM anchors a JOIN model_anchors ma ON a.anchor_id = ma.anchor_id
                 WHERE ma.status IS NOT 'superseded' AND ma.model_id IN ({ph})
                 GROUP BY a.anchor_id""",
            chunk,
        ).fetchall()
        for r in rows:
            counts[r["label"]] = counts.get(r["label"], 0) + int(r["n"])
    return counts


def _apply_bank_weights(
    directions: dict[str, int],
    bank_weights: dict[str, float] | None,
) -> dict[str, float]:
    """Return per-bank exponents to apply to `_bank_score_single` results.

    Missing bank in `bank_weights` → 1.0 (default). Zero weight → 0 (bank
    neutralized, its contribution becomes `x^0 = 1`, i.e. no effect on
    the score). Renormalized across the ACTIVE (non-zero) banks so that
    the total attention-mass equals N_active — a bank explicitly weighted
    2× takes proportional mass from the others, preserving the overall
    scale of bank_alignment. Missing bank_weights arg (None) → all 1.0
    (current behavior, no change)."""
    if not bank_weights or not directions:
        return {bank: 1.0 for bank in directions}
    raw = {bank: max(0.0, float(bank_weights.get(bank, 1.0))) for bank in directions}
    active_mass = sum(w for w in raw.values() if w > 0)
    active_count = sum(1 for w in raw.values() if w > 0)
    if active_mass <= 0 or active_count == 0:
        return {bank: 1.0 for bank in directions}
    scale = active_count / active_mass
    return {bank: (w * scale if w > 0 else 0.0) for bank, w in raw.items()}


def _nav_bank_alignment_weighted(
    positions: dict[str, tuple[int, int]],
    directions: dict[str, int],
    bank_weights: dict[str, float],
    evidenced: set[str],
) -> float:
    """Bank alignment product with per-bank exponent weights. Bank with
    weight 0 becomes `x^0 = 1` (neutralized, no contribution). `evidenced` is the set of
    queried banks some candidate has a position in: absence is penalised only there (T-G3a)."""
    if not directions:
        return 1.0
    result = 1.0
    for bank_name, direction in directions.items():
        has_position = bank_name in positions
        signed_pos = positions[bank_name][0] * positions[bank_name][1] if has_position else 0
        base = _bank_score_single(has_position, signed_pos, direction, bank_name in evidenced)
        w = bank_weights.get(bank_name, 1.0)
        if w > 0:
            result *= base ** w
        # w == 0 → factor becomes 1.0 (bank neutralized)
    return result


def _canonical(conn: sqlite3.Connection, mentions: list[str]) -> list[str]:
    """Anchor mentions mapped through the alias table, unknowns left as-is.

    Tolerates a DB predating the alias tables: `init_db` creates them now, but
    a corpus snapshot restored from before that still queries fine, just
    without aliases.
    """
    if not mentions:
        return []
    try:
        labels, _ = canonicalize_labels(conn, mentions)
    except sqlite3.OperationalError:  # no anchor_aliases table
        return list(mentions)
    return labels


def navigate(
    conn: sqlite3.Connection,
    query: StructuredQuery,
) -> list[NavigationResult]:
    """Structured navigational search — the primary recommendation engine.

    Five factors, multiplicative (R28):
        final_score = bank_alignment * anchor_relevance * seed_similarity
                      * coherence * surprise_factor(surprise)

    `coherence` is the bounded contribution of the stored coherence reading (T-G3b/R27): a
    query-relevant additive relation lifts it, a query-relevant overruled or unsettled relation
    lowers it, and it is neutral (1.0) while no reading is stored.

    `surprise_factor` is the bounded lift of the model's stored surprise (T-G1/T-G3c): neutral at
    1.0 for surprise 0, so it is dormant on the legacy corpus.

    Uses batch SQL instead of N+1 per-model lookups.
    """
    idf = _get_idf(conn)
    directions = query.bank_directions()
    # Anchor mentions are canonicalized through the alias table before
    # anything reads them, so `gguf` finds `GGUF-available`. An unresolvable
    # mention passes through unchanged and still matches nothing — this can
    # only add matches, never drop a constraint. See `aliases.canonicalize_labels`.
    require_set = set(_canonical(conn, query.require_anchors))
    prefer_set = set(_canonical(conn, query.prefer_anchors))
    avoid_set = set(_canonical(conn, query.avoid_anchors))
    has_anchor_constraints = bool(require_set or prefer_set or avoid_set)
    prefer_idf_total = sum(idf.get(a, 0.0) for a in prefer_set) if prefer_set else 0.0

    # Step 1: Determine candidate set
    candidate_ids = _nav_candidates(
        conn, require_set, directions, query.min_depth, query.max_depth
    )
    if not candidate_ids:
        return []

    # Step 2: Batch-fetch positions, anchors, authors
    all_positions = db.batch_get_positions(conn, candidate_ids)
    # T-G3a: the evidence-present banks — the queried banks some candidate has a position in.
    # Absence is penalised only there; a bank no candidate has is neutral, not penalised.
    evidenced = {
        bank
        for mid in candidate_ids
        for bank in all_positions.get(mid, {})
        if bank in directions
    }
    all_anchors = db.batch_get_anchor_sets(conn, candidate_ids)
    stored_surprise = batch_get_metadata_float(conn, SURPRISE_KEY, candidate_ids)
    stored_significance = batch_get_metadata_float(conn, SIGNIFICANCE_KEY, candidate_ids)
    coherence_relations = db.fetch_coherence_relations(conn, candidate_ids)
    query_banks = set(directions)
    seed_anchors = (
        db.get_anchor_set(conn, query.similar_to) if query.similar_to else set()
    )

    authors: dict[str, str] = {}
    for chunk in db.chunked(candidate_ids):
        ph = ",".join("?" for _ in chunk)
        for r in conn.execute(
            f"SELECT model_id, author FROM models WHERE model_id IN ({ph})",
            chunk,
        ).fetchall():
            authors[r["model_id"]] = r["author"] or ""

    bank_exp = _apply_bank_weights(directions, query.bank_weights)

    # Step 3: Score each candidate
    results: list[NavigationResult] = []
    for mid in candidate_ids:
        positions = all_positions.get(mid, {})
        model_anchor_set = all_anchors.get(mid, set())

        # ── Bank alignment with per-bank weight exponents (bank_weights) ──
        bank_alignment = _nav_bank_alignment_weighted(positions, directions, bank_exp, evidenced)
        anchor_relevance = _nav_anchor_relevance(
            model_anchor_set, prefer_set, avoid_set, idf, prefer_idf_total, has_anchor_constraints,
        )
        seed_similarity = _nav_seed_similarity(model_anchor_set, seed_anchors, idf)
        coherence = coherence_factor(coherence_relations.get(mid, {}), query_banks)
        result_surprise = stored_surprise.get(mid, 0.0)
        result_significance = stored_significance.get(mid, 1.0)

        final_score = (
            bank_alignment
            * anchor_relevance
            * seed_similarity
            * coherence
            * surprise_factor(result_surprise)
        )

        pos_out = {
            bank_name: {"sign": sign, "depth": depth}
            for bank_name, (sign, depth) in positions.items()
        }
        results.append(
            NavigationResult(
                model_id=mid,
                score=final_score,
                bank_alignment=bank_alignment,
                anchor_relevance=anchor_relevance,
                seed_similarity=seed_similarity,
                surprise=result_surprise,
                significance=result_significance,
                coherence=coherence,
                positions=pos_out,
                anchor_labels=sorted(model_anchor_set),
                author=authors.get(mid, ""),
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    top = results[: query.limit]
    # Cluster after the sort so tie_cluster reflects the returned order.
    _mark_tie_clusters(top)
    return top
