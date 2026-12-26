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
            WHERE bank = ? AND path_sign = ? AND path_depth >= ?""",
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
            "SELECT model_id FROM model_positions WHERE bank = ? AND path_depth <= ?",
            (bank, max_depth),
        ).fetchall()
    else:
        rows = conn.execute(
            """SELECT model_id FROM model_positions
                WHERE bank = ? AND path_sign = ? AND path_depth <= ?""",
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
                WHERE anchor_id IN ({placeholders})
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



def _nav_context_bias(
    model_anchor_set: set[str],
    context_set: set[str],
    idf: dict[str, float],
) -> float:
    """Multiplicative bias in `[1.0, 1 + max_boost]` from context-anchor intersection.

    The IDF-weighted fraction of `context_set` this model already carries is
    added on top of 1.0 — so a model matching the whole context gets a modest
    boost (up to ~1.5×), while a model matching zero context gets 1.0
    (neutral, not penalised). Absent context is neutral — the field is
    additive information, never a filter. Sparse-wiki's "same mention,
    different context" applied at scoring time: `jordan` next to
    `basketball` biases toward the basketball-player anchor set without
    excluding country / river / professor from the ranking.
    """
    if not context_set:
        return 1.0
    matched = context_set & model_anchor_set
    if not matched:
        return 1.0
    ctx_idf_total = sum(idf.get(a, 0.0) for a in context_set)
    if ctx_idf_total <= 0:
        return 1.0
    matched_idf = sum(idf.get(a, 0.0) for a in matched)
    # Cap the boost at 1.5× — a soft bias, not a hard override; keeps
    # context from steamrolling the rest of the constraint stack when a
    # caller happens to pass a well-covered context set.
    return 1.0 + 0.5 * (matched_idf / ctx_idf_total)



NAVIGATE_PAGERANK_MAX_BOOST = 0.2
"""Cap on the PageRank multiplier. `1 + this` is what a top-PR candidate can
gain over a zero-PR one — kept small so PageRank is a soft prior (a nudge
between two nearly-tied candidates), never enough to invert a bank/anchor
mismatch. 0.2 = up to 1.2×, matching the coherence/context bias scale so no
single soft signal steamrolls the others."""


def _pagerank_fractions(
    pagerank_by_id: dict[str, float], candidate_ids: list[str]
) -> dict[str, float]:
    """Map each candidate's PageRank onto a rank percentile in [0, 1].

    Replaces `pr / max(pr)`, which is the wrong transform for this data.
    PageRank over a lineage graph is power-law: on the v0.4.0 corpus the
    median equals the minimum (most models are dangling nodes at the
    baseline), while the maximum is ~647x the median. Dividing by the maximum
    therefore pinned 96.9% of models below 0.01 — under 0.2% of final score —
    so the one term in the whole product that could ORDER candidates was
    flattened into silence. See `docs/scoring-dynamic-range.md`.

    Percentile is scale-free, so it survives that shape: the spread is uniform
    by construction no matter how skewed the underlying values are.

    Percentile is computed over the CANDIDATE SET, not the corpus, so it reads
    as "among the models that actually qualify, how central is this one" —
    which is the question the ranking is asking. It is `fraction of candidates
    scoring strictly LOWER`, so the large mass sitting at the baseline value
    all lands at 0.0 rather than being spread across the bottom half. Those
    models genuinely carry no centrality signal, and inventing an ordering
    among them is what the old transform effectively did.

    A candidate with no stored PageRank scores 0.0 — absent is not central.
    Deterministic: a pure function of the value multiset.
    """
    scored = [pagerank_by_id.get(mid, 0.0) for mid in candidate_ids]
    distinct = sorted({v for v in scored if v > 0})
    if len(distinct) < 2:
        # Nothing to separate — one value (or none) means no ordering signal.
        return dict.fromkeys(candidate_ids, 0.0)
    # For each distinct value, how many distinct values sit strictly below it,
    # normalised to [0, 1]. Ties collapse to one percentile, as they should.
    span = len(distinct) - 1
    pct_of_value = {v: i / span for i, v in enumerate(distinct)}
    return {
        mid: pct_of_value.get(pagerank_by_id.get(mid, 0.0), 0.0)
        for mid in candidate_ids
    }


NAVIGATE_EPA_HALF_LIFE = 0.6
"""Distance in EPA-space at which similarity drops to 0.5. Chosen so a
candidate 0.6 away on ONE requested axis reads as "notably off" (0.5),
and 1.2 away reads as "clearly wrong" (0.25). Full EPA range on one axis
is 2 (±1), so this puts the 50% mark at ~30% of the range — a
recognizable qualitative gap."""


def _nav_epa_alignment(
    model_epa: tuple[float, float, float] | None,
    target: tuple[float | None, float | None, float | None],
) -> float:
    """Similarity between candidate EPA and target axes. Returns [0, 1].

    Uses per-axis absolute distance with a soft half-life decay. Only the
    axes the caller specified count — an unrestricted axis contributes
    nothing (positive or negative) to the score. Candidate with no stored
    EPA returns 1.0 (neutral) — abstention is symmetric: the tool doesn't
    penalize a model for lacking a vibe_summary any more than it rewards
    a false-neutral (0, 0, 0) reading.
    """
    te, tp, ta = target
    specified = [(t, i) for i, t in enumerate((te, tp, ta)) if t is not None]
    if not specified:
        return 1.0
    if model_epa is None:
        return 1.0  # abstention is symmetric — see docstring
    # Half-life decay: score = 0.5 ** (|dist| / half_life), product across axes
    score = 1.0
    for target_val, axis_idx in specified:
        dist = abs(model_epa[axis_idx] - target_val)
        score *= 0.5 ** (dist / NAVIGATE_EPA_HALF_LIFE)
    return score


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


def surprise(warranted_anchors: set[str], idf: dict[str, float]) -> float:
    """−log P of a model's warranted anchors under the corpus path law (SIGNIFICANCE_WEIGHTING §1).
    `idf(a) = log(N/df) = −log P(a)`, so under anchor-independence the surprise is the sum. Over
    WARRANTED anchors only (T-A3); 0.0 for a model with none (missing evidence is not a 'no')."""
    return float(sum(idf.get(a, 0.0) for a in warranted_anchors))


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

# A bank whose window variance is below this is treated as uniform — naming a
# direction on it would not narrow the result set, so it is not worth asking.
_AXIS_SPREAD_FLOOR = 1e-9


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
    """Rank unconstrained banks by how much they vary across the window.

    High variance ⇒ the window straddles that axis ⇒ the caller naming a
    direction would genuinely split these results. Zero variance ⇒ every
    result agrees ⇒ asking would be noise, so the bank is dropped.
    """
    hints: list[AxisHint] = []
    for bank in _ALL_BANKS:
        if bank in specified:
            continue
        vals = [_signed(r.positions.get(bank)) for r in results]
        if not vals:
            continue
        m = sum(vals) / len(vals)
        var = sum((v - m) ** 2 for v in vals) / len(vals)
        if var <= _AXIS_SPREAD_FLOOR:
            continue
        lo, hi = int(min(vals)), int(max(vals))
        hints.append(AxisHint(
            bank=bank,
            spread=var,
            range_low=lo,
            range_high=hi,
            distinct=len({int(v) for v in vals}),
            options=_axis_options(bank, lo, hi),
        ))
    # spread desc, then bank name for deterministic ties
    hints.sort(key=lambda h: (-h.spread, h.bank))
    return hints


def _anchor_hints(
    results: list[NavigationResult],
    idf: dict[str, float],
    already: set[str],
    limit: int = 5,
) -> list[AnchorHint]:
    """Anchors that split the window, ranked by κ_sem — the information gain of
    asking about each (T-G2/R25).

    `kappa_sem(c, n) = H(c/n)` is the binary entropy of the split: maximal at a
    50/50 split (most information) and 0 when an anchor covers the whole window
    or none of it (no choice). idf is NO LONGER a ranking factor — it is reported
    on the hint only; surprise (−log P), not idf, ranks the models (T-G1).
    """
    n = len(results)
    if n < 2:
        return []
    counts: dict[str, int] = {}
    for r in results:
        for a in r.anchor_labels:
            if a not in already:
                counts[a] = counts.get(a, 0) + 1
    scored: list[tuple[float, AnchorHint]] = []
    for a, c in counts.items():
        if c == n:  # universal — no choice to offer (kappa_sem would be 0 anyway)
            continue
        gain = kappa_sem(float(c), float(n))   # uniform weights: p = c/n, the information gain
        if gain <= 0.0:
            continue
        w = idf.get(a, 0.0)   # reported only — NOT in the ranking (idf is surprise's, T-G1)
        scored.append((
            gain,
            AnchorHint(
                anchor=a, present_in=c, out_of=n, idf=round(w, 4),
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
    fixes THAT; then the widest unconstrained axis; then the sharpest
    splitting anchor. Returns ('', '', []) when nothing would help.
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
    if axes:
        a = axes[0]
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
    if anchors:
        h = anchors[0]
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


# ─────────────────────────────────────────────────────────────────────
# Structural additions — the "big blast" of principled scoring signals
# ─────────────────────────────────────────────────────────────────────

# Bank-family classification (dual where the bank carries both mechanical
# and semantic weight). Used by mechanical_fraction below.
_BANK_MECH_SEM: dict[str, tuple[float, float]] = {
    "EFFICIENCY": (1.0, 0.0),
    "COMPATIBILITY": (1.0, 0.0),
    "LINEAGE": (1.0, 0.0),
    "ARCHITECTURE": (1.0, 1.0),  # both — measured structure + intent
    "CAPABILITY": (0.0, 1.0),
    "DOMAIN": (0.0, 1.0),
    "QUALITY": (0.0, 1.0),
    "TRAINING": (0.0, 1.0),
}

NAVIGATE_STANDARDS_THRESHOLD = 0.40
"""An anchor present in > this fraction of the query's candidate sub-corpus
is a "standard" for that query context — the default state, whose absence
carries information (a specialist is CONSPICUOUSLY missing it)."""

NAVIGATE_SUBMODULAR_DECAY = 0.7
"""Sorted-descending signals combine with each successive one × decay.
The strongest signal counts fully; the second × 0.7; the third × 0.49.
Prevents flat multiplicative compounding when multiple signals point the
same way (submodular / diminishing returns)."""

NAVIGATE_MMR_LAMBDA = 0.7
"""MMR trade-off: higher = relevance-heavy, lower = diversity-heavy."""


def _mechanical_fraction(
    query: "StructuredQuery", idf: dict[str, float], conn: sqlite3.Connection
) -> float:
    """Query's mechanical vs semantic character in [0, 1]. 1.0 = pure
    mechanical (size/format), 0.0 = pure semantic (capability/domain).
    Drives mode='auto' weight selection. Anchor contributions are IDF-
    weighted so a rare semantic anchor pushes semantic-side harder than
    a common one would."""
    mech = sem = 0.0
    for bank in query.bank_directions().keys():
        m, s = _BANK_MECH_SEM.get(bank, (0.5, 0.5))
        mech += m
        sem += s
    for anchor in list(query.require_anchors) + list(query.prefer_anchors):
        row = conn.execute(
            "SELECT bank FROM anchors WHERE label = ?", (anchor,)
        ).fetchone()
        if row:
            m, s = _BANK_MECH_SEM.get(row["bank"], (0.5, 0.5))
            w = idf.get(anchor, 1.0)
            mech += m * w
            sem += s * w
    total = mech + sem
    return mech / total if total > 0 else 0.5


def _mode_weights(mode: str, mech_frac: float) -> dict[str, float]:
    """Weight multipliers for each soft signal, driven by query mode.

    * canonical → PageRank dominates (mechanical/basic query pattern)
    * niche → rare/absence/super dominate (specialist search)
    * balanced → fixed defaults
    * auto → linearly interpolate based on mechanical_fraction

    Return keys: K_PMI, K_RARE, K_ABS, K_SUPER, K_PR, MMR_LAMBDA.
    """
    if mode == "canonical":
        return {"K_PMI": 0.10, "K_RARE": 0.10, "K_ABS": 0.10,
                "K_SUPER": 0.10, "K_PR": 0.30, "MMR_LAMBDA": 0.9}
    if mode == "niche":
        return {"K_PMI": 0.40, "K_RARE": 0.50, "K_ABS": 0.40,
                "K_SUPER": 0.30, "K_PR": 0.05, "MMR_LAMBDA": 0.5}
    if mode == "balanced":
        return {"K_PMI": 0.25, "K_RARE": 0.25, "K_ABS": 0.25,
                "K_SUPER": 0.20, "K_PR": 0.20, "MMR_LAMBDA": 0.7}
    # auto — derive from mechanical fraction
    sem_frac = 1.0 - mech_frac
    return {
        "K_PMI": 0.20 + 0.20 * sem_frac,
        "K_RARE": 0.20 + 0.30 * sem_frac,
        "K_ABS": 0.15 + 0.25 * sem_frac,
        "K_SUPER": 0.15 + 0.15 * sem_frac,
        "K_PR": NAVIGATE_PAGERANK_MAX_BOOST + 0.20 * mech_frac,
        "MMR_LAMBDA": 0.85 - 0.35 * sem_frac,
    }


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
                 WHERE ma.model_id IN ({ph})
                 GROUP BY a.anchor_id""",
            chunk,
        ).fetchall()
        for r in rows:
            counts[r["label"]] = counts.get(r["label"], 0) + int(r["n"])
    return counts


def _pmi_map(
    conn: sqlite3.Connection, candidate_ids: list[str], corpus_total: int
) -> dict[str, float]:
    """`{anchor: PMI(anchor, candidates)}` for anchors positively correlated
    with the query's candidate set relative to the corpus."""
    if not candidate_ids:
        return {}
    cand_counts = _anchor_counts_over(conn, candidate_ids)
    if not cand_counts:
        return {}
    corpus_rows = conn.execute(
        """SELECT a.label, COUNT(DISTINCT ma.model_id) as n
             FROM anchors a JOIN model_anchors ma ON a.anchor_id = ma.anchor_id
             GROUP BY a.anchor_id"""
    ).fetchall()
    corpus = {r["label"]: int(r["n"]) for r in corpus_rows}
    cand_total = len(candidate_ids)
    out: dict[str, float] = {}
    for label, n_c in cand_counts.items():
        n_g = corpus.get(label, 0)
        if n_g == 0:
            continue
        pmi = _math.log((n_c / cand_total) / (n_g / corpus_total))
        if pmi > 0:
            out[label] = pmi
    return out


def _standards_and_probs(
    conn: sqlite3.Connection,
    candidate_ids: list[str],
    exclude: set[str],
    threshold: float = NAVIGATE_STANDARDS_THRESHOLD,
) -> dict[str, float]:
    """Anchors present in > `threshold` of the candidate sub-corpus, excluding
    `exclude` (typically the require_anchors, whose absence is impossible).
    Returned as `{anchor: P(anchor | sub-corpus)}` — the P value drives the
    absence-bonus (-log(P) is the surprise mass of being missing)."""
    if not candidate_ids:
        return {}
    counts = _anchor_counts_over(conn, candidate_ids)
    cand_total = len(candidate_ids)
    return {
        label: n / cand_total
        for label, n in counts.items()
        if label not in exclude and n / cand_total > threshold
    }


def _nav_rare_boost(
    model_anchors: set[str],
    prefer_set: set[str],
    pmi: dict[str, float],
) -> float:
    """IDF-weighted (via PMI proxy) match strength on prefer_anchors.

    Returns fraction in [0, 1]: matched-prefer PMI mass / total-prefer PMI
    mass. A model matching rare high-PMI prefer anchors scores high; matching
    common low-PMI ones scores low. Absent prefer set → 0 (neutral)."""
    if not prefer_set:
        return 0.0
    total_pmi = sum(pmi.get(a, 0.0) for a in prefer_set)
    if total_pmi <= 0:
        return 0.0
    matched_pmi = sum(pmi.get(a, 0.0) for a in (model_anchors & prefer_set))
    return matched_pmi / total_pmi


def _nav_absence_bonus(
    model_anchors: set[str], standards: dict[str, float]
) -> float:
    """Sum of -log(P(s | candidates)) for standards this model is CONSPICUOUSLY
    missing. High when the model diverges from the sub-corpus default state
    (specialist signal). Naturally accumulates for well-characterized
    specialists; sparse-anchor false positives are a known failure mode of
    this signal at the corpus-quality layer, not the scoring layer."""
    return sum(
        -_math.log(p) for s, p in standards.items() if s not in model_anchors
    )


def _submodular_combine(signals: list[float], decay: float = NAVIGATE_SUBMODULAR_DECAY) -> float:
    """Combine soft-signal deltas with diminishing returns.

    Returns `1 + Σ signal_i × decay^rank_i` where rank is descending by
    signal magnitude. The strongest signal counts fully; the second by
    `decay`; the third by `decay^2`. Prevents flat multiplicative
    compounding when multiple signals fire the same way (which double-
    counts what is really one piece of information)."""
    if not signals:
        return 1.0
    sorted_desc = sorted(signals, reverse=True)
    return 1.0 + sum(sig * (decay ** i) for i, sig in enumerate(sorted_desc))


def _mmr_rerank(
    results: list[NavigationResult],
    anchor_sets: dict[str, set[str]],
    lam: float = NAVIGATE_MMR_LAMBDA,
    top_k: int | None = None,
) -> list[NavigationResult]:
    """Maximum Marginal Relevance re-rank. Greedy pick that maximizes
    `lam × relevance - (1-lam) × max_similarity_to_already_selected`.
    Similarity = Jaccard over model anchor sets. Preserves the top-K
    return-count; only reorders within it to reduce near-duplicate stacking
    (e.g. finbert-tone next to finbert-tone-chinese)."""
    if len(results) <= 1:
        return results
    k = min(top_k or len(results), len(results))
    pool = list(results)
    selected: list[NavigationResult] = []
    while pool and len(selected) < k:
        best = None
        best_score = -float("inf")
        for cand in pool:
            rel = cand.score
            if not selected:
                mmr_score = rel
            else:
                cand_anchors = anchor_sets.get(cand.model_id, set())
                max_sim = 0.0
                for s in selected:
                    s_anchors = anchor_sets.get(s.model_id, set())
                    if cand_anchors and s_anchors:
                        sim = len(cand_anchors & s_anchors) / len(cand_anchors | s_anchors)
                        if sim > max_sim:
                            max_sim = sim
                mmr_score = lam * rel - (1 - lam) * max_sim * rel
            if mmr_score > best_score:
                best_score = mmr_score
                best = cand
        if best is None:
            break
        selected.append(best)
        pool.remove(best)
    return selected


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

    Seven factors, multiplicative:
        final_score = bank_alignment * anchor_relevance * seed_similarity
                      * coherence * context_bias * epa_alignment * soft_combined

    `coherence` is the bounded contribution of the stored coherence reading (T-G3b/R27): a
    query-relevant additive relation lifts it, a query-relevant overruled or unsettled relation
    lowers it, and it is neutral (1.0) while no reading is stored.

    `soft_combined` folds the v0.4.1 information-theoretic signals (PageRank,
    PMI match, IDF rarity, absence bonus, superadditive PR x rarity) together
    submodularly, so each signal adds less than the last. These signals reward
    rather than filter, so final_score is NOT bounded at 1.0.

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
    context_set = set(_canonical(conn, query.context_anchors))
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
    warranted_anchors = db.batch_get_warranted_anchor_sets(conn, candidate_ids)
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

    # Batch-fetch pagerank + EPA in the SAME query — one round-trip for every
    # per-model soft signal navigate consumes. Adding another metadata read
    # per key would N+1 the score loop; one IN + WHERE key IN (...) per
    # candidate CHUNK stays independent of how many soft signals we wire in.
    pagerank_by_id: dict[str, float] = {}
    epa_by_id: dict[str, tuple[float, float, float]] = {}
    _epa_tmp: dict[str, dict[str, float]] = {}
    meta_rows = []
    for chunk in db.chunked(candidate_ids):
        ph = ",".join("?" for _ in chunk)
        meta_rows.extend(
            conn.execute(
                f"""SELECT model_id, key, value FROM model_metadata
                    WHERE key IN ('pagerank', 'vibe_e', 'vibe_p', 'vibe_a')
                      AND model_id IN ({ph})""",
                chunk,
            ).fetchall()
        )
    for row in meta_rows:
        try:
            v = float(row["value"])
        except (TypeError, ValueError):
            continue
        key = row["key"]
        mid = row["model_id"]
        if key == "pagerank":
            pagerank_by_id[mid] = v
        elif key in ("vibe_e", "vibe_p", "vibe_a"):
            _epa_tmp.setdefault(mid, {})[key] = v
    for mid, d in _epa_tmp.items():
        if len(d) == 3:  # all-or-nothing, matches vibe_axes.load_epa
            epa_by_id[mid] = (d["vibe_e"], d["vibe_p"], d["vibe_a"])
    pr_frac_by_id = _pagerank_fractions(pagerank_by_id, candidate_ids)

    # Per-query preparation for the new signals (PMI, standards, mode, bank
    # weights). All cheap: one anchor-count query for PMI/standards, pure
    # Python for the rest. Basic queries with no rare anchors / no clear
    # standards / mode='auto' produce empty PMI + empty standards + balanced
    # weights → the new signals reduce to their neutral values (0), and
    # `_submodular_combine([0,0,0,0,0]) == 1.0` — behavior identical to
    # pre-refactor. Structural correctness without changing basic outcomes.
    pmi = _pmi_map(conn, candidate_ids, corpus_total=_corpus_total(conn))
    standards = _standards_and_probs(conn, candidate_ids, exclude=require_set)
    mech_frac = _mechanical_fraction(query, idf, conn)
    mode_w = _mode_weights(query.mode or "auto", mech_frac)
    bank_exp = _apply_bank_weights(directions, query.bank_weights)
    # PMI is scored over PREFER anchors only. Required anchors are a hard
    # filter, so every candidate carries all of them — their PMI mass is
    # identical for the whole candidate set. Including it would not rank
    # anything, but it WOULD win the rank-0 slot in the submodular combine
    # (it is a large constant), demoting the signals that do discriminate to
    # decay^1 and decay^2. Measured: excluding it widens score stdev 1.43x.
    query_anchors_pool = prefer_set
    max_pmi_match = sum(pmi.get(a, 0.0) for a in query_anchors_pool) or 1.0
    max_absence = sum(-_math.log(p) for p in standards.values()) or 1.0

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
        context_bias = _nav_context_bias(model_anchor_set, context_set, idf)
        epa_alignment = _nav_epa_alignment(
            epa_by_id.get(mid), (query.vibe_e, query.vibe_p, query.vibe_a)
        )

        # ── Soft signals combined submodularly (diminishing returns) ──
        pr_frac = pr_frac_by_id.get(mid, 0.0)
        pmi_match = (
            sum(pmi.get(a, 0.0) for a in (model_anchor_set & query_anchors_pool)) / max_pmi_match
        )
        rare_boost = _nav_rare_boost(model_anchor_set, prefer_set, pmi)
        absence = _nav_absence_bonus(model_anchor_set, standards) / max_absence
        super_ = pr_frac * rare_boost  # joint = superadditive when both fire

        soft_signals = [
            mode_w["K_PR"] * pr_frac,
            mode_w["K_PMI"] * pmi_match,
            mode_w["K_RARE"] * rare_boost,
            mode_w["K_ABS"] * absence,
            mode_w["K_SUPER"] * super_,
        ]
        soft_combined = _submodular_combine(soft_signals)
        pagerank_boost_alone = 1.0 + mode_w["K_PR"] * pr_frac  # what PR alone contributed, for surfacing

        final_score = (
            bank_alignment
            * anchor_relevance
            * seed_similarity
            * coherence
            * context_bias
            * epa_alignment
            * soft_combined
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
                surprise=surprise(warranted_anchors.get(mid, set()), idf),
                coherence=coherence,
                pagerank_boost=pagerank_boost_alone,
                soft_combined=soft_combined,
                positions=pos_out,
                anchor_labels=sorted(model_anchor_set),
                author=authors.get(mid, ""),
            )
        )

    results.sort(key=lambda r: r.score, reverse=True)
    top = results[: query.limit]
    # ── MMR diversify within the returned window ──
    anchor_sets_by_id = {r.model_id: set(r.anchor_labels) for r in top}
    top = _mmr_rerank(top, anchor_sets_by_id, lam=mode_w["MMR_LAMBDA"], top_k=len(top))
    # Cluster AFTER MMR so tie_cluster reflects the actual returned order.
    _mark_tie_clusters(top)
    return top


def _corpus_total(conn: sqlite3.Connection) -> int:
    """Total model count for PMI base rate. Cheap indexed COUNT."""
    return int(conn.execute("SELECT COUNT(*) FROM models").fetchone()[0])
