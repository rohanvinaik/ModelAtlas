"""Data types for the navigational query engine.

Separated from query.py for better cohesion — types/schemas in one module,
query logic in another. Other modules can import these without pulling in
the full query engine and its dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BankConstraint:
    """A constraint on a single semantic bank."""

    bank: str
    direction: int | None = None  # +1 or -1, None = any
    target_position: int | None = None  # specific signed position to be near
    min_signed: int | None = None
    max_signed: int | None = None
    weight: float = 1.0


@dataclass
class ParsedQuery:
    """Structured representation of a parsed natural language query."""

    bank_constraints: list[BankConstraint]
    anchor_targets: list[str]  # desired anchor labels
    seed_model_ids: list[str]  # "models like X" seeds
    direction_vectors: dict[str, int]  # bank -> desired direction (+1/-1)
    raw_tokens: list[str]  # for fuzzy fallback


@dataclass
class SearchResult:
    """A model returned from a navigational search."""

    model_id: str
    score: float
    bank_score: float = 0.0
    anchor_score: float = 0.0
    spread_score: float = 0.0
    fuzzy_score: float = 0.0
    positions: dict[str, dict] = field(default_factory=dict)
    anchor_labels: list[str] = field(default_factory=list)
    vibe_summary: str = ""
    author: str = ""


@dataclass
class ComparisonResult:
    """Result of comparing two or more models."""

    models: list[str]
    shared_anchors: list[str]
    per_model_unique: dict[str, list[str]]
    jaccard_similarity: float
    bank_deltas: dict[str, dict]


@dataclass
class StructuredQuery:
    """Structured input for navigate_models — the calling LLM fills this in."""

    # Per-bank direction: -1 (toward negative), 0 (near zero), +1 (toward positive)
    architecture: int | None = None
    capability: int | None = None
    efficiency: int | None = None
    compatibility: int | None = None
    lineage: int | None = None
    domain: int | None = None
    quality: int | None = None
    training: int | None = None

    # Anchor targeting
    require_anchors: list[str] = field(default_factory=list)
    prefer_anchors: list[str] = field(default_factory=list)
    avoid_anchors: list[str] = field(default_factory=list)

    # Seed model for similarity
    similar_to: str | None = None

    # Context carry-over — anchors the caller has already established as
    # relevant (e.g. from a prior turn or the user's stated situation).
    # Not a hard filter (that's `require_anchors`); a soft bias on
    # `anchor_relevance` so results the calling context already leans
    # toward rank higher without excluding others. Sparse-wiki's `context`
    # arm of ground(mention, context) — the SAME mention resolves
    # differently depending on the surrounding facets.
    context_anchors: list[str] = field(default_factory=list)

    # Vibe targeting (Osgood EPA — Evaluation / Potency / Activity). Each
    # is a target in [-1, +1] or None for "don't care". A candidate's
    # stored `vibe_e/p/a` is compared to the target; distance in the
    # specified axes becomes a soft multiplicative factor. Absent
    # candidate EPA (no vibe_summary or no lexicon hits) is neutral,
    # never a penalty — abstention is honest.
    vibe_e: float | None = None
    vibe_p: float | None = None
    vibe_a: float | None = None

    # Query mode — INERT since the five-factor refactor (T-G3c): accepted
    # for input-contract compatibility but no longer affects scoring (the
    # tuned soft-signal weights it steered were removed).
    mode: str = "auto"

    # Optional per-bank weight overrides. Missing bank → weight 1.0
    # (default), 0 → neutralize, > 1 → amplify. Applied as exponents on
    # each bank's alignment factor so the score stays in the same
    # multiplicative shape; renormalized across active banks so total
    # attention mass is preserved.
    bank_weights: dict[str, float] | None = None

    # {BANK: minimum depth}. The other half of the navigation contract: a bank
    # position is `[SIGN][DEPTH]`, and a direction alone says only which way
    # from the zero state, not how far. `{"EFFICIENCY": 3}` with
    # `efficiency=+1` reads "at least three steps positive" — 30B-class and up
    # rather than anything larger than 7B.
    #
    # This is a FILTER, applied by set intersection during candidate
    # selection, not a scoring term. Depth says which models are admissible;
    # what orders them is the separate scalar (PageRank). Folding depth into
    # the score instead would conflate the ternary navigation with scale,
    # which the two are deliberately kept apart. See docs/navigation.md.
    #
    # Ignored for a bank whose direction is 0 — the zero state has no depth.
    min_depth: dict[str, int] | None = None

    # {BANK: maximum depth}. The ceiling to `min_depth`'s floor. Unlike
    # min_depth this DOES apply at direction 0, where it reads as a band
    # around the zero state: `efficiency=0, max_depth={"EFFICIENCY": 1}` is
    # "the ~7B sweet spot, give or take one class", admitting (0,0), (+1,1)
    # and (-1,1) but not a 400B model that happens to sit at the zero state
    # because nobody recorded its size.
    #
    # Same discipline as min_depth: a filter over the candidate set, never a
    # scoring term.
    max_depth: dict[str, int] | None = None

    # Result control
    limit: int = 20

    def bank_directions(self) -> dict[str, int]:
        """Return {bank_name: direction} for all specified banks."""
        mapping = {
            "ARCHITECTURE": self.architecture,
            "CAPABILITY": self.capability,
            "EFFICIENCY": self.efficiency,
            "COMPATIBILITY": self.compatibility,
            "LINEAGE": self.lineage,
            "DOMAIN": self.domain,
            "QUALITY": self.quality,
            "TRAINING": self.training,
        }
        return {k: v for k, v in mapping.items() if v is not None}


@dataclass
class NavigationResult:
    """A model returned from navigate_models."""

    model_id: str
    score: float
    bank_alignment: float = 0.0
    anchor_relevance: float = 0.0
    seed_similarity: float = 0.0
    surprise: float = 0.0
    """−log P of this model's WARRANTED anchors under the corpus path law (Σ idf over admitted
    anchors) — SIGNIFICANCE_WEIGHTING §1 (T-G1). Its own factor: it RANKS (higher = rarer), separate
    from `anchor_relevance`. 0.0 when the model has no warranted anchors (missing evidence, not a no).
    Stored here; folded into the score as the bounded `surprise_factor` (T-G3c)."""
    coherence: float = 1.0
    """Multiplicative cross-bank coherence factor (T-G3b/R27), bounded to [0.5, 1.5], neutral at 1.0.
    From C's stored per-model coherence reading: a query-relevant ADDITIVE implication lifts it above
    1.0 (coherent disagreement raising the model, R13); a query-relevant overruled/unsettled
    contradiction lowers it; mere disagreement stays neutral. 1.0 until the re-read populates the
    store (dormant). Replaces the old certifier `certification_score` soft tiebreaker."""
    significance: float = 1.0
    """The κ_sem weight of this model (R25, T-G2): its stored significance, reach κ as a float, written by
    the derive pass; 1.0 when none is stored (absent is unknown: the count form). A stored zero (reach 0)
    weighs 0.0 and adds no κ mass. Read by `_anchor_hints` and `_axis_hints`."""
    positions: dict[str, dict] = field(default_factory=dict)
    anchor_labels: list[str] = field(default_factory=list)
    vibe_summary: str = ""
    author: str = ""
    tie_cluster_id: int | None = None
    """When a run of top results falls within `epsilon` (default 0.05) of
    each other on `score`, they form a tie-cluster: the ordering inside
    the cluster is not distinguishable from the constraints alone. Same
    integer means same cluster; `None` means the result is a singleton at
    its score band. Sparse-wiki's abstain-when-too-close discipline
    applied at query time: don't fake ordering the constraints haven't
    earned."""
    discriminating_axis: str | None = None
    """For cluster members, the position bank with the highest cross-cluster
    variance — i.e. the axis a caller could ask about to break the tie.
    `None` on singletons and on clusters whose members share every bank
    (nothing there differentiates them). Bank name, e.g. `COMPATIBILITY`
    when GGUF vs safetensors is what would split the cluster."""


@dataclass
class RefinementOption:
    """One answer to a refinement question, with the query delta it implies.

    The caller does NOT rebuild the query. It picks an option and merges
    `apply` into the arguments it already sent — see `RefinementGuidance.
    merge_rule` for the two-line merge semantics.
    """

    answer: str
    """Plain-language answer, e.g. "smaller" or "yes"."""
    apply: dict = field(default_factory=dict)
    """Query delta. Scalar keys (`efficiency`) replace; list keys
    (`require_anchors`) append to what the caller already sent."""


@dataclass
class AxisHint:
    """One unconstrained bank, and how much constraining it would help."""

    bank: str
    spread: float
    """Population variance of `sign * (1 + depth)` across the results that carry a position on this
    bank. 0.0 = they all sit at the same position, so naming a direction would not narrow anything.
    Kept for display; not the ranking key."""
    kappa_sem: float
    """The information gain of asking this axis question (R25, T-G4): κ_sem = Σ −p·log2 p over the
    two direction buckets the question's options name (ruling A) — negative and positive when the
    window straddles zero, otherwise the zero state and the side the window reaches. Only results
    carrying a position on the bank are counted. The axis questions are ranked by it, and the top
    one competes with the top anchor by κ_sem."""
    range_low: int
    range_high: int
    """Min/max signed position observed in the window, e.g. -2..+3."""
    distinct: int
    """How many distinct signed positions appear. 1 = no choice to make."""
    options: list[RefinementOption] = field(default_factory=list)
    """Ready-to-merge answers, e.g. "smaller" → `{"efficiency": -1}`."""


@dataclass
class AnchorHint:
    """One anchor that splits the returned window rather than covering it."""

    anchor: str
    present_in: int
    out_of: int
    idf: float
    """Reported rarity (−log P) of the anchor. NOT the question-ranking key —
    that is κ_sem, the information gain of asking (T-G2); idf is surfaced only as
    context, and surprise (−log P), not idf, ranks the models (T-G1)."""
    kappa_sem: float
    """The information gain of asking this anchor question (R25, T-G2): the binary entropy of the
    significance-weighted split of the window, H(W_present / W_total), where each result's `significance`
    is its weight. Uniform weights give the count form H(c/n). The anchor questions are ranked by it, and
    `_phrase_question` compares it with the axis κ_sem."""
    options: list[RefinementOption] = field(default_factory=list)
    """Ready-to-merge answers: "yes" → require it, "no" → avoid it."""


@dataclass
class RefinementGuidance:
    """What the caller did NOT specify, and what specifying it would buy.

    The engine is deterministic, so it knows exactly which dimensions its own
    answer is silent on. Rather than present a ranking whose tail is arbitrary,
    `navigate()` reports the axes and anchors that would actually narrow the
    result set — turning one query into an interview. Every field is derived
    from the returned window; nothing here is inferred or guessed.
    """

    unspecified_axes: list[AxisHint] = field(default_factory=list)
    """Banks with no direction in the query, ranked by `kappa_sem` descending (T-G4) —
    the first entry is the question whose answer most collapses the window's uncertainty.
    Banks whose counted results all fall in one named bucket (κ = 0) are omitted: asking
    about them gains nothing."""
    splitting_anchors: list[AnchorHint] = field(default_factory=list)
    """Anchors present on some but not all results, ranked by κ_sem — the
    information gain of the question (how evenly they split the window; T-G2).
    A 50/50 split carries the most information; a 7-of-8 split barely narrows
    anything. idf is reported on each hint but is not the ranking key."""
    ranking_degraded: bool = False
    """True when the query supplied no `prefer_anchors`. Three of the five
    soft signals (PMI-match, rare-boost, superadditive) score identically for
    every candidate that clears the `require` filter, so the ranking collapses
    toward PageRank + absence. The results are still correctly FILTERED; they
    are just not meaningfully ORDERED. Callers should treat the window as a
    set, not a ranking, until they add prefer_anchors."""
    scope_unfiltered: bool = False
    """True when the query supplied no `require_anchors` — the sibling defect
    to `ranking_degraded`, one level earlier. `require_anchors` is the ONLY
    parameter that narrows the candidate set; bank directions, prefer/avoid,
    and `similar_to` all score a set they never shrink. With none supplied,
    every model in the corpus is scored and `limit` truncates the tail, so the
    window is the top slice of an unfiltered corpus rather than the best of a
    considered field. Filtering precedes ordering: fix this before
    `ranking_degraded`, because prefer_anchors cannot order what require
    never narrowed."""
    question_id: str = ""
    """Which skeleton in `QUESTION_TEMPLATES` produced `question` — e.g.
    `unconstrained_axis`. Switch on this rather than parsing the prose; the
    wording may be reworded, the id is the stable contract."""
    question: str = ""
    """One plain-language question naming the highest-value refinement,
    rendered from the `question_id` skeleton with slots filled from the
    window. Empty when nothing would narrow the results further."""
    options: list[RefinementOption] = field(default_factory=list)
    """Answers to `question`, each carrying the query delta it implies. Pick
    one, merge its `apply`, re-call. This is the whole refinement loop."""
    merge_rule: str = (
        "Merge `apply` into the arguments you already sent; do not rebuild the "
        "query. Scalar keys replace; list keys append."
    )
    """Stated in-band so a caller reading only the tool output knows how to
    apply an option without consulting the docs."""
