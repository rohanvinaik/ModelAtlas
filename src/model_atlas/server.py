"""ModelAtlas MCP Server.

Navigational search across a semantic network of ML models.
Run with: uv run model-atlas
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Any

from mcp.server.fastmcp import FastMCP

from . import db
from .aliases import canonicalize_labels
from ._formatting import format_live_detail
from . import config
from .query import StructuredQuery, compare, navigate
from .query_navigate import (
    RefinementGuidance,
    _get_idf,
    build_refinement_guidance,
    surprise_factor,
)

logging.basicConfig(level=logging.INFO)

mcp = FastMCP(
    "model-atlas",
    instructions=(
        "ModelAtlas. navigate_models is atlas lookup over the stored network: "
        "bank directions and anchors, returning ranked models and a refine block "
        "that names the next question to ask. "
        "search_models is live-registry discovery: it queries the model registries "
        "directly (huggingface, ollama, or all), and it is distinct from atlas lookup. "
        "hf_get_model_detail returns one model's profile from the network, falling back "
        "to the HF API when the model is not stored. "
        "hf_compare_models compares models by anchor sets and bank positions. "
        "list_model_sources lists the registry sources and whether each is available."
    ),
)


def _ensure_db() -> None:
    """Initialize the database if it doesn't exist.

    A corrupt file here is almost always a failed corpus download rather than
    real corruption: the documented install pipes a URL straight into
    `network.db` with `curl -o`, so an HTTP error page lands at that path and
    SQLite reports only "file is not a database". Say what actually happened.
    """
    try:
        conn = db.get_connection()
    except sqlite3.DatabaseError as exc:
        path = config.NETWORK_DB_PATH
        size = path.stat().st_size if path.exists() else 0
        head = ""
        if 0 < size < 4096:
            try:
                head = path.read_text(errors="replace").strip()[:200]
            except OSError:
                head = ""
        raise RuntimeError(
            f"{path} is not a valid SQLite database ({size} bytes)."
            + (f" It contains: {head!r}." if head else "")
            + " This usually means the corpus download failed and an error page"
            " was saved instead. Delete the file and re-download the network.db"
            " asset from a release that actually has one:"
            " https://github.com/rohanvinaik/ModelAtlas/releases"
        ) from exc
    try:
        db.init_db(conn)
    finally:
        conn.close()


# Initialize on import
_ensure_db()


@mcp.tool()
def navigate_models(
    architecture: int | None = None,
    capability: int | None = None,
    efficiency: int | None = None,
    compatibility: int | None = None,
    lineage: int | None = None,
    domain: int | None = None,
    quality: int | None = None,
    training: int | None = None,
    require_anchors: list[str] | None = None,
    prefer_anchors: list[str] | None = None,
    avoid_anchors: list[str] | None = None,
    context_anchors: list[str] | None = None,
    similar_to: str | None = None,
    mode: str = "auto",
    bank_weights: dict[str, float] | None = None,
    min_depth: dict[str, int] | None = None,
    max_depth: dict[str, int] | None = None,
    limit: int = 20,
) -> str:
    """Navigate the semantic model network with structured scoring.

    The primary recommendation engine. Decompose the user's natural language
    query into these structured parameters — ModelAtlas does deterministic math.

    ── START HERE: NARROW, THEN ORDER ──────────────────────────────────

      `require_anchors` is the ONLY parameter that narrows the candidate set.
      Bank directions, `prefer_anchors`, `avoid_anchors`, and `similar_to`
      all SCORE a set they never shrink. Omit `require_anchors` and every
      model in the corpus is scored, with `limit` lopping off the tail — you
      get the top slice of an unfiltered corpus, not the best of a considered
      field. The response says so: `refine.scope_unfiltered: true`.

      So drive it in that order:

        1. NARROW — one or two `require_anchors` naming what the model must
           have ("code-generation", "GGUF-available"). The vocabulary is
           CLOSED — an anchor that does not exist returns zero results, so do
           not invent labels. If you do not know it, call with no
           `require_anchors` and read the anchors offered by
           `refine.options` and `refine.splitting_anchors`: they are real
           labels drawn from the returned window. The `anchors` list on each
           result is the same vocabulary seen from the other side.
        2. ORDER — `prefer_anchors` for what would be nice. Without them the
           ranking is filtered but not meaningfully sorted
           (`refine.ranking_degraded: true`).
        3. SHAPE — bank directions, `mode`, `bank_weights` to tilt the result.
        4. REFINE — answer `refine.question` and re-call (see below).

      A well-formed query considers hundreds of candidates, not tens of
      thousands. If you find yourself reaching for `limit` to make a broad
      query manageable, add a `require_anchor` instead — `limit` truncates,
      it does not select.

    BANK DIRECTIONS (-1, 0, or +1 for each; omit to express "don't care"):

      architecture:  -1=simpler/older (encoder-only, RNN)
                      0=standard transformer decoder (most models)
                     +1=novel/specialized (Mamba, RWKV, SSM, MoE)

      capability:    -1=narrow/single-task (classifier, embedding-only)
                      0=general language model
                     +1=rich/multi-capability (code, reasoning, tool-calling)

      efficiency:    -1=smaller/lighter (3B, 1B, sub-1B, edge)
                      0=~7B mainstream sweet spot
                     +1=larger/frontier (13B, 30B, 70B+)

      compatibility:  0=standard PyTorch/transformers
                     +1=specific format/hardware (GGUF, MLX, Apple Silicon)

      lineage:       -1=predecessor/earlier in family
                      0=base/foundational model
                     +1=derivative (fine-tune, quantized, community merge)

      domain:         0=general knowledge
                     +1=domain-specialized (code, medical, legal, finance)

      quality:       -1=legacy/declining/abandoned
                      0=established mainstream
                     +1=trending/rising momentum

      training:      -1=simpler methods (LoRA, adapter, distillation)
                      0=standard supervised fine-tuning (SFT)
                     +1=complex alignment (RLHF, DPO, multi-stage)

    ANCHOR TARGETING:
      require_anchors: Model MUST have ALL of these (hard filter).
        Examples: "code-generation", "instruction-following", "Llama-family",
                  "GGUF-available", "consumer-GPU-viable", "tool-calling"
      prefer_anchors: Boost models with these (soft preference, IDF-weighted).
      avoid_anchors: Penalize models with these (each halves the score).
      context_anchors: Anchors the CALLING CONTEXT has already established
        as relevant (e.g. earlier-turn state, the user's stated situation).
        Soft multiplicative bias in [1.0, 1.5]× based on IDF-weighted
        overlap — never a filter. Use for "the same query would resolve
        differently in a different context" cases: passing
        `["Apple-Silicon-native"]` on a Mac user's session biases toward
        MLX/GGUF-Metal without excluding CUDA-only models from the ranking.

    QUERY MODE:
      mode: Accepted for input-contract compatibility, but INERT — it no
        longer affects scoring. The tuned soft-signal weights it steered
        (PageRank / rare-match / absence-bonus) were removed in the
        five-factor refactor (T-G3c); significance now rides the `surprise`
        factor and lights up only once the corpus is re-read.

    DEPTH — HOW FAR, NOT JUST WHICH WAY:
      min_depth: {BANK: minimum steps from the zero state}, e.g.
        {"EFFICIENCY": 3} alongside `efficiency=1`. A bank position is
        [SIGN][DEPTH]; a direction alone says only which way, so
        `efficiency=+1` admits a 13B model and a 400B one equally. Depth is
        the "how far" half.

        This is a FILTER, applied by set intersection when candidates are
        selected — not a scoring term. Depth decides who is admissible;
        what ORDERS the admissible set is the separate scalar signal. Ask
        for the shape you want, then let ranking do its own job.

        Ignored for a bank whose direction is 0 or unset — the zero state
        is depth 0, so "at least N steps from it" means nothing there.

      max_depth: the ceiling to min_depth's floor, e.g.
        {"EFFICIENCY": 1}. Unlike min_depth this DOES apply at direction 0,
        where it reads as a band around the zero state:
        `efficiency=0, max_depth={"EFFICIENCY": 1}` is "the ~7B sweet spot,
        give or take one class" and excludes a 400B model that happens to sit
        at the zero state because nobody recorded its size.

        Rough EFFICIENCY guide: 1 ~ one class out (3B / 13B), 2 ~ two
        (1B / 30B), 3+ ~ the far end (sub-1B / 70B+).

    BANK WEIGHTS:
      bank_weights: Optional per-bank exponent overrides,
        e.g. {"QUALITY": 0.0, "CAPABILITY": 2.0} to neutralize quality-
        tiering and double-weight capability alignment. Missing bank →
        weight 1.0 (default). Zero → the bank contributes nothing to
        alignment (neutralized). > 1 → the bank counts extra.
        Renormalized across active banks so total attention-mass is
        preserved. Feature, not a knob-to-hide: sometimes the caller
        knows better than the defaults.

    SEED SIMILARITY:
      similar_to: A model_id to use as similarity seed (IDF-weighted Jaccard
                  on anchor sets). Example: "meta-llama/Llama-3.1-8B-Instruct"

    SCORING:
      score = bank_alignment * anchor_relevance * seed_similarity * coherence
              * surprise
      Five factors, each neutral at 1.0 and multiplicative, so any zero
      factor kills the result. bank_alignment, anchor_relevance and
      seed_similarity are ≤ 1.0 and filter. coherence (bounded to [0.5, 1.5])
      can lower or lift the score, and surprise (bounded to [1.0, 1.5)) only
      lifts it, so a score can exceed 1.0. surprise is 1.0 for a model with no
      warranted anchors and rises toward 1.5 as its warranted anchors become
      rarer. Every factor is returned in `score_breakdown`.

    THE REFINEMENT LOOP — read this before reporting results to a user:

      Every response carries a `refine` block. The engine is deterministic:
      it knows which dimensions its own answer is silent on, and it will not
      pretend to an ordering it cannot justify. Use it.

        1. Call navigate_models with whatever the user gave you.
        2. Read `refine.question` — one plain question naming the single
           most useful thing still unspecified.
        3. Ask the user that question (or answer it yourself if the earlier
           conversation already settles it).
        4. Merge the chosen option's `apply` dict into the SAME arguments you
           just sent — do NOT rebuild the query from scratch. Scalar keys
           (`efficiency`) replace; list keys (`require_anchors`) append.
        5. Re-call. Repeat until `refine.question` is empty.

      `refine.scope_unfiltered: true` means you passed no `require_anchors`,
      so the candidate set was the whole corpus. This is the sibling of
      `ranking_degraded` one stage earlier, and it is asked FIRST — no
      ordering signal repairs a field that was never narrowed. The options
      on that question are anchors drawn from the window itself, so each one
      names something at least one returned model actually has.

      `refine.ranking_degraded: true` means you passed no `prefer_anchors`.
      The results are correctly FILTERED but not meaningfully ORDERED —
      without prefer_anchors, `anchor_relevance` is neutral for every
      candidate that clears the `require` filter (and on a not-yet-re-read
      corpus `surprise`/`coherence` are neutral too). Treat the window as a
      SET, not a ranking, and do not tell the user result #1 beats #2. Add
      prefer_anchors.

      `tie_cluster_id` on a result means the same thing locally: those
      results are indistinguishable given the constraints, and
      `discriminating_axis` names the bank that would separate them.

    Args:
        architecture: Bank direction for ARCHITECTURE (-1, 0, or +1)
        capability: Bank direction for CAPABILITY (-1, 0, or +1)
        efficiency: Bank direction for EFFICIENCY (-1, 0, or +1)
        compatibility: Bank direction for COMPATIBILITY (-1, 0, or +1)
        lineage: Bank direction for LINEAGE (-1, 0, or +1)
        domain: Bank direction for DOMAIN (-1, 0, or +1)
        quality: Bank direction for QUALITY (-1, 0, or +1)
        training: Bank direction for TRAINING (-1, 0, or +1)
        require_anchors: Anchors the model MUST have (hard filter)
        prefer_anchors: Anchors that boost score (soft, IDF-weighted)
        avoid_anchors: Anchors that penalize score
        context_anchors: Ambient-context anchors. Echoed in the response; they
            no longer bias the score (R28).
        mode: Query mode — "auto" | "canonical" | "niche" | "balanced". Echoed
            in the response; it no longer changes the score (R28).
        bank_weights: Optional {bank: exponent} per-bank weight overrides
        min_depth: Optional {bank: minimum depth} hard filter, e.g.
            {"EFFICIENCY": 3}. Needs that bank's direction set to +1/-1.
        max_depth: Optional {bank: maximum depth} hard filter. Applies at
            direction 0 as a band around the zero state.
        similar_to: Model ID for anchor-similarity seed
        limit: Max results to return (default 20)
    """
    conn = db.get_connection()
    try:
        stats = db.network_stats(conn)
        if stats["total_models"] == 0:
            return json.dumps(
                {
                    "error": "Semantic network is empty.",
                    "network_models": 0,
                }
            )

        sq = StructuredQuery(
            architecture=architecture,
            capability=capability,
            efficiency=efficiency,
            compatibility=compatibility,
            lineage=lineage,
            domain=domain,
            quality=quality,
            training=training,
            require_anchors=require_anchors or [],
            prefer_anchors=prefer_anchors or [],
            avoid_anchors=avoid_anchors or [],
            context_anchors=context_anchors or [],
            similar_to=similar_to,
            mode=mode,
            bank_weights=bank_weights,
            min_depth=min_depth,
            max_depth=max_depth,
            limit=limit,
        )
        results = navigate(conn, sq)

        # Anchor mentions that name nothing in the closed vocabulary. A bad
        # `require_anchors` label makes the result set empty by definition, and
        # returning that silently is indistinguishable from "nothing matches" —
        # the caller retries the same typo forever. Name them instead.
        unknown = _unknown_anchors(
            conn,
            sq.require_anchors + sq.prefer_anchors + sq.avoid_anchors + sq.context_anchors,
        )

        return json.dumps(
            {
                **(
                    {
                        "unknown_anchors": unknown,
                        "unknown_anchors_note": (
                            "These match no anchor or alias. The vocabulary is closed — "
                            "labels cannot be invented. A required anchor that names "
                            "nothing makes the result set empty."
                        ),
                    }
                    if unknown
                    else {}
                ),
                "query": {
                    "banks": sq.bank_directions(),
                    "require_anchors": sq.require_anchors,
                    "prefer_anchors": sq.prefer_anchors,
                    "avoid_anchors": sq.avoid_anchors,
                    "context_anchors": sq.context_anchors,
                    "similar_to": sq.similar_to,
                    "mode": sq.mode,
                    "bank_weights": sq.bank_weights,
                    "min_depth": sq.min_depth,
                    "max_depth": sq.max_depth,
                },
                "network_models": stats["total_models"],
                "result_count": len(results),
                "results": [
                    {
                        "model_id": r.model_id,
                        "author": r.author,
                        "score": round(r.score, 4),
                        "score_breakdown": {
                            "bank_alignment": round(r.bank_alignment, 4),
                            "anchor_relevance": round(r.anchor_relevance, 4),
                            "seed_similarity": round(r.seed_similarity, 4),
                            "coherence": round(r.coherence, 4),
                            "surprise": round(surprise_factor(r.surprise), 4),
                        },
                        "positions": r.positions,
                        "anchors": r.anchor_labels[:15],
                        # Phase 6 tie-cluster surface — omitted when a result is a
                        # singleton at its score band. Same `tie_cluster_id` = same
                        # cluster (the constraints don't distinguish them); the
                        # `discriminating_axis` names the bank a follow-up query
                        # could use to break the tie.
                        **(
                            {
                                "tie_cluster_id": r.tie_cluster_id,
                                "discriminating_axis": r.discriminating_axis,
                            }
                            if r.tie_cluster_id is not None
                            else {}
                        ),
                    }
                    for r in results
                ],
                # The engine is deterministic, so it knows which dimensions its
                # own answer is silent on. Rather than present a tail whose
                # order it cannot justify, it names the refinement that would
                # actually narrow the set. Answer `question` by merging one
                # option's `apply` into the args you already sent, then re-call.
                "refine": _refine_payload(
                    build_refinement_guidance(
                        results, sq, _get_idf(conn), stats["total_models"]
                    )
                ),
            },
            indent=2,
        )
    finally:
        conn.close()


def _unknown_anchors(conn, mentions: list[str]) -> list[str]:
    """Anchor mentions resolving to neither a canonical label nor an alias.

    Deduplicated, order preserved. Empty on a DB predating the alias tables
    rather than raising — a missing table means "cannot tell", not "unknown".
    """
    if not mentions:
        return []
    try:
        _, unresolved = canonicalize_labels(conn, mentions)
    except sqlite3.OperationalError:
        return []
    seen: list[str] = []
    for m in unresolved:
        if m not in seen:
            seen.append(m)
    return seen


def _refine_payload(g: RefinementGuidance) -> dict:
    """Serialize RefinementGuidance for the MCP surface.

    Axes and anchors are truncated to the few that carry real information —
    the whole point is to ask ONE good question, not hand back an eight-bank
    inventory the caller has to triage.
    """
    return {
        "question_id": g.question_id,
        "question": g.question,
        "options": [{"answer": o.answer, "apply": o.apply} for o in g.options],
        "merge_rule": g.merge_rule,
        "scope_unfiltered": g.scope_unfiltered,
        "ranking_degraded": g.ranking_degraded,
        "unspecified_axes": [
            {
                "bank": a.bank,
                "range": f"{a.range_low:+d}..{a.range_high:+d}",
                "kappa_sem": round(a.kappa_sem, 3),
                "spread": round(a.spread, 3),
                "distinct": a.distinct,
                "options": [
                    {"answer": o.answer, "apply": o.apply} for o in a.options
                ],
            }
            for a in g.unspecified_axes[:3]
        ],
        "splitting_anchors": [
            {
                "anchor": h.anchor,
                "present_in": h.present_in,
                "out_of": h.out_of,
                "options": [
                    {"answer": o.answer, "apply": o.apply} for o in h.options
                ],
            }
            for h in g.splitting_anchors[:3]
        ],
    }


# Retired concepts the detail response does not surface: the vibe product
# (R32/D7, every vibe_* key), the legacy popularity quality_* keys, the
# smol_summary and qwen_summary LLM layer, and the phase_d audit score
# (audit_score, retired in W1.4). The stored rows persist; only this
# surface drops them. Held content (gemini_*, web_*, benchmark:*) is not
# filtered: it cannot be regenerated (R32 decision 2).
_RETIRED_METADATA_KEYS = frozenset({"smol_summary", "qwen_summary", "audit_score"})
_RETIRED_METADATA_PREFIXES = ("vibe_", "quality_")


def _surfaced_metadata(metadata: dict) -> dict:
    """The stored metadata minus the retired keys."""
    return {
        key: value
        for key, value in metadata.items()
        if key not in _RETIRED_METADATA_KEYS
        and not key.startswith(_RETIRED_METADATA_PREFIXES)
    }


def _live_detail(model_id: str) -> str:
    """The explicit live read: one `model_info` call through the unified HF client.

    The reply is `format_live_detail`'s shape. A caller error the client raises (a malformed repo id, which
    huggingface_hub rejects before any request) is not a probe: it keeps the `{"error": ...}` reply the old
    fallback gave.
    """
    from .sources.huggingface import HuggingFaceAdapter

    try:
        info, probe = HuggingFaceAdapter().fetch_model_info(model_id)
    except Exception as e:
        return json.dumps({"error": f"Failed to fetch model info: {e}"})
    return json.dumps(format_live_detail(model_id, info, probe), indent=2, default=str)


@mcp.tool()
def hf_get_model_detail(model_id: str, live: bool = False) -> str:
    """Get detailed information about a specific model.

    Returns the full semantic network profile (all 8 bank positions, anchor set,
    lineage links, overflow metadata) if indexed, marked "source": "network".
    A model that is not indexed is read live from the HF Hub. live=True reads the
    Hub even when the model is indexed. A live reply is marked "source": "live";
    when the Hub did not return the model, it names the reachability state instead
    of returning a profile.

    Args:
        model_id: Full model ID (e.g. "meta-llama/Llama-3.1-8B-Instruct")
        live: Skip the network and read the HF Hub now, even for an indexed model
    """
    if not live:
        conn = db.get_connection()
        try:
            model_data = db.get_model(conn, model_id)
            if model_data:
                return json.dumps(
                    {
                        "source": "network",
                        "model_id": model_data["model_id"],
                        "author": model_data["author"],
                        "positions": model_data["positions"],
                        "anchors": model_data["anchors"],
                        "links": model_data["links"],
                        "metadata": _surfaced_metadata(model_data["metadata"]),
                    },
                    indent=2,
                )
        finally:
            conn.close()

    return _live_detail(model_id)


@mcp.tool()
def hf_compare_models(model_ids: list[str]) -> str:
    """Compare multiple models via anchor set operations and bank positions.

    Shows shared anchors (intersection), distinguishing features (unique per model),
    Jaccard similarity, and per-bank position deltas.

    Args:
        model_ids: List of model IDs to compare
    """
    conn = db.get_connection()
    try:
        result = compare(conn, model_ids)
        return json.dumps(
            {
                "models": result.models,
                "shared_anchors": result.shared_anchors,
                "per_model_unique_anchors": result.per_model_unique,
                "jaccard_similarity": result.jaccard_similarity,
                "bank_deltas": result.bank_deltas,
            },
            indent=2,
        )
    finally:
        conn.close()


@mcp.tool()
def search_models(  # pragma: no cover — calls source adapters
    query: str,
    source: str = "huggingface",
    limit: int = 20,
    task: str | None = None,
    author: str | None = None,
    library: str | None = None,
    language: str | None = None,
    tags: list[str] | None = None,
    sort: str | None = None,
    direction: int | None = None,
) -> str:
    """Live-registry discovery: search model registries directly.

    Distinct from navigate_models, which is atlas lookup over the stored
    network. Uses source adapters to search the live registries
    (huggingface, ollama, or all). When source='all', searches all
    registered sources and merges results.

    Args:
        query: Search query string
        source: Source to search — 'huggingface', 'ollama', or 'all'
        limit: Maximum results to return (default 20)
        task: Task filter (only applies to sources that support it)
        author: Author filter (only applies to sources that support it)
        library: Library filter, e.g. "gguf" (HuggingFace; other sources ignore it)
        language: Language filter, e.g. "en" (HuggingFace; other sources ignore it)
        tags: Tags the model must carry (HuggingFace; other sources ignore them)
        sort: Sort key, e.g. "downloads" or "last_modified" (HuggingFace; default "likes")
        direction: -1 sorts descending; any other value sorts ascending (HuggingFace)
    """
    from .sources import get_source
    from .sources import list_sources as _list_sources

    filters: dict[str, Any] = {}
    if task:
        filters["task"] = task
    if author:
        filters["author"] = author
    if library:
        filters["library"] = library
    if language:
        filters["language"] = language
    if tags:
        filters["tags"] = tags
    if sort:
        filters["sort"] = sort
    if direction is not None:
        filters["direction"] = direction

    if source == "all":
        all_results: list[dict] = []
        errors: dict[str, str] = {}
        for name, adapter in _list_sources().items():
            try:
                results = adapter.search(query, limit=limit, filters=filters)
                all_results.extend(
                    {
                        "model_id": r.model_id,
                        "source": r.source,
                        "author": r.author,
                        "display_name": r.display_name,
                        "downloads": r.downloads,
                        "likes": r.likes,
                        "tags": r.tags[:10],
                    }
                    for r in results
                )
            except Exception as e:
                errors[name] = str(e)

        output = {
            "query": query,
            "source": "all",
            "result_count": len(all_results),
            "results": all_results[:limit],
        }
        if errors:
            output["errors"] = errors
        return json.dumps(output, indent=2)

    try:
        adapter = get_source(source)
    except KeyError:
        available = list(_list_sources().keys())
        return json.dumps(
            {"error": f"Unknown source '{source}'. Available: {available}"}
        )

    results = adapter.search(query, limit=limit, filters=filters)
    output = {
        "query": query,
        "source": source,
        "result_count": len(results),
        "results": [
            {
                "model_id": r.model_id,
                "source": r.source,
                "author": r.author,
                "display_name": r.display_name,
                "downloads": r.downloads,
                "likes": r.likes,
                "tags": r.tags[:10],
            }
            for r in results
        ],
    }
    return json.dumps(output, indent=2)


@mcp.tool()
def list_model_sources() -> str:  # pragma: no cover — calls source adapters
    """List available model sources and their status.

    Returns all registered source adapters with availability info.
    """
    from .sources import list_sources as _list_sources

    sources = {}
    for name, adapter in _list_sources().items():
        status = "available"
        # Quick availability check for non-HF sources
        if name == "ollama":
            try:
                adapter.search("", limit=1)
            except Exception:
                status = "unavailable (not running)"
        sources[name] = {"name": name, "status": status}

    return json.dumps({"sources": sources}, indent=2)


def main():  # pragma: no cover — MCP entrypoint
    mcp.run()


if __name__ == "__main__":  # pragma: no cover
    main()
