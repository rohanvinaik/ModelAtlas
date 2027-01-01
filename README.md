# ModelAtlas

**Search open-source AI models by what you *mean*, not by keywords.**

[![CI](https://github.com/rohanvinaik/ModelAtlas/actions/workflows/ci.yml/badge.svg)](https://github.com/rohanvinaik/ModelAtlas/actions/workflows/ci.yml)
[![Quality Gate](https://sonarcloud.io/api/project_badges/measure?project=rohanvinaik_ModelAtlas&metric=alert_status)](https://sonarcloud.io/summary/new_code?id=rohanvinaik_ModelAtlas)
[![Coverage](https://sonarcloud.io/api/project_badges/measure?project=rohanvinaik_ModelAtlas&metric=coverage)](https://sonarcloud.io/summary/new_code?id=rohanvinaik_ModelAtlas)

`8 signed banks · 141 seeded anchors · 5 MCP tools · certifier-enforced · <100 ms queries · no embeddings · no GPU`

> **What this is.** ModelAtlas is not a keyword index over model names. It is a navigable semantic network in
> which a model's identity is its **position** in a signed space of capabilities — and search is the act of
> working out what it would *mean* for a model to fit your query, then resolving the distinctions your query
> leaves open from facts the system can actually stand behind. The full idea is in **[`docs/thesis.md`](docs/thesis.md)**
> ("What a Model Is"); the code map is in **[`docs/architecture.md`](docs/architecture.md)**.

---

## The problem keywords can't solve

You want a small code model with tool-calling. HuggingFace gives you the biggest, most popular code models,
because it sorts by likes and cannot express "small" as a *direction* — only match it as a substring, where a
480B model's filename matches as readily as a 1B one's. ModelAtlas can:

```python
navigate_models(efficiency=-1, capability=+1, quality=+1,
                require_anchors=["code-generation"],
                prefer_anchors=["tool-calling", "high-downloads"])
```

`efficiency=-1` is not a word to match. It is a direction in a coordinate system. That single move — meaning
as *position*, not *string* — is what everything below is built on.

## Four queries, both systems

> <!-- FILL AFTER RE-PULL --> **Examples pending the re-read.** The side-by-side comparisons (a real HF API
> call beside a real `navigate_models` call on the same intent, for the *floor*, *direction*, *intent*, and
> *choice* cases) are regenerated from the freshly re-read corpus once the full pull completes. Until then the
> evidence factors (`surprise`, `coherence`) are dormant by design — see *The knowable fence* below — so the
> showcase would be filtered but not meaningfully ordered. The query shapes are stable; only the result tables
> get filled in.

<!--
  Placeholder structure to fill post-re-pull, four cases, each HF-vs-MA on one intent:
    1. The floor      — "a model that captions images"        (both return real image models)
    2. Direction      — "a small code model"                  (MA: efficiency=-1 is a coordinate)
    3. Intent         — "a code model I can run locally, GGUF"(HF honours the filter, ignores the question)
    4. Choice         — same intent, by keyword               (HF: ten results, few publishers; MA: ten publishers)
  Plus the honesty case: navigate names the tie-band it declines to order and asks the refining question.
-->

## What the LLM gets

ModelAtlas is an MCP tool. An LLM calls it mid-conversation, and one call returns a full, structured profile —
positions, anchors, and a score breakdown that explains *why this model and not another*:

```json
{
  "model_id": "<example pending re-pull>",
  "score": 1.0,
  "score_breakdown": {
    "bank_alignment": 1.0, "anchor_relevance": 1.0, "seed_similarity": 1.0,
    "coherence": 1.0, "surprise": 1.0
  },
  "positions": {
    "CAPABILITY": "+1", "COMPATIBILITY": "+2", "DOMAIN": "+2",
    "EFFICIENCY": "-1", "LINEAGE": "+3", "QUALITY": "+1"
  },
  "anchors": ["3B-class", "C++-code", "GGUF-available", "base-model", "chat-template-available"]
}
```

The anchors are a vibe; the positions are a profile; the score breakdown is the reason. Without ModelAtlas an
LLM guesses from stale training data. With it, the LLM has live, structured awareness of the model landscape
for a few hundred tokens — less than the cost of a follow-up question.

| Approach | Latency | Tokens | Quality |
|----------|---------|--------|---------|
| LLM guessing from training data | 0 ms | 0 | Stale, incomplete, no niche coverage |
| HuggingFace API + parse | 2–5 s | ~2,000 | Tag filter + popularity sort |
| **ModelAtlas** | **<100 ms** | **~500** | **Scored, ranked, auditable, certifier-verified** |

### Refining a query — the engine asks what you mean

Because the coordinate system is explicit, the engine can see which coordinates you did *not* specify, and
ask the one question whose answer most narrows the field. Every response carries a `refine` block:

```json
"refine": {
  "question": "These range from +0 to +3 on DOMAIN, which is rather a wide field.
               Would you prefer general knowledge, or domain-specialized?",
  "options": [{"answer": "general knowledge", "apply": {"domain": 0}},
              {"answer": "domain-specialized", "apply": {"domain": 1}}],
  "scope_unfiltered": false,
  "ranking_degraded": false,
  "unspecified_axes": [{"bank": "DOMAIN", "range": "+0..+3", "spread": 1.2, "kappa_sem": 0.97}]
}
```

The caller merges `apply` into the query it already sent and re-calls — no rebuild. The question is chosen by
**κ_sem**, the information gain of asking it (the binary entropy of the split, maximal at 50/50, zero for a
feature every result shares). Options come from the *observed* window, never a fixed ±1, so it never offers a
direction that would return nothing. `scope_unfiltered` and `ranking_degraded` are the same honesty one stage
earlier: it tells you when the field was never narrowed, or when it has no basis to order what it found. A
keyword engine can offer none of this, because it has no coordinates to be missing. This is the "ask" system
— the epistemology made conversational; see [`docs/thesis.md`](docs/thesis.md) §8.

## How it works

**Eight signed dimensions.** Each has a zero state — the thing most queries assume by default — and signed
travel away from it:

```
ARCHITECTURE    zero = transformer decoder       →  +novel (Mamba, MoE)
CAPABILITY      zero = general language model     →  +rich (code, tools, reasoning)
EFFICIENCY      zero = ~7B parameters             →  +larger  / -smaller
COMPATIBILITY   zero = PyTorch + transformers     →  +specific (GGUF, MLX)
LINEAGE         zero = base/foundational model    →  +derived (fine-tune, quant)
DOMAIN          zero = general knowledge          →  +specialized (code, medical)
QUALITY         zero = established mainstream     →  +trending  / -legacy
TRAINING        zero = standard supervised (SFT)  →  +complex (RLHF, DPO) / -simpler
```

On top of coordinates, models share **anchors** — a closed vocabulary (seeded at 141 labels, extended only by
deterministically-materialized family variants like `Qwen-family`, never free text) of labels like
`tool-calling`, `GGUF-available`, `Llama-family`. Similarity is emergent from shared labels weighted by rarity
(IDF). Nothing is an opaque embedding; every score traces to specific anchors.

**Scoring is multiplicative:** `bank_alignment × anchor_relevance × seed_similarity × coherence × surprise`.
A model that nails efficiency but misses capability scores ~0, not 50%. Wrong-direction models collapse to
0.05. Required anchors are hard filters. `coherence` is the bounded cross-bank coherence reading; `surprise`
is the bounded −log P self-information over a model's *warranted* anchors — rare, high-information models lift.
[Full scoring math → `docs/DESIGN.md`](docs/DESIGN.md)

**The knowable fence.** A fact counts as *evidence* only if it is knowable — observed in a structural field or
stated in the card — never merely inferred (`db_queries.is_trusted`: stamped **and** status `known`). Inferred
labels still help you *find* a model (the match factors aren't gated); they cannot testify to what it *is*
(the evidence factors — surprise, coherence, QUALITY — are). Where the record is silent, the engine abstains
rather than invent: no warranted anchors → surprise 0, not a low score; no basis → no QUALITY, not a default.
A consequence: the evidence factors are correct but **dormant** until a trusted reader re-reads the corpus —
built last, on real standing.

## The audit pipeline — certifier-enforced, no model in the loop

One discipline holds the corpus together: **every anchor on a model must trace to a structural HuggingFace
fact.** A declarative rule fires on a specific field — `pipeline_tag`, `model_type`, `library_name`,
quantization, the safetensors index, `config.json` — and either requires or forbids an anchor. The certifier
(`src/model_atlas/certifier/`) enforces 43 such rules, tiered by evidence trust: a **Tier-1** structural
fact vetoes a contradicting **Tier-3** inference outright. Rules are data, not code:

```python
Rule(
    name="pipeline_image_text_to_text",
    tier=RuleTier.STRUCTURAL,
    trigger=lambda f: f.pipeline_tag == "image-text-to-text",
    requires=("multimodal", "image-understanding"),
    forbids=("image-generation",),
)
```

The certifier, the deterministic extractors and the card reader are all symbolic — nothing can emit an
off-vocabulary or wrong-bank label.

## One trusted ingest

`ingest_model` is the one way a model enters the network: fetch it once (`sources/` adapters → a
`ModelContext`), **build** a connection-free `ModelRecord` (the deterministic structural decoders → the
certifier; the semantic card reader, deterministic, with no model in the loop — it recognizes the card's type,
then resolves each bank's position by constraint propagation over a signed geometry, abstaining to a typed
residual where the card is silent rather than matching tokens; kind recognition from the architecture class),
then **apply** it through the audit-logged writers. Because a record carries no database connection, the fleet
builds records on remote nodes and emits JSONL; only the local reconciler writes. After the writes, a
**derive** pass computes QUALITY, cross-bank coherence, and each model's stored surprise and significance —
reading only the knowable. [`docs/architecture.md`](docs/architecture.md) is the full map; [`docs/pipeline.md`](docs/pipeline.md) the ingest reference.

## Quick start

```bash
# 1. Clone and install
git clone https://github.com/rohanvinaik/ModelAtlas.git && cd ModelAtlas && uv sync

# 2. Download the pre-built network
mkdir -p ~/.cache/model-atlas
curl -L --fail -o ~/.cache/model-atlas/network.db \
  https://github.com/rohanvinaik/ModelAtlas/releases/download/v0.4.3/network.db
```
<!-- The pinned release tracks the package version; the re-pull's Workflow follow-up bumps both to the
     new generation's tag once that network.db asset is published. -->
<!-- FILL AFTER RE-PULL: the corpus-size/coverage figures below and the comparison tables above. -->
<!-- (The download link stays a valid pinned release until the re-pull publishes a newer one.) -->

```json
{
  "mcpServers": {
    "model-atlas": {
      "command": "uv",
      "args": ["--directory", "/path/to/ModelAtlas", "run", "model-atlas"]
    }
  }
}
```

Add that to any MCP-compatible client (Claude Code, Cursor, VS Code). Your LLM can now see model space.

## Tools

| Tool | What it does |
|------|-------------|
| `navigate_models` | **Primary.** Bank directions + `min_depth` + anchor constraints + `bank_weights` → scored, ranked results (five factors: bank · anchor · seed · coherence · surprise; tie-clusters named), plus a `refine` block. |
| `hf_get_model_detail` | Full profile of one model: all 8 positions, anchors, lineage. |
| `hf_compare_models` | Structural diff between two models: shared/unique anchors, position deltas, Jaccard. |
| `search_models` | Live-registry discovery — query one adapter (HuggingFace, Ollama) or fan out across all. Distinct from atlas lookup (`navigate_models`). |
| `list_model_sources` | Which model sources are registered and reachable. |

## What this is not

- **Not a vector store.** No embeddings. Similarity comes from shared structure.
- **Not a HuggingFace wrapper.** HF is a data source; the value is the extracted structure HF does not expose,
  plus the certifier that keeps it honest.
- **Not a leaderboard.** There is no "best model" score. Navigation, not ranking.

## Operational discipline

Every write to a canonical table goes through one of two audit-logged primitives in `src/model_atlas/admin.py`
— `patch_field` and `insert_canonical` — each dry-run by default and requiring a sourced rationale. Worker
JSONL ingestion routes through `reconcile_file()` with SHA-256 line-hash idempotency. Every anchor passes the
certifier first, and every successful write appends one line to `data/patches.jsonl`. The weekly health audit
is `python -m model_atlas.health_audit`. See [`docs/admin.md`](docs/admin.md), [`docs/reconciler.md`](docs/reconciler.md).

## Status

> <!-- FILL AFTER RE-PULL --> Corpus-size and coverage figures are regenerated from the re-read corpus. The
> engine is built and verified; the evidence layer is dormant until the full pull re-reads the corpus through
> the trusted reader (the "cutover"). Models with fewer than 5 likes are not indexed — the corpus is the
> active, community-validated portion of HuggingFace, and it is a periodic snapshot: it tells you *what to look
> at*, not *what is trending this minute*.

| | |
|---|---|
| The thesis | [`docs/thesis.md`](docs/thesis.md) — *What a Model Is* |
| Architecture map | [`docs/architecture.md`](docs/architecture.md) |
| Design deep dive | [`docs/DESIGN.md`](docs/DESIGN.md) |
| Ingest pipeline reference | [`docs/pipeline.md`](docs/pipeline.md) |

---

MIT — Rohan Vinaik
