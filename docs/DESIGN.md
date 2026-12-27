# ModelAtlas — Theory and Design

## 1. Core Thesis

HuggingFace Hub has ~1M models and exposes ~10 structured fields per model. The relational and hierarchical information that makes models *findable* — capabilities, lineage, efficiency profiles, architectural properties, domain specializations — is trapped in unstructured model cards, naming conventions, config files, and community knowledge.

ModelAtlas extracts that information and encodes it as **positions in a structured semantic space**. The result is a navigable network where queries are movements through space ("toward smaller and more code-focused"), not WHERE clauses ("parameter_count < 3B AND tags LIKE '%code%'").

The theoretical foundation comes from the Sparse Wiki Grounding architecture: signed hierarchies with zero states, orthogonal semantic banks, and anchor dictionaries that produce emergent similarity through set overlap.

## 2. Data Model

### 2.1 Semantic Banks

Eight orthogonal dimensions. Each has a **zero state** placed at the query-frequency mode — the thing most people are looking for. Signed distance from zero encodes direction: negative toward general/simpler/earlier, positive toward specialized/derived/novel.

```
Bank            Zero State                  Negative              Positive
─────────────── ─────────────────────────── ───────────────────── ──────────────────────
ARCHITECTURE    transformer decoder         encoder-only, RNN     Mamba, RWKV, SSM, MoE
CAPABILITY      general language model       single-task, embed    code, tools, reasoning
EFFICIENCY      ~7B parameters              sub-1B, 1B, 3B       13B, 30B, 70B, frontier
COMPATIBILITY   PyTorch + transformers       —                    GGUF, MLX, Apple Silicon
LINEAGE         base/foundational model     predecessors          fine-tune, quant, merge
DOMAIN          general knowledge            —                    code, medical, legal
QUALITY         established mainstream       legacy, abandoned    trending, rising
TRAINING        standard supervised (SFT)   LoRA, distillation    RLHF, DPO, multi-stage
```

A model's position is stored as `(sign, depth)` — e.g. `(-1, 2)` means two steps in the negative direction. Signed position = `sign * depth`.

**Why signed hierarchies instead of flat categories:** A categorical "size" field with values {small, medium, large} can't express proximity. Signed positions give gradient scoring — a 3B model is *close* to 7B, not a binary mismatch. And zero placement at the mode means most queries resolve near the origin with minimal computation.

### 2.2 Anchor Dictionary

A shared vocabulary of ~130+ semantic labels. Each anchor belongs to one bank, and models link to the anchors that describe them.

Example anchors by bank:

| Bank | Anchors |
|------|---------|
| ARCHITECTURE | `transformer`, `mamba`, `mixture-of-experts`, `diffusion`, `vision-transformer` |
| CAPABILITY | `instruction-following`, `tool-calling`, `code-generation`, `reasoning`, `multimodal` |
| EFFICIENCY | `7B-class`, `sub-1B`, `quantized`, `consumer-GPU-viable`, `edge-deployable` |
| COMPATIBILITY | `GGUF-available`, `MLX-compatible`, `Apple-Silicon-native`, `vLLM-compatible` |
| LINEAGE | `Llama-family`, `Mistral-family`, `Qwen-family`, `base-model`, `fine-tune` |
| DOMAIN | `code-domain`, `medical-domain`, `legal-domain`, `Python-code`, `math-domain` |
| QUALITY | `trending`, `high-downloads`, `community-favorite`, `official-release`, `high-mmlu`, `strong-humaneval` |
| TRAINING | `sft-trained`, `rlhf-trained`, `dpo-trained`, `lora-adapted`, `distilled`, `trained-on-synthetic-data` |

Anchors create **emergent similarity**. Two models sharing 15 anchors are semantically related without an explicit edge. The anchor dictionary *is* the semantic vocabulary of the system.

Anchors grow organically. New ones are minted during extraction (Tier 2 pattern matching and Tier 3 vibe extraction). Each anchor tracks its provenance: `bootstrap`, `deterministic`, `pattern`, or `vibes`.

### 2.3 Explicit Links (Layer 1)

Direct model-to-model relationships:

| Relation | Weight | Meaning |
|----------|--------|---------|
| `fine_tuned_from` | 0.9 | Derivative via fine-tuning |
| `quantized_from` | 0.85 | Quantized variant |
| `variant_of` | 0.8 | Official size/instruct variant |
| `same_family` | 0.7 | Shares a model family |
| `predecessor` | 0.6 | Earlier generation |
| `successor` | 0.6 | Later generation |

### 2.4 Overflow Metadata

A flat `(model_id, key, value)` table for data that doesn't decompose into the network: SHA hashes, creation dates, raw parameter counts, license strings, benchmark scores. In a perfect design this table would be empty. In practice it catches the long tail.

The one exception is `vibe_summary` — a single prose sentence per model capturing its irreducible "feel." This is the *only* natural language stored.

### 2.5 Database Schema

```sql
models(model_id PK, author, source, display_name)
model_positions(model_id, bank) → sign, depth, path_nodes, zero_state
model_links(source_id, target_id, relation) → weight
anchors(anchor_id PK, label UNIQUE, bank, category, source)
model_anchors(model_id, anchor_id) → weight, confidence
model_metadata(model_id, key) → value, value_type
```

Indices on `positions(bank)`, `links(source_id)`, `links(target_id)`, `model_anchors(model_id)`, `model_anchors(anchor_id)`, `metadata(key)`. The bidirectional anchor index is critical — "what models share this anchor?" must be fast.

### 2.6 Anchor Lifecycle

Anchors progress through a lifecycle of increasing confidence:

```
Bootstrap (seed dictionary, ~130 labels)
    │
    ▼
Extract (Tier 1 deterministic + Tier 2 pattern, confidence 0.8-1.0)
    │
    ▼
C2 Classify (3B LLM selects from dictionary, confidence 0.5)
    │
    ▼
D1 Audit (deterministic re-check, produces audit_score per model)
    │
    ▼
D2 Expand (add missing labels via strict DSL, confidence 0.7)
    │
    ▼
D3 Heal (LLM correction from raw evidence, confidence 0.6)
    │
    ▼
D4 Train (corrections → DPO JSONL for future C2 improvement)
```

Each stage has explicit provenance tracking:
- `anchors.source`: `bootstrap`, `deterministic`, `pattern`, `vibe`, `expansion`
- `model_anchors.confidence`: decreases with extraction tier uncertainty
- `correction_events`: full audit trail of original → healed with rationale
- `phase_d_runs`: every D-phase operation has a UUID, config, and summary

The provenance layer (`phase_d_runs`, `audit_findings`, `correction_events`) makes every classification decision auditable and every correction a training example.

## 3. Extraction Pipeline

Three tiers of increasing complexity extract structure from raw model data.

### Tier 1: Deterministic

Pure arithmetic on structured API fields. No ambiguity.

- `parameter_count` → EFFICIENCY sign and depth (log-scale bucketing: <0.5B=−3, 0.5-1.5B=−2, 1.5-5B=−1, 5-10B=0, 10-20B=+1, 20-50B=+2, 50-100B=+3, 100B+=+4)
- `architecture_type` from config.json → ARCHITECTURE position (three-tier fallback: config `architectures` → config `model_type` → `pipeline_tag` heuristic → ABSENT when none has a basis)
- `downloads`, `likes`, `created_at` → QUALITY position (velocity-aware: high recent downloads on a new model = trending)
- `license`, `sha`, `context_length` → overflow metadata

Models with no config, no recognized `model_type`, and no informative `pipeline_tag` receive **no ARCHITECTURE position at all** (absent, `confidence=0.0`, no anchor) rather than a written `["unknown"]` or a false `decoder-only` default — a no-basis default is a guess, and absence is not the zero state (T-A2b). The zero state "transformer decoder" still applies only to models whose config confirms decoder-only architecture.

**Input:** `ModelInput` dataclass (model_id, author, tags, pipeline_tag, parameter_count, config, etc.)
**Output:** `DeterministicResult` with `BankPosition` objects and metadata key-value pairs.

### Tier 2: Pattern Matching

Regex and heuristics on tags, model names, file lists, and config structure.

- Model ID contains "instruct"/"chat" → `instruction-following`/`chat` anchors + CAPABILITY position
- Tags include "gguf"/"gptq"/"awq" → compatibility anchors + COMPATIBILITY position
- `base_model` field present → `fine_tuned_from` link + LINEAGE position
- Pipeline tag "text-generation" + tags "code" → `code-generation` anchor + DOMAIN position
- File list contains `.gguf` files → `GGUF-available` anchor
- Training methodology signals (RLHF, DPO, LoRA, SFT, distillation, etc.) → training anchors + TRAINING position
- Training dataset detection from tags (`dataset:*`) and keyword matching → `training_datasets` metadata

**Output:** `PatternResult` with additional anchors, positions (including TRAINING bank), and explicit links.

### Tier 3: Vibe Extraction

LLM-based structured generation for what symbolic parsing can't capture. Uses Outlines with Pydantic schemas to constrain a small local model (Qwen2.5-0.5B-Instruct) into producing:

- `vibe_summary`: one sentence capturing the model's distinctive character
- `extra_anchors`: capability signals detected from model card prose

Tier 3 only runs on models above a quality threshold (default: 50+ likes). Anchors from vibes are stored with `confidence=0.5` to reflect their heuristic origin.

### Pipeline Orchestration

`extract_and_store()` runs all three tiers in sequence on a single model, writing results to the network database. `extract_batch()` processes lists. The pipeline is idempotent — re-extracting a model upserts its positions and anchors.

## 4. Query Engines

### 4.1 `navigate_models` — Structured Scoring (Primary)

The calling LLM decomposes any natural language query into structured parameters. ModelAtlas does deterministic math.

**Five factors, multiplicative:**

```
final_score = bank_alignment * anchor_relevance * seed_similarity
              * coherence * surprise_factor
```

`bank_alignment`, `anchor_relevance` and `seed_similarity` are in [0, 1] and *filter*: the product
means any zero kills the score — a model that perfectly matches efficiency but completely fails
capability gets 0, not 0.5. `coherence` and `surprise_factor` are bounded *lifts* around the neutral
1.0. `coherence` (T-G3b) is the bounded contribution of the cross-bank coherence reading — a
query-relevant additive implication lifts, an overruled/unsettled contradiction lowers, clamped to
[0.5, 1.5]. `surprise_factor` (T-G3c) is the bounded saturating lift of a model's **surprise** — its
−log P self-information over warranted anchors (T-G1): `1 + K·surprise/(surprise + C)`, neutral at 0,
so a rarer model lifts without a near-zero-probability model erasing the other factors.

Both lifts ride the **trust fence** (T-A3): they are evidence factors, neutral (1.0) for every model
until a trusted reader re-reads the corpus, so on today's legacy corpus the score is effectively
`bank_alignment · anchor_relevance · seed_similarity`. The tuned-weight v0.4.x soft layer (PageRank,
PMI, rare-boost, absence-bonus, submodular combine, MMR, per-mode weights, `context_bias`,
`epa_alignment`, `soft_combined`) was removed in the five-factor refactor; its measured analysis is
archived at `docs/internal/scoring-dynamic-range.md`.

A corollary worth stating plainly: **a query with no `prefer_anchors` is filtered but not meaningfully
ordered.** `anchor_relevance` goes constant across the window, and on a not-yet-re-read corpus
`surprise` and `coherence` are neutral too, so `navigate_models` reports this as
`refine.ranking_degraded: true` rather than letting the caller trust an arbitrary #1 — see §4.5.

#### Bank Alignment

For each bank where the caller specified a direction (-1, 0, or +1):

```python
if direction == 0:   score = 1 / (1 + |position|)        # want zero: penalize distance
if aligned:          score = 1.0                           # on the right side
if at zero:          score = 0.5                           # neutral
if opposed:          score = 0.05                          # wrong side: flat NAVIGATE_OPPOSITION_PENALTY
```

**Multiplicative** across all specified banks. Omitted banks don't contribute (neutral 1.0). Missing bank position on a model → 0.3 where some candidate carries that bank, else neutral (T-G3a).

**Scores in practice:** The hyperbolic formula `1 / (1 + distance)` applies only to the want-zero case (direction 0), where it gives super-linear dropoff away from the zero state. The opposed side is not a gradient: a position on the wrong side of a non-zero direction scores a flat 0.05 (`NAVIGATE_OPPOSITION_PENALTY`). Asking for `efficiency=-1` (small models):

| Model | Position | Alignment | Score |
|-------|----------|-----------|-------|
| 1B (sign=-1, depth=2) | Correct direction | +2 | **1.0** |
| 3B (sign=-1, depth=1) | Correct direction | +1 | **1.0** |
| 7B (sign=0) | Neutral | 0 | **0.5** |
| 13B (sign=+1, depth=1) | Wrong direction | -1 | **0.05** |
| 70B (sign=+1, depth=3) | Wrong direction | -3 | **0.05** |

Because bank scores are **multiplicative**, wrong-direction penalties compound across banks. A 70B model (efficiency=0.05) that also lacks the requested compatibility format (compatibility=0.5) scores `0.05 × 0.5 = 0.025` before anchor relevance is even considered.

#### Anchor Relevance (IDF-weighted)

Three anchor lists with different treatments:

- **require**: Hard SQL pre-filter. `SELECT model_id ... HAVING COUNT(DISTINCT anchor_id) = N`. Missing any required anchor → model excluded before scoring. This is binary — no partial credit.
- **prefer**: IDF-weighted overlap. `score = sum(idf[matched]) / sum(idf[all_preferred])`. Rare anchors (e.g. "proof-assistant" on 12 models) count far more than ubiquitous ones ("decoder-only" on 17K models). A model matching none of the preferred anchors scores near zero; matching all scores 1.0.
- **avoid**: Exponential penalty. Each avoided anchor present halves the score: `0.5 ^ count`. One avoided anchor → 0.5. Two → 0.25. Three → 0.125. This is the sharpest penalty in the system — stacking avoidances eliminates candidates rapidly.

IDF = `log(N / count_models_with_anchor)`, computed once and cached at module level. Invalidated after index builds.

#### Seed Similarity

When `similar_to` is specified, IDF-weighted Jaccard between seed's anchor set and candidate's:

```
idf_intersection / idf_union
```

Standard Jaccard treats all anchors equally. IDF weighting means sharing a rare anchor ("proof-assistant") matters more than sharing a common one ("decoder-only").

#### Performance

Batch SQL replaces N+1 per-model lookups:

1. Pre-filter candidates by required anchors (SQL `HAVING`)
2. `batch_get_positions()` — one query for all candidate positions
3. `batch_get_anchor_sets()` — one query for all candidate anchors
4. `batch_get_authors()` — one query for display info
5. Score in Python from in-memory dicts

`navigate()` also batch-reads warranted anchors (for surprise), coherence relations, and — when `similar_to` is given — the seed set, so the pipeline is a handful of batched indexed queries instead of 18K individual `get_model()` calls.

### 4.2 `hf_search_models` — Natural Language Search (Fallback)

Parses natural language via keyword dictionaries, combines four scoring channels with weighted sum:

| Channel | Weight | Source |
|---------|--------|--------|
| Bank proximity | 0.30 | Gradient scoring against parsed `BankConstraint`s |
| Anchor overlap | 0.35 | Confidence-weighted Jaccard on target anchor labels |
| Spreading activation | 0.15 | Bellman-Ford propagation from seed models |
| Fuzzy matching | 0.20 | RapidFuzz token ratio on model IDs and tags |

This is the original query engine. It works for quick keyword searches but has known limitations: no IDF weighting, averaged (not multiplicative) bank scores, no negative constraints, and N+1 per-model lookups. `navigate_models` fixes all of these.

### 4.3 Spreading Activation

Priority-queue Bellman-Ford propagation from seed models. Two channels:

- **Link channel (Layer 1):** Traverse `model_links` bidirectionally with relation-specific weights (fine_tuned_from: 0.9, same_family: 0.7, etc.)
- **Anchor channel (Layer 2):** Find models that share anchors with the current node, weighted by fraction of shared anchors.

Activation decays by 0.8 per hop, maximum 3 hops. Bank scoping prevents semantic bleeding — if the query is about CAPABILITY, spreading only traverses CAPABILITY-bank anchors.

Used by `hf_search_models` for "models like X" queries. Not used by `navigate_models` (IDF-weighted Jaccard on seed anchors captures the same signal more efficiently for the structured case).

### 4.4 Supporting Queries

- **`compare(model_ids)`** — Set operations on anchor sets (intersection, symmetric difference, Jaccard) plus per-bank position deltas.
- **`similar_to(model_id)`** — Vanilla Jaccard similarity against all models (used by the old NL engine).
- **`lineage(model_id)`** — Traverse LINEAGE bank: predecessors, base, derivatives, family members, ordered by signed position.

### 4.5 The Refinement Loop — `refine`

A deterministic engine knows exactly which dimensions its own answer is silent on. Rather than emit a ranking whose tail it cannot justify, `navigate_models` returns a `refine` block naming the single most useful thing the caller left unspecified, plus the query delta that answers it.

Built by `build_refinement_guidance(results, query, idf)` in `query_navigate.py` — a pure function of the returned window and the query. Serialized for MCP by `_refine_payload()` in `server.py`.

**The caller's loop:**

1. Call with whatever the user gave, however vague.
2. Read `refine.question`.
3. Ask the user, or answer from conversation context.
4. Merge the chosen option's `apply` into the arguments *already sent*. Scalars replace; lists append. **Do not rebuild the query.**
5. Re-call until `refine.question` is empty.

**How the question is chosen.** Priority is deliberate:

1. `scope_unfiltered` — reported first, because filtering precedes ordering. `require_anchors` is the only parameter `_nav_candidates()` filters on; bank directions, prefer/avoid and `similar_to` score a set they never shrink. With none supplied the candidate set is the whole corpus (50,906 on the v0.4.0 asset; `require=["Java-code"]` cuts it to 27) and `limit` merely truncates the tail, so the window is the top slice of an unfiltered corpus rather than the best of a considered field. No prefer_anchor repairs that, so it is asked before `ranking_degraded`. Its options are the window's own splitting anchors promoted from a soft `require?` to the answer to "what must it have", which keeps them inside the observed window.
2. `ranking_degraded` — reported next, because no axis answer fixes it.
3. The **max-κ_sem** question across unconstrained axes and splitting anchors — "surprise ranks, gain
   chooses" (R25). An AXIS question (`_axis_hints()`) scores the information gain of learning the
   caller's direction on a bank — `kappa_sem_buckets` over the two buckets the question's options name
   (a straddling window `[neg, pos]`; all ≥ 0 `[zero, pos]`; all ≤ 0 `[neg, zero]`), absent results
   not counted. An ANCHOR question (`_anchor_hints()`) scores the binary `kappa_sem(c, n) = H(c/n)` of
   a split-anchor. `_phrase_question` surfaces whichever κ_sem is highest (an exact tie goes to the
   axis). A bank whose κ_sem is 0 — every counted result in one named bucket, so the answer gains
   nothing — is dropped. idf is reported but is not the ranking key — surprise (−log P), not idf,
   ranks the models.

**Options are range-derived, never fixed ±1.** `_axis_options(bank, lo, hi)` reads the window's observed bounds. A window at `+0..+3` on DOMAIN offers `{"domain": 0}` ("general knowledge", the zero state) versus `{"domain": 1}` — *not* `-1`, because no result lives there and answering it would return an empty set. Offering a direction the window doesn't occupy is worse than silence: the caller answers, re-queries, and gets nothing.

**Questions are declarative skeletons**, the same discipline as the certifier's `Rule.reason_template`:

```python
QUESTION_TEMPLATES = {
    "unconstrained_axis": (
        "These range from <range_low> to <range_high> on <bank> — you did not "
        "constrain it. Do you want <answer_low> or <answer_high>?"
    ),
    ...
}
```

`render_question(id, slots)` fills the gaps and raises `KeyError` naming any slot the caller didn't supply — a literal `<bank>` must never reach an MCP payload. `question_id` is the stable machine contract; the prose may be reworded freely. Callers switch on the id, never parse the sentence.

Both invariants — options stay inside the observed range, κ_sem-0 banks are dropped — are pinned in `tests/test_navigate_refine.py`.

## 5. Source Adapters

Pluggable fetchers behind a common `SourceAdapter` protocol. All produce the same `ModelInput` for the extraction pipeline.

| Source | Status | Data Quality |
|--------|--------|-------------|
| HuggingFace | Primary, complete | Richest — API fields, model cards, configs, file lists |
| Ollama | Working | Hardware compat info, simpler metadata, local-only |
| Replicate | Future | API-oriented, pricing, latency |
| CivitAI | Future | Image/diffusion, community ratings |

Source-agnostic: the same model from HF and Ollama occupies the same point in semantic space and links to the same anchors. The `source` field on models tracks provenance.

## 6. Ingestion

### Background Daemon

Multi-phase pipeline run by `model-atlas-ingest`:

| Phase | What | Cost |
|-------|------|------|
| A: Fetch | Stream HF API sorted by likes, cache raw JSON + config.json + model cards | Network I/O |
| B: Extract | Tier 1+2 (deterministic + patterns), populate network | CPU only |
| C: Intelligence | Multi-tier extraction (see below) | CPU-only inference |

### Phase C: Multi-Tier Intelligence Extraction

Research shows model cards vary wildly in completeness (74.3% have training info, only 17.4% have limitations, 2% environmental impact — [arxiv 2402.05160](https://arxiv.org/html/2402.05160v1)). A one-size-fits-all LLM prompt can't adapt to this variance. Phase C uses specialized models for what they're best at, ground truth datasets for calibration, and a quality gate to catch artifacts.

```
C1: Smol-Hub-tldr (360M) ─── card_text models ──► smol_summary
C2: qwen2.5:3b (Ollama) ─── all models ─────────► qwen_summary + extra_anchors
    [C1 and C2 run in parallel]
         │
         ▼
Summary Selection ─── smol preferred when available ──► vibe_summary
         │
         ▼
C3: Quality Gate ─── blind review (summary+anchors only) ──► quality_score
         │
         ▼
C4: Ground Truth ─── offline comparison vs reference datasets
```

| Sub-phase | Model | Input | Output | Runtime |
|-----------|-------|-------|--------|---------|
| C1 | davanstrien/Smol-Hub-tldr (360M) | card_text | smol_summary | ~1 hour (6.7K models) |
| C2 | qwen2.5:3b (Ollama) | enriched prompts | qwen_summary + anchors | ~3 days (38K models, 2 machines) |
| C3 | qwen2.5:3b (Ollama) | summary + anchors only | quality_score (0-1) | ~3 days |
| C4 | None (offline) | our outputs vs reference | similarity metrics | seconds |

**Model selection rationale:** Smol-Hub-tldr (360M) was SFT'd specifically on Llama 3.3 70B distillations of HF model cards — it produces better summaries than qwen2.5:3b for models with rich card text, but can't generate anchors or handle models without cards. qwen2.5:3b handles structured extraction (summary + anchors) for all models regardless of card availability.

**Quality gate design:** C3 is a blind review — it sees only the generated summary and anchors, NOT the original source material. This prevents the reviewer from simply restating the source. Three axes rated 0-3 (specificity, coherence, artifacts), threshold 0.5 (4.5/9.0).

**Ground truth calibration:** C4 compares against two curated datasets (davanstrien/hub-tldr-model-summaries-llama for summaries, davanstrien/parsed-model-cards for structured fields) using string similarity and anchor coverage metrics.

**Extended corpus (C1b):** Beyond our ~7K enriched models, C1 can process the full HuggingFace corpus by streaming from librarian-bots/model_cards_with_metadata (975K models, daily-refreshed). Card text is transient — never stored on disk, only model_id + summary persists.

All workers are standalone scripts with zero ModelAtlas imports, deployable via scp to any machine with Python. See [`docs/pipeline.md`](pipeline.md) for the full operational reference.

### Seed Strategy

Multi-pass HF streaming with client-side filters:

1. **Core:** top models by likes (100+ threshold)
2. **Expand:** broader coverage (10+ likes, post-2023)
3. **Niche:** targeted categories — code, medical, legal, multilingual (3+ likes)

### Update Model

Model data is mostly static. Parameter counts, architectures, and training data don't change post-release. The real "update" is discovering and adding new models, not modifying existing entries.

- Periodic additive sweeps: find new models above thresholds, run extraction, INSERT
- Download/like snapshots: periodic captures for velocity (QUALITY signal)
- Lineage updates: new fine-tunes get links to their base models

## 7. Module Map

```
src/model_atlas/
├── server.py              MCP tool definitions (8 tools via FastMCP)
├── query.py               Query engines: navigate(), search(), compare(), lineage()
├── query_types.py         Data classes: StructuredQuery, NavigationResult, SearchResult, ...
├── spreading.py           Bellman-Ford spreading activation
├── db.py                  SQLite schema, CRUD, batch queries, IDF computation
├── db_bootstrap.py        159 bootstrap anchors across all 8 banks
├── db_ingest.py           Ingest state DB schema and migration
├── config.py              All constants: weights, thresholds, paths
├── cache.py               Disk-based model card caching with TTL
├── ingest.py              Three-phase background ingestion daemon
├── ingest_seed.py         Multi-pass HF streaming seeder (core/expand/niche)
├── ingest_phase_c.py      Phase C export/merge orchestration
├── ground_truth.py        C4: offline validation against reference datasets
├── _formatting.py         JSON response formatters for MCP tools
├── extraction/
│   ├── deterministic.py   Tier 1: structured fields → positions + metadata
│   ├── patterns.py        Tier 2: regex/heuristics → anchors + links
│   ├── vibes.py           Tier 3: Outlines LLM → vibe_summary + extra anchors
│   └── pipeline.py        Orchestrator: extract_and_store(), extract_batch()
├── phase_c_worker.py      Standalone C2 worker (zero MA imports, scp-deployable)
├── phase_c1_extended.py   Extended C1 worker (HF API + librarian-bots corpus)
├── phase_c3_worker.py     Standalone C3 quality gate worker (zero MA imports)
├── phase_d_audit.py       D1: deterministic audit of C2 anchor assignments
├── phase_d_expand.py      D2: dictionary expansion with strict DSL
├── phase_d_heal.py        D3: healing export/merge orchestration
├── phase_d_worker.py      Standalone D3 healing worker (zero MA imports)
├── phase_d_training.py    D4: DPO training data export from corrections
├── search/
│   ├── structured.py      Layer 1: HuggingFace Hub API search
│   └── fuzzy.py           Layer 2: RapidFuzz token ratio scoring
└── sources/
    ├── base.py            SourceAdapter protocol + SourceSearchResult
    ├── huggingface.py     HF Hub adapter
    ├── ollama.py          Local Ollama adapter
    └── registry.py        Source registration and lookup
```

## 8. Configuration

All tunable constants live in `config.py`:

| Constant | Value | Purpose |
|----------|-------|---------|
| `WEIGHT_BANK` | 0.30 | Bank proximity weight in NL search |
| `WEIGHT_ANCHOR` | 0.35 | Anchor Jaccard weight in NL search |
| `WEIGHT_SPREAD` | 0.15 | Spreading activation weight in NL search |
| `WEIGHT_FUZZY` | 0.20 | Fuzzy matching weight in NL search |
| `NAVIGATE_MISSING_BANK_PENALTY` | 0.30 | Score for a missing bank position where some candidate carries that bank; neutral otherwise (T-G3a) |
| `NAVIGATE_AVOID_DECAY` | 0.50 | Per-avoided-anchor multiplier in navigate |
| `SPREAD_DECAY` | 0.80 | Activation loss per hop |
| `SPREAD_MAX_DEPTH` | 3 | Maximum spreading hops |
| `DEFAULT_CANDIDATE_LIMIT` | 500 | HF API candidates per NL search |
| `DEFAULT_RESULT_LIMIT` | 20 | Results returned to caller |
| `INGEST_MIN_LIKES` | 5 | Minimum likes for Phase A/B |
| `INGEST_BATCH_SIZE` | 50 | DB commit batch size during ingestion |
| `INGEST_VIBE_MIN_LIKES` | 50 | Minimum likes for Phase C |
| `VIBE_MODEL_NAME` | Qwen/Qwen2.5-0.5B-Instruct | Local LLM for vibe extraction |
| `VIBE_MAX_RETRIES` | 3 | Max C2 attempts per model |
| `VIBE_OLLAMA_MODEL` | qwen2.5:3b | Ollama model for C2 and C3 |
| `VIBE_OLLAMA_BASE_URL` | http://localhost:11434/v1 | Default Ollama endpoint |
| `QUALITY_GATE_MIN_SCORE` | 0.50 | C3 quality gate pass threshold |
| `MAX_CARD_TEXT_LENGTH` | 2000 | Card text truncation (chars) |
| `PHASE_C_WORK_DIR` | ~/.cache/model-atlas/phase_c_work | C2 shard directory |
| `PHASE_C1_WORK_DIR` | ~/.cache/model-atlas/phase_c1_work | C1 export directory |
| `PHASE_C3_WORK_DIR` | ~/.cache/model-atlas/phase_c3_work | C3 shard directory |
| `PHASE_D_WORK_DIR` | ~/.cache/model-atlas/phase_d_work | D3 healing shard directory |
| `PHASE_D_TRAINING_DIR` | ~/.cache/model-atlas/phase_d_training | D4 training data directory |
| `AUDIT_MISMATCH_THRESHOLD` | 0.70 | Audit score below this → healing candidate |
| `HEAL_CLAUDE_BUDGET_FRACTION` | 0.001 | 0.1% of corpus per Claude session |
| `HEAL_DEFAULT_SEED` | 42 | Default seed for reproducible selection |

## 9. Invariants

1. **No embedded prose.** Model cards are inputs to extraction, not stored artifacts. Only `vibe_summary` is prose.
2. **Signed hierarchies on all banks.** Every bank has a zero state and models have signed distances from it.
3. **Anchors are the semantic vocabulary.** Emergent similarity through shared anchors, not opaque embeddings.
4. **Auditable scores.** Every similarity score traces back to specific shared anchors and bank positions.
5. **Source-agnostic.** Same model from different sources occupies the same point in semantic space.
6. **Network is primary, SQL is overflow.** If most data is in the metadata table, something is wrong.
7. **Multiplicative scoring in navigate.** A zero in any component kills the final score — no averaging away bad matches.
8. **IDF-weighted anchors in navigate.** Rare anchors count more than ubiquitous ones.

## 10. Write Discipline and Audit Layer

The database is **bi-modal**: a small canonical reference layer (the four tables above, ground truth) and a larger Mode-2 observation layer (`model_metadata`, `model_anchors`, `audit_findings`, `correction_events`, `phase_d_runs`). The discipline boundary runs along this seam.

### 10.1 Canonical-Table Primitives (`src/model_atlas/admin.py`)

Every write to `models`, `model_positions`, `model_position_cells`, `model_links`, or `anchors` MUST go through one of three primitives:

| Primitive | Purpose | Behavior |
|-----------|---------|----------|
| `patch_field(table, pk, field, old, new, reason)` | Single-field update | Dry-run default. Verifies `old` matches current value (optimistic concurrency). Refuses if `new == old`. Requires non-empty `reason`. |
| `insert_canonical(table, row, reason)` | New canonical row | Dry-run default. Refuses if PK already present unless `if_exists="patch"`. Auto-handles ROWID-alias PKs. |
| `ensure_anchor(label, bank, category, source, reason)` | Idempotent anchor upsert | Wraps `insert_canonical` for the `anchors` table. Used by the reconciler when worker output mentions a new anchor not yet in the vocabulary. |

Every successful apply appends one line to `data/patches.jsonl`:

```json
{"ts":"2026-05-22T13:41:29.391Z","table":"model_anchors","pk":{"model_id":"...","anchor_id":42},
 "field":"<insert>","old":null,"new":{...},"reason":"phase_e_merge: run=f1cdde87"}
```

Rotated past 5 MB to `data/patches.jsonl.YYYY-MM-DD-HHMMSS.gz` by `rotate_audit_log()`. Append-only — never edit in place.

### 10.2 Reconciler (`src/model_atlas/reconciler.py`)

Worker JSONL → primitives. The reconciler is the *only* sanctioned bulk-write path.

```
reconcile_file(jsonl_path, conn, apply=False)
  → for each line:
      hash = sha256(line)[:32]
      if hash in reconcile_history: skip (idempotent)
      validate(item)
      dispatch via patch_field / insert_canonical / ensure_anchor
      append hash to reconcile_history
```

Idempotency is line-hash, not row-hash — re-running the same JSONL is a no-op; running a near-duplicate JSONL is not (and that's intentional, since *some* fields legitimately change between dumps).

### 10.3 Coherence Audit (`src/model_atlas/coherence.py`)

Read-only weekly health report. Five checks:

1. **Bank orthogonality** — pairwise correlation between bank assignments. Any |r| ≥ threshold means two banks are leaking information into each other.
2. **NULL coverage per bank** — fraction of models with at least one anchor in each bank. Below ~95% suggests under-extraction.
3. **Anchor orphans** — anchors with zero model assignments. Vocabulary debt; either evict or reseed.
4. **Anchor oversaturation** — anchors above 50% prevalence. Loses discriminative power; consider splitting (e.g. `consumer-GPU-viable` → `4GB-vRAM` + `8GB-vRAM`).
5. **Uncited canonical writes** — rows in audit-tracked tables with no corresponding `data/patches.jsonl` entry. Always 0 in a healthy system.

```bash
python -m model_atlas.coherence            # human report
python -m model_atlas.coherence --json     # machine-readable
```

### 10.4 Hub-and-Spoke Deployment

Workers run on spoke machines (`macpro`, `homebridge`) and emit JSONL. The hub (this laptop) runs `scripts/sync_and_reconcile.sh` weekly:

1. `rsync` per-host JSONL from `~/model-atlas/data/incoming/<host>/` on each spoke to `data/incoming/<host>/` on the hub.
2. For each pulled file: `reconcile_file()` (idempotent — safe to re-run).
3. Legacy C/E-phase result files: `scp` to `~/.cache/model-atlas/phase_c_work/` etc., then merge via `model_atlas.ingest_cli --merge-c1` / `--merge-c2` / `--merge-c3` / `--merge-e`.
4. `python -m model_atlas.coherence` — health check after writes.
5. `rotate_audit_log()` — gzip + timestamp the audit log if past 5 MB.

Failure modes are isolated: if a spoke drops, its files just don't arrive; the next sync picks them up. If the reconciler chokes on bad data, the line is logged to `stats.errors` and the rest of the file proceeds.

### 10.5 Sanctioned Exceptions

`.claude/CLAUDE.md` is the registry. Today: **none formally sanctioned**. Pre-existing legacy paths (`ingest_phase_c_merge.py`, `phase_d_*.py`, `scripts/phase_e_postprocess.py`, `ingest.py` Phase A/B, `ingest_seed.py`) write canonical tables directly via `db.insert_model`, `db.set_position`, `db.add_link`, `db.get_or_create_anchor`. They are not new sanctioned exceptions — they are debt to be migrated when next touched.

New code MUST use `patch_field`, `insert_canonical`, or the reconciler. Discipline is the architecture.
