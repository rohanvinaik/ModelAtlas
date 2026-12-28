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

Anchors grow organically. New ones are minted during extraction (Tier 2 pattern matching and the card reader). Each anchor tracks its provenance: `bootstrap`, `deterministic`, `pattern`, or `card_encode`.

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

No natural language is stored for a model's character: it is carried by its signed bank positions and its anchors, deterministically. The earlier `vibe_summary` LLM sentence is removed (R32, R40 D2); any such keys left in an old corpus are held content that no code reads.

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

Anchors enter the network from a closed vocabulary and are retracted by status change, never by deletion:

```
Bootstrap (seed dictionary, db_bootstrap.BOOTSTRAP_ANCHORS)
    │
    ▼
ingest_model: build_model_record (Tier 1 deterministic + Tier 2 patterns + card reader)
    │          certified against the rule library (certifier/)
    ▼
reconciler.reconcile_items  (line-hash idempotent, audit-logged)
    │
    ▼
retract_absent_card_rows  (a corrected card supersedes old card facts; T-Enc2)
```

Provenance tracking:
- `anchors.source`: `bootstrap`, `deterministic`, `pattern`, `card_encode`
- `model_anchors.confidence`: decreases with extraction tier uncertainty
- `reader_version` and `status` on every position, link and anchor row: a row counts as evidence only if a reader stamped it and its status is KNOWN (R36, R43; see `is_trusted`)
- `audit_findings`, `correction_events`, `phase_d_runs`: tables of the retired D-phase audit; the schema and the `db.py` helpers remain, and no live ingest path writes them

## 3. Extraction Pipeline

Three independent sources extract structure from a fetched model: two deterministic tiers over structured fields, and the card reader over the card text.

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

### The card reader

What symbolic parsing of structured fields cannot capture, the card reader takes from the model card text, deterministically and with no model in the loop (`cards/`: `read_card` then `encode`). It yields STATED facts (and kind recognition, R8), each with a standing, and `cards/encode` turns them into the atlas's canonical items. Benchmark tables take this one route. Lineage is card-only: the card reader is the single lineage source, and name-prefix link guessing is not done (R40 D1).

The three sources of facts (`extraction/deterministic`, `extraction/patterns`, `cards`) are independent siblings that share only `extraction/primitives`.

### Pipeline Orchestration

`ingest_model.build_model_record(ctx)` runs the three sources over one fetched `ModelContext` and returns a plain `ModelRecord` (no DB write; it can run on a remote worker). `ingest_model.apply_record` applies it locally through the reconciler. `ingest_model.ingest_model(conn, model_id, source=...)` composes both and is the one population path. The pipeline is idempotent: re-ingesting a model retracts card facts the corrected card no longer states and upserts the rest.

After the reconciler, the `derive` pass computes graph-level evidence: QUALITY positions (significance depth by dynamism sign), cross-bank coherence readings, and each model's stored surprise and significance.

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

IDF = `log(N / count_models_with_anchor)`, computed once and cached at module level. Invalidated when the corpus is re-ingested.

#### Seed Similarity

When the `similar_to` argument is given, IDF-weighted Jaccard between seed's anchor set and candidate's:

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

`navigate()` also batch-reads warranted anchors (for surprise), coherence relations, and — when `similar_to` is given — the seed set, so the pipeline is a handful of batched indexed queries instead of one `get_model()` call per model.

### 4.2 `search_models` — Live-Registry Discovery

`search_models` queries the model registries directly (HuggingFace, Ollama, or all). It is distinct from atlas lookup: lookup never touches HuggingFace live, because the atlas is a frozen record built by the fleet pull and kept current by an incremental re-pull (R44). Live discovery is a thin wrapper over the source adapters for ad-hoc queries and for finding slices to ingest. It is not a ranking engine. The former `hf_search_models` hybrid (keyword/fuzzy layers plus the additive `query.search` scorer), `hf_build_index` and `hf_index_status` are retired.

### 4.3 Spreading Activation (retired)

The SQL Bellman-Ford walkers (`spreading.py`, `spreading_activation.py`) are removed. `navigate_models` captures "models like X" through IDF-weighted Jaccard on the seed's anchor set (`similar_to`).

### 4.4 Supporting Queries

- **`compare(model_ids)`** — Set operations on anchor sets (intersection, symmetric difference, Jaccard) plus per-bank position deltas.
- **`lineage(model_id)`** — Traverse LINEAGE bank: predecessors, base, derivatives, family members, ordered by signed position. Lineage links come from the model card only.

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

### One population path

`ingest_model` (fetch with a source adapter, `build_model_record`, `apply_record`) is the one way a model enters the network. The phased pipeline (A fetch, B extract, C multi-tier LLM intelligence, D audit and healing, E web summaries), the `model-atlas-ingest` daemon, the LLM vibe and quality-gate layer, and the second ingest-state DB are removed (R40). There is one DB.

### The fleet pull and re-read

The corpus is built by one long-running fleet pull across the nodes (R44, R38). Remote workers run `build_model_record` and *emit* JSONL; only the local reconciler applies it. `reread/` is that flow as a Hamilton DAG (corpus ids, emitted records, local apply, derive, report). After each apply the derive pass recomputes QUALITY, coherence, surprise and significance.

### Update Model

Model data is mostly static. Parameter counts, architectures, and training data don't change post-release. The real "update" is discovering and adding new models, not modifying existing entries.

- Periodic incremental re-pulls: find new models, ingest them through `ingest_model`
- Metric snapshots (`db.record_metric_snapshot`): periodic captures of downloads and likes; velocity (the QUALITY dynamism sign) activates once a model has at least two snapshots over time
- Lineage updates: a new fine-tune links to its base model when its card states it

## 7. Module Map

```
src/model_atlas/
├── server.py              MCP tool definitions (5 tools via FastMCP)
├── query.py               compare(), lineage(); re-exports navigate()
├── query_navigate.py      navigate(): five-factor scoring, κ_sem refine loop
├── query_types.py         Data classes: StructuredQuery, NavigationResult, RefinementGuidance, ...
├── db.py                  SQLite schema, connection, Mode-2 row writers
├── db_queries.py          Read-only helpers, batch readers, is_trusted (the trust fence)
├── db_bootstrap.py        Bootstrap anchors across all 8 banks
├── config.py              Constants: paths, navigate parameters
├── admin.py               Audit-logged canonical-write primitives
├── reconciler.py          The one canonical write owner (line-hash idempotent)
├── aliases.py             Anchor/model alias resolution
├── record.py              ModelRecord: emittable plain data, JSONL round-trip
├── ingest_model.py        build_model_record / apply_record / ingest_model
├── derive.py              Derive pass: QUALITY, coherence, surprise, significance
├── graph.py, significance.py, dynamism.py, quality.py, cross_bank_coherence.py
├── health_audit.py        Read-only health report (python -m model_atlas.health_audit)
├── _formatting.py         Live-HF detail fetch for hf_get_model_detail
├── extraction/
│   ├── deterministic.py   Tier 1: structured fields → positions + metadata
│   ├── patterns.py        Tier 2: regex/heuristics → anchors
│   ├── primitives.py      Shared extraction vocabulary
│   └── pipeline.py        Trusted canonical-item helpers used by ingest_model
├── cards/                 Card reader: read_card → encode (statements → canonical items)
├── kinds/                 Symbolic kind recognition
├── certifier/             Deterministic rule library for proposed anchors
├── reread/                Fleet re-read as a Hamilton DAG
├── evaluation/            Corpus-quality eval
├── wiki/                  Deterministic wiki materializer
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
| `NAVIGATE_MISSING_BANK_PENALTY` | 0.30 | Score for a missing bank position where some candidate carries that bank; neutral otherwise (T-G3a) |
| `NAVIGATE_AVOID_DECAY` | 0.50 | Per-avoided-anchor multiplier in navigate |
| `MAX_CARD_TEXT_LENGTH` | 2000 | Card text truncation (chars) |
| `NETWORK_DB_PATH` | ~/.cache/model-atlas/network.db | The one database |
| `MODEL_CARD_CACHE_DIR`, `MODEL_CARD_TTL` | ~/.cache/model-atlas/model_cards, 24 h | Model card cache location and TTL constants |

The additive-search weights, spreading constants, ingest thresholds, vibe-model settings and phase work directories of the retired pipeline are removed.

## 9. Invariants

1. **No embedded prose.** Model cards are inputs to extraction, not stored artifacts. No prose is stored for a model.
2. **Signed hierarchies on all banks.** Every bank has a zero state and models have signed distances from it.
3. **Anchors are the semantic vocabulary.** Emergent similarity through shared anchors, not opaque embeddings.
4. **Auditable scores.** Every similarity score traces back to specific shared anchors and bank positions.
5. **Source-agnostic.** Same model from different sources occupies the same point in semantic space.
6. **Network is primary, SQL is overflow.** If most data is in the metadata table, something is wrong.
7. **Multiplicative scoring in navigate.** A zero in any component kills the final score — no averaging away bad matches.
8. **IDF-weighted anchors in navigate.** Rare anchors count more than ubiquitous ones.

## 10. Write Discipline and Audit Layer

The database is **bi-modal**: a small canonical reference layer (the four tables above, ground truth) and a larger Mode-2 observation layer (`model_metadata`, `model_anchors`, and the retired audit tables `audit_findings`, `correction_events`, `phase_d_runs`). The discipline boundary runs along this seam.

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
 "field":"<insert>","old":null,"new":{...},"reason":"reconcile: run=f1cdde87"}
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

### 10.3 Health Audit (`src/model_atlas/health_audit.py`)

Read-only weekly health report. Five checks:

1. **Bank orthogonality** — pairwise correlation between bank assignments. Any |r| ≥ threshold means two banks are leaking information into each other.
2. **NULL coverage per bank** — fraction of models with at least one anchor in each bank. Below ~95% suggests under-extraction.
3. **Anchor orphans** — anchors with zero model assignments. Vocabulary debt; either evict or reseed.
4. **Anchor oversaturation** — anchors above 50% prevalence. Loses discriminative power; consider splitting (e.g. `consumer-GPU-viable` → `4GB-vRAM` + `8GB-vRAM`).
5. **Uncited canonical writes** — rows in audit-tracked tables with no corresponding `data/patches.jsonl` entry. Always 0 in a healthy system.

```bash
python -m model_atlas.health_audit            # human report
python -m model_atlas.health_audit --json     # machine-readable
```

### 10.4 Hub-and-Spoke Deployment

Workers run on spoke machines (`macpro`, `homebridge`) and emit JSONL. The hub (this laptop) runs `scripts/sync_and_reconcile.sh` weekly:

1. `rsync` per-host JSONL from `~/model-atlas/data/incoming/<host>/` on each spoke to `data/incoming/<host>/` on the hub.
2. For each pulled file: `reconcile_file()` (idempotent — safe to re-run).
3. `python -m model_atlas.health_audit` — health check after writes.
4. `rotate_audit_log()` — gzip + timestamp the audit log if past 5 MB.

Failure modes are isolated: if a spoke drops, its files just don't arrive; the next sync picks them up. If the reconciler chokes on bad data, the line is logged to `stats.errors` and the rest of the file proceeds.

### 10.5 Sanctioned Exceptions

`.claude/CLAUDE.md` is the registry. Today: **none formally sanctioned**, and none needed: the raw canonical writers (`db.insert_model`, `db.set_position`, `db.add_link`, `db.get_or_create_anchor`) and the legacy phase writers that used them are removed. Canonical tables are written only through `patch_field`, `insert_canonical`, or the reconciler; Mode-2 content goes through `db.link_anchor` / `db.set_metadata`.

New code MUST use `patch_field`, `insert_canonical`, or the reconciler. Discipline is the architecture.
