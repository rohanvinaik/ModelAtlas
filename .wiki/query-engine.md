---
generated: true
generated_from: 
  - docs/wiki/query-engine.md
source_hash: bcf006ac32378a11
spec_hash: 41ac3796d7230dc1
file_hash: 6517972513f96b42
materializer_version: "0.2.0"
theory_scope: false
audience: operator
page_id: query-engine
---

# Query Engine


# Query Engine

**`navigate_models` scores the entire model space with five multiplicative factors — bank alignment, anchor relevance, seed similarity, coherence, and surprise — using a handful of batched indexed SQL queries. Every score traces back to named components. Nothing is a black box.**

---

## Problem Space

A scoring function for model discovery has competing requirements. It must handle multiple dimensions simultaneously (efficiency AND capability AND compatibility). It must express direction, not just match ("toward smaller," not "is small"). It must be transparent — users need to understand why a result ranked where it did.

Averaging across dimensions fails: a model that perfectly matches capability but completely fails efficiency scores 0.5, which looks plausible but isn't. Embedding similarity is opaque. Boolean filters are too rigid.

`navigate_models` uses multiplicative scoring to solve all three.

---

## Core Model

### The Scoring Factors

```
final_score = bank_alignment × anchor_relevance × seed_similarity × coherence × surprise_factor
```

The three query-match factors (bank, anchor, seed) are in [0, 1] and filter; `coherence` and `surprise` are bounded evidence lifts around 1.0, neutral until the corpus is re-read (T-A3). The product means any zero kills the score. This is deliberate — see [Navigation Geometry](Navigation-Geometry) for why.

### Bank Alignment

For each [bank](Glossary#bank) where the caller specifies a direction (-1, 0, or +1):

| Condition | Score | Reasoning |
|-----------|-------|-----------|
| Direction = 0 | `1 / (1 + |position|)` | Want zero: penalize distance from origin |
| Model aligned with direction | `1.0` | On the right side |
| Model at zero | `0.5` | Neutral — not wrong, not aligned |
| Model opposed | `0.05` | Wrong side: flat floor (`NAVIGATE_OPPOSITION_PENALTY`), no distance decay |

Scores are **multiplied** across all specified banks. Omitted banks contribute 1.0 (neutral). Missing bank position on a model → 0.3 penalty where some candidate carries that bank, else neutral (T-G3a).

### Anchor Relevance

Three [anchor](Glossary#anchor) lists with different treatments:

**require** — Hard SQL pre-filter. Models must have ALL required anchors. Missing any → excluded before scoring. This runs as `SELECT ... HAVING COUNT(DISTINCT anchor_id) = N`, eliminating non-candidates at the database level.

**prefer** — [IDF-weighted](Glossary#idf-weighting) overlap:
```
score = sum(IDF[matched]) / sum(IDF[all preferred])
```
Rare anchors count more. `proof-assistant` (12 models) contributes ~50x more than `decoder-only` (17K models). This falls directly out of information theory.

**avoid** — Penalty. Each avoided anchor present halves the score:
```
score = 0.5 ^ count_of_avoided_present
```

### Seed Similarity

When `similar_to` specifies a model, IDF-weighted Jaccard between the seed's anchor set and each candidate's:

```
similarity = sum(IDF[shared anchors]) / sum(IDF[all unique anchors])
```

Standard Jaccard treats all anchors equally. IDF weighting means sharing a rare anchor matters more than sharing a common one. See [Emergent Similarity](Emergent-Similarity).

---

## Evidence: Batched Queries

The scoring pipeline runs a handful of batched indexed queries:

1. **Pre-filter** on required anchors — `SELECT model_id FROM model_anchors WHERE anchor_id IN (...) GROUP BY model_id HAVING COUNT(DISTINCT anchor_id) = N`
2. **Batch positions** — one query loads all candidate [signed positions](Glossary#signed-position) across all banks
3. **Batch anchors** — one query loads all candidate anchor sets
4. **Batch authors** — one query loads display metadata
5. **Warranted anchors** — one batched read loads each candidate's warranted anchor set, for the surprise factor (T-G1)
6. **Coherence relations** — one batched read loads each candidate's stored coherence reading (T-G3b)
7. **Seed set** — when `similar_to` is given, one read loads the seed model's anchor set

Then: scoring is arithmetic on in-memory Python dicts. No per-model queries. No N+1 patterns.

**Performance consequence:** A handful of batched indexed queries instead of 18K individual `get_model()` calls. The database does set operations; Python does multiplication.

### IDF Cache

IDF values are computed once per anchor at module load: `log(N / count)` where N is total model count. Cached at module level. Invalidated after index builds.

---

## What This Is Not

- **Not a recommendation engine.** No user modeling, no collaborative filtering. Scoring is a pure function of model properties and query parameters.
- **Not approximate.** Every model in the candidate set is scored exactly. There's no ANN index, no sampling, no top-K approximation before scoring.
- **Not a live search.** `navigate_models` reads the stored network and never queries HuggingFace. `search_models` is a separate, thin live-registry discovery tool; it does not rank by the network's geometry.

---

## Related Concepts

- [Bank alignment](Glossary#bank-alignment) — how positions become scores
- [IDF weighting](Glossary#idf-weighting) — the information-theoretic foundation
- [Navigation Geometry](Navigation-Geometry) — why multiplicative, why movement
- [Signed Hierarchies](Signed-Hierarchies) — the coordinate system being scored against

---

*[← System Overview](System-Overview) · [Extraction Pipeline →](Extraction-Pipeline)*
