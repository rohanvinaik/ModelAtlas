---
generated: true
generated_from: 
  - docs/wiki/data-model.md
source_hash: 68e23abe2855dac3
spec_hash: 5afa75521a895cf1
file_hash: 4007a174879c5b3f
materializer_version: "0.2.0"
theory_scope: false
audience: operator
page_id: data-model
---

# Data Model


# Data Model

**Six tables, eight [banks](Glossary#bank), ~{{anchor_count}} [anchors](Glossary#anchor), and a flat metadata overflow. Everything queryable. Everything with provenance.**

---

## Problem Space

A database for model discovery could go two ways. A wide table with 65 columns — one for each attribute anyone might want. Or a normalized relational model that separates structure from values. The first is rigid (every new attribute requires a schema migration) and sparse (most models don't have most attributes). The second is flexible but can become a schema archaeology project.

ModelAtlas takes a third path: a **small fixed schema** built around the semantic primitives ([banks](Glossary#bank), [anchors](Glossary#anchor), [links](Glossary#anchor)) with a flat overflow table for everything else. The schema hasn't changed since inception because the primitives are general enough to absorb new information without new tables.

---

## Core Model

### Schema

```sql
models(model_id PK, author, source, display_name)

model_positions(model_id, bank)
    → sign, depth, path_nodes, zero_state

model_links(source_id, target_id, relation)
    → weight

anchors(anchor_id PK, label UNIQUE, bank, category, source)

model_anchors(model_id, anchor_id)
    → weight, confidence

model_metadata(model_id, key)
    → value, value_type
```

### What Each Table Does

**models** — One row per model. The `model_id` is the HuggingFace-style `author/name` identifier. `source` tracks where the model was fetched from (huggingface, ollama, stub).

**model_positions** — [Signed positions](Glossary#signed-position) in each bank. A model can have positions in any subset of the eight banks. `path_nodes` stores the hierarchical labels for models that have sub-categories (e.g., `["decoder-only", "causal-lm"]`).

**model_links** — Explicit model-to-model relationships:

| Relation | Weight | Meaning |
|----------|--------|---------|
| `fine_tuned_from` | 0.9 | Derivative via fine-tuning |
| `quantized_from` | 0.85 | Quantized variant |
| `variant_of` | 0.8 | Official size/instruct variant |
| `same_family` | 0.7 | Shares a model family |
| `predecessor` | 0.6 | Earlier generation |
| `successor` | 0.6 | Later generation |

**anchors** — The [anchor dictionary](Glossary#anchor). Each anchor has a unique label, belongs to one bank, and tracks its `source` provenance (bootstrap, deterministic, pattern, card_encode).

**model_anchors** — The many-to-many link between models and anchors. `weight` scales relevance. `confidence` reflects extraction certainty (1.0 for deterministic, lower for weaker readers).

**model_metadata** — [Overflow](Glossary#overflow-metadata). Key-value pairs for everything that doesn't fit the network structure: SHA hashes, creation dates, raw parameter counts, license strings, benchmark scores, and each model's stored surprise and significance.

### Indices

```sql
model_positions(bank)           -- "all models' EFFICIENCY positions"
model_links(source_id)          -- "what links FROM this model"
model_links(target_id)          -- "what links TO this model"
model_anchors(model_id)         -- "all anchors for this model"
model_anchors(anchor_id)        -- "all models with this anchor"
model_metadata(key)             -- "all models with quality_score"
```

The bidirectional anchor index is critical — "what models share this anchor?" must be fast for [IDF-weighted](Glossary#idf-weighting) similarity computation.

---

## Evidence: Scale

| Metric | Count |
|--------|-------|
| Models | {{model_count}} |
| Bank positions | {{position_count}} |
| Anchors | {{anchor_count_exact}} |
| Model-anchor links | 128,000+ |
| Model-to-model links | {{model_link_count}} |
| Metadata entries | {{metadata_count}} |
| Database size | {{db_size_mb}} |

The entire semantic network fits in a single SQLite file. No external services at query time.

### Provenance

Every position, link and anchor row carries a `reader_version` stamp and a `status` (known, interpolated, superseded). A row counts as evidence only if it is stamped and known. A corrected card supersedes the facts it no longer states rather than deleting them. Every canonical write appends one line, with a sourced reason, to `data/patches.jsonl`.

The schema still holds `phase_d_runs`, `audit_findings` and `correction_events` from the retired audit-and-heal stage; no live ingest path writes them.

---

## What This Is Not

- **Not a wide table.** Eight banks replace 65 columns. New model attributes don't require schema changes.
- **Not a graph database.** SQLite with relational indices. Graph-like traversal happens in Python from batch-loaded data, not in a graph query language.
- **Not append-only.** Positions, anchors, and metadata are updated in place by the reconciler and the derive pass. Provenance is tracked by `reader_version`, `status` and the `data/patches.jsonl` audit log.

---

## Related Concepts

- [Signed position](Glossary#signed-position) — what positions mean
- [Anchor](Glossary#anchor) — the shared vocabulary
- [Extraction Pipeline](Extraction-Pipeline) — how the data gets in
- [Data Distribution](Data-Distribution) — how the database gets to users

---

*[← Extraction Pipeline](Extraction-Pipeline) · [Data Distribution →](Data-Distribution)*
