---
generated: true
generated_from: 
  - docs/wiki/extraction-pipeline.md
source_hash: 9529b1490c925efd
spec_hash: ea1290146758166b
file_hash: 08a660cb1569f5dc
materializer_version: "0.2.0"
theory_scope: false
audience: operator
page_id: extraction-pipeline
---

# Extraction Pipeline


# Extraction Pipeline

**Every model enters the semantic network through one trusted ingest: fetch it once, build a record from deterministic readers, apply it through the reconciler, then derive graph-level evidence. No model sits in the loop, and every decision carries provenance.**

---

## Problem Space

Extracting structural information from HuggingFace models is a spectrum of difficulty:

- Architecture type? Read `config.json`. Deterministic.
- Parameter count? Parse the config or the name. Pattern matching.
- "Supports tool-calling"? Read the model card and understand the context. Requires reading prose.

Different facts have different bases. The pipeline keeps them separate: what is *knowable* (observed in a config, or stated in a card) counts as evidence; what is merely *inferable* (a name pattern, a task fallback) is recorded as such and never stands in for evidence.

---

## Core Model

### The Four Stages

```
Fetch   ─── one source adapter fetches one model once  ->  ModelContext
    ↓
Build   ─── Tier 1 deterministic + Tier 2 patterns + the card reader  ->  ModelRecord (no DB write)
    ↓
Apply   ─── reconciler (canonical rows), anchors, metadata, retraction of facts a corrected card dropped
    ↓
Derive  ─── QUALITY, cross-bank coherence, stored surprise and significance
```

`ingest_model` composes the first three for one model and is the one population path. Building a record needs no database connection, so it can run on any node of the fleet; workers *emit* JSONL and only the local reconciler writes.

### Fetch

A source adapter (HuggingFace, Ollama) fetches model metadata, `config.json`, and the model card text once, as a `ModelContext`.

**Output:** {{model_count}} model records in the shipped network.

### Build

Three independent readers, none importing another:

**Tier 1 - Deterministic.** Read `config.json` architectures field → map to ARCHITECTURE bank position. Read parameter count → map to EFFICIENCY position. Each fact carries its trust basis.

**Tier 2 - Pattern matching.** Rules against model names, tags and file lists. "Instruct" in the name → `instruction-following` anchor. "GGUF" in files → `GGUF-available` anchor.

**The card reader.** Reads the model card deterministically, with no model in the loop: front matter, sections, and prose claims become statements, each with a standing (known, interpolated, held). Lineage comes from the card alone. Kind recognition (what class of model this is) supplies presumptions and censors.

Every proposed anchor passes the certifier, a deterministic rule library of HF facts that require or forbid anchors.

### Apply

The record is written locally through the reconciler (line-hash idempotent, audit-logged). A corrected card retracts the facts it no longer states by status change, not by deletion.

### Derive

After the reconciler, the derive pass computes QUALITY (significance depth by dynamism sign), cross-bank coherence readings, and each model's surprise and significance, and stores them. A fact is evidence only if a reader stamped it and its status is known.

---

## Evidence: The Provenance Chain

Every classification decision in the network is auditable:

| Question | Where to look |
|----------|--------------|
| Where did this anchor come from? | `anchors.source` - bootstrap, deterministic, pattern, card_encode |
| How confident is this link? | `model_anchors.confidence` - 1.0 for deterministic, lower for weaker readers |
| Is this fact evidence? | `reader_version` and `status` - stamped and known, else not trusted |
| Who wrote this canonical row, and why? | `data/patches.jsonl` - one line per write, with a sourced reason |

The provenance layer makes the difference between "the system says X" and "the system says X, extracted deterministically from config.json with confidence 1.0." Trust is earned through traceability.

---

## What This Is Not

- **Not an LLM pipeline.** The earlier multi-phase design (LLM summaries, a quality gate, audit-and-heal, web enrichment) is removed. There is no model in the loop.
- **Not centralized.** Remote workers build records and emit JSONL; the local reconciler applies them. No shared database connections during extraction.
- **Not a live lookup.** The network is a frozen record built by a fleet pull and kept current by incremental re-pulls; search reads the stored network, not HuggingFace.

---

## Related Concepts

- [Data Model](Data-Model) - what the pipeline produces
- [Anchor](Glossary#anchor) - how anchor provenance tracks extraction tier
- [System Overview](System-Overview) - where the pipeline fits in the architecture

---

*[← Query Engine](Query-Engine) · [Data Model →](Data-Model)*
