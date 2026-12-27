# Proposal

## Why

The HF-ingest surface is fragmented: a new trusted reader (`cards/read_card` → `encode` → reconciler) and a legacy LLM/vibe/phase pipeline (`scripts/auto_pipeline.py` + `ingest_phase_c/d/e*` + `extraction/vibes`, over a two-DB split) run in parallel, HF is fetched in ~7 places, and canonical tables are written by ~17 modules. The significance/coherence/QUALITY evidence the refactor built (Elements Q and C) is **dormant** because every row in the corpus was read by the old, untrustworthy extraction and is therefore not trusted under the trust fence (T-A3). Nothing wakes that evidence until a trusted reader re-reads the corpus. This change builds the single coherent pipeline that does the re-read — the pivot the whole refactor was aimed at (R15, R32).

## What Changes

- **New single trusted ingest entry** `ingest_model(conn, model_id, *, source) -> IngestReport`: one HF fetch → `extraction/deterministic` + `extraction/patterns` + `cards/read_card`→`encode` → reconciler → one canonical DB, every fact stamped with a trusted `reader_version`.
- **A fleet re-read** of the 50,973-model corpus (pilot one model for cost-per-item, then the corpus on `squishos-fleet`/clearinghouse — never laptop-only), which activates the dormant Q/C/G evidence.
- **A post-reconciler derive pass** (the PKGD `derive.py` discipline): the graph-level derived evidence — the **QUALITY position** (significance-depth × dynamism-sign, Q4) and the **cross-bank coherence store** (C) — computed deterministically from the re-extracted trusted attributes, trust inherited from audited inputs.
- **T-Enc2 idempotent retraction**: re-ingesting a changed card retracts its prior positions/links by `(model_id, source_ref)` as an auditable status change (not a hard delete), so an old fact can't survive a corrected card and be counted as independent corroboration; the same card ingested twice yields one fact.
- **BREAKING (deliberate, owner-stated R32):** QUALITY becomes a Mode-1 deterministic-derived position; the Mode-2 LLM quality/vibe layer (`quality_*`, `vibe_summary`, `vibe_a/e/p`, `qwen/smol_summary`) is dropped (and the code retired in Element H). The eval ground-truth, which reads `smol_summary`/`vibe_summary`, is reworked onto the new evidence.
- **One-DB collapse**: drop the `db_ingest` raw store and `INGEST_DB_PATH` (no live consumer; §design).
- **Preserve** the un-regenerable external held content (`web_*`, `gemini_*`, `benchmark:*`) as Mode-2 held content; **drop** the orphans `pagerank` and `audit_score`.
- **Remove** `pipeline.infer_relationships` (F4 — untrusted lineage guesswork the card's `base_model` already states).
- The legacy `phase_*`/`auto_pipeline`/`vibes` machinery is retired in **Element H**, only after this path is demonstrated end-to-end AND on Rohan's word.

The canonical schema, the MCP query/search contract (`server.py`), the reconciler's line-hash idempotency + audit log, the standing/trust semantics (T-A1/T-A2b/T-A3), and the encode admission/scope/polarity gate (T-Enc1) are **protected** and stay fixed.

## Capabilities

### New Capabilities
- `trusted-ingest`: turning one `model_id` into trusted canonical facts — the single ingest entry composing fetch → deterministic/patterns/card extraction → reconciler → one canonical DB, with `reader_version` trust stamping, idempotent re-ingest, and T-Enc2 retraction.
- `derived-evidence`: the post-reconciler deterministic-derivation pass that computes and writes the graph-level evidence (QUALITY position, coherence store) from audited canonical attributes, pure and re-runnable, trust inherited from its inputs.
- `corpus-reread`: the fleet runner that re-reads the whole corpus through `trusted-ingest` and then `derived-evidence` — pilot-then-batch, cost-per-item receipt, R15-gated.

### Modified Capabilities
<!-- None: OpenSpec was initialized for this change; there are no existing spec files to modify. The MCP query/search contract is protected and unchanged. -->

## Impact

- **New code:** `src/model_atlas/ingest_model.py` (the thin composition entry), the fetch extension on `sources/huggingface.py` (`ModelContext`), the derive pass module, the fleet re-read runner, the T-Enc2 retraction in the write path.
- **Dependencies:** adds Hamilton (`apache-hamilton[visualization]`) for the pipeline DAG and Import Linter (`import-linter`, already a uv tool) for layer contracts; both deliberate (R32).
- **Retired/dropped (this change):** `pipeline.infer_relationships`; `db_ingest`/`INGEST_DB_PATH` + 3 test assertions; the Mode-2 LLM quality/vibe metadata keys. Larger legacy retirement (the `phase_*`/`auto_pipeline`/`vibes` modules) is Element H, gated separately.
- **Evidence activated:** after the re-read, surprise (query-time), the significance graph, QUALITY positions, warranted anchors, and the coherence store are trusted — the Q/C/G factors leave dormancy, and the evaluation is re-checked (expected to recover past the dormant 135/143).
- **Preserved:** `web_*`, `gemini_*`, `benchmark:*` held content; the canonical schema and MCP contract.
