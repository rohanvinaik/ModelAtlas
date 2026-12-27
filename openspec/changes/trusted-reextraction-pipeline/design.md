# Design

## Context

See proposal.md — Why. The relevant current-state constraints: a new trusted reader (`cards/read_card`→`encode`→reconciler, built) and `extraction/deterministic`/`patterns` exist and are exercised by tests, but no production entry composes them over the corpus; the legacy `phase_*`/`auto_pipeline`/`vibes` pipeline still produces the live corpus over a two-DB split (`network.db` + `db_ingest`'s raw store). The write discipline is fixed by PKGD (`PERSISTENT_KNOWLEDGE_GROUNDED_DATABASES.md`): reconciler + `patch_field` + append-only audit; workers emit JSONL and never write canonical; provenance is observation / cited source / deterministic derivation. The protected surface (schema, MCP contract, reconciler idempotency+audit, T-A1/T-A2b/T-A3 standing, T-Enc1 gate) does not change. Full decisions are recorded in `docs/internal/rulings.md` R32 and `docs/internal/production-pipeline.md`.

## Goals / Non-Goals

**Goals:**
- One trusted ingest entry and a fleet re-read that activate the dormant Q/C/G evidence.
- Make the pipeline's wiring a fact about the code (Hamilton DAG) and its layering a mechanical check (Import Linter), so no stage is orphaned and no layer imports the wrong way.
- A deterministic, re-runnable derive pass for the graph-level evidence (QUALITY, coherence).

**Non-Goals (design-level boundaries):**
- Retiring the legacy `phase_*`/`auto_pipeline`/`vibes` code — that is Element H, gated on this path being demonstrated end-to-end AND Rohan's word.
- Regenerating replacements for the preserved held content (`web_*`, `gemini_*`, `benchmark:*`) now — deferred to a later upgrade (R32.2).
- Micro-latency. "Efficient" here means coherent, single-owner, fleet-scalable.
- Switching the live atlas over, or deleting anything, without Rohan's word.

## Decisions

**D1. Re-extract, never re-bless.** The re-read has a trusted reader actually re-read each model's raw HF data into fresh positions/anchors stamped with a trusted `reader_version`. *Alternative rejected:* stamping existing legacy rows trusted without re-reading — that relabels untrustworthy data as trusted and defeats the fence (T-A3). This is why the eval recovers: the evidence is genuinely re-derived.

**D2. Hamilton for the pipeline DAG.** `ingest_model`'s composition and the derive pass are expressed as Hamilton nodes — a function's name is the value it produces, its parameters the values it consumes — so the DAG is derived from signatures and a value nothing consumes shows up dangling by construction. *Alternative rejected:* plain-Python call-sequence wiring enforced by review (the orphan risk the owner explicitly named). Dependency added: `apache-hamilton[visualization]` (dataflow orchestration, not ML).

**D3. Import Linter layer contracts.** A `[tool.importlinter]` contract in `pyproject.toml` pins the trusted-path invariants: the sibling extractors `extraction.deterministic`, `extraction.patterns`, and `cards` are independent of one another; the reconciler (the one write owner) never imports its callers (`sources`/`extraction`/`cards`); and `sources` (the fetch layer) never imports the write layer (`reconciler`/`db`). The contract runs in the gate so a convenient cross-import fails CI, not review. *Correction (build finding, P-T1):* the extractors are NOT independent as first written — `patterns` and `cards` both import shared vocabulary (`BankPosition`, `AnchorTag`, `_MODEL_TYPE_MAP`, `_PARAM_RANGES`, `_parse_param_from_text`) that lived in `extraction.deterministic`. Those five symbols are the extraction layer's shared vocabulary, not `deterministic`'s private property; they are extracted to a neutral `extraction/primitives.py` that all three import, which makes the independence true. *Alternative rejected:* layering `deterministic` as a base the others import (keeps a cross-import where `cards` reaches into another extractor's internals) or relying on discipline. A whole-package `layers` contract is NOT used — the legacy tree is a mesh; the contract is scoped to these stable invariants.

**D4. `ingest_model` is a thin composition, not a new primitive (SICP).** `ingest_model(conn, model_id, *, source) -> IngestReport` fetches once (`sources/huggingface.get_detail` → `ModelContext` = `ModelInput` + card README + `cardData.base_model` + `last_modified`), runs the deterministic + patterns + card/encode extractors, and reconciles. It owns only the composition and the report. Each extractor keeps one responsibility; the reconciler stays the one write owner. `pipeline.infer_relationships` is removed (F4).

**D5. QUALITY is a Mode-1 deterministic-derived position; the Mode-2 LLM quality/vibe layer is dropped.** A sub-agent correction matters here: Q4's QUALITY position (significance-depth × dynamism-sign) is a *different quantity on a different channel* from the legacy `quality_score` (an LLM card-gate metadata key). QUALITY becomes a derived Mode-1 position (via D6); `quality_*`, `vibe_summary`, `vibe_a/e/p`, `qwen/smol_summary` are dropped and retired in H. *Alternative rejected:* keep QUALITY as a Mode-2 empirical flag — it is a deterministic derivation from audited attributes, which is the Mode-1 `derive.py` case, and the refactor's thesis is to replace LLM guesswork with computed evidence.

**D6. The derive pass follows the PKGD `derive.py` discipline, post-reconciler.** QUALITY positions and the coherence store are computed by a pure, re-runnable derivation over the trusted canonical attributes and the graph they form, run after the reconciler (PKGD cadence: pull → reconcile → derive). It returns no value when its inputs are insufficient (no fabricated default), and derived trust is inherited from the audited inputs (no separate per-field audit). It carries dry-run and explain modes. *Alternative rejected:* computing/storing evidence inline per-model during ingest — significance and coherence are graph-level and cannot be computed before the whole corpus is re-extracted. (Surprise stays derived-on-read at query time; only QUALITY and coherence are stored by the derive pass.)

**D7. T-Enc2 retraction keyed by `(model_id, source_ref)`, as an auditable status change.** Re-ingesting a changed card retracts the prior positions/links for that `source_ref` by marking them superseded (audit-logged), not by hard delete, so the fact is recoverable and a superseded value cannot be counted as independent corroboration. Serialized as a single writer. *Alternative rejected:* hard delete (untraceable) or keying by `reader_version` (would not retract across reader upgrades for the same source).

**D8. Collapse to one DB.** Drop `db_ingest` and `INGEST_DB_PATH` (+ the 3 `test_config` assertions). A sub-agent confirmed no live consumer — every user is legacy-retiring machinery or its test, and `server.py`/evaluation/the new path never touch the raw store.

**D9. `encode` keeps its real code signature.** `encode(model_id, statements, captured_at)` is the reality; the docs' `encode(reading)` is stale. The caller passes `reading.statements` + `model_id`; the stale doc is corrected. Verify T-Enc1b (that position and link rows, not only cell/anchor rows, carry `reader_version`) before relying on the reader's own output being trusted.

**D10. Metadata-key fate (the full inventory is in P4).** REPRODUCED by `extraction/deterministic` (22 structural keys) or `extraction/patterns` (`supported_languages`, `quantization_level`, `has_chat_template`, `training_datasets`); RECOMPUTED (`inference_hardware_req`); DERIVED (QUALITY via D6); PRESERVED as held content (`web_*`, `gemini_*`, `benchmark:*`, `license`); DROPPED (the Mode-2 LLM quality/vibe keys per D5; `pagerank` and `audit_score` as orphans); ALREADY-REPLACED (`certification_score` → the G3b coherence factor).

## Risks / Trade-offs

- **Dropping the LLM vibe layer breaks the eval ground-truth** (it reads `smol_summary`/`vibe_summary`). → Rework the evaluation's ground-truth onto the new trusted evidence as part of the activation; accepted by the owner (R32.1).
- **Re-read cost is unknown at corpus scale** (50,973 × one `model_info` + `config.json` + `README.md`). → The P3 pilot measures cost-per-item and reports it before any batch; the batch is fleet-dispatched and owner-gated.
- **`benchmark:*` re-keying** — the card HELD path keys items by the bare predicate `benchmark`, while the legacy rows use `benchmark:<name>`. → Preserve the existing legacy rows untouched; whether P carries `extract_benchmarks` (keeping the `:<name>` shape) is a held-content detail that does not change the specs (Open Questions).
- **Hamilton as a new dependency** adds a framework convention. → It is pure dataflow orchestration (no ML, fits the deterministic thesis) and earns its place by making the orphan condition impossible rather than watched-for.

## Migration Plan

1. Build P1–P5 + the derive pass + T-Enc2 behind the new entry, with the legacy pipeline untouched (the new path is additive until demonstrated).
2. Pilot one model; report cost-per-item.
3. Corpus re-read on Rohan's word (R15); run the derive pass; re-check the evaluation against the activated evidence.
4. Only then, Element H retires the legacy, on demonstration + Rohan's word. The live atlas is not switched over without his word.
Rollback: the legacy path remains intact and the canonical schema is unchanged until H, so a failed re-read is re-runnable (idempotent ingest + re-runnable derive) and nothing legacy is removed before the new path is proven.

## Open Questions

- Where the T-Q3 velocity-snapshot cron lives on the fleet — deferred to the production loop; does not affect these specs or tasks.
- Whether P carries `extract_benchmarks` (preserving the `benchmark:<name>` key shape) or the card HELD path re-keys by name — a held-content detail, resolvable during P4 without changing the approach.
