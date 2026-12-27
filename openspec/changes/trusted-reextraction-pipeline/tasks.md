# Tasks

Build order: setup → fetch → ingest entry → retraction → derive → fleet → fates/collapse → acceptance. The legacy pipeline stays intact throughout; nothing legacy is removed before the new path is demonstrated (Element H, separate). Gate every code task: `ruff` + `mypy` + `pytest -q` on both venvs (`.venv` 3.11, `.venv313` 3.13); Detective on any pure string-decision; `python -m model_atlas.evaluation` must not regress on the legacy corpus until the re-read (it is dormant at 135/143).

## 1. Setup — composition + contract scaffolding

- [x] 1.1 Add `apache-hamilton[visualization]` to the project (`uv add`), synced to both venvs; verify `.venv/bin/python -c "import hamilton"` and `.venv313/bin/python -c "import hamilton"` both import, and `uv.lock`/`pyproject.toml` are updated.
- [x] 1.2 Extract the shared extraction vocabulary into a neutral `extraction/primitives.py` (move `BankPosition`, `AnchorTag`, `_MODEL_TYPE_MAP`, `_PARAM_RANGES`, `_parse_param_from_text` out of `extraction/deterministic.py`), and repoint every importer (`deterministic`, `patterns`, `cards/encode`, and any test) to `extraction.primitives`. Pure move, no behavior change — verify both-venv suites green and ruff+mypy clean. (D3 correction: makes the three extractors truly independent.)
- [x] 1.3 Add the `[tool.importlinter]` contracts to `pyproject.toml` (D3): independence of `extraction.deterministic`/`extraction.patterns`/`cards`; reconciler forbidden from importing `sources`/`extraction`/`cards`; `sources` forbidden from importing `reconciler`/`db`/`db_queries`. NOT a whole-package layers contract (the legacy tree is a mesh). Verify `lint-imports` (with `PYTHONPATH=src`) reports all three contracts KEPT — an empty/"could not read config" run is not a pass.

## 2. P1 — the single fetch (ModelContext)

- [x] 2.1 Define `ModelContext` (a dataclass: the existing `ModelInput` fields + card README text + `cardData.base_model` + `last_modified`) and extend `sources/huggingface.HuggingFaceAdapter.get_detail` to return it from one `model_info` + `config.json` + `README.md` fetch; `ModelInput`'s existing fields unchanged. Verify with a hand test against a recorded `model_info`/card fixture (no live call in the unit gate) that `ModelContext` carries the README text and base_model.

## 3. P2 — the trusted ingest entry

- [x] 3.1 Define `IngestReport` (what the entry wrote: counts/ids of positions, links, anchors, cells, metadata, held items, and retractions) as a typed result.
- [x] 3.2 Write `ingest_model(conn, model_id, *, source) -> IngestReport` in `src/model_atlas/ingest_model.py` (built as a plain legible function; the Hamilton-DAG form is pending the Hamilton-placement decision — likely the fleet orchestration, not this linear per-model entry): fetch (P1) → `extraction/deterministic` items + `extraction/patterns` items + `cards/read_card`→`encode(model_id, reading.statements, captured_at)` items (trusted) + popularity `set_metadata`, all written via the reconciler / audited metadata writer. Remove `pipeline.infer_relationships` from the path (F4). Verify `hamilton` builds the DAG with no dangling node and `lint-imports` still passes.
- [x] 3.3 Fix the stale `encode` doc signature in `docs/` (no-op for tracked docs — the stale `encode(reading)` mentions are only in gitignored internal notes) to the real `encode(model_id, statements, captured_at)`; verify no doc still shows `encode(reading)`.
- [ ] 3.4 Verify by extending the vertical-slice acceptance to a recorded real model: `ingest_model` yields the expected trusted positions/links/anchors/metadata via the reconciler; a sibling-benchmark does not attach; an unresolved span is not zeroed; held content (license/benchmark) lands as metadata, not a position.

## 4. Retraction — T-Enc1b verify + T-Enc2

- [x] 4.1 Verify T-Enc1b: confirm position rows and `model_links` rows written by `encode` carry `reader_version = f"{st.rule.id}:{st.rule.version}"` (not only cell/anchor rows); if missing, add the stamp. Verify `db_queries.is_trusted` returns true on the reader's own position/link output.
- [x] 4.2 Implement T-Enc2 retraction in the write path: re-ingesting a changed card retracts the model's prior positions/links for the affected `source_ref` as an auditable status change (superseded + audit entry), not a hard delete; serialized as a single writer. Verify: re-ingest a changed card → the stale position/link is retracted and does not count as a second fact; the same card ingested twice → one fact, not two.

## 5. Derive pass — graph-level evidence

- [x] 5.1 Write the derive pass (PKGD `derive.py` discipline) as a pure, re-runnable function over the trusted canonical attributes + graph: compute each model's QUALITY position (significance-depth × dynamism-sign, Q4) and its coherence reading (C), writing positions via the reconciler/`set_position` with trust inherited from inputs and the coherence store via `record_coherence_reading`. Return absent (no write) when inputs are insufficient — no fabricated default. Verify on a fixture graph that a model with a significance basis gets the expected QUALITY code and one with none gets no QUALITY position.
- [x] 5.2 Add `--dry-run` (writes nothing) and `--explain <model_id>` (names the significance band, dynamism sign, and QUALITY code that produced the position) modes. Verify both against the fixture.

## 6. P3 — fleet runner + pilot

- [ ] 6.1 Write the corpus re-read runner (`model_atlas.reread`): shard the model list, dispatch `ingest_model` per shard over `squishos-fleet`/clearinghouse, then run the derive pass over the result, merging per-shard receipts into one run report. Verify the sharding + receipt-merge logic with a hand test over a small stub list (no live fleet call in the unit gate).
- [ ] 6.2 Pilot: run `ingest_model` on one real model, record and report the cost-per-item receipt (fetch + extract + write). This is the observation that turns the unobserved new path into a clean path; report the receipt. (The corpus batch itself is task 8.2, owner-gated.)

## 7. P4 — metadata-key fates + one-DB collapse

- [ ] 7.1 Preserve held content: confirm `web_*`, `gemini_*`, `benchmark:*`, and `license` metadata survive the rebuild untouched (no new producer required). Resolve the `benchmark` key-shape question (carry `extract_benchmarks` keeping `benchmark:<name>`, or re-key the card HELD path by name) and verify the chosen shape round-trips. Verify a representative held key is readable after an ingest that does not write it.
- [ ] 7.2 Drop the orphans: remove the standalone `pagerank.py` key write and `audit_score` (no reader — PageRank left navigate in G3c, inline certification supersedes the Phase-D audit). Verify nothing reads them (grep + the suite stays green).
- [ ] 7.3 Collapse to one DB: remove `db_ingest` usage from the new path's reach, drop `config.INGEST_DB_PATH` and the dead-end `db.get_ingest_connection`/`init_ingest_db` re-exports, and update the 3 `tests/test_config.py` assertions. Verify the suite is green and `server.py`/evaluation/the new path never reference the raw store. (Do NOT delete the legacy modules that still use it — that is Element H.)
- [ ] 7.4 Rework the evaluation ground-truth off the dropped LLM keys (`smol_summary`/`vibe_summary`) onto the new trusted evidence. Verify `python -m model_atlas.evaluation` runs on the new ground-truth and reports a number (dormant until the re-read).

## 8. Acceptance — demonstrate the path, then the gated activation

- [ ] 8.1 End-to-end acceptance on `main`: `ingest_model` → derive pass over a small real set reproduces the expected trusted facts + QUALITY positions + coherence store, the Hamilton DAG has no orphan, and `lint-imports` + both-venv gates pass. This is the "demonstrated end-to-end" that gates Element H.

## Workflow follow-up

- **P-build follow-ups (from the parallel P2/T-Enc2 passes), not on the first-re-read path:**
  - Wire `reconciler.retract_absent_card_rows` into `ingest_model` (call it with the card items after reconciling) + a test — the retraction mechanism exists but is not yet fired.
  - Match-readers (`batch_get_positions`/`batch_get_anchor_sets`/`get_anchor_set`/`find_models_by_anchor`/`get_model`) and `compute_anchor_idf` should exclude `status='superseded'` rows — latent until a maintenance re-ingest of a changed card.
  - Derive-side lost-basis retraction: when a model loses its basis, the derive pass re-run should supersede its stale QUALITY position + `model_coherence` rows (derive.py, not T-Enc2's card fence).
  - `patterns.py` basis split: recover the STATED tag-derived facts (e.g. API `pipeline_tag`→CAPABILITY) as trusted, mirroring the deterministic basis tags (currently all pattern output is untrusted — conservative).
  - Pre-existing cell-layering: a known→interpolated move on a still-stated bank leaves the old known cell (batch_get_position_cells prefers known).
  - `encode` LINEAGE stub should be insert-only (it clobbers an existing base model's author/source) — integration gate.

- The corpus-scale re-read (fleet, 50,973 models) runs only on Rohan's explicit authorization (R15), after the P3 pilot receipt — it is the deliberate activation, not a build step. After it, re-run the derive pass and re-check the evaluation against the activated evidence (expected to recover past the dormant 135/143).
- Element H (retire the legacy `phase_*`/`auto_pipeline`/`vibes`/`vibe_axes`/`patterns`-heuristic/`db_ingest` modules) is a separate change, gated on 8.1 demonstrated AND Rohan's word; the live atlas is not switched over without his word.
- Regenerate replacements for the preserved held content (`web_*`, `gemini_*`, `benchmark:*`) in a later upgrade (R32.2).
- The T-Q3 velocity-snapshot cron placement on the fleet (design Open Question) is resolved in the production loop.
