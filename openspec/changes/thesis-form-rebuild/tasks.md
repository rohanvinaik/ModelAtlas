# Tasks

**Build discipline (every task):** built in its own git worktree off `main` by a Haiku `coder` from a
brief derived from the task; the lead verifies and squash-merges one commit per task. **Gate (all
tasks):** `ruff` + `mypy` clean on both venvs; full pytest green on both venvs; `PYTHONPATH=src
lint-imports` 3 contracts KEPT; `python -m model_atlas.evaluation` runs clean (the eval serves the
thesis, R41 — NOT held at 135/143; movement is expected, and where the eval pins an obsolete
expectation it is reworked in Wave 4, not treated as a regression); `git status` shows only the task's
own files (never `.claude/rules/lg_*`). Correctness is judged against the thesis (R32–R41), never a green test (R39);
obsolete-green tests are deleted with their modules.

**Within a wave, tasks touch disjoint files and merge independently; the lead confirms file-disjointness
at dispatch and serializes any pair that shares a file into different waves.**

## 1. Wave 1 — additive thesis-wiring + no-live-dependency deletes (parallel)

- [x] 1.1 Kind recognition into the card reader (R8, D3). Files: `cards/read.py`, `cards/sections.py`,
  `kinds/` (`fingerprint`, `library`, `apply_kind`). Build the kind library once; `read_card` applies
  the recognized kind's presumptions/censors to statement admission; an unrecognized kind reads as
  today. Verify: a recognized-kind card admits/vetoes per its kind (+tests); `kinds/` is imported by
  live code.
- [x] 1.2 Alias seeds (D4). Files: `aliases.py` (+ the seed entry point). Call `seed_anchor_aliases` to
  populate the alias table so `canonicalize_labels` resolves seeded aliases, not only exact labels.
  Verify: two aliased labels resolve to one canonical anchor; exact matching still holds (+test).
- [x] 1.3 Significance-weighting wired — the thesis made real (D5 + §3.2). Files: `derive.py`,
  `significance.py`, `cross_bank_coherence.py`, `query_navigate.py`, `db.py` (store). (a) `derive`
  computes and stores each model's surprise; `navigate`'s surprise factor reads the stored value, not a
  per-query recompute. (b) `derive` computes the significance-weighted mass; `kappa_sem`/the refine loop
  consume it instead of uniform counts. (c) port sparse-wiki §3.2's per-bank activation vector into the
  spine spread (from `spreading_activation` before wave 3 deletes it). Verify: a stored-surprise test; a
  significance count-tie-break test for κ_sem; the §3.2 vector covered; eval holds.
- [x] 1.4 Delete the no-live-dependency legacy cluster + its obsolete tests. Files (confirm no live
  importer at dispatch — closed cluster; `cache`/`hierarchy` confirmed dead): rm `pagerank.py`,
  `gating.py`, `vibe_axes.py`, `ingest.py`, `ingest_seed.py`, `ingest_vibes.py`, `ingest_cli.py`,
  `ground_truth.py`, `ingest_phase_c.py`, `ingest_phase_c_merge.py`, `ingest_phase_e.py`,
  `ingest_phase_e_export.py`, `phase_c_worker.py`, `phase_c1_worker.py`, `phase_c1_extended.py`,
  `phase_c3_worker.py`, `phase_d_audit.py`, `phase_d_expand.py`, `phase_d_heal.py`, `phase_d_merge.py`,
  `phase_d_training.py`, `phase_d_worker.py`, `cache.py`, `hierarchy.py`; the `cache` re-export in
  `__init__.py`; `scripts/auto_pipeline.py`, `scripts/export_phase_e.py`, `scripts/phase_e_*`; and every
  obsolete-green test of a deleted module. Leave the `model-atlas-ingest` console script's `pyproject`
  line for wave 3 (a dangling lazy entry-point breaks nothing). Verify: gate green; nothing live imports
  a deleted module.

- [x] 1.5 Fence correction (R43, emergent): is_trusted requires status KNOWN — inferred (INTERPOLATED) rows stay stamped/retractable but are not evidence. Prerequisite for the re-read.

## 2. Wave 2 — the live rewires + the fixture migration

- [~] 2.1 SUPERSEDED by R44 — hf_search_models/query.search/hf_build_index RETIRE (Wave 3); a clean thin HF-API wrapper replaces the live-HF capability. hf_get_model_detail retired-key filter folds into Wave 3. Original text: one population path — rewire the live tools onto the spine (D1). Files: `server.py`. The HF
  branch of `hf_build_index` ingests each model via `ingest_model(conn, model_id, source=adapter)`
  (drop `extract_batch`); `hf_search_models` serves `navigate` (drop the `query.search` import); remove
  `_find_models_without_vibes`, the `vibes_needed`/`vibes_hint` reply fields, and the stale
  `set_model_vibe` hint. Verify: both tools route through the spine; the HF index writes knowable-stamped
  rows; eval holds (+tests).
- [x] 2.2 Remove the vibe product from live search (D7). Files: `query.py`, `_formatting.py`,
  `query_navigate.py`. Drop the reads of `vibe_summary` and `vibe_e/p/a` and the result fields that
  expose them. Verify: no result carries a vibe field; eval holds (+tests).
- [x] 2.3 (bulk, 274/308) Migrate the test fixtures off the unaudited raw writers (D8). Files: `tests/conftest.py` + the
  ~20 test files that call `get_or_create_anchor`/`insert_model`/`set_position`/`add_link`. Replace with
  `admin.insert_canonical`/`patch_field` or the reconciler, preserving each test's intent. Verify: the
  full suite green on both venvs via the audited writers (this unblocks wave 3's raw-writer deletion).

## 3. Wave 3 — the deletes that wave 2 unblocks (parallel; file-disjoint)

- [x] 3.1 De-shard search/spread/coherence. Files: rm `spreading.py`, `spreading_activation.py`,
  `bank_coherence.py`; trim `query.py` (remove `search` and the navigate-helper re-exports no longer
  needed); rename `coherence.py` (the health audit) to end the name collision and update its importers +
  the `python -m` entry. Delete `test_query.py`, `test_compound_query.py`, `test_score_constraint_mcdc.py`,
  `test_spreading*.py`, `test_bank_coherence.py`. Verify: one search / one spread / one coherence remain;
  gate + eval.
- [x] 3.2 Delete the legacy extraction half. Files: `extraction/pipeline.py` (remove `extract_and_store`,
  `extract_batch`, `infer_relationships` and legacy-only helpers; KEEP `_build_canonical_items`,
  `_certified_anchor_specs`, `_infer_hardware_requirement`, `_utc_iso_z`), rm `extraction/vibes.py`,
  `patterns.py` (remove `_compute_card_quality`); fold the held-benchmark route into `cards/encode` and
  retire `extraction/benchmarks` as a route (keep only what `cards/encode` still imports, if anything).
  Delete the obsolete-green tests (`test_vibes`, `test_benchmarks`, the legacy cases in `test_pipeline`/
  `test_patterns`). Verify: `ingest_model` still imports its trusted helpers; gate + eval.
- [x] 3.3 One-DB collapse + raw-writer removal + pyproject/config cleanup. Files: `db.py` (remove the
  `db_ingest` re-exports and — now that fixtures migrated — the raw `insert_model`/`set_position`/
  `add_link`/`get_or_create_anchor` writers), rm `db_ingest.py`, `certifier/merge_bridge.py` (+ test),
  `config.py` (remove `INGEST_DB_PATH` + the ~14 dead constants), `pyproject.toml` (remove the
  `model-atlas-ingest` console script and the ruff/coverage entries for deleted files). Verify: no live
  code references a removed writer or `INGEST_DB_PATH`; gate + eval.

- [x] Wave 3 executed as 3A-3D (finer cut): 3A retire the legacy search/index surface + query.search (8->5 tools); 3B de-shard spreading/coherence + delete the dead search/ package (coherence.py->health_audit.py); 3C delete the legacy extraction half (pipeline legacy, vibes, benchmarks, _compute_card_quality); 3D one-DB collapse + retire the raw canonical writers + config/pyproject cleanup + audit_score filter + merge_bridge.

## 4. Wave 4 — lead: full-DAG consolidation, integration, acceptance

- [x] 4.1 Consolidate `ingest_model` toward the target DAG (D2) — DONE (2610af5); re-scoped in build: pattern anchors KEPT (they feed the MATCH factors, R26), and the residuals/`base_model` carry is deferred (no consumer yet — issue #2). Files: `ingest_model.py`,
  `record.py`, `db.py` (the metric-snapshot table + audited writer), `extraction/deterministic.py` +
  `patterns.py` (stop emitting the dropped `det_quality`/`pat_lineage`/`pat_base_models`). Carry the card
  residuals and `ModelContext.base_model` into `ModelRecord`; record a timestamped metric snapshot at
  ingest (the dynamism input). Verify: no stage computed-and-dropped; a snapshot is written per ingest;
  gate + eval.
- [~] 4.2 DEFERRED to future work (GH issue #1; Rohan 2026-12-28 "log 4.2 for future work") — the substantive SICP separation is done; this is the marginal remainder (splitting `db.py` schema/writers, etc.). Files: `db.py`, `contract.py`, `config.py`,
  `cards/statement.py` — each separated into its single-responsibility parts with imports updated. Verify:
  gate + `lint-imports` (add a contract if the split warrants one).
- [x] 4.3 Integration + acceptance (lead) — acceptance DONE (b50c740: `tests/test_thesis_acceptance.py`, the full ingest→derive→navigate slice) and docs synced to the rebuilt shape (16309e0). The eval REWORK is deferred into the pull/refresh session (Rohan 2026-12-28), since it can only measure the thesis against a trusted corpus. Run the whole-spec acceptance: `ingest_model` → `derive` →
  `navigate` over a recorded real-model slice reproduces the trusted behavior (trusted positions/links/
  anchors; QUALITY present; surprise stored; no vibe field); the three Import Linter contracts;
  the MCP tool count and docs. **Rework the eval to measure the thesis (R41):** retire the cases pinning
  obsolete expectations (vibe product, legacy `query.search`, legacy QUALITY) and add cases measuring
  thesis-correct behaviour (stored surprise ranks; significance-weighted κ_sem; knowable-only evidence).
  Update `docs/architecture.md` and `docs/DESIGN.md` to the rebuilt shape.
  Mark the absorbed `trusted-reextraction-pipeline` tasks (6.2/7/8) resolved here.

- [x] legacy-retirement completion (2026-12-28, R47): the `legacy-retirement` spec was closed at task-level
  but never verified against its own scenarios — residue remained (the retired `vibe_e/p/a` input fields on
  `StructuredQuery`; the phase-D audit schema + `create/finish_phase_d_run` + audit-finding/correction-event
  accessors in `db.py` with `test_db.py` still pinning them; the empty `search/` dir). Purged via three
  disjoint `coder` tasks (`00c56f1` vibe fields; `48903b0` phase-D schema/accessors/tests + admin Mode-2
  comment; `920bf77` dead phased-ingest scripts + `search/` cruft). The spec's scenarios now verifiably hold;
  gate green (1831 both venvs, mypy 151, 3 contracts). `recertify_corpus.py` held until the pull supersedes
  it; `wiki/` + Wesker kept. Remaining tail: doc-sync of now-false references (architecture.md, DESIGN.md,
  admin.md, the data-model wiki) + the pre-existing config refs to the long-removed `phase_d_worker.py`.
