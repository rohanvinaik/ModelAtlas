# Tasks

**Build discipline (every task):** built in its own git worktree off `main` by a Haiku `coder` from a brief
derived from the task; the lead verifies and squash-merges one commit per task. **Gate (all tasks):** `ruff`
+ `mypy` clean on both venvs; full `pytest` green on both venvs; `PYTHONPATH=src lint-imports` 3 contracts
KEPT (the fetch layer never writes — the frozen-store writer lives OUTSIDE `sources/`); `python -m
model_atlas.evaluation` runs clean; `git status` shows only the task's own files (never `.claude/rules/lg_*`).
Correctness is judged against the specs + R45, never a green test. **Within a wave, tasks touch disjoint
files and merge independently.** Data contract: `docs/internal/audit/04-hf-data-contract.md`; design: this
change's `design.md`.

## 1. Wave 1 — the unified client + the observation (foundation; no fleet)

- [x] 1.1 Unified HF client (the one HF-interaction implementation). Wrap `huggingface_hub` 1.4.1:
  `model_info(expand=[…])` covering M1–M15 (incl. `sha`, `gated/private/disabled`, `downloadsAllTime`),
  `list_models(filter=…, expand=…)`, `hf_hub_download(revision=sha)`; own auth, pagination, revision
  resolution, request budgeting + backoff, and error→reachability normalization (`present | absent |
  unreachable | repo-missing`). Consolidate `HuggingFaceAdapter.get_detail`/`search` and
  `_formatting.fetch_from_hf_api` onto it (audit-04 §A.8 duplicate paths). Verify: unit tests for each call
  form and each reachability state (mocked HF); no silent swallow; gate.
- [x] 1.2 Frozen-observation types + schema `model-atlas.hf-observation/1` (pure types, no I/O): the record
  (record-level provenance incl. `huggingface_hub` version + call params; metadata block verbatim;
  artifact block; reachability block; per-metric window labels), null-vs-zero preserved, exact
  serialise/deserialise round-trip. Matches audit-04 §C.5. Verify: round-trip test; a missing count
  round-trips as null, not 0; gate.
- [x] 1.3 The frozen-observation store (writer + reader), OUTSIDE `sources/`: sharded compressed records +
  content-addressed artifacts (`sha256:…`, identical artifact stored once) + a manifest index
  (locations, revisions, checksums, acquisition status). Verify: write→read round-trip; a repeated
  identical artifact dedups; `lint-imports` (store is not in `sources/`); gate.

## 2. Wave 2 — acquire, discover, interpret (needs Wave 1)

- [x] 2.1 `acquire_one(model_id) → hf-observation`: the client → a sealed frozen observation; records
  reachability, null≠zero, window-labeled metrics; a mandatory datum `unreachable` → NOT sealed. Verify: a
  recorded fixture acquires to a valid sealed observation; an unreachable mandatory datum leaves it
  unsealed; gate.
- [x] 2.2 Discovery + membership. Full-inventory discovery over `list_models` (candidates beyond the
  existing table) + a declared membership-policy predicate recorded in the manifest (the boundary knob;
  value set at the launch review, D6). Verify: discovery yields candidates not in the network (mocked
  listing); membership admits per policy; the manifest carries the boundary; gate.
- [x] 2.3 Split the remote unit: `interpret_one(observation) → ModelRecord` via `build_model_record` over
  the frozen observation, no network; `reread_one` retires in favour of acquire+interpret. Verify:
  `interpret_one` over a frozen observation equals `build_model_record` over the equivalent live context
  (determinism); no HF access; gate.

- [x] W-rev (emergent, mid-Wave-2): the frozen-observation record was made faithful to §C.5 — dict-based per-file blocks, verbatim ModelInfo projection, optional sha, companions — so acquire can capture comprehensively (R45). Reworked W1.2/W1.3; D9 recorded (snapshot carries observation-time).

## 3. Wave 3 — the two DAGs, the ledger, the dispatcher (needs Waves 1–2)

- [x] 3.1 The durable completion ledger (`planned → acquired / confirmed-unavailable / excluded /
  unresolved`), persisted across restarts; replaces the in-memory `seen`. Verify: a simulated restart
  repeats no completed work and writes no duplicate metric/audit row; gate.
- [x] 3.2 The acquisition DAG (Hamilton nodes: discover → resolve_membership → plan_observations →
  dispatch_acquisition → verify_and_index → validate_coverage → seal_snapshot) + the `dispatcher` interface
  to `squishos-fleet` (shard; submit `acquire_one`; stream observations + `fleet.schedule.record/1` cost
  lines). Verify: a stub dispatcher drives the DAG to a sealed snapshot over a small set; coverage is
  validated before seal; gate.
- [x] 3.3 The interpretation DAG (snapshot_manifest → plan_extraction → dispatch_extraction →
  validate_record_coverage → apply_records → derive_evidence → evaluate_and_audit → publish_network) +
  harden `reread/` (bind the unused `source` and `shard_size`; derive runs ONLY on verified completion from
  the ledger, never iterator exhaustion). Verify: an incomplete ledger blocks derive; a complete one derives
  over the full set; a fresh-staging DB is built; gate.

- [x] W3.1b (emergent, mid-Wave-3): the ledger gained the ONE shared completion check both DAGs consume — Ledger.acquired(), Ledger.coverage(membership) -> CoverageReport, CorpusIncompleteError (so coverage is not duplicated per DAG).

## 4. Wave 4 — the engine/fetch fixes + temporal + the live wrapper (needs Wave 1; disjoint)

- [x] 4.1 G1 + G5. License read from the `license:*` tag / card front matter into the COMPATIBILITY license
  anchors (the empty `.license` is no longer the source); a missing metric stored as null, never coerced to
  0 or dropped. Files: `extraction/deterministic.py`, the snapshot path in `ingest_model.py`/`record.py`.
  Verify: a `license:*`-tagged model gets its license anchors; a missing count stores null; gate.
- [x] 4.2 G2. Populate the certifier's `param_count_b`/`context_length`/`quantization_level` from the
  observation, OR retire the inert `QUANTIZATION_RULES` in favour of the tag rules. Files:
  `extraction/pipeline.py` (`_certified_anchor_specs`) and/or `certifier/rules.py`. Verify: no declared
  certifier rule is permanently unable to fire (a test asserts every rule family can fire); gate.
- [x] 4.3 Temporal dynamics. Window-labeled metric snapshots (both the rolling `downloads` and the
  cumulative `downloads_all_time` frozen and labeled); `velocity` + the individual / corpus-relative /
  stratified comparisons; cold-start (<2 snapshots) stays the unresolved POS|NEG residual. Files: `db.py`
  (metric-history window labels), `dynamism.py`. Verify: velocity unresolved at <2 snapshots and computed at
  ≥2; windows labeled and not conflated; gate.
- [x] 4.4 The live thin wrapper. `hf_get_model_detail`'s implicit HF fallback becomes an explicit live-access
  option, marked distinct from an atlas read; `search_models` exposes the full `list_models` filter surface
  (R44). Files: `server.py`, the unified client. Verify: a live read is flagged as a live external
  observation; the filter surface is reachable; gate.

- [x] W4-notes (2026-12-28): W4.3 folded in W4.3b (windowed velocity); 4.2 is the standing discipline applied to quant (R46) — trusted finding from the structural config fact, name-pattern stays untrusted/directional. DEFERRED follow-ups (the composition/standing sweep, not Wave-4 scope): corpus-relative/stratified velocity + the chron cadences (dormant until >=2 snapshots); a structural fact upgrading a coinciding name-proposal's trust stamp; recertify's config quant; reading GGUF/quant from the .gguf/safetensors sibling files (per-artifact scope); the gpt-in-gptq substring matcher.

## 5. Wave 5 — lead: acceptance, eval rework, end-to-end

- [x] 5.1 The acceptance gates as runnable checks: acquisition (every planned model accounted for; no failure
  turned into negative evidence), determinism (offline rebuild; order-independence), semantic integrity
  (every canonical mutation audited; no unauthorized QUALITY; standing survives serialization), navigation +
  Jeeves (eval vs baseline with ranking changes explained; refinement questions discriminate; missing/
  superseded/conflicting evidence behave intentionally), operational recovery (interrupted runs resume; a
  failed derive/publish leaves the prior network usable). Verify: the gate suite runs over a fresh-staging
  build of a recorded sample.
- [x] 5.2 The eval rework (R41): retire the cases pinning the retired vibe product / legacy scorer / legacy
  QUALITY; add cases measuring thesis-correct behaviour (stored surprise ranks rare high-information models;
  significance-weighted κ_sem selects the refining question; knowable-only evidence). Verify: `python -m
  model_atlas.evaluation` runs and its cases measure the thesis.
- [x] 5.3 End-to-end acceptance (lead-authored, extends `tests/test_thesis_acceptance.py`): a recorded-sample
  acquire → freeze → interpret → derive → navigate reproduces the trusted behaviour, and the rebuild from
  the sealed frozen record touches no network. Verify: the determinism criterion holds (zero-network
  rebuild) on the sample; gate.

Wave 5 verification (2027-01-02) covered both Hamilton DAGs and the SquishOS batch protocol offline.
`python -m model_atlas.reread` supports independent acquisition and interpretation, a combined run,
and a census tagged with the generation and reader. The tests cover frozen inventory and admission,
revision-pinned seals, incremental manifest indexing, bounded systemic halts, exact applied IDs,
metric history replay, and publication beside the audit and source manifest. The disconnected test
rebuilds a clean network after a later failed capture and removal of the acquisition ledger.
See [the pipeline reference](../../../docs/pipeline.md#3-the-fleet-re-read-reread) for operation.

## Workflow follow-up
<!-- Reference steps that require the actual multi-node pull / compute; outside tracked task progress. -->
- Pilot one item, then a small representative sample across repo types; report the audit-04 §5 measurements
  (requests/bytes/wall-time/CPU/RSS/record-size/apply-time per model).
- **Launch review (the pause before the full pull):** set the membership policy value (D6) and confirm
  cost and coverage against the pilot.
- Full distributed acquisition across the five nodes → sealed frozen snapshot.
- Full interpretation → one derive pass → acceptance gates → publish the new generation (swap the release
  `network.db` asset; update the README's `<release>` + the corpus-size figures left as FILL-AFTER-RE-PULL).
- Activate the chron (metric-only / structural / full-reconciliation cadences; the exact numbers are
  operational config, design Open Questions).
- Mark the absorbed `trusted-reextraction-pipeline` open fleet tasks resolved here.
