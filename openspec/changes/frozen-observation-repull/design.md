# Design

## Context

See `proposal.md` — Why. The trusted spine (`ingest_model` → `apply_record` → `derive_evidence` →
`navigate`) and the re-read DAG skeleton (`reread/`) are built; `build_model_record` is connection-free
(R38) so remote nodes can already produce records. What is missing is the **acquisition** half: today
`sources/huggingface.py:get_detail` is one `model_info` call plus two file downloads, it swallows failures
(`fetch_config`/`fetch_card` return `None`/`""`), and `reread/nodes.py:corpus_model_ids` can only re-read
the existing `source='huggingface'` rows. The data contract that bounds this work is
`docs/internal/audit/04-hf-data-contract.md` (the mandatory set M1–M15, the capture-for-future set, the
four-state reachability model, and the frozen-observation schema §C.5). R45 fixes the two forks: widen to
the full accessible inventory, and make the frozen raw observation a first-class product.

## Goals / Non-Goals

**Goals**
- A reconstruction of the network from a sealed frozen record that needs **zero** HuggingFace access.
- Acquisition and interpretation as two independently runnable stages, composable into one production run.
- A corpus that can grow (full-inventory discovery + membership policy), with the boundary recorded.
- Faithful observations: reachability recorded, missing ≠ zero, metrics window-labeled.
- Velocity implemented now; the chron accrues its history.

**Non-Goals**
- Downloading model weights in the general pull (file inventories + tensor metadata + configs only).
- Designing the storage engine beyond "plain sharded files + content-addressed artifacts + a manifest"
  until measurement shows it insufficient.
- Changing the navigate scoring, the banks, the certifier's rule set semantics, or the standing/fence
  (only the G1/G2 wiring that makes existing rules/anchors able to fire).
- Adding new trusted graph node types (linked datasets/Spaces/HF-computed lineage) — captured, not admitted.

## Decisions

### D1. Split the remote unit: acquire, then interpret
Today `reread/driver.py:reread_one` does `to_jsonl(build_model_record(source.get_detail(id)))` — fetch and
interpret fused, observation discarded. Split into **`acquire_one(id) → hf-observation`** (fetch →
immutable observation, writes the frozen store) and **`interpret_one(observation) → ModelRecord`**
(`build_model_record` over the frozen observation, no network). *Rationale*: this is the defining criterion
(re-interpret offline). *Alternative rejected*: keep fused — defeats R45.

### D2. The frozen-observation store: plain sharded files + content addressing + a manifest
Observations are compressed immutable records in shards; reusable artifacts (`config.json`, `README.md`)
are content-addressed (`sha256:…`) so an unchanged artifact across refreshes is stored once; a manifest
indexes locations, revisions, checksums, and acquisition status. Schema `model-atlas.hf-observation/1` per
audit-04 §C.5 (record-level provenance incl. the `huggingface_hub` version + call params; a metadata block
verbatim from `model_info`; an artifact block; a reachability block; per-metric window labels). *Rationale*:
Astra — no new DB/service until measurement demands it; the SQLite network stays the only database.
*Alternative rejected*: an observations DB (premature).

### D3. A new `acquisition/` package; the frozen-record writer lives outside `sources/`
The unified HF client wraps `huggingface_hub` 1.4.1 (`model_info(expand=[…])`, `list_models(filter=…,
expand=…)`, `hf_hub_download(revision=sha)`) and owns auth, pagination/discovery, revision resolution,
request budgeting + backoff, and error normalization into reachability states. It has three consumers:
bulk, targeted, live. *Rationale*: one implementation, three uses (Astra §8). The **writer** of the frozen
store sits in `acquisition/` (or `reread/`), **not** in `sources/`, preserving the import contract that
`model_atlas.sources` never imports `reconciler`/`db`. The existing `HuggingFaceAdapter`, `search_models`,
and `_formatting.fetch_from_hf_api` are consolidated onto the one client (audit-04 §A.8 found duplicate
fetch paths).

### D4. Two Hamilton DAGs; SquishOS does placement
Keep Hamilton as the dependency description and use `squishos-fleet schedule` for placement and execution.
- **Acquisition DAG**: discover → resolve_membership → plan_observations → dispatch_acquisition (fleet) →
  verify_and_index → validate_coverage → seal_snapshot.
- **Interpretation DAG**: snapshot_manifest → plan_extraction → dispatch_extraction (fleet) →
  validate_record_coverage → apply_records → derive_evidence → evaluate_and_audit → publish_network.
The `dispatcher` injected into each DAG shards work, submits the remote unit (`acquire_one` /
`interpret_one`) via the clearinghouse (`squishos-compute run auto --wait` / `squishos-fleet clearinghouse
wait`, never a polling loop), and streams back emitted lines + the existing `fleet.schedule.record/1` cost
lines. Workers get the same pinned code/env/reader-version and their assigned inputs; only the local
reconciliation process owns the network DB. *Alternative rejected*: lean entirely on the fleet's own
orchestration — loses Hamilton's dependency description and local write ownership.

### D5. A durable completion ledger gates derive
A persisted ledger records every planned member's disposition (`planned → acquired / confirmed-unavailable
/ excluded / unresolved`), surviving process restarts. `derive_evidence` runs only when no member is
`unresolved` and coverage is verified. *Rationale*: fixes the completion-condition defect (a dispatcher
emitting 40k of 51k must not derive). *Alternative rejected*: the in-memory `seen` set (no recovery; the
current `reconcile_items` path has no persistent idempotency, audit-04 finding).

### D6. Membership is a declared policy, set at the launch review
Discovery enumerates the full accessible inventory; a declared policy predicate admits the full-acquisition
set and is recorded in the release manifest. The **exact** policy (the current ≥5-likes active slice, or
wider — R45 says widen) is fixed at the pre-full-pull launch review, informed by the pilot's cost-per-item
and inventory-size numbers. *Rationale*: the discovery + membership **mechanism** is identical whatever the
threshold, so the value does not change the specs or the task breakdown; it is a launch-time knob.

### D7. Fresh staging DB, generational publication
Build the new network into a freshly initialized DB through the audited write discipline; run one complete
derive; pass the acceptance gates; publish as a new generation (its manifest + audit history), and only
then retire the prior network. *Rationale*: `navigate`'s standing-blind candidate reads mean a rebuild in
place would leave legacy rows in search (audit-04 finding; arch-doc discrepancy). *Alternative rejected*:
in-place re-read.

### D8. The G1–G5 fixes ride the fresh fetch
G1 license from the `license:*` tag / card into the COMPATIBILITY anchors; G2 populate the certifier's
quant fields or retire the inert rules in favour of the tag rules; G4 the four-state reachability replaces
the silent swallow; G5 null-vs-zero in the snapshot; G3 fetch `adapter_config.json` only if `fingerprint`
is wired (deferred otherwise). *Rationale*: the "single coherent pipeline" (his words) must produce a
faithful observation the readers can fully consume.

### D9. The metric snapshot is observation-sourced (surfaced by W2.3)
The per-model metric snapshot that feeds velocity carries the **observation's `captured_at`** — when HF was
observed — never the interpretation time; re-interpreting an old observation must not restamp its metrics
with a recent time (that would break velocity). It also preserves null (unreported ≠ 0) and the window
labels from the observation's `metrics`. So the snapshot is threaded `observation → interpret → record`, not
reconstructed through `ModelInput` (whose `likes or 0` collapses null→0 and drops windows). Concretely:
`interpret_one` builds the record via `build_model_record`, then overrides
`record.metric_snapshot['captured_at']` with `obs.captured_at` (the velocity-critical fix — done in W2.3).
The metric-CONTENT override (null-preserving, window-labeled, sourced from `obs.metadata.metrics`) and the
fuller snapshot schema (`downloads_all_time`) land in Wave 4's temporal task, which reworks
`record_metric_snapshot` accordingly.

## Risks / Trade-offs

- **Shared outbound IP + HF rate/quota across the five nodes** → a shared request budget with backoff and
  rate-limit handling; acquisition concurrency tuned for maximum *sustainable* throughput, measured in the
  pilot, not maximum parallelism.
- **Full-inventory scope is large (HF has ≫51K repos)** → the membership policy bounds full acquisition;
  the pilot cost-per-item × inventory-size report gates the full run at the launch review.
- **Frozen-store size (artifacts)** → content-addressed dedup + compression; weights never pulled; measure
  bytes-per-model in the pilot before committing storage.
- **Determinism across nodes** → pin identical code, environment, and reader version on every node;
  the determinism acceptance gate asserts order-independence.
- **Rolling-window snapshot overlap** (two 30-day snapshots < 30 days apart overlap) → freeze both the
  rolling and the cumulative series and label each; velocity reads like windows (temporal-dynamics spec).
- **Gated repos** need a token whose owner accepted the terms; metadata succeeds unauthenticated but
  artifacts do not → a gated artifact without an accepted token is `unreachable`, recorded, not empty.

## Migration Plan

1. Build acquisition + interpretation + the ledger + the store (no full pull). 2. Pilot one item → a small
representative sample across repo types; report the audit-04 §5 measurements. 3. **Launch review (pause):**
set the membership policy and confirm cost/coverage. 4. Full distributed acquisition → sealed frozen
snapshot. 5. Full interpretation → derive → acceptance gates → publish the new generation (swap the release
`network.db` asset). 6. Activate the chron. **Rollback**: the prior network keeps serving until the new
generation passes acceptance; a failed derive or publication leaves it usable.

## Open Questions

- The exact chron cadences (the daily/weekly/periodic numbers) — operational config; deferrable without
  changing the specs or tasks.
- Whether the first production pull captures `adapter_config.json` and `get_safetensors_metadata`
  (per-tensor) — depends on whether `fingerprint` is wired this phase (G3); deferrable, capture-for-future
  covers freezing them if listed.

## Deferred lead-cleanup (fold into Wave 5 acceptance)

- **Empty-membership guard (W3.2 flagged).** `Ledger.coverage(frozenset()).complete` is vacuously `True` on
  0 admitted (nothing uncovered + `is_complete()` true for an empty run), so an empty corpus would pass the
  derive gate. Make `complete` require `members > 0`, so an empty/misconfigured membership reads INCOMPLETE
  and can never derive or publish. One line in `Ledger.coverage` + a test. Operationally the launch review
  guards it meanwhile; this is the fail-safe. Lead-owned (shared primitive + the acceptance gate's concern).
