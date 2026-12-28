# AGENTS.md

## Scope
- Applies to the entire `model-atlas` repository.
- Follow user instructions first, then this file, then local nested guidance.

## Execution Contract
- Read relevant files before editing.
- Prefer minimal diffs over broad rewrites.
- Avoid behavior changes unless requested or required to fix defects.
- Surface assumptions and risks when information is incomplete.

## Required Validation
- Run the smallest check set that proves the change is correct.
- `uv run ruff check .`
- `uv run pytest -q`
- `uv run mypy` — **no path argument.** A path overrides `files` in
  `[tool.mypy]` and drags in `scripts/`, which has never been in scope and does
  not currently pass. The config is the source of truth for what is checked
  (`src/model_atlas` + `tests`).

## Theory and Context
- Read `CLAUDE.md` and `.claude/rules/theory.md` before deep refactors.
- Keep implementation aligned with: Why signed hierarchies instead of flat categories: A categorical "size" field with values {small, medium, large} can't express proximity.
- If work conflicts with explicit rules, stop and request clarification.

## Key Components

### Write discipline (canonical tables only — `models`, `model_positions`, `model_position_cells`, `model_links`, `anchors`)
- `src/model_atlas/admin.py` — `patch_field()`, `insert_canonical()`, `ensure_anchor()`. Dry-run by default. Every write appends to `data/patches.jsonl`.
- `src/model_atlas/reconciler.py` — `reconcile_file()` for worker JSONL → primitives, idempotent via SHA-256 line hash.
- `src/model_atlas/health_audit.py` — read-only audit: bank orthogonality, NULL coverage, anchor orphans/oversaturation, uncited canonical writes. Run weekly: `python -m model_atlas.health_audit`.
- `src/model_atlas/ingest_model.py` — the one population path: `ingest_model` = fetch, `build_model_record` (pure, no connection), `apply_record` (local write through the reconciler). `derive.py` then computes QUALITY, coherence, stored surprise and significance. `is_trusted` (`db_queries.py`) enforces knowable-only evidence: a row counts only if stamped and status KNOWN (R43).
- `scripts/sync_and_reconcile.sh` — hub-and-spoke sync wrapper: rsync from spokes → reconciler → coherence → audit-log rotate. Idempotent.

### SQL bind-parameter cap (candidate-set queries)
SQLite caps bind parameters per statement (`SQLITE_MAX_VARIABLE_NUMBER`: 32766 since
3.32, 999 on older builds). The corpus is larger than either. **Every `IN (...)` over a
candidate set MUST go through `db.chunked()`** (`src/model_atlas/db_queries.py`,
`SQL_VAR_CHUNK = 900`, sized under the old floor). Chunks are disjoint and cover the
input exactly once, so aggregating callers SUM per-chunk `COUNT(DISTINCT model_id)` —
see the chunked readers in `db_queries.py`. Small fixtures never reach the cap, so this class of bug is
invisible to the suite unless the test builds a set past it: `tests/test_sql_var_chunking.py`
pins the boundary and asserts the raw unchunked query still raises.

### Navigation: sign filters, depth filters, the scalar ranks
A bank position is `[SIGN][DEPTH]`. `StructuredQuery.min_depth` — `{"EFFICIENCY": 2}`
alongside `efficiency=1` — is the depth half, applied by set intersection in
`_nav_candidates`, NOT as a scoring term. Navigation decides who is admissible; the
scored factors (bank · anchor · seed · coherence · surprise) decide what comes first.

**Do not add a depth gradient to `_bank_score_single`.** Alignment is binary because
it is a filter. Rewarding depth in the score folds scale into the ternary alignment
factor and collapses the two questions the architecture separates. An eval assertion
that encoded exactly that mistake (`largest_ranks_first`) was deleted for the same
reason — sort order is not part of the contract, the shape of the window is.

Depth is skipped for a bank at direction 0 (the zero state IS depth 0) or with no
direction; an unsatisfiable depth returns nothing rather than falling back to the
unfiltered corpus. See `docs/navigation.md`.

### Corpus-quality eval (the instrument)
`python -m model_atlas.evaluation` scores canonical questions against the real corpus.
**Run it before and after any corpus or scoring change** — `--baseline` diffs against a
saved run, and baselines live in `data/eval/`. Expectations are named predicates over
recorded facts (`evaluation/facts.py`), not expected model IDs, so they survive corpus
churn; a failure reads `model_id:predicate`. Scoring is per-CHECK, not per-case, so a
small easy case cannot flatter the average.

Size predicates deliberately FAIL on an unknown parameter count rather than passing it —
46% of the corpus has none, and the extractor writes the EFFICIENCY zero state ("~7B")
anyway, so an eval that let unknown pass would hide exactly the defect it exists to find.

`tests/test_evaluation_corpus.py` enforces a floor and skips when the corpus is absent.
The floor catches a collapse; ratchet it up after a real improvement, never down to make
a red run green.

### Anchor aliases (query-boundary resolution)
`navigate()` canonicalizes every anchor mention through `aliases.canonicalize_labels()`
before reading it, so `gguf` finds `GGUF-available`. Two invariants, both test-pinned
(`tests/test_alias_resolution.py`):
1. An unresolvable mention passes through **unchanged**, never dropped — resolution can
   only ADD matches, never widen a query by discarding a constraint it could not read.
2. Two spellings of one anchor collapse to a single label, or the anchor would
   double-count in the IDF-weighted scoring.

`db.init_db()` creates the alias tables (`_ALIAS_SCHEMA`, all `IF NOT EXISTS`). Before
that they existed only via `ensure_alias_schema()`, which nothing called — which is why
the resolver shipped dead from v0.4.0 to v0.4.1 despite the seeded table being in the
corpus. Both the engine and `server._unknown_anchors()` degrade to no-aliases on a
snapshot predating the tables rather than raising.

### Tool surface
- There is no ingest CLI: `ingest_cli`, `ingest` and the `model-atlas-ingest` script are removed. The console script is `model-atlas` (the MCP server).
- MCP tool surface: `src/model_atlas/server.py` (5 tools: `navigate_models`, `search_models`, `hf_get_model_detail`, `hf_compare_models`, `list_model_sources`). When adding/removing tools, update `AGENTS.md`, `README.md`, and `docs/DESIGN.md` in the same change. Verify count with `grep -Rho "@mcp.tool()" src/model_atlas/server.py | wc -l`.

### The refinement loop (`navigate_models` → `refine`)
- `navigate_models` returns a `refine` block beside `results`. Built by
  `build_refinement_guidance()` in `src/model_atlas/query_navigate.py`; serialized by
  `_refine_payload()` in `server.py`. Pure function of the returned window + the query —
  same inputs always give the same guidance.
- **The contract**: `refine.question` names the highest-value unspecified dimension.
  Each option carries an `apply` dict the caller MERGES into the arguments it already
  sent — scalars replace, lists append. Callers must not rebuild the query.
- `question_id` is the stable machine contract; `question` prose is free to change.
  Skeletons live in `QUESTION_TEMPLATES` — declarative, `<slot>`-gapped, same idiom as
  the certifier's `Rule.reason_template`. `render_question()` raises `KeyError` on an
  unfilled slot, so a literal `<bank>` can never reach a payload.
- **Two invariants, both test-pinned** (`tests/test_navigate_refine.py`):
  1. An option must never point outside the window's observed range — answering it
     would return an empty set. Options come from `_axis_options(bank, lo, hi)`.
  2. A bank whose κ_sem is 0 — every counted result in one named bucket — is dropped, not asked about.
- `ranking_degraded: true` ⇔ the query supplied no `prefer_anchors`. `anchor_relevance` then goes constant across every
  candidate that cleared the `require` filter — and on a not-yet-re-read corpus `surprise` and
  `coherence` are neutral too — so the window is FILTERED but not
  ORDERED. This is a real property of the scoring layer, not a warning to paper over.
- `scope_unfiltered: true` ⇔ the query supplied no `require_anchors`. `require_anchors`
  is the ONLY parameter `_nav_candidates()` filters on — bank directions,
  prefer/avoid, and `similar_to` score a set they never shrink — so its absence means
  the candidate set was the entire corpus and `limit` merely truncated the tail.
  Measured on the v0.4.0 asset: no require → 50,906 scored; `require=["Java-code"]`
  → 27. The `unconstrained_query` question is asked BEFORE `ranking_degraded`:
  filtering precedes ordering, and no prefer_anchor can order a field that was never
  narrowed. Its options are the window's own splitting anchors promoted to
  `require_anchors`, so invariant 1 holds for them too.

### Removed legacy write paths
The phase pipeline (`ingest_phase_c_merge.py`, `phase_d_heal.py`, `phase_d_merge.py`, `scripts/phase_e_postprocess.py`, `ingest.py`, `ingest_seed.py`) and the raw canonical writers it used (`db.insert_model`, `db.set_position`, `db.add_link`, `db.get_or_create_anchor`) are removed. Every canonical write goes through `patch_field`, `insert_canonical`, or the reconciler (see `.claude/CLAUDE.md` → Sanctioned write exceptions); do not reintroduce a raw writer.

### Doc map
| Topic | File |
|-------|------|
| Architecture deep dive | `docs/DESIGN.md` |
| Ingest pipeline (`ingest_model`, derive, fleet re-read) | `docs/pipeline.md` |
| Module map and rulings | `docs/architecture.md`, `docs/internal/rulings.md` |
| Audit-logged primitives | `docs/admin.md` |
| Reconciler | `docs/reconciler.md` |
| Coherence audit | `docs/coherence.md` |
| Hub-and-spoke deployment | `deploy/README.md` |
| Persistent-knowledge doctrine | `PERSISTENT_KNOWLEDGE_GROUNDED_DATABASES.md` (external) |

## Handoff Expectations
- Summarize what changed and why.
- Report what was tested and what remains unverified.
