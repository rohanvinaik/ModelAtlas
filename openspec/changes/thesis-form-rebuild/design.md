# Design

## Context

See `proposal.md` — Why. The current state is mapped in `docs/internal/audit/01-03` (the census) and
`docs/architecture.md` §6 (the target). The governing decisions are `docs/internal/rulings.md` R32–R40;
the thesis is `docs/information-theory.md`. Constraints that shape the approach:

- The trusted spine already exists and is correct: `ingest_model` (`build_model_record` → `apply_record`
  via `ModelRecord`), the reconciler + `admin` audited write primitives, `is_trusted`, `derive`,
  `navigate`'s five factors, `reread/` (the fleet DAG). This change extends and consolidates onto it; it
  does not rebuild it.
- Import Linter holds three contracts (extractor independence; reconciler-not-import-callers; sources-
  not-write). Every task keeps them KEPT.
- The eval (`python -m model_atlas.evaluation`) is the frozen acceptance signal: 135/143 today. It must
  not regress except where a ruling explicitly accepts movement (and then the design says so).
- Correctness is the thesis, not a green test (R39): an existing passing test that pins a retired design
  is obsolete and is deleted/rewritten against R32–R40, never kept because it passes.

## Goals / Non-Goals

**Goals:**
- One correct implementation per concern; the legacy and the dead gone; the thesis wired end to end.
- Every population write knowable-stamped through the trusted path; no untrusted or raw-SQL writes left
  in live code.
- The task-cut is parallel-safe: disjoint files per wave, each task mergeable alone behind the full gate.

**Non-Goals:**
- The corpus re-read compute run (the activation) — gated separately on the pull/record/compute review.
- A deterministic trusted link-derivation to replace `infer_relationships` — future work; this change
  drops name-prefix guessing and uses the card as the sole lineage source, no replacement.
- Velocity itself — only its input (the metric snapshot) is wired now; velocity needs ≥2 snapshots over
  time (the production cadence), so it activates later with no further code.

## Decisions

**D1 — One population path; the card is the only lineage source.** Rewire `hf_build_index`'s HF branch
and `hf_search_models` onto the spine: indexing a model calls `ingest_model(conn, model_id,
source=adapter)`; searching calls `navigate`. `extract_and_store`/`extract_batch`/`infer_relationships`
are deleted. Lineage is only what `read_card` extracts as `base_model`; name-prefix link guessing is
gone. *Why:* a live tool writing untrusted, card-less, name-guessed rows is the fence violation the
project exists to avoid; the spine already produces knowable-stamped rows. *Alt rejected:* keep a
"fast" legacy index for on-demand — rejected, it reintroduces the two-truths problem.

**D2 — The 15-node target ingest DAG.** `build_model_record` is extended to the census's target shape:
fetch → (deterministic + patterns + `read_card` *with kind presumptions/censors*) → `ModelRecord`
carrying canonical items, certified + card anchors, metadata, `card_encode_output`, **the card
residuals**, **`base_model`**, and **a metric snapshot**. Five stages currently computed-and-dropped
(`det_quality`, `pat_lineage`, `pat_base_models`, residuals, `base_model`) are either removed (the first
three — superseded by derive/card) or carried (the last two). *Why:* the Hamilton DAG makes the wiring a
fact; an orphaned stage becomes impossible. The scoped builders stay plain functions; Hamilton composes
at `reread` (R37), and the DAG here is the design artifact that the plain `build_model_record` realizes
node-for-node.

**D3 — Kind recognition wired into the card reader (R8).** `read_card` takes the kind presumptions and
censors from `kinds/` (currently imported by nothing). The kind library is a trusted input built once;
`read_card`'s admission uses it. *Why:* R8 — a model's kind sets what its card may presume; today the
reader runs blind.

**D4 — Alias-seeded anchor matching.** Call `seed_anchor_aliases` so `canonicalize_labels` resolves
synonyms, not just exact labels (sparse-wiki grounding). *Why:* exact-only matching silently shards
anchors that are the same facet under different spellings.

**D5 — `stored_surprise` + `kappa_sem_weights` (the thesis made real).** `derive` computes and stores
each model's surprise (so `navigate` reads it, not recomputes — the docstrings already claim "stored"),
and computes the significance-weighted mass that `kappa_sem` consumes so the refine loop's "gain
chooses" is significance-driven, not count-driven. *Why:* without these two producers the five-factor
engine is a skeleton; with them "surprise ranks, gain chooses" is literally true. These are the two
missing DAG producers the census named.

**D6 — De-shard, one of each.** Search = `navigate` (`query.search` retired, `hf_search_models`
rewired). Spread = the in-memory trust-fenced spine spread (`significance.spread_from_core` /
`cross_bank_coherence.spread_expected`), extended with sparse-wiki §3.2's per-bank activation vector
*ported from the dead `spreading_activation` before it is deleted*; both SQL walkers (`spreading.py`,
`spreading_activation.py`) go. Coherence = `cross_bank_coherence` (`bank_coherence` retired; `order_
parameter` noted for the deferred `magnitude_std`; `coherence.py`, the health audit, is renamed to end
the name collision). Trust = `is_trusted` (`standing.accepts` dropped). One parameter parser
(`extraction/primitives`), one benchmark route (`cards/encode`; `extraction/benchmarks` retired as a
route, held-content logic folded in), one card fetch, one bank-list constant (`db.BANKS`). *Why:* R22
deliberately kept the two spine spreads separate — honored; the SQL walkers are the shards, not those.

**D7 — Remove the vibe product.** Delete the `vibe_summary` / `vibe_e/p/a` reads from `query`,
`_formatting`, `navigate`, and the result shapes that expose them. *Why:* R32 retired the layer; the
signed banks + anchors are the deterministic character.

**D8 — Fixture migration precedes raw-writer deletion.** The ~20 test files + `conftest.py` built on
`get_or_create_anchor`/`insert_model`/`set_position`/`add_link` move onto `admin.insert_canonical`/
`patch_field` or the reconciler first (a dedicated wave-2 task), so wave-3 can delete the raw writers
behind a green gate. *Why:* deleting the writers first would break ~20 suites at once — unmergeable.

**D9 — Delete-set is verified, not assumed.** Each DEAD verdict is confirmed (Serena/grep) at task-spec
time; the key ones (`cache`, `hierarchy`, `spreading_activation`, `bank_coherence`) are already
confirmed. Obsolete-green tests are deleted *with* their modules (R39) — a passing test is not a reason
to keep retired code.

## Wave plan (parallelization)

Dependency-ordered; within a wave, tasks touch disjoint files and merge independently behind the full
gate (ruff + mypy + both-venv pytest + `lint-imports` 3 KEPT + eval 135/143). One worktree per task.

- **Wave 1 — additive thesis-wiring + no-live-dep deletes (parallel):** D3 kind recognition, D4 alias
  seeds, D5 stored_surprise + kappa_sem_weights (derive + navigate read side); port the §3.2 vector into
  the spine spread (D6); delete the unreachable phase cluster modules + their obsolete tests (`pagerank`,
  `gating`, `vibe_axes`, the `phase_*`/`ingest_phase_*`/`ingest`/`ingest_seed`/`ingest_vibes` set not
  reached by `hf_build_index`) + `cache`/`hierarchy`.
- **Wave 2 — the live rewires + the fixture migration (serialized where they share files):** D1 rewire
  `hf_build_index` HF branch + `hf_search_models`; D7 remove the vibe product; D8 migrate fixtures off
  the raw writers; split the two-job modules.
- **Wave 3 — deletes wave 2 unblocks:** `query.search` + the two SQL walkers + `bank_coherence`;
  `pipeline.py`'s legacy half + `extraction/vibes` + `extraction/benchmarks` route + `_compute_card_
  quality`; `db_ingest` + the re-exports + `INGEST_DB_PATH`; the raw writers; `ground_truth` +
  `certifier/merge_bridge`; the `model-atlas-ingest` console script + ruff/coverage entries.
- **Wave 4 — lead:** consolidate `ingest_model` into the full D2 DAG (the metric snapshot + residuals +
  base_model carry), the integration pass, the acceptance, and the docs (`architecture.md`/`DESIGN.md`
  to the rebuilt shape).

## Risks / Trade-offs

- **Eval movement.** Removing the vibe product and `query.search` changes `hf_search_models` output and
  may move the eval; the design budget is to hold 135/143 by routing to `navigate`, and any accepted
  movement is recorded as a ruling before merge (R29 precedent), never silently.
- **Kind recognition cost.** Wiring `kinds/` into `read_card` adds work per card; bounded (the library
  is built once) — measured on the model-card slice before the fleet run.
- **Lineage loss.** Dropping `infer_relationships` loses name-guessed links for cards that do not state
  lineage; acceptable — those links were inferred, excluded from evidence by the fence anyway; the
  trusted-link-derivation remains available as future work.
- **Parallel merge contention.** `server.py`, `ingest_model.py`, `query_navigate.py` are touched by
  several tasks; the wave plan serializes tasks that share a file (they do not run in the same wave).
