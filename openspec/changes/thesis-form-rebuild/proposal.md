# Proposal

## Why

ModelAtlas is a thesis before it is a product: a deterministic, information-theoretic search over a
signed semantic network, where *surprise ranks* and *information gain chooses*, and only what is
**knowable** (observed or stated) counts as evidence. A full module + function census (local,
`docs/internal/audit/01-03`), judging every piece against the thesis rather than against green tests
(R39), found that the live engine does not yet embody the thesis cleanly:

- **The live engine still runs the legacy approach in places.** `hf_build_index`'s HuggingFace branch
  populates the atlas through `extract_and_store`/`extract_batch` — no card reader, a truncated card
  summary, **untrusted** rows, and name-prefix link guessing — the exact guesswork the knowable/
  inferable fence exists to prevent. `hf_search_models` routes to a pre-G3 additive scorer.
- **The spine is sharded.** Two search engines, four spreading implementations, three "coherence"
  modules, duplicate trust decisions, three parameter parsers, two benchmark routes, two card fetches,
  a bank list restated four times.
- **The thesis is built but not wired.** `surprise` is recomputed per query though it should be stored;
  `kappa_sem` uses uniform counts, so significance never reaches the refine loop; kind recognition
  (R8), alias seeds, the dynamism metric input, and the card reader's residuals are all computed-and-
  dropped or never called.
- **Dropped concepts still read.** Live search reads `vibe_summary` and the `vibe_e/p/a` axes that
  nothing writes anymore (R32 retired that layer).

Per R40, the fix is not a minimal legacy delete but a full rebuild to the proper thesis form: the
legacy dies entirely, every concern has one correct implementation, and the information-theoretic
thesis is wired end to end. Where patching the old shape cannot reach proper, the piece is killed and
rewritten.

## What Changes

- **One trusted population path.** `hf_build_index`'s HF branch and `hf_search_models` move onto the
  trusted spine (`ingest_model` / `navigate`). `extract_and_store`, `extract_batch`, and
  `infer_relationships` are removed; the card reader becomes the single lineage source (name-prefix
  guessing is dropped as inferred-not-knowable).
- **De-shard to one of each.** Search → `navigate`; spread → the in-memory trust-fenced spine spread,
  porting sparse-wiki §3.2's per-bank activation vector in from the dead `spreading_activation` (both
  SQL walkers removed); coherence → `cross_bank_coherence` (`bank_coherence` retired); trust →
  `is_trusted`; one parameter parser; one benchmark route (`cards/encode`); one card fetch; one
  bank-list constant. Modules doing two jobs are split.
- **Wire the full thesis — the 15-node Hamilton target ingest DAG.** `stored_surprise` +
  `kappa_sem_weights` (so "surprise ranks / gain chooses" is real and significance-weighted); the
  metric-snapshot writer (velocity activates once ≥2 snapshots exist over time); kind recognition (R8)
  into `read_card`; alias seeds; the card residuals and `ModelContext.base_model` carried into
  `ModelRecord`.
- **Remove the vibe product** from live search (`query`/`_formatting`/`navigate` reads of
  `vibe_summary`, `vibe_e/p/a`).
- **Delete the legacy and the dead** (Serena/grep-verified): the phase cluster (`ingest*`, `phase_*`),
  `pagerank`, `gating`, `vibe_axes`, `db_ingest`, `ground_truth`, `certifier/merge_bridge`, `cache`,
  `hierarchy`, `extraction/vibes`, and the ~15 obsolete-green test files that pin the superseded design.
  The ~20 fixtures + `conftest.py` built on the unaudited raw writers
  (`get_or_create_anchor`/`insert_model`/`set_position`/`add_link`) migrate onto `admin`/the reconciler
  first, then those writers are removed.

This change absorbs the open tasks of the `trusted-reextraction-pipeline` change (its groups 6.2/7/8).
The corpus re-read itself (the compute run) remains gated on a separate design review of the
pull/record/compute flow and the owner's go-ahead; it is not part of this change.

## Capabilities

### New Capabilities
- `information-theoretic-ranking`: the single search/ranking behavior — `navigate`'s five bounded
  factors with *stored* surprise and *significance-weighted* κ_sem driving the refine loop, one spine
  spread (incl. sparse-wiki §3.2), one coherence reading, and no LLM-vibe product.
- `legacy-retirement`: the architectural requirement that each concern has exactly one correct
  implementation — no legacy/dead/sharded modules, every canonical write through the audited primitives
  or the reconciler, and no code reading a retired concept.
- `trusted-ingest`: the trusted ingest as the **only** population path (on-demand server tools and the
  fleet batch both route through it), with the full ingest DAG — kind recognition into the card reader,
  the card as the single lineage source, alias-seeded anchor matching, a metric snapshot, and the card
  residuals + `base_model` carried into the record. (Continues the capability path the
  `trusted-reextraction-pipeline` change introduced; no base spec is promoted to `openspec/specs/` yet,
  so this change's delta is ADDED, not MODIFIED.)

### Modified Capabilities
<!-- none: no capability has a promoted base spec in openspec/specs/ to modify -->
_None._

## Impact

- **Code:** `server.py` (rewire `hf_build_index`/`hf_search_models`, drop the vibe hint),
  `extraction/pipeline.py` (legacy half removed, trusted helpers kept), `ingest_model.py`/`record.py`
  (the fuller DAG), `cards/*` (kind presumptions/censors, residuals), `query_navigate.py`/`query.py`/
  `_formatting.py` (stored surprise, κ_sem weights, drop vibe, retire `query.search`), `significance`/
  `cross_bank_coherence` (the spine spread + §3.2 vector), `aliases.py` (seeds), `db.py`/`config.py`
  (metric snapshot, split responsibilities, drop `INGEST_DB_PATH`), `admin`/`reconciler` (fixtures
  migrate onto these).
- **Removals:** the delete-set above + the two live-legacy chains, plus `pyproject` console script and
  ruff/coverage entries for deleted files.
- **Tests:** ~15 obsolete-green files removed; ~20 fixtures + `conftest.py` migrated onto the audited
  writers; new tests for each wired thesis piece.
- **Docs:** `architecture.md` §6 (target) and `DESIGN.md` updated to the rebuilt shape; the census and
  `rulings.md` (R32–R40) are the design record.
- **Dependencies:** none added (Hamilton, Import Linter already present).
- **Build:** cut into dependency-ordered waves of disjoint-file tasks for parallel Haiku-`coder` build,
  one worktree per task, merged as each gate passes (ruff + mypy + pytest both venvs + `lint-imports` +
  `evaluation`).
