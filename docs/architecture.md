# ModelAtlas architecture

A map of the whole codebase. Each module is stated by its one responsibility, what it consumes, what it
produces, and how it composes. Decisions cited as `R<n>` are the rulings in `docs/internal/rulings.md`;
the design rationale is in `docs/DESIGN.md`. The package is `src/model_atlas/`.

ModelAtlas is an MCP server over a navigable semantic network of ML models: each model has a signed
position in each of eight orthogonal **banks** (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY,
LINEAGE, DOMAIN, QUALITY, TRAINING), is linked to **anchors** (shared labelled facets), and to other models
by links. Search is navigation over that network, not keyword lookup.

## 1. The system at a glance

```
 HuggingFace / Ollama
        |
        v
  sources/            fetch one model once  ->  ModelContext (structural ModelInput + card text)
        |
        +--> extraction/deterministic   config.json, safetensors, tags      (OBSERVED / STATED facts)
        +--> extraction/patterns        name / tag / file-list patterns     (tier 2)
        +--> cards/read_card -> encode  card text -> Statements -> canonical items (STATED facts)
        |         (three independent siblings, sharing extraction/primitives)
        v
  record.ModelRecord  (plain data, no connection; one JSONL line)       <- build_model_record
        |
        v
  reconciler          the ONE canonical write owner (line-hash idempotent, audit-logged)
  + Mode-2 writers    db.link_anchor, db.set_metadata (anchors / held metadata)
        |
        v
  canonical DB (SQLite: models, model_positions, model_position_cells, model_links,
                anchors, model_anchors, model_metadata, model_metric_history, model_coherence)
        |
        v
  derive              graph-level evidence, run AFTER the reconciler:
                      significance (graph) + dynamism -> QUALITY position;  coherence readings (stored)
        |
        v
  query_navigate / query / search     five-factor scoring + kappa_sem refine loop
        |
        v
  server              the MCP tools
```

Two write modes govern the picture (R32, R38):

- **Mode 1, deterministic and derived.** Everything that is a fact about the model (observed, stated, or
  derived by a pure re-runnable pass) goes through the reconciler as items. Workers and the fleet *emit*
  JSONL; only the local reconciler applies it.
- **Mode 2, held content.** Un-regenerable external content (Phase-E web summaries, Gemini verdicts,
  `benchmark:*` keys) is kept as held metadata and written by `db.set_metadata` / `db.link_anchor`.

The entry that composes the whole left half for one model is `ingest_model.ingest_model`
(`build_model_record` then `apply_record`). The fleet re-read (P3b) distributes `build_model_record` over
remote nodes and applies the collected JSONL locally.

## 2. Module map

Grouped by layer, lowest first. "Deps" lists the principal intra-package imports.

### 2.1 Vocabulary and pure decisions (no I/O)

| Module | One responsibility | Key symbols | Deps |
|---|---|---|---|
| `config.py` | Constants: paths, limits, scoring parameters | `NETWORK_DB_PATH`, `DEFAULT_*_LIMIT` | none |
| `cell.py` | The four-state mask for one bank's position on one entity | `start`, `intersect`, `is_decided`, `is_conflict`, `entropy_bits` | none |
| `standing.py` | How a claim is held: status, resolution, weakest-link | `Status`, `Resolution`, `Standing`, `weakest`, `accepts` | none |
| `contract.py` | Typed contract for anchor emissions (audit foundation) | `Bank`, `EvidenceType`, `Provenance`, `AnchorEmission`, `CertifiedEmission` | none |
| `record.py` | The emittable record of one model's ingest: plain data, JSONL round-trip (R38) | `ModelRecord`, `to_jsonl`, `from_jsonl` | none |
| `query_types.py` | Data types of the navigational engine | `ParsedQuery`, `SearchResult`, `NavigationResult`, `RefinementGuidance` | none |
| `hierarchy.py` | Anchors as trees inside each bank (depth, ancestors) | `seed_hierarchy`, `ancestors`, `normalized_depth` | db schema |
| `aliases.py` | First-class alias resolution for anchors and models | `resolve_anchor`, `canonicalize_labels`, `resolve_model` | db schema |

### 2.2 Storage and the write owners

| Module | One responsibility | Key symbols | Deps |
|---|---|---|---|
| `db.py` | The SQLite schema, connection, and the low-level row writers | `get_connection`, `init_db`, `insert_model`, `set_position`, `add_link`, `link_anchor`, `supersede_model_anchor`, `set_metadata`, `record_coherence_reading`, `BANKS`, `ZERO_STATES` | `admin`, `aliases`, `db_bootstrap` |
| `db_bootstrap.py` | The bootstrap anchor dictionary | `BOOTSTRAP_ANCHORS` | none |
| `db_queries.py` | Read-only query helpers, batch readers, and the trust fence | `batch_get_positions`, `batch_get_position_cells`, `compute_anchor_idf`, `fetch_coherence_relations`, `is_trusted` | `db` |
| `admin.py` | The audit-logged single-field write primitives for canonical tables | `patch_field`, `insert_canonical`, `ensure_anchor`, `read_audit_log` | none |
| `reconciler.py` | **The one canonical write owner.** JSONL/items to canonical tables, line-hash idempotent; retracts absent card rows | `reconcile_items`, `reconcile_file`, `retract_absent_card_rows`, `is_card_sourced` | `admin`, `db.supersede_model_anchor` |
| `cache.py` | Disk cache of model cards and metadata | `get_cached_model`, `store_card_text` | none |

Rule from `.claude/CLAUDE.md`: new code that mutates canonical tables uses `patch_field`,
`insert_canonical`, or the reconciler. The legacy writers listed in section 4 predate this.

### 2.3 Fetch and extraction (the producers)

| Module | One responsibility | Key symbols |
|---|---|---|
| `sources/base.py` | The source-adapter protocol | `SourceAdapter`, `SourceSearchResult` |
| `sources/context.py` | One model, fetched once: structural facts plus the card | `ModelContext` |
| `sources/huggingface.py`, `sources/ollama.py` | Concrete adapters | `HuggingFaceAdapter`, `OllamaAdapter` |
| `sources/registry.py` | Adapter registry | `register_source`, `get_source`, `list_sources` |
| `extraction/primitives.py` | Shared extraction vocabulary: bank-position and anchor types, param-count parsing (R33) | `BankPosition`, `AnchorTag` |
| `extraction/deterministic.py` | Tier 1: positions and anchors from HF API fields and config metadata; each fact carries a trust basis | `ModelInput`, `DeterministicResult`, `extract` |
| `extraction/patterns.py` | Tier 2: pattern matching on tags, names, file lists | `PatternResult`, `extract` |
| `cards/` | The card reader (see below) | `read_card`, `encode` |
| `extraction/pipeline.py` | **Legacy** orchestrator: extract and store, batch, infer relationships | `extract_and_store`, `extract_batch`, `infer_relationships` |
| `extraction/vibes.py` | **Legacy** tier 3: LLM vibe extraction via Outlines | `VibeExtractor`, `extract_vibe_summary` |
| `extraction/benchmarks.py` | Benchmark table extraction from card text (held content, R11) | `extract_benchmarks`, `derive_benchmark_anchors` |
| `kinds/` | Symbolic kind recognition: class fingerprints, exemplar resemblance, presumption/censor rules (R8, R14) | `fingerprint`, `resemblance`, `apply_kind`, `KindReading` |

`cards/` reads a model card deterministically, with no model in the loop, in this order:

| Module | One responsibility | Key symbols |
|---|---|---|
| `cards/blocks.py` | Markdown structure: front matter and blocks | `split_card`, `line_role` |
| `cards/frontmatter.py` | YAML front matter as direct KNOWN statements | `read_frontmatter` |
| `cards/sections.py` | The authored section table, purpose lookup, admission veto | `section_purpose`, `section_admission` |
| `cards/atoms.py` | Recognised mentions of a structural form | `read_atoms` |
| `cards/units.py` | Contextual objects, one per section | `read_objects` |
| `cards/claims.py` | Closed facet vocabulary and the prose reader of capability claims | `read_claims`, `classify_filler`, `facet_polarity` |
| `cards/statement.py` | One claim, its standing, its admission decision | `Statement`, `admission_code`, `canonical` |
| `cards/read.py` | Entry point: composes the readers into one `CardReading` | `read_card`, `CardReading`, `Residual` |
| `cards/encode.py` | Statements to the atlas's canonical items for the reconciler | `encode`, `predicate_destination` |

### 2.4 Composition: the trusted ingest

| Module | One responsibility | Key symbols | Deps |
|---|---|---|---|
| `ingest_model.py` | Ingest one model: build a record (pure), apply it locally (R38) | `build_model_record`, `apply_record`, `ingest_model`, `IngestReport` | `sources`, `extraction`, `cards`, `reconciler`, `record`, `db` |

`build_model_record(ctx: ModelContext) -> ModelRecord` composes deterministic + patterns + `read_card` and
`encode`, performs no DB write, and can run on a remote worker. `apply_record` runs `reconcile_items`,
`link_anchor` and `set_metadata` locally, and calls `retract_absent_card_rows` so a corrected card
retracts old facts by status change rather than by deletion (T-Enc2, R32).

### 2.5 Derivation (graph-level evidence)

| Module | One responsibility | Key symbols |
|---|---|---|
| `graph.py` | The model graph (lineage, anchors) that significance runs over, trust-fenced | `ModelGraph`, `build_graph`, `load_graph` |
| `significance.py` | Pure reachability measures: coverage, marginal coverage, bridges, bands | `measure_significance`, `reachable`, `marginal_coverage`, `band_of` |
| `dynamism.py` | The QUALITY sign from a model's metric velocity | `velocity`, `dynamism_sign`, `dynamism_of` |
| `quality.py` | QUALITY as a computed position: significance depth x dynamism sign; emitted as reconciler items (R9, R18) | `quality_position_codes`, `compute_quality` |
| `cross_bank_coherence.py` | Cross-bank coherence: a model's banks read together against its neighbourhood (R10, R19-R24) | `decompose`, `coherence_relation`, `coherence_reading`, `coherence_readings`, `spread_expected` |
| `derive.py` | The derive pass: runs graph, significance, dynamism, QUALITY and coherence after the reconciler; stores readings | `derive_evidence`, `DeriveReport` |
| `bank_coherence.py` | Cross-*source* agreement within one bank (Kuramoto order parameter). Distinct from the cross-bank module above (R21) | `order_parameter`, `check_efficiency_coherence` |
| `coherence.py` | Periodic read-only health report of the canonical network | `run_audit`, `CoherenceReport` |

Significance and surprise are derived on read; QUALITY and the per-model coherence readings are computed
once by `derive` and stored (R27, R32), so consumers read them cheaply.

### 2.6 Search and navigation (the consumers)

| Module | One responsibility | Key symbols |
|---|---|---|
| `query.py` | Public engine: search, similar, compare, lineage; re-exports `navigate` | `search`, `similar_to`, `compare`, `lineage` |
| `query_navigate.py` | Navigation: the five-factor scoring and the kappa_sem refinement loop | `navigate`, `bank_score_case`, `surprise_factor`, `coherence_contribution`, `coherence_factor`, `kappa_sem`, `build_refinement_guidance` |
| `spreading.py` | Bellman-Ford spreading activation — **leftover**, live only through the retiring `query.search` | `spread` |
| `spreading_activation.py` | Two-layer spreading activation — **DEAD** (only its test imports it); holds the sparse-wiki §3.2 per-bank vector to salvage into the spine spread | `spread`, `spread_and_summarize` |
| `search/structured.py`, `search/fuzzy.py` | HF-API structured layer and fuzzy string layer for the HF search tools | `search`, `score_models` |
| `_formatting.py` | Response formatting for the MCP layer | `format_network_results`, `format_fuzzy_results` |
| `server.py` | The MCP server and its tools | `hf_search_models`, `navigate_models`, `hf_get_model_detail`, `hf_compare_models`, `search_models`, `main` |

The navigate score is `final = bank_alignment x anchor x seed x coherence x surprise`: five bounded,
neutral-at-1 factors (R26). Bank, anchor and seed are query-match factors, presence-based and not
trust-gated. Surprise (the model's own -log P, ranks) and coherence (a stored per-model reading, lifts only
where coherent disagreement is query-relevant) are evidence factors, gated by the trust fence (R26, R27).
The refine loop picks the question with maximum kappa_sem, the information gain over the live residual,
significance-weighted (R25, R30).

### 2.7 Supporting subpackages

| Module | One responsibility |
|---|---|
| `certifier/` | Answer-certifier: a deterministic rule library (HF fact implies anchor) applied to proposed anchors (`certify`, `rules`); `merge_bridge` serves the legacy Phase C/E merges |
| `evaluation/` | Corpus-quality eval: canonical questions (`cases`), read-only fact predicates (`facts`), runner and diff (`harness`); `python -m model_atlas.evaluation` |
| `wiki/` | Deterministic wiki materializer with provenance: source map (`config`), section extraction, rendering, manifest hashes, drift detection; `python -m model_atlas.wiki` |
| `ground_truth.py` | Validation against reference datasets |
| `gating.py` | Decide when the legacy phases should invoke an LLM |
| `vibe_axes.py` | Osgood EPA axes derived from `vibe_summary` (legacy vibe layer) |

## 3. Layers and contracts

Dependency direction, from the top:

```
server  ->  query / query_navigate / search  ->  db_queries  ->  db
ingest_model  ->  { sources, extraction/deterministic, extraction/patterns, cards }  ->  reconciler  ->  db / admin
derive  ->  { graph, significance, dynamism, quality, cross_bank_coherence }  ->  reconciler  ->  db
```

### Import Linter (`pyproject.toml`, `[tool.importlinter]`, root `model_atlas`)

Three contracts are enforced today:

1. **Independence**: `extraction.deterministic`, `extraction.patterns` and `cards` do not import one
   another. Their shared vocabulary lives in `extraction/primitives.py` (R33).
2. **The reconciler never depends on its callers**: `reconciler` may not import `sources`, `extraction`
   or `cards`.
3. **The fetch layer never writes**: `sources` may not import `reconciler`, `db` or `db_queries`.

Together these give the intended chain sources, then extraction/cards, then reconciler, then db, with the
extractors mutually independent. The chain is the result of these three forbidden/independence contracts,
not a single `layers` contract; the upward direction (db importing the reconciler) is not separately
forbidden.

### The trust fence

`db_queries.is_trusted(reader_version, status="known")` is true iff `reader_version is not None` and
`status != "superseded"` (R36). A legacy row (NULL `reader_version`) was stamped by the old guesswork and
is not evidence until re-read. A row retracted by a re-read card is not evidence either, so a corrected
card cannot leave an old fact standing as independent corroboration. The re-read stamps `reader_version`
only on knowable facts (OBSERVED and STATED); INFERRED facts stay unstamped (R34, R36).

The gate is applied by the evidence consumers (`quality._reread_models`, `graph`,
`cross_bank_coherence.decompose`) and by the surprise and coherence factors of navigate. The query-match
factors read presence and are deliberately not gated, so search keeps working on the legacy corpus (R26).

## 4. The trusted spine and the legacy

The refactor (R1, R2, R32) builds a clean, trusted spine beside a legacy that still runs. The two coexist
today.

### The trusted spine

| Element | What it is | Modules |
|---|---|---|
| **Q** | Significance, dynamism, QUALITY as a computed position | `graph`, `significance`, `dynamism`, `quality` |
| **C** | Cross-bank coherence: decompose, relation, stored readings | `cross_bank_coherence`, `db.record_coherence_reading` |
| **G** | The five-factor search and the kappa_sem refine loop | `query_navigate`, `query_types` |
| **P** | The trusted re-extraction pipeline: `ingest_model` (build then apply), T-Enc2 retraction, the derive pass, the fleet re-read (P3b: JSONL emitted by remote workers, applied by the local reconciler, wired as a Hamilton DAG per R37/R38) | `ingest_model`, `record`, `reconciler`, `derive`, `cards/`, `sources/`, `extraction/{deterministic,patterns,primitives}` |

### The legacy (slated for retirement in Element H)

| Group | Modules |
|---|---|
| Phase pipeline (A to E) | `ingest.py`, `ingest_seed.py`, `ingest_vibes.py`, `ingest_phase_c*.py`, `ingest_phase_e*.py`, `phase_c*_worker.py`, `phase_d_*.py` |
| LLM quality/vibe layer (Mode 2, dropped by R32) | `extraction/vibes.py`, `vibe_axes.py`, `quality_*` and `vibe_*` metadata keys, `_compute_card_quality` in `extraction/patterns.py`, quality extraction in `extraction/deterministic.py` |
| Orchestration | `extraction/pipeline.py`, `scripts/auto_pipeline.py`, `ingest_cli.py`, `gating.py` |
| Orphaned measures | `pagerank.py` (PageRank left navigate in G3c), `phase_d_audit` (`audit_score`) |
| Ingest-progress DB | `db_ingest.py` (no live consumer; collapses into the one DB) |
| Certification | `certifier/` is current for the new inline certification, but `certifier/merge_bridge.py` serves only the legacy merges |

Honest status of the overlap:

- The legacy phase writers (`ingest_phase_c_merge`, `phase_d_heal`/`phase_d_merge`, `scripts/phase_e_postprocess.py`,
  the Phase A/B ingest in `ingest.py` and `ingest_seed.py`) still write canonical tables directly through
  `db.insert_model`, `db.set_position`, `db.add_link`, `db.get_or_create_anchor`. They are pre-existing
  paths, not sanctioned exceptions (`.claude/CLAUDE.md`); new code must not copy them.
- The live corpus is still largely legacy rows (NULL `reader_version`). Until the P3b re-read runs,
  `derive` has little trusted input, QUALITY is mostly absent, and the coherence factor is neutral (R27).
- The live legacy population path is `hf_build_index` → `_build_index_huggingface` → `extract_batch`
  (which loops `extract_and_store` + `infer_relationships`), in `extraction/pipeline.py`. That chain
  still runs tier-3 LLM `vibes` and the card-quality heuristic and writes `vibe_summary` — the Mode-2
  layer R32 drops. `pipeline.py` imports `vibes` at module level and also holds the trusted helpers
  (`_build_canonical_items`, `_certified_anchor_specs`) that `ingest_model` depends on, so it is a
  *mixed* module: its legacy half cannot be removed until `hf_build_index`'s population path is decided
  (fleet re-read vs. on-demand), which is the open pull/record/compute question. The Ollama index path
  was rewired to `ingest_model` in H1.
- Some held content has no regenerating writer in the tree (`web_*`, `gemini_*`, `benchmark:*`) and is
  preserved as Mode-2 content (R32 decision 2).
- The eval ground truth reads legacy `smol_summary`/`vibe_summary` and is to be reworked onto the new
  evidence when those keys are retired (R32 decision 1).

## 5. Entry points

| Entry | Target |
|---|---|
| `model-atlas` | `model_atlas.server:main` (the MCP server) |
| `model-atlas-ingest` | `model_atlas.ingest_cli:main` (legacy phased ingest) |
| `python -m model_atlas.derive` | the derive pass |
| `python -m model_atlas.coherence` | the weekly health audit (read-only) |
| `python -m model_atlas.evaluation` | the corpus-quality eval |
| `python -m model_atlas.wiki` | the wiki materializer |

## 6. Thesis-form rebuild — the target (R40)

A full census (local, `docs/internal/audit/01–03`) graded every module correct-per-thesis, not by
green tests (R39). The verdict: the mess is in the *live* spine, not only the retired phase pipeline.
This project is a thesis first; the rebuild brings every piece to its proper form. The legacy dies
entirely; where patching the old shape cannot reach proper, the piece is killed and rewritten. The
build is one OpenSpec change, cut into disjoint-file tasks for parallel cheap-agent waves (one worktree
per task, merged as its gate passes), the lead holding the thesis.

**One population path.** `hf_build_index`'s HF branch rewires onto `ingest_model`; the legacy
`extract_and_store`/`extract_batch`/`infer_relationships` die. Lineage comes from the card reader, the
single source (name-prefix link guessing is dropped as inferred-not-knowable).

**De-shard to one of each** (the live duplicates the census found): search → `navigate` (retire
`query.search`, rewire `hf_search_models`); spread → the in-memory trust-fenced spine spread, porting
sparse-wiki §3.2's per-bank activation vector from the dead `spreading_activation` (both SQL walkers
die); coherence → `cross_bank_coherence` (retire `bank_coherence`; `coherence.py` is the unrelated
health audit); trust → `is_trusted`; one param-parser; one benchmark route (`cards/encode`); one card
fetch; one bank-list constant. Split the modules doing two jobs.

**Wire the full thesis** (built-but-unconnected today — the 15-node Hamilton target ingest DAG):
`stored_surprise` + `kappa_sem_weights` (surprise ranks / gain chooses, made real); the metric-snapshot
writer (velocity activates once ≥2 snapshots exist over time); kind recognition (R8) into `read_card`;
alias seeds; and the dropped card residuals + `ModelContext.base_model` carried into `ModelRecord`.

**Remove the dropped concepts from live code.** The vibe product (`vibe_summary`, `vibe_e/p/a` reads in
`query`/`_formatting`/`navigate`) goes — a model's character is its signed banks + anchors, not an LLM
sentiment read (R32).

**Delete-set** (verify each DEAD verdict with Serena first; migrate ~20 test fixtures + `conftest.py`
off the unaudited raw writers before removing them): the phase cluster, the LLM vibe/quality layer,
`pagerank`/`gating`/`vibe_axes`/`db_ingest`/`ground_truth`/`merge_bridge`, `cache`/`hierarchy`, and the
obsolete-green tests that pin the superseded design.
