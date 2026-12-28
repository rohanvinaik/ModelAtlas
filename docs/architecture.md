# ModelAtlas architecture

A map of the code as it stands after the thesis rebuild. It says what each part is and how data moves between
the parts, with `module.py:symbol` citations. Package root: `src/model_atlas/`. Design rationale lives in
`docs/DESIGN.md`; rulings cited as `R<n>` are in `docs/internal/rulings.md`.

## The system in one paragraph

ModelAtlas is an MCP server over a navigable semantic network of about 51K HuggingFace models. A model's
identity is its **position in eight signed banks** (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY,
LINEAGE, DOMAIN, QUALITY, TRAINING), plus its **anchors** (a closed vocabulary of labels) and its **links**
(lineage edges to other models). There is one trusted ingest path that populates the network, one navigate
engine that searches it, and one derive pass that computes graph-level evidence over it. Every canonical write
is audit-logged, and every anchor passes the certifier.

```
 source adapter (sources/)  ->  ModelContext
        |
        v   build_model_record (pure, no connection)              apply_record (local write)
 extraction/ + cards/ + certifier/ + kinds/  ->  ModelRecord  ->  reconciler -> admin primitives -> SQLite
                                                  (one JSONL line)                                    |
                                                                                                      v
                        navigate (query_navigate.py)  <-  derive_evidence (derive.py): QUALITY, coherence,
                        served by server.py (5 tools)      surprise, significance
```

## 1. Data model

Schema: `db.py:_SCHEMA`, created by `db.py:init_db` (which also seeds the anchor vocabulary and the alias
tables). Database path: `config.py:NETWORK_DB_PATH` (`~/.cache/model-atlas/network.db`).

**Canonical tables** (`admin.py:CANONICAL_TABLES`): `models`, `model_positions`, `model_position_cells`,
`model_links`, `anchors`. Writes to these go through the write discipline (section 2).

| Table | Holds |
|---|---|
| `models` | `model_id`, `author`, `source`, `display_name`. |
| `model_positions` | One row per (model, bank): `path_sign` in {-1, 0, +1}, `path_depth`, `path_nodes`, `zero_state`, `confidence`, `evidence`, `status`, `resolution`, `reader_version`. |
| `model_position_cells` | The cell layer: per (model, bank, `layer` = known or interpolated), a hex `mask` and a canonical-JSON `warrant`. |
| `model_links` | Lineage edges: `source_id`, `target_id`, `relation` (`fine_tuned_from`, `quantized_from`, `merged_from`, ...), `weight`, standing columns. |
| `anchors` | The closed anchor vocabulary: `label`, `bank`, `category`, `source`. Seeded from `db_bootstrap.py:BOOTSTRAP_ANCHORS` (141 labels); extended only through `admin.ensure_anchor`. |
| `anchor_aliases`, `model_aliases` | Alias to canonical id, case-insensitive (`aliases.py`). |

**Non-canonical tables** (direct writes allowed, not audit-logged per row):

| Table | Holds |
|---|---|
| `model_anchors` | Model-to-anchor assignments with `weight`, `confidence`, standing columns, `warrant`, `reader_version`. Written by `db.py:link_anchor`; retracted by `db.py:supersede_model_anchor`. |
| `model_metadata` | Held content and overflow facts as (`key`, `value`, `value_type`). Written by `db.py:set_metadata`. Derived floats `surprise` and `significance` live here (`significance.py:SURPRISE_KEY`, `SIGNIFICANCE_KEY`). |
| `model_metric_history` | Popularity snapshots (likes, downloads) with `captured_at`; the input to dynamism. `db.py:record_metric_snapshot`, `fetch_metric_history`. |
| `model_coherence` | The coherence store: per (model, bank) a `relation`. `db.py:record_coherence_reading` (whole-set replace per model). |
| `reconciler_processed` | Line hashes already applied (`reconciler.py:_RECONCILER_PROCESSED_SCHEMA`). |
| `phase_d_runs`, `audit_findings`, `correction_events` | Run and audit bookkeeping (`db.py:_PHASE_D_SCHEMA`). |

### The banks and positions

`contract.py:Bank` is the eight-member enum. `db.py:BANKS` and `db.py:ZERO_STATES` give the same eight names and
the semantic origin of each. A position is the tuple `(path_sign, path_depth, path_nodes)`: sign is the pole,
depth the distance from the zero state, nodes the named path. `status` and `reader_version` carry its standing.

### The cell layer

`cell.py` is a pure module (stdlib only). A cell is an int mask OR-ing the states still legal: `POS`, `NEG`,
`ZERO` (a warranted neutral), `SILENT` (the bank does not apply). `start(bipolar)` opens a cell,
`intersect` narrows it, `is_decided`, `is_residual` (two or more states open), `is_conflict` (none left), `sign_of`
and `entropy_bits` read it. A residual is an open degree of freedom, not a default. Masks are stored in
`model_position_cells`.

### The typed emission contract

`contract.py` is the pure type layer. It imports `db_bootstrap` only, and nothing that writes.

- `AnchorEmission`: a proposed anchor. Construction enforces a closed vocabulary (label must be in
  `contract.py:VOCABULARY`, loaded from `BOOTSTRAP_ANCHORS`) and bank consistency (the emission's bank must be
  the vocabulary's bank for that label). Violations fail at construction.
- `EvidenceType`: where evidence lives, in three tiers. Tier 1 structural (`PIPELINE_TAG`, `MODEL_TYPE`,
  `CONFIG_JSON`, `SAFETENSORS_METADATA`, `LIBRARY_NAME`, `LICENSE`, `BASE_MODEL`, `LANGUAGE`, `DATASETS`).
  Tier 2 semi-structural (`TAG_STRING`, `NAME_PATTERN`). Tier 3 inferred (`MODEL_CARD`, `WEB_SOURCE`,
  `LLM_INFERENCE`, `BENCHMARK`, `DERIVED`). `TRUSTED_EVIDENCE` is the structural subset that may veto.
- `Provenance`: `source_type`, `source_ref`, `extractor`. A pointer, never free text.
- `CertificationOutcome`, `CertifiedEmission`, `CertificationResult`: the certifier's verdict types.

### Standing and the trust fence

`standing.py` holds the pure types: `Status` (`known`, `interpolated`, `proposed`; `superseded` is written by
retraction), `Resolution`, `Standing`, and the decisions `weakest` and `accepts`. Rows carry `status`,
`resolution` and `reader_version`.

The fence is `db_queries.py:is_trusted(reader_version, status)`: a row is evidence iff it is stamped
(`reader_version` not NULL) **and** `status == "known"`. A legacy unstamped row, an interpolated row, a proposed
row and a superseded row are all untrusted. The graph, the derive pass and the coherence decomposition read
through this fence (`graph.py:load_graph`, `quality.py:_reread_models`, `db_queries.py:batch_get_warranted_anchor_sets`).

## 2. The write discipline

All canonical writes funnel through two audit-logged primitives in `admin.py`, both dry-run by default
(`apply=False`) and both requiring a non-empty `reason`:

- `admin.py:patch_field(table, key, field, value, reason, *, apply, conn)`: change one field on one existing
  canonical row; the key must match exactly one row.
- `admin.py:insert_canonical(table, row, reason, *, apply, conn)`: insert a new canonical row.
- `admin.py:ensure_anchor(conn, label, bank, *, source, reason)`: get-or-insert an anchor, logging on creation.

Every applied write appends a JSON line to `data/patches.jsonl` (`admin.py:DEFAULT_AUDIT_LOG_PATH`; override with
`MODEL_ATLAS_PATCHES_PATH`, which is required for `:memory:` connections). The log lives outside the database it
audits. `admin.py:rotate_audit_log`, `read_audit_log` and `read_audit_archive` manage and read it.

JSONL ingestion goes through `reconciler.py`. Items have the shape `{op, table, key, row, source_url, host,
captured_at}`.

- `reconcile_file(path, conn, ...)`: reads a file, skips lines whose SHA-256 line hash (first 32 hex chars of the
  raw line bytes, `reconciler.py:_line_hash`) is already in `reconciler_processed`, and applies the rest.
- `reconcile_items(items, conn, *, apply, source_label)`: the in-process variant with no file and no line-hash
  idempotency.
- `_reconcile_one`: if the row is absent it calls `insert_canonical`; if present it calls `patch_field` for each
  differing field, and key columns are never patched.
- `retract_absent_card_rows`: on a re-read, marks a model's prior card-sourced rows `superseded` when the new card
  no longer states them (T-Enc2, R36). `is_card_sourced` recognises the card reader's `reader_version` prefixes.

The raw unaudited writers that predate this discipline are gone (R40). `ingest_model` is the one population path
(section 3). New code that mutates a canonical table must use `patch_field`, `insert_canonical` or the reconciler.

`health_audit.py:check_uncited_canonical_writes` checks the discipline after the fact (section 10).

## 3. The trusted ingest spine

One way a model enters the network: `ingest_model.py:ingest_model(conn, model_id, *, source)` composes three
steps, fetch, `build_model_record`, `apply_record`.

### Fetch: `sources/`

`sources/base.py:SourceAdapter` is the ABC (`name`, `search`, `get_detail`, optional `fetch_config`).
`sources/huggingface.py:HuggingFaceAdapter` and `sources/ollama.py:OllamaAdapter` implement it;
`sources/registry.py` registers them (`register_source`, `get_source`, `list_sources`). `get_detail` returns a
`sources/context.py:ModelContext`: `model_input` (the structural `extraction.deterministic.ModelInput`),
`card_text` (full README, front matter included, or empty), `base_model`, `last_modified`. The fetch layer never
writes (import contract, section 9).

### Build: `ingest_model.py:build_model_record(ctx) -> ModelRecord`

Pure and connection-free (R38): it can run on a remote node where the canonical database is absent. It runs
three independent extractors over the same context and combines them.

1. **Deterministic**: `extraction/deterministic.py:extract` reads HF API fields, `config.json`, safetensors and
   tags into positions, anchors and metadata (Tier 1 evidence).
2. **Pattern**: `extraction/patterns.py:extract` reads name, tag and file-list patterns (Tier 2).
3. **Card**: `cards/read.py:read_card(card_text, presumptions=, censors=)` reads the card into `Statement`s with
   standing (zero model calls); `cards/encode.py:encode` turns admitted statements into reconciler-shaped
   items. `_route_card_items` splits that output into canonical items, held content (to metadata) and facet
   anchors.

Supporting pieces:

- `cards/`: `blocks` (markdown and front-matter split), `frontmatter` (KNOWN statements), `units` (contextual
  objects per section), `sections` (section table and admission veto), `atoms` (structural mentions), `claims`
  (the closed facet vocabulary and the bounded prose reader), `statement` (`Statement`, `admission_code`).
- `kinds/`: kind recognition. `kinds/profiles.py:kind_rules(config)` maps an architecture class to presumptions
  and censors, which `read_card` applies through `kinds/rules.py:apply_kind`. `fingerprint.py` and `library.py`
  hold the class fingerprint and exemplar resemblance.
- `extraction/pipeline.py`: helpers only (`_build_canonical_items`, `_certified_anchor_specs`,
  `_infer_hardware_requirement`); `extraction/primitives.py` holds the shared position and anchor types and
  parameter-count parsing.
- **Certifier**: `_certified_anchor_specs` passes deterministic and pattern anchors through
  `certifier/certifier.py:certify` (below), on the static vocabulary only.

Trust stamping (module docstring of `ingest_model.py`): `reader_version` is set only on knowable facts:
deterministic positions with status KNOWN, deterministic anchors that are not inferred, certifier AUTO_ADDED
anchors, and card facts. Inferred deterministic facts and pattern facts are written unstamped. QUALITY is
derive-only (R35): ingest writes no QUALITY position or anchor. Lineage comes only from the card reader (R34).
Card items are appended last, so a card-stated value wins over an extracted one for the same key.

`record.py:ModelRecord` is a frozen dataclass of plain data: `model_id`, `canonical_items`, `certified_anchors`,
`card_facet_anchors`, `metadata`, `card_encode_output`, `metric_snapshot`. `to_jsonl` / `from_jsonl` round-trip
it as one sorted-key JSON line. This is what lets the fleet build records remotely while only the local side writes.

### Apply: `ingest_model.py:apply_record(conn, record) -> IngestReport`

In order: canonical items through `reconcile_items`; certified anchors then card facet anchors through
`admin.ensure_anchor` plus `db.link_anchor`; metadata rows through `db.set_metadata` (card-held license after
the deterministic one, so the stated one wins); the metric snapshot through `db.record_metric_snapshot` (empty
writes nothing); last, `retract_absent_card_rows` against the card's full encode output.

### The certifier: `certifier/`

`certifier.py:certify(facts, proposed, *, live_vocab, rules)` is pure: no DB, no I/O, no model. Given an `HFFacts`
bundle and proposed `AnchorEmission`s it applies `rules.py:ALL_RULES`, 43 declarative `Rule` objects (39 Tier-1
structural, 4 Tier-2 semi-structural; `RuleTier` also defines `INFERRED`). Rule groups: pipeline tag, model type,
library name, safetensors, quantization, tags, family evidence, code language. A Tier-1 structural fact vetoes a
contradicting inferred emission. Outcomes (`contract.CertificationOutcome`): `CERTIFIED`, `REJECTED` (hard veto),
`DEMOTED` (tier collision lowered confidence), `AUTO_ADDED` (a rule required a label the emitter did not propose),
`WARNING` (soft flag, emission survives).

### The card reader is deterministic

`read_card` fits the card to expected fields in a fixed order (blocks, front matter, objects, body claims, kind
hook) and surfaces what it cannot settle as `Residual`s (`unmodelled_facet`, `unbound_atom`,
`unresolved_section`, `conflict`) instead of guessing. No LLM is involved anywhere in the spine.

## 4. The derive pass

`derive.py:derive_evidence(conn, *, apply=True, explain=None) -> DeriveReport` computes graph-level evidence after
the reconciler. CLI: `python -m model_atlas.derive [--dry-run] [--explain MODEL_ID]`.

1. **Graph**: `graph.py:load_graph` builds a `ModelGraph` of model, publisher (`org:<author>`) and anchor
   (`anchor:<label>`) nodes. Lineage and anchor rows are kept only where `is_trusted` holds. Models connect to each
   other only through lineage edges (`fine_tuned_from`, `quantized_from`, `merged_from`) and through shared anchor
   nodes, so edge count grows with `model_anchors` rows, not quadratically.
2. **Significance**: one `significance.py:measure_significance(graph)` pass computes per model reach kappa
   (`coverage`), lineage reach, activation (`spread_from_core` from `live_core_seed`), `pagerank` and lineage
   articulation points (`articulation_points`). `band_of` turns these and the `GraphStats` percentile cuts into
   a band.
3. **QUALITY**: `quality.py:quality_items_from_significance` emits QUALITY reconciler items for models with a
   basis. `quality_position_codes(band, dynamism_sign, has_basis)` gives depth (the significance band; a dead
   branch is `low`) and sign (`dynamism.py:dynamism_of`, from metric velocity: trending +1, legacy -1, unresolved
   as a POS|NEG residual until two snapshots exist). `quality_depth_layer` marks the depth `known` or
   `interpolated`. The items are applied through `reconciler.reconcile_items`.
4. **Surprise and significance**: `significance.py:surprise` is the sum of corpus idf (`db_queries.py:compute_anchor_idf`)
   over a model's warranted (trusted) anchors; the reach kappa is stored as significance. Both are stored with
   `db.set_metadata` under `SURPRISE_KEY` and `SIGNIFICANCE_KEY`.
5. **Coherence**: `cross_bank_coherence.py:decompose` splits a model into per-bank `BankCell`s with a presence
   state (`presence_state`); `coherence_readings` compares each bank to the model's known neighbourhood and assigns
   a relation by `coherence_relation`: `agree`, `additive` (neighbourhood silent, a standout), `overruled`,
   `unsettled`, or `none`. Stored through `db.record_coherence_reading`. Coherence is read after the QUALITY write,
   because QUALITY is itself a bank.

**Abstention.** The basis set is `quality.py:_reread_models`: models with at least one trusted position outside
QUALITY. A model with no basis gets no QUALITY position; a model with no warranted anchors gets no surprise or
significance; a model outside the basis gets no coherence reading. Nothing is written as a default. On a corpus
not yet re-read the basis set is empty and the whole pass writes nothing.

`apply=False` writes nothing and reports the counts an apply would; its coherence step reads the store without this
run's QUALITY writes, so its relations can differ from an apply's. `explain=<id>` reports one model's band, sign,
basis and QUALITY code and writes nothing.

## 5. The query engine

`query_navigate.py:navigate(conn, StructuredQuery) -> list[NavigationResult]`. `query_types.py:StructuredQuery` is
what the calling LLM fills in: a direction in {-1, 0, +1} per bank, `require_anchors`, `prefer_anchors`,
`avoid_anchors`, `similar_to`, depth bounds, `bank_weights`, `limit`.

**Alias canonicalisation first.** `_canonical` runs every anchor mention through `aliases.py:canonicalize_labels`,
so `gguf` finds `GGUF-available`. An unresolvable mention passes through unchanged. The alias table is seeded in
`init_db` (`aliases.py:seed_anchor_aliases`).

**Candidates by hard filters.** `_nav_candidates` intersects `require_anchors` with one set-intersection leg per
depth-constrained bank (`_depth_constrained_ids`, `_depth_bounded_ids`). It returns nothing if a required anchor
does not exist or a depth constraint admits nothing. Filtering and ranking are separate concerns.

**Five multiplicative factors** (R28): `final_score = bank_alignment * anchor_relevance * seed_similarity *
coherence * surprise_factor(surprise)`.

| Factor | Function | Behaviour |
|---|---|---|
| bank alignment | `_nav_bank_alignment_weighted` (`_bank_score_single`, `bank_score_case`) | Per queried bank: `aligned`, `want_zero`, `warranted_zero` (half credit), `absent` (penalised only on banks some candidate evidences, `NAVIGATE_MISSING_BANK_PENALTY`), `opposed` (`NAVIGATE_OPPOSITION_PENALTY` = 0.05). Per-bank weights act as exponents (`_apply_bank_weights`). |
| anchor relevance | `_nav_anchor_relevance` | idf-weighted share of preferred anchors matched, times `NAVIGATE_AVOID_DECAY ** n_avoided`. 1.0 with no anchor constraints. |
| seed similarity | `_nav_seed_similarity` | idf-weighted Jaccard against `similar_to`'s anchors. 1.0 without a seed. |
| coherence | `coherence_factor` (`coherence_contribution`) | Query-relevant `additive` lifts 0.1 each, `overruled` or `unsettled` lowers 0.1 each, bounded to [0.5, 1.5]. 1.0 with no stored reading. |
| surprise | `surprise_factor` | `1 + 0.5 * s / (s + 5)`, saturating below 1.5; 1.0 at surprise 0. |

The two evidence factors (coherence, surprise) are neutral at 1.0 until the corpus is re-read and the derive pass
has stored readings, so on the legacy corpus they are dormant. The anchor and position reads in `navigate` come
from `db_queries.batch_get_*`, which are standing-blind; only the stored evidence factors depend on the trusted
path (see discrepancies below).

**The refine loop.** `build_refinement_guidance(results, query, idf, corpus_total)` is a pure function of the
returned window and the query. It reports what the query left unsaid: unspecified axes (`_axis_hints`,
`_axis_options` from the observed window) and splitting anchors (`_anchor_hints`). `kappa_sem` ranks a binary
question by information gain (binary entropy of the significance-weighted split, 0 for a universal or absent
anchor); `kappa_sem_buckets` does the multi-way case for axis questions. `_phrase_question` chooses the question
and `render_question` fills a template. `_mark_tie_clusters` names clusters of near-equal scores in the result.
Surprise ranks models; kappa_sem chooses the question.

`query.py` is now small: `compare` (anchor set operations and per-bank deltas, used by `hf_compare_models`) and
`lineage`. `db_queries.py` holds the read helpers; `db_queries.SQL_VAR_CHUNK`-sized `chunked` batches keep every
`IN (...)` under SQLite's bind-parameter cap.

## 6. The MCP surface

`server.py` is a FastMCP server (`uv run model-atlas`, entry `server.py:main`) with exactly **5 tools**
(`grep -Rho "@mcp.tool()" src/model_atlas/server.py | wc -l` gives 5):

| Tool | What it does |
|---|---|
| `navigate_models` | Builds a `StructuredQuery`, calls `navigate`, returns ranked results plus `build_refinement_guidance` output (`_refine_payload`). Reports unknown anchor mentions (`_unknown_anchors`). |
| `hf_get_model_detail` | Full profile from the network (positions, anchors, links, metadata) via `db.get_model`, falling back to the HF API (`_formatting.py:fetch_from_hf_api`). `_surfaced_metadata` filters retired keys (`smol_summary`, `qwen_summary`, `audit_score`, `vibe_*`, `quality_*`); held content is not filtered. |
| `hf_compare_models` | `query.py:compare` over several models. |
| `search_models` | Live-registry discovery through the source adapters (`huggingface`, `ollama`, or `all`). Distinct from `navigate_models`, which is atlas lookup over the stored network. |
| `list_model_sources` | Registered adapters and availability (`sources/registry.py:list_sources`). |

The server never writes the canonical network.

## 7. The fleet re-read

`reread/` runs a corpus re-read as a Hamilton DAG.

- `reread/driver.py:reread_one(model_id, *, source)`: the remote unit. Fetch, `build_model_record`, `to_jsonl`.
  Writes nothing and takes no connection.
- `reread/driver.py:run_reread(conn, *, source, dispatcher, shard_size)`: the local side. Builds a
  `hamilton.driver.Builder().with_modules(nodes)` driver and executes `run_report`.
- `reread/nodes.py`: the five nodes, wired by parameter name:
  `corpus_model_ids(conn)` (every model with `source='huggingface'`) -> `emitted_records(corpus_model_ids, dispatcher)`
  -> `apply_report(emitted_records, conn)` (dedups lines by the same SHA-256 hash, routes `fleet.schedule.record/1`
  cost lines aside, applies each record with `apply_record`) -> `derive_report(apply_report, conn)`
  (`derive.derive_evidence`, once, after every line is applied) -> `run_report`.
- `reread/__init__.py`: the plain-data reports `ApplyReport` and `RereadReport`.

Records are emitted on remote nodes and reconciled locally. The DAG and the remote unit are built and tested;
the production pull/refresh dispatcher that supplies `dispatcher` is future work.

## 8. Module map

Top-level modules (`src/model_atlas/`):

| Module | Responsibility |
|---|---|
| `__init__.py` | Package marker. |
| `config.py` | Paths, cache TTL, navigate constants. |
| `contract.py` | Typed emission contract: `Bank`, `EvidenceType`, `Provenance`, `AnchorEmission`, certification types. Pure. |
| `cell.py` | Four-state mask for one bank cell. Pure. |
| `standing.py` | `Status`, `Resolution`, `Standing`, `weakest`, `accepts`. Pure. |
| `db.py` | Schema, connection, `init_db`, and the non-canonical writers (`link_anchor`, `set_metadata`, `record_metric_snapshot`, `record_coherence_reading`, audit tables). |
| `db_bootstrap.py` | `BOOTSTRAP_ANCHORS`, the seeded vocabulary. |
| `db_queries.py` | Read-only helpers, batch fetches, `compute_anchor_idf`, `is_trusted`. |
| `admin.py` | `patch_field`, `insert_canonical`, `ensure_anchor`, audit-log rotation and reading. |
| `reconciler.py` | JSONL and in-process reconciliation, line-hash idempotency, retraction. |
| `aliases.py` | Alias resolution for anchors and models. |
| `record.py` | `ModelRecord` and its JSONL form. |
| `ingest_model.py` | `ingest_model`, `build_model_record`, `apply_record`, `IngestReport`. |
| `graph.py` | `ModelGraph`, `build_graph` (pure), `load_graph` (trust-gated shell). |
| `significance.py` | Reachability, pagerank, articulation points, significance band, surprise. |
| `dynamism.py` | QUALITY sign from metric velocity. |
| `quality.py` | QUALITY position codes and reconciler items. |
| `cross_bank_coherence.py` | Per-model bank decomposition and coherence readings. |
| `derive.py` | The derive pass and its CLI. |
| `query_types.py` | `StructuredQuery`, `NavigationResult`, `RefinementGuidance` and related types. |
| `query_navigate.py` | `navigate`, factors, refinement loop. |
| `query.py` | `compare`, `lineage`. |
| `server.py` | The 5 MCP tools. |
| `_formatting.py` | HF API fallback for model detail. |
| `health_audit.py` | Read-only coherence audit and its CLI. |

Subpackages:

| Package | Responsibility |
|---|---|
| `sources/` | Fetch adapters (`base`, `huggingface`, `ollama`, `registry`) and `ModelContext`. Never writes. |
| `extraction/` | Deterministic and pattern extractors, shared `primitives`, ingest helpers in `pipeline`. |
| `cards/` | Deterministic model-card reader and `encode` into canonical items. |
| `kinds/` | Symbolic kind recognition: presumptions and censors per architecture class. |
| `certifier/` | Rule-based anchor certification (`certifier.py`, `rules.py`). |
| `reread/` | Hamilton DAG for the fleet corpus re-read. |
| `evaluation/` | Corpus-quality harness: canonical questions (`cases.py`), predicates (`facts.py`), scoring (`harness.py`), CLI (`__main__.py`). Read-only; runs `navigate` as the MCP tool does. |
| `wiki/` | Deterministic doc materializer with provenance (`config`, `extractor`, `renderer`, `manifest`, `drift`); `python -m model_atlas.wiki`. |

## 9. Import contracts

Three `import-linter` contracts in `pyproject.toml` (`[tool.importlinter]`, root package `model_atlas`):

1. **Independence**: `extraction.deterministic`, `extraction.patterns` and `cards` import none of one another. The
   three extractors are sibling readers of the same context; they share only `extraction.primitives`.
2. **Reconciler never depends on its callers**: `model_atlas.reconciler` may not import `sources`, `extraction` or
   `cards`. The reconciler is the one write owner; this is why it restates the card rule families
   (`reconciler.py:CARD_RULE_FAMILIES`) instead of importing them.
3. **The fetch layer never writes**: `model_atlas.sources` may not import `reconciler`, `db` or `db_queries`.

Beyond these three, the layering is by convention and documented in module docstrings: the type layer
(`contract.py`, `cell.py`, `standing.py`) imports nothing that writes, `build_model_record` and `read_card` take no
connection, and the pure decisions in `significance.py`, `quality.py` and `query_navigate.py` are separated from
their thin database shells.

## 10. Gate

Run from the repo root; the project keeps two virtualenvs (`.venv` and `.venv313`), and the checks are run in both.

- `ruff check src/ tests/`
- `mypy` with **no path argument** (the config's `files` is the source of truth; a path drags in `scripts/`).
- `pytest tests/ -q`
- `lint-imports` (3 contracts kept).
- `python -m model_atlas.evaluation`: the corpus-quality score (`--json`, `--save-baseline`, `--baseline` to diff).
- `python -m model_atlas.health_audit`: read-only health report (bank orthogonality, NULL coverage, anchor
  orphans and oversaturation, uncited canonical writes); never modifies the database. See `docs/coherence.md`.

CI (`.github/workflows/ci.yml`) runs ruff, mypy and pytest with coverage via `uv`.

## Discrepancies and caveats found while writing this

- The seeded vocabulary is 141 labels (`len(BOOTSTRAP_ANCHORS)`); the "about 192" figure is not what the code
  seeds. A shipped corpus can carry more through `ensure_anchor`.
- `navigate` is not trust-gated on its candidate reads (`batch_get_positions`, `batch_get_anchor_sets` are
  standing-blind, as the `is_trusted` docstring says). Only graph, derive and coherence read through the fence.
- `query.py` still exists, reduced to `compare` and `lineage`; the search path lives in `query_navigate.py`.
- `query_types.py:StructuredQuery` still declares `vibe_e`, `vibe_p`, `vibe_a`; nothing in `navigate` or
  `server.py` reads them (the vibe product is retired, R32).
- Stale comments remain: `cross_bank_coherence.py` and `db.py` refer to a removed `bank_coherence.py` and to
  `docs/architecture-upgrade.md` (now archived).
- All 43 certifier rules are Tier 1 or Tier 2; `RuleTier.INFERRED` exists but no rule uses it.
