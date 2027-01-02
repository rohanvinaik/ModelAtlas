# Pipeline Reference — the trusted ingest

Technical reference for how a model enters the ModelAtlas network. There is one population path, `ingest_model`, and one derivation pass after it. The earlier multi-phase pipeline (Phases A to E: the ingest daemon, the C1/C2/C3 LLM summary and quality-gate workers, the D audit-and-heal stage, the E web-enrichment stage, the second ingest-state DB, and the `model-atlas-ingest` console script) is removed (R40, Waves 1 to 4). Its history is in git; nothing in the tree runs it.

| Stage | Module | What it does | LLM? |
|-------|--------|--------------|:----:|
| **Fetch** | `sources/` | One source adapter fetches one model once and returns a `ModelContext`: structural facts plus the card text. | no |
| **Build** | `ingest_model.build_model_record` | Read the card and typed fields, place the disclosed model, and return a portable `ModelRecord` with the joint cells and residuals. Writes nothing. | no |
| **Apply** | `ingest_model.apply_record` | Local write: canonical items through the reconciler, anchors through `db.link_anchor`, metadata through `db.set_metadata`, the metric snapshot, then retraction of card facts a corrected card no longer states. | no |
| **Derive** | `derive.derive_evidence` | Graph-level evidence over trusted data: QUALITY positions, cross-bank coherence readings, and each model's stored surprise and significance. | no |

`ingest_model.ingest_model(conn, model_id, source=...)` composes fetch, build and apply for one model. No stage uses a model in the loop; the system is deterministic by design.

---

## 1. Design principles

**One population path.** Every model enters through `ingest_model`. The legacy `extract_and_store`, `extract_batch` and `infer_relationships` are gone; lineage needs a typed parent disclosure, including captured `base_model` if the card lacks one.

**Build is pure, apply is local.** `build_model_record` takes no connection and writes nothing, so it can run on a remote worker. Workers *emit* JSONL (`record.to_jsonl`); only the local reconciler applies it (R38, the PKGD discipline). No distributed worker writes the canonical database.

**Knowable evidence only.** A fact is stamped with a `reader_version` only when it is knowable (observed or stated). `db_queries.is_trusted(reader_version, status)` is true only for a stamped row whose status is KNOWN (R36, R43), so an inferred row can stay stamped for retraction without ever counting as evidence. QUALITY is derive-only (R35): `build_model_record` writes no QUALITY position.

**Replacement.** A complete reading replaces the previous symbolic snapshot, including on abstention. Vanished card positions, anchors and links are superseded. The cell table uses a null mask to mark a retired layer. A later restatement can restore any of these.

**Idempotence.** In-process reconciliation compares each field before patching a canonical row. File reconciliation also tracks the SHA-256 of each applied JSONL line.

**One database.** There is a single network DB (`config.NETWORK_DB_PATH`). The separate ingest-state DB and `INGEST_DB_PATH` are removed.

---

## 2. Stages

### 2.1 Fetch (`sources/`)

`SourceAdapter` (`sources/base.py`) is the protocol; `HuggingFaceAdapter` and `OllamaAdapter` implement it, and `sources/registry.py` holds the registry. `ModelContext` (`sources/context.py`) is one model fetched once: the structural `ModelInput` plus the card text. The fetch layer never writes (an Import Linter contract forbids `sources` importing `reconciler`, `db` or `db_queries`).

Lookup never touches HuggingFace live (R44). The live adapters feed targeted ingestion and the ad-hoc `search_models`, `hf_get_model_detail` and `list_model_sources` tools; they are not a ranking engine.

### 2.2 Build (`ingest_model.build_model_record`)

`extraction.pipeline.build_placement` is shared by live builds, frozen rereads and the census.

1. `cards.semantic_read.read_semantic_card` retains the card, its governing contexts, statements, relations and reader gaps. `cards.evidence.collect_evidence` adds structural facts from config, tensor metadata and hub fields, using `extraction.primitives`. Kind presumptions and censor conflicts apply here.
2. `cards.place.place` constructs the recognition frame and objects, binds quantities, closes facts and intersects restrictions in each interpretation. A restriction can cross a lineage edge only under an explicit transfer rule. QUALITY stays downstream.
3. The disclosed model supplies navigation rows, projected masks and positive anchors from the admitted cells. The seed chooses an explicit navigation rule per bank. The size axis uses total parameters for this model. Active and trainable counts remain distinct. An unresolved count leaves size open.
4. `record.ModelRecord` carries the primary model, canonical items, anchor specs, ordered metadata, the complete placement output in `card_encode_output`, structural residuals and the metric snapshot. Previously certified anchor specs remain readable. New builds produce their anchor specs from placement alone. `record.to_jsonl` and `record.from_jsonl` preserve the data in one line.

The [placement design](../openspec/changes/card-position-encode/design.md) records the proposed bank rules, evidence contract and snapshot format. Adoption follows acceptance.

### 2.3 Apply (`ingest_model.apply_record`)

In order: canonical items through `reconciler.reconcile_items` (audit-logged to `data/patches.jsonl` through `admin.patch_field` and `insert_canonical`); anchors through `admin.ensure_anchor` and `db.link_anchor`; metadata through `db.set_metadata`; the metric snapshot through `db.record_metric_snapshot`; then `retract_absent_card_rows`. It returns an `IngestReport` of what it submitted, by category.

The `card_position_cell` metadata field holds version 1 JSON, including axis definitions and joint alternatives. Use `cards.snapshot.decode_snapshot` to recover them. The hexadecimal mask in `model_position_cells` remains the compatibility projection. `card_place:1` identifies the new writer. A full replacement also retires the old extraction owner's absent projections. The caller controls the transaction.

### 2.4 Derive (`derive.derive_evidence`)

Run after the reconciler (reconcile, then derive). It loads the trust-fenced model graph, measures significance, computes each model's dynamism sign from its metric history (velocity needs at least two snapshots over time), writes QUALITY positions as reconciler items, then computes cross-bank coherence readings (read after the QUALITY write) and stores them with each model's surprise and significance. `apply=False` reports the same counts without writing; `explain=<model_id>` explains one model. CLI: `python -m model_atlas.derive`.

---

## 3. The fleet re-read (`reread/`)

Run `python -m model_atlas.reread` from the checkout with `PYTHONPATH=src`. Two Hamilton DAGs share one local coordinator. Choose `--root` for the products (`~/.cache/model-atlas` serves the default MCP database) and a unique `--generation` for each acquisition. Use one coordinator per root.

- `acquire` takes `--shard-size`, `--min-likes`, `--halt-unreachable-rate` (a fraction) and optional `--halt-min-n` (default 50). Set the policy and budgets at launch review after the pilot. Discovery saves every lightweight row in `runs/<generation>/inventory.jsonl`. The membership file freezes the filters, policy and admitted IDs before dispatch.
- Each shard runs through `squishos-fleet schedule run`, which submits through the clearinghouse and waits. SquishOS stages the checkout's HEAD and venv at `~/tools/infrastructure/ModelAtlas` on the workers. Run from committed code with the intended HF credentials configured on each acquisition node. Workers check the reader and Hub versions. Only the coordinator writes the store, ledger and database.
- `acquire_one` fetches files at the resolved SHA. Missing revisions remain retryable. A repository missing to these credentials may be private or disabled. It gets a terminal access observation and contributes no evidence. The coordinator checks the unresolved fraction at the first sample boundary and after each subsequent shard. Repeat `acquire` with the same generation and policy to resume pending work.
- The shared `observations/` store keeps compressed records and content-addressed blobs. `runs/<generation>/` keeps the ledger, fleet costs, prior metric history and `release.json`. Each release selects one sealed key and its checksums for every admitted ID. A later attempt cannot change that selection.
- `interpret` takes `--shard-size` and `--min-score` (a fraction). `interpret_one` builds a record from each acquired observation. The coordinator starts a fresh database with the frozen metric history, reconciles through `apply_record` and verifies the exact acquired and applied ID sets before deriving once. `run` composes both stages and takes both sets of arguments.
- Each build keeps its database, audit log, audit report, evaluation and build manifest together. Supply `--baseline` for an explicit evaluation file. Otherwise the coordinator uses the serving generation's report or evaluates an existing stand-alone database read-only. If rankings change, review `evaluation.json` and repeat `interpret` with `--explanation`. Only a passing build replaces the `network.db` link atomically. Existing clients can reopen to use the new database.

For a disconnected rebuild, keep `observations/`, `runs/<generation>/release.json` and its adjacent `history.jsonl.gz`. With the generation name and review settings supplied in the environment, run

```sh
python -m model_atlas.reread interpret --local --root "$ROOT" --generation "$GENERATION" \
  --shard-size "$SHARD_SIZE" --min-score "$MIN_SCORE"
```

The separate `scripts/sync_and_reconcile.sh` path applies reconciler-shaped JSONL from the spokes via `reconciler.reconcile_file`. See `docs/reconciler.md` and `deploy/README.md`.

---

### 3.1 Frozen observations and the census

`python -m model_atlas.reread census --root "$ROOT" --generation "$GENERATION" --output "$OUTPUT"` regenerates structural residuals from the sealed selection through `build_placement`. Each row carries the observation generation and reader version. The export groups residuals by family and model, includes the source records, and exclusively creates a new output outside the capture store. It never opens the database. For ad hoc inspection of latest attempts, use `python -m model_atlas.census --store <store> --output <new-file.jsonl>` with optional `--limit N`.

---

## 4. Held content already in the corpus

Some keys in the shipped corpus have no regenerating writer in the tree (`web_*`, `gemini_*`, `quality_*`, `benchmark:*` and similar). They are preserved as held Mode-2 content and are not read as evidence. No code produces new rows of this kind except the card reader's held-content route (`cards/emission.py`).

---

## 5. Verification

- `uv run ruff check .`, `uv run pytest -q`, `uv run mypy` (no path argument; the config in `pyproject.toml` is the scope).
- `python -m model_atlas.health_audit` — the read-only health report (bank orthogonality, NULL coverage, anchor orphans and oversaturation, uncited canonical writes). See `docs/coherence.md`.
- `python -m model_atlas.evaluation` — the corpus-quality eval over named predicates; run it before and after a corpus or scoring change.
