# Spec Delta

## Purpose

Turning one `model_id` into trusted canonical facts through a single ingest entry, so the corpus can be re-read by a trustworthy reader and the dormant significance/coherence/QUALITY evidence (gated by the trust fence T-A3) can be activated.

## ADDED Requirements

### Requirement: Single trusted ingest entry

The system SHALL expose exactly one production entry that turns a `(model_id, source)` into canonical facts — bank positions, lineage links, anchors, position cells, and popularity metadata — writing positions/links/cells through the reconciler, anchors through the certifier + `link_anchor`, and popularity/held content through `set_metadata`, and SHALL return a report of what it wrote. No other production path SHALL write a model's facts.

#### Scenario: a fetched model yields its trusted facts
- **WHEN** the entry ingests a model whose card states its architecture, parameter size, and task
- **THEN** the corresponding ARCHITECTURE, EFFICIENCY, and CAPABILITY positions, its anchors, and its popularity metadata are present in the canonical store, and the report names them

#### Scenario: no second write path
- **WHEN** the trusted path runs
- **THEN** positions, links and cells are written via the reconciler; anchors via the certifier + `link_anchor` route; popularity/held content via `set_metadata`; and no other production path writes the model's facts

### Requirement: Trusted reader stamping — only the knowable

The entry SHALL stamp a trusted `reader_version` on the KNOWABLE facts — those from direct observation (the deterministic config.json / safetensors extraction) or the model's stated card (the T-Enc1-admitted card reader) — so they are trusted under T-A3. The INFERABLE tier-2 pattern heuristics (name/tag guesses) SHALL remain PROPOSED and untrusted (null `reader_version`): they feed the bank/anchor/seed match factors but are not promoted to evidence. A row left by the legacy pipeline SHALL remain untrusted until re-ingested.

#### Scenario: observed and stated facts are trusted; heuristics are not
- **WHEN** a model is ingested by the trusted entry
- **THEN** its deterministic (observed) and card (stated) positions/links/anchors report `is_trusted` true and may feed surprise/coherence; its tier-2 pattern-heuristic positions stay PROPOSED and untrusted, still discriminating in bank/anchor/seed match

#### Scenario: an un-re-read model stays dormant
- **WHEN** a model has only legacy (null `reader_version`) rows
- **THEN** its rows are not trusted as evidence, and the bank/anchor/seed query-match factors still work on them (the fence gates evidence, not match)

### Requirement: Provenance — canonical facts never come from inference

A canonical fact SHALL trace only to (1) direct observation (the HF fetch), (2) the model card's stated content, or (3) a deterministic derivation from facts satisfying (1) or (2). No value inferred by an LLM SHALL be written as a canonical fact.

#### Scenario: an unstated attribute is left unresolved
- **WHEN** a model's card and config state nothing about its efficiency
- **THEN** no EFFICIENCY position is invented; the bank is left unresolved, not defaulted

#### Scenario: a card's stated lineage is used; guesswork is not
- **WHEN** a card states `base_model`
- **THEN** that lineage link is written from the stated value, and no lineage edge is synthesized by similarity heuristic

### Requirement: Idempotent re-ingest

Ingesting the same unchanged card twice SHALL yield one fact per (model, bank, source), not duplicates.

#### Scenario: double ingest is one fact
- **WHEN** an unchanged model is ingested twice
- **THEN** each bank still has one position, each lineage one link — nothing is duplicated or double-counted

### Requirement: Retraction on change (T-Enc2)

Re-ingesting a changed card SHALL retract the model's prior positions and links for the affected `source_ref` as an auditable status change (not a silent hard delete), so that a superseded fact cannot survive a corrected card and be counted as independent corroboration.

#### Scenario: a corrected card retracts the stale fact
- **WHEN** a model previously ingested at EFFICIENCY `-1` is re-ingested from a card that now states `+1`
- **THEN** the `-1` position is retracted (marked superseded, audit-logged), the `+1` is written, and only one EFFICIENCY fact counts

#### Scenario: retraction is auditable
- **WHEN** a fact is retracted by re-ingest
- **THEN** the retraction is recorded (status change + audit entry), recoverable, not an untraceable deletion

### Requirement: Held content preserved, never a position

License, benchmark scores, and externally-sourced enrichment SHALL be preserved as held content in metadata, and SHALL NOT become bank positions.

#### Scenario: a benchmark score is held, not positioned
- **WHEN** a card states a benchmark result
- **THEN** it is stored as held-content metadata and no bank position is derived from it

### Requirement: One canonical store

The trusted path SHALL require only the single canonical database; it SHALL NOT depend on a separate raw-ingest store.

#### Scenario: ingest without the raw store
- **WHEN** a model is ingested with no raw-ingest store present
- **THEN** the ingest completes and writes all its canonical facts to the one canonical DB
