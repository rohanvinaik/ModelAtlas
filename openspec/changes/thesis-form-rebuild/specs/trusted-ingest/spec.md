# Spec Delta

## Purpose
The trusted ingest as the single path by which the atlas is populated — on-demand and in batch alike —
reading each model once into knowable-stamped rows, with the card as the sole lineage source, kind-aware
reading, alias-resolved anchors, and a recorded metric snapshot.

## ADDED Requirements

### Requirement: Single trusted population path
Every write of model facts to the atlas — whether triggered on demand by a server tool or in batch by
the fleet re-read — goes through the trusted ingest. No path writes untrusted or card-less rows.

#### Scenario: On-demand indexing routes through the trusted ingest
- **WHEN** a server tool indexes a HuggingFace (or Ollama) model
- **THEN** it ingests through the trusted entry, reading the full card
- **AND** every row it writes is knowable-stamped (observed or stated), never inferred-as-fact

#### Scenario: Search is not a population path
- **WHEN** a model search tool is invoked
- **THEN** it ranks existing rows and writes no model facts

### Requirement: The card is the single lineage source
Lineage links are written only from the base model(s) the card reader extracts. No name-prefix or
heuristic link inference writes lineage.

#### Scenario: Stated lineage is written; unstated lineage is not guessed
- **WHEN** a model's card states a base model
- **THEN** a lineage link to that base model is written
- **WHEN** a model's card states no base model
- **THEN** no lineage link is written for it

### Requirement: Kind-aware card reading
The card reader applies the model's recognized kind's presumptions and censors (R8) when admitting card
statements.

#### Scenario: Kind presumptions gate admission
- **WHEN** a card is read for a model whose kind is recognized
- **THEN** that kind's presumptions and censors govern which statements are admitted

### Requirement: Alias-resolved anchor matching
Anchor matching resolves seeded aliases, so the same facet stated under different labels collapses to one
anchor.

#### Scenario: Aliased facets resolve to one anchor
- **WHEN** two models state the same facet under aliased labels
- **THEN** both link to a single canonical anchor

### Requirement: Metric snapshot recorded at ingest
Each ingest records a timestamped snapshot of the model's current popularity metrics — the input the
QUALITY dynamism sign consumes — so that velocity derives once two or more snapshots exist over time.

#### Scenario: Ingest records a snapshot
- **WHEN** a model is ingested
- **THEN** a timestamped metric snapshot is recorded for it
- **AND** the QUALITY dynamism sign is derivable from the model's snapshots once at least two exist
