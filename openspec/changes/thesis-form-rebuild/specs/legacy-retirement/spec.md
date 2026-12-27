# Spec Delta

## Purpose
The architectural guarantee that ModelAtlas carries one correct implementation per concern — no legacy,
dead, or sharded code, every canonical write audited, and no live code reading a retired concept — so
the codebase reads as the thesis, not as its history.

## ADDED Requirements

### Requirement: Single audited canonical write path
Every write to a canonical table (models, positions, cells, links, anchors, metadata) by live code goes
through the reconciler or the audited `admin` primitives. No unaudited/raw writer is reachable from a
live entry point.

#### Scenario: A canonical write is audited
- **WHEN** live code creates or updates a model, position, link, or anchor
- **THEN** the write is recorded in the audit log via the reconciler or an audited primitive
- **AND** no live path calls an unaudited raw writer

### Requirement: No retired-concept reads
No live code reads a concept the thesis retired: the LLM vibe fields, the legacy popularity/`card_quality`
QUALITY, PageRank scores, or audit scores.

#### Scenario: Live code reads no retired key
- **WHEN** any live search, ranking, or derive path executes
- **THEN** it reads none of `vibe_summary`, `vibe_e/p/a`, the legacy quality/pagerank/audit keys

### Requirement: One implementation per concern
For each concern there is exactly one live implementation: search engine, spreading activation,
cross-bank coherence, trust decision, parameter-count parser, benchmark route, model-card fetch, and the
bank-list constant.

#### Scenario: A concern has a single implementation
- **WHEN** the codebase is examined for any of those concerns
- **THEN** exactly one live implementation exists and all live callers use it

### Requirement: No dead or legacy modules
The retired modules (the phase pipeline, `pagerank`, `gating`, `vibe_axes`, `db_ingest`, `ground_truth`,
`certifier/merge_bridge`, `cache`, `hierarchy`, `extraction/vibes`, the SQL spreading walkers,
`bank_coherence`) are absent, and nothing imports them.

#### Scenario: The package imports with no retired module present
- **WHEN** the package and the MCP server are imported
- **THEN** no retired module is present in the tree or referenced by any import
- **AND** the test suite contains no test that pins a retired design
