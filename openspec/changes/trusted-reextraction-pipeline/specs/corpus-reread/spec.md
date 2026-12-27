# Spec Delta

## Purpose

Re-reading the whole model corpus through the trusted ingest entry and then the derive pass, on the compute fleet rather than one machine, so the activation of the dormant evidence happens once, measurably, and on the owner's authorization.

## ADDED Requirements

### Requirement: Pilot before batch

The re-read SHALL ingest one model first and report its cost-per-item (fetch + extract + write) before any corpus-scale batch is dispatched.

#### Scenario: a pilot receipt precedes the corpus
- **WHEN** the re-read is started
- **THEN** it ingests a single model, records and reports the per-item cost, and does not dispatch the corpus batch until that receipt exists

### Requirement: Fleet dispatch, not laptop-only

A corpus-scale re-read SHALL be dispatched across the compute fleet / clearinghouse, sharded, with per-shard receipts merged into one run report. It SHALL NOT run the whole corpus on the local machine alone.

#### Scenario: the corpus is sharded over the fleet
- **WHEN** the corpus re-read runs
- **THEN** the model list is sharded, each shard ingests on an assigned node, and the run report merges the shard receipts into one corpus result

### Requirement: Re-read composes ingest then derive

A re-read of the corpus SHALL run the trusted ingest entry over every model and then the derive pass over the resulting trusted graph, so that both the re-extracted facts and the derived evidence are produced in one run.

#### Scenario: evidence is active after a full re-read
- **WHEN** a full corpus re-read completes
- **THEN** every model's facts carry a trusted `reader_version`, the derived QUALITY positions and coherence store are written, and the evaluation is re-checked against the activated evidence

### Requirement: The corpus re-read is owner-authorized

The corpus-scale re-read (not the pilot) SHALL run only on the owner's explicit authorization (R15), because it is the deliberate activation of the new scoring over the whole corpus.

#### Scenario: the batch waits for authorization
- **WHEN** the pilot receipt has been reported
- **THEN** the corpus batch is dispatched only after the owner authorizes it, not automatically
