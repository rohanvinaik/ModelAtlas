# Spec Delta

## Purpose

Computing the graph-level derived evidence — the QUALITY position and the cross-bank coherence store — deterministically from the re-extracted trusted canonical attributes, so significance and coherence become stored, trusted facts rather than inference or guesswork.

## ADDED Requirements

### Requirement: Evidence is a deterministic derivation, never seeded

The QUALITY position and the coherence reading SHALL be produced only by a deterministic derivation from canonical attributes that are themselves trusted (observed or card-stated). No LLM-inferred or hand-seeded value SHALL be written as derived evidence.

#### Scenario: QUALITY derived from the graph, not guessed
- **WHEN** a model's significance band and dynamism sign are determined from the trusted graph and metric history
- **THEN** its QUALITY position is the deterministic function of those two inputs, and no QUALITY is written from an LLM's opinion of the model

#### Scenario: coherence derived from trusted decomposition
- **WHEN** a model's bank positions are trusted
- **THEN** its coherence reading is computed from the cross-bank decomposition of those positions, and stored

### Requirement: Derivation runs after the reconciler

The derive pass SHALL run after canonical updates (post-reconciler, post-re-read), reading the attributes the reconciler wrote and the graph they form. It SHALL NOT run inline per-model during ingest, because significance and coherence are graph-level.

#### Scenario: evidence reflects the whole re-extracted corpus
- **WHEN** the corpus has been re-extracted and the derive pass runs
- **THEN** each model's QUALITY band reflects its position in the full trusted graph, not a per-model-local estimate

### Requirement: Derivation is pure, re-runnable, and abstains when undecidable

The derivation SHALL be a pure function of named canonical fields (same inputs → same outputs, no side effects beyond its writes), SHALL be safely re-runnable after any canonical patch, and SHALL return no value (leave the fact absent) when its inputs are insufficient rather than fabricate a default.

#### Scenario: re-run after a patch is deterministic
- **WHEN** a canonical attribute is patched and the derive pass is re-run
- **THEN** the affected derived facts are recomputed deterministically, and unaffected ones are unchanged

#### Scenario: abstain on insufficient basis
- **WHEN** a model has no basis to place it on QUALITY (no significance signal)
- **THEN** no QUALITY position is written (absent), rather than a neutral or zero value being invented

### Requirement: Derived trust is inherited from inputs

A derived fact SHALL carry the trust of its inputs: derived from trusted canonical attributes, it is trusted; its audit trail is the audit trail of those inputs (no separate per-field audit entry is required for the derivation).

#### Scenario: derived evidence is trusted when its inputs are
- **WHEN** QUALITY is derived from trusted significance and dynamism
- **THEN** the QUALITY position is trusted, and the evidence factors may use it

### Requirement: Derivation is observable

The derive pass SHALL support a dry-run that writes nothing and an explain mode that, for a named model, reports which inputs produced its derived evidence.

#### Scenario: explain a model's QUALITY
- **WHEN** the explain mode is run for a model
- **THEN** it names the significance band, dynamism sign, and resulting QUALITY code that produced the position
