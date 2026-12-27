# Spec Delta

## Purpose
The single, deterministic, information-theoretic ranking behavior of ModelAtlas: one search engine whose
score is the five bounded factors, where stored surprise *ranks* and significance-weighted information
gain *chooses* the refinement question, with no learned embedding and no LLM-vibe signal.

## ADDED Requirements

### Requirement: Single search engine
Model search is served by exactly one ranking engine — the five-factor navigate (bank alignment ·
anchor relevance · seed similarity · coherence · surprise). No second or legacy scorer exists in live
code.

#### Scenario: A search is served by the five-factor engine
- **WHEN** a model search or navigation request is issued through any live entry point
- **THEN** it is scored by the five-factor engine
- **AND** no alternative additive/keyword scorer is reachable from a live entry point

### Requirement: Surprise is stored evidence
A model's surprise — its self-information (−log P) over the anchors it warrantedly carries — is computed
by the derive pass and stored; ranking reads the stored value rather than recomputing it per query.

#### Scenario: Derive stores surprise, navigate reads it
- **WHEN** the derive pass runs over the trusted graph
- **THEN** each model carrying trusted anchors has a stored surprise value
- **WHEN** navigate ranks candidates
- **THEN** the surprise factor reads the stored value, not a per-query recomputation

### Requirement: Information gain is significance-weighted
The refinement loop selects the question of maximum κ_sem measured as the reduction in the residual's
*significance-weighted* entropy, not uniform counts.

#### Scenario: Significance breaks a count-tie between questions
- **WHEN** two candidate refinement questions split the result window equally by raw count but unequally
  by the significance of the models on each side
- **THEN** the loop asks the question with the higher significance-weighted gain

### Requirement: No vibe product
Search results and ranking expose no LLM-vibe artifact; a model's character is its signed bank positions
and anchors.

#### Scenario: A result carries no vibe field
- **WHEN** a search result or model detail is returned
- **THEN** it contains no `vibe_summary` and no `vibe_e`/`vibe_p`/`vibe_a` axis values

### Requirement: One spreading-activation implementation
Significance and coherence use a single in-memory, trust-fenced spreading activation that incorporates
the per-bank activation vector; no SQL-walker spreading implementation exists.

#### Scenario: Significance uses the one spine spread
- **WHEN** significance or neighbourhood coherence is measured
- **THEN** it uses the in-memory trust-fenced spread (with the per-bank activation vector)
- **AND** no SQL-walking spread module is present or reachable
