# corpus-acquisition Specification

## Purpose
How the observed HuggingFace world enters ModelAtlas and is frozen: discovery over the full accessible
inventory, an explicit membership policy, a unified HF client (bulk / targeted / live), and an immutable,
versioned raw-observation record that captures everything HF offers without interpreting any of it — so the
network can be reconstructed and re-interpreted forever without touching HuggingFace again.

## Requirements

### Requirement: Full-inventory discovery
Discovery MUST enumerate the full accessible HuggingFace model inventory, not merely the models already
present in the network.

#### Scenario: Discovery finds models absent from the current network
- **WHEN** a discovery run executes against an empty or partial network
- **THEN** it enumerates models reachable through the Hub's listing API that are not yet in the network, and records each candidate with the discovery criteria and the time it was discovered

#### Scenario: Discovery is not limited to the existing table
- **WHEN** the network already holds a prior corpus
- **THEN** discovery still enumerates the current accessible inventory (new and changed models included), rather than only re-reading the existing rows

### Requirement: Explicit membership policy
A declared policy MUST select which discovered models receive full acquisition and indexing; the corpus
boundary MUST be recorded, not implicit.

#### Scenario: Membership is applied and recorded
- **WHEN** discovery completes
- **THEN** a declared membership policy selects the admitted set, and the policy plus the resulting membership are written to the release manifest

#### Scenario: The boundary travels with the release
- **WHEN** a frozen corpus is published
- **THEN** its manifest states the membership, the discovery criteria, the acquisition interval, the inaccessible models, and the remaining gaps

### Requirement: The frozen observation record
Each acquired model MUST be stored as an immutable, versioned observation that captures what HuggingFace
supplied and nothing the engine inferred.

#### Scenario: An observation captures the full offered surface at one revision
- **WHEN** a model is acquired
- **THEN** the observation stores the verbatim `model_info` fields, the `config.json` and `README.md` artifacts fetched at a single pinned revision (`sha`), the library version and call parameters used, and no extracted anchors, positions, or parsed counts

#### Scenario: Rebuilding from a frozen record needs no network
- **WHEN** the network is reconstructed from a sealed frozen record
- **THEN** the reconstruction completes with zero network access to HuggingFace

### Requirement: Reachability is recorded, absence is distinguished from ignorance
Every acquisition attempt MUST record a reachability state; a failed or gated fetch MUST never be recorded
as empty content.

#### Scenario: Four-state reachability per artifact
- **WHEN** the metadata call or a file artifact is attempted
- **THEN** the observation records one of `present`, `absent` (repo exists, file not listed), `unreachable` (gated without token, network error, rate limit), or `repo-missing` (404 / private / disabled), with the error class when not present

#### Scenario: A failed card fetch does not become an empty card
- **WHEN** a README fetch is `unreachable`
- **THEN** the observation records it as `unreachable` and the interpretation does not treat the model as having an absent card (so prior card-sourced evidence is never superseded by a fetch failure)

### Requirement: The pull refuses to proceed on unreachable mandatory data
A mandatory datum that is `unreachable` (not merely `absent`) MUST block sealing; a systemic cause MUST halt the pull.

#### Scenario: One model's mandatory datum is unreachable
- **WHEN** a model's required metadata call fails or a required artifact is `unreachable`
- **THEN** that model's observation is not sealed and is left for retry, rather than sealed with a gap silently filled

#### Scenario: A systemic unreachability halts the run
- **WHEN** unreachability is systemic (for example, a missing or unaccepted token making a whole class of repos unreachable)
- **THEN** the pull halts and reports the cause, rather than producing a corpus whose coverage is silently degraded

### Requirement: Missing counts are null, never zero
A metric HuggingFace did not supply MUST be recorded as null and MUST remain distinct from a true zero.

#### Scenario: A missing metric is not coerced
- **WHEN** HuggingFace returns no value for a count
- **THEN** the observation records `null` for it, distinct from a recorded `0`, and the null is not dropped from the snapshot

### Requirement: Capture-for-future
Data HuggingFace offers that no current reader consumes MUST be captured anyway, for later interpretation.

#### Scenario: Unconsumed-but-offered data is frozen
- **WHEN** a model is acquired and HuggingFace offers data no current reader consumes (for example HF's computed `baseModels`/`childrenModelCount`, structured `model_index`/eval results, full `card_data`, sibling file metadata, or `adapter_config.json` when present)
- **THEN** it is captured in the observation, available to a future reader without re-acquisition

### Requirement: One HF client with distinguished consumers
A single HF-interaction implementation MUST serve bulk acquisition, targeted acquisition, and live
inspection; live reads MUST be distinguishable from frozen-atlas reads.

#### Scenario: Live inspection is explicit
- **WHEN** a caller requests current HuggingFace data for a model (the live-lookup / thin-wrapper path)
- **THEN** it is served through the same client as acquisition and is marked as a live external observation, distinct from a lookup over the frozen network
