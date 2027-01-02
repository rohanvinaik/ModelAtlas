# corpus-reread Specification

## Purpose
How a frozen record becomes a published network: interpretation over the frozen observations (never HF), a
durable completion ledger, a derive pass gated on verified corpus completion, a fresh-staging build, the
acceptance gates, and the eval reworked to measure the thesis on a trusted corpus. Extends the re-read
lineage introduced by `trusted-reextraction-pipeline`.

## Requirements

### Requirement: Interpretation reads the frozen record, not HuggingFace
Reconstruction MUST build each model's record from its frozen observation; an improved reader MUST be able to
re-interpret without re-acquiring.

#### Scenario: Re-interpretation needs no acquisition
- **WHEN** a reader is improved (a new kind, a better card reader, a newly consumed field) and the network is rebuilt
- **THEN** the rebuild reads the frozen observations and produces updated records with no HuggingFace access

#### Scenario: A subset can be reinterpreted
- **WHEN** only some models' interpretation must change
- **THEN** those models can be re-interpreted from their frozen observations and reconciled without rebuilding the whole network or re-acquiring any observation

### Requirement: Derive runs only on verified corpus completion
The derive pass MUST proceed only after every planned member has a terminal disposition and every expected
observation is verified; corpus-relative measurements MUST never be computed over a silently partial set.

#### Scenario: An incomplete set does not derive
- **WHEN** the dispatcher has emitted records for fewer than the planned membership (for example 40k of 51k) and then terminates
- **THEN** the run does not proceed to derive, because unresolved members remain; it reports the shortfall instead of publishing plausible-but-wrong corpus-relative measurements

#### Scenario: Completion is by coverage, not line count
- **WHEN** the run reports completion
- **THEN** it demonstrates membership coverage (every planned item acquired, confirmed-unavailable, or excluded under declared policy), not merely a count of emitted lines

### Requirement: A durable completion ledger survives interruption
Each planned item's disposition MUST persist across process restarts; resuming MUST repeat no successful work
and MUST produce no duplicate observation or audit effect.

#### Scenario: Resume after interruption
- **WHEN** a fleet run is interrupted and restarted
- **THEN** items already acquired-and-verified are not re-run, and no duplicate metric-history row or repeated audit entry results from the retry

#### Scenario: A node disappearing loses no verified work
- **WHEN** a fleet node fails mid-run
- **THEN** its verified observations are retained and only its unresolved items are rescheduled

### Requirement: Fresh-staging build and generational publication
The initial network MUST be built into a clean database through the audited write discipline; the prior
network MUST keep serving until the new generation passes acceptance.

#### Scenario: No legacy rows participate
- **WHEN** the new network is built
- **THEN** it is built into a freshly initialized database (not rebuilt in place), so no legacy standing-blind positions or anchors participate in search

#### Scenario: Publication is a coherent generation
- **WHEN** a new network passes acceptance
- **THEN** it is published as a generation with its audit history and source manifest, and the previous network remains available until that publication

### Requirement: Acceptance gates before publication
A generation MUST be published only after passing the enumerated gates, and its movement from the prior
generation MUST be explained.

#### Scenario: The gates are evaluated
- **WHEN** a generation is proposed for publication
- **THEN** it passes the acquisition gate (every planned model accounted for; no acquisition failure turned into negative evidence), the determinism gate (rebuild from the frozen record needs no network; identical observations and reader versions produce equivalent records; worker/retry order does not change the result), the semantic-integrity gate (every canonical mutation audited; ingest writes no unauthorized QUALITY; standing survives serialization), the navigation-and-Jeeves gate (eval cases measured against baseline with ranking changes explained; refinement questions discriminate among real candidates; missing/superseded/conflicting evidence behave intentionally), and the operational-recovery gate (interrupted runs resume; a failed derive or publication leaves the prior network usable)

### Requirement: The interpretation fixes (G1, G2)
Interpretation over a frozen observation MUST read the license where it actually lives and MUST leave no
declared certifier rule inert.

#### Scenario: License produces its anchors
- **WHEN** a frozen observation carries the license as a `license:*` tag and/or in the card front matter
- **THEN** interpretation produces the COMPATIBILITY license anchors from it (the empty `.license` field is no longer the source)

#### Scenario: No inert certifier rules
- **WHEN** the certifier runs over a frozen observation
- **THEN** its quantization rules either fire on populated fields or are retired in favor of the tag rules, so no declared rule is permanently unable to fire

### Requirement: The eval measures the thesis
On a trusted corpus the eval MUST measure thesis-correct behaviour, not retired legacy expectations.

#### Scenario: Eval cases exercise the lit-up engine
- **WHEN** the eval runs after a trusted re-read
- **THEN** its cases measure that stored surprise ranks rare high-information models above merely-popular ones, that significance-weighted κ_sem selects the refining question, and that only knowable facts count as evidence — and the cases pinning the retired vibe product / legacy scorer are gone
