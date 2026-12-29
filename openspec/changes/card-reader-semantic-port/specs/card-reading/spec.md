# Spec Delta

## Purpose
The deterministic semantic reading of a model card: front-matter and prose body read into warranted scoped
statements, their relations, and typed residuals over the anchored model-card topology
(`docs/internal/card-reader-topology.md`), with each statement's subject established rather than assumed. No
network, no model, no signed-bank dependency.

## ADDED Requirements

### Requirement: Meaning is read from structure and grammar, not a word lookup
The reader MUST recover a disclosure wherever the card's structure and grammar establish it — prose sentences,
list items, bold lead-ins, and table cells alike — and never requires a complete sentence. A governing
heading supplies a predicate to its members; a list supplies the extent and the operands.

#### Scenario: A bulleted capability list is read
- **WHEN** a card has `## Supported inputs` followed by the bullets `- Text`, `- Images`, `- Audio`
- **THEN** each item is read as a positive `supports` relationship on the disclosed model with that operand

#### Scenario: A fragment under a negating heading is read with the heading's function
- **WHEN** a card has `## Unsupported inputs` followed by `- Documents`
- **THEN** the item is read as a `supports` relationship with negative polarity

### Requirement: The subject of every statement is established, not assumed
No statement is attributed to the disclosed model by default; the reader MUST bind each statement's subject to a
source-established participant (the disclosed model, a named parent, a sibling, the author), using
source-local identity, source-supported designation, and the relationship to the disclosed artifact.

#### Scenario: A base model's capability stays on the base
- **WHEN** a quantization card states "the base model supports vision"
- **THEN** the `supports(vision)` statement's subject is the base model, not the disclosed quantization

#### Scenario: Benchmark comparison columns are other artifacts
- **WHEN** a benchmark table scores the disclosed model alongside two other named models
- **THEN** each row's scores bind to their column's model; reordering the columns yields identical
  subject-to-score bindings

### Requirement: Derivation licenses no automatic inheritance
Establishing that the model is derived from a parent MUST attach no capability, limitation, evaluation
result, or operating requirement of that parent to the model. A stated inheritance is itself read as evidence.

#### Scenario: A bare base_model inherits nothing
- **WHEN** a card declares `base_model: X` and states no property of the model itself
- **THEN** no capability, limitation, or evaluation of X is attached to the disclosed model

### Requirement: Polarity, modality, attribution, and condition are independent
Each statement MUST carry polarity, modality, attribution, and any governing condition as separate dimensions;
a single affirmed/denied axis is insufficient.

#### Scenario: The distinct readings are preserved
- **WHEN** a card states, of the same capability, "does not support video", "video support is planned", and
  "video has not been tested" in different places
- **THEN** the first is a negated capability, the second a prospective capability, and the third an
  evaluation-status claim that leaves the capability unknown — three distinct readings

#### Scenario: A condition governs its capability
- **WHEN** a card states "supports vision only when the separate projector is loaded"
- **THEN** the operating requirement is attached as a condition governing that capability, not as an
  independent fact

### Requirement: A heading sets communicative function, not logical polarity
A statement under a LIMITATIONS (or any) heading MUST keep its own grammatical polarity; the heading establishes
the region's function, and any negative contribution to downstream encoding is a separate decision.

#### Scenario: An affirmative limitation stays affirmative
- **WHEN** a `## Limitations` section contains "The model occasionally produces distorted hands"
- **THEN** the statement is read as an affirmative predicate carrying its limitation context, not inverted
  to a negation

### Requirement: Reported behavior is held-content, never a model position
Author-reported measurements, observations, and boasts MUST be preserved as structured, attributed claims and
MUST be kept off the model's positions. The fact that an evaluation is reported is distinct from the reported
value.

#### Scenario: A benchmark table becomes structured held claims
- **WHEN** a card reports benchmark scores for the disclosed model
- **THEN** each is preserved with its subject, benchmark, metric, value, configuration, and attribution, and
  none sets a capability/quality position for the model

### Requirement: Conflicting disclosures are surfaced, never resolved by fiat
When two occurrences make incompatible claims about the same artifact under the same conditions — including
a front-matter value contradicted by the body — both occurrences and their evidence MUST be retained, the
conflict MUST be exposed, and the disputed position MUST be withheld.

#### Scenario: Front-matter and body disagree on lineage
- **WHEN** the front-matter declares `base_model: A` and the body states the model's only parent is B, with
  A and B established as distinct
- **THEN** both are retained and the lineage conflict is surfaced rather than one silently chosen

### Requirement: The unread is a typed residual, never a guess
Material the reader cannot settle MUST be recorded as a typed residual with its evidence and surviving
alternatives; a grammatically warranted but unrecognized operand MUST be preserved verbatim.

#### Scenario: An ambiguous reference stays open
- **WHEN** a pronoun could refer to either of two established parents
- **THEN** an unresolved-reference residual is produced carrying both candidates, and no arbitrary binding is
  made

#### Scenario: An unknown capability is still read
- **WHEN** a card states "supports automatic chord transcription", a capability absent from any vocabulary
- **THEN** a positive `supports` relationship is read with the exact literal operand preserved

### Requirement: The reading is deterministic, offline, and bank-independent
The same card MUST yield the same reading (stable identities and ordering). The reader MUST perform no
network access, no model inference, and no database access, and MUST produce a complete reading without any
signed-bank or atlas-concept vocabulary loaded.

#### Scenario: A successful read needs no atlas vocabulary
- **WHEN** the reader runs with no facet/anchor vocabulary available
- **THEN** it still produces the card's statements, relations, and residuals, including for capabilities the
  atlas cannot yet encode

### Requirement: Established relationships re-settle dependent readings (closure)
When a newly established relationship settles the scope or reference of an earlier unit, that unit MUST be re-read
and the dependent reading reconstructed from current evidence, until no new evidence changes a reading.

#### Scenario: A later designation resolves an earlier reference
- **WHEN** a model designation appearing later in the card resolves a reference left open earlier
- **THEN** the earlier unit is re-read and its dependent statements reconstructed with the resolved subject
