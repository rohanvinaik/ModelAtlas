# position-encoding

The capability that turns a card reading (`CardReading{statements, relations, residuals}`) into signed bank positions and first-class residuals, by recognition and constraint propagation over a versioned object-theory — never by token or value matching.

## ADDED Requirements

### Requirement: No token or value matching in the encode
The encode MUST NOT decide a bank, an anchor, or a sign by matching a card word to a synonym vocabulary or a literal value to a lookup table. The retired `FACET_BANK` facet→bank map, the `_SYNONYM_PATTERNS` prose matcher, and the `_position_for` value→sign tables MUST NOT be reintroduced in any form. Every placement MUST derive from the recognized card type, the reading's relation, and the object-theory.

#### Scenario: a capability phrase with no matching anchor still places structurally or abstains
- **WHEN** a `supports` statement carries an operand for which no object-theory concept has a matching literal
- **THEN** the engine places what the relation and recognized function warrant (e.g. CAPABILITY positive at the bank level if the object-theory's capability projection is satisfied) and emits a residual for the unresolved specific concept, and MUST NOT match the operand's words to an anchor.

#### Scenario: the opaque-identifier substitution does not change structural placement
- **WHEN** an operand phrase is replaced by an opaque identifier throughout a card, leaving its relations and structure intact
- **THEN** the bank-level placements that rest on structure are unchanged; only concept-specific placements that genuinely required the phrase become residuals.

### Requirement: Recognition precedes interpretation
The engine MUST consume the reader's recognized card type and per-region disclosure functions as the frame that interprets statements, and MUST treat that frame as a prior that narrows candidates, never as a decider of position by itself.

#### Scenario: the same phrase in different functions is interpreted differently
- **WHEN** an identical phrase appears once under a capability function and once under a limitations function
- **THEN** the engine interprets each according to its recognized function, not identically.

### Requirement: Projection by constraint propagation over a configuration-cell
A bank's cell MUST be a possibility set of admissible **configurations** of that bank's geometry — not a set of named points — so that establishing a further property never contradicts an earlier one and more knowledge never reads as more uncertainty. For each satisfied concept the object-theory MUST yield a **restriction** on admissible positions (direction / exact / depth-bound / depth-interval / path-prefix / node-membership / exclusion / neutrality / silence), computed from the established facts, which the geometry compiles to a region; the engine MUST narrow the cell by `intersect(cell, region)` (narrowing only, the only mutation). Where more than one interpretation survives, the engine MUST retain the configurations possible under any survivor AND the interpretation-level joint cross-bank structure (the per-bank union alone MUST NOT admit a cross-bank combination no survivor allows); a bank MAY resolve while another stays open. The sign, depth and path are projections of the resolved cell; a negative sign at one projection MUST NOT reverse an association at another, and negative evidence about a property MUST NOT be read as the bank's negative pole.

#### Scenario: a limitation does not reverse the domain association
- **WHEN** a card states a limitation on a capability for a model it also situates in a subject domain
- **THEN** the capability projection may take a negative or bounded sign while the domain projection remains positive.

#### Scenario: an undecided bank stays open rather than guessing
- **WHEN** two interpretations survive that disagree about one bank's sign but agree on another
- **THEN** the agreed bank resolves and the disagreed bank retains both signs' states (open), with neither ZERO nor SILENT standing in for the ignorance.

#### Scenario: a second membership does not contradict the first
- **WHEN** a membership bank establishes one property (e.g. a domain) and later establishes a second
- **THEN** the cell narrows to configurations holding both, and the second establishment neither contradicts the first nor increases the apparent uncertainty.

#### Scenario: the per-bank union does not admit a forbidden cross-bank combination
- **WHEN** two interpretations survive, one placing banks A,B at (a₁,b₁) and the other at (a₂,b₂)
- **THEN** the engine retains the joint {(a₁,b₁),(a₂,b₂)} and MUST NOT admit (a₁,b₂) or (a₂,b₁) merely because each appears in a marginal.

### Requirement: Objects, including configurations
The engine MUST build objects from the participant roster and construction-history graph — the disclosed model, its configurations, and artifacts under transformation — and MUST attach an observation to the object it concerns. A configuration (a subject shared by several observations, e.g. a hardware requirement reported together with a score) MUST be representable as a single object distinct from the bare union of its per-bank anchors.

#### Scenario: two scores under two configurations are not conflated
- **WHEN** a card reports score X under configuration P and score Y under configuration Q for one model
- **THEN** each score binds to its own configuration object, and the pair (P→X, Q→Y) is distinguishable from (P→Y, Q→X).

### Requirement: Transformation-property-preservation (no inheritance without warrant)
Across a construction-history edge (quantization, fine-tuning, distillation, merge, adapter, reformat, re-serve, template-fix), the engine MUST attach an established property of a source object to a derived object only on a stated or structurally-warranted basis. An unwarranted property MUST NOT be inherited; the derived object's corresponding cell MUST stay open.

#### Scenario: a base model's capability is not inherited by a quantization by default
- **WHEN** a card discloses a quantization of a base and states a capability only of the base
- **THEN** the capability attaches to the base object, and the quantization's corresponding cell stays open unless the card warrants the transfer.

### Requirement: Residuals are first-class, structural, and never resolved by assimilation
A placement residual MUST carry the record and object it concerns, what structure was established around it, the per-card-detectable reason it did not place (including `no_satisfying_concept` and `all_interpretations_dropped`), and the verbatim source. The encode MUST NOT resolve a residual by assimilating the concept to the nearest anchor, and MUST NOT create an anchor to clear one. The encode MUST NOT assign the seven-level semantic residual type, and MUST NOT attempt to label a residual an "unrepresentable distinction" per card — that is a cross-card discovery over the census, by hand. Residuals are emitted per-record, so they survive a reading in which other records placed correctly.

#### Scenario: a residual survives a successful reading
- **WHEN** some records of a card place correctly and another BODY record satisfies no concept in the object-theory
- **THEN** the engine emits a residual for the unplaced record (reason `no_satisfying_concept`) carrying its established structure, and the correct bank placements still stand.

#### Scenario: an unfamiliar distinction is not assimilated
- **WHEN** a card expresses a distinction absent from the object-theory
- **THEN** the engine abstains to a residual rather than folding it into the nearest existing concept.

### Requirement: The object-theory representation carries no authored content until seeded
The object-theory module MUST define concepts by their constitutive relationships and a per-bank restriction from established structure to a region, versioned, and MUST contain no concept content itself; content enters only by loading a seed. The projection mechanism MUST be a pure total function of (concept definition, established sub-reading) and MUST be unit-testable against a fixture object-theory with no real seed present.

#### Scenario: the engine runs against a fixture object-theory
- **WHEN** the placement engine is exercised with a fixture object-theory and no production seed
- **THEN** it places exactly what the fixture warrants and abstains on the rest, with no behavior depending on the production seed's existence.

### Requirement: The seed is thin, general, and structural
The production object-theory seed MUST be a thin, general account over a representative sample of cards across types, capturing only obvious, common, cheap, deterministic meaning, expressed as constitutive relationships and projections — never as synonym→bank tables and never over-fit to specific cards.

#### Scenario: the seed does not encode a synonym table
- **WHEN** the seed is inspected
- **THEN** no concept is defined by a list of literal phrases that map to a bank; each is defined by constitutive relationships the reader's structure can satisfy.

### Requirement: The eight banks are closed; this encode covers the seven card-readable ones
The engine MUST NOT add, remove, rename, or re-scope any of the eight banks. This encode produces positions for the SEVEN card-readable banks (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, TRAINING); QUALITY is computed by `derive.py` and MUST be left untouched by this change. A consequential distinction that no bank can accommodate MUST surface as a residual, never be forced into a bank.

#### Scenario: a respect no bank covers becomes a residual
- **WHEN** a card makes a distinction along a respect none of the banks represents
- **THEN** the engine emits a residual for it and places nothing in any bank on its account.

#### Scenario: QUALITY is not written by the card encode
- **WHEN** the card encode runs
- **THEN** it emits no QUALITY position; QUALITY remains produced solely by `derive.py`.

### Requirement: Each bank's geometry composes the four structure kinds
Each bank's geometry MUST be expressed as a composition of a small algebra of structure kinds — magnitude (ordered points around a reference), path (ordered, possibly branching specialisation/progression), membership (an open set of coexisting properties), and graph (entities + typed edges with instance-grounded distances) — defined content-free in `geometry.py` and composed per bank by the authored geometry seed. A membership structure MUST carry an explicit open/closed-enumeration flag, and an incomplete enumeration MUST keep a `≥ depth k` claim indeterminate while a deeper point is unnamed. The sign/depth/path row MUST be a lossy navigation view of the authoritative full cell, materialized under each bank's navigation rule.

#### Scenario: a composite bank varies its parts independently
- **WHEN** a model is at the size reference of EFFICIENCY but quantized and long-context
- **THEN** its size coordinate reads zero while its quantization and context memberships are established, with no contradiction.

### Requirement: Typed-field and quantity decoding is legitimate; only prose matching is retired
Reading a typed configuration field or parsed quantity by its schema/numeric semantics (e.g. `model_type`, a head-count relationship, a parameter count) is legitimate deterministic decoding and MUST be retained. Only prose-synonym and regex matching over free text (the retired `claims.py` facets and `extraction/patterns.py`) is forbidden. A node's name is the identifier of a conclusion, never the means of recognizing it.

#### Scenario: an architectural property is decoded from config, not matched in prose
- **WHEN** a config establishes grouped-query attention through its query vs key/value head counts, and the card's prose never names it
- **THEN** the engine establishes grouped-query attention from the typed fields, and would not have established it from a prose word match.

### Requirement: The residual census instrument
A corpus-scale census MUST run the placement engine over a corpus or sample, collect the residuals, and export them grouped for hand analysis, including grouping by genealogy (families descended from a common base). The census MUST read only frozen observations, group residual shapes within genealogy, produce repeatable output in a new file outside the store and leave both the store and database untouched. Growth decisions remain manual.

#### Scenario: residuals are grouped by genealogy
- **WHEN** the census runs over a family of cards descended from one base
- **THEN** its export groups those cards' residuals together so near-misses are inspectable.

### Requirement: The admission gate and reconciler item shapes are preserved
The engine MUST write a position, cell, or anchor item only for a statement scoped `this_model`, admitted (RESOLVED and KNOWN or INTERPOLATED), and positive, and MUST emit the existing reconciler item shapes (`model_position_cells`, `model_positions`, `model_anchors`, `model_metadata`) unchanged, preserving reconciler idempotency.

#### Scenario: a proposed or sibling-scoped statement writes no position
- **WHEN** a statement is PROPOSED, or scoped to a sibling rather than `this_model`
- **THEN** the engine emits no position/cell/anchor item for it.

### Requirement: Additive migration with a single swap
The standalone engine and census MUST precede acceptance. The uncommitted candidate MAY include the wiring and matcher removals for integration review. Adoption of the single semantic reader → placement path MUST follow successful acceptance (F before E). The swap MUST preserve the canonical schema, reconciler item shapes and MCP query/search contract.

#### Scenario: a candidate awaits acceptance
- **WHEN** the candidate exists and F has not passed
- **THEN** the deployed path stays on the preceding revision and the candidate remains unapproved for release.

### Requirement: Acceptance is honesty and structure, not a residual count
Acceptance MUST verify, per dimension (subject-binding, projection, sign, transformation-preservation, residual structure), that placement is structural (the opaque-identifier test) and that abstention is honest (a planted unfamiliar distinction surfaces as a residual). Acceptance MUST NOT require the residual count to be zero, and a structural extension MAY increase identifiable residuals.

#### Scenario: a thin seed passes acceptance with mostly residuals
- **WHEN** the engine runs under the thin seed against the acceptance cards
- **THEN** it passes if every placement is structural and every residual honest, even though most content is residual.

### Requirement: Bank bipolarity makes an impossible negative unrepresentable
Each bank MUST be opened as bipolar or unipolar per `BANK_BIPOLARITY` (bipolar: CAPABILITY, QUALITY, EFFICIENCY, COMPATIBILITY, DOMAIN; unipolar: ARCHITECTURE, LINEAGE, TRAINING). A unipolar bank's cell MUST open without NEG, so a projection asserting NEG on it narrows the cell to the empty mask. The engine MUST treat that empty mask as an inconsistent interpretation (dropped) or, when no interpretation survives, a residual — never a forced sign and never a crash.

#### Scenario: a negative projection on a unipolar bank does not place
- **WHEN** an interpretation would project NEG onto a unipolar bank (e.g. LINEAGE)
- **THEN** that interpretation narrows the bank cell to the empty mask and is dropped; if no interpretation survives for the record, it becomes a residual, and no NEG is ever written to a unipolar bank.

### Requirement: A property crosses a transformation edge only on the object-theory's warrant
Across a construction-history edge (the reader's four lineage kinds), a projection established on the base object MUST transfer to the derived object only where the object-theory marks that projection as travelling across that edge-kind (`RestrictionRule.travels_across` on the originating rule). Absent that warrant, the derived object's corresponding cell MUST stay open — never inherited and never a fabricated ZERO.

#### Scenario: an unwarranted base property does not reach the derived object
- **WHEN** a base object has an established projection whose `travels_across` does not include the edge-kind linking it to a derived object
- **THEN** the derived object's corresponding cell stays open, distinct from an explicit ZERO and from the base's sign.

### Requirement: Measurement and record binding
A predicate and its governing function MUST have the same witness. Explicit compositions MUST use only co-established evidence for the same object and interpretation. Parameter scale MUST require a total with known units and a resolved magnitude. A disputed value, open extension, estimate or bound MUST NOT establish an exact point by default.

#### Scenario: an adapter reports several counts
- **WHEN** a model reports a teacher's total and its own trainable and active counts
- **THEN** none establishes the disclosed model's total.

### Requirement: Account for partial placement
Every established fact unused by a restriction MUST remain a residual, even when its record otherwise places. The engine MUST retain reader residuals, unattached evidence, disclosures without geometry and divergent surviving configurations with their structural context.

#### Scenario: only the total projects
- **WHEN** a size and an unprojectable context length are established
- **THEN** size places and the context survives as `established_fact_unprojected`, distinct from a missing constituent.

### Requirement: Lossless snapshot replacement
The full symbolic cell and joint alternatives MUST round-trip through versioned model metadata. The `card_position_cell` version 1 envelope MUST retain the geometry definitions and complete per-object joint rows. The mask MUST remain a compatibility view. Re-reading MUST replace the snapshot and retract disappeared projections.

#### Scenario: a disclosure disappears
- **WHEN** the next reading has no evidence for a previously placed bank
- **THEN** no old restriction survives in the current snapshot or as a live navigation fact.

### Requirement: Navigation is a declared projection
Each seeded bank MUST declare how its scalar navigation view follows from its full geometry. A known sign with unresolved depth MUST retain its cell without inventing a scalar position. Absent agreement on an anchor across alternatives MUST prevent its emission. QUALITY remains computed downstream.

#### Scenario: a context without a count
- **WHEN** a configured context length restricts EFFICIENCY and no total count is known
- **THEN** the context survives in the snapshot and supplies no size sign or depth.

#### Scenario: generic lineage
- **WHEN** the sole lineage evidence is an admitted generic parent
- **THEN** the graph records `derived_from` with an open upper depth bound and makes no fine-tuning claim.
