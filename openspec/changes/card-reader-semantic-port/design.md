# Design

## Context

See `proposal.md` (Why) and the anchored basis `docs/internal/card-reader-topology.md` (the genre, the ten
functions, the construction-history graph, the two relationship vocabularies, the dimensions, the
participant model, the admission seam, the port boundary §8, the acceptance set §9). The source engine is the Story Engine's Stage-2 reader — a 35-module read closure (entry `read_document` →
`read_semantic_document` → `_close_reading`); exact source paths live only in the local design basis. The existing `src/model_atlas/cards/`
already mirrors the pipeline's *shape* (`blocks`→`sections`→`units`→`reconcile`→`read`), with
`statement.py`/`standing.py` holding a TrialLedger-style scoped record; the defect is that the meaning layer
(`claims.py`) is a token-matcher and the contextual objects never feed it (`read_claims` gets a bare
string). This design keeps the scaffold's shape, keeps the Story Engine's mechanisms, and replaces the
meaning layer with a genuine semantic reading.

## Goals / Non-Goals

**Goals:**
- A semantic reader that produces, for a card, warranted scoped statements + relations + typed residuals
  over the anchored topology, with subject established not assumed — testable standalone, bank-free.
- Preserve the Story Engine's record/reconcile/closure mechanisms and acquisition discipline; author new the
  markdown structure reader, the model-disclosure channel readers, subject-binding, and the cross-occurrence
  reconciler.

**Non-Goals (design-level):**
- The encode hinge (statement → signed-bank position/anchor/link) and concept normalization (the salvaged
  facet vocabulary) — a separate downstream change; deferred per R49. The reader must not depend on them.
- Swapping the live card→positions path. This change builds and proves the reader; the swap lands with the
  encode change (see Migration), so nothing live breaks here.
- Porting the Story Engine's ~15-module domain relation fixpoint or anything Stage-2.5+.

## Decisions

1. **Port the mechanism, replace the domain grammar** (topology §8 / Astra §9). Preserve
   `semantic_records` architecture, `reconcile`, `_close_reading`, `typed_operand`'s role-first open-operand
   reading, and `governed_relationships`' governing-predicate mechanism; replace every domain-specific
   channel reader and topology. *Alternative rejected:* a fresh reader — discards the proven closure and
   reconciliation, the most valuable parts.

2. **The record extends `cards/statement.py`, it is not a new type.** `Statement`/`Literal` gain the
   independent dimensions (modality, condition, attribution) beside the existing polarity/standing/scope; add
   a `Relation` (artifact + compositional kinds; operands referencing statements/contexts/terms/references;
   status READ|PARTIAL) and a typed `Residual`; keep the `EVENT[subject, verb, object]` node shape and the
   `canonical`/`from_canonical` round-trip. *Alternative rejected:* a parallel record type — duplicates
   `standing.py`'s discipline.

3. **The reader is bank-free and standalone-testable.** `read_card` produces a `CardReading`
   (statements + relations + residuals) with no network/model/DB and no facet/anchor vocabulary loaded. A
   successfully read unknown capability is a success. *Why:* keeps concept-normalization and encoding a
   clean downstream seam, and lets acceptance test the semantics directly.

4. **Subject-binding is its own step, not a default.** Participants are discovered (source-local identity +
   designation + relationship); `SCOPES` is derived from established relationships. The no-inheritance
   invariant holds. *Why:* the single largest correctness risk is attributing a statement to the wrong
   artifact (quant vs base; benchmark sibling columns).

5. **Cross-occurrence reconciliation is separate from occurrence-level reconcile.** `reconcile_reads`
   (ported) reconciles the same source occurrence; a new reconciler compares established participants /
   predicates / operands / polarity / conditions across occurrences (front-matter vs body), keeps both,
   exposes the conflict, and withholds a disputed position. *Why:* the existing reconcile is span-keyed and
   cannot see front-matter-vs-body conflict.

6. **The markdown structure reader is the one genuinely new structure implementation** — markdown / YAML
   front-matter / tables (row/column/header/cell identities + anchors) / code fences → blocks → observations
   → groups → regions, porting the `source_*` *shapes*, not their HTML parsing.

7. **Module decomposition (drives tasks + the build workflow):**
   - **F0 record** — `cards/statement.py` (+ a `relations`/`residual` type module): the dimensions, the
     `Relation`/`Residual` shapes, canonical round-trip. *Foundation; others depend on it.*
   - **F1 structure reader** — the markdown/YAML/table/code-fence reader (rebuild `cards/blocks.py` + the
     `source_*`-shaped observations/groups/regions). *Foundation.*
   - **F2 topology + contexts + subject-binding** — `cards/sections.py` (closed card section table,
     abstention) + `cards/units.py` (contextual objects, bounded scope, standing) + the participant /
     subject-binding model.
   - **F3 channel readers** — the model-disclosure readers, grouped by function family and parallelizable:
     (a) identity/derivation/distribution, (b) capability/intended-use, (c) training, (d)
     operating-conditions, (e) reported-behavior (held), (f) limitations/provenance — each reads its
     artifact relationships from grammar with the dimensions.
   - **F4 compositional relations** — `cards/relations.py`: REFERENCE/CONTRAST/CONDITION/COMPARISON/GROUP/…
     + the governing-predicate mechanism; relations-between-relations.
   - **F5 reconcile + cross-occurrence** — port `reconcile_reads`; add the YAML↔body reconciler.
   - **F6 closure + entry** — rebuild `cards/read.py`: the `_close_reading` fixpoint, typed residuals, and
     the `read_card → CardReading` orchestration.
   - **F7 acceptance (lead)** — the topology §9 perturbation set, scored per dimension (subject-binding /
     relationship / polarity / modality / evidence / unresolved) separately.

## Risks / Trade-offs

- **The channel readers are the bulk and the hardest (reading meaning from grammar).** → middle-tier
  (Sonnet) reasoning-build workers authored from real cards, each gated by the relevant §9 perturbation
  tests, not an aggregate extraction count.
- **The markdown structure reader is new code, not a port.** → port the `source_*` record *shapes* and test
  on the eight real cards + the terse/table extremes before the channel readers depend on it.
- **Over- or under-porting** (dragging in source-domain machinery, or collapsing back to a matcher). → the §8 port
  table names preserve/replace/new per module; a worker builds to it.
- **Subject mis-binding silently corrupts the atlas.** → F4's no-inheritance invariant and the
  quant/merge/benchmark-column perturbation tests are acceptance-blocking.

## Migration Plan

The reader is built and acceptance-proven **standalone and bank-free**; the live `read_card → positions`
path (through `claims.py`) is **left untouched** during this change, so nothing live breaks. `claims.py`'s
facet vocabulary + bank map are **salvaged** (moved to a downstream concept-normalization step, not
deleted). The swap — retiring `claims.py` as the live semantic authority and wiring the new reading through
the encode — lands with the separate downstream **encode** change, once the reader passes §9 acceptance.
Rollback is trivial until the swap: the new reader is additive.

## Open Questions

- The exact operand-role set for DISTRIBUTION (files/variants/license/access) — refinable during acceptance
  against multi-artifact repos; does not change the approach or the task breakdown.
- Whether the markdown table reader needs special handling for irregular/nested tables beyond the benchmark
  matrix — deferrable to acceptance on real tables.
