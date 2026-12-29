# Proposal

## Why

The card reader was built as a token-matcher — `cards/claims.py` runs seven prose regex *constructions*
(`is a X model`, `supports X`, …) and looks the filler up in a closed facet→synonym table. It extracts
nothing from fragments, bullets, or tables (the form of most of the 63,412 captured cards), and it commits
a statement's subject, scope, polarity and standing without establishing them (a base model's capability is
attributed to this model; a negation reads positive; a benchmark sibling's number would attach here). That
is categorically the approach the Story Engine *replaced* — and the deterministic semantic reader is
the reason that engine exists (R48). Rohan has ruled the card reader must be a genuine down-port of that
reader (R48/R49); the topology is anchored in `docs/internal/card-reader-topology.md`.

## What Changes

- Rebuild the card reader as a down-port of the Story Engine Stage-2 **semantic reader**: a markdown card is
  read into recognized **contextual objects** and `EVENT[subject, verb, object]` **propositions** read from
  grammar within those objects, over the **reconcile + `_close_reading` residual-loop fixpoint**, emitting
  **typed residuals** for the unread. Meaning comes from grammar/structure/context, never a word lookup.
- **BREAKING (reader contract):** `read_card` produces a semantic reading (scoped statements + relations +
  residuals over the ten-function construction-history topology), not facet-only claims. `claims.py` is
  retired *as the authority for semantic assertions*; its facet vocabulary + bank map are salvaged as
  evidence for downstream **concept normalization**, not the reader.
- **Preserve** (Astra §9 / topology §8): the Story Engine's `semantic_records` architecture, `reconcile`,
  `_close_reading` closure, source-acquisition discipline, `typed_operand` role-first open-operand reading,
  and `governed_relationships`' governing-predicate mechanism.
- **Build new:** a markdown / YAML / table / code-fence **structure reader**; the **model-disclosure channel
  readers** (replacing the engine's domain-specific channel readers — the bulk of the work); **subject-binding** with the
  no-inheritance invariant; a **cross-occurrence (YAML↔body) reconciler** (the existing reconcile is
  same-occurrence only).
- Two relationship vocabularies (artifact verbs + compositional relations); independent dimensions
  (polarity / modality / attribution / condition / admission), LIMITATIONS not auto-negative; held-content
  veto with structured attributed eval claims. Concept normalization and signed-bank encoding are
  **deferred downstream** — the semantic reader is testable with no banks loaded.

## Capabilities

### New Capabilities
- `card-reading`: deterministic semantic reading of a model card — front-matter and prose body read into
  warranted scoped statements, their relations, and typed residuals, over the anchored model-card topology;
  subject established not assumed; no network, no model, no bank dependency.

### Modified Capabilities
<!-- None: the project has no synced specs under openspec/specs/; this introduces the first. The retirement
     of claims.py's token-matcher is covered by the new card-reading capability's requirements. -->

## Impact

- **Code:** `src/model_atlas/cards/*` (the reader: `blocks`, `sections`, `units`, `claims`, `reconcile`,
  `read`, `statement`, `frontmatter`, `atoms`) is rebuilt/extended; `claims.py`'s facet machinery is moved to
  a downstream concept-normalization step (not deleted — salvaged).
- **Design basis (referenced, not duplicated):** `docs/internal/card-reader-topology.md` (anchored, R49),
  rulings R48/R49, and the source Story Engine's Stage-2 reader (the 35-module read closure); the exact
  source paths live only in the local design basis.
- **Downstream, out of scope here:** the encode hinge (statement → signed-bank position/anchor/link) and
  concept normalization — specified separately once the reader's semantics are settled.
- **Build method (R49):** middle-tier (Sonnet) reasoning-build workers, orchestrated as a Workflow, phased.
