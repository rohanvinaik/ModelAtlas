# Tasks

**Build discipline (every task):** built in its own git worktree by a **middle-tier (Sonnet) reasoning-build
worker** from a brief derived from the task — reading is reasoning, not fixed-brief transcription (R49); the
lead verifies and squash-merges one commit per task. **Gate (all tasks):** `ruff` + `mypy` clean on both
venvs; full `pytest` green on both venvs; `PYTHONPATH=src lint-imports` 3 contracts KEPT; `python -m
model_atlas.evaluation` runs. **Within a wave, tasks touch disjoint files and merge independently.** The
reader is **bank-free and standalone-tested** — no network, model, DB, or facet/anchor vocabulary.
Correctness is judged against the spec requirements and the acceptance set, never a green test. Design:
this change's `design.md`; authoritative basis: `docs/internal/card-reader-topology.md` (§8 port table, §9
acceptance); source engine: the Story Engine Stage-2 reader (exact paths in the local design basis).

## 1. Wave 1 — the record + the structure reader (foundations; disjoint)

- [x] 1.1 F0 — extend the scoped record. `cards/statement.py` (+ `cards/relations.py` for the new shapes):
  add the independent dimensions (modality, condition, attribution) to `Literal`/`Statement` beside
  polarity/standing/scope; add `Relation` (artifact + compositional kinds; operands referencing
  statement/context/term/reference ids; status READ|PARTIAL) and a typed `Residual`; keep the
  `EVENT[subject, verb, object]` node; `canonical`/`from_canonical` round-trip for every shape. Verify:
  round-trip tests for each new shape; a Statement carries the four dimensions independently; gate.
- [x] 1.2 F1 — the markdown structure reader. `cards/blocks.py` (rebuild) + the observations/groups/regions
  shapes: markdown / YAML front-matter / tables (row/column/header/cell identities + source anchors) / code
  fences → blocks → observations → groups → regions, porting the Story Engine `source_*` record *shapes*
  (not its HTML parsing). Verify: over the eight real cards (topology §10) + a benchmark-table card, blocks,
  list items and table cells recover with correct spans; a code fence is a block, not prose; gate.

## 2. Wave 2 — topology, contexts, subject-binding (needs Wave 1)

- [x] 2.1 F2a — the card section table + topology anchors. `cards/sections.py`: the closed card section
  table (DESCRIPTION/USAGE/TRAINING/EVALUATION/LIMITATIONS/INTENDED_USE/LICENSE/CITATION/FILES/COMPATIBILITY/
  CREDITS; UNKNOWN → UNRESOLVED kept) + the ten-function topology-anchor hypotheses (porting
  `topology_anchors`' mechanism; abstention kept, never guessed). Verify: a known heading maps to its
  purpose; an unknown heading stays UNRESOLVED with enclosing context; gate.
- [x] 2.2 F2b — contextual objects + participant/subject-binding. `cards/units.py`: bounded contextual
  objects (scope, standing) + the participant model (source-local identity + source-supported designation +
  relationship-to-the-disclosed-artifact) + subject-binding (scope derived from relationships; the
  **no-inheritance invariant**). Verify: a quant card binds `this_model` vs base distinctly; a merge-of-three
  yields three distinct parents; a bare `base_model` attaches no inherited capability; gate.

## 3. Wave 3 — the channel readers + compositional relations (the bulk; parallel, disjoint; needs Waves 1–2)

- [x] 3.1 F3a — identity / derivation / distribution reader. `cards/readers/derivation.py`: read
  `is_a`/`has_property`/`derived_from`/`finetuned_from`/`merged_from`/`quantized_from` (operand roles:
  method vs container vs numeric format) and DISTRIBUTION (files/variants/license/access) from grammar and
  structure within objects, with the dimensions. Verify: the §9 merge (per-parent layer contributions) and
  quant perturbations bind correctly; gate.
- [x] 3.2 F3b — capability / intended-use reader. `cards/readers/capability.py`: read `supports` and
  `intended_for` (including out-of-scope negative, prospective, and conditional readings) with dimensions and
  open operands. Verify: the §9 supported / planned / unsupported / conditional-vision / unknown-capability
  perturbations; gate.
- [x] 3.3 F3c — training reader. `cards/readers/training.py`: read `trained_on`/`trained_by` (a procedure
  may also participate in DERIVATION). Verify: post-train / dataset / actor cases on the real cards; gate.
- [x] 3.4 F3d — operating-conditions reader. `cards/readers/operating.py`: read `runs_with`/`requires`
  (format/runtime/hardware/dependency/configuration roles), including a requirement stated in usage prose or
  a code-fence context. Verify: the §9 required-runtime-branch and two-quants-different-hardware
  perturbations; gate.
- [x] 3.5 F3e — reported-behavior (held) reader. `cards/readers/reported.py`: read `evaluated_on` as
  structured attributed held-content {subject, benchmark, metric, value, unit, configuration,
  comparison-artifact, attribution, anchors}; the fact of evaluation distinct from the score; table columns
  bound to their own models. Verify: the §9 reordered-benchmark-columns perturbation; nothing sets a model
  position; gate.
- [x] 3.6 F3f — limitations / provenance reader. `cards/readers/limitations.py`: read `limited_by`
  (LIMITATIONS is communicative function — polarity not auto-inverted) and `developed_by`/`cites`
  (provenance; boilerplate set aside). Verify: the §9 affirmative-limitation perturbation; gate.
- [x] 3.7 F4 — compositional relations + governed members. `cards/relations.py` (reader side):
  REFERENCE/CONTRAST/CONDITION/COMPARISON/GROUP/ALTERNATIVE/PURPOSE/ATTRIBUTION/ELABORATION + the
  governing-predicate mechanism (port `governed_relationships`); relations whose operands are themselves
  relations. Verify: a condition governs a capability; a contrast links two artifacts; gate.

## 4. Wave 4 — reconcile, cross-occurrence, closure, entry (needs Wave 3)

- [ ] 4.1 F5 — reconcile + cross-occurrence reconciler. `cards/reconcile.py`: port `reconcile_reads`
  (occurrence-level, explicit-context wins / COMPETING_SCOPE); add the YAML↔body cross-occurrence reconciler
  (compare established participants/predicates/operands/polarity/conditions; keep both occurrences; expose
  the conflict; withhold the disputed position). Verify: the §9 front-matter-vs-body lineage-conflict
  perturbation; gate.
- [ ] 4.2 F6 — the closure, residuals, and entry. `cards/read.py` (rebuild): the `_close_reading` fixpoint
  (re-read a unit when its context changes; reconstruct the dependent graph; stable ids) + typed residuals +
  the `read_card → CardReading` orchestration (structure → sections → units → channel readers → relations →
  reconcile → closure → residuals). `claims.py`'s token-matcher is no longer the semantic authority (its
  facet vocab is left in place for the downstream salvage, not called by the new reader). Verify: the §9
  closure (a later designation resolves an earlier reference), determinism (same card → same reading),
  bank-free (no vocab loaded), and unread→typed-residual perturbations; gate.

## 5. Wave 5 — acceptance (lead)

- [ ] 5.1 F7 — the perturbation acceptance suite (lead-authored). The topology §9 set as runnable tests over
  the real + crafted cards, each scored per dimension (subject-binding / relationship / polarity / modality
  / evidence-fidelity / unresolved) **separately**, never an aggregate count; include independent-base,
  adapter, multi-artifact and sparse cards that re-test the "it's one of those, except…" genre. Verify: the
  suite runs; every §9 case passes; the reader is confirmed bank-free and deterministic end-to-end; gate.

## Workflow follow-up (reference; outside tracked progress)

- The downstream **encode** change: wire the `CardReading` through concept normalization (the salvaged
  `claims.py` facet vocabulary + bank map) → the signed-bank encode; swap the live card→positions path; retire
  `claims.py` as the live semantic authority. Specified once the reader's semantics are settled (R49).
- Re-test the genre at corpus scale across the card kinds beyond this change's eight-card sample.
