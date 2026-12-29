# Design — card-position-encode

Design basis: `docs/internal/card-reader-topology.md` and rulings R48–R54 (local, not published). This document is public-repo-safe; it names mechanisms, not the private design paths.

## 1. The three objects, and what is closed vs open

The project studies three distinct things, and the design keeps them apart:

- **The individual model** — placed in the eight **closed** banks. (`contract.py::Bank`, `cell.py`.)
- **The constitution of models** — the kinds of entities, relations, and transformations needed to account for the population. Carried by the construction-history graph and the **open** object-theory.
- **The practice of describing models** — how authors disclose, inherit, omit, and qualify. Carried by the reader's disclosure functions (the topology).

**Closed:** the eight banks — the respects in which a model is understood. The build never grows or mutates them. Their closure is a testable thesis: a consequential distinction that no bank can accommodate is itself a residual, surfaced, never forced.

**Open:** the object-theory — what each concept/relation/transformation *is*. Versioned; seeded thin and structural (R54); grown only by the hand-driven loop (R52/R53), never by the encode or an automated promoter.

## 2. What is removed, kept, and added

**Removed (the token-matcher):** `cards/claims.py`'s facet vocabulary (`_FACETS`, `_SYNONYMS`, `_SYNONYM_PATTERNS`, `FACET_BANK`) and the `read_claims` prose matcher; `cards/encode.py`'s `FACET_BANK` import, its `facet`→`model_anchors` branch, and its `_position_for` bank-value→sign tables.

**Kept, unchanged:** the semantic reader (`cards/`, R50) and its `CardReading{statements, relations, residuals}`; `cell.py` (POS/NEG/ZERO/SILENT, `start`, `intersect`, `sign_of`, `entropy_bits`); `contract.py::Bank` + `EvidenceType` + `Provenance`; the anchors table and `admin.ensure_anchor`; the reconciler and `derive.py`; the admission/scope/polarity gate (`statement.admission_code`; scope `this_model`; polarity positive); the reconciler item shapes (`model_position_cells`, `model_positions`, `model_anchors`, `model_metadata` upserts).

**Added (the placement engine + census):** modules below. Every added module is pure (no I/O/DB) except the census reader; each emits items the existing reconciler writes.

## 3. The object-theory (the A1/A2 split)

The object-theory is where meaning lives, so it splits along the R52 line — *representation and mechanism* are dispatchable; *authored content* is not.

- **A1 — representation + reading mechanism (worker-dispatchable).** `cards/object_theory.py`: the data structure for an intensional concept/relation definition — its constitutive relationships (which reader relations/values establish it), what it entails and excludes, and its **projections**: for each bank it bears on, a rule from the established structure to a sign (POS/NEG/ZERO) at that projection. A loader that reads the seed (below) into that structure, versioned (`object_theory_version`). Pure total functions over the structure: "given this concept-def and this established sub-reading, what sign at which bank," and "does this reading satisfy this concept's constitutive relationships." No concept content is written here; the module is empty of meaning until the seed is loaded.
- **A1′ — representation revision (worker, R55).** Wave C surfaced that the merged A1 representation could not carry two things the mechanism needs, both content-free: a **`FunctionCondition`** (a concept's constitutive conditions may test the record's governing disclosure function — the recognition→interpretation link), and a **`travels_across`** field on `Projection` (the construction-history edge-kinds across which that projection transfers to a derived object — the transfer-warrant, R55 model (iii); default empty = no inheritance). Also add **`BANK_BIPOLARITY`** to `contract.py` beside `Bank` (bipolar: CAPABILITY, QUALITY, EFFICIENCY, COMPATIBILITY, DOMAIN; unipolar: ARCHITECTURE, LINEAGE, TRAINING), which the mechanism reads to open each cell. All three are representation capability, still empty of concept content; `satisfies`/`project_concept` extend to evaluate the new condition and to expose `travels_across`.
- **A2 — the seed (hand-authored by the maintainers; NOT a worker task).** A thin, general, structural seed over a representative sample of cards across types, in the A1 representation. Captures only the obvious/common/cheap/deterministic meaning; never a synonym→bank table; never over-fit. Lives as data (e.g. `cards/object_theory_seed.*`) the A1 loader reads. Authored outside the worker build, after A1′ exists.

The discriminating test for every task: *could a Sonnet worker finish it without deciding what a concept means or what a residual signifies?* If not, it is A2-class (hand) work, not a worker task.

## 4. The placement engine (per card)

Entry: `place(reading: CardReading, model_id, object_theory) -> Placement`, where `Placement` carries the emitted reconciler items and the residuals. Pure. Stages:

1. **Recognition frame** (`cards/recognition.py`, over the scaffold `read_semantic_card` exposes in Wave B0). The reader recognizes per-region disclosure functions (`sections.py`) and already maps each statement to its governing context (`semantic_read._assemble`'s `statement_owner`), but drops both from `CardReading`. B0 surfaces them additively; the frame is then a pure function of the reading, mapping each occurrence to its governing disclosure function(s) + standing — the full candidate tuple where a region leaves several open, the `UNRESOLVED` sentinel where none is established. The frame is the prior that makes uncertain statements interpretable; it narrows, it does not decide (it is the active layer). There is no separate "recognized card type" field: the construction sub-type is read structurally from the construction-history relations by stage 4 where it is needed.
2. **Object construction** (`cards/objects.py`). From the participant roster and construction-history graph (reader output), build the objects: the disclosed model, its **configurations** (a configuration is an object several observations share as subject — e.g. a memory-requirement + a score reported together), and artifacts under transformation. An observation attaches to the object it is about, not to a bank directly.
3. **Projection by constraint propagation** (`cards/project.py`, signature `project(reading, frame, objects, object_theory) -> Interpretations`). The `reading` is passed in because the object-theory's conditions test `Statement`/`Relation` content the `frame` and `objects` only reference by id. For each object, gather its attached records (from `objects` + `reading`) as the `ReadingSlice` a concept is evaluated over.
   - **Interpretations and competition.** An *interpretation* is an assignment, to each record whose recognition left it open, of a single governing function drawn from its `Frame` candidate tuple (and, where `Operand.candidates` holds several, one operand). The interpretation space is the product of those open choices; `ConceptDef.excludes`/`entails` prune it (an interpretation asserting two concepts that exclude each other is inconsistent and dropped; an entailed concept is added). A record with one candidate function and no operand ambiguity contributes no branching.
   - **Within one interpretation.** For each concept the slice `satisfies`, `project_concept` yields `(bank, sign)` per projection. Start that object's bank cell at `cell.start(BANK_BIPOLARITY[bank])` (unipolar banks open without NEG), then `cell.intersect` it to the sign's state (the projection asserts the bank applies — not SILENT — with that sign). `intersect` is the only cell operation. A cell that narrows to mask 0 (two projections demand incompatible signs, or a NEG lands on a unipolar bank) makes that interpretation **inconsistent**: the interpretation is dropped.
   - **Across surviving interpretations.** Per object per bank, the resulting cell is the **union** of the survivors' masks (every state possible under any survivor). A bank with one state across all survivors has resolved; a bank with several stays open; `ZERO` and `SILENT` never stand in for that openness. A record for which **no** interpretation survives yields no placement and goes to a residual (stage 5).
   - Sign belongs to each projection independently — a limitation on a capability signs the capability projection without touching the domain projection.
4. **Transformation-property-preservation** (`cards/transform.py`, signature `preserve(interpretations, objects, object_theory) -> Interpretations`). This stage **consumes stage 3's output** — the projections project already established per object (with the frame, so function-gated concepts are included) — it does NOT re-derive them. Within each surviving interpretation, across each construction-history edge among the objects (the reader's four lineage kinds `derived_from` / `finetuned_from` / `merged_from` / `quantized_from`, R55), a projection the **base** object holds transfers to the **derived** object only where `Projection.travels_across` warrants it for that edge-kind (R55 model (iii)); the transferred projection narrows the derived object's cell by the same `cell.start(BANK_BIPOLARITY[bank])` → `cell.intersect` discipline, and a resulting mask 0 drops that interpretation exactly as in stage 3. Where no warrant transfers a property, the derived object's corresponding cell stays **open** — never inherited and never a fabricated ZERO. The augmented interpretations (with transfers applied and cells re-unioned across survivors) are returned. This is the no-inheritance invariant generalized into the theory of what each transformation preserves.
5. **Admission + emission** (`cards/place.py`). Apply the kept admission/scope/polarity gate; emit the kept reconciler item shapes for what placed; emit residuals for the rest.

## 5. Residuals (structural, not semantically typed here)

`cards/residual.py`. A placement residual carries: the record and the object it concerns, what structure was established around it (the governing function(s), any projections its object did receive), the **per-card-detectable** reason it did not place, and the verbatim source — *where the warrant ran out*. The detectable reasons are exactly two: `no_satisfying_concept` (a BODY record no surviving interpretation placed into any bank) and `all_interpretations_dropped` (every interpretation touching it dropped by conflict — e.g. a forced NEG on a unipolar bank). It does **not** assign the seven-level semantic type (Concept/Relation/Composition/Identity/Inference/Projection), and it does **not** try to detect "an unrepresentable distinction" or an "unwarranted transfer" per card — the first is a cross-card discovery over the census (by hand), the second leaves an honest open cell, not a residual. A residual is emitted per-record: a card where some records place and others do not carries residuals for the unplaced ones even though the reading as a whole succeeded (the residual survives a successful reading). The census then reads these residuals, across cards, into the seven-level account — by hand.

The encode never resolves a residual by assimilation and never creates an anchor to clear one.

## 6. The census instrument (corpus-scale)

`cards/census.py` (+ a CLI entry): run the placement engine over the corpus (or a sample), collect residuals, and export them grouped for hand analysis — in particular **by genealogy** (families descended from a common base), so near-misses (most structure held still, one consequential difference) are cheap to find. Read-only over the capture store; writes only its export. The census is the instrument the hand-driven growth loop reads; it decides nothing.

## 7. Acceptance (lead-authored, Wave F)

- **The opaque-identifier test.** Replace an operand phrase with an opaque token throughout a card and measure how much of the correct placement survives. Structural placement survives; token-matching would not. Requires at least one fully-seeded concept family.
- **Per-dimension perturbations** (topology §9 discipline): subject-binding, projection (bank), sign, transformation-preservation, residual-structure — each scored on its own, never an aggregate count.
- **The honesty check.** A planted unfamiliar distinction must surface as a residual, not be assimilated to the nearest concept; a structural extension may legitimately *increase* identifiable residuals.
- Acceptance is **not** zero residuals. With a thin seed the engine honestly produces mostly residuals; the bar is that every placement is structural and every residual is honest.

## 8. Migration

Additive then swap, mirroring the reader (R50). The engine is built and proven standalone; `ingest_model`'s live `read_card`→`encode` path is untouched until acceptance passes. The swap (Wave E) rewires `ingest_model` to the semantic reader → the new engine, keeping the admission gate and item shapes, and retires `claims.py` + the `FACET_BANK`/`_position_for` matching. Import-Linter contracts extended so the object-theory and placement engine sit in the compute layer, never importing the pipeline.

## 9. Waves (build order)

- **A1** — `object_theory.py` (representation + reading mechanism + versioned loader). Worker. (Merged W1.1.)
- **A1′** — `object_theory.py` + `contract.py` representation revision (R55): `FunctionCondition`, `Projection.travels_across`, `BANK_BIPOLARITY`. Worker. Precedes re-specced C.
- **B0** — `semantic_read.py` additive reader extension: surface the recognition scaffold (`statement_owner` + context functions/standing) on `CardReading`. Worker. (Merged W2.0.)
- **B** — `recognition.py` (frame, off B0) + `objects.py` (object/configuration construction). Worker. (Merged W2.1, W2.2.)
- **C** — `project.py` (constraint-propagation projection; interpretations + competition; `cell.start(BANK_BIPOLARITY)` then intersect; union across survivors; conflict → dropped interpretation / residual) + `transform.py` (transfer only where `Projection.travels_across` warrants). Worker, off A1′.
- **A2** — the thin structural seed. **Hand-authored by the maintainers, after A1′ and before E.** Not a worker task.
- **D** — `residual.py` (structural residuals) + `census.py` (collect/export by genealogy). Worker.
- **E** — the swap: rewire `ingest_model`; retire `claims.py` + `encode` matching; extend contracts. Worker, lead-verified.
- **F** — acceptance: opaque-identifier test, per-dimension perturbations, honesty check. Lead-authored.

Each wave gates on ruff + mypy (both venvs) + pytest (both venvs) + `lint-imports` + `python -m model_atlas.evaluation`, one commit per task, verified and merged by the lead before the next wave. B and C depend only on A1's representation (not on A2's content), so the engine's machinery is built and unit-tested against a fixture object-theory before the real seed exists; A2 is authored before E and F.
