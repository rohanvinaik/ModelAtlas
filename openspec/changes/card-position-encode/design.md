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
- **A2 — the seed (hand-authored by the maintainers; NOT a worker task).** A thin, general, structural seed over a representative sample of cards across types, in the A1 representation. Captures only the obvious/common/cheap/deterministic meaning; never a synonym→bank table; never over-fit. Lives as data (e.g. `cards/object_theory_seed.*`) the A1 loader reads. Authored outside the worker build, after A1 exists.

The discriminating test for every task: *could a Sonnet worker finish it without deciding what a concept means or what a residual signifies?* If not, it is A2-class (hand) work, not a worker task.

## 4. The placement engine (per card)

Entry: `place(reading: CardReading, model_id, object_theory) -> Placement`, where `Placement` carries the emitted reconciler items and the residuals. Pure. Stages:

1. **Recognition frame** (`cards/recognition.py`, over the scaffold `read_semantic_card` exposes in Wave B0). The reader recognizes per-region disclosure functions (`sections.py`) and already maps each statement to its governing context (`semantic_read._assemble`'s `statement_owner`), but drops both from `CardReading`. B0 surfaces them additively; the frame is then a pure function of the reading, mapping each occurrence to its governing disclosure function(s) + standing — the full candidate tuple where a region leaves several open, the `UNRESOLVED` sentinel where none is established. The frame is the prior that makes uncertain statements interpretable; it narrows, it does not decide (it is the active layer). There is no separate "recognized card type" field: the construction sub-type is read structurally from the construction-history relations by stage 4 where it is needed.
2. **Object construction** (`cards/objects.py`). From the participant roster and construction-history graph (reader output), build the objects: the disclosed model, its **configurations** (a configuration is an object several observations share as subject — e.g. a memory-requirement + a score reported together), and artifacts under transformation. An observation attaches to the object it is about, not to a bank directly.
3. **Projection by constraint propagation** (`cards/project.py`). For each statement/relation, the *relation's* semantics + the object-theory decide which bank(s) it bears on and the sign at each projection (a relation, not the operand's words, carries the bank/sign). Narrow that entity's bank cells by `cell.intersect` within an interpretation. Where more than one interpretation survives, the cell retains the states possible under **any** surviving interpretation (union across alternatives); resolution proceeds at the specificity the evidence supports (a bank may settle while another stays open). Sign belongs to the proposition *at each projection* — a limitation on a capability does not reverse the domain association.
4. **Transformation-property-preservation** (`cards/transform.py`). The no-inheritance invariant generalized: across a construction-history edge (quantize / fine-tune / distill / merge / adapter / reformat / re-serve / template-fix), decide which established properties travel to the derived object, on what warrant — and which must be remeasured and so do not travel. A property travels only on a stated or structurally-warranted basis; otherwise the derived object's cell stays open (not inherited).
5. **Admission + emission** (`cards/place.py`). Apply the kept admission/scope/polarity gate; emit the kept reconciler item shapes for what placed; emit residuals for the rest.

## 5. Residuals (structural, not semantically typed here)

`cards/residual.py` (extends the reader's `Residual`). A placement residual carries: the object and reading it arose from, what structure was established, which projection(s) it would have borne on, why it did not place (no satisfying concept; competing interpretations unresolved; a distinction present but unrepresentable; a transformation whose preservation is unwarranted), and the verbatim source — *where the warrant ran out*. It does **not** assign the seven-level semantic type (Concept/Relation/Composition/Identity/Inference/Projection) — that is a discovery over the census, by hand. A residual may be emitted for a distinction the card makes that the object-theory cannot express, even when every placeable bank placed correctly (it survives a successful reading).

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

- **A1** — `object_theory.py` (representation + reading mechanism + versioned loader). Worker.
- **A2** — the thin structural seed. **Hand-authored, after A1.** Not a worker task.
- **B0** — `semantic_read.py` additive reader extension: surface the recognition scaffold (`statement_owner` + context functions/standing) on `CardReading`. Worker.
- **B** — `recognition.py` (frame, off B0) + `objects.py` (object/configuration construction). Worker. (`objects.py` merged as W2.2.)
- **C** — `project.py` (constraint-propagation projection; intersect; union across interpretations; sign per projection) + `transform.py` (transformation-property-preservation). Worker.
- **D** — `residual.py` (structural residuals) + `census.py` (collect/export by genealogy). Worker.
- **E** — the swap: rewire `ingest_model`; retire `claims.py` + `encode` matching; extend contracts. Worker, lead-verified.
- **F** — acceptance: opaque-identifier test, per-dimension perturbations, honesty check. Lead-authored.

Each wave gates on ruff + mypy (both venvs) + pytest (both venvs) + `lint-imports` + `python -m model_atlas.evaluation`, one commit per task, verified and merged by the lead before the next wave. B and C depend only on A1's representation (not on A2's content), so the engine's machinery is built and unit-tested against a fixture object-theory before the real seed exists; A2 is authored before E and F.
