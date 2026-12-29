# Design — card-position-encode

Design basis (local, not published): `docs/internal/card-reader-topology.md`, `docs/internal/bank-geometry.md` (the eight-axis investigation + the geometry refinements), and rulings R48–R58. This document is public-repo-safe: it names mechanisms, not private paths.

## 1. The three objects; what is closed, open, and deferred

The project studies three things, kept apart: the **individual model** (placed in the banks), the **constitution of models** (the construction-history graph + the object-theory), and the **practice of describing models** (the reader's disclosure functions).

- **Closed:** the eight banks are the fixed respects in which a model is understood. Their closure is a testable thesis; a distinction no bank can hold surfaces as a residual, never forced.
- **Open:** the *theory of the objects* projected into them — the geometry of each axis, the concepts, the facts and derivations — is discovered from the corpus and grown by hand (R52/R53).
- **Deferred:** **QUALITY** is computed by `derive.py` (graph significance × dynamism), not read from a card. This change covers the **seven card-readable banks** (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, TRAINING); QUALITY keeps its computed path untouched (R58).

## 2. The position-space — uniform epistemology, heterogeneous geometry

Every bank admits the same account of knowledge (constraint, contradiction, implication, uncertainty, resolution); the mathematical object it is knowledge *about* differs. So one cell mechanism acts over a per-bank possibility space.

**The cell is a set of admissible CONFIGURATIONS, not named points** (R56/Astra). A configuration is a complete, well-formed position in the bank (a size point *and* a set of held facets *and* a resolved path, as the bank's geometry composes them). A cell `C_B(x) ⊆ X_B` is the configurations still possible for object `x`. The only mutation is `C' = C ∩ A` (`A` the region a fact permits); empty = inconsistent; union preserves every configuration some surviving interpretation allows. This is why establishing a second capability never contradicts the first and why more knowledge never reads as more uncertainty — the failure a point-set cell would cause.

**The geometry is a small algebra of four structure kinds, composed per bank** (`geometry.py`, content-free; the per-bank compositions are the authored seed, see `bank-geometry.md`):
- **Magnitude** — ordered points around a reference (EFFICIENCY size; context thresholds). Sign = side of reference, depth = distance.
- **Path** — ordered, possibly branching specialisation/progression (CAPABILITY math→olympiad→proof; TRAINING pretrain→SFT→preference-opt). Depth = position on the path; a model may occupy several paths at once.
- **Membership** — coexisting properties, open by default (DOMAIN subjects/languages; COMPATIBILITY formats/runtimes/licences; ARCHITECTURE variants; quant/deploy facets). Weak depth; membership is the content.
- **Graph** — actual entities + typed edges, distances grounded in the instance (LINEAGE). The seed authors the relationship vocabulary + the distance definition; the construction-history graph supplies the nodes/edges.
A bank is a **composition** of these (EFFICIENCY = magnitude × quant membership × context magnitude × deploy membership; etc.). Composition + `region(restriction)` is `geometry.py`'s main work.

**Symbolic representation, never enumerated.** A membership structure is a required-set + excluded-set bitset pair (overlap = contradiction, everything else possible); a magnitude/path is a mask over admissible points/endpoints; a graph refers to actual witnesses + unresolved boundaries; genuine disjunctions (`(Python∧Rust)∨(Go∧Java)`) are retained explicitly. The cell interface stays tiny: `start / intersect / union / empty / entails / possible`. `H(C)=log₂|C|` is exact where cheap, honest bounds/indeterminate otherwise.

**ZERO is disambiguated per bank:** a component-scale reference ≠ the bank's reference configuration ≠ a neutral navigation value ≠ absence of evidence ≠ inapplicability (SILENT). A 7B/GPTQ/128k model is zero on the size scale yet informative on quant/context. Negative evidence about a property ("not Python") is not the bank's negative pole; a unipolar bank admits no negative pole (R55 `BANK_BIPOLARITY`).

**The stored `(path_sign, path_depth, path_nodes)` row is a lossy navigation view** of the authoritative full cell, materialized under each bank's explicit navigation rule; the full cell is persisted losslessly. Navigation unifies with placement: `C⊆Q` match, `C∩Q=∅` non-match, else possible — query and assertion are expressions in one positional language.

## 3. The object-theory (content-free; the by-hand seed)

`object_theory.py` is the content-free representation + mechanism; the meaning is a thin, hand-authored seed (R54; A2-class, the maintainers).

- **Facts and derivations.** A concept's constitutive conditions test relation kind/role/status, statement predicate/polarity/modality, the record's governing disclosure function, and typed quantities the reader parsed (parameter count, bit-width, context, benchmark, token counts, head counts, …). The object-theory establishes typed **facts** and runs deterministic **derivations** over them (params × precision → weight payload; query vs key/value heads → attention kind) *before* any positional consequence — separating "what is true / what follows / where it places," so a quantity's meaning is computed once.
- **Projection as restriction.** A satisfied concept yields a **restriction** on admissible positions (direction / exact / depth-bound / depth-interval / path-prefix / node-membership / exclusion / neutrality / silence), computed from the established facts, compiling uniformly to `intersect(cell, geometry.region(restriction))`. The old sign-only projection is a special case.
- **Two authorships per named distinction** (the seed): **geometric** (where it sits, its kind, coexistence, which queries it satisfies — in `geometry.py`) and **semantic** (the constitutive conditions that make it true, with multiple routes of establishment — in the object-theory). The name is the identifier of the conclusion, not the recognition means. The retired vocabulary is a set of hypotheses; each node is probed by the five questions (`bank-geometry.md`), and a statable-but-not-yet-recognisable node is kept with recognition unresolved.

## 4. Removed, kept, reworked, added

- **Removed (the token-matchers):** `cards/claims.py` (synonym facets) and `extraction/patterns.py` (regex bank patterns), and `cards/encode.py`'s `FACET_BANK`/`_position_for` value-string lookups. Kept as *historical hypotheses* for the seed authoring, not as code.
- **Kept, unchanged:** the semantic reader (`cards/*`, incl. B0's scaffold, B1 recognition, B2 objects); the reconciler, `derive.py`, QUALITY; the admission/scope/polarity gate and the reconciler item shapes; `contract.py` `Bank`/`EvidenceType`/`BANK_BIPOLARITY`; the deterministic quantity parsers (`extraction/primitives`) — reused as legitimate typed-field/quantity decoding (NOT prose matching).
- **Reworked (the merged sign-cell C):** `cell.py` → the configuration-cell; `project.py` and `transform.py` → over configuration-cells, machinery (interpretations, competition, intersect, union, drop, provenance) reused.
- **Added:** `geometry.py` (the algebra + compositions + `region`); `object_theory.py` gains facts/derivations/restriction-projections; `place.py` (orchestration + emission); `residual.py` (structural residuals). Two hand-authored seeds: the seven-bank geometry seed, and the object-theory seed.

## 5. The placement engine (per card)

`place(reading, model_id, geometry, object_theory) -> Placement` (pure). Stages (design-faithful to the reader already merged):
1. **Recognition frame** (`recognition.py`, merged) — each record's governing disclosure function(s).
2. **Objects** (`objects.py`, merged) — the disclosed model, its configurations, artifacts under transformation.
3. **Establish facts + derivations** (`object_theory`) — the typed facts the slice warrants and their deterministic consequences, per interpretation.
4. **Project as restrictions** (`project.py`) — each satisfied concept's restriction narrows the object's bank configuration-cell by `intersect(cell, geometry.region(restriction))`; `cell.start` opens the bank's admissible space (respecting `BANK_BIPOLARITY`); an empty cell drops the interpretation; across survivors, union per bank while **keeping the interpretation-level joint cross-bank structure** (the per-bank union over-approximates).
5. **Transform** (`transform.py`) — carry individually-warranted RESTRICTIONS across construction-history edges: a base object's restriction whose rule `travels_across` the edge-kind is applied to the derived object's cell (PRESERVE); an unwarranted one leaves the derived cell open (NON-PRESERVE). The derived object otherwise establishes its own facts from its own records. Deferred downstream (R58): transform-and-recompute from a transported base fact, fact transport, and cross-edge constraints between two unresolved positions.
6. **Admission + emission** (`place.py`) — the kept gate; emit the reconciler item shapes (`model_position_cells`/`model_positions`/`model_anchors`/`model_links`/`model_metadata`) materialized from the resolved cells under each bank's navigation rule, the full cell persisted; a `PlacementResidual` for every unplaced BODY record.

## 6. Residuals

`residual.py`: a `PlacementResidual` carries the record, the object, the structure established around it, the **per-card-detectable** reason (`no_satisfying_concept` | `all_interpretations_dropped`), and the verbatim source — no seven-level semantic type (that is the census, by hand). Residuals are per-record (they survive a successful reading). With the richer geometry a residual can also be *geometrically specific* (the cell contracted to two configurations whose paths diverge at a node) — that specificity is recorded for the census, which reads residuals across cards into the research typing (missing observation / missing rule / underspecified node / incompatible disclosures).

## 7. The token-matching line

Reading a typed config field by its schema semantics is **legitimate decoding** (`model_type="llama"`, grouped-query from head-count relationships, a parsed parameter count) — a typed identifier has a referent. Only **prose-synonym/regex matching over free text** is the retired degenerate matcher. The rebuild keeps structural-field and quantity decoding; it drops `claims.py`/`patterns.py`.

## 8. Migration

Additive then swap (mirrors the reader). The engine is built and proven standalone against a fixture geometry/object-theory; `ingest_model`'s live `read_card`→`encode` path is untouched until acceptance passes. The swap rewires `ingest_model` to the semantic reader → `place`, retires `claims.py`/`patterns.py`/`encode`'s matching, and extends the Import-Linter contracts (geometry + object-theory + placement in the compute layer, never importing the pipeline). The canonical schema and MCP query/search contract stay fixed.

## 9. Waves (build order)

Merged and KEPT: A1 object-theory rep (W1.1), A1′ rep revision (W1.2), B0 reader scaffold (W2.0), B1 recognition (W2.1), B2 objects (W2.2). SUPERSEDED (reworked below): the sign-cell C1 project (W3.1) and C2 transform (W3.2).

- **G1 — `geometry.py`** (worker): the four structure kinds (magnitude/path/membership/graph), composition, `region(restriction)`, open/closed enumeration honesty, versioned; a fixture geometry. Defines admissible composite configurations BEFORE the cell is built against it.
- **OT⁺ — `object_theory.py`** (worker): typed facts + deterministic derivations + projection-as-restriction over a geometry; extend the fixture.
- **PC — `cell.py` → configuration-cell** (worker): possibility set over a geometry's configurations; `start/intersect/union/empty/entails/possible`; sign/depth/path projections; symbolic membership (required/excluded), masks for scales/paths, graph witnesses; `H=log₂|C|` where cheap.
- **PJ — `project.py` rework** (worker): establish facts/derivations + project restrictions onto configuration-cells; interpretations/competition/drop reused; keep the interpretation-level joint cross-bank structure.
- **PT — `transform.py` rework** (worker): per-fact `travels_across`; preserve / transform-and-recompute / non-preserve; the derived recomputes.
- **SEEDS — the seven-bank geometry seed + object-theory seed** (HAND, the maintainers, after PC; thin, R54; `bank-geometry.md` is the basis).
- **PL — `place.py` + `residual.py`** (worker): the orchestration + emission + per-record residuals, against the seeded geometry/object-theory.
- **E — the swap** (worker, lead-verified): rewire `ingest_model`; retire `claims.py`/`patterns.py`/`encode` matching; extend contracts.
- **F — acceptance** (lead): the opaque-identifier test, per-dimension perturbations, the honesty check, and the geometry's open-region honesty.

Each worker wave: sync to main first; gate ruff + mypy + pytest (both venvs) + `lint-imports` + `python -m model_atlas.evaluation`; one commit; lead verify + merge. The discriminating rule holds throughout: a worker task never decides what a concept *means*, which distinction a bank *draws*, or what a residual *signifies* — that is the hand-authored geometry/object-theory seeds and the census.
