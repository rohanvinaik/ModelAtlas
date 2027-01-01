# Design — card-position-encode

Design basis (local, not published): `docs/internal/card-reader-topology.md`, `docs/internal/bank-geometry.md` (the eight-axis investigation + the geometry refinements), and rulings R48–R59. This document is public-repo-safe: it names mechanisms, not private paths.

## 1. The three objects; what is closed, open, and deferred

The project studies three things, kept apart: the **individual model** (placed in the banks), the **constitution of models** (the construction-history graph + the object-theory), and the **practice of describing models** (the reader's disclosure functions).

- **Closed:** the eight banks are the fixed respects in which a model is understood. Their closure is a testable thesis; a distinction no bank can hold surfaces as a residual, never forced.
- **Open:** the *theory of the objects* projected into them — the geometry of each axis, the concepts, the facts and derivations — is discovered from the corpus and grown by hand (R52/R53).
- **Deferred:** **QUALITY** is computed by `derive.py` (graph significance × dynamism), not read from a card. This change covers the **seven card-readable banks** (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, TRAINING); QUALITY keeps its computed path untouched (R58).

## 2. The position-space — uniform epistemology, heterogeneous geometry

Every bank admits the same account of knowledge (constraint, contradiction, implication, uncertainty, resolution); the mathematical object it is knowledge *about* differs. So one cell mechanism acts over a per-bank possibility space.

**The cell holds admissible configurations** (R56). A configuration is a complete, well-formed position in the bank (a size point *and* a set of held facets *and* a resolved path, as the bank's geometry composes them). A cell `C_B(x) ⊆ X_B` is the configurations still possible for object `x`. The only mutation is `C' = C ∩ A` (`A` the region a fact permits); empty = inconsistent; union preserves every configuration some surviving interpretation allows. This is why establishing a second capability never contradicts the first and why more knowledge never reads as more uncertainty — the failure a point-set cell would cause.

**The geometry is a small algebra of four structure kinds, composed per bank** (`geometry.py`, content-free; the per-bank compositions are the authored seed, see `bank-geometry.md`):
- **Magnitude** — ordered points around a reference (EFFICIENCY size; context thresholds). Sign = side of reference, depth = distance.
- **Path** — ordered, possibly branching specialisation/progression (CAPABILITY math→olympiad→proof; TRAINING pretrain→SFT→preference-opt). Depth = position on the path; a model may occupy several paths at once.
- **Membership** — coexisting properties, open by default (DOMAIN subjects/languages; COMPATIBILITY formats/runtimes/licences; ARCHITECTURE variants; quant/deploy facets). Weak depth; membership is the content.
- **Graph** — actual entities + typed edges, distances grounded in the instance (LINEAGE). The seed authors the relationship vocabulary + the distance definition; the construction-history graph supplies the nodes/edges.
A bank is a **composition** of these (EFFICIENCY = magnitude × quant membership × context magnitude × deploy membership; etc.). Composition + `region(restriction)` is `geometry.py`'s main work.

**Symbolic representation, never enumerated.** A membership structure is a pair of required and excluded sets (overlap = contradiction, everything else possible); a magnitude/path is a mask over admissible points/endpoints; a graph refers to actual witnesses + unresolved boundaries; genuine disjunctions (`(Python∧Rust)∨(Go∧Java)`) are retained explicitly. The cell interface stays tiny: `start / intersect / union / empty / entails / possible`. `H(C)=log₂|C|` is exact where cheap, honest bounds/indeterminate otherwise.

**ZERO is disambiguated per bank:** a component-scale reference ≠ the bank's reference configuration ≠ a neutral navigation value ≠ absence of evidence ≠ inapplicability (SILENT). A 7B/GPTQ/128k model is zero on the size scale yet informative on quant/context. Negative evidence about a property ("not Python") is not the bank's negative pole; a unipolar bank admits no negative pole (R55 `BANK_BIPOLARITY`).

**The stored `(path_sign, path_depth, path_nodes)` row is a lossy navigation view** of the authoritative full cell, materialized under each bank's explicit navigation rule; the full cell is persisted losslessly. Navigation unifies with placement: `C⊆Q` match, `C∩Q=∅` non-match, else possible — query and assertion are expressions in one positional language.

## 3. The object-theory (content-free; the by-hand seed)

`object_theory.py` is the content-free representation + mechanism; the meaning is a thin, hand-authored seed (R54; A2-class, the maintainers).

- **Facts and derivations.** A concept's constitutive conditions test relation kind/role/status, statement predicate/polarity/modality, the record's governing disclosure function, and typed quantities the reader parsed (parameter count, bit-width, context, benchmark, token counts, head counts, …). The object-theory establishes typed **facts** and runs deterministic **derivations** over them (params × precision → weight payload; query vs key/value heads → attention kind) *before* any positional consequence — separating "what is true / what follows / where it places," so a quantity's meaning is computed once.
- **Projection as restriction.** A satisfied concept yields a **restriction** on admissible positions (direction / exact / depth-bound / depth-interval / path-prefix / node-membership / exclusion / neutrality / silence), computed from the established facts, compiling uniformly to `intersect(cell, geometry.region(restriction))`. The old sign-only projection is a special case.
- **Two authorships per named distinction** (the seed): **geometric** (where it sits, its kind, coexistence, which queries it satisfies — in `geometry_seed.py`) and **semantic** (the constitutive conditions that make it true, with multiple routes of establishment — in the object-theory). The name is the identifier of the conclusion, not the recognition means. The retired vocabulary is a set of hypotheses; each node is probed by the five questions (`bank-geometry.md`), and a statable-but-not-yet-recognisable node is kept with recognition unresolved.

## 4. Removed, kept, reworked, added

- **Removed (the token-matchers):** `cards/claims.py` (synonym facets) and `extraction/patterns.py` (regex bank patterns), and `cards/encode.py`'s `FACET_BANK`/`_position_for` value-string lookups. Kept as *historical hypotheses* for the seed authoring, not as code.
- The semantic channels supply the same statements plus measurement qualifiers. Recognition, object construction, QUALITY, bank polarity and reconciler tables retain their existing roles. Positive admission now also governs anchors. Typed field decoders live in `extraction/primitives.py`.
- **Reworked (the merged sign-cell C):** `cell.py` → the configuration-cell; `project.py` and `transform.py` → over configuration-cells, machinery (interpretations, competition, intersect, union, drop, provenance) reused.
- **Added:** `geometry.py` (the algebra + compositions + `region`); `object_theory.py` gains facts/derivations/restriction-projections; `place.py` (orchestration + emission); `residual.py` (structural residuals). Two hand-authored seeds: the seven-bank geometry seed, and the object-theory seed.

## 5. The placement engine (per card)

`place(reading, model_id, geometry, object_theory) -> Placement` (pure). Stages (design-faithful to the reader already merged):
1. **Recognition frame** (`recognition.py`, merged) — each record's governing disclosure function(s).
2. **Objects** (`objects.py`, merged) — the disclosed model, its configurations, artifacts under transformation.
3. **Establish facts + derivations** (`object_theory`) — the typed facts the slice warrants and their deterministic consequences, per interpretation.
4. **Project as restrictions** (`project.py`) — each satisfied concept's restriction narrows the object's bank configuration-cell by `intersect(cell, geometry.region(restriction))`; `cell.start` opens the bank's admissible space (respecting `BANK_BIPOLARITY`); an empty cell drops the interpretation; across survivors, union per bank while **keeping the interpretation-level joint cross-bank structure** (the per-bank union over-approximates).
5. **Transform** (`transform.py`) — carry individually-warranted RESTRICTIONS across construction-history edges: a base object's restriction whose rule `travels_across` the edge-kind is applied to the derived object's cell (PRESERVE); an unwarranted one leaves the derived cell open (NON-PRESERVE). The derived object otherwise establishes its own facts from its own records. Deferred downstream (R58): transform-and-recompute from a transported base fact, fact transport, and cross-edge constraints between two unresolved positions.
6. **Admission + emission** (`place.py`) — the kept gate; emit the reconciler item shapes (`model_position_cells`/`model_positions`/`model_anchors`/`model_links`/`model_metadata`) materialized from the resolved cells under each bank's navigation rule, the full cell persisted; a `PlacementResidual` for every unplaced record and every unused established fact, including partial uses.

## 6. Residuals

`residual.py`: a `PlacementResidual` carries the record, the object, the structure established around it, the **per-card-detectable** reason (including absent constituents, dropped interpretations, established facts lacking a projection, missing geometry, divergent configurations, reader residuals and unattached records), and the verbatim source — no seven-level semantic type (that is the census, by hand). Residuals are per-record (they survive a successful reading). With the richer geometry a residual can also be *geometrically specific* (the cell contracted to two configurations whose paths diverge at a node) — that specificity is recorded for the census, which reads residuals across cards into the research typing (missing observation / missing rule / underspecified node / incompatible disclosures).

## 7. The token-matching line

Reading a typed config field by its schema semantics is **legitimate decoding** (`model_type="llama"`, grouped-query from head-count relationships, a parsed parameter count) — a typed identifier has a referent. Only **prose-synonym/regex matching over free text** is the retired degenerate matcher. The rebuild keeps structural-field and quantity decoding; it drops `claims.py`/`patterns.py`.

## 8. Migration

The standalone engine and census precede acceptance (F). The uncommitted candidate wires `ingest_model` to that same engine so the lead can exercise the proposed integration. Running that checkout selects the new path. Keep the deployed reader on its previous revision until F passes. Adoption (E) is one change, with no parallel production writers or fallback matcher. The canonical schema and MCP tool interface stay fixed.

## 9. Waves (build order)

Merged and KEPT: A1 object-theory rep (W1.1), A1′ rep revision (W1.2), B0 reader scaffold (W2.0), B1 recognition (W2.1), B2 objects (W2.2). SUPERSEDED (reworked below): the sign-cell C1 project (W3.1) and C2 transform (W3.2).

- **G1 — `geometry.py`** (worker): the four structure kinds (magnitude/path/membership/graph), composition, `region(restriction)`, open/closed enumeration honesty, versioned; a fixture geometry. Defines admissible composite configurations BEFORE the cell is built against it.
- **OT⁺ — `object_theory.py`** (worker): typed facts + deterministic derivations + projection-as-restriction over a geometry; extend the fixture.
- **PC — `cell.py` → configuration-cell** (worker): possibility set over a geometry's configurations; `start/intersect/union/empty/entails/possible`; sign/depth/path projections; symbolic membership (required/excluded), masks for scales/paths, graph witnesses; `H=log₂|C|` where cheap.
- **PJ — `project.py` rework** (worker): establish facts/derivations + project restrictions onto configuration-cells; interpretations/competition/drop reused; keep the interpretation-level joint cross-bank structure.
- **PT** transfers only warranted restrictions. Recomputing transported facts remains deferred.
- **Repair and bridge** bind conditions to their witnesses, close facts per object, preserve rule identity, carry typed evidence and encode reversible snapshots.
- **PL** emits only admitted positive disclosures for the model. Parameter scale consumes only its own total. Account for unprojected facts even on successful records (R59).
- **SEEDS** define seven thin bank geometries, navigation rules and their constitutive conditions for review.
- **Census** exports residuals grouped by genealogy from frozen inputs.
- **F** is lead acceptance including independent perturbations, opaque operands and open ends.
- **E** adopts the swap after F. The hand-build supplies the candidate wiring in the working tree for review. Its presence there implies neither acceptance nor permission to deploy.

## 10. Evidence contract

`collect_evidence(reading, *, config, safetensors_info, base_model, pipeline_tag, library_name, license_id, captured_at, quantities)` returns an `Evidence`. All keyword inputs are optional. It retains the original reading, the augmented semantic reading, typed quantities, record ID to source text and capture time. `place(reading, model_id, geometry, object_theory, evidence=...)` returns items, residuals, the recognition frame, object attachments and the surviving interpretations. Without evidence, placement collects the card alone and accepts explicit quantities and a timestamp. Live builds sample the clock once. Frozen observations supply their UTC capture time. Standalone callers can leave time empty.

**Why use records for fields?** Each projection needs an identifiable subject, scope, standing and warrant. A configuration field produces a literal with a stable field ID, structural provenance and a source value. It passes through the same attachment, admissibility and projection as a card statement. The bridge retains card spans against the BOM-stripped source. A spanless front-matter or hub field keeps its scalar. Decoded configuration and tensor objects retain the relevant input as sorted JSON because the API has already discarded its original whitespace. The reader's rule and provenance identify how an operand was obtained. Kind priors fill absent task predicates with interpolated claims. A censor reports an explicit disagreement and leaves the statement intact.

A `Quantity` carries subject, property, value, unit, exactness, optional upper end, evidence record IDs and measurement role. Attachment requires the subject to identify the object and **all** cited records to attach to that object. The disclosed participant, its object ID, `this_model` and the concrete model ID identify the same subject. No identifier substring is evidence. An unattached measurement remains inspectable. A function condition filters the eligible witnesses before testing any predicate. Separate conditions may require multiple records on the same object. Records governed by the same context share its choice. Alternatives indistinguishable under the supplied theory need no extra product dimension.

- A whole parameter count converts to billions. Explicit K, M and B operands scale to the same unit. An unqualified disclosed size denotes total. Active and trainable counts stay separate, including the second count in `30B-A3B`. Comparisons provide no implicit total. The safetensors element total and sum across dtypes are separate witnesses. PEFT artifact counts describe trainable weights. Byte sizes, name fragments and unknown units cannot set size.
- The production size rule requires a positive `parameter_count`, unit `B` and role `total`. Materialize a point or depth only from one unambiguous exact measurement. Equivalent witnesses retain their individual citations. Differences in value, high end, exactness, role or unit across established facts of one subject and property block dependent calculations. The engine keeps those facts for inspection. A numeric interval keeps both endpoints. A bound has no direction in this representation. Neither participates in scalar arithmetic. Estimates may propagate as estimates. Incomplete numeric slots stay unread.
- Each object and interpretation closes facts across all satisfied concepts before resolving any rule. A derivation waits for its dependencies. Sum, difference, min and max require matching units. Product and ratio use the rule's declared output unit. Division by zero and nonfinite results produce no fact. An unresolved cycle cannot generate a new premise. A successful restriction retains the originating rule, input properties and source records through transfer. Only explicit `travels_across` permits crossing a particular edge. The current seed grants no default transfers.

## 11. Seed decisions for review

Both seed versions are `seed:2`. One predicate can establish a typed identity on its own axis. `value_from` copies that identity, `named_only` requires a declared member and `point_from` lets a magnitude choose the numeric class. Free prose operands cannot select a named node. Paths allow unnamed descendants, memberships allow additional members, and both production magnitude scales have closed terminal classes. On an open scale an exact endpoint retains the unnamed extension. A sign may then be known with depth unresolved.

| Bank | Established structure | Navigation rule and limits |
| --- | --- | --- |
| EFFICIENCY | Total parameter scale, quantized derivative or configured quantizer, context length. A method name and bit width remain inspectable. | Size alone determines signed distance from 7B. Higher means larger. Class boundaries in billions are 0.5, 1.5, 5, 10, 20, 50 and 100, inclusive on the upper class. The historical `sub-1B` class covers values below 0.5B. Context boundaries are 32,768, 131,072 and 1,000,000 tokens. A sliding window alone supplies no maximum context. Neither quantization nor context implies deployability. |
| ARCHITECTURE | Configuration class or model type identifies a backbone. Attention head counts, multiple experts, state-space and RoPE variants are independent facets. | Decoder-only is the reference. Encoder-only, encoder-decoder, vision transformer and the non-transformer branch are one step away. Mamba, RWKV and diffusion are two. An independent variant alone supplies no backbone depth. |
| CAPABILITY | Named task IDs coexist. A positive `supports` in a capability context warrants generic support and retains its unresolved operand. | Use the deepest established path, with declared order breaking ties. Text generation is the task reference and a distinct task or generic support gives one step. The math, olympiad and proof chain and the completion to generation chain await structural recognizers. A task supplies no unstated modality. |
| COMPATIBILITY | Distinguish a runtime, an observed tensor format, a declared format, the license and a decoded license category. | Transformers is the runtime reference. Another recognized runtime gives one step. Format and license evidence alone never promise a runtime, conversion or hardware support. |
| DOMAIN | Keep natural languages, programming languages, subject IDs and training sources on separate open axes. | Any declared language or subject gives one step. More memberships add detail at that depth. A dataset ID alone cannot certify subject or demonstrated skill. |
| TRAINING | Explicit pretrain, SFT and preference optimization stages coexist with independent method, adapter and data disclosures. | Use unsigned distance from SFT. Pretraining and preference optimization are each one step away on opposite sides of the ordered path. A fine-tune edge establishes a method only. Neither a later stage nor an adapter proves an undocumented SFT step. |
| LINEAGE | Preserve every direct derivation, fine-tune, quantization and merge parent with its relation. Family is a separate explicit membership. | The graph uses maximum generational depth. A direct edge establishes a lower bound of one and an open upper bound. Navigation reports the witnessed lower bound. Missing parents never certify a root. Family alone supplies no distance. |

QUALITY remains downstream. ARCHITECTURE, LINEAGE and TRAINING open without a negative pole. Bipolar banks retain both poles even when this seed establishes only one side. Missing evidence supplies no neutral position. For the disclosed object a navigation row needs agreement on sign and depth across surviving alternatives. Disagreeing paths supply no asserted path. Anchors require a positive admitted witness and a named identity entailed in every alternative within the existing bank vocabulary. This excludes negative anchor weights and independent automatic label additions.

## 12. Persistence and replacement contract

**Why one snapshot?** Independently replacing seven marginal cells would admit cross-bank combinations that no interpretation supported. One atomic metadata value carries all joint rows and the geometry needed to interpret them across seed revisions.

`model_metadata(model_id, 'card_position_cell')` has `value_type='json'`. `cards.snapshot` writes version 1 as canonical JSON and refuses unknown versions on decode. The envelope includes model ID, capture time, reader, theory and geometry versions. Each used bank declares its axes, polarity, navigation, cutoffs, path parents, open flags and graph distance once. Each object lists ordered bank columns and one row per surviving joint alternative. A cell is a disjunction of symbolic boxes, each containing silence or all axis parts. Parts preserve points and beyond markers, required and excluded sets, and graph witnesses, exclusions and depth bounds. `decode_snapshot(value).joint(object_id)` returns the same `ObjectJoint` interface, including `marginal` and `admits`. A marginal is reconstructed by union. Never multiply the marginals to recover rows.

- `model_position_cells.mask` stays a hexadecimal four-state projection. The row's layer is the weakest supporting standing. Its warrant cites the contributing records' provenance. A cell may survive without a scalar navigation row. New placement items use `card_place:1`. Held content keeps its existing route. The graph spells `finetuned_from` as `fine_tuned_from` and keeps `derived_from` generic.
- Every build emits a complete replacement, including an empty result. The caller applies a record within its transaction. The metadata upsert replaces the former joint. Absent card-owned positions, links and anchors become superseded. Absent bank/layer pairs get an audited null mask, empty warrant and `superseded:card` stamp because their table has no status column. Query readers skip these tombstones. A later upsert can restore them. The old front-matter, prose and presumption families remain retractable.
- A full replacement also takes over legacy deterministic architecture and size, and the previous deterministic and certifier anchor stamps. It clears the two cached size projections when no total settles. Unrelated rows and derived QUALITY have independent ownership. Older JSONL still decodes with no residual list. Current JSONL carries the full snapshot and structural residuals. The census can regenerate residuals directly from captured inputs without querying the network database.

## 13. Residual census

Run `python -m model_atlas.census --store <capture-store> --output <new-file.jsonl>`. Optional `--limit N` takes the first N sorted model IDs. The reader selects the latest captured revision per model with the store's SHA tie break. A new export must be outside the capture store. The command performs no database, network or capture writes.

Each `model-atlas.residual-census/1` line describes one observed model, including models with no gaps. The export orders weakly connected families by a stable identifier, then models by ID. Missing parents connect siblings. All roots of a merge are retained and a cycle with no observed root uses its smallest ID. Groups use structural features including predicate, role, function, scope, polarity, measurement unit and exactness. Every group includes counts and the original residuals. The process holds compressed reports in memory until the last connecting edge is known.

A residual can explain a dropped interpretation, missing geometry, unattached measurement, failed admission, missing concept, unresolved operand, reader gap or divergent surviving regions. Facts consumed by a derivation count as used only when its result contributes to a restriction. A single record can therefore yield both a placement and a residual. No census frequency promotes a rule.
