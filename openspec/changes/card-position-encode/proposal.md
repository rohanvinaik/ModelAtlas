# Rebuild the card-reading → bank-position encode as recognition + constraint propagation

## Why

The reader (`card-reader-semantic-port`, complete) reads a model card into typed statements, relations, and residuals. The step that turns that reading into signed bank positions is still the legacy bridge: `cards/claims.py` holds a closed facet vocabulary with per-facet synonym lists, and `cards/encode.py` maps a matched facet to a bank through `FACET_BANK` and maps bank values to signs through `_position_for` lookup tables. Both are **token/value matching** — a word (or a literal value) is matched to a bank.

Token matching is the wrong mechanism here. In an open, structured text space, with no large training corpus and no heavy compute, matching tokens to a fixed concept frame cannot work and is not what this project is. A model card is **not** an open-domain text: it is a recognized *type*. The meaning of an uncertain phrase is fixed by the type and the structural context it sits in — its subject, its relation, its disclosure function, its polarity, its connections to other statements in the card — not by parsing the phrase in the abstract.

The correct mechanism (design basis in `docs/internal/card-reader-topology.md`, rulings R48–R54): **recognize the card's type first, then narrow a connection from the typed reading into the fixed, typed concept frame by constraint propagation** — the same move the project's own `cell.py` already embodies (`intersect` narrows a cell; it never widens), and the same shape used elsewhere on this workbench (a trial-design solver that intersects typed premises to a fixed point and names a conflict rather than resolving it by fiat; a story-understanding engine that recognizes a type and then places uncertain observations by elimination). Meaning is read from grammar and structure, never from a word lookup.

Two principles govern the design:

- **The banks are closed; the object-theory is open.** The eight banks (ARCHITECTURE, CAPABILITY, EFFICIENCY, COMPATIBILITY, LINEAGE, DOMAIN, QUALITY, TRAINING) are the fixed *respects* in which a model is understood — a substantive, testable thesis about what questions suffice. The *theory of the objects* projected into them — what each concept is, which relations and transformations constitute a model, what sameness means under each projection — is deliberately left open and discovered from the corpus.
- **The residual is first-class.** Proper, specific abstention on an unnamed standard is how a structural approach discovers its own gaps. The encode never folds a concept into the nearest anchor, and never invents an anchor, to avoid a residual — that would manufacture a fact the trust fence forbids and would destroy the very evidence that reveals what the representation is missing. A residual can survive a fully successful reading: a distinction the atlas cannot yet express is a residual even when every bank it *can* place is placed correctly.

## What changes

- **Retire the token-matcher.** Remove `cards/claims.py`'s facet/synonym vocabulary and `cards/encode.py`'s `FACET_BANK` and `_position_for` value-matching. Keep the admission/scope/polarity gate (a position is written only for a `this_model`-scoped, admitted, positive statement) and the item-emission shape the reconciler consumes.
- **Build the placement engine.** A versioned, intensional **object-theory** (what each seeded concept/relation is, in constitutive relationships, and how it projects onto which banks with which sign); a **recognition frame** that consumes the reader's recognized type and disclosure functions; **object construction** (the disclosed model, its configurations, and artifacts under transformation, from the participant roster and construction-history graph); and the **constraint-propagation projection** that narrows the banks' cells over the object-theory, unions across surviving interpretations, signs per projection, and carries the transformation-property-preservation discipline (the no-inheritance invariant generalized: what evidence travels across quantization / fine-tuning / merge / adapter / reformat / re-serve, on what warrant).
- **Emit first-class residuals and a census instrument.** The encode emits structurally rich residuals (what it established, what failed to place, where the warrant ran out); a corpus-scale census collects and exports them, organized by genealogy (families descended from a common base) for near-miss comparison.
- **Seed thin.** A thin, general, structural object-theory seed, drawn from a representative sample of cards across types, capturing only the obvious, common, cheap, deterministic meaning — never over-fit, never token-matched. Everything past the blindingly-obvious is honest residual.

## What this change does NOT do

- It does **not** automate the growth loop. Reasoning over the census — gap vs cruft, missing-concept vs missing-structure vs missing-projection — and extending the object-theory is **hand-driven** by the maintainers over the actual results. No automated or self-promoting grower (R52/R53: the system's own output never confirms a rule).
- It does **not** change the eight banks, the `cell.py` geometry, the reconciler, the `derive.py` graph-level compute, the MCP query/search contract, or the semantic reader itself.

## Migration

Additive. The new placement engine is built and proven standalone beside the live `read_card`→`encode` path, which keeps running unchanged. When the new engine passes acceptance, the live ingest path (`ingest_model`) swaps from `read_card`→`encode` to the semantic reader → the new engine, and `claims.py` with the `FACET_BANK`/`_position_for` matching retires. This mirrors the reader's own additive-then-swap migration.
