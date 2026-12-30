"""The authored object-theory seed (SEED-OT, R57/R59): the thin concepts that identify a model's
properties from warranted structure and place them on the bank geometry.

HAND-AUTHORED (not a worker artifact): this is thesis content — what each concept IS and what
warrants it (R54: thin; only the obvious, cheap, deterministic distinctions; everything finer is an
honest residual). A concept establishes a fact or a membership; `geometry_seed` supplies the
positional consequences. Reading a typed field or a parsed quantity is legitimate decoding; prose
synonym matching is not (R56). Basis: `docs/internal/bank-geometry.md`.

Status: thin first seed — EFFICIENCY (the accepted worked example, R59). The other six banks are
authored incrementally on this template.

The property-name contract: `parameter-scale` expects a parsed quantity of property `parameter_count`,
bound to the disclosed model and of role `total` (R59 measurement role) — the ingest/placement layer
builds the quantities that way.
"""

from __future__ import annotations

from ..contract import Bank
from .geometry import EXACT, NODE_MEMBERSHIP
from .object_theory import (
    ConceptDef,
    FactRule,
    ObjectTheory,
    QuantityCondition,
    RestrictionRule,
    StatementCondition,
)

OBJECT_THEORY_VERSION = "seed:1"

# --- EFFICIENCY ---------------------------------------------------------------
# The size magnitude node resolved from the parsed parameter count through the authored cutoffs
# (G2 `point_from`); the sign and depth fall out of the geometry, not this concept.
PARAMETER_SCALE = ConceptDef(
    id="parameter-scale",
    constitutive=(QuantityCondition(property="parameter_count"),),
    facts=(FactRule(property="parameter_count", quantity="parameter_count"),),
    restrictions=(
        RestrictionRule(bank=Bank.EFFICIENCY, kind=EXACT, target="size", point_from="parameter_count"),
    ),
)
# A stated `quantized_from` (on the derivative, by the reader's subject binding) holds the generic
# `quantized` membership. The specific method is a deliberate residual (R59).
QUANTIZED = ConceptDef(
    id="quantized",
    constitutive=(StatementCondition(predicate="quantized_from"),),
    restrictions=(
        RestrictionRule(bank=Bank.EFFICIENCY, kind=NODE_MEMBERSHIP, target="quantization", values=("quantized",)),
    ),
)

SEED_THEORY = ObjectTheory(
    concepts=(PARAMETER_SCALE, QUANTIZED),
    object_theory_version=OBJECT_THEORY_VERSION,
)
"""The authored object-theory. Thin by design; grown by hand over the residual census (R52/R53)."""
