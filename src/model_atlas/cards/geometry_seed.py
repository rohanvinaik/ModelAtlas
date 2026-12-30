"""The authored bank geometry seed (SEED-GEOM, R57/R58/R59): the seven card-readable banks'
compositions in the `geometry` algebra.

HAND-AUTHORED (not a worker artifact): this is thesis content — which distinctions each bank draws,
their references, orderings and cutoffs (R54: thin; only the obvious, cheap, deterministic structure;
everything finer is an honest residual grown by hand over the census). The algebra lives in
`geometry.py`; only the authored distinctions live here. QUALITY is deferred (computed by `derive.py`).

Basis: `docs/internal/bank-geometry.md`. Versioned by `GEOMETRY_VERSION`.

Status: thin first seed. EFFICIENCY (the accepted worked example, R59) is authored. The other six banks
are authored incrementally on this same template; until then they resolve nothing and every disclosure
about them is an honest residual.
"""

from __future__ import annotations

from ..contract import Bank
from .geometry import BankGeometry, Magnitude, Membership, compose_for_bank

GEOMETRY_VERSION = "seed:1"

# --- EFFICIENCY ---------------------------------------------------------------
# A size magnitude composed with a quantization membership (bank-geometry.md §EFFICIENCY).
# The size points are approximate parameter classes; the cutoffs (in billions) define their real
# extents, so `sub-1B` is the smallest catch-all class [0, 0.5B) and `frontier-class` is the top
# catch-all [100B, inf). Both extremes are closed classes (no open end), so an EXACT placement at
# either is honest — it is that class, not a specific point with unresolved neighbours. Sign is the
# side of the 7B reference (+ = larger); depth is the distance.
_SIZE = Magnitude(
    id="size",
    points=(
        "sub-1B",
        "1B-class",
        "3B-class",
        "7B-class",
        "13B-class",
        "30B-class",
        "70B-class",
        "frontier-class",
    ),
    reference="7B-class",
    boundaries=(0.5, 1.5, 5.0, 10.0, 20.0, 50.0, 100.0),
)
# Quantization as an open membership: for now a single boolean member; the specific method
# (AWQ/GPTQ/bnb) is a deliberate residual (R59) until a typed-operand->membership resolver is built.
_QUANTIZATION = Membership(id="quantization", names=("quantized",), open=True)

EFFICIENCY = compose_for_bank(Bank.EFFICIENCY, (_SIZE, _QUANTIZATION), GEOMETRY_VERSION)

# --- the seed -----------------------------------------------------------------
SEED_GEOMETRY: dict[Bank, BankGeometry] = {
    Bank.EFFICIENCY: EFFICIENCY,
}
"""The authored geometry per card-readable bank. A bank absent here resolves nothing yet (honest
abstention); its disclosures become residuals the census shapes for later hand authoring."""
