"""The authored seed (SEED-GEOM/SEED-OT) loads and resolves as intended (R59).

A thin check that the hand-authored geometry + object-theory seeds compose, and that the EFFICIENCY
size magnitude resolves a parsed parameter count to the right signed-depth node through its cutoffs.
"""

from __future__ import annotations

import pytest

from model_atlas.cards.geometry import Magnitude, point_for_quantity
from model_atlas.cards.geometry_seed import SEED_GEOMETRY
from model_atlas.cards.object_theory_seed import SEED_THEORY
from model_atlas.contract import Bank


def test_seed_loads_and_versions_agree() -> None:
    assert Bank.EFFICIENCY in SEED_GEOMETRY
    assert SEED_GEOMETRY[Bank.EFFICIENCY].geometry_version == SEED_THEORY.object_theory_version
    assert {c.id for c in SEED_THEORY.concepts} == {"parameter-scale", "quantized"}


def test_efficiency_size_is_a_composite_of_size_and_quantization() -> None:
    eff = SEED_GEOMETRY[Bank.EFFICIENCY]
    assert [c.id for c in eff.constituents] == ["size", "quantization"]


@pytest.mark.parametrize(
    ("billions", "point", "sign", "depth"),
    [
        (0.3, "sub-1B", -1, 3),
        (1.3, "1B-class", -1, 2),
        (3.2, "3B-class", -1, 1),
        (8.0, "7B-class", 0, 0),
        (14.0, "13B-class", 1, 1),
        (32.0, "30B-class", 1, 2),
        (65.0, "70B-class", 1, 3),
        (400.0, "frontier-class", 1, 4),
    ],
)
def test_parameter_count_resolves_to_signed_depth_node(
    billions: float, point: str, sign: int, depth: int
) -> None:
    size = SEED_GEOMETRY[Bank.EFFICIENCY].constituent("size")
    assert isinstance(size, Magnitude)
    resolved = point_for_quantity(size, billions)
    assert resolved == point
    assert size.position(resolved) == (sign, depth)


def test_a_value_on_a_cutoff_belongs_to_the_class_above() -> None:
    # bisect_right: a value exactly on a boundary falls in the higher band (G2 convention).
    size = SEED_GEOMETRY[Bank.EFFICIENCY].constituent("size")
    assert isinstance(size, Magnitude)
    assert point_for_quantity(size, 10.0) == "13B-class"
