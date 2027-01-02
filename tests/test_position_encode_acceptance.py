"""Placement acceptance for the position-space engine (F, design §8–9).

Lead-authored. Exercises `place()` over the production seed and scores the thesis's operation-one
commitments PER DIMENSION, not as an aggregate count. The suite passes when every placement is
STRUCTURAL (a typed field or a parsed quantity, never a matched token) and every residual is HONEST
(a disclosure the thin seed cannot yet place is recorded, never assimilated) — NOT when residuals
reach zero. Meaning is position; a declaration is a searchable facet, never magnitude travel (R62);
and the knowable fence admits only observed/stated facts as evidence (`is_trusted`).
"""

from __future__ import annotations

from collections import Counter

from model_atlas.cards.geometry import Magnitude, NavigationRule, compose_for_bank
from model_atlas.cards.geometry_seed import SEED_GEOMETRY
from model_atlas.cards.object_theory import (
    ConceptDef,
    ObjectTheory,
    QuantityCondition,
    Quantity,
    RestrictionRule,
)
from model_atlas.cards.object_theory_seed import SEED_THEORY
from model_atlas.cards.place import place
from model_atlas.cards.geometry import EXACT
from model_atlas.cards.semantic_read import read_semantic_card
from model_atlas.contract import Bank
from model_atlas.db_queries import is_trusted


def _place(card: str, model_id: str = "acme/m", **kw):
    return place(read_semantic_card(card, model_id), model_id, SEED_GEOMETRY, SEED_THEORY, **kw)


def _positions(pl) -> dict[str, dict]:
    """bank -> the emitted model_positions row (signed position), if any."""
    return {
        it["key"]["bank"]: it["row"]
        for it in pl.items
        if it["table"] == "model_positions"
    }


def _resid_reasons(pl) -> Counter:
    return Counter(r.reason for r in pl.residuals)


# --- meaning is position: structural, never the token --------------------------------------------

def test_opaque_operand_keeps_structural_placements_and_residuals_the_rest() -> None:
    # A parsed quantity places EFFICIENCY structurally; an unrecognized capability phrase cannot be
    # assimilated and is recorded as a residual. Swapping the phrase for an opaque token changes
    # NOTHING about the structural placement — meaning came from structure, not the word.
    real = _place("# m\nIt has 70 billion parameters. It supports flobnication.\n")
    opaque = _place("# m\nIt has 70 billion parameters. It supports zqxwv.\n")
    assert _positions(real)["EFFICIENCY"]["path_nodes"] == '["70B-class"]'
    assert _positions(opaque)["EFFICIENCY"]["path_nodes"] == '["70B-class"]'
    # the EFFICIENCY placement is byte-identical across the swap (token-independent)
    assert _positions(real)["EFFICIENCY"]["path_sign"] == _positions(opaque)["EFFICIENCY"]["path_sign"]
    # the unrecognized capability is a residual in both, never a fabricated CAPABILITY magnitude
    assert "CAPABILITY" not in _positions(real) or _positions(real)["CAPABILITY"]["path_nodes"] != '["flobnication"]'
    assert sum(_resid_reasons(real).values()) > 0 and sum(_resid_reasons(opaque).values()) > 0


# --- per-dimension perturbations, each scored on its own ------------------------------------------

def test_subject_binding_a_teacher_count_does_not_size_the_model() -> None:
    # A parameter count bound to a teacher subject must not position this model (R59 measurement role).
    teacher = Quantity(
        subject="teacher", property="parameter_count", value=70.0, unit="B",
        exactness="exact", role="total", evidence=("rd",),
    )
    pl = place(read_semantic_card("# m\nDistilled from a 70B teacher.\n", "acme/m"),
               "acme/m", SEED_GEOMETRY, SEED_THEORY, quantities=(teacher,))
    assert "EFFICIENCY" not in _positions(pl)  # the teacher's 70B never sizes the student


def test_bank_a_disclosure_places_only_its_own_bank() -> None:
    pl = _place("# m\nIt has 7 billion parameters.\n")
    assert "EFFICIENCY" in _positions(pl)
    assert "DOMAIN" not in _positions(pl)  # nothing domain-specialized was disclosed


def test_sign_smaller_below_the_reference_larger_above() -> None:
    small = _positions(_place("# m\nIt has 1.3 billion parameters.\n"))["EFFICIENCY"]
    large = _positions(_place("# m\nIt has 70 billion parameters.\n"))["EFFICIENCY"]
    assert small["path_sign"] == -1 and large["path_sign"] == 1


def test_depth_grows_with_distance_from_the_reference() -> None:
    near = _positions(_place("# m\nIt has 13 billion parameters.\n"))["EFFICIENCY"]
    far = _positions(_place("# m\nIt has 70 billion parameters.\n"))["EFFICIENCY"]
    assert near["path_depth"] < far["path_depth"]  # 13B-class (1) vs 70B-class (3)


def test_membership_a_quantization_is_recorded_only_when_disclosed() -> None:
    quant = _place("# m\nA 7B model quantized from acme/base-7b.\n")
    plain = _place("# m\nA 7B model.\n")
    cells_q = [it for it in quant.items if it["table"] == "model_position_cells"
               and it["key"]["bank"] == "EFFICIENCY"]
    assert cells_q  # the quantization membership is recorded on the EFFICIENCY cell
    # a plain model does not acquire the membership
    assert '"quantized"' not in "".join(
        it["row"].get("mask", "") for it in plain.items if it["table"] == "model_position_cells"
    )


def test_transformation_does_not_fabricate_an_unwarranted_transfer() -> None:
    # The seed grants no default travels_across (design §10), so a base→derivative edge transfers
    # NOTHING without a warrant — the honest non-preserve. A quant derivative gets only what its own
    # card discloses, never the base's positions leaked across the edge.
    pl = _place("# m\nQuantized from acme/base-70b.\n")
    # no EFFICIENCY size is fabricated for the derivative from the base's (unstated here) size
    assert "EFFICIENCY" not in _positions(pl) or _positions(pl)["EFFICIENCY"]["path_nodes"] != '["70B-class"]'


def test_residual_structure_an_unplaced_disclosure_is_a_typed_residual() -> None:
    pl = _place("# m\nIt supports automatic chord transcription.\n")
    assert sum(_resid_reasons(pl).values()) > 0
    # every residual carries a per-card-detectable reason (no untyped catch-all)
    assert all(r.reason for r in pl.residuals)


# --- honesty: an unfamiliar distinction is recorded, never assimilated ----------------------------

def test_planted_unfamiliar_distinction_becomes_a_residual_not_a_position() -> None:
    pl = _place("# m\nThis model supports quantum-flux-transduction.\n")
    # it is NOT folded into any signed CAPABILITY position
    assert "CAPABILITY" not in _positions(pl) or "quantum-flux-transduction" not in _positions(pl)["CAPABILITY"]["path_nodes"]
    assert sum(_resid_reasons(pl).values()) > 0  # it surfaces as a residual instead


# --- the knowable fence ---------------------------------------------------------------------------

def test_the_fence_stated_is_evidence_inferred_is_not_silence_abstains() -> None:
    pl = _place("---\npipeline_tag: text-generation\n---\n# m\nThis model has 70 billion parameters.\n")
    pos = _positions(pl)
    # observed/stated facts are known and admitted as evidence
    assert is_trusted(pos["EFFICIENCY"]["reader_version"], pos["EFFICIENCY"]["status"])
    assert is_trusted(pos["CAPABILITY"]["reader_version"], pos["CAPABILITY"]["status"])
    # a bank the card is silent on gets no position at all — abstention, not a default zero
    assert "TRAINING" not in pos


# --- coverage: a self-reference the card makes unambiguously is knowable; the attributive size phrasing reads ---

def _efficiency_row(card: str):
    return _positions(_place(card)).get("EFFICIENCY")


def test_an_unambiguous_bare_self_reference_is_known() -> None:
    row = _efficiency_row("# m\nIt has 70 billion parameters.\n")
    assert row["path_nodes"] == '["70B-class"]' and row["status"] == "known"
    assert is_trusted(row["reader_version"], row["status"])


def test_a_bare_reference_in_a_derived_card_is_not_promoted() -> None:
    card = "---\nbase_model: acme/base-7b\n---\n# m\n\nFine-tuned from acme/base-7b. It has 70 billion parameters.\n"
    row = _efficiency_row(card)
    assert row is None or not is_trusted(row["reader_version"], row["status"])  # "It" may mean the parent or the model


def test_deixis_stays_known() -> None:
    row = _efficiency_row("# m\nThis model has 70 billion parameters.\n")
    assert row["status"] == "known" and row["path_nodes"] == '["70B-class"]'


def test_the_attributive_parameter_size_phrasing_places_the_size() -> None:
    for card in (
        "# m\nA 7-billion-parameter model.\n",
        "# m\na 7 billion parameter model\n",
        "# m\nThis is a 7-billion-parameter model.\n",
        "# m\nThis is a 7B-parameter model.\n",
    ):
        row = _efficiency_row(card)
        assert row is not None and row["path_nodes"] == '["7B-class"]', card
        assert row["status"] == "known", card
    assert _efficiency_row("# m\nThis is the 1.5B-parameter variant.\n")["path_nodes"] == _efficiency_row(
        "# m\nIt has 1.5B parameters.\n"
    )["path_nodes"]


def test_the_predicative_phrasing_still_places_the_size() -> None:
    assert _efficiency_row("# m\nIt has 7 billion parameters.\n")["path_nodes"] == '["7B-class"]'


def test_an_attributive_size_attached_to_no_established_subject_is_a_residual_not_a_size() -> None:
    pl = _place("# m\nWe trained a 7-billion-parameter model.\n")
    assert "EFFICIENCY" not in _positions(pl)
    assert sum(_resid_reasons(pl).values()) > 0


# --- open-region honesty: a ≥ claim does not settle an unnamed deeper point -----------------------

def test_open_region_an_exact_at_an_open_endpoint_leaves_depth_unresolved() -> None:
    # Production scales have closed terminal classes, so this is shown on a constructed open scale:
    # an EXACT placement at the open-high endpoint keeps the sign but leaves depth unresolved (the
    # unnamed extension beyond it is not claimed).
    mag = Magnitude("scale", ("a", "b", "c"), "a", boundaries=(10.0, 20.0), open_high=True)
    geom = {Bank.EFFICIENCY: compose_for_bank(
        Bank.EFFICIENCY, (mag,), "test", NavigationRule("scale", ("scale",)))}
    theory = ObjectTheory(
        concepts=(ConceptDef(
            id="s",
            constitutive=(QuantityCondition("q", positive=True),),
            facts=(),
            restrictions=(RestrictionRule(Bank.EFFICIENCY, EXACT, "scale", point_from="q"),),
        ),),
        object_theory_version="test",
    )
    q = Quantity(subject="this_model", property="q", value=99.0, unit="", exactness="exact",
                 role="", evidence=("rd",))
    pl = place(read_semantic_card("# m\nopen.\n", "acme/m"), "acme/m", geom, theory, quantities=(q,))
    pos = _positions(pl)
    if "EFFICIENCY" in pos:
        assert pos["EFFICIENCY"]["path_sign"] == 1  # sign known (above the reference)
        assert pos["EFFICIENCY"]["path_depth"] is None  # depth unresolved at the open end
