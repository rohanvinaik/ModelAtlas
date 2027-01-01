"""Tests for model_atlas.cards.project (card-position-encode, F-C1): projection by constraint propagation.

The module is mechanism over whatever object-theory it is given. Every concept here is the object-theory module's
generic fixture or a local test construction; no production seed exists or is referenced, and no test names a real
concept's bank.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from model_atlas import cell
from model_atlas.cards import project as project_module
from model_atlas.cards.geometry import (
    DEPTH_BOUND,
    DIRECTION,
    EXACT,
    NODE_MEMBERSHIP,
    BankGeometry,
    GeometryError,
    Region,
    Restriction,
    fixture_geometry,
    intersect_regions,
    region,
)
from model_atlas.cards.object_theory import (
    ObjectTheory,
    ObjectTheoryError,
    Quantity,
    fixture_object_theory,
    load_object_theory,
)
from model_atlas.cards.objects import ObjectSet, build_objects
from model_atlas.cards.project import (
    EMPTY_CELL,
    MUTUAL_EXCLUSION,
    Interpretations,
    ProjectError,
    project,
)
from model_atlas.cards.recognition import recognition_frame
from model_atlas.cards.relations import Operand, Relation, relation_status
from model_atlas.cards.semantic_read import CardReading, read_semantic_card
from model_atlas.cards.statement import UNRESOLVED_RULE, Literal, Statement
from model_atlas.contract import BANK_BIPOLARITY, Bank
from model_atlas.standing import Resolution, Standing, Status

KNOWN = Standing(Status.KNOWN, Resolution.RESOLVED)
OBJ0 = "obj:artifact:0"
OBJ1 = "obj:artifact:1"


def _statement(
    ident: str,
    predicate: str,
    *,
    subject: str = "artifact:0",
    polarity: str = "positive",
) -> Statement:
    body = Literal(subject, predicate, "v", polarity)
    return Statement(ident, "t", body, UNRESOLVED_RULE, None, KNOWN, "this_model")


def _relation(
    ident: str,
    kind: str,
    *,
    subject: str = "artifact:0",
    extra: tuple[Operand, ...] = (),
) -> Relation:
    operands = (Operand("TERM", ref=subject, text="m", role="subject"), *extra)
    return Relation(ident, "t", kind, operands, relation_status(operands))


def _reading(
    statements: tuple[Statement, ...] = (),
    relations: tuple[Relation, ...] = (),
    governing: dict[str, str] | None = None,
    contexts: dict[str, tuple[tuple[str, ...], str]] | None = None,
) -> CardReading:
    return CardReading(
        statements=statements,
        relations=relations,
        residuals=(),
        reader_version="test",
        governing_context=governing or {},
        context_functions=contexts or {},
    )


def _run(
    reading: CardReading, theory: ObjectTheory
) -> tuple[Interpretations, ObjectSet]:
    objects = build_objects(reading, "me/Foo")
    return project(reading, recognition_frame(reading), objects, theory), objects


def _theory(*concepts: dict[str, Any]) -> ObjectTheory:
    return load_object_theory(
        {"object_theory_version": "t-1", "concepts": list(concepts)}
    )


def _supports(
    concept_id: str, projections: list[dict[str, Any]], **extra: Any
) -> dict[str, Any]:
    return {
        "id": concept_id,
        "constitutive": [{"source": "relation", "kind": "supports"}],
        "projections": projections,
        **extra,
    }


def _under(
    *functions: str, standing: str = "EXPLICIT"
) -> tuple[dict[str, str], dict[str, tuple[tuple[str, ...], str]]]:
    """A governing-context map putting record `r` under one context holding these candidate functions."""
    return {"r": "c"}, {"c": (tuple(functions), standing)}


# --- a limitation signs its own projection; another stays positive ------------------------------------------------


def test_a_limitation_signs_one_projection_negative_while_the_other_stays_positive() -> (
    None
):
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("e", "evaluated_on"), _relation("l", "limited_by")),
    )
    result, _ = _run(reading, fixture_object_theory())
    assert result.mask(OBJ0, Bank.QUALITY) == cell.NEG
    assert result.mask(OBJ0, Bank.DOMAIN) == cell.POS
    assert not result.dropped


def test_without_the_limitation_the_same_projection_is_positive() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("e", "evaluated_on"),),
    )
    result, _ = _run(reading, fixture_object_theory())
    assert result.mask(OBJ0, Bank.QUALITY) == cell.POS
    assert result.mask(OBJ0, Bank.DOMAIN) == cell.POS


# --- competing interpretations: union across survivors ------------------------------------------------------------

_SIGNED_BY_FUNCTION = _supports(
    "t.signed",
    [
        {"bank": "CAPABILITY", "sign": "POS"},
        {
            "bank": "QUALITY",
            "sign": "POS",
            "cases": [
                {"when": [{"source": "function", "functions": ["f1"]}], "sign": "NEG"}
            ],
        },
    ],
)


def test_two_survivors_agreeing_on_one_bank_and_disagreeing_on_another_resolve_one_and_leave_the_other_open() -> (
    None
):
    governing, contexts = _under("f1", "f2")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, _theory(_SIGNED_BY_FUNCTION))
    assert len(result.interpretations) == 2
    assert {c.function for i in result.interpretations for c in i.functions} == {
        "f1",
        "f2",
    }
    assert result.mask(OBJ0, Bank.CAPABILITY) == cell.POS
    quality = result.mask(OBJ0, Bank.QUALITY)
    assert quality == cell.POS | cell.NEG
    assert quality is not None
    assert not quality & cell.ZERO
    assert not quality & cell.SILENT
    by_bank = {p.bank: p for p in result.placements}
    assert by_bank[Bank.CAPABILITY].resolved and not by_bank[Bank.CAPABILITY].open
    assert by_bank[Bank.QUALITY].open and not by_bank[Bank.QUALITY].resolved


def test_candidates_the_theory_cannot_tell_apart_are_one_choice() -> None:
    governing, contexts = _under("f1", "g", "h")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, _theory(_SIGNED_BY_FUNCTION))
    assert [tuple(c.function for c in i.functions) for i in result.interpretations] == [
        ("f1",),
        ("g",),
    ]


def test_a_survivor_that_did_not_project_holds_the_opening_state_in_the_union() -> None:
    gated = _supports(
        "t.gated",
        [{"bank": "QUALITY", "sign": "POS"}],
    )
    gated["constitutive"] = [
        {"source": "relation", "kind": "supports"},
        {"source": "function", "functions": ["f1"]},
    ]
    governing, contexts = _under("f1", "f2")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, _theory(gated))
    assert len(result.interpretations) == 2
    assert result.mask(OBJ0, Bank.QUALITY) == cell.start(True)


# --- a NEG on a unipolar bank never places -----------------------------------------------------------------------


@pytest.mark.parametrize(
    "bank", [b for b, bipolar in BANK_BIPOLARITY.items() if not bipolar]
)
def test_a_negative_projection_onto_a_unipolar_bank_yields_the_empty_mask_and_drops(
    bank: Bank,
) -> None:
    theory = _theory(_supports("t.neg", [{"bank": bank.value, "sign": "NEG"}]))
    reading = _reading(relations=(_relation("r", "supports"),))
    result, _ = _run(reading, theory)
    assert not result.interpretations
    assert not result.placements
    assert [(d.reason, d.detail) for d in result.dropped] == [(EMPTY_CELL, bank.value)]
    assert result.unplaced == ("r",)


@pytest.mark.parametrize(
    "bank", [b for b, bipolar in BANK_BIPOLARITY.items() if bipolar]
)
def test_a_negative_projection_onto_a_bipolar_bank_places(bank: Bank) -> None:
    theory = _theory(_supports("t.neg", [{"bank": bank.value, "sign": "NEG"}]))
    result, _ = _run(_reading(relations=(_relation("r", "supports"),)), theory)
    assert result.mask(OBJ0, bank) == cell.NEG


def test_the_interpretation_that_would_sign_a_unipolar_bank_negative_drops_and_the_other_survives() -> (
    None
):
    theory = _theory(
        _supports(
            "t.lineage",
            [
                {
                    "bank": "LINEAGE",
                    "sign": "POS",
                    "cases": [
                        {
                            "when": [{"source": "function", "functions": ["f1"]}],
                            "sign": "NEG",
                        }
                    ],
                }
            ],
        )
    )
    governing, contexts = _under("f1", "f2")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, theory)
    assert len(result.interpretations) == 1
    assert result.interpretations[0].functions[0].function == "f2"
    assert [(d.reason, d.detail) for d in result.dropped] == [(EMPTY_CELL, "LINEAGE")]
    assert result.dropped[0].functions[0].function == "f1"
    assert result.mask(OBJ0, Bank.LINEAGE) == cell.POS
    assert not result.unplaced


def test_two_projections_demanding_incompatible_signs_on_one_bank_drop_the_interpretation() -> (
    None
):
    theory = _theory(
        _supports("t.up", [{"bank": "CAPABILITY", "sign": "POS"}]),
        _supports("t.down", [{"bank": "CAPABILITY", "sign": "NEG"}]),
    )
    result, _ = _run(_reading(relations=(_relation("r", "supports"),)), theory)
    assert [(d.reason, d.detail) for d in result.dropped] == [
        (EMPTY_CELL, "CAPABILITY")
    ]
    assert result.unplaced == ("r",)


def test_two_projections_agreeing_on_one_bank_keep_it_decided() -> None:
    theory = _theory(
        _supports("t.one", [{"bank": "CAPABILITY", "sign": "POS"}]),
        _supports("t.two", [{"bank": "CAPABILITY", "sign": "POS"}]),
    )
    result, _ = _run(_reading(relations=(_relation("r", "supports"),)), theory)
    assert result.mask(OBJ0, Bank.CAPABILITY) == cell.POS


# --- exclusion and entailment prune -------------------------------------------------------------------------------


def test_an_interpretation_asserting_two_mutually_excluding_concepts_is_dropped() -> (
    None
):
    reading = _reading(
        statements=(_statement("s", "fixture_predicate", polarity="negative"),),
        relations=(_relation("r", "supports"),),
    )
    result, _ = _run(reading, fixture_object_theory())
    assert not result.interpretations
    assert [d.reason for d in result.dropped] == [MUTUAL_EXCLUSION]
    assert (
        result.dropped[0].detail == "fixture.single_relation|fixture.denied_predicate"
    )
    assert set(result.unplaced) == {"s", "r"}


def test_an_exclusion_declared_by_one_side_only_still_drops() -> None:
    theory = _theory(
        _supports("t.a", [{"bank": "CAPABILITY", "sign": "POS"}], excludes=["t.b"]),
        {
            "id": "t.b",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "projections": [{"bank": "DOMAIN", "sign": "POS"}],
        },
    )
    result, _ = _run(_reading(relations=(_relation("r", "supports"),)), theory)
    assert [d.reason for d in result.dropped] == [MUTUAL_EXCLUSION]


def test_an_entailed_concept_is_added_and_projects() -> None:
    reading = _reading(
        relations=(
            _relation(
                "r", "requires", extra=(Operand("TERM", text="x", role="fixture_role"),)
            ),
        )
    )
    result, _ = _run(reading, fixture_object_theory())
    (kept,) = result.interpretations
    assert kept.concepts == ("fixture.single_relation", "fixture.relation_with_role")
    assert result.mask(OBJ0, Bank.CAPABILITY) == cell.POS
    assert result.mask(OBJ0, Bank.EFFICIENCY) == cell.NEG
    assert result.mask(OBJ0, Bank.COMPATIBILITY) == cell.ZERO


def test_an_entailed_concept_that_is_excluded_by_an_asserted_one_drops() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate", polarity="negative"),),
        relations=(
            _relation(
                "r", "requires", extra=(Operand("TERM", text="x", role="fixture_role"),)
            ),
        ),
    )
    result, _ = _run(reading, fixture_object_theory())
    assert not result.interpretations
    assert [d.reason for d in result.dropped] == [MUTUAL_EXCLUSION]


# --- the governing function reaches a FunctionCondition -----------------------------------------------------------


def test_a_function_condition_is_evaluated_over_the_functions_the_frame_gives() -> None:
    governing, contexts = _under("fixture_function_a")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, fixture_object_theory())
    (kept,) = result.interpretations
    assert "fixture.function_gated" in kept.concepts
    assert kept.functions == ()
    assert result.mask(OBJ0, Bank.QUALITY) == cell.ZERO


def test_the_same_record_under_an_unrecognised_function_does_not_satisfy_it() -> None:
    governing, contexts = _under("some_other_function")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    result, _ = _run(reading, fixture_object_theory())
    (kept,) = result.interpretations
    assert "fixture.function_gated" not in kept.concepts
    assert result.mask(OBJ0, Bank.QUALITY) is None


def test_the_unresolved_sentinel_is_never_a_governing_function() -> None:
    theory = _theory(
        {
            "id": "t.gated",
            "constitutive": [
                {"source": "relation", "kind": "supports"},
                {"source": "function", "functions": ["UNRESOLVED"]},
            ],
            "projections": [{"bank": "CAPABILITY", "sign": "POS"}],
        }
    )
    reading = _reading(relations=(_relation("r", "supports"),))
    result, _ = _run(reading, theory)
    assert result.mask(OBJ0, Bank.CAPABILITY) is None


# --- operands ----------------------------------------------------------------------------------------------------


def _ambiguous(candidates: tuple[str, ...]) -> Relation:
    operands = (
        Operand("STATEMENT", ref="s", role="proposition"),
        Operand(
            "REFERENCE",
            span=(0, 1),
            expected="artifact",
            candidates=candidates,
            role="subject",
        ),
    )
    return Relation("r", "t", "supports", operands, relation_status(operands))


def test_a_relation_left_partial_by_an_ambiguous_operand_is_read_under_each_candidate() -> (
    None
):
    reading = _reading(
        statements=(_statement("s", "x"),),
        relations=(_ambiguous(("artifact:0", "artifact:1")),),
    )
    theory = _theory(_supports("t.cap", [{"bank": "CAPABILITY", "sign": "POS"}]))
    result, _ = _run(reading, theory)
    assert [
        tuple((c.operand, c.candidate) for c in i.operands)
        for i in result.interpretations
    ] == [
        ((1, "artifact:0"),),
        ((1, "artifact:1"),),
    ]
    assert result.mask(OBJ0, Bank.CAPABILITY) == cell.POS


def test_a_relation_with_one_candidate_or_none_stays_partial_and_establishes_nothing() -> (
    None
):
    theory = _theory(_supports("t.cap", [{"bank": "CAPABILITY", "sign": "POS"}]))
    for candidates in ((), ("artifact:0",)):
        reading = _reading(
            statements=(_statement("s", "x"),), relations=(_ambiguous(candidates),)
        )
        result, _ = _run(reading, theory)
        assert result.mask(OBJ0, Bank.CAPABILITY) is None
        assert all(not i.operands for i in result.interpretations)


# --- objects are independent; unattached records are in no slice ---------------------------------------------------


def test_an_object_with_no_surviving_interpretation_does_not_drop_another() -> None:
    reading = _reading(
        statements=(
            _statement("s0", "fixture_predicate", polarity="negative"),
            _statement(
                "s1", "fixture_predicate", subject="artifact:1", polarity="negative"
            ),
        ),
        relations=(
            _relation("r0", "supports"),
            _relation("r1", "evaluated_on", subject="artifact:1"),
        ),
    )
    result, objects = _run(reading, fixture_object_theory())
    assert objects.object_of("s1") == OBJ1
    assert set(result.unplaced) == {"s0", "r0"}
    assert result.mask(OBJ1, Bank.CAPABILITY) == cell.NEG
    assert [i.object for i in result.interpretations] == [OBJ1]


def test_records_attached_to_no_object_are_in_no_slice() -> None:
    reading = _reading(relations=(_relation("r", "supports", subject="artifact:1"),))
    loose = Relation(
        "u", "t", "supports", (Operand("TERM", text="m", role="other"),), "READ"
    )
    reading = _reading(relations=(*reading.relations, loose))
    result, objects = _run(reading, fixture_object_theory())
    assert "u" in objects.unattached
    assert "u" not in result.unplaced
    assert all(
        "u" not in {p for q in i.provenance for p in q.records}
        for i in result.interpretations
    )


def test_an_empty_reading_projects_nothing() -> None:
    result, _ = _run(_reading(), fixture_object_theory())
    assert result == Interpretations((), (), (), (), "fixture-1")


# --- provenance, determinism, version -----------------------------------------------------------------------------


def test_provenance_names_the_concept_bank_sign_and_the_records_it_rests_on() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(
            _relation("e", "evaluated_on"),
            _relation("l", "limited_by"),
            _relation("x", "supports"),
        ),
    )
    result, _ = _run(reading, fixture_object_theory())
    (kept,) = result.interpretations
    found = {(p.concept, p.bank): p for p in kept.provenance}
    quality = found[("fixture.casewise_sign", Bank.QUALITY)]
    assert quality.sign == "NEG"
    assert quality.records == ("s", "e", "l")
    domain = found[("fixture.casewise_sign", Bank.DOMAIN)]
    assert domain.sign == "POS"
    assert domain.records == ("s", "e")
    assert found[("fixture.single_relation", Bank.CAPABILITY)].records == ("x",)


def test_the_result_carries_the_theory_version_and_is_deterministic() -> None:
    governing, contexts = _under("f1", "f2")
    reading = _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )
    first, _ = _run(reading, _theory(_SIGNED_BY_FUNCTION))
    second, _ = _run(reading, _theory(_SIGNED_BY_FUNCTION))
    assert first == second
    assert first.object_theory_version == "t-1"


def test_a_real_reading_runs_through_the_whole_chain() -> None:
    reading = read_semantic_card(
        "# Foo\n\n## Capabilities\nIt can summarize text.\n", "me/Foo"
    )
    result, objects = _run(reading, fixture_object_theory())
    assert isinstance(result, Interpretations)
    assert set(result.unplaced) <= {
        r for o in objects.object_ids for r in objects.attached_to(o)
    }


# --- cell.intersect is the only mutation, and the module holds no content ---------------------------------------------


def test_cell_intersect_is_the_only_operation_that_narrows_a_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int]] = []
    real = cell.intersect

    def spy(mask: int, allowed: int) -> int:
        calls.append((mask, allowed))
        return real(mask, allowed)

    monkeypatch.setattr(cell, "intersect", spy)
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("e", "evaluated_on"), _relation("l", "limited_by")),
    )
    result, _ = _run(reading, fixture_object_theory())
    assert calls == [(cell.start(True), cell.NEG), (cell.start(True), cell.POS)]
    assert result.mask(OBJ0, Bank.QUALITY) == cell.NEG

    monkeypatch.setattr(cell, "intersect", lambda mask, allowed: mask)
    inert, _ = _run(reading, fixture_object_theory())
    assert inert.mask(OBJ0, Bank.QUALITY) == cell.start(True)
    assert inert.mask(OBJ0, Bank.DOMAIN) == cell.start(True)


def test_the_module_holds_no_concept_content_and_no_bank_mapping() -> None:
    source = Path(project_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    bank_members = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "Bank"
    }
    assert bank_members == set()
    assert "fixture" not in source.casefold()
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert not any(
        name.split(".")[-1] in {"db", "claims", "encode", "reconciler"}
        for name in imported
    )


# ===================================================================================================
# The configured form: configuration-cells over a geometry
# ===================================================================================================

MAG = "fixture-magnitude"
MEM = "fixture-membership"
X = "fixture-prop-x"
Y = "fixture-prop-y"
P1 = "fixture-mag-p1"
P2 = "fixture-mag-p2"


def _geometries(*banks: Bank, bipolar: bool = True) -> dict[Bank, BankGeometry]:
    return {bank: fixture_geometry(bipolar=bipolar) for bank in banks}


def _configured(
    reading: CardReading,
    theory: ObjectTheory,
    geometry: dict[Bank, BankGeometry],
    quantities: tuple[Quantity, ...] = (),
) -> tuple[Interpretations, ObjectSet]:
    objects = build_objects(reading, "me/Foo")
    return (
        project(
            reading,
            recognition_frame(reading),
            objects,
            geometry,
            theory,
            quantities=quantities,
        ),
        objects,
    )


def _rule(bank: Bank, kind: str, **fields: Any) -> dict[str, Any]:
    return {"bank": bank.value, "kind": kind, **fields}


def _restricts(
    concept_id: str, rules: list[dict[str, Any]], *functions: str
) -> dict[str, Any]:
    conditions: list[dict[str, Any]] = [{"source": "relation", "kind": "supports"}]
    if functions:
        conditions.append({"source": "function", "functions": list(functions)})
    return {"id": concept_id, "constitutive": conditions, "restrictions": rules}


def _wanted(kind: str, target: str, **fields: Any) -> Region:
    return region(fixture_geometry(), Restriction(kind, target, **fields))


def _supports_r() -> CardReading:
    governing, contexts = _under("f1", "f2")
    return _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )


# --- a magnitude and a membership restriction on one bank compose -------------------------------------------------


def test_a_magnitude_and_a_membership_restriction_on_one_bank_both_hold() -> None:
    theory = _theory(
        _restricts(
            "t.both",
            [
                _rule(Bank.CAPABILITY, DEPTH_BOUND, target=MAG, sign="POS", hi=1),
                _rule(Bank.CAPABILITY, NODE_MEMBERSHIP, target=MEM, values=[X]),
            ],
        )
    )
    geometry = _geometries(Bank.CAPABILITY)
    result, _ = _configured(
        _reading(relations=(_relation("r", "supports"),)), theory, geometry
    )
    position = result.configuration(OBJ0, Bank.CAPABILITY)
    assert position is not None
    bound = _wanted(DEPTH_BOUND, MAG, sign="POS", hi=1)
    member = _wanted(NODE_MEMBERSHIP, MEM, values=(X,))
    assert not cell.empty(position)
    assert cell.entails(position, bound) and cell.entails(position, member)
    assert position.region == intersect_regions(
        intersect_regions(cell.start(geometry[Bank.CAPABILITY]).region, bound), member
    )
    # neither restriction alone is as narrow as both, and neither erased the other
    assert not cell.entails(
        cell.intersect(cell.start(geometry[Bank.CAPABILITY]), bound), member
    )
    assert not cell.entails(
        cell.intersect(cell.start(geometry[Bank.CAPABILITY]), member), bound
    )
    assert result.mask(OBJ0, Bank.CAPABILITY) is None
    assert not result.dropped and not result.unplaced


def test_restrictions_of_separate_concepts_on_one_bank_compose_in_the_same_cell() -> (
    None
):
    theory = _theory(
        _restricts("t.a", [_rule(Bank.DOMAIN, EXACT, target=MAG, values=[P1])]),
        _restricts(
            "t.b", [_rule(Bank.DOMAIN, NODE_MEMBERSHIP, target=MEM, values=[Y])]
        ),
    )
    geometry = _geometries(Bank.DOMAIN)
    result, _ = _configured(
        _reading(relations=(_relation("r", "supports"),)), theory, geometry
    )
    position = result.configuration(OBJ0, Bank.DOMAIN)
    assert position is not None
    assert cell.entails(position, _wanted(EXACT, MAG, values=(P1,)))
    assert cell.entails(position, _wanted(NODE_MEMBERSHIP, MEM, values=(Y,)))
    (kept,) = result.interpretations
    assert [(p.concept, p.bank) for p in kept.restrictions] == [
        ("t.a", Bank.DOMAIN),
        ("t.b", Bank.DOMAIN),
    ]


# --- an empty cell drops the interpretation -----------------------------------------------------------------------


def test_restrictions_that_admit_no_configuration_together_drop_the_interpretation() -> (
    None
):
    theory = _theory(
        _restricts(
            "t.clash",
            [
                _rule(Bank.CAPABILITY, EXACT, target=MAG, values=[P1]),
                _rule(Bank.CAPABILITY, EXACT, target=MAG, values=[P2]),
            ],
        )
    )
    result, _ = _configured(
        _reading(relations=(_relation("r", "supports"),)),
        theory,
        _geometries(Bank.CAPABILITY),
    )
    assert (
        not result.interpretations and not result.configurations and not result.joints
    )
    assert [(d.reason, d.detail) for d in result.dropped] == [
        (EMPTY_CELL, "CAPABILITY")
    ]
    assert result.unplaced == ("r",)


def test_a_negative_direction_on_a_unipolar_bank_drops_and_the_other_survivor_stays() -> (
    None
):
    theory = _theory(
        _restricts(
            "t.neg",
            [_rule(Bank.LINEAGE, DIRECTION, target=MAG, sign="NEG")],
            "f1",
        ),
        _restricts(
            "t.pos",
            [_rule(Bank.LINEAGE, DIRECTION, target=MAG, sign="POS")],
            "f2",
        ),
    )
    result, _ = _configured(
        _supports_r(), theory, _geometries(Bank.LINEAGE, bipolar=False)
    )
    (kept,) = result.interpretations
    assert kept.functions[0].function == "f2"
    assert [(d.reason, d.detail) for d in result.dropped] == [(EMPTY_CELL, "LINEAGE")]
    assert result.dropped[0].functions[0].function == "f1"
    position = result.configuration(OBJ0, Bank.LINEAGE)
    assert position is not None
    assert cell.entails(position, _wanted(DIRECTION, MAG, sign="POS"))
    assert not result.unplaced


def test_mutual_exclusion_still_drops_in_the_configured_form() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate", polarity="negative"),),
        relations=(_relation("r", "supports"),),
    )
    result, _ = _configured(reading, fixture_object_theory(), _geometries(*Bank))
    assert not result.interpretations
    assert [(d.reason, d.detail) for d in result.dropped] == [
        (MUTUAL_EXCLUSION, "fixture.single_relation|fixture.denied_predicate")
    ]
    assert set(result.unplaced) == {"s", "r"}


# --- survivors: the marginal union and the joint ------------------------------------------------------------------

# EXACT on the open membership makes the two survivors' values mutually exclusive (a plain membership of x and of y
# can hold together, so would not tell the joint from the marginals).
_TWO_BANKS = _theory(
    _restricts(
        "t.one",
        [
            _rule(Bank.CAPABILITY, EXACT, target=MEM, values=[X]),
            _rule(Bank.DOMAIN, EXACT, target=MEM, values=[X]),
        ],
        "f1",
    ),
    _restricts(
        "t.two",
        [
            _rule(Bank.CAPABILITY, EXACT, target=MEM, values=[Y]),
            _rule(Bank.DOMAIN, EXACT, target=MEM, values=[Y]),
        ],
        "f2",
    ),
)


def test_two_survivors_do_not_admit_the_cross_combination_neither_allows() -> None:
    result, _ = _configured(
        _supports_r(), _TWO_BANKS, _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    )
    assert len(result.interpretations) == 2
    joint = result.joint(OBJ0)
    assert joint is not None
    assert joint.banks == (Bank.CAPABILITY, Bank.DOMAIN)
    wants_x = _wanted(EXACT, MEM, values=(X,))
    wants_y = _wanted(EXACT, MEM, values=(Y,))
    # each value is possible in its bank's marginal ...
    for bank in (Bank.CAPABILITY, Bank.DOMAIN):
        marginal = result.configuration(OBJ0, bank)
        assert marginal is not None
        assert cell.possible(marginal, wants_x) and cell.possible(marginal, wants_y)
        assert joint.marginal(bank) == marginal
    # ... but only the combinations one survivor allows are admitted
    assert joint.admits({Bank.CAPABILITY: wants_x, Bank.DOMAIN: wants_x})
    assert joint.admits({Bank.CAPABILITY: wants_y, Bank.DOMAIN: wants_y})
    assert not joint.admits({Bank.CAPABILITY: wants_x, Bank.DOMAIN: wants_y})
    assert not joint.admits({Bank.CAPABILITY: wants_y, Bank.DOMAIN: wants_x})
    assert joint.admits({Bank.CAPABILITY: wants_x})
    assert joint.admits({})


def test_the_joint_is_one_row_per_survivor_not_a_product_of_the_marginals() -> None:
    result, _ = _configured(
        _supports_r(), _TWO_BANKS, _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    )
    joint = result.joint(OBJ0)
    assert joint is not None
    assert len(joint.rows) == len(result.of_object(OBJ0)) == 2
    assert all(len(row) == len(joint.banks) for row in joint.rows)
    for survivor, row in zip(result.of_object(OBJ0), joint.rows, strict=True):
        assert row == tuple(survivor.position(bank) for bank in joint.banks)


def test_the_joint_given_a_query_keeps_only_the_survivors_that_admit_it() -> None:
    result, _ = _configured(
        _supports_r(), _TWO_BANKS, _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    )
    joint = result.joint(OBJ0)
    assert joint is not None
    wants_x = _wanted(EXACT, MEM, values=(X,))
    wants_y = _wanted(EXACT, MEM, values=(Y,))
    narrowed = joint.given({Bank.CAPABILITY: wants_x})
    assert len(narrowed.rows) == 1
    domain = narrowed.marginal(Bank.DOMAIN)
    assert domain is not None
    assert cell.entails(domain, wants_x)
    assert not cell.possible(domain, wants_y)
    assert not joint.given({Bank.CAPABILITY: wants_x, Bank.DOMAIN: wants_y}).rows


def test_a_survivor_that_did_not_restrict_a_bank_holds_its_opening_in_the_union_and_the_joint() -> (
    None
):
    theory = _theory(
        _restricts(
            "t.gated",
            [_rule(Bank.CAPABILITY, NODE_MEMBERSHIP, target=MEM, values=[X])],
            "f1",
        )
    )
    geometry = _geometries(Bank.CAPABILITY)
    result, _ = _configured(_supports_r(), theory, geometry)
    assert len(result.interpretations) == 2
    opening = cell.start(geometry[Bank.CAPABILITY])
    union = result.configuration(OBJ0, Bank.CAPABILITY)
    assert union is not None
    assert cell.entails(opening, union) and cell.entails(union, opening)
    joint = result.joint(OBJ0)
    assert joint is not None
    assert joint.rows[1] == (opening,)
    assert result.interpretations[1].position(Bank.CAPABILITY) is None


def test_a_bank_no_survivor_restricted_has_no_cell_and_no_joint_column() -> None:
    result, _ = _configured(
        _supports_r(), _TWO_BANKS, _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    )
    assert result.configuration(OBJ0, Bank.QUALITY) is None
    joint = result.joint(OBJ0)
    assert joint is not None and joint.marginal(Bank.QUALITY) is None
    assert result.configuration(OBJ1, Bank.CAPABILITY) is None
    assert result.joint(OBJ1) is None


# --- facts and quantities ------------------------------------------------------------------------------------------


def _quantified_reading() -> CardReading:
    governing, contexts = _under("fixture_function_a")
    return _reading(
        relations=(_relation("r", "supports"),), governing=governing, contexts=contexts
    )


def _quantities(a: float, b: float, evidence: tuple[str, ...]) -> tuple[Quantity, ...]:
    # The subject is the participant id (Repair C): a free-text subject such as "m" no longer binds to the model.
    return (
        Quantity("artifact:0", "fixture_quantity_a", a, evidence=evidence),
        Quantity("artifact:0", "fixture_quantity_b", b, evidence=evidence),
    )


def test_established_and_derived_facts_become_restrictions_on_the_bank_cells() -> None:
    geometry = _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    result, _ = _configured(
        _quantified_reading(),
        fixture_object_theory(),
        geometry,
        _quantities(1.0, 1.0, ("r",)),
    )
    (kept,) = result.interpretations
    assert {(f.property, f.value) for f in kept.facts} == {
        ("fixture.fact_a", 1.0),
        ("fixture.fact_b", 1.0),
        ("fixture.fact_ab", 1.0),
    }
    capability = result.configuration(OBJ0, Bank.CAPABILITY)
    assert capability == cell.intersect(
        cell.start(geometry[Bank.CAPABILITY]),
        _wanted(DEPTH_BOUND, MAG, sign="POS", hi=1),
    )
    domain = result.configuration(OBJ0, Bank.DOMAIN)
    assert domain == cell.intersect(
        cell.start(geometry[Bank.DOMAIN]), _wanted(NODE_MEMBERSHIP, MEM, values=(X,))
    )


def test_a_different_derived_fact_gives_a_different_cell() -> None:
    geometry = _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    one, _ = _configured(
        _quantified_reading(),
        fixture_object_theory(),
        geometry,
        _quantities(1.0, 1.0, ("r",)),
    )
    two, _ = _configured(
        _quantified_reading(),
        fixture_object_theory(),
        geometry,
        _quantities(1.0, 2.0, ("r",)),
    )
    assert one.configuration(OBJ0, Bank.CAPABILITY) != two.configuration(
        OBJ0, Bank.CAPABILITY
    )
    assert two.configuration(OBJ0, Bank.CAPABILITY) == cell.intersect(
        cell.start(geometry[Bank.CAPABILITY]),
        _wanted(DEPTH_BOUND, MAG, sign="POS", hi=2),
    )


def _quantity_c(value: float) -> tuple[Quantity, ...]:
    return (Quantity("artifact:0", "fixture_quantity_c", value, evidence=("r",)),)


@pytest.mark.parametrize(
    ("value", "point"),
    [
        (0.5, "fixture-mag-n2"),
        (5, "fixture-mag-n1"),
        (50, "fixture-mag-ref"),
        (500, P1),
        (5000, P2),
    ],
)
def test_a_point_from_restriction_places_the_object_at_the_resolved_node_on_both_sides(
    value: float, point: str
) -> None:
    geometry = _geometries(Bank.CAPABILITY)
    result, _ = _configured(
        _quantified_reading(),
        fixture_object_theory(),
        geometry,
        _quantity_c(value),
    )
    position = result.configuration(OBJ0, Bank.CAPABILITY)
    assert position == cell.intersect(
        cell.start(geometry[Bank.CAPABILITY]), _wanted(EXACT, MAG, values=(point,))
    )


def test_a_point_from_restriction_is_absent_without_its_quantity() -> None:
    geometry = _geometries(Bank.CAPABILITY)
    result, _ = _configured(
        _quantified_reading(), fixture_object_theory(), geometry, ()
    )
    assert not result.configurations


def test_a_quantity_that_names_none_of_the_objects_records_is_in_no_slice() -> None:
    geometry = _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    for evidence in ((), ("elsewhere",)):
        result, _ = _configured(
            _quantified_reading(),
            fixture_object_theory(),
            geometry,
            _quantities(1.0, 1.0, evidence),
        )
        assert not result.configurations
        (kept,) = result.interpretations
        assert not kept.facts and not kept.restrictions
        assert "fixture.quantified" not in kept.concepts


def test_provenance_names_the_concept_restriction_and_records_behind_each_contraction() -> (
    None
):
    reading = _quantified_reading()
    extra = _relation("x", "supports")
    reading = _reading(
        relations=(*reading.relations, extra),
        governing=dict(reading.governing_context),
        contexts=dict(reading.context_functions),
    )
    result, _ = _configured(
        reading,
        fixture_object_theory(),
        _geometries(Bank.CAPABILITY, Bank.DOMAIN),
        _quantities(1.0, 1.0, ("r",)),
    )
    (kept,) = result.interpretations
    by_bank = {p.bank: p for p in kept.restrictions}
    bound = by_bank[Bank.CAPABILITY]
    assert bound.concept == "fixture.quantified"
    assert bound.restriction == Restriction(DEPTH_BOUND, MAG, "POS", (), None, 1, "")
    assert bound.records == ("r",)
    member = by_bank[Bank.DOMAIN]
    assert member.restriction == Restriction(
        NODE_MEMBERSHIP, MEM, "", (X,), None, None, ""
    )
    # Satisfaction is record-local (Repair A): "x" is a supports relation, but outside the function context and with
    # no quantity of its own it does not satisfy the concept, so it is not a witness of either contraction.
    assert member.records == ("r",)


# --- cell.intersect is the only mutation; the arguments; the geometry mismatch ----------------------------------------


def test_cell_intersect_is_the_only_operation_that_narrows_a_configuration_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    theory = _theory(
        _restricts(
            "t.both",
            [
                _rule(Bank.CAPABILITY, EXACT, target=MAG, values=[P1]),
                _rule(Bank.CAPABILITY, NODE_MEMBERSHIP, target=MEM, values=[X]),
            ],
        )
    )
    geometry = _geometries(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    calls: list[Region] = []
    real = cell.intersect

    def spy(mask: Any, allowed: Any) -> Any:
        if isinstance(allowed, Region):
            calls.append(allowed)
        return real(mask, allowed)

    monkeypatch.setattr(cell, "intersect", spy)
    result, _ = _configured(reading, theory, geometry)
    assert calls == [
        _wanted(EXACT, MAG, values=(P1,)),
        _wanted(NODE_MEMBERSHIP, MEM, values=(X,)),
    ]
    assert result.configuration(OBJ0, Bank.CAPABILITY) is not None

    monkeypatch.setattr(cell, "intersect", lambda mask, allowed: mask)
    inert, _ = _configured(reading, theory, geometry)
    assert inert.configuration(OBJ0, Bank.CAPABILITY) == cell.start(
        geometry[Bank.CAPABILITY]
    )


def test_a_restriction_on_a_bank_without_a_geometry_is_a_placement_residual() -> None:
    theory = _theory(
        _restricts("t.x", [_rule(Bank.DOMAIN, NODE_MEMBERSHIP, target=MEM, values=[X])])
    )
    result, _ = _configured(
        _reading(relations=(_relation("r", "supports"),)),
        theory,
        _geometries(Bank.CAPABILITY),
    )
    # A missing bank does not raise and writes no cell: the concept stays asserted and the (record, bank) pair is
    # named as unavailable, for the residual stage.
    (kept,) = result.interpretations
    assert "t.x" in kept.concepts
    assert kept.unavailable == (("r", Bank.DOMAIN),)
    assert not kept.restrictions and not result.configurations


def test_a_restriction_naming_a_target_the_geometry_lacks_fails_loud() -> None:
    # A rule targeting a constituent the (seeded) bank geometry lacks is a seed self-inconsistency,
    # not a knowledge gap — it raises rather than vanishing into a silent residual (R62 / #2).
    theory = _theory(
        _restricts(
            "t.x",
            [_rule(Bank.CAPABILITY, NODE_MEMBERSHIP, target="no-such", values=[X])],
        )
    )
    with pytest.raises(ObjectTheoryError):
        _configured(
            _reading(relations=(_relation("r", "supports"),)),
            theory,
            _geometries(Bank.CAPABILITY),
        )


@pytest.mark.parametrize(
    ("kind", "target", "values"),
    [(EXACT, MAG, ["no-such-point"]), (NODE_MEMBERSHIP, MAG, [X])],
)
def test_a_malformed_restriction_on_an_authored_target_raises_the_geometry_error(
    kind: str, target: str, values: list[str]
) -> None:
    theory = _theory(_restricts("t.x", [_rule(Bank.CAPABILITY, kind, target=target, values=values)]))
    with pytest.raises(GeometryError, match="unknown_node"):
        _configured(
            _reading(relations=(_relation("r", "supports"),)),
            theory,
            _geometries(Bank.CAPABILITY),
        )


def test_the_arguments_must_name_a_geometry_with_a_theory_or_a_theory_alone() -> None:
    reading = _reading(relations=(_relation("r", "supports"),))
    objects = build_objects(reading, "me/Foo")
    frame = recognition_frame(reading)
    theory = fixture_object_theory()
    geometry = _geometries(Bank.CAPABILITY)
    with pytest.raises(ProjectError, match="missing_object_theory"):
        project(reading, frame, objects, geometry)  # type: ignore[call-overload]
    with pytest.raises(ProjectError, match="bad_arguments"):
        project(reading, frame, objects, theory, theory)  # type: ignore[call-overload]
    with pytest.raises(ProjectError, match="bad_arguments"):
        project(reading, frame, objects, theory, quantities=_quantities(1, 1, ("r",)))  # type: ignore[call-overload]


def test_the_configured_form_records_the_geometry_and_theory_versions() -> None:
    result, _ = _configured(
        _supports_r(), _TWO_BANKS, _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    )
    assert result.geometry_version == "fixture-geometry-1"
    assert result.object_theory_version == "t-1"


def test_the_configured_form_is_deterministic_and_an_empty_reading_projects_nothing() -> (
    None
):
    geometry = _geometries(Bank.CAPABILITY, Bank.DOMAIN)
    first, _ = _configured(_supports_r(), _TWO_BANKS, geometry)
    second, _ = _configured(_supports_r(), _TWO_BANKS, geometry)
    assert first == second
    empty, _ = _configured(_reading(), fixture_object_theory(), geometry)
    assert not empty.interpretations and not empty.configurations and not empty.joints
    assert not empty.unplaced and not empty.dropped
