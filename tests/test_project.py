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
from model_atlas.cards.object_theory import (
    ObjectTheory,
    fixture_object_theory,
    load_object_theory,
)
from model_atlas.cards.objects import ObjectSet, build_objects
from model_atlas.cards.project import (
    EMPTY_CELL,
    MUTUAL_EXCLUSION,
    Interpretations,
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
