"""Tests for model_atlas.cards.transform (card-position-encode, F-C2): transformation-property-preservation.

The module is mechanism over whatever object-theory it is given. Every concept here is the object-theory module's
generic fixture or a local test construction; no production seed exists or is referenced, and no test names a real
concept's bank.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from model_atlas import cell
from model_atlas.cards import transform as transform_module
from model_atlas.cards.object_theory import (
    ObjectTheory,
    fixture_object_theory,
    load_object_theory,
)
from model_atlas.cards.objects import (
    ArtifactObject,
    Attachment,
    ObjectSet,
    Transformation,
)
from model_atlas.cards.project import (
    EMPTY_CELL,
    Interpretations,
    project,
)
from model_atlas.cards.recognition import recognition_frame
from model_atlas.cards.relations import Operand, Relation, relation_status
from model_atlas.cards.semantic_read import CardReading
from model_atlas.cards.transform import preserve
from model_atlas.contract import Bank

BASE = "obj:artifact:1"
DERIVED = "obj:artifact:0"
THIRD = "obj:artifact:2"


def _objects(
    edges: tuple[tuple[str, str, str], ...],
    attached: dict[str, tuple[str, ...]] | None = None,
    count: int = 2,
) -> ObjectSet:
    """An object set of `count` artifacts; `edges` are (kind, derived, base); `attached` maps object -> record ids."""
    artifacts = tuple(
        ArtifactObject(f"obj:artifact:{n}", f"artifact:{n}", "", n == 0)
        for n in range(count)
    )
    attachments = tuple(
        Attachment(record, "relation", owner)
        for owner, records in (attached or {}).items()
        for record in records
    )
    return ObjectSet(
        model_id="me/Foo",
        artifacts=artifacts,
        configurations=(),
        transformations=tuple(
            Transformation(f"t{index}", kind, derived, base, ())
            for index, (kind, derived, base) in enumerate(edges)
        ),
        attachments=attachments,
        unattached=(),
    )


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


def _relation(ident: str, subject: str) -> Relation:
    operands = (Operand("TERM", ref=subject, text="m", role="subject"),)
    return Relation(ident, "t", "supports", operands, relation_status(operands))


def _run(
    theory: ObjectTheory,
    edges: tuple[tuple[str, str, str], ...],
    *,
    base_records: tuple[str, ...] = ("rb",),
    derived_records: tuple[str, ...] = (),
    governing: dict[str, str] | None = None,
    contexts: Mapping[str, tuple[tuple[str, ...], str]] | None = None,
) -> tuple[Interpretations, Interpretations, ObjectSet]:
    """Project a reading whose base (and optionally derived) object holds `supports` relations, then preserve."""
    relations = tuple(_relation(r, "artifact:1") for r in base_records) + tuple(
        _relation(r, "artifact:0") for r in derived_records
    )
    reading = CardReading(
        statements=(),
        relations=relations,
        residuals=(),
        reader_version="test",
        governing_context=governing or {},
        context_functions=dict(contexts or {}),
    )
    objects = _objects(edges, {BASE: base_records, DERIVED: derived_records})
    projected = project(reading, recognition_frame(reading), objects, theory)
    return projected, preserve(projected, objects, theory), objects


def _derived_edge(kind: str) -> tuple[tuple[str, str, str], ...]:
    return ((kind, DERIVED, BASE),)


# --- travels_across decides what crosses ------------------------------------------------------------------------


def test_a_projection_whose_travels_across_excludes_the_edge_kind_does_not_reach_the_derived_object() -> (
    None
):
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from", "finetuned_from"],
                }
            ],
        )
    )
    projected, result, _ = _run(theory, _derived_edge("quantized_from"))
    assert result.mask(BASE, Bank.CAPABILITY) == cell.POS
    assert result.mask(DERIVED, Bank.CAPABILITY) is None
    assert not result.of_object(DERIVED)
    assert result == projected


def test_a_projection_whose_travels_across_includes_the_edge_kind_narrows_the_derived_cell() -> (
    None
):
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["quantized_from"],
                }
            ],
        )
    )
    _, result, _ = _run(theory, _derived_edge("quantized_from"))
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS
    (derived,) = result.of_object(DERIVED)
    assert [(p.concept, p.bank, p.sign, p.records) for p in derived.provenance] == [
        ("t.c", Bank.CAPABILITY, "POS", ("rb",))
    ]
    assert derived.concepts == ()
    assert result.mask(BASE, Bank.CAPABILITY) == cell.POS


def test_only_the_warranted_projection_of_a_concept_crosses() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
                },
                {"bank": "QUALITY", "sign": "NEG"},
            ],
        )
    )
    _, result, _ = _run(theory, _derived_edge("derived_from"))
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS
    assert result.mask(DERIVED, Bank.QUALITY) is None
    assert result.mask(BASE, Bank.QUALITY) == cell.NEG


def test_the_fixture_theory_default_is_no_inheritance() -> None:
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(_derived_edge("derived_from"), {BASE: ("rb",)})
    theory = fixture_object_theory()
    projected = project(reading, recognition_frame(reading), objects, theory)
    assert projected.mask(BASE, Bank.CAPABILITY) == cell.POS
    result = preserve(projected, objects, theory)
    assert result.mask(DERIVED, Bank.CAPABILITY) is None
    assert result == projected


# --- a function-gated projection (present because project had the frame) -----------------------------------------


def test_a_function_gated_base_projection_transfers_when_warranted() -> None:
    governing = {"rb": "c"}
    contexts = {"c": (("fixture_function_a",), "EXPLICIT")}
    theory = fixture_object_theory()
    projected, result, _ = _run(
        theory,
        _derived_edge("finetuned_from"),
        governing=governing,
        contexts=contexts,
    )
    base_concepts = projected.of_object(BASE)[0].concepts
    assert "fixture.function_gated" in base_concepts
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS
    # the gated concept's other projection (QUALITY ZERO) does not travel, so the derived quality stays open
    assert result.mask(BASE, Bank.QUALITY) == cell.ZERO
    assert result.mask(DERIVED, Bank.QUALITY) is None


def test_a_function_gated_projection_absent_the_function_has_nothing_to_transfer() -> (
    None
):
    _, result, _ = _run(fixture_object_theory(), _derived_edge("finetuned_from"))
    assert result.mask(DERIVED, Bank.CAPABILITY) is None


def test_a_function_gated_projection_is_not_transferred_across_an_edge_kind_it_does_not_name() -> (
    None
):
    governing = {"rb": "c"}
    contexts = {"c": (("fixture_function_a",), "EXPLICIT")}
    _, result, _ = _run(
        fixture_object_theory(),
        _derived_edge("quantized_from"),
        governing=governing,
        contexts=contexts,
    )
    assert result.mask(BASE, Bank.CAPABILITY) == cell.POS
    assert result.mask(DERIVED, Bank.CAPABILITY) is None


# --- open is not ZERO and is not the base's sign -----------------------------------------------------------------


def test_an_unwarranted_derived_cell_is_open_not_zero_and_not_the_bases_sign() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
                },
                {"bank": "QUALITY", "sign": "NEG"},
            ],
        )
    )
    _, result, _ = _run(theory, _derived_edge("derived_from"))
    quality = result.mask(DERIVED, Bank.QUALITY)
    assert quality is None
    assert result.mask(BASE, Bank.QUALITY) == cell.NEG
    # opening the cell as the engine does gives every state: neither ZERO alone nor the base's NEG alone
    opened = cell.start(True)
    assert opened != cell.ZERO and opened != cell.NEG and cell.is_residual(opened)


def test_an_unwarranted_transfer_leaves_the_derived_objects_own_cell_untouched() -> (
    None
):
    theory = _theory(
        _supports(
            "t.base_c",
            [{"bank": "CAPABILITY", "sign": "POS"}],
        ),
    )
    projected, result, _ = _run(
        theory,
        _derived_edge("derived_from"),
        derived_records=("rd",),
    )
    assert result == projected
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS


# --- conflicts drop the interpretation ---------------------------------------------------------------------------


def test_a_warranted_transfer_that_conflicts_with_the_derived_objects_own_projection_drops_the_interpretation() -> (
    None
):
    # the base's concept projects POS and travels; the derived object's own record projects NEG on the same bank
    theory = _theory(
        {
            "id": "t.base",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "projections": [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
                }
            ],
        }
    )
    reading_relations = (_relation("rb", "artifact:1"), _relation("rd", "artifact:0"))
    reading = CardReading(
        statements=(),
        relations=reading_relations,
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(_derived_edge("derived_from"), {BASE: ("rb",), DERIVED: ("rd",)})
    projected = project(reading, recognition_frame(reading), objects, theory)
    # both objects project POS; make the derived one's own cell NEG by editing it as a hand-built interpretation
    (derived,) = projected.of_object(DERIVED)
    forced = _with_cell(projected, derived, Bank.CAPABILITY, cell.NEG)
    result = preserve(forced, objects, theory)
    assert not result.of_object(DERIVED)
    assert [(d.object, d.reason, d.detail) for d in result.dropped] == [
        (DERIVED, EMPTY_CELL, Bank.CAPABILITY.value)
    ]
    assert result.mask(DERIVED, Bank.CAPABILITY) is None
    assert result.unplaced == ("rd",)
    assert result.mask(BASE, Bank.CAPABILITY) == cell.POS


def _with_cell(
    interpretations: Interpretations, target: Any, bank: Bank, mask: int
) -> Interpretations:
    from dataclasses import replace

    from model_atlas.cards.project import BankCell

    edited = replace(target, cells=(BankCell(bank, mask),))
    return replace(
        interpretations,
        interpretations=tuple(
            edited if item == target else item
            for item in interpretations.interpretations
        ),
    )


def test_a_transfer_that_agrees_with_the_derived_objects_own_cell_keeps_it() -> None:
    theory = _theory(
        {
            "id": "t.base",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "projections": [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
                }
            ],
        }
    )
    projected, result, _ = _run(
        theory, _derived_edge("derived_from"), derived_records=("rd",)
    )
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS
    assert not result.dropped
    assert len(result.of_object(DERIVED)) == 1
    assert projected.mask(DERIVED, Bank.CAPABILITY) == cell.POS


# --- competing base interpretations ------------------------------------------------------------------------------


def test_a_derived_cell_is_the_union_over_the_base_interpretations_it_was_paired_with() -> (
    None
):
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "QUALITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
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
    governing = {"rb": "c"}
    contexts = {"c": (("f1", "f2"), "EXPLICIT")}
    projected, result, _ = _run(
        theory,
        _derived_edge("derived_from"),
        governing=governing,
        contexts=contexts,
    )
    assert len(projected.of_object(BASE)) == 2
    assert result.mask(BASE, Bank.QUALITY) == cell.POS | cell.NEG
    assert result.mask(DERIVED, Bank.QUALITY) == cell.POS | cell.NEG
    assert len(result.of_object(DERIVED)) == 2


# --- structure of the edges --------------------------------------------------------------------------------------


def test_a_projection_crosses_a_chain_of_warranted_edges() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["finetuned_from", "quantized_from"],
                }
            ],
        )
    )
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    # artifact:1 is the root, artifact:2 finetuned from it, artifact:0 quantized from artifact:2
    objects = _objects(
        (("quantized_from", DERIVED, THIRD), ("finetuned_from", THIRD, BASE)),
        {BASE: ("rb",)},
        count=3,
    )
    projected = project(reading, recognition_frame(reading), objects, theory)
    result = preserve(projected, objects, theory)
    assert result.mask(THIRD, Bank.CAPABILITY) == cell.POS
    assert result.mask(DERIVED, Bank.CAPABILITY) == cell.POS


def test_a_chain_stops_at_the_first_unwarranted_edge() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["finetuned_from"],
                }
            ],
        )
    )
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(
        (("quantized_from", DERIVED, THIRD), ("finetuned_from", THIRD, BASE)),
        {BASE: ("rb",)},
        count=3,
    )
    projected = project(reading, recognition_frame(reading), objects, theory)
    result = preserve(projected, objects, theory)
    assert result.mask(THIRD, Bank.CAPABILITY) == cell.POS
    assert result.mask(DERIVED, Bank.CAPABILITY) is None


def test_an_edge_with_an_unknown_endpoint_or_a_self_edge_carries_nothing() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [{"bank": "CAPABILITY", "sign": "POS", "travels_across": ["derived_from"]}],
        )
    )
    edges = (
        ("derived_from", "obj:artifact:9", BASE),
        ("derived_from", DERIVED, "obj:artifact:9"),
        ("derived_from", BASE, BASE),
    )
    projected, result, _ = _run(theory, edges)
    assert result == projected


def test_a_base_with_no_surviving_interpretation_transfers_nothing() -> None:
    theory = _theory(
        _supports(
            "t.c",
            [{"bank": "CAPABILITY", "sign": "POS", "travels_across": ["derived_from"]}],
        )
    )
    _, result, objects = _run(theory, _derived_edge("derived_from"), base_records=())
    assert not result.interpretations
    assert result.mask(DERIVED, Bank.CAPABILITY) is None
    assert objects.attached_to(BASE) == ()


def test_a_derived_object_whose_own_interpretations_were_all_dropped_stays_unplaced() -> (
    None
):
    theory = _theory(
        {
            "id": "t.neg",
            "constitutive": [{"source": "relation", "kind": "limited_by"}],
            "projections": [{"bank": "LINEAGE", "sign": "NEG"}],
        },
        {
            "id": "t.base",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "projections": [
                {
                    "bank": "CAPABILITY",
                    "sign": "POS",
                    "travels_across": ["derived_from"],
                }
            ],
        },
    )
    operands = (Operand("TERM", ref="artifact:0", text="m", role="subject"),)
    dead = Relation("rd", "t", "limited_by", operands, relation_status(operands))
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"), dead),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(_derived_edge("derived_from"), {BASE: ("rb",), DERIVED: ("rd",)})
    projected = project(reading, recognition_frame(reading), objects, theory)
    assert projected.unplaced == ("rd",)
    result = preserve(projected, objects, theory)
    assert result == projected
    assert result.mask(DERIVED, Bank.CAPABILITY) is None


def test_the_input_interpretations_are_not_modified_and_the_result_is_deterministic() -> (
    None
):
    theory = _theory(
        _supports(
            "t.c",
            [{"bank": "CAPABILITY", "sign": "POS", "travels_across": ["derived_from"]}],
        )
    )
    projected, first, objects = _run(theory, _derived_edge("derived_from"))
    assert projected.mask(DERIVED, Bank.CAPABILITY) is None
    assert preserve(projected, objects, theory) == first
    assert first.object_theory_version == projected.object_theory_version


# --- the module's own discipline ---------------------------------------------------------------------------------


def test_the_module_imports_only_the_stdlib_and_the_allowed_modules() -> None:
    source = Path(transform_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    allowed = {
        "collections.abc",
        "dataclasses",
        "__future__",
        "contract",
        "object_theory",
        "objects",
        "project",
    }
    imported = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert imported <= allowed | {None}


def test_the_module_does_not_rederive_projections() -> None:
    source = Path(transform_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {"satisfies", "project_concept", "sign_of_projection", "holds"}
