"""Regression tests for the five mechanism repairs (A-E) of the card-position-encode engine.

One focused group per defect, each exercising the FIXED behaviour against the real engine: the generic fixture geometry
and fixture object-theory (or a small local theory over the same data format), driven through `project`,
`preserve` and `collect_evidence` directly. No production seed is named.

A. A function condition qualifies the witness record of a predicate, never the object at large (no cross-function leak).
B. The derived-fact closure spans every satisfied concept of an object, and reaches restriction resolution.
C. A quantity positions only the object it is about, whatever order conflicting quantities arrive in, after unit
   normalization.
D. A computed (`point_from`) restriction keeps its originating rule, so its `travels_across` warrant is found.
E. An exact restriction on an open end of a magnitude keeps the unnamed extension: it never settles.
"""

from __future__ import annotations

from typing import Any

from model_atlas import cell
from model_atlas.cards.evidence import collect_evidence
from model_atlas.cards.geometry import (
    BEYOND_HIGH,
    EXACT,
    BankGeometry,
    Magnitude,
    Mask,
    Restriction,
    fixture_geometry,
    region,
    settled_configuration,
)
from model_atlas.cards.object_theory import (
    ObjectTheory,
    Quantity,
    fixture_object_theory,
    load_object_theory,
)
from model_atlas.cards.objects import (
    ArtifactObject,
    Attachment,
    ObjectSet,
    Transformation,
    build_objects,
)
from model_atlas.cards.project import Interpretations, project
from model_atlas.cards.recognition import recognition_frame
from model_atlas.cards.relations import Operand, Relation, relation_status
from model_atlas.cards.semantic_read import CardReading
from model_atlas.cards.statement import UNRESOLVED_RULE, Literal, Statement
from model_atlas.cards.transform import preserve
from model_atlas.contract import Bank
from model_atlas.standing import Resolution, Standing, Status

KNOWN = Standing(Status.KNOWN, Resolution.RESOLVED)
OBJ0 = "obj:artifact:0"
MAG = "fixture-magnitude"
REF = "fixture-mag-ref"
N1 = "fixture-mag-n1"
P1 = "fixture-mag-p1"
P2 = "fixture-mag-p2"


# --- shared construction ---------------------------------------------------------------------------------------------


def _relation(ident: str, kind: str, *, ref: str = "artifact:0", text: str = "m") -> Relation:
    operands = (Operand("TERM", ref=ref, text=text, role="subject"),)
    return Relation(ident, "t", kind, operands, relation_status(operands))


def _statement(ident: str, predicate: str) -> Statement:
    body = Literal("artifact:0", predicate, "v", "positive")
    return Statement(ident, "t", body, UNRESOLVED_RULE, None, KNOWN, "this_model")


def _reading(
    *,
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


def _theory(*concepts: dict[str, Any], derivations: list[dict[str, Any]] | None = None) -> ObjectTheory:
    return load_object_theory(
        {"object_theory_version": "t-1", "concepts": list(concepts), "derivations": derivations or []}
    )


def _geometry(*banks: Bank) -> dict[Bank, BankGeometry]:
    return {bank: fixture_geometry() for bank in banks}


def _run(
    reading: CardReading,
    theory: ObjectTheory,
    geometry: dict[Bank, BankGeometry],
    quantities: tuple[Quantity, ...] = (),
    objects: ObjectSet | None = None,
) -> tuple[Interpretations, ObjectSet]:
    objects = objects if objects is not None else build_objects(reading, "me/Foo")
    return (
        project(reading, recognition_frame(reading), objects, geometry, theory, quantities=quantities),
        objects,
    )


def _at(geometry: BankGeometry, point: str) -> cell.PositionCell:
    return cell.intersect(cell.start(geometry), region(geometry, Restriction(EXACT, MAG, values=(point,))))


# --- A. recognition before interpretation: no cross-function leak --------------------------------------------------


def _function_gated(function: str) -> dict[str, Any]:
    """A concept that requires a `supports` relation under `function`."""
    return {
        "id": "t.gated",
        "constitutive": [
            {"source": "function", "functions": [function]},
            {"source": "relation", "kind": "supports"},
        ],
        "restrictions": [
            {
                "bank": "CAPABILITY",
                "kind": "node_membership",
                "target": "fixture-membership",
                "values": ["fixture-prop-x"],
            }
        ],
    }


def test_a_supports_under_one_function_and_an_unrelated_statement_under_another_does_not_satisfy_the_gated_concept() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("r", "supports"),),
        governing={"r": "c-cap", "s": "c-lim"},
        contexts={"c-cap": (("CAPABILITY",), "EXPLICIT"), "c-lim": (("LIMITATIONS",), "EXPLICIT")},
    )
    result, _ = _run(reading, _theory(_function_gated("LIMITATIONS")), _geometry(Bank.CAPABILITY))
    (kept,) = result.interpretations
    assert "t.gated" not in kept.concepts
    assert not result.configurations


def test_the_same_supports_under_the_concepts_own_function_does_satisfy_it() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("r", "supports"),),
        governing={"r": "c-lim", "s": "c-cap"},
        contexts={"c-cap": (("CAPABILITY",), "EXPLICIT"), "c-lim": (("LIMITATIONS",), "EXPLICIT")},
    )
    result, _ = _run(reading, _theory(_function_gated("LIMITATIONS")), _geometry(Bank.CAPABILITY))
    (kept,) = result.interpretations
    assert "t.gated" in kept.concepts
    assert result.configuration(OBJ0, Bank.CAPABILITY) is not None


def test_the_leak_is_closed_for_the_fixture_theorys_function_gated_concept_too() -> None:
    reading = _reading(
        statements=(_statement("s", "fixture_predicate"),),
        relations=(_relation("r", "supports"),),
        governing={"r": "c-other", "s": "c-a"},
        contexts={"c-other": (("some_other_function",), "EXPLICIT"), "c-a": (("fixture_function_a",), "EXPLICIT")},
    )
    result, _ = _run(reading, fixture_object_theory(), _geometry(Bank.CAPABILITY, Bank.QUALITY))
    (kept,) = result.interpretations
    assert "fixture.function_gated" not in kept.concepts


# --- B. the derived closure reaches restriction resolution -------------------------------------------------------


def _closure_theory() -> ObjectTheory:
    """a and b are established by two separate concepts; c = a x b; a third concept's restriction depends on c."""

    def establishes(concept_id: str, quantity: str, prop: str) -> dict[str, Any]:
        return {
            "id": concept_id,
            "constitutive": [
                {"source": "relation", "kind": "supports"},
                {"source": "quantity", "property": quantity},
            ],
            "facts": [{"property": prop, "quantity": quantity}],
        }

    return _theory(
        establishes("t.a", "t_quantity_a", "t.a"),
        establishes("t.b", "t_quantity_b", "t.b"),
        {
            "id": "t.c",
            "constitutive": [{"source": "relation", "kind": "supports"}],
            "restrictions": [
                {"bank": "CAPABILITY", "kind": "exact", "target": MAG, "point_from": "t.c"}
            ],
        },
        derivations=[
            {"id": "t.derive_c", "output": "t.c", "inputs": ["t.a", "t.b"], "op": "product", "unit": "t_unit"}
        ],
    )


def test_a_restriction_depending_on_a_derived_fact_resolves_when_its_inputs_come_from_other_concepts() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    quantities = (
        Quantity("this_model", "t_quantity_a", 7.0, evidence=("r",)),
        Quantity("this_model", "t_quantity_b", 10.0, evidence=("r",)),
    )
    result, _ = _run(reading, _closure_theory(), geometry, quantities)
    (kept,) = result.interpretations
    assert {(f.property, f.value) for f in kept.facts} == {("t.a", 7.0), ("t.b", 10.0), ("t.c", 70.0)}
    # 70 lies in [10, 100): the reference point of the fixture magnitude.
    assert result.configuration(OBJ0, Bank.CAPABILITY) == _at(geometry[Bank.CAPABILITY], REF)
    (restriction,) = kept.restrictions
    assert restriction.concept == "t.c"
    # The derivation is walked backwards, so both of its operands are counted as used.
    assert restriction.properties == ("t.a", "t.b", "t.c")


def test_the_restriction_does_not_resolve_while_one_input_is_missing() -> None:
    reading = _reading(relations=(_relation("r", "supports"),))
    quantities = (Quantity("this_model", "t_quantity_a", 7.0, evidence=("r",)),)
    result, _ = _run(reading, _closure_theory(), _geometry(Bank.CAPABILITY), quantities)
    assert not result.configurations


# --- C. a quantity positions only its own object; conflicts are order-independent ------------------------------


def _sized(prop: str) -> ObjectTheory:
    """One concept: any `prop` quantity becomes a fact, and a point_from restriction places the object on the magnitude."""
    return _theory(
        {
            "id": "t.sized",
            "constitutive": [
                {"source": "relation", "kind": "supports"},
                {"source": "quantity", "property": prop},
            ],
            "facts": [{"property": "t.size", "quantity": prop}],
            "restrictions": [
                {"bank": "CAPABILITY", "kind": "exact", "target": MAG, "point_from": "t.size"}
            ],
        }
    )


def test_a_quantity_about_the_model_places_it_and_the_same_quantity_about_a_teacher_does_not() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    own, _ = _run(reading, _sized("size"), geometry, (Quantity("this_model", "size", 50.0, evidence=("r",)),))
    assert own.configuration(OBJ0, Bank.CAPABILITY) == _at(geometry[Bank.CAPABILITY], REF)
    teacher, _ = _run(reading, _sized("size"), geometry, (Quantity("teacher", "size", 50.0, evidence=("r",)),))
    assert not teacher.configurations
    (kept,) = teacher.interpretations
    assert not kept.facts


def test_a_teachers_quantity_places_the_teacher_object_and_not_the_model() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(
        relations=(
            _relation("r", "supports"),
            _relation("rt", "supports", ref="artifact:1", text="teacher"),
        )
    )
    objects = build_objects(reading, "me/Foo")
    teacher = objects.artifact("artifact:1")
    assert teacher is not None
    assert teacher.id != objects.model.id
    result, _ = _run(
        reading, _sized("size"), geometry, (Quantity("artifact:1", "size", 5000.0, evidence=("rt",)),), objects
    )
    assert result.configuration(objects.model.id, Bank.CAPABILITY) is None
    assert result.configuration(teacher.id, Bank.CAPABILITY) == _at(geometry[Bank.CAPABILITY], P2)


def test_a_quantity_cited_to_the_models_record_but_about_the_teacher_places_neither() -> None:
    reading = _reading(
        relations=(
            _relation("r", "supports"),
            _relation("rt", "supports", ref="artifact:1", text="teacher"),
        )
    )
    objects = build_objects(reading, "me/Foo")
    result, _ = _run(
        reading,
        _sized("size"),
        _geometry(Bank.CAPABILITY),
        (Quantity("artifact:1", "size", 5000.0, evidence=("r",)),),
        objects,
    )
    assert not result.configurations


def test_conflicting_quantities_for_one_property_give_the_same_result_in_either_order() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    seventy = Quantity("this_model", "size", 70.0, evidence=("r",))
    seven = Quantity("this_model", "size", 7.0, evidence=("r",))
    first, _ = _run(reading, _sized("size"), geometry, (seventy, seven))
    second, _ = _run(reading, _sized("size"), geometry, (seven, seventy))
    assert first == second
    # The disagreement is kept for inspection but never positions the model.
    assert not first.configurations
    (kept,) = first.interpretations
    assert sorted(f.value for f in kept.facts) == [7.0, 70.0]


def test_a_quantity_is_conflict_free_only_after_unit_normalization() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    in_millions = Quantity("this_model", "parameter_count", 7000.0, "M", evidence=("r",))
    in_billions = Quantity("this_model", "parameter_count", 7.0, "B", evidence=("r",))
    theory = _sized("parameter_count")

    # Unnormalized, the same size written in two units reads as two disagreeing facts.
    raw, _ = _run(reading, theory, geometry, (in_millions, in_billions))
    assert not raw.configurations

    # The evidence bridge canonicalizes explicitly unit-bearing counts: both are 7.0 B, one fact, one position.
    evidence = collect_evidence(reading, quantities=(in_millions, in_billions))
    assert {(q.value, q.unit) for q in evidence.quantities} == {(7.0, "B")}
    normalized, _ = _run(evidence.reading, theory, geometry, evidence.quantities)
    assert normalized.configuration(OBJ0, Bank.CAPABILITY) == _at(geometry[Bank.CAPABILITY], N1)


# --- D. a computed restriction keeps its warrant across an edge ---------------------------------------------------


def _warranted_theory(*travels: str) -> ObjectTheory:
    return _theory(
        {
            "id": "t.sized",
            "constitutive": [{"source": "quantity", "property": "size"}],
            "facts": [{"property": "t.size", "quantity": "size"}],
            "restrictions": [
                {
                    "bank": "CAPABILITY",
                    "kind": "exact",
                    "target": MAG,
                    "point_from": "t.size",
                    "travels_across": list(travels),
                }
            ],
        }
    )


def _base_and_derived() -> tuple[CardReading, ObjectSet]:
    """Two artifacts, a `quantized_from` edge from the base (obj 1) to the derived object (obj 0), one record on the base."""
    reading = _reading(relations=(_relation("r", "supports", ref="artifact:1", text="base"),))
    objects = ObjectSet(
        model_id="me/Foo",
        artifacts=(
            ArtifactObject("obj:artifact:0", "artifact:0", "", True),
            ArtifactObject("obj:artifact:1", "artifact:1", "", False),
        ),
        configurations=(),
        transformations=(Transformation("t0", "quantized_from", "obj:artifact:0", "obj:artifact:1", ()),),
        attachments=(Attachment("r", "relation", "obj:artifact:1"),),
        unattached=(),
    )
    return reading, objects


def _carried(theory: ObjectTheory) -> tuple[Interpretations, dict[Bank, BankGeometry]]:
    geometry = _geometry(Bank.CAPABILITY)
    reading, objects = _base_and_derived()
    quantities = (Quantity("obj:artifact:1", "size", 500.0, evidence=("r",)),)
    projected, _ = _run(reading, theory, geometry, quantities, objects)
    return preserve(projected, objects, geometry, theory), geometry


def test_a_computed_restriction_with_a_travels_across_warrant_transfers_across_that_edge() -> None:
    result, geometry = _carried(_warranted_theory("quantized_from"))
    base = result.configuration("obj:artifact:1", Bank.CAPABILITY)
    assert base == _at(geometry[Bank.CAPABILITY], P1)
    # The derived object holds no record of its own: the transferred restriction is its only evidence.
    assert result.configuration("obj:artifact:0", Bank.CAPABILITY) == base


def test_the_same_computed_restriction_does_not_cross_an_edge_it_is_not_warranted_for() -> None:
    result, geometry = _carried(_warranted_theory("merged_from"))
    assert result.configuration("obj:artifact:1", Bank.CAPABILITY) == _at(geometry[Bank.CAPABILITY], P1)
    assert result.configuration("obj:artifact:0", Bank.CAPABILITY) is None


# --- E. an exact restriction on an open end keeps the unnamed extension ------------------------------------------


def _scale(*, open_high: bool) -> BankGeometry:
    return BankGeometry(
        geometry_version="t-scale-1",
        bipolar=True,
        constituents=(
            Magnitude(
                id=MAG,
                points=("fixture-mag-n2", N1, REF, P1, P2),
                reference=REF,
                open_low=False,
                open_high=open_high,
                boundaries=(1.0, 10.0, 100.0, 1000.0),
            ),
        ),
    )


def test_an_exact_restriction_on_the_open_high_endpoint_retains_the_unnamed_extension() -> None:
    geometry = _scale(open_high=True)
    wanted = region(geometry, Restriction(EXACT, MAG, values=(P2,)))
    (box,) = wanted.boxes
    ((_, part),) = box.parts
    assert isinstance(part, Mask)
    assert part.points == frozenset({P2})
    assert part.beyond == frozenset({BEYOND_HIGH})
    # Nothing settles: more than the named endpoint is still possible.
    assert settled_configuration(geometry, wanted) is None
    position = cell.intersect(cell.start(geometry), wanted)
    assert cell.depth_of(position, MAG) is None
    # The sign alone is known.
    assert cell.navigation(position).sign == 1


def test_the_same_restriction_settles_on_a_closed_end_and_on_an_interior_point() -> None:
    closed = _scale(open_high=False)
    end = region(closed, Restriction(EXACT, MAG, values=(P2,)))
    assert settled_configuration(closed, end) is not None
    assert cell.depth_of(cell.intersect(cell.start(closed), end), MAG) == 2
    opened = _scale(open_high=True)
    interior = region(opened, Restriction(EXACT, MAG, values=(P1,)))
    assert settled_configuration(opened, interior) is not None
    assert cell.depth_of(cell.intersect(cell.start(opened), interior), MAG) == 1


def test_a_quantity_above_the_last_cutoff_places_the_object_at_an_endpoint_that_is_not_settled() -> None:
    geometry = _geometry(Bank.CAPABILITY)
    reading = _reading(relations=(_relation("r", "supports"),))
    result, _ = _run(reading, _sized("size"), geometry, (Quantity("this_model", "size", 5000.0, evidence=("r",)),))
    position = result.configuration(OBJ0, Bank.CAPABILITY)
    assert position == _at(geometry[Bank.CAPABILITY], P2)
    assert cell.depth_of(position, MAG) is None
