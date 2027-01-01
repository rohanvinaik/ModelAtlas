"""Tests for model_atlas.cards.transform over configuration-cells (card-position-encode, F-PT thin core).

The module is mechanism over whatever geometry and object-theory it is given. Every id here is the geometry's or the
object-theory's generic fixture, or a local `t.`-prefixed test construction; no production seed exists or is referenced,
and no test names a real concept's bank.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from model_atlas import cell
from model_atlas.cards import transform as transform_module
from model_atlas.cards.geometry import (
    EXCLUSION,
    NEUTRALITY,
    NODE_MEMBERSHIP,
    BankGeometry,
    Restriction,
    fixture_geometry,
    region,
)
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
    ConfiguredBank,
    Interpretation,
    Interpretations,
    ProjectError,
    RestrictionProvenance,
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

X = Restriction(NODE_MEMBERSHIP, "fixture-membership", values=("fixture-prop-x",))
Y = Restriction(NODE_MEMBERSHIP, "fixture-membership", values=("fixture-prop-y",))
Z = Restriction(NODE_MEMBERSHIP, "fixture-membership", values=("fixture-prop-z",))
NOT_X = Restriction(EXCLUSION, "fixture-membership", values=("fixture-prop-x",))


def _geometry(
    banks: tuple[Bank, ...] = (Bank.CAPABILITY, Bank.DOMAIN, Bank.EFFICIENCY),
) -> dict[Bank, BankGeometry]:
    return {bank: fixture_geometry() for bank in banks}


GEOMETRY = _geometry()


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


def _rule(bank: str, shape: Restriction, *travels: str) -> dict[str, Any]:
    return {
        "bank": bank,
        "kind": shape.kind,
        "target": shape.target,
        "values": list(shape.values),
        "travels_across": list(travels),
    }


def _theory(*concepts: dict[str, Any]) -> ObjectTheory:
    return load_object_theory(
        {"object_theory_version": "t-1", "concepts": list(concepts)}
    )


def _concept(concept_id: str, kind: str, *rules: dict[str, Any]) -> dict[str, Any]:
    """A concept satisfied by one relation of `kind`, carrying the restriction `rules`."""
    return {
        "id": concept_id,
        "constitutive": [{"source": "relation", "kind": kind}],
        "restrictions": list(rules),
    }


def _held(concept: str, bank: Bank, shape: Restriction) -> RestrictionProvenance:
    return RestrictionProvenance(concept, bank, shape, ("rec",))


def _interpretation(
    object_id: str, *held: RestrictionProvenance, geometry: Mapping[Bank, BankGeometry] = GEOMETRY
) -> Interpretation:
    """A surviving interpretation holding `held`, its cells built as `project` builds them."""
    positions: dict[Bank, Any] = {}
    for item in held:
        bank_geometry = geometry[item.bank]
        opened = positions.get(item.bank, cell.start(bank_geometry))
        positions[item.bank] = cell.intersect(opened, region(bank_geometry, item.restriction))
    return Interpretation(
        object=object_id,
        functions=(),
        operands=(),
        concepts=tuple(dict.fromkeys(item.concept for item in held)),
        cells=(),
        provenance=(),
        configurations=tuple(
            ConfiguredBank(bank, positions[bank])
            for bank in Bank
            if bank in positions
        ),
        restrictions=held,
    )


def _wrap(*interpretations: Interpretation) -> Interpretations:
    return Interpretations(
        interpretations=interpretations,
        dropped=(),
        placements=(),
        unplaced=(),
        object_theory_version="t-1",
        geometry_version="fixture-geometry-1",
    )


def _edge(kind: str) -> tuple[tuple[str, str, str], ...]:
    return ((kind, DERIVED, BASE),)


def _cell_of(result: Interpretations, object_id: str, bank: Bank) -> Any:
    return result.configuration(object_id, bank)


def _region_cell(bank: Bank, shape: Restriction, geometry: Mapping[Bank, BankGeometry] = GEOMETRY) -> Any:
    return cell.intersect(cell.start(geometry[bank]), region(geometry[bank], shape))


# two warranted-differently restrictions of one concept, held by the base
THEORY = _theory(
    _concept(
        "t.c",
        "supports",
        _rule("CAPABILITY", X, "quantized_from", "derived_from"),
        _rule("DOMAIN", Y, "derived_from"),
    )
)
BASE_HELD = (_held("t.c", Bank.CAPABILITY, X), _held("t.c", Bank.DOMAIN, Y))


# --- travels_across decides what crosses ------------------------------------------------------------------------


def test_a_restriction_whose_travels_across_excludes_the_edge_kind_does_not_reach_the_derived_object() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    # DOMAIN's rule lists only derived_from: nothing of it reaches a quantization of the base
    assert _cell_of(result, DERIVED, Bank.DOMAIN) is None
    assert _cell_of(result, BASE, Bank.DOMAIN) == _region_cell(Bank.DOMAIN, Y)
    (derived,) = result.of_object(DERIVED)
    assert [h.bank for h in derived.restrictions] == [Bank.CAPABILITY]


def test_a_restriction_whose_travels_across_includes_the_edge_kind_narrows_the_derived_cell() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    (derived,) = result.of_object(DERIVED)
    assert derived.restrictions == (_held("t.c", Bank.CAPABILITY, X),)
    assert derived.position(Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    assert derived.concepts == ()
    # the base is untouched
    assert result.of_object(BASE) == projected.of_object(BASE)


def test_each_edge_kind_carries_exactly_the_restrictions_that_name_it() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge("derived_from")), GEOMETRY, THEORY)
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    assert _cell_of(result, DERIVED, Bank.DOMAIN) == _region_cell(Bank.DOMAIN, Y)


@pytest.mark.parametrize("kind", ["merged_from", "finetuned_from", "unknown_kind", ""])
def test_an_edge_kind_no_rule_lists_carries_nothing(kind: str) -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge(kind)), GEOMETRY, THEORY)
    assert not result.of_object(DERIVED)
    assert result.configuration(DERIVED, Bank.CAPABILITY) is None
    assert result.interpretations == projected.interpretations
    assert result.dropped == () and result.unplaced == ()


def test_the_fixture_theory_travelling_rule_crosses_quantized_from_and_its_other_rule_never_does() -> None:
    theory = fixture_object_theory()
    held_travelling = RestrictionProvenance(
        "fixture.quantified",
        Bank.CAPABILITY,
        Restriction("depth_bound", "fixture-magnitude", "POS", hi=1),
        ("rq",),
    )
    held_plain = RestrictionProvenance(
        "fixture.quantified",
        Bank.DOMAIN,
        Restriction(NODE_MEMBERSHIP, "fixture-membership", values=("fixture-prop-x",)),
        ("rq",),
    )
    projected = _wrap(_interpretation(BASE, held_travelling, held_plain))
    for kind in ("quantized_from", "derived_from"):
        result = preserve(projected, _objects(_edge(kind)), GEOMETRY, theory)
        got = {
            bank: result.configuration(DERIVED, bank)
            for bank in (Bank.CAPABILITY, Bank.DOMAIN)
        }
        assert got[Bank.DOMAIN] is None
        if kind == "quantized_from":
            assert got[Bank.CAPABILITY] == _region_cell(
                Bank.CAPABILITY, held_travelling.restriction
            )
        else:
            assert got[Bank.CAPABILITY] is None


def test_a_restriction_of_a_concept_the_theory_does_not_know_has_no_warrant() -> None:
    projected = _wrap(_interpretation(BASE, _held("t.unknown", Bank.CAPABILITY, X)))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    assert not result.of_object(DERIVED)


def test_a_restriction_no_rule_of_its_concept_yields_has_no_warrant() -> None:
    projected = _wrap(_interpretation(BASE, _held("t.c", Bank.CAPABILITY, Z)))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    assert not result.of_object(DERIVED)


def test_a_bound_taken_from_a_fact_matches_the_rule_whatever_its_value() -> None:
    theory = fixture_object_theory()
    bounded = RestrictionProvenance(
        "fixture.quantified",
        Bank.CAPABILITY,
        Restriction("depth_bound", "fixture-magnitude", "POS", hi=2),
        ("rq",),
    )
    result = preserve(
        _wrap(_interpretation(BASE, bounded)),
        _objects(_edge("quantized_from")),
        GEOMETRY,
        theory,
    )
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(
        Bank.CAPABILITY, bounded.restriction
    )


def test_a_static_bound_must_equal_the_rules_own() -> None:
    theory = _theory(
        _concept(
            "t.b",
            "supports",
            {
                "bank": "EFFICIENCY",
                "kind": "depth_bound",
                "target": "fixture-magnitude",
                "sign": "POS",
                "hi": 1,
                "travels_across": ["quantized_from"],
            },
        )
    )
    same = Restriction("depth_bound", "fixture-magnitude", "POS", hi=1)
    other = Restriction("depth_bound", "fixture-magnitude", "POS", hi=2)
    objects = _objects(_edge("quantized_from"))
    crossed = preserve(
        _wrap(_interpretation(BASE, _held("t.b", Bank.EFFICIENCY, same))),
        objects,
        GEOMETRY,
        theory,
    )
    assert _cell_of(crossed, DERIVED, Bank.EFFICIENCY) is not None
    stopped = preserve(
        _wrap(_interpretation(BASE, _held("t.b", Bank.EFFICIENCY, other))),
        objects,
        GEOMETRY,
        theory,
    )
    assert not stopped.of_object(DERIVED)


# --- open is not ZERO and is not the base's position --------------------------------------------------------------


def test_an_unwarranted_derived_cell_is_open_distinct_from_neutral_and_from_the_bases_position() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    open_cell = cell.start(GEOMETRY[Bank.DOMAIN])
    neutral = cell.intersect(open_cell, region(GEOMETRY[Bank.DOMAIN], Restriction(NEUTRALITY)))
    base_cell = _cell_of(result, BASE, Bank.DOMAIN)
    # the derived object holds no DOMAIN cell: it is open, as `cell.start` opens it
    assert _cell_of(result, DERIVED, Bank.DOMAIN) is None
    assert open_cell != neutral
    assert open_cell != base_cell
    assert neutral != base_cell
    assert cell.entails(neutral, open_cell) and not cell.entails(open_cell, neutral)
    assert cell.entails(base_cell, open_cell) and not cell.entails(open_cell, base_cell)


def test_an_unwarranted_transfer_leaves_the_derived_objects_own_cell_untouched() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.DOMAIN, Z))
    projected = _wrap(_interpretation(BASE, *BASE_HELD), own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    (derived,) = result.of_object(DERIVED)
    # DOMAIN does not cross quantized_from: the derived DOMAIN cell is exactly its own, not narrowed by the base's
    assert derived.position(Bank.DOMAIN) == own.position(Bank.DOMAIN)
    assert _cell_of(result, DERIVED, Bank.DOMAIN) == _region_cell(Bank.DOMAIN, Z)
    # CAPABILITY did cross, opened from the bank's start
    assert derived.position(Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)


def test_the_joint_holds_the_opening_for_a_bank_a_survivor_did_not_restrict() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    result = preserve(projected, _objects(_edge("quantized_from")), GEOMETRY, THEORY)
    joint = result.joint(DERIVED)
    assert joint is not None
    assert joint.banks == (Bank.CAPABILITY,)
    assert joint.rows == ((_region_cell(Bank.CAPABILITY, X),),)


# --- a warranted transfer narrows what the derived object already holds -------------------------------------------


def test_a_warranted_transfer_intersects_with_the_derived_objects_own_cell() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.CAPABILITY, Z))
    projected = _wrap(_interpretation(BASE, *BASE_HELD), own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    (derived,) = result.of_object(DERIVED)
    narrowed = derived.position(Bank.CAPABILITY)
    assert narrowed is not None
    assert cell.entails(narrowed, region(GEOMETRY[Bank.CAPABILITY], X))
    assert cell.entails(narrowed, region(GEOMETRY[Bank.CAPABILITY], Z))
    own_cap = own.position(Bank.CAPABILITY)
    assert own_cap is not None
    assert narrowed == cell.intersect(own_cap, region(GEOMETRY[Bank.CAPABILITY], X))
    assert [h.concept for h in derived.restrictions] == ["t.own", "t.c"]
    assert derived.concepts == own.concepts


def test_a_restriction_the_derived_object_already_holds_is_listed_once() -> None:
    own = _interpretation(DERIVED, _held("t.c", Bank.CAPABILITY, X))
    projected = _wrap(_interpretation(BASE, *BASE_HELD), own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    (derived,) = result.of_object(DERIVED)
    assert derived.restrictions == own.restrictions


# --- an empty derived cell drops the interpretation ---------------------------------------------------------------


def test_a_warranted_transfer_that_contradicts_the_derived_objects_own_cell_drops_the_interpretation() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.CAPABILITY, NOT_X))
    projected = _wrap(_interpretation(BASE, *BASE_HELD), own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    assert not result.of_object(DERIVED)
    assert [(d.object, d.reason, d.detail) for d in result.dropped] == [
        (DERIVED, EMPTY_CELL, Bank.CAPABILITY.value)
    ]
    assert result.unplaced == ("rd",)
    assert result.configuration(DERIVED, Bank.CAPABILITY) is None
    assert result.joint(DERIVED) is None
    assert result.of_object(BASE) == projected.of_object(BASE)


def test_an_unwarranted_contradiction_is_not_a_conflict() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.DOMAIN, Restriction(EXCLUSION, "fixture-membership", values=("fixture-prop-y",))))
    projected = _wrap(_interpretation(BASE, *BASE_HELD), own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    assert result.dropped == ()
    (derived,) = result.of_object(DERIVED)
    assert derived.position(Bank.DOMAIN) == own.position(Bank.DOMAIN)


def test_one_dropped_pairing_does_not_drop_the_derived_interpretation_while_another_survives() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.CAPABILITY, NOT_X))
    base_conflicting = _interpretation(BASE, _held("t.c", Bank.CAPABILITY, X))
    base_harmless = _interpretation(BASE, _held("t.c", Bank.DOMAIN, Y))
    projected = _wrap(base_conflicting, base_harmless, own)
    result = preserve(projected, _objects(_edge("quantized_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    # the DOMAIN restriction does not cross quantized_from, so the pairing with the harmless base leaves `own` as it is
    assert result.of_object(DERIVED) == (own,)
    assert len(result.dropped) == 1
    assert result.unplaced == ()


# --- across survivors: union per bank, joint kept -----------------------------------------------------------------


def test_the_derived_cell_is_the_union_across_survivors_and_the_joint_keeps_one_row_each() -> None:
    first = _interpretation(BASE, _held("t.c", Bank.CAPABILITY, X))
    second = _interpretation(BASE, _held("t.c", Bank.CAPABILITY, X), _held("t.c", Bank.DOMAIN, Y))
    projected = _wrap(first, second)
    result = preserve(projected, _objects(_edge("derived_from")), GEOMETRY, THEORY)
    survivors = result.of_object(DERIVED)
    assert len(survivors) == 2
    joint = result.joint(DERIVED)
    assert joint is not None
    assert joint.banks == (Bank.CAPABILITY, Bank.DOMAIN)
    open_domain = cell.start(GEOMETRY[Bank.DOMAIN])
    assert joint.rows == (
        (_region_cell(Bank.CAPABILITY, X), open_domain),
        (_region_cell(Bank.CAPABILITY, X), _region_cell(Bank.DOMAIN, Y)),
    )
    assert _cell_of(result, DERIVED, Bank.DOMAIN) == cell.union(
        [open_domain, _region_cell(Bank.DOMAIN, Y)]
    )
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    # the joint is per survivor: a combination no single row allows is not admitted
    assert not joint.given({Bank.DOMAIN: _region_cell(Bank.DOMAIN, Y)}).admits(
        {Bank.CAPABILITY: region(GEOMETRY[Bank.CAPABILITY], NOT_X)}
    )


def test_the_geometry_version_and_theory_version_pass_through_and_the_input_is_not_modified() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    objects = _objects(_edge("quantized_from"))
    snapshot = (projected.interpretations, projected.dropped, projected.configurations)
    first = preserve(projected, objects, GEOMETRY, THEORY)
    assert (projected.interpretations, projected.dropped, projected.configurations) == snapshot
    assert preserve(projected, objects, GEOMETRY, THEORY) == first
    assert first.object_theory_version == "t-1"
    assert first.geometry_version == "fixture-geometry-1"
    assert first.placements == ()


# --- edges: chains, seeds, ill-formed ones ------------------------------------------------------------------------


def test_a_warranted_restriction_crosses_a_chain_of_edges() -> None:
    theory = _theory(_concept("t.c", "supports", _rule("CAPABILITY", X, "derived_from")))
    projected = _wrap(_interpretation(BASE, _held("t.c", Bank.CAPABILITY, X)))
    objects = _objects(
        (("derived_from", THIRD, DERIVED), ("derived_from", DERIVED, BASE)), count=3
    )
    result = preserve(projected, objects, GEOMETRY, theory)
    for object_id in (BASE, DERIVED, THIRD):
        assert _cell_of(result, object_id, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)


def test_a_chain_stops_at_the_edge_whose_kind_is_not_warranted() -> None:
    theory = _theory(_concept("t.c", "supports", _rule("CAPABILITY", X, "derived_from")))
    projected = _wrap(_interpretation(BASE, _held("t.c", Bank.CAPABILITY, X)))
    objects = _objects(
        (("quantized_from", THIRD, DERIVED), ("derived_from", DERIVED, BASE)), count=3
    )
    result = preserve(projected, objects, GEOMETRY, theory)
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    assert not result.of_object(THIRD)


def test_a_derived_object_with_two_bases_takes_each_warranted_restriction() -> None:
    theory = _theory(
        _concept(
            "t.c",
            "supports",
            _rule("CAPABILITY", X, "merged_from"),
            _rule("DOMAIN", Y, "merged_from"),
        )
    )
    projected = _wrap(
        _interpretation(BASE, _held("t.c", Bank.CAPABILITY, X)),
        _interpretation(THIRD, _held("t.c", Bank.DOMAIN, Y)),
    )
    objects = _objects(
        (("merged_from", DERIVED, BASE), ("merged_from", DERIVED, THIRD)), count=3
    )
    result = preserve(projected, objects, GEOMETRY, theory)
    (derived,) = result.of_object(DERIVED)
    assert derived.position(Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)
    assert derived.position(Bank.DOMAIN) == _region_cell(Bank.DOMAIN, Y)


def test_an_edge_to_an_unknown_object_or_to_itself_carries_nothing() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    objects = _objects(
        (
            ("derived_from", "obj:artifact:9", BASE),
            ("derived_from", BASE, "obj:artifact:9"),
            ("derived_from", BASE, BASE),
        )
    )
    result = preserve(projected, objects, GEOMETRY, THEORY)
    assert result.interpretations == projected.interpretations


def test_a_cycle_of_edges_terminates() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    objects = _objects((("derived_from", DERIVED, BASE), ("derived_from", BASE, DERIVED)))
    result = preserve(projected, objects, GEOMETRY, THEORY)
    assert result.of_object(DERIVED)


def test_a_base_with_no_surviving_interpretation_transfers_nothing() -> None:
    own = _interpretation(DERIVED, _held("t.own", Bank.DOMAIN, Z))
    projected = _wrap(own)
    result = preserve(projected, _objects(_edge("derived_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    assert result.of_object(DERIVED) == (own,)


def test_a_derived_object_with_records_and_no_survivor_is_not_seeded() -> None:
    projected = Interpretations(
        interpretations=(_interpretation(BASE, *BASE_HELD),),
        dropped=(),
        placements=(),
        unplaced=("rd",),
        object_theory_version="t-1",
        geometry_version="fixture-geometry-1",
    )
    result = preserve(projected, _objects(_edge("derived_from"), {DERIVED: ("rd",)}), GEOMETRY, THEORY)
    assert not result.of_object(DERIVED)
    assert result.unplaced == ("rd",)


# --- over what project leaves -------------------------------------------------------------------------------------


def _relation(ident: str, subject: str, kind: str = "supports") -> Relation:
    operands = (Operand("TERM", ref=subject, text="m", role="subject"),)
    return Relation(ident, "t", kind, operands, relation_status(operands))


def test_preserve_runs_over_what_project_leaves_and_reuses_its_provenance() -> None:
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(_edge("quantized_from"), {BASE: ("rb",)})
    projected = project(reading, recognition_frame(reading), objects, GEOMETRY, THEORY)
    assert projected.configuration(BASE, Bank.DOMAIN) == _region_cell(Bank.DOMAIN, Y)
    result = preserve(projected, objects, GEOMETRY, THEORY)
    (derived,) = result.of_object(DERIVED)
    # `project` now stamps the authored rule on each contraction's provenance (the A/B resolved-rules work), and
    # `preserve` reuses it unchanged: the concept, bank, restriction and records are what project left.
    (held,) = derived.restrictions
    assert (held.concept, held.bank, held.restriction, held.records) == ("t.c", Bank.CAPABILITY, X, ("rb",))
    assert held.rule is not None and held.rule.travels_across == frozenset({"quantized_from", "derived_from"})
    assert derived.position(Bank.DOMAIN) is None
    assert result.of_object(BASE) == projected.of_object(BASE)
    assert result.geometry_version == projected.geometry_version


def test_preserve_over_a_function_gated_concept_the_projection_stage_established() -> None:
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={"rb": "c"},
        context_functions={"c": (("fixture_function_a",), "EXPLICIT")},
    )
    theory = _theory(
        {
            "id": "t.gated",
            "constitutive": [
                {"source": "function", "functions": ["fixture_function_a"]},
                {"source": "relation", "kind": "supports"},
            ],
            "restrictions": [_rule("CAPABILITY", X, "finetuned_from")],
        }
    )
    objects = _objects(_edge("finetuned_from"), {BASE: ("rb",)})
    projected = project(reading, recognition_frame(reading), objects, GEOMETRY, theory)
    assert projected.of_object(BASE)[0].concepts == ("t.gated",)
    result = preserve(projected, objects, GEOMETRY, theory)
    assert _cell_of(result, DERIVED, Bank.CAPABILITY) == _region_cell(Bank.CAPABILITY, X)


def test_the_fixture_theory_without_a_travelling_rule_default_is_no_inheritance() -> None:
    reading = CardReading(
        statements=(),
        relations=(_relation("rb", "artifact:1"),),
        residuals=(),
        reader_version="test",
        governing_context={},
        context_functions={},
    )
    objects = _objects(_edge("derived_from"), {BASE: ("rb",)})
    theory = fixture_object_theory()
    projected = project(reading, recognition_frame(reading), objects, GEOMETRY, theory)
    result = preserve(projected, objects, GEOMETRY, theory)
    assert result.interpretations == projected.interpretations
    assert result.configurations == projected.configurations
    assert result.joints == projected.joints


# --- the bank must have a geometry --------------------------------------------------------------------------------


def test_a_transferred_restriction_on_a_bank_without_a_geometry_raises() -> None:
    projected = _wrap(_interpretation(BASE, *BASE_HELD))
    missing = _geometry((Bank.DOMAIN,))
    with pytest.raises(ProjectError, match="no_bank_geometry"):
        preserve(projected, _objects(_edge("quantized_from")), missing, THEORY)


# --- the module's own discipline ----------------------------------------------------------------------------------


def test_the_module_imports_only_the_stdlib_and_the_allowed_modules() -> None:
    source = Path(transform_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    allowed = {
        "collections.abc",
        "dataclasses",
        "__future__",
        "contract",
        "cell",
        "geometry",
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


def test_the_module_does_not_rederive() -> None:
    source = Path(transform_module.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not called & {
        "satisfies",
        "project_concept",
        "restrictions_of",
        "establish_facts",
        "derive_facts",
        "holds",
        "project",
    }
