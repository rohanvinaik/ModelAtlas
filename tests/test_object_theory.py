"""Tests for model_atlas.cards.object_theory: the representation, loader and mechanism.

All concept content here is the module's generic fixture or a local test construction; no production
seed exists or is referenced.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import pytest

import model_atlas.cards.object_theory as ot
from model_atlas.cards.object_theory import (
    ConceptDef,
    Derivation,
    Fact,
    FactRule,
    FunctionCondition,
    ObjectTheory,
    ObjectTheoryError,
    Projection,
    Quantity,
    QuantityCondition,
    ReadingSlice,
    RelationCondition,
    RestrictionRule,
    SignCase,
    StatementCondition,
    derive_facts,
    establish_facts,
    fixture_object_theory,
    load_object_theory,
    project_concept,
    projection_travels,
    restriction_travels,
    restrictions_of,
    satisfies,
)
from model_atlas.cards import geometry as geo
from model_atlas.cards.relations import Operand, Relation
from model_atlas.cards.statement import Literal, Opaque, Rule, Statement
from model_atlas.contract import BANK_BIPOLARITY, Bank
from model_atlas.standing import Resolution, Standing, Status

_STANDING = Standing(Status.KNOWN, Resolution.RESOLVED)


def _rel(kind: str, role: str = "", *, partial: bool = False) -> Relation:
    operand = (
        Operand(kind="SOURCE", span=(0, 1), expected="x", role=role)
        if partial
        else Operand(kind="TERM", text="t", role=role)
    )
    return Relation(
        id=f"r-{kind}-{role}-{partial}",
        source_ref="b0",
        kind=kind,
        operands=(operand,),
        status="PARTIAL" if partial else "READ",
    )


def _stmt(
    predicate: str, polarity: str = "positive", modality: str = "asserted"
) -> Statement:
    body = Literal("m", predicate, "v", polarity, modality=modality)
    return Statement("s1", "b0", body, Rule("r", "1"), None, _STANDING, "this_model")


def _concept(theory: ObjectTheory, concept_id: str) -> ConceptDef:
    found = theory.concept(concept_id)
    assert found is not None
    return found


def test_fixture_concept_projects_to_the_banks_and_signs_its_rule_dictates() -> None:
    theory = fixture_object_theory()
    concept = _concept(theory, "fixture.relation_with_role")
    got = project_concept(
        concept, ReadingSlice(relations=(_rel("requires", "fixture_role"),))
    )
    assert got == ((Bank.EFFICIENCY, "NEG"), (Bank.COMPATIBILITY, "ZERO"))


def test_single_relation_concept_projects_positive() -> None:
    concept = _concept(fixture_object_theory(), "fixture.single_relation")
    assert project_concept(concept, ReadingSlice(relations=(_rel("supports"),))) == (
        (Bank.CAPABILITY, "POS"),
    )


def test_sign_rule_first_matching_case_else_default() -> None:
    concept = _concept(fixture_object_theory(), "fixture.casewise_sign")
    base = ReadingSlice(
        relations=(_rel("evaluated_on"),), statements=(_stmt("fixture_predicate"),)
    )
    assert project_concept(concept, base) == (
        (Bank.QUALITY, "POS"),
        (Bank.DOMAIN, "POS"),
    )
    limited = ReadingSlice(
        relations=(_rel("evaluated_on"), _rel("limited_by")), statements=base.statements
    )
    assert project_concept(concept, limited) == (
        (Bank.QUALITY, "NEG"),
        (Bank.DOMAIN, "POS"),
    )


def test_unsatisfied_reading_yields_no_projection() -> None:
    theory = fixture_object_theory()
    concept = _concept(theory, "fixture.relation_with_role")
    for unsatisfying in (
        ReadingSlice(),
        ReadingSlice(relations=(_rel("requires"),)),  # right kind, wrong (empty) role
        ReadingSlice(relations=(_rel("requires", "other_role"),)),
        ReadingSlice(
            relations=(_rel("supports", "fixture_role"),)
        ),  # right role, wrong kind
        ReadingSlice(
            relations=(_rel("requires", "fixture_role", partial=True),)
        ),  # not READ
    ):
        assert not satisfies(concept, unsatisfying)
        assert project_concept(concept, unsatisfying) == ()


def test_partial_relation_satisfies_only_when_status_is_relaxed() -> None:
    partial = ReadingSlice(relations=(_rel("supports", partial=True),))
    assert not satisfies(ConceptDef("c", (RelationCondition("supports"),)), partial)
    assert satisfies(
        ConceptDef("c", (RelationCondition("supports", status=""),)), partial
    )


def test_all_constitutive_conditions_are_required() -> None:
    concept = _concept(fixture_object_theory(), "fixture.casewise_sign")
    only_relation = ReadingSlice(relations=(_rel("evaluated_on"),))
    only_statement = ReadingSlice(statements=(_stmt("fixture_predicate"),))
    assert not satisfies(concept, only_relation)
    assert not satisfies(concept, only_statement)


def test_statement_condition_polarity_and_modality_defaults_and_opaque() -> None:
    positive = ConceptDef("c", (StatementCondition("p"),))
    assert satisfies(positive, ReadingSlice(statements=(_stmt("p"),)))
    assert not satisfies(
        positive, ReadingSlice(statements=(_stmt("p", polarity="negative"),))
    )
    assert not satisfies(
        positive, ReadingSlice(statements=(_stmt("p", modality="possible"),))
    )
    assert not satisfies(positive, ReadingSlice(statements=(_stmt("other"),)))
    any_form = ConceptDef("c", (StatementCondition("p", polarity="", modality=""),))
    assert satisfies(
        any_form, ReadingSlice(statements=(_stmt("p", "negative", "planned"),))
    )
    opaque = Statement(
        "s2", "b0", Opaque("ref"), Rule("r", "1"), None, _STANDING, "this_model"
    )
    assert not satisfies(positive, ReadingSlice(statements=(opaque,)))


def test_negative_statement_concept_in_fixture() -> None:
    concept = _concept(fixture_object_theory(), "fixture.denied_predicate")
    assert project_concept(
        concept, ReadingSlice(statements=(_stmt("fixture_predicate", "negative"),))
    ) == ((Bank.CAPABILITY, "NEG"),)
    assert (
        project_concept(concept, ReadingSlice(statements=(_stmt("fixture_predicate"),)))
        == ()
    )


def test_total_and_deterministic_over_inputs() -> None:
    theory = fixture_object_theory()
    slices = [
        ReadingSlice(),
        ReadingSlice(
            relations=(
                _rel("supports"),
                _rel("requires", "fixture_role"),
                _rel("limited_by"),
            )
        ),
        ReadingSlice(statements=(_stmt("fixture_predicate", "negative"), _stmt("zzz"))),
        ReadingSlice(
            relations=(_rel("evaluated_on"),), statements=(_stmt("fixture_predicate"),)
        ),
    ]
    for concept in theory.concepts:
        for reading in slices:
            first = project_concept(concept, reading)
            assert project_concept(concept, reading) == first
            assert isinstance(satisfies(concept, reading), bool)
            assert (first != ()) <= satisfies(concept, reading)
            for bank, sign in first:
                assert isinstance(bank, Bank) and sign in {"POS", "NEG", "ZERO"}


def test_a_projection_never_yields_silent() -> None:
    with pytest.raises(ObjectTheoryError, match="bad_sign"):
        Projection(Bank.DOMAIN, "SILENT")
    with pytest.raises(ObjectTheoryError, match="bad_sign"):
        SignCase((RelationCondition("supports"),), "SILENT")


def test_representation_validation() -> None:
    with pytest.raises(ObjectTheoryError, match="no_constitutive"):
        ConceptDef("c", ())
    with pytest.raises(ObjectTheoryError, match="bad_relation_kind"):
        RelationCondition("not_a_kind")
    with pytest.raises(ObjectTheoryError, match="duplicate_projection_bank"):
        ConceptDef(
            "c",
            (RelationCondition("supports"),),
            projections=(
                Projection(Bank.DOMAIN, "POS"),
                Projection(Bank.DOMAIN, "NEG"),
            ),
        )
    with pytest.raises(ObjectTheoryError, match="self_reference"):
        ConceptDef("c", (RelationCondition("supports"),), entails=("c",))
    with pytest.raises(ObjectTheoryError, match="entails_and_excludes"):
        ConceptDef(
            "c", (RelationCondition("supports"),), entails=("d",), excludes=("d",)
        )
    one = ConceptDef("a", (RelationCondition("supports"),))
    with pytest.raises(ObjectTheoryError, match="duplicate_concept"):
        ObjectTheory((one, one), "v")
    with pytest.raises(ObjectTheoryError, match="unknown_concept_reference"):
        ObjectTheory(
            (ConceptDef("a", (RelationCondition("supports"),), entails=("zz",)),), "v"
        )
    with pytest.raises(ObjectTheoryError, match="missing_version"):
        ObjectTheory((one,), "")


def test_loader_roundtrips_fixture_and_carries_version() -> None:
    theory = fixture_object_theory()
    assert theory.object_theory_version == "fixture-1"
    assert fixture_object_theory() == theory
    assert {c.id for c in theory.concepts} >= {
        "fixture.single_relation",
        "fixture.casewise_sign",
    }
    assert all(c.id.startswith("fixture.") for c in theory.concepts)
    assert theory.concept("missing") is None


def test_loader_reads_an_arbitrary_seed_into_the_representation() -> None:
    data = {
        "object_theory_version": "t-9",
        "concepts": [
            {
                "id": "x",
                "constitutive": [
                    {"source": "statement", "predicate": "p", "polarity": ""}
                ],
                "projections": [{"bank": "LINEAGE", "sign": "ZERO"}],
            }
        ],
    }
    theory = load_object_theory(data)
    assert theory.object_theory_version == "t-9"
    assert project_concept(
        theory.concepts[0], ReadingSlice(statements=(_stmt("p", "negative"),))
    ) == ((Bank.LINEAGE, "ZERO"),)


def _bad(mutate: Any) -> dict[str, Any]:
    data = copy.deepcopy(
        {
            "object_theory_version": "v",
            "concepts": [
                {
                    "id": "x",
                    "constitutive": [{"source": "relation", "kind": "supports"}],
                    "projections": [{"bank": "DOMAIN", "sign": "POS", "cases": []}],
                }
            ],
        }
    )
    mutate(data)
    return data


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda d: d.pop("object_theory_version"), "missing_version"),
        (lambda d: d.update(extra=1), "unknown_key"),
        (lambda d: d.update(concepts="nope"), "bad_concepts"),
        (lambda d: d["concepts"][0].update(id=3), "bad_id"),
        (lambda d: d["concepts"][0].update(constitutive=[]), "no_constitutive"),
        (
            lambda d: d["concepts"][0]["constitutive"][0].update(source="other"),
            "bad_condition_source",
        ),
        (
            lambda d: d["concepts"][0]["constitutive"][0].update(kind="nope"),
            "bad_relation_kind",
        ),
        (lambda d: d["concepts"][0]["constitutive"][0].update(bogus=1), "unknown_key"),
        (lambda d: d["concepts"][0]["projections"][0].update(bank="NOPE"), "bad_bank"),
        (
            lambda d: d["concepts"][0]["projections"][0].update(sign="SILENT"),
            "bad_sign",
        ),
        (lambda d: d["concepts"][0]["projections"][0].update(sign=None), "bad_sign"),
        (lambda d: d["concepts"][0].update(entails="ab"), "bad_entails"),
        (
            lambda d: d["concepts"][0].update(entails=["nope"]),
            "unknown_concept_reference",
        ),
        (
            lambda d: d["concepts"].append(copy.deepcopy(d["concepts"][0])),
            "duplicate_concept",
        ),
        (
            lambda d: d["concepts"][0]["projections"][0].update(
                cases=[{"when": [], "sign": "POS"}]
            ),
            "empty_case",
        ),
        (
            lambda d: d["concepts"][0]["constitutive"].append(
                {"source": "function", "functions": []}
            ),
            "no_functions",
        ),
        (
            lambda d: d["concepts"][0]["constitutive"].append(
                {"source": "function", "functions": "ab"}
            ),
            "bad_function",
        ),
        (
            lambda d: d["concepts"][0]["constitutive"].append(
                {"source": "function", "functions": [3]}
            ),
            "bad_function",
        ),
        (
            lambda d: d["concepts"][0]["constitutive"].append(
                {"source": "function", "kind": "x"}
            ),
            "unknown_key",
        ),
        (
            lambda d: d["concepts"][0]["projections"][0].update(travels_across="ab"),
            "bad_edge_kind",
        ),
        (
            lambda d: d["concepts"][0]["projections"][0].update(travels_across=[""]),
            "bad_edge_kind",
        ),
        (
            lambda d: d["concepts"][0]["projections"][0].update(travels_across=[1]),
            "bad_edge_kind",
        ),
    ],
)
def test_loader_rejects_malformed_seed_with_a_code(mutate: Any, code: str) -> None:
    with pytest.raises(ObjectTheoryError, match=code):
        load_object_theory(_bad(mutate))


def test_loader_rejects_non_mapping() -> None:
    with pytest.raises(ObjectTheoryError, match="bad_theory"):
        load_object_theory([])  # type: ignore[arg-type]


def test_module_is_pure_and_references_no_production_seed() -> None:
    source = Path(ot.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    allowed = {
        "__future__",
        "collections.abc",
        "dataclasses",
        "typing",
        "..contract",
        ".geometry",
        "math",
        ".relations",
        ".statement",
    }
    assert imported <= allowed
    assert "open(" not in source
    assert "object_theory_seed" not in source


def test_module_defines_no_concept_instances_outside_the_labelled_fixture() -> None:
    tree = ast.parse(Path(ot.__file__).read_text(encoding="utf-8"))
    module_level_calls = [
        n.value.func.id
        for n in tree.body
        if isinstance(n, (ast.Assign, ast.AnnAssign))
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Name)
    ]
    assert "ConceptDef" not in module_level_calls
    assert "ObjectTheory" not in module_level_calls
    # the only concept data lives in the fixture dict, whose ids are all fixture-prefixed
    ids = [c["id"] for c in ot._FIXTURE_DATA["concepts"]]
    assert ids and all(i.startswith("fixture.") for i in ids)


# --- A1': FunctionCondition, Projection.travels_across, BANK_BIPOLARITY ---------------------------------------


def test_function_condition_is_satisfied_only_under_a_matching_governing_function() -> (
    None
):
    concept = _concept(fixture_object_theory(), "fixture.function_gated")
    relations = (_rel("supports"),)
    for function in ("fixture_function_a", "fixture_function_b"):
        slice_ = ReadingSlice(
            relations=relations, governing_functions=frozenset({function})
        )
        assert satisfies(concept, slice_)
        assert project_concept(concept, slice_) == (
            (Bank.CAPABILITY, "POS"),
            (Bank.QUALITY, "ZERO"),
        )
    for governing in (
        frozenset(),
        frozenset({"other_function"}),
        frozenset({"other_function", ""}),
    ):
        slice_ = ReadingSlice(relations=relations, governing_functions=governing)
        assert not satisfies(concept, slice_)
        assert project_concept(concept, slice_) == ()
    # a matching function alone does not establish the concept: the other condition must hold too
    assert not satisfies(
        concept, ReadingSlice(governing_functions=frozenset({"fixture_function_a"}))
    )
    # any one of several supplied functions suffices
    mixed = ReadingSlice(
        relations=relations,
        governing_functions=frozenset({"other_function", "fixture_function_b"}),
    )
    assert satisfies(concept, mixed)


def test_function_condition_alone_and_validation() -> None:
    concept = ConceptDef("c", (FunctionCondition(frozenset({"f"})),))
    assert satisfies(concept, ReadingSlice(governing_functions=frozenset({"f"})))
    assert not satisfies(concept, ReadingSlice())
    with pytest.raises(ObjectTheoryError, match="no_functions"):
        FunctionCondition(frozenset())
    with pytest.raises(ObjectTheoryError, match="bad_function"):
        FunctionCondition(frozenset({""}))


def test_function_condition_can_gate_a_sign_case() -> None:
    projection = Projection(
        Bank.DOMAIN, "POS", (SignCase((FunctionCondition(frozenset({"f"})),), "NEG"),)
    )
    concept = ConceptDef(
        "c", (RelationCondition("supports"),), projections=(projection,)
    )
    plain = ReadingSlice(relations=(_rel("supports"),))
    assert project_concept(concept, plain) == ((Bank.DOMAIN, "POS"),)
    governed = ReadingSlice(
        relations=(_rel("supports"),), governing_functions=frozenset({"f"})
    )
    assert project_concept(concept, governed) == ((Bank.DOMAIN, "NEG"),)


def test_projection_travels_exactly_for_the_listed_edge_kinds() -> None:
    concept = _concept(fixture_object_theory(), "fixture.function_gated")
    capability, quality = concept.projections
    assert capability.travels_across == frozenset({"derived_from", "finetuned_from"})
    for kind in ("derived_from", "finetuned_from"):
        assert projection_travels(capability, kind)
    for kind in ("merged_from", "quantized_from", "", "unknown"):
        assert not projection_travels(capability, kind)
    assert quality.travels_across == frozenset()
    assert not any(
        projection_travels(quality, k)
        for k in ("derived_from", "finetuned_from", "merged_from", "quantized_from")
    )


def test_new_fields_default_so_existing_construction_is_unaffected() -> None:
    assert Projection(Bank.DOMAIN, "POS").travels_across == frozenset()
    assert ReadingSlice().governing_functions == frozenset()
    theory = fixture_object_theory()
    for concept_id in (
        "fixture.single_relation",
        "fixture.relation_with_role",
        "fixture.denied_predicate",
        "fixture.casewise_sign",
    ):
        concept = _concept(theory, concept_id)
        assert all(p.travels_across == frozenset() for p in concept.projections)
        assert not any(isinstance(c, FunctionCondition) for c in concept.constitutive)


def test_loader_reads_function_conditions_and_travels_across() -> None:
    theory = load_object_theory(
        {
            "object_theory_version": "t",
            "concepts": [
                {
                    "id": "x",
                    "constitutive": [{"source": "function", "functions": ["f", "g"]}],
                    "projections": [
                        {
                            "bank": "TRAINING",
                            "sign": "POS",
                            "travels_across": ["merged_from"],
                        }
                    ],
                }
            ],
        }
    )
    concept = theory.concepts[0]
    assert concept.constitutive == (FunctionCondition(frozenset({"f", "g"})),)
    assert projection_travels(concept.projections[0], "merged_from")
    assert not projection_travels(concept.projections[0], "derived_from")


def test_bank_bipolarity_maps_all_eight_banks_with_the_r55_split() -> None:
    assert set(BANK_BIPOLARITY) == set(Bank)
    assert len(BANK_BIPOLARITY) == 8
    bipolar = {
        Bank.CAPABILITY,
        Bank.QUALITY,
        Bank.EFFICIENCY,
        Bank.COMPATIBILITY,
        Bank.DOMAIN,
    }
    unipolar = {Bank.ARCHITECTURE, Bank.LINEAGE, Bank.TRAINING}
    assert {b for b, v in BANK_BIPOLARITY.items() if v is True} == bipolar
    assert {b for b, v in BANK_BIPOLARITY.items() if v is False} == unipolar


# --- OT+: facts, derivations, restrictions -------------------------------------------------------------------

_FN = frozenset({"fixture_function_a"})


def _q(prop: str, value: float, subject: str = "m", **kw: Any) -> Quantity:
    return Quantity(subject, prop, value, **kw)


def _quantified_slice(
    a: float = 2, b: float = 1, *, function: bool = True, subject: str = "m"
) -> ReadingSlice:
    return ReadingSlice(
        relations=(_rel("supports"),),
        governing_functions=_FN if function else frozenset(),
        quantities=(
            _q("fixture_quantity_a", a, subject, unit="fixture_unit", evidence=("q1",)),
            _q("fixture_quantity_b", b, subject, evidence=("q2",)),
        ),
    )


def _quantified() -> ConceptDef:
    return _concept(fixture_object_theory(), "fixture.quantified")


def test_a_fact_is_established_only_when_every_constitutive_condition_holds() -> None:
    concept = _quantified()
    facts = establish_facts(concept, _quantified_slice())
    assert facts == (
        Fact("m", "fixture.fact_a", 2, "fixture_unit", "exact", None, ("fixture.quantified", "q1")),
        Fact("m", "fixture.fact_b", 1, "", "exact", None, ("fixture.quantified", "q2")),
    )
    # the FunctionCondition fails
    assert establish_facts(concept, _quantified_slice(function=False)) == ()
    # a parsed quantity is missing
    only_a = ReadingSlice(
        governing_functions=_FN, quantities=(_q("fixture_quantity_a", 2),)
    )
    assert establish_facts(concept, only_a) == ()
    # a wrong-function slice does not establish either
    other = ReadingSlice(
        governing_functions=frozenset({"fixture_function_b"}),
        quantities=_quantified_slice().quantities,
    )
    assert establish_facts(concept, other) == ()


def test_quantity_condition_matches_property_unit_and_exactness() -> None:
    sl = ReadingSlice(quantities=(_q("p", 1, unit="u", exactness="estimate"),))
    assert holds_(QuantityCondition("p"), sl)
    assert holds_(QuantityCondition("p", "u"), sl)
    assert not holds_(QuantityCondition("p", "other"), sl)
    assert holds_(QuantityCondition("p", exactness=frozenset({"estimate", "exact"})), sl)
    assert not holds_(QuantityCondition("p", exactness=frozenset({"exact"})), sl)
    assert not holds_(QuantityCondition("q"), sl)
    assert not holds_(QuantityCondition("p"), ReadingSlice())
    with pytest.raises(ObjectTheoryError, match="missing_property"):
        QuantityCondition("")
    with pytest.raises(ObjectTheoryError, match="bad_exactness"):
        QuantityCondition("p", exactness=frozenset({"nope"}))


def holds_(condition: Any, sl: ReadingSlice) -> bool:
    return ot.holds(condition, sl)


def test_fact_rule_unit_filter_and_fact_keeps_the_quantity_unit_and_range() -> None:
    concept = ConceptDef(
        "c",
        (QuantityCondition("p"),),
        facts=(FactRule("fp", "p", "u"),),
    )
    sl = ReadingSlice(
        quantities=(
            _q("p", 1, unit="u", exactness="range", high=3),
            _q("p", 9, subject="n", unit="v"),
        )
    )
    assert establish_facts(concept, sl) == (
        Fact("m", "fp", 1, "u", "range", 3, ("c",)),
    )


def test_measure_validation() -> None:
    for cls in (Quantity, Fact):
        with pytest.raises(ObjectTheoryError, match="missing_subject"):
            cls("", "p", 1)
        with pytest.raises(ObjectTheoryError, match="missing_property"):
            cls("s", "", 1)
        with pytest.raises(ObjectTheoryError, match="bad_value"):
            cls("s", "p", float("nan"))
        with pytest.raises(ObjectTheoryError, match="bad_value"):
            cls("s", "p", True)
        with pytest.raises(ObjectTheoryError, match="bad_exactness"):
            cls("s", "p", 1, exactness="guess")
        with pytest.raises(ObjectTheoryError, match="bad_range"):
            cls("s", "p", 1, exactness="range")
        with pytest.raises(ObjectTheoryError, match="bad_range"):
            cls("s", "p", 3, exactness="range", high=1)
        with pytest.raises(ObjectTheoryError, match="bad_range"):
            cls("s", "p", 1, exactness="exact", high=2)
        assert cls("s", "p", 1, exactness="range", high=2).high == 2
        for exactness in ("exact", "estimate", "bound"):
            assert cls("s", "p", 1, exactness=exactness).exactness == exactness


def test_a_derivation_composes_two_facts_into_a_third() -> None:
    theory = fixture_object_theory()
    facts = establish_facts(_quantified(), _quantified_slice(3, 4))
    out = derive_facts(facts, theory)
    by_key = {(f.subject, f.property): f for f in out}
    derived = by_key[("m", "fixture.fact_ab")]
    assert derived.value == 12
    assert derived.unit == "fixture_unit_ab"
    assert derived.exactness == "exact"
    assert derived.evidence == ("fixture.derive_ab", "m:fixture.fact_a", "m:fixture.fact_b")
    assert len(out) == 3


def test_derivation_is_idempotent_and_order_free_at_its_fixpoint() -> None:
    theory = fixture_object_theory()
    facts = establish_facts(_quantified(), _quantified_slice(3, 4))
    once = derive_facts(facts, theory)
    assert derive_facts(once, theory) == once
    assert derive_facts(tuple(reversed(facts)), theory) == once
    assert derive_facts(once + facts, theory) == once


def _chain_theory() -> ObjectTheory:
    return ObjectTheory(
        (),
        "t",
        (
            Derivation("d2", "c", ("b", "x"), "sum"),
            Derivation("d1", "b", ("a", "x"), "product"),
        ),
    )


def test_derivations_chain_to_a_fixpoint_regardless_of_their_listed_order() -> None:
    base = (Fact("s", "a", 2), Fact("s", "x", 5))
    forward = _chain_theory()
    backward = ObjectTheory((), "t", tuple(reversed(forward.derivations)))
    out = derive_facts(base, forward)
    assert out == derive_facts(base, backward)
    values = {f.property: f.value for f in out}
    assert values == {"a": 2, "x": 5, "b": 10, "c": 15}
    assert derive_facts(out, forward) == out


def test_derivation_arithmetic_per_op_and_per_subject() -> None:
    base = (Fact("s", "a", 6), Fact("s", "b", 3), Fact("t", "a", 1))
    for op, expected in (
        ("product", 18),
        ("sum", 9),
        ("difference", 3),
        ("ratio", 2),
        ("min", 3),
        ("max", 6),
    ):
        theory = ObjectTheory((), "t", (Derivation("d", "o", ("a", "b"), op),))
        out = {(f.subject, f.property): f.value for f in derive_facts(base, theory)}
        assert out[("s", "o")] == expected
        assert ("t", "o") not in out  # subject t lacks b


def test_derivation_does_not_fire_on_ratio_by_zero_or_on_a_range_input() -> None:
    theory = ObjectTheory((), "t", (Derivation("d", "o", ("a", "b"), "ratio"),))
    assert not [f for f in derive_facts((Fact("s", "a", 1), Fact("s", "b", 0)), theory) if f.property == "o"]
    ranged = (Fact("s", "a", 1, exactness="range", high=2), Fact("s", "b", 1))
    assert not [f for f in derive_facts(ranged, theory) if f.property == "o"]


def test_derived_exactness_is_the_weakest_input_and_existing_facts_are_never_replaced() -> None:
    theory = ObjectTheory((), "t", (Derivation("d", "o", ("a", "b"), "sum"),))
    # A bound's direction is not tracked, so a bound input supplies no arithmetic (Repair A/B: only undisputed
    # exact/estimate measurements participate); the bound fact itself is kept.
    out = derive_facts(
        (Fact("s", "a", 1), Fact("s", "b", 1, exactness="bound")), theory
    )
    assert "o" not in {f.property for f in out}
    assert {f.property: f.exactness for f in out}["b"] == "bound"
    est = derive_facts(
        (Fact("s", "a", 1, exactness="estimate"), Fact("s", "b", 1)), theory
    )
    assert {f.property: f.exactness for f in est}["o"] == "estimate"
    # Every witness is kept (joint closure): the stated o=99 is never replaced, and the computed o=2 sits beside it
    # as a disagreeing witness.
    given = derive_facts(
        (Fact("s", "a", 1), Fact("s", "b", 1), Fact("s", "o", 99)), theory
    )
    assert sorted(f.value for f in given if f.property == "o") == [2, 99]
    # Two conflicting measurements are both kept (no first-wins), and a disputed input feeds no arithmetic.
    disputed = derive_facts((Fact("s", "a", 1), Fact("s", "a", 7), Fact("s", "b", 1)), theory)
    assert sorted(f.value for f in disputed if f.property == "a") == [1, 7]
    assert "o" not in {f.property for f in disputed}


def test_derivation_and_theory_validation() -> None:
    with pytest.raises(ObjectTheoryError, match="missing_id"):
        Derivation("", "o", ("a", "b"), "sum")
    with pytest.raises(ObjectTheoryError, match="missing_property"):
        Derivation("d", "", ("a", "b"), "sum")
    with pytest.raises(ObjectTheoryError, match="bad_op"):
        Derivation("d", "o", ("a", "b"), "pow")
    for inputs, op in (
        (("a",), "sum"),
        (("a", "b", "c"), "ratio"),
        (("a",), "difference"),
        (("a", "a"), "sum"),
        (("a", ""), "sum"),
    ):
        with pytest.raises(ObjectTheoryError, match="bad_inputs"):
            Derivation("d", "o", inputs, op)
    with pytest.raises(ObjectTheoryError, match="self_input"):
        Derivation("d", "a", ("a", "b"), "sum")
    d1 = Derivation("d1", "o", ("a", "b"), "sum")
    with pytest.raises(ObjectTheoryError, match="duplicate_derivation$"):
        ObjectTheory((), "t", (d1, Derivation("d1", "p", ("a", "b"), "sum")))
    with pytest.raises(ObjectTheoryError, match="duplicate_derivation_output"):
        ObjectTheory((), "t", (d1, Derivation("d2", "o", ("a", "c"), "sum")))


def test_restrictions_of_yields_a_restriction_computed_from_facts() -> None:
    theory = fixture_object_theory()
    concept = _quantified()
    result = restrictions_of(concept, _quantified_slice(3, 4), theory)
    assert [bank for bank, _ in result] == [Bank.CAPABILITY, Bank.DOMAIN]
    bound = result[0][1]
    assert isinstance(bound, geo.Restriction)
    assert bound == geo.Restriction(
        geo.DEPTH_BOUND, "fixture-magnitude", "POS", hi=12
    )
    # computed, not constant: another quantity gives another bound
    other = restrictions_of(concept, _quantified_slice(1, 2), theory)
    assert other[0][1].hi == 2
    # the static rule carries its static fields
    assert result[1][1] == geo.Restriction(
        geo.NODE_MEMBERSHIP, "fixture-membership", values=("fixture-prop-x",)
    )


def test_restrictions_compile_to_a_region_through_geometry() -> None:
    theory = fixture_object_theory()
    geometry = geo.fixture_geometry()
    pairs = restrictions_of(_quantified(), _quantified_slice(1, 2), theory)
    region = geo.region(geometry, pairs[0][1])
    assert not geo.is_empty(region)
    # hi=2 on the POS side admits the points one and two above the reference, not the reference
    assert geo.contains(region, _config("fixture-mag-p2"))
    assert geo.contains(region, _config("fixture-mag-p1"))
    assert not geo.contains(region, _config("fixture-mag-ref"))
    assert not geo.contains(region, _config("fixture-mag-n1"))
    # the membership restriction compiles too
    assert not geo.is_empty(geo.region(geometry, pairs[1][1]))


def _config(point: str) -> dict[str, geo.Position]:
    return {
        "fixture-magnitude": point,
        "fixture-path": "fixture-path-root",
        "fixture-membership": frozenset({"fixture-prop-x"}),
        "fixture-graph": geo.GraphPosition(0),
    }


def test_restrictions_without_a_theory_lack_derived_facts_so_the_computed_rule_is_absent() -> None:
    result = restrictions_of(_quantified(), _quantified_slice(3, 4))
    assert [bank for bank, _ in result] == [Bank.DOMAIN]


def test_restrictions_follow_the_satisfaction_and_when_conditions() -> None:
    theory = fixture_object_theory()
    concept = _quantified()
    assert restrictions_of(concept, _quantified_slice(function=False), theory) == ()
    no_support = ReadingSlice(
        governing_functions=_FN, quantities=_quantified_slice().quantities
    )
    # the `when` relation condition fails: only the computed rule remains
    assert [b for b, _ in restrictions_of(concept, no_support, theory)] == [Bank.CAPABILITY]


def test_computed_bound_must_be_a_whole_non_negative_non_range_number() -> None:
    theory = fixture_object_theory()
    concept = _quantified()
    assert restrictions_of(concept, _quantified_slice(1.5, 1), theory)[0][0] == Bank.DOMAIN
    assert [b for b, _ in restrictions_of(concept, _quantified_slice(-2, 1), theory)] == [
        Bank.DOMAIN
    ]
    whole = restrictions_of(concept, _quantified_slice(1.5, 2), theory)
    assert whole[0][1].hi == 3  # 1.5 * 2 = 3.0 is whole
    ranged = ReadingSlice(
        relations=(_rel("supports"),),
        governing_functions=_FN,
        quantities=(
            _q("fixture_quantity_a", 1, exactness="range", high=2),
            _q("fixture_quantity_b", 1),
        ),
    )
    assert [b for b, _ in restrictions_of(concept, ranged, theory)] == [Bank.DOMAIN]


def test_restriction_subject_selection_and_ambiguity() -> None:
    concept = ConceptDef(
        "c",
        (QuantityCondition("p"),),
        facts=(FactRule("fp", "p"),),
        restrictions=(
            RestrictionRule(
                Bank.CAPABILITY, geo.DEPTH_BOUND, "fixture-magnitude", "POS", hi_from="fp"
            ),
        ),
    )
    sl = ReadingSlice(quantities=(_q("p", 1, "s1"), _q("p", 2, "s2")))
    assert restrictions_of(concept, sl) == ()  # ambiguous across subjects
    assert restrictions_of(concept, sl, subject="s2")[0][1].hi == 2
    assert restrictions_of(concept, sl, subject="s3") == ()


def test_lo_from_and_static_bounds_combine() -> None:
    rule = RestrictionRule(
        Bank.CAPABILITY,
        geo.DEPTH_INTERVAL,
        "fixture-magnitude",
        "POS",
        hi=2,
        lo_from="fp",
    )
    concept = ConceptDef(
        "c", (QuantityCondition("p"),), facts=(FactRule("fp", "p"),), restrictions=(rule,)
    )
    out = restrictions_of(concept, ReadingSlice(quantities=(_q("p", 1),)))
    assert out == (
        (Bank.CAPABILITY, geo.Restriction(geo.DEPTH_INTERVAL, "fixture-magnitude", "POS", lo=1, hi=2)),
    )


def test_restriction_rule_validation() -> None:
    with pytest.raises(ObjectTheoryError, match="bad_bank"):
        RestrictionRule("CAPABILITY", geo.SILENCE)  # type: ignore[arg-type]
    with pytest.raises(ObjectTheoryError, match="bad_restriction_kind"):
        RestrictionRule(Bank.CAPABILITY, "wobble")
    with pytest.raises(ObjectTheoryError, match="bad_restriction_rule"):
        RestrictionRule(Bank.CAPABILITY, geo.EXACT)  # no target
    with pytest.raises(ObjectTheoryError, match="bad_restriction_rule"):
        RestrictionRule(Bank.CAPABILITY, geo.DIRECTION, "t", "sideways")
    with pytest.raises(ObjectTheoryError, match="missing_property"):
        FactRule("", "q")


def test_every_restriction_kind_is_expressible_as_a_rule() -> None:
    for kind in geo.RESTRICTION_KINDS:
        target = "" if kind in (geo.SILENCE, geo.NEUTRALITY) else "fixture-magnitude"
        rule = RestrictionRule(Bank.CAPABILITY, kind, target)
        assert rule.restriction(None, None).kind == kind


def test_project_concept_is_unchanged_by_facts_and_restrictions() -> None:
    concept = _quantified()
    assert concept.projections == ()
    assert project_concept(concept, _quantified_slice()) == ()
    legacy = _concept(fixture_object_theory(), "fixture.casewise_sign")
    sl = ReadingSlice(
        relations=(_rel("evaluated_on"),), statements=(_stmt("fixture_predicate"),)
    )
    assert project_concept(legacy, sl) == (
        (Bank.QUALITY, "POS"),
        (Bank.DOMAIN, "POS"),
    )
    assert restrictions_of(legacy, sl) == ()
    assert establish_facts(legacy, sl) == ()


def test_loader_reads_quantity_conditions_facts_restrictions_and_derivations() -> None:
    theory = fixture_object_theory()
    concept = _quantified()
    assert QuantityCondition("fixture_quantity_a") in concept.constitutive
    assert concept.facts[0] == FactRule("fixture.fact_a", "fixture_quantity_a")
    assert concept.restrictions[0].hi_from == "fixture.fact_ab"
    assert theory.derivations == (
        Derivation(
            "fixture.derive_ab",
            "fixture.fact_ab",
            ("fixture.fact_a", "fixture.fact_b"),
            "product",
            "fixture_unit_ab",
        ),
    )


@pytest.mark.parametrize(
    ("mutate", "code"),
    [
        (lambda d: d["derivations"][0].update(op="pow"), "bad_op"),
        (lambda d: d["derivations"][0].update(extra=1), "unknown_key"),
        (lambda d: d["derivations"].append(dict(d["derivations"][0])), "duplicate_derivation"),
        (lambda d: d.update(derivations="x"), "bad_derivations"),
        (lambda d: d["concepts"][-1]["facts"][0].update(extra=1), "unknown_key"),
        (lambda d: d["concepts"][-1]["facts"][0].update(property=""), "missing_property"),
        (lambda d: d["concepts"][-1]["restrictions"][0].update(bank="NOPE"), "bad_bank"),
        (lambda d: d["concepts"][-1]["restrictions"][0].update(kind="wobble"), "bad_restriction_kind"),
        (lambda d: d["concepts"][-1]["restrictions"][0].update(hi="3"), "bad_bounds"),
        (lambda d: d["concepts"][-1]["restrictions"][0].update(target=""), "bad_restriction_rule"),
        (lambda d: d["concepts"][-1]["constitutive"][1].update(exactness=["nope"]), "bad_exactness"),
        (lambda d: d["concepts"][-1]["constitutive"][1].update(property=""), "missing_property"),
    ],
)
def test_loader_rejects_malformed_fact_and_restriction_data(mutate: Any, code: str) -> None:
    data = copy.deepcopy(ot._FIXTURE_DATA)
    mutate(data)
    with pytest.raises(ObjectTheoryError, match=code):
        load_object_theory(data)


def test_the_fixture_names_no_real_bank_content() -> None:
    quantified = next(
        c for c in ot._FIXTURE_DATA["concepts"] if c["id"] == "fixture.quantified"
    )
    names = {quantified["id"]}
    names |= {f["property"] for f in quantified["facts"]}
    names |= {f["quantity"] for f in quantified["facts"]}
    names |= {d["output"] for d in ot._FIXTURE_DATA["derivations"]}
    names |= {d["id"] for d in ot._FIXTURE_DATA["derivations"]}
    assert all(n.startswith("fixture") for n in names)
    assert all(r["target"].startswith("fixture-") for r in quantified["restrictions"])


def test_restriction_travels_exactly_for_the_listed_edge_kinds() -> None:
    capability, domain = _quantified().restrictions
    assert capability.travels_across == frozenset({"quantized_from"})
    assert restriction_travels(capability, "quantized_from")
    for kind in ("derived_from", "finetuned_from", "merged_from", "", "unknown"):
        assert not restriction_travels(capability, kind)
    assert domain.travels_across == frozenset()
    assert not any(
        restriction_travels(domain, k)
        for k in ("derived_from", "finetuned_from", "merged_from", "quantized_from")
    )


def test_restriction_rule_travels_across_defaults_empty_and_changes_no_restriction() -> None:
    rule = RestrictionRule(Bank.DOMAIN, "node_membership", "fixture-membership", values=("v",))
    assert rule.travels_across == frozenset()
    travelling = RestrictionRule(
        Bank.DOMAIN,
        "node_membership",
        "fixture-membership",
        values=("v",),
        travels_across=frozenset({"derived_from"}),
    )
    assert travelling.restriction(None, None) == rule.restriction(None, None)


def test_loader_reads_and_validates_restriction_travels_across() -> None:
    data = copy.deepcopy(ot._FIXTURE_DATA)
    data["concepts"][-1]["restrictions"][1]["travels_across"] = ["merged_from"]
    theory = load_object_theory(data)
    rules = _concept(theory, "fixture.quantified").restrictions
    assert rules[1].travels_across == frozenset({"merged_from"})
    assert rules[0].travels_across == frozenset({"quantized_from"})
    data["concepts"][-1]["restrictions"][1]["travels_across"] = [""]
    with pytest.raises(ObjectTheoryError, match="bad_edge_kind"):
        load_object_theory(data)
    data["concepts"][-1]["restrictions"][1]["travels_across"] = "merged_from"
    with pytest.raises(ObjectTheoryError):
        load_object_theory(data)


def test_a_travelling_restriction_does_not_change_what_a_concept_yields() -> None:
    concept = _quantified()
    plain = copy.deepcopy(ot._FIXTURE_DATA)
    for rule in plain["concepts"][-1]["restrictions"]:
        rule.pop("travels_across", None)
    bare = _concept(load_object_theory(plain), "fixture.quantified")
    reading_slice = _quantified_slice()
    assert restrictions_of(concept, reading_slice, fixture_object_theory()) == restrictions_of(
        bare, reading_slice, load_object_theory(plain)
    )


# --- G2: point_from resolves an EXACT restriction's point from a quantity fact ---------------------------------------


def _point_concept() -> ConceptDef:
    return _concept(fixture_object_theory(), "fixture.point_resolved")


def _point_slice(value: float, subject: str = "m", **kw: Any) -> ReadingSlice:
    return ReadingSlice(quantities=(_q("fixture_quantity_c", value, subject, **kw),))


def _geometries(bipolar: bool = True) -> dict[Bank, geo.BankGeometry]:
    return {Bank.CAPABILITY: geo.fixture_geometry(bipolar=bipolar)}


@pytest.mark.parametrize(
    ("value", "point", "sign", "depth"),
    [
        (0.5, "fixture-mag-n2", -1, 2),
        (5, "fixture-mag-n1", -1, 1),
        (50, "fixture-mag-ref", 0, 0),
        (500, "fixture-mag-p1", 1, 1),
        (5000, "fixture-mag-p2", 1, 2),
    ],
)
def test_point_from_resolves_the_node_and_the_geometry_places_it_on_both_sides_of_the_reference(
    value: float, point: str, sign: int, depth: int
) -> None:
    geometry = _geometries()
    ((bank, restriction),) = restrictions_of(
        _point_concept(), _point_slice(value), geometry=geometry
    )
    assert bank is Bank.CAPABILITY
    assert restriction == geo.Restriction(geo.EXACT, "fixture-magnitude", values=(point,))
    magnitude = geometry[Bank.CAPABILITY].constituent("fixture-magnitude")
    assert isinstance(magnitude, geo.Magnitude)
    assert magnitude.position(point) == (sign, depth)
    region = geo.region(geometry[Bank.CAPABILITY], restriction)
    assert geo.contains(region, _config(point))
    assert not any(
        geo.contains(region, _config(other))
        for other in magnitude.points
        if other != point
    )


def test_point_from_abstains_when_geometry_or_the_quantity_is_missing() -> None:
    concept = _point_concept()
    assert restrictions_of(concept, _point_slice(500)) == ()
    assert restrictions_of(concept, _point_slice(500), geometry=None) == ()
    # the concept is satisfied (so the fact exists) but its bank has no geometry
    assert restrictions_of(concept, _point_slice(500), geometry={}) == ()
    # no quantity: the concept is not satisfied at all
    assert restrictions_of(concept, ReadingSlice(), geometry=_geometries()) == ()
    # a quantity of another property
    other = ReadingSlice(quantities=(_q("fixture_quantity_a", 500),))
    assert restrictions_of(concept, other, geometry=_geometries()) == ()


def test_point_from_abstains_for_a_range_fact_several_subjects_or_a_magnitude_without_boundaries() -> None:
    concept = _point_concept()
    geometry = _geometries()
    ranged = _point_slice(100, exactness="range", high=900)
    assert restrictions_of(concept, ranged, geometry=geometry) == ()
    two = ReadingSlice(
        quantities=(_q("fixture_quantity_c", 5, "m1"), _q("fixture_quantity_c", 500, "m2"))
    )
    assert restrictions_of(concept, two, geometry=geometry) == ()
    assert len(restrictions_of(concept, two, subject="m2", geometry=geometry)) == 1
    bare = geo.BankGeometry(
        "g",
        (geo.Magnitude("fixture-magnitude", ("p", "q"), "p"),),
    )
    assert restrictions_of(concept, _point_slice(5), geometry={Bank.CAPABILITY: bare}) == ()
    not_magnitude = geo.BankGeometry("g", (geo.Membership("fixture-magnitude", ("x",)),))
    assert (
        restrictions_of(concept, _point_slice(5), geometry={Bank.CAPABILITY: not_magnitude})
        == ()
    )


def test_point_from_fails_loud_when_the_seeded_geometry_lacks_the_target() -> None:
    # The target exists in neither constituent: a seed self-inconsistency, not a knowledge gap,
    # so it raises rather than abstaining silently (R62 / #2).
    concept = _point_concept()
    unknown_target = geo.BankGeometry("g", (geo.Membership("elsewhere", ("x",)),))
    with pytest.raises(ObjectTheoryError):
        restrictions_of(concept, _point_slice(5), geometry={Bank.CAPABILITY: unknown_target})


def test_point_from_restriction_survives_a_when_condition_and_is_otherwise_unaffected() -> None:
    gated = RestrictionRule(
        Bank.CAPABILITY,
        geo.EXACT,
        target="fixture-magnitude",
        point_from="p",
        when=(RelationCondition("supports"),),
    )
    concept = ConceptDef(
        "c",
        (QuantityCondition("fixture_quantity_c"),),
        facts=(FactRule("p", "fixture_quantity_c"),),
        restrictions=(gated,),
    )
    plain = _point_slice(500)
    assert restrictions_of(concept, plain, geometry=_geometries()) == ()
    with_relation = ReadingSlice(
        relations=(_rel("supports"),), quantities=plain.quantities
    )
    assert len(restrictions_of(concept, with_relation, geometry=_geometries())) == 1


def test_rules_without_point_from_are_unchanged_by_the_geometry_argument_where_it_covers_their_bank() -> None:
    theory = fixture_object_theory()
    concept = _quantified()  # restricts CAPABILITY and DOMAIN
    without = restrictions_of(concept, _quantified_slice(3, 4), theory)
    covering = {**_geometries(), Bank.DOMAIN: geo.fixture_geometry()}
    with_geometry = restrictions_of(concept, _quantified_slice(3, 4), theory, geometry=covering)
    # The values of a rule with no point_from are the geometry's no concern: identical when every bank is covered.
    assert without == with_geometry
    # A bank the geometry lacks is a placement residual, not an error: its rule yields nothing, the rest are unchanged.
    partial = restrictions_of(concept, _quantified_slice(3, 4), theory, geometry=_geometries())
    assert partial == tuple(item for item in without if item[0] is Bank.CAPABILITY)
    assert [bank for bank, _ in partial] == [Bank.CAPABILITY]


def test_point_from_rule_validation_and_default() -> None:
    assert RestrictionRule(Bank.CAPABILITY, geo.EXACT, "t", values=("v",)).point_from == ""
    for kwargs in (
        {"kind": geo.DIRECTION, "target": "t", "sign": "POS"},  # must be exact
        {"kind": geo.EXACT, "target": ""},  # needs a target
        {"kind": geo.EXACT, "target": "t", "values": ("v",)},  # no static values
    ):
        with pytest.raises(ObjectTheoryError, match="bad_restriction_rule"):
            RestrictionRule(Bank.CAPABILITY, point_from="p", **kwargs)  # type: ignore[arg-type]


def test_loader_reads_point_from() -> None:
    theory = fixture_object_theory()
    rule = _point_concept().restrictions[0]
    assert rule.point_from == "fixture.fact_c"
    data = copy.deepcopy(ot._FIXTURE_DATA)
    for concept in data["concepts"]:
        if concept["id"] == "fixture.point_resolved":
            concept["restrictions"][0]["kind"] = "direction"
            concept["restrictions"][0]["sign"] = "POS"
    with pytest.raises(ObjectTheoryError, match="bad_restriction_rule"):
        load_object_theory(data)
    assert theory.concept("fixture.point_resolved") is not None
