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
    ObjectTheory,
    ObjectTheoryError,
    Projection,
    ReadingSlice,
    RelationCondition,
    SignCase,
    StatementCondition,
    fixture_object_theory,
    load_object_theory,
    project_concept,
    satisfies,
)
from model_atlas.cards.relations import Operand, Relation
from model_atlas.cards.statement import Literal, Opaque, Rule, Statement
from model_atlas.contract import Bank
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


def _stmt(predicate: str, polarity: str = "positive", modality: str = "asserted") -> Statement:
    body = Literal("m", predicate, "v", polarity, modality=modality)
    return Statement("s1", "b0", body, Rule("r", "1"), None, _STANDING, "this_model")


def _concept(theory: ObjectTheory, concept_id: str) -> ConceptDef:
    found = theory.concept(concept_id)
    assert found is not None
    return found


def test_fixture_concept_projects_to_the_banks_and_signs_its_rule_dictates() -> None:
    theory = fixture_object_theory()
    concept = _concept(theory, "fixture.relation_with_role")
    got = project_concept(concept, ReadingSlice(relations=(_rel("requires", "fixture_role"),)))
    assert got == ((Bank.EFFICIENCY, "NEG"), (Bank.COMPATIBILITY, "ZERO"))


def test_single_relation_concept_projects_positive() -> None:
    concept = _concept(fixture_object_theory(), "fixture.single_relation")
    assert project_concept(concept, ReadingSlice(relations=(_rel("supports"),))) == ((Bank.CAPABILITY, "POS"),)


def test_sign_rule_first_matching_case_else_default() -> None:
    concept = _concept(fixture_object_theory(), "fixture.casewise_sign")
    base = ReadingSlice(relations=(_rel("evaluated_on"),), statements=(_stmt("fixture_predicate"),))
    assert project_concept(concept, base) == ((Bank.QUALITY, "POS"), (Bank.DOMAIN, "POS"))
    limited = ReadingSlice(relations=(_rel("evaluated_on"), _rel("limited_by")), statements=base.statements)
    assert project_concept(concept, limited) == ((Bank.QUALITY, "NEG"), (Bank.DOMAIN, "POS"))


def test_unsatisfied_reading_yields_no_projection() -> None:
    theory = fixture_object_theory()
    concept = _concept(theory, "fixture.relation_with_role")
    for unsatisfying in (
        ReadingSlice(),
        ReadingSlice(relations=(_rel("requires"),)),  # right kind, wrong (empty) role
        ReadingSlice(relations=(_rel("requires", "other_role"),)),
        ReadingSlice(relations=(_rel("supports", "fixture_role"),)),  # right role, wrong kind
        ReadingSlice(relations=(_rel("requires", "fixture_role", partial=True),)),  # not READ
    ):
        assert not satisfies(concept, unsatisfying)
        assert project_concept(concept, unsatisfying) == ()


def test_partial_relation_satisfies_only_when_status_is_relaxed() -> None:
    partial = ReadingSlice(relations=(_rel("supports", partial=True),))
    assert not satisfies(ConceptDef("c", (RelationCondition("supports"),)), partial)
    assert satisfies(ConceptDef("c", (RelationCondition("supports", status=""),)), partial)


def test_all_constitutive_conditions_are_required() -> None:
    concept = _concept(fixture_object_theory(), "fixture.casewise_sign")
    only_relation = ReadingSlice(relations=(_rel("evaluated_on"),))
    only_statement = ReadingSlice(statements=(_stmt("fixture_predicate"),))
    assert not satisfies(concept, only_relation)
    assert not satisfies(concept, only_statement)


def test_statement_condition_polarity_and_modality_defaults_and_opaque() -> None:
    positive = ConceptDef("c", (StatementCondition("p"),))
    assert satisfies(positive, ReadingSlice(statements=(_stmt("p"),)))
    assert not satisfies(positive, ReadingSlice(statements=(_stmt("p", polarity="negative"),)))
    assert not satisfies(positive, ReadingSlice(statements=(_stmt("p", modality="possible"),)))
    assert not satisfies(positive, ReadingSlice(statements=(_stmt("other"),)))
    any_form = ConceptDef("c", (StatementCondition("p", polarity="", modality=""),))
    assert satisfies(any_form, ReadingSlice(statements=(_stmt("p", "negative", "planned"),)))
    opaque = Statement("s2", "b0", Opaque("ref"), Rule("r", "1"), None, _STANDING, "this_model")
    assert not satisfies(positive, ReadingSlice(statements=(opaque,)))


def test_negative_statement_concept_in_fixture() -> None:
    concept = _concept(fixture_object_theory(), "fixture.denied_predicate")
    assert project_concept(concept, ReadingSlice(statements=(_stmt("fixture_predicate", "negative"),))) == (
        (Bank.CAPABILITY, "NEG"),
    )
    assert project_concept(concept, ReadingSlice(statements=(_stmt("fixture_predicate"),))) == ()


def test_total_and_deterministic_over_inputs() -> None:
    theory = fixture_object_theory()
    slices = [
        ReadingSlice(),
        ReadingSlice(relations=(_rel("supports"), _rel("requires", "fixture_role"), _rel("limited_by"))),
        ReadingSlice(statements=(_stmt("fixture_predicate", "negative"), _stmt("zzz"))),
        ReadingSlice(relations=(_rel("evaluated_on"),), statements=(_stmt("fixture_predicate"),)),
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
            projections=(Projection(Bank.DOMAIN, "POS"), Projection(Bank.DOMAIN, "NEG")),
        )
    with pytest.raises(ObjectTheoryError, match="self_reference"):
        ConceptDef("c", (RelationCondition("supports"),), entails=("c",))
    with pytest.raises(ObjectTheoryError, match="entails_and_excludes"):
        ConceptDef("c", (RelationCondition("supports"),), entails=("d",), excludes=("d",))
    one = ConceptDef("a", (RelationCondition("supports"),))
    with pytest.raises(ObjectTheoryError, match="duplicate_concept"):
        ObjectTheory((one, one), "v")
    with pytest.raises(ObjectTheoryError, match="unknown_concept_reference"):
        ObjectTheory((ConceptDef("a", (RelationCondition("supports"),), entails=("zz",)),), "v")
    with pytest.raises(ObjectTheoryError, match="missing_version"):
        ObjectTheory((one,), "")


def test_loader_roundtrips_fixture_and_carries_version() -> None:
    theory = fixture_object_theory()
    assert theory.object_theory_version == "fixture-1"
    assert fixture_object_theory() == theory
    assert {c.id for c in theory.concepts} >= {"fixture.single_relation", "fixture.casewise_sign"}
    assert all(c.id.startswith("fixture.") for c in theory.concepts)
    assert theory.concept("missing") is None


def test_loader_reads_an_arbitrary_seed_into_the_representation() -> None:
    data = {
        "object_theory_version": "t-9",
        "concepts": [
            {
                "id": "x",
                "constitutive": [{"source": "statement", "predicate": "p", "polarity": ""}],
                "projections": [{"bank": "LINEAGE", "sign": "ZERO"}],
            }
        ],
    }
    theory = load_object_theory(data)
    assert theory.object_theory_version == "t-9"
    assert project_concept(theory.concepts[0], ReadingSlice(statements=(_stmt("p", "negative"),))) == (
        (Bank.LINEAGE, "ZERO"),
    )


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
        (lambda d: d["concepts"][0]["constitutive"][0].update(source="other"), "bad_condition_source"),
        (lambda d: d["concepts"][0]["constitutive"][0].update(kind="nope"), "bad_relation_kind"),
        (lambda d: d["concepts"][0]["constitutive"][0].update(bogus=1), "unknown_key"),
        (lambda d: d["concepts"][0]["projections"][0].update(bank="NOPE"), "bad_bank"),
        (lambda d: d["concepts"][0]["projections"][0].update(sign="SILENT"), "bad_sign"),
        (lambda d: d["concepts"][0]["projections"][0].update(sign=None), "bad_sign"),
        (lambda d: d["concepts"][0].update(entails="ab"), "bad_entails"),
        (lambda d: d["concepts"][0].update(entails=["nope"]), "unknown_concept_reference"),
        (lambda d: d["concepts"].append(copy.deepcopy(d["concepts"][0])), "duplicate_concept"),
        (lambda d: d["concepts"][0]["projections"][0].update(cases=[{"when": [], "sign": "POS"}]), "empty_case"),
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
    allowed = {"__future__", "collections.abc", "dataclasses", "typing", "..contract", ".relations", ".statement"}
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
