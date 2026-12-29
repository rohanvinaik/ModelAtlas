"""Tests for model_atlas.cards.objects (card-position-encode, F-B2: object construction).

Hand-written from the spec scenarios: two scores under two configurations are two objects and the pairing is not
conflated by a swap; a bare model is exactly one object; a quantization yields the derived and the base as distinct
objects joined by one construction-history edge; a base's statement attaches to the base, not the model; a withheld
lineage makes no edge. The module assigns no bank and no sign, so no test here names one.
"""

from __future__ import annotations

from dataclasses import replace

from model_atlas.cards import objects as objects_module
from model_atlas.cards.objects import DISCLOSED, ObjectSet, build_objects
from model_atlas.cards.relations import Operand, Relation, relation_status
from model_atlas.cards.semantic_read import CardReading, read_semantic_card
from model_atlas.cards.statement import UNRESOLVED_RULE, Literal, Opaque, Statement
from model_atlas.standing import Resolution, Standing, Status

MODEL_ID = "acme/Foo-7B"
KNOWN = Standing(Status.KNOWN, Resolution.RESOLVED)


def _build(card: str) -> tuple[CardReading, ObjectSet]:
    reading = read_semantic_card(card, MODEL_ID)
    return reading, build_objects(reading, MODEL_ID)


def _statement(
    ident: str,
    subject: str,
    predicate: str,
    value: str,
    *,
    condition: str = "",
    polarity: str = "positive",
    modality: str = "asserted",
    standing: Standing = KNOWN,
) -> Statement:
    body = Literal(subject, predicate, value, polarity, modality=modality, condition=condition)
    return Statement(ident, "test", body, UNRESOLVED_RULE, None, standing, "this_model")


def _reading(
    statements: tuple[Statement, ...] = (), relations: tuple[Relation, ...] = ()
) -> CardReading:
    return CardReading(statements=statements, relations=relations, residuals=(), reader_version="test")


def _lineage(ident: str, kind: str, derived: str, base: str, statement: str) -> Relation:
    operands = (
        Operand("STATEMENT", ref=statement, role="proposition"),
        Operand("TERM", ref=derived, text="this model", role="subject"),
        Operand("TERM", ref=base, text="org/Base-7B", role="parent"),
    )
    return Relation(ident, "test", kind, operands, relation_status(operands))


def _score(ident: str, statement: str, benchmark: str, value: str, configuration: str) -> Relation:
    operands = (
        Operand("STATEMENT", ref=statement, role="evaluation"),
        Operand("TERM", text=benchmark, role="benchmark"),
        Operand("TERM", text=value, role="value"),
        Operand("TERM", text=configuration, role="configuration"),
    )
    return Relation(ident, "test", "evaluated_on", operands, relation_status(operands))


def _scored(subject: str, benchmark: str, value: str, configuration: str, tag: str) -> tuple[Statement, Relation]:
    statement = _statement(f"ev:{tag}", subject, "evaluated_on", benchmark, condition=configuration)
    return statement, _score(f"sc:{tag}", statement.id, benchmark, value, configuration)


def _value_of(relation: Relation) -> str:
    return next(op.text for op in relation.operands if op.role == "value")


def _pairing(reading: CardReading, objects: ObjectSet) -> frozenset[tuple[str, str]]:
    """(configuration key, reported value) for every score relation: which score stands under which configuration."""
    keys = {item.id: item.key for item in objects.configurations}
    return frozenset(
        (keys[target], _value_of(rel))
        for rel in reading.relations
        if rel.kind == "evaluated_on"
        and any(op.role == "value" for op in rel.operands)
        and (target := objects.object_of(rel.id)) in keys
    )


# ---------------------------------------------------------------------------------------------------
# Configurations: distinct, and the pairing is not conflated
# ---------------------------------------------------------------------------------------------------


def test_two_scores_under_two_configurations_are_distinct_objects() -> None:
    card = "# Foo\n\n## Evaluation\n\n- MMLU (5-shot): 83.2%\n- GSM8K (8-shot): 71.0%\n"
    reading, objects = _build(card)
    keys = [item.key for item in objects.configurations]
    assert keys == ["5 shot", "8 shot"]
    assert len({item.id for item in objects.configurations}) == 2
    mmlu = next(s for s in reading.statements if isinstance(s.body, Literal) and s.body.value == "MMLU")
    gsm = next(s for s in reading.statements if isinstance(s.body, Literal) and s.body.value == "GSM8K")
    assert objects.object_of(mmlu.id) != objects.object_of(gsm.id)
    assert all(item.holder == objects.model.id for item in objects.configurations)


def test_swapping_which_score_stands_under_which_configuration_is_distinguishable() -> None:
    card = "# Foo\n\n## Evaluation\n\n- MMLU (5-shot): 83.2%\n- GSM8K (8-shot): 71.0%\n"
    swapped = "# Foo\n\n## Evaluation\n\n- MMLU (8-shot): 83.2%\n- GSM8K (5-shot): 71.0%\n"
    straight = _pairing(*_build(card))
    crossed = _pairing(*_build(swapped))
    assert straight == {("5 shot", "83.2"), ("8 shot", "71.0")}
    assert crossed == {("8 shot", "83.2"), ("5 shot", "71.0")}
    assert straight != crossed


def test_swap_is_distinguishable_on_built_records() -> None:
    s1, r1 = _scored(DISCLOSED, "MMLU", "83.2", "5-shot", "p")
    s2, r2 = _scored(DISCLOSED, "GSM8K", "71.0", "8-shot", "q")
    t1, u1 = _scored(DISCLOSED, "MMLU", "83.2", "8-shot", "p")
    t2, u2 = _scored(DISCLOSED, "GSM8K", "71.0", "5-shot", "q")
    a = _reading((s1, s2), (r1, r2))
    b = _reading((t1, t2), (u1, u2))
    set_a, set_b = build_objects(a, MODEL_ID), build_objects(b, MODEL_ID)
    assert set_a.object_of("sc:p") != set_a.object_of("sc:q")
    assert set_a.object_of("sc:p") == set_b.object_of("sc:q")
    assert set_a.object_of("sc:q") == set_b.object_of("sc:p")
    assert _pairing(a, set_a) != _pairing(b, set_b)


def test_two_scores_under_one_configuration_share_one_object() -> None:
    card = "# Foo\n\n## Evaluation\n\n- MMLU (5-shot): 83.2%\n- HellaSwag (5-shot): 80.0%\n"
    _, objects = _build(card)
    (config,) = objects.configurations
    assert config.key == "5 shot"
    assert config.text == "5-shot"
    assert len(config.members) == 4  # two evaluation statements and the two score relations that follow them


def test_a_lone_condition_is_no_configuration() -> None:
    lone = _statement("ev:1", DISCLOSED, "evaluated_on", "MMLU", condition="5-shot")
    objects = build_objects(_reading((lone,)), MODEL_ID)
    assert objects.configurations == ()
    assert objects.object_of("ev:1") == objects.model.id


def test_a_configuration_is_not_shared_across_holders() -> None:
    a = _statement("ev:a", DISCLOSED, "evaluated_on", "MMLU", condition="5-shot")
    b = _statement("ev:b", "artifact:1", "evaluated_on", "MMLU", condition="5-shot")
    c = _statement("ev:c", DISCLOSED, "evaluated_on", "GSM8K", condition="5-shot")
    d = _statement("ev:d", "artifact:1", "evaluated_on", "GSM8K", condition="5-shot")
    objects = build_objects(_reading((a, b, c, d)), MODEL_ID)
    assert len(objects.configurations) == 2
    assert {item.holder for item in objects.configurations} == {"obj:artifact:0", "obj:artifact:1"}
    assert objects.object_of("ev:a") == objects.object_of("ev:c") != objects.object_of("ev:b")


def test_a_requirement_stating_the_circumstance_joins_the_configuration() -> None:
    s1, r1 = _scored(DISCLOSED, "MMLU", "70.1", "24 GB VRAM", "p")
    need = _statement("req:1", DISCLOSED, "requires", "24 GB VRAM")
    elsewhere = _statement("req:2", DISCLOSED, "requires", "Python 3.11")
    objects = build_objects(_reading((s1, need, elsewhere), (r1,)), MODEL_ID)
    (config,) = objects.configurations
    assert objects.object_of("ev:p") == config.id
    assert objects.object_of("sc:p") == config.id
    assert objects.object_of("req:1") == config.id
    assert objects.object_of("req:2") == objects.model.id
    assert "req:2" not in config.members


def test_a_requirement_alone_creates_no_configuration() -> None:
    need = _statement("req:1", DISCLOSED, "requires", "24 GB VRAM")
    objects = build_objects(_reading((need,)), MODEL_ID)
    assert objects.configurations == ()


def test_condition_on_another_predicate_is_not_a_configuration() -> None:
    a = _statement("cap:1", DISCLOSED, "supports", "video", condition="when the projector is loaded")
    b = _statement("cap:2", DISCLOSED, "supports", "audio", condition="when the projector is loaded")
    objects = build_objects(_reading((a, b)), MODEL_ID)
    assert objects.configurations == ()


# ---------------------------------------------------------------------------------------------------
# The model, the base, and the construction-history edges
# ---------------------------------------------------------------------------------------------------


def test_a_bare_model_yields_exactly_one_object() -> None:
    reading, objects = _build("---\nlicense: mit\n---\n# Foo\n\nFoo is a language model.\n")
    assert len(objects.artifacts) == 1
    assert objects.model.disclosed
    assert objects.model.participant == DISCLOSED
    assert objects.model.designation == MODEL_ID
    assert objects.configurations == ()
    assert objects.transformations == ()
    assert objects.object_ids == (objects.model.id,)
    assert all(objects.object_of(s.id) == objects.model.id for s in reading.statements)
    assert objects.unattached == ()


def test_an_empty_reading_still_has_the_disclosed_model() -> None:
    objects = build_objects(_reading(), MODEL_ID)
    assert objects.object_ids == ("obj:artifact:0",)
    assert objects.attachments == ()


def test_a_quantization_yields_derived_and_base_as_distinct_objects() -> None:
    card = (
        "---\nbase_model: meta-llama/Llama-3.1-8B\nbase_model_relation: quantized\n---\n# Foo-GGUF\n\n"
        "This is a quantized version of meta-llama/Llama-3.1-8B.\n"
    )
    _, objects = _build(card)
    assert [item.participant for item in objects.artifacts] == ["artifact:0", "artifact:1"]
    derived, base = objects.artifacts
    assert derived.id != base.id
    assert derived.disclosed and not base.disclosed
    assert base.designation == "meta-llama/Llama-3.1-8B"
    (edge,) = objects.transformations
    assert (edge.kind, edge.derived, edge.base) == ("quantized_from", derived.id, base.id)
    assert len(edge.relations) == 2
    for relation in edge.relations:
        assert objects.object_of(relation) == derived.id


def test_a_merge_yields_one_edge_per_parent() -> None:
    card = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n"
    _, objects = _build(card)
    assert len(objects.artifacts) == 3
    assert {(e.kind, e.derived) for e in objects.transformations} == {("merged_from", "obj:artifact:0")}
    assert len({e.base for e in objects.transformations}) == 2


def test_a_statement_about_the_base_attaches_to_the_base_not_the_model() -> None:
    said = _statement("cap:base", "artifact:1", "supports", "video")
    own = _statement("cap:own", DISCLOSED, "supports", "audio")
    fact = _statement("lin", DISCLOSED, "quantized_from", "org/Base-7B")
    edge = _lineage("rel:lin", "quantized_from", DISCLOSED, "artifact:1", "lin")
    objects = build_objects(_reading((fact, said, own), (edge,)), MODEL_ID)
    assert objects.object_of("cap:base") == "obj:artifact:1"
    assert objects.object_of("cap:own") == "obj:artifact:0"
    assert objects.attached_to("obj:artifact:1") == ("cap:base",)
    assert [e.base for e in objects.transformations] == ["obj:artifact:1"]


def test_a_withheld_negated_or_planned_lineage_makes_no_edge_but_keeps_the_objects() -> None:
    cases = {
        "withheld": {"standing": Standing(Status.PROPOSED, Resolution.CONFLICTING)},
        "negated": {"polarity": "negative"},
        "planned": {"modality": "planned"},
    }
    for name, options in cases.items():
        fact = _statement("lin", DISCLOSED, "quantized_from", "org/Base-7B", **options)  # type: ignore[arg-type]
        edge = _lineage("rel:lin", "quantized_from", DISCLOSED, "artifact:1", "lin")
        objects = build_objects(_reading((fact,), (edge,)), MODEL_ID)
        assert objects.transformations == (), name
        assert [item.participant for item in objects.artifacts] == ["artifact:0", "artifact:1"], name


def test_an_interpolated_resolved_lineage_makes_an_edge() -> None:
    standing = Standing(Status.INTERPOLATED, Resolution.RESOLVED)
    fact = _statement("lin", DISCLOSED, "finetuned_from", "org/Base-7B", standing=standing)
    edge = _lineage("rel:lin", "finetuned_from", DISCLOSED, "artifact:1", "lin")
    objects = build_objects(_reading((fact,), (edge,)), MODEL_ID)
    assert [(e.kind, e.derived, e.base) for e in objects.transformations] == [
        ("finetuned_from", "obj:artifact:0", "obj:artifact:1")
    ]


def test_two_kinds_stated_for_one_pair_are_two_edges() -> None:
    fact = _statement("lin", DISCLOSED, "quantized_from", "org/Base-7B")
    generic = _statement("gen", DISCLOSED, "derived_from", "org/Base-7B")
    edges = (
        _lineage("rel:lin", "quantized_from", DISCLOSED, "artifact:1", "lin"),
        _lineage("rel:gen", "derived_from", DISCLOSED, "artifact:1", "gen"),
    )
    objects = build_objects(_reading((fact, generic), edges), MODEL_ID)
    assert sorted(e.kind for e in objects.transformations) == ["derived_from", "quantized_from"]


def test_a_variant_that_is_derived_has_its_own_edge() -> None:
    fact = _statement("lin", "artifact:2", "quantized_from", "model")
    edge = _lineage("rel:lin", "quantized_from", "artifact:2", DISCLOSED, "lin")
    objects = build_objects(_reading((fact,), (edge,)), MODEL_ID)
    (found,) = objects.transformations
    assert (found.derived, found.base) == ("obj:artifact:2", "obj:artifact:0")


def test_an_open_parent_reference_makes_no_edge() -> None:
    fact = _statement("lin", DISCLOSED, "derived_from", "the base model")
    operands = (
        Operand("STATEMENT", ref="lin", role="proposition"),
        Operand("TERM", ref=DISCLOSED, text="this model", role="subject"),
        Operand("REFERENCE", text="the base model", span=(0, 5), expected="parent", candidates=("artifact:1", "artifact:2"), role="parent"),
    )
    relation = Relation("rel:open", "test", "derived_from", operands, relation_status(operands))
    objects = build_objects(_reading((fact,), (relation,)), MODEL_ID)
    assert objects.transformations == ()
    assert len(objects.artifacts) == 1


# ---------------------------------------------------------------------------------------------------
# Attachment, and what is not attached
# ---------------------------------------------------------------------------------------------------


def test_every_record_is_attached_or_listed_unattached() -> None:
    card = (
        "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Foo\n\n## Evaluation\n\n"
        "- MMLU (5-shot): 83.2%\n- GSM8K (8-shot): 71.0%\n\n## Hardware requirements\n\n- 24 GB VRAM\n"
    )
    reading, objects = _build(card)
    records = [*(item.id for item in reading.statements), *(item.id for item in reading.relations)]
    attached = [item.record for item in objects.attachments]
    assert sorted(records) == sorted([*attached, *objects.unattached])
    assert len(set(records)) == len(records)
    assert set(item.object for item in objects.attachments) <= set(objects.object_ids)


def test_opaque_and_non_artifact_statements_are_unattached() -> None:
    opaque = Statement("op:1", "test", Opaque("span"), UNRESOLVED_RULE, None, KNOWN, "this_model")
    dataset = _statement("ds:1", "dataset:0", "evaluated_on", "MMLU")
    objects = build_objects(_reading((opaque, dataset)), MODEL_ID)
    assert objects.unattached == ("op:1", "ds:1")
    assert objects.attachments == ()
    assert objects.object_ids == ("obj:artifact:0",)


def test_a_relation_with_no_single_object_is_unattached() -> None:
    a = _statement("a", DISCLOSED, "supports", "video")
    b = _statement("b", "artifact:1", "supports", "video")
    operands = (Operand("STATEMENT", ref="a"), Operand("STATEMENT", ref="b"))
    both = Relation("rel:both", "test", "CONJUNCTION", operands, relation_status(operands))
    open_subject = Operand("REFERENCE", span=(0, 1), expected="subject")
    partial_operands = (open_subject, Operand("TERM", text="24 GB", role="hardware"))
    partial = Relation("rel:partial", "test", "requires", partial_operands, relation_status(partial_operands))
    objects = build_objects(_reading((a, b), (both, partial)), MODEL_ID)
    assert objects.unattached == ("rel:both", "rel:partial")


def test_a_relation_with_only_a_subject_operand_attaches_to_it() -> None:
    operands = (Operand("TERM", ref="artifact:3", text="Q4_K_M", role="subject"), Operand("TERM", text="24 GB", role="hardware"))
    relation = Relation("rel:only", "test", "requires", operands, relation_status(operands))
    objects = build_objects(_reading(relations=(relation,)), MODEL_ID)
    assert objects.object_of("rel:only") == "obj:artifact:3"


# ---------------------------------------------------------------------------------------------------
# Purity: determinism, no mutation, no bank or sign
# ---------------------------------------------------------------------------------------------------


def test_the_same_reading_gives_the_same_set() -> None:
    card = (
        "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Foo\n\n## Evaluation\n\n"
        "- MMLU (5-shot): 83.2%\n- HellaSwag (5-shot): 80.0%\n"
    )
    reading = read_semantic_card(card, MODEL_ID)
    assert build_objects(reading, MODEL_ID) == build_objects(replace(reading), MODEL_ID)
    assert build_objects(reading, MODEL_ID) == build_objects(read_semantic_card(card, MODEL_ID), MODEL_ID)


def test_the_opaque_identifier_leaves_the_structure_unchanged() -> None:
    card = "# Foo\n\n## Evaluation\n\n- MMLU (5-shot): 83.2%\n- GSM8K (8-shot): 71.0%\n"
    opaque = card.replace("MMLU", "QQQ1").replace("GSM8K", "QQQ2")
    first, second = _build(card)[1], _build(opaque)[1]
    assert [c.id for c in first.configurations] == [c.id for c in second.configurations]
    assert len(first.attachments) == len(second.attachments)


def test_an_object_set_names_no_bank_or_sign() -> None:
    fields = {
        name
        for cls in (
            objects_module.ArtifactObject,
            objects_module.ConfigurationObject,
            objects_module.Transformation,
            objects_module.Attachment,
            objects_module.ObjectSet,
        )
        for name in cls.__dataclass_fields__
    }
    assert not fields & {"bank", "sign", "position", "anchor", "cell", "polarity"}
