"""Tests for the identity / derivation / distribution reader of model_atlas.cards.derivation (topology §3, §9).

Hand-written from the topology's acceptance by perturbation: a quant binds `quantized_from` to its source and never to
the actor; a merge states each parent's layers bound to that parent (and swapping the ranges swaps the bindings); the
quantization method, the container format and the numeric format are different roles; an ambiguous "the base model"
over two parents stays an unresolved reference; a bare `base_model` and a statement about a parent attach nothing to
the disclosed model; and every statement's subject comes from `bind_subject`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from model_atlas.cards.binding import frame_of
from model_atlas.cards.derivation import (
    FAMILY,
    FORMAT_ROLES,
    OPERAND_ROLES,
    lineage_kind,
    read_derivation,
    token_role,
)
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import (
    ARTIFACT_KINDS,
    RESIDUAL_REASONS,
    Operand,
    Relation,
    Residual,
    canonical,
    from_canonical,
)
from model_atlas.cards.statement import SCOPES, Literal, Statement
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import ContextReading, read_contexts

QUANT = """---
base_model: meta-llama/Llama-3.3-70B-Instruct
base_model_relation: quantized
quantized_by: kosbu
---
# Llama-3.3-70B-Instruct-AWQ

This is an AWQ 4-bit quantized version of Llama-3.3-70B-Instruct.

Quantized by: kosbu
"""
QUANT_ID = "kosbu/Llama-3.3-70B-Instruct-AWQ"

MERGE = """# Phi-4-mini-6b-merge

This is a merged version of Phi-4-mini-instruct and Phi-4-mini-reasoning.

- Layers 0-17 from Phi-4-mini-instruct
- Layers 18-22 from Phi-4-mini-reasoning
"""
MERGE_ID = "Pinkstack/Phi-4-mini-6b-merge"


def _setup(card: str, model_id: str) -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _all(card: str, model_id: str) -> dict[str, list[Any]]:
    """Every context of the card read, the records deduplicated by id (ids are stable across contexts)."""
    structure, readings, roster = _setup(card, model_id)
    merged: dict[str, dict[str, Any]] = {"statements": {}, "relations": {}, "residuals": {}}
    for context in readings.contexts:
        found = read_derivation(context, roster=roster, observations=structure.observations)
        for key in merged:
            for item in found[key]:
                merged[key].setdefault(item.id, item)
    return {key: list(value.values()) for key, value in merged.items()}


def _literal(statement: Statement) -> Literal:
    assert isinstance(statement.body, Literal)
    return statement.body


def _triples(read: dict[str, list[Any]]) -> list[tuple[str, str, str]]:
    return [(_literal(s).subject, _literal(s).predicate, _literal(s).value) for s in read["statements"]]


def _operand(relation: Relation, role: str) -> Operand:
    (found,) = [item for item in relation.operands if item.role == role]
    return found


def _relation_of(read: dict[str, list[Any]], statement: Statement) -> Relation:
    (found,) = [r for r in read["relations"] if any(o.kind == "STATEMENT" and o.ref == statement.id for o in r.operands)]
    return found


def _roles(relation: Relation) -> dict[str, str]:
    return {o.role: o.text for o in relation.operands if o.kind == "TERM" and o.role not in {"parent", "subject"}}


def test_the_declared_vocabularies_are_consistent() -> None:
    assert set(FORMAT_ROLES.values()) <= OPERAND_ROLES
    assert {"method", "container", "numeric_format", "quant_type", "precision", "layers", "parent"} <= OPERAND_ROLES
    assert FAMILY == "derivation"


# ---------------------------------------------------------------------------------------------------
# A quantization binds to its source, never to the actor
# ---------------------------------------------------------------------------------------------------


def test_a_quant_binds_quantized_from_to_its_source_and_not_to_the_actor() -> None:
    read = _all(QUANT, QUANT_ID)
    lineage = [s for s in read["statements"] if _literal(s).predicate == "quantized_from"]
    assert lineage and {_literal(s).subject for s in lineage} == {"artifact:0"}
    assert {_literal(s).value for s in lineage} == {"meta-llama/Llama-3.3-70B-Instruct", "Llama-3.3-70B-Instruct"}
    for statement in lineage:
        assert _relation_of(read, statement).kind == "quantized_from"
        assert _operand(_relation_of(read, statement), "parent").ref == "artifact:1"
    # The actor named by `quantized_by` is a participant of its own and the operand of nothing read here.
    assert all("kosbu" not in _literal(s).value for s in read["statements"])
    assert all("kosbu" not in o.text for r in read["relations"] for o in r.operands if o.role == "parent")


def test_a_quantized_by_sentence_names_an_actor_and_reads_nothing() -> None:
    card = "# Foo-AWQ\n\nQuantized by Alice Smith.\n"
    assert _all(card, "me/Foo-AWQ") == {"statements": [], "relations": [], "residuals": []}


def test_the_quantization_sentence_names_method_and_precision_as_roles() -> None:
    read = _all(QUANT, QUANT_ID)
    announced = [s for s in read["statements"] if s.rule.id == "derivation.announcement"]
    (statement,) = announced
    assert _literal(statement).value == "Llama-3.3-70B-Instruct"
    relation = _relation_of(read, statement)
    assert _roles(relation) == {"method": "AWQ", "precision": "4-bit"}
    assert _literal(statement).polarity == "positive" and _literal(statement).modality == "asserted"


def test_a_kind_sentence_with_a_bare_this_is_the_disclosed_model_even_with_the_parent_established() -> None:
    read = _all(QUANT, QUANT_ID)
    (statement,) = [s for s in read["statements"] if s.rule.id == "derivation.announcement"]
    assert (_literal(statement).subject, statement.scope) == ("artifact:0", "this_model")
    assert statement.standing.status.value == "interpolated"  # SUPPORTED, not EXPLICIT: the sentence's grammar says so
    assert _operand(_relation_of(read, statement), "subject").ref == "artifact:0"


# ---------------------------------------------------------------------------------------------------
# Front matter
# ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("relation", "kind"),
    [
        ("quantized", "quantized_from"),
        ("merge", "merged_from"),
        ("finetune", "finetuned_from"),
        ("adapter", "finetuned_from"),
        ("source", "derived_from"),
        (None, "derived_from"),
    ],
)
def test_front_matter_base_model_relation_chooses_the_lineage_kind(relation: str | None, kind: str) -> None:
    extra = "" if relation is None else f"base_model_relation: {relation}\n"
    read = _all(f"---\nbase_model: org/Base-7B\n{extra}---\n# Child\n", "me/Child")
    assert _triples(read) == [("artifact:0", kind, "org/Base-7B")]
    assert read["statements"][0].standing.status.value == "known"
    assert _operand(_relation_of(read, read["statements"][0]), "parent").ref == "artifact:1"


def test_a_merge_of_three_front_matter_parents_is_three_lineage_statements_with_distinct_parents() -> None:
    card = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\n- Gamma-7B\nbase_model_relation: merge\n---\n# Mix\n"
    read = _all(card, "me/Mix-21B")
    assert _triples(read) == [
        ("artifact:0", "merged_from", "org/Alpha-7B"),
        ("artifact:0", "merged_from", "org/Beta-7B"),
        ("artifact:0", "merged_from", "Gamma-7B"),
    ]
    assert [_operand(_relation_of(read, s), "parent").ref for s in read["statements"]] == ["artifact:1", "artifact:2", "artifact:3"]


def test_a_bare_base_model_attaches_nothing_of_the_parent_to_the_model() -> None:
    read = _all("---\nbase_model: org/Base-7B\n---\n# Child\n\nA small model.\n", "me/Child")
    assert [predicate for _, predicate, _ in _triples(read)] == ["derived_from"]
    assert read["residuals"] == []


def test_front_matter_license_and_gating_are_distribution_properties() -> None:
    read = _all("---\nlicense: apache-2.0\nlicense_name: Apache\ngated: manual\n---\n# M\n", "me/M")
    assert _triples(read) == [
        ("artifact:0", "has_property", "apache-2.0"),
        ("artifact:0", "has_property", "Apache"),
        ("artifact:0", "has_property", "manual"),
    ]
    kinds = [_operand(_relation_of(read, s), "property").text for s in read["statements"]]
    assert kinds == ["license", "license_name", "access"]


def test_front_matter_placeholders_and_non_mappings_read_nothing() -> None:
    assert _all("---\nbase_model: TBD\nlicense: n/a\n---\n# M\n", "me/M")["statements"] == []
    assert _all("---\n- just\n- a list\n---\n# M\n", "me/M")["statements"] == []


# ---------------------------------------------------------------------------------------------------
# A merge states per-parent layer contributions, each bound to its correct parent
# ---------------------------------------------------------------------------------------------------


def _layers(read: dict[str, list[Any]]) -> dict[str, str]:
    """parent participant id -> the layers its contribution relation states."""
    return {
        _operand(r, "parent").ref: _operand(r, "layers").text
        for r in read["relations"]
        if any(o.role == "layers" for o in r.operands)
    }


def test_each_parent_of_a_merge_gets_its_own_layers() -> None:
    read = _all(MERGE, MERGE_ID)
    parents = {p.designation: p.id for p in _setup(MERGE, MERGE_ID)[2].parents()}
    assert _layers(read) == {parents["Phi-4-mini-instruct"]: "0-17", parents["Phi-4-mini-reasoning"]: "18-22"}
    for relation in read["relations"]:
        if any(o.role == "layers" for o in relation.operands):
            assert relation.kind == "merged_from"
            assert _operand(relation, "subject").ref == "artifact:0"


def test_swapping_the_layer_ranges_swaps_the_bindings_and_nothing_else() -> None:
    swapped = MERGE.replace("0-17", "X").replace("18-22", "0-17").replace("X", "18-22")
    original = _layers(_all(MERGE, MERGE_ID))
    flipped = _layers(_all(swapped, MERGE_ID))
    assert flipped == {"artifact:1": "18-22", "artifact:2": "0-17"}
    assert original == {"artifact:1": "0-17", "artifact:2": "18-22"}


@pytest.mark.parametrize(
    "line",
    [
        "Layers 18-22 are taken from Phi-4-mini-reasoning.",
        "Phi-4-mini-reasoning: layers 18-22.",
        "Phi-4-mini-reasoning (layers 18 to 22)",
        "Phi-4-mini-reasoning contributes layers 18-22.",
    ],
)
def test_the_contribution_constructions_bind_the_range_to_the_named_parent(line: str) -> None:
    card = f"# Mix\n\nThis is a merged version of Phi-4-mini-instruct and Phi-4-mini-reasoning.\n\n{line}\n"
    assert _layers(_all(card, "me/Mix")) == {"artifact:2": "18-22"}


def test_a_range_beside_a_name_the_card_never_established_is_an_unresolved_subject() -> None:
    card = "# Mix\n\nThis is a merged version of Alpha-7B and Beta-7B.\n\nLayers 3-9 from Ghost-1B.\n"
    read = _all(card, "me/Mix")
    assert _layers(read) == {}
    assert [(r.reason, r.source) for r in read["residuals"]] == [("UNRESOLVED_SUBJECT", "Ghost-1B")]


def test_a_mergekit_configuration_binds_each_slice_range_to_its_own_source() -> None:
    card = (
        "# Mix\n\n## Merge Details\n\n```yaml\nmerge_method: passthrough\nslices:\n- sources:\n"
        "  - model: org/Alpha-7B\n    layer_range: [0, 18]\n- sources:\n  - model: org/Beta-7B\n    layer_range: [18, 23]\n```\n"
    )
    read = _all(card, "me/Mix")
    assert _layers(read) == {"artifact:1": "0-18", "artifact:2": "18-23"}
    method = [s for s in read["statements"] if _literal(s).predicate == "has_property"]
    assert [_literal(s).value for s in method] == ["passthrough"]
    assert _operand(_relation_of(read, method[0]), "property").text == "merge_method"


def test_a_mergekit_model_list_without_ranges_gives_one_lineage_per_parent() -> None:
    card = "```yaml\nmerge_method: linear\nmodels:\n  - model: org/A-1B\n  - model: org/B-1B\n  - model: org/A-1B\n```\n"
    read = _all(card, "me/M")
    lineage = [s for s in read["statements"] if _literal(s).predicate == "merged_from"]
    assert [_literal(s).value for s in lineage] == ["org/A-1B", "org/B-1B"]


# ---------------------------------------------------------------------------------------------------
# Operand roles: method, container, numeric format are distinct
# ---------------------------------------------------------------------------------------------------


def test_the_closed_format_names_play_three_distinct_roles() -> None:
    assert token_role("AWQ") == "method" and token_role("gptq") == "method"
    assert token_role("GGUF") == "container" and token_role("safetensors") == "container"
    assert token_role("MXFP4") == "numeric_format" and token_role("bf16") == "numeric_format"
    assert token_role("Q4_K_M") == "quant_type" and token_role("IQ3_XS") == "quant_type"
    assert token_role("Llama-3.3-70B-Instruct-AWQ") == "" and token_role("banana") == ""


def test_a_gguf_mxfp4_quantization_names_container_and_numeric_format_apart() -> None:
    card = "# gpt-oss-120b-GGUF\n\nThis is a GGUF quantized version of openai/gpt-oss-120b in MXFP4 format.\n"
    read = _all(card, "bartowski/openai_gpt-oss-120b-GGUF-MXFP4")
    (statement,) = [s for s in read["statements"] if _literal(s).predicate == "quantized_from"]
    assert _literal(statement).value == "openai/gpt-oss-120b"
    roles = _roles(_relation_of(read, statement))
    assert roles["container"] == "GGUF" and roles["numeric_format"] == "MXFP4"
    assert "method" not in roles


def test_a_parents_own_name_is_never_read_as_a_format() -> None:
    card = "# Foo\n\nThis is a quantized version of org/Llama-AWQ-GGUF.\n"
    read = _all(card, "me/Foo")
    (statement,) = [s for s in read["statements"] if _literal(s).predicate == "quantized_from"]
    assert _roles(_relation_of(read, statement)) == {}


def test_an_unknown_name_in_a_method_slot_is_kept_as_a_method() -> None:
    card = "# Foo\n\nThis is a quantized version of org/Base-7B, quantized using ZetaQuant.\n"
    read = _all(card, "me/Foo")
    (statement,) = [s for s in read["statements"] if s.rule.id == "derivation.announcement"]
    assert _roles(_relation_of(read, statement))["method"] == "ZetaQuant"


@pytest.mark.parametrize(
    ("cue", "kind"),
    [
        ("merged version of", "merged_from"),
        ("AWQ quantized version of", "quantized_from"),
        ("fine-tuned version of", "finetuned_from"),
        ("converted version of", "derived_from"),
        ("distilled version of", "derived_from"),
    ],
)
def test_the_announcing_verb_gives_the_lineage_kind(cue: str, kind: str) -> None:
    read = _all(f"# Foo\n\nThis is a {cue} Base-7B.\n", "me/Foo")
    assert _triples(read) == [("artifact:0", kind, "Base-7B")]
    assert lineage_kind(cue) == kind


# ---------------------------------------------------------------------------------------------------
# Unresolved references and verbatim operands
# ---------------------------------------------------------------------------------------------------


def test_the_base_model_over_two_parents_is_an_unresolved_reference_with_both_candidates() -> None:
    card = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\nThis model was quantized from the base model.\n"
    read = _all(card, "me/Mix")
    quant = [r for r in read["relations"] if r.kind == "quantized_from"]
    assert [r.status for r in quant] == ["PARTIAL"]
    reference = _operand(quant[0], "parent")
    assert reference.kind == "REFERENCE" and reference.candidates == ("artifact:1", "artifact:2")
    (residual,) = read["residuals"]
    assert (residual.reason, residual.candidates, residual.source) == ("UNRESOLVED_REFERENCE", ("artifact:1", "artifact:2"), "the base model")
    assert residual.relation == quant[0].id and residual.family == FAMILY
    assert not [s for s in read["statements"] if _literal(s).predicate == "quantized_from"]


def test_the_base_model_over_one_parent_binds_it() -> None:
    card = "---\nbase_model: org/Alpha-7B\n---\n# Q\n\nThis model was quantized from the base model.\n"
    read = _all(card, "me/Q")
    (statement,) = [s for s in read["statements"] if s.rule.id == "derivation.announcement"]
    assert _operand(_relation_of(read, statement), "parent").ref == "artifact:1"
    assert read["residuals"] == []


def test_an_unfamiliar_parent_is_preserved_verbatim_and_not_resolved() -> None:
    read = _all("# Foo\n\nThis is a fine-tuned version of the Cool thing on custom data.\n", "me/Foo")
    (statement,) = read["statements"]
    assert (_literal(statement).predicate, _literal(statement).value) == ("finetuned_from", "the Cool thing")
    assert statement.standing.resolution.value == "partial"
    assert _operand(_relation_of(read, statement), "parent").ref == ""
    assert read["residuals"] == []


def test_a_cue_with_no_operand_is_an_unresolved_attachment_residual() -> None:
    read = _all("# Foo\n\nThis is a merged version of\n", "me/Foo")
    assert read["statements"] == []
    assert [r.reason for r in read["residuals"]] == ["UNRESOLVED_ATTACHMENT"]


# ---------------------------------------------------------------------------------------------------
# No inheritance, and subjects are bound
# ---------------------------------------------------------------------------------------------------


def test_a_statement_about_the_base_model_is_bound_to_the_base_and_the_model_gets_none() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Child\n\nThe base model has 70B parameters.\n"
    read = _all(card, "me/Child")
    sized = [s for s in read["statements"] if _literal(s).predicate == "has_property"]
    assert [(_literal(s).subject, s.scope, _literal(s).value) for s in sized] == [("artifact:1", "base", "70B")]
    assert not [s for s in sized if _literal(s).subject == "artifact:0"]


def test_every_statement_subject_is_a_roster_participant_and_every_scope_is_derived() -> None:
    structure, readings, roster = _setup(MERGE, MERGE_ID)
    read = _all(MERGE, MERGE_ID)
    ids = {p.id for p in roster.participants}
    assert read["statements"]
    for statement in read["statements"]:
        assert _literal(statement).subject in ids and statement.scope in SCOPES
        assert _literal(statement).predicate in ARTIFACT_KINDS


def test_an_unestablished_subject_is_unresolved_not_the_disclosed_model() -> None:
    read = _all("# Foo\n\nGizmo-9 is a 3B model.\n", "me/Foo")
    assert read["statements"] == []
    assert [(r.reason, r.source) for r in read["residuals"]] == [("UNRESOLVED_SUBJECT", "Gizmo-9 is a 3B model.")]


def test_a_bare_it_over_several_artifacts_is_an_unresolved_reference() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Child\n\nIt has 7B parameters.\n"
    read = _all(card, "me/Child")
    assert [_literal(s).predicate for s in read["statements"]] == ["derived_from"]  # only the front matter's lineage
    (residual,) = read["residuals"]
    assert (residual.reason, residual.candidates) == ("UNRESOLVED_REFERENCE", ("artifact:0", "artifact:1"))


def test_a_copied_original_description_speaks_for_the_artifact_its_section_names() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Child\n\n## Original model card\n\nThis model has 70B parameters.\n"
    structure, readings, roster = _setup(card, "me/Child")
    section = next(c for c in readings.contexts if c.kind == "NATIVE_SECTION" and c.introducer and c.introducer[0].block == 2)
    frame = frame_of(structure, readings, roster, section)
    assert frame is not None and frame.participant == "artifact:1"
    framed = read_derivation(section, roster=roster, observations=structure.observations, frame=frame)
    assert [(_literal(s).subject, s.scope) for s in framed["statements"]] == [("artifact:1", "base")]
    unframed = read_derivation(section, roster=roster, observations=structure.observations)
    assert [(_literal(s).subject, s.scope) for s in unframed["statements"]] == [("artifact:0", "this_model")]


# ---------------------------------------------------------------------------------------------------
# Identity
# ---------------------------------------------------------------------------------------------------


def test_a_kind_phrase_gives_is_a_verbatim_and_the_typed_properties_inside_it() -> None:
    read = _all("# GLM\n\nThis is a 30B-A3B MoE language model.\n", "zai-org/GLM")
    got = {(_literal(s).predicate, _literal(s).value) for s in read["statements"]}
    assert got == {
        ("is_a", "30B-A3B MoE language model"),
        ("has_property", "30B-A3B"),
        ("has_property", "MoE"),
    }
    kinds = {_operand(_relation_of(read, s), "property").text: _literal(s).value for s in read["statements"] if _literal(s).predicate == "has_property"}
    assert kinds == {"size": "30B-A3B", "architecture": "MoE"}


def test_a_wholly_unfamiliar_kind_phrase_is_kept_verbatim() -> None:
    read = _all("# Foo\n\nThis is a zorblax-tuned quasi-lattice model.\n", "me/Foo")
    assert [(_literal(s).predicate, _literal(s).value) for s in read["statements"]] == [("is_a", "zorblax-tuned quasi-lattice model")]


def test_a_derivation_sentence_is_not_also_an_is_a() -> None:
    read = _all("# Foo\n\nThis is a merged version of Alpha-7B.\n", "me/Foo")
    assert [_literal(s).predicate for s in read["statements"]] == ["merged_from"]


def test_parameters_in_prose_and_in_lead_in_items_are_a_size_property() -> None:
    card = "# Foo\n\n## Specifications\n\n- **Parameters:** 4B\n- **Architecture:** Transformer\n\nThe model has 7B parameters.\n"
    read = _all(card, "me/Foo")
    got = {(_operand(_relation_of(read, s), "property").text, _literal(s).value) for s in read["statements"]}
    assert got == {("size", "4B"), ("architecture", "Transformer"), ("size", "7B")}


def test_a_fragment_has_the_disclosed_model_as_subject_through_binding() -> None:
    read = _all("# Foo\n\n7B parameters.\n", "me/Foo")
    (statement,) = read["statements"]
    assert (_literal(statement).subject, _literal(statement).value, statement.standing.status.value) == ("artifact:0", "7B", "known")


# ---------------------------------------------------------------------------------------------------
# The independent dimensions
# ---------------------------------------------------------------------------------------------------


def test_negation_is_polarity_and_nothing_else() -> None:
    read = _all("# Foo\n\nThis repo is not a merge of Alpha-7B.\n", "me/Foo")
    (statement,) = read["statements"]
    body = _literal(statement)
    assert (body.predicate, body.value, body.polarity, body.modality, body.condition) == ("merged_from", "Alpha-7B", "negative", "asserted", "")


def test_a_planned_version_is_modality_and_not_polarity() -> None:
    read = _all("# Foo\n\nA GGUF version is planned.\n", "me/Foo")
    (statement,) = read["statements"]
    body = _literal(statement)
    assert (body.value, body.polarity, body.modality) == ("GGUF", "positive", "planned")
    assert _roles(_relation_of(read, statement))["container"] == "GGUF"


def test_a_governing_condition_is_kept_as_its_literal_text() -> None:
    read = _all("# Foo\n\nThe weights are released under the MIT license only when you accept the terms.\n", "me/Foo")
    (statement,) = read["statements"]
    body = _literal(statement)
    assert (body.value, body.condition) == ("MIT", "only when you accept the terms")


def test_attribution_is_read_apart_from_polarity_and_modality() -> None:
    read = _all("# Foo\n\nAccording to the maintainers, this model has 3B parameters.\n", "me/Foo")
    (statement,) = read["statements"]
    assert (_literal(statement).attribution, _literal(statement).value, _literal(statement).polarity) == ("the maintainers", "3B", "positive")


# ---------------------------------------------------------------------------------------------------
# Distribution
# ---------------------------------------------------------------------------------------------------

FILES = """# Foo-GGUF

## Download

| Filename | Quant type | File Size | Notes |
|---|---|---|---|
| [Foo-Q4_K_M.gguf](https://x) | Q4_K_M | 4.1GB | good |
| Foo-Q8_0.gguf | Q8_0 | 7.9GB | best |
"""


def _variant_properties(read: dict[str, list[Any]]) -> dict[tuple[str, str], str]:
    return {
        (_literal(s).subject, _operand(_relation_of(read, s), "property").text): _literal(s).value
        for s in read["statements"]
        if _operand(_relation_of(read, s), "property").text in {"quant_type", "file_size"}
    }


def test_a_files_table_binds_each_rows_properties_to_that_rows_variant() -> None:
    read = _all(FILES, "me/Foo-GGUF")
    roster = _setup(FILES, "me/Foo-GGUF")[2]
    q4, q8 = (roster.find(n)[0].id for n in ("Foo-Q4_K_M.gguf", "Foo-Q8_0.gguf"))
    assert _variant_properties(read) == {
        (q4, "quant_type"): "Q4_K_M",
        (q4, "file_size"): "4.1GB",
        (q8, "quant_type"): "Q8_0",
        (q8, "file_size"): "7.9GB",
    }
    files = [s for s in read["statements"] if _operand(_relation_of(read, s), "property").text == "file"]
    assert [(_literal(s).subject, _literal(s).value) for s in files] == [("artifact:0", "Foo-Q4_K_M.gguf"), ("artifact:0", "Foo-Q8_0.gguf")]
    assert [_operand(_relation_of(read, s), "variant").ref for s in files] == [q4, q8]
    assert [_roles(_relation_of(read, s))["container"] for s in files] == ["GGUF", "GGUF"]


def test_reordering_the_columns_leaves_the_variant_bindings_unchanged() -> None:
    reordered = FILES.replace("| Filename | Quant type | File Size | Notes |", "| Filename | File Size | Notes | Quant type |")
    reordered = reordered.replace("| [Foo-Q4_K_M.gguf](https://x) | Q4_K_M | 4.1GB | good |", "| [Foo-Q4_K_M.gguf](https://x) | 4.1GB | good | Q4_K_M |")
    reordered = reordered.replace("| Foo-Q8_0.gguf | Q8_0 | 7.9GB | best |", "| Foo-Q8_0.gguf | 7.9GB | best | Q8_0 |")
    assert reordered != FILES
    got = _variant_properties(_all(reordered, "me/Foo-GGUF"))
    assert got == _variant_properties(_all(FILES, "me/Foo-GGUF")) and len(got) == 4


def test_a_file_the_roster_never_established_as_a_variant_is_unresolved_not_the_models() -> None:
    # The roster names a table's files from its first column only; a file in a later column is no variant.
    card = FILES.replace("| Filename | Quant type", "| Quant type | Filename").replace(
        "| [Foo-Q4_K_M.gguf](https://x) | Q4_K_M |", "| Q4_K_M | [Foo-Q4_K_M.gguf](https://x) |"
    )
    read = _all(card, "me/Foo-GGUF")
    # Row 1's file sits in the second column, so no variant stands for it: its file is unresolved and nothing of the
    # row is attached to the model. Row 2 keeps the file in the first column and binds to its own variant.
    assert [(r.reason, r.source) for r in read["residuals"]] == [("UNRESOLVED_SUBJECT", "Foo-Q4_K_M.gguf")]
    assert {subject for subject, _ in _variant_properties(read)} == {"artifact:1"}
    assert [(_literal(s).subject, _literal(s).value) for s in read["statements"] if _literal(s).subject == "artifact:1"] == [
        ("artifact:1", "7.9GB")
    ]


def test_a_context_that_discloses_only_results_does_not_read_the_files_table() -> None:
    card = FILES.replace("## Download", "## Results")
    structure, readings, roster = _setup(card, "me/Foo-GGUF")
    section = next(c for c in readings.contexts if c.kind == "NATIVE_SECTION" and c.purpose == "EVALUATION")
    assert read_derivation(section, roster=roster, observations=structure.observations) == {
        "statements": [],
        "relations": [],
        "residuals": [],
    }


def test_license_and_format_sentences_are_distribution_properties() -> None:
    card = "# Foo\n\nThis model is released under the Apache 2.0 license. It is available in GGUF format.\n"
    read = _all(card, "me/Foo")
    got = {(_operand(_relation_of(read, s), "property").text, _literal(s).value) for s in read["statements"]}
    assert ("license", "Apache 2.0") in got and ("format", "GGUF") in got


def test_a_quantization_method_sentence_without_a_parent_is_a_method_property() -> None:
    read = _all("# Foo\n\nThis model was quantized using AWQ.\n", "me/Foo")
    (statement,) = read["statements"]
    assert (_literal(statement).value, _operand(_relation_of(read, statement), "property").text) == ("AWQ", "quantization_method")
    assert _roles(_relation_of(read, statement))["method"] == "AWQ"


def test_a_lead_in_names_the_lineage_kind_from_its_label() -> None:
    card = "# Foo\n\n- **Finetuned from model:** org/Base-7B\n- **Developed by:** Acme\n"
    read = _all(card, "me/Foo")
    assert _triples(read) == [("artifact:0", "finetuned_from", "org/Base-7B")]


# ---------------------------------------------------------------------------------------------------
# The contract: one context, the empty read, determinism, the record forms
# ---------------------------------------------------------------------------------------------------


def test_a_context_that_allows_none_of_the_three_functions_reads_nothing() -> None:
    card = "# Foo\n\n## Limitations\n\nThis is a 3B model.\n"
    structure, readings, roster = _setup(card, "me/Foo")
    context = next(c for c in readings.contexts if c.purpose == "LIMITATIONS" and c.kind == "NATIVE_SECTION")
    assert set(context.functions) == {"LIMITATIONS"}
    assert read_derivation(context, roster=roster, observations=structure.observations) == {
        "statements": [],
        "relations": [],
        "residuals": [],
    }


def test_a_context_is_read_only_within_its_own_extent() -> None:
    card = "# Foo\n\nThis is a merged version of Alpha-7B.\n\n## Other\n\nThe model has 3B parameters.\n"
    structure, readings, roster = _setup(card, "me/Foo")
    first = next(c for c in readings.contexts if c.local_span is not None and c.local_span.block == 1)
    read = read_derivation(first, roster=roster, observations=structure.observations)
    assert [_literal(s).predicate for s in read["statements"]] == ["merged_from"]
    assert all(s.id.startswith("drv:1:") for s in read["statements"])


def test_the_reading_is_deterministic_and_ids_are_stable_across_contexts() -> None:
    first, second = _all(MERGE, MERGE_ID), _all(MERGE, MERGE_ID)
    assert canonical(first["statements"]) == canonical(second["statements"])
    assert canonical(first["relations"]) == canonical(second["relations"])
    ids = [s.id for s in first["statements"]]
    assert len(ids) == len(set(ids))


def test_every_record_round_trips_through_the_canonical_form() -> None:
    read = _all(QUANT, QUANT_ID)
    ambiguous = _all(
        "---\nbase_model:\n- org/A-7B\n- org/B-7B\n---\n# Mix\n\nThis model was quantized from the base model.\n", "me/Mix"
    )
    for item in [*read["statements"], *read["relations"], *ambiguous["relations"], *ambiguous["residuals"]]:
        assert from_canonical(canonical(item)) == item
    for residual in ambiguous["residuals"]:
        assert isinstance(residual, Residual) and residual.reason in RESIDUAL_REASONS


def test_the_reader_needs_no_bank_network_or_vocabulary() -> None:
    import model_atlas.cards.derivation as module

    source = Path(module.__file__ or "").read_text(encoding="utf-8")
    for forbidden in ("import sqlite3", "from ..db", "from .claims", "requests", "urllib", "from ..vocabulary"):
        assert forbidden not in source


# ---------------------------------------------------------------------------------------------------
# The captured cards (tests/fixtures/cards), read under a title heading so their body is a context
# ---------------------------------------------------------------------------------------------------

CARDS = Path(__file__).parent / "fixtures" / "cards"


def _fixture(name: str, model_id: str) -> tuple[dict[str, list[Any]], Roster]:
    text = (CARDS / name).read_text(encoding="utf-8")
    head, _, body = text.partition("\n---\n")
    titled = f"{head}\n---\n# {model_id.rsplit('/', 1)[-1]}\n\n{body}"
    return _all(titled, model_id), _setup(titled, model_id)[2]


def test_the_phi_merge_card_binds_its_layers_and_the_rest_to_the_right_parents() -> None:
    read, roster = _fixture("phi4_mini_merge.md", MERGE_ID)
    reasoning, instruct = (roster.find(n)[0].id for n in ("Phi-4-mini-reasoning", "Phi-4-mini-instruct"))
    assert _layers(read) == {reasoning: "18-22", instruct: "others"}
    # "it has 6B parameters" follows a sentence about this model: its antecedent, not the parents.
    sized = [s for s in read["statements"] if _literal(s).predicate == "has_property" and _literal(s).value == "6B"]
    assert [(_literal(s).subject, s.standing.status.value) for s in sized] == [("artifact:0", "interpolated")]
    assert "56" not in {_literal(s).value for s in read["statements"]}


def test_the_awq_card_reads_the_quantization_with_its_roles_and_the_license() -> None:
    read, roster = _fixture("llama33_awq.md", QUANT_ID)
    (statement,) = [s for s in read["statements"] if s.rule.id == "derivation.announcement"]
    assert (_literal(statement).predicate, _literal(statement).subject) == ("quantized_from", "artifact:0")
    assert _operand(_relation_of(read, statement), "parent").ref == roster.parents()[0].id
    assert _roles(_relation_of(read, statement)) == {"method": "AWQ", "precision": "4-bit"}
    assert ("artifact:0", "has_property", "llama3.3") in _triples(read)


def test_the_unsloth_card_reads_the_lead_in_finetune_and_license() -> None:
    read, _ = _fixture("qwen3_embedding_unsloth.md", "itsbohara/qwen3_embedding_4b_q8_0")
    assert ("artifact:0", "finetuned_from", "Qwen/Qwen3-Embedding-4B") in _triples(read)
    assert ("artifact:0", "has_property", "apache-2.0") in _triples(read)
    assert not [t for t in _triples(read) if "itsbohara" in t[2]]


def test_the_plural_quantizations_sentence_binds_the_declared_parent() -> None:
    read, roster = _fixture("huihui_vl_gguf.md", "noctrex/Huihui-Qwen3-VL-4B-Instruct-abliterated-GGUF")
    quantized = [s for s in read["statements"] if _literal(s).predicate == "quantized_from"]
    assert [(_literal(s).subject, _literal(s).value) for s in quantized] == [("artifact:0", "Huihui-Qwen3-VL-4B-Instruct-abliterated")]
    assert _operand(_relation_of(read, quantized[0]), "parent").ref == roster.parents()[0].id


def test_the_mxfp4_card_reads_the_new_format_and_its_kind() -> None:
    read, _ = _fixture("gpt_oss_mxfp4.md", "bartowski/openai_gpt-oss-120b-GGUF-MXFP4")
    formats = [s for s in read["statements"] if _literal(s).predicate == "has_property" and _literal(s).value == "MXFP4"]
    assert [_roles(_relation_of(read, s))["numeric_format"] for s in formats] == ["MXFP4"]
    assert ("artifact:0", "is_a", "single static quant") in _triples(read)


def test_a_pronoun_follows_the_subject_of_the_previous_sentence_and_not_past_the_paragraph() -> None:
    card = (
        "---\nbase_model: org/Base-7B\n---\n# Child\n\nThe base model is a 7B model. It has 70B parameters.\n\n"
        "It has 3B parameters.\n"
    )
    read = _all(card, "me/Child")
    sizes = [(_literal(s).subject, s.scope, _literal(s).value) for s in read["statements"] if _literal(s).value.endswith("B parameters") or _literal(s).value in {"70B", "3B"}]
    assert ("artifact:1", "base", "70B") in sizes  # it = the base model of the sentence before
    assert not [x for x in sizes if x[2] == "3B"]  # a new paragraph has no antecedent: it stays open
    assert [(r.reason, r.source) for r in read["residuals"]] == [("UNRESOLVED_REFERENCE", "It has 3B parameters.")]


def test_a_label_before_a_kind_sentence_is_not_its_subject() -> None:
    read = _all("# Foo\n\nModel Description: This is a 3B model.\n", "me/Foo")
    assert read["residuals"] == []
    assert ("artifact:0", "is_a", "3B model") in _triples(read)


def test_a_loosely_cased_sentence_boundary_ends_the_operand_of_a_derivation() -> None:
    read = _all("# Foo\n\nThis is a merged version of Alpha-7B. it has 6B parameters and 56 layers.\n", "me/Foo")
    assert [(_literal(s).predicate, _literal(s).value) for s in read["statements"] if _literal(s).predicate == "merged_from"] == [
        ("merged_from", "Alpha-7B")
    ]


# ---------------------------------------------------------------------------------------------------
# The attributive parameter-size phrasing: the same `derivation.size` statement as "has N parameters"
# ---------------------------------------------------------------------------------------------------


def _sizes(card: str, model_id: str = "me/Foo") -> list[tuple[str, str, str]]:
    read = _all(card, model_id)
    return [
        (_literal(s).subject, _literal(s).value, s.rule.id)
        for s in read["statements"]
        if s.rule.id == "derivation.size"
    ]


def test_an_attributive_parameter_size_is_the_same_size_statement_as_the_predicative() -> None:
    predicative = _sizes("# Foo\n\nThis model has 7 billion parameters.\n")
    assert predicative == [("artifact:0", "7 billion", "derivation.size")]
    for card, value in (
        ("# Foo\n\nA 7-billion-parameter model.\n", "7 billion"),
        ("# Foo\n\nA 7 billion parameter model.\n", "7 billion"),
        ("# Foo\n\nThis is a 7-billion-parameter model.\n", "7 billion"),
        ("# Foo\n\nThis is the 1.5B-parameter variant.\n", "1.5B"),
        ("# Foo\n\nA 350M-parameter encoder.\n", "350M"),
    ):
        assert _sizes(card) == [("artifact:0", value, "derivation.size")], card


def test_an_attributive_size_in_a_derived_card_follows_its_sentence_subject() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Child\n\nThe base model is a 70-billion-parameter model.\n"
    assert _sizes(card, "me/Child") == [("artifact:1", "70 billion", "derivation.size")]


def test_an_attributive_size_with_no_sentence_subject_is_unattached_not_defaulted() -> None:
    read = _all("# Foo\n\nWe trained a 7-billion-parameter model.\n", "me/Foo")
    assert not [s for s in read["statements"] if s.rule.id == "derivation.size"]
    assert [r.reason for r in read["residuals"]] == ["UNRESOLVED_ATTACHMENT"]


def test_a_non_model_head_noun_is_not_an_attributive_size() -> None:
    assert _sizes("# Foo\n\nA 7-billion-parameter budget.\n") == []
