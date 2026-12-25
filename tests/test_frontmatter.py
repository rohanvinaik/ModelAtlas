"""Tests for the front-matter reader (T-D0): the predicate table, the evidence map and the statements read."""

from __future__ import annotations

import pytest

from model_atlas.cards.frontmatter import _EVIDENCE, frontmatter_predicate, read_frontmatter
from model_atlas.cards.statement import Literal, Rule, Statement
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.standing import Resolution, Standing, Status


@pytest.mark.parametrize(
    ("key", "relation", "predicate"),
    [
        ("base_model", "quantized", "quantized_from"),
        ("base_model", "merge", "merged_from"),
        ("base_model", "", "base_model"),
        ("base_model", "adapter", "base_model"),
        ("pipeline_tag", "", "task"),
        ("library_name", "", "library"),
        ("license", "", "license"),
        ("language", "", "language"),
        ("datasets", "", "training_data"),
        ("model_type", "", "architecture"),
        ("x", "", ""),
        ("tags", "", ""),
        ("quantized_by", "", ""),
    ],
)
def test_frontmatter_predicate_table(key: str, relation: str, predicate: str) -> None:
    assert frontmatter_predicate(key, relation) == predicate


def test_evidence_map_gives_each_mapped_key_its_evidence_type() -> None:
    assert _EVIDENCE == {
        "base_model": EvidenceType.BASE_MODEL,
        "pipeline_tag": EvidenceType.PIPELINE_TAG,
        "library_name": EvidenceType.LIBRARY_NAME,
        "license": EvidenceType.LICENSE,
        "language": EvidenceType.LANGUAGE,
        "datasets": EvidenceType.DATASETS,
        "model_type": EvidenceType.MODEL_TYPE,
    }


def test_new_evidence_types_exist() -> None:
    assert EvidenceType("base_model") is EvidenceType.BASE_MODEL
    assert EvidenceType("language") is EvidenceType.LANGUAGE
    assert EvidenceType("datasets") is EvidenceType.DATASETS


def _card(front: str) -> str:
    """A card: the front matter given, then a prose body that must never yield a statement."""
    return f"---\n{front}---\n\n# Model\n\nSome prose.\n"


def _literals(statements: list[Statement]) -> list[Literal]:
    return [s.body for s in statements if isinstance(s.body, Literal)]


def test_base_model_scalar_gives_one_known_resolved_statement() -> None:
    [statement] = read_frontmatter(_card("base_model: org/m\n"))
    assert statement.body == Literal(
        subject="this_model", predicate="base_model", value="org/m", polarity="positive"
    )
    assert statement.scope == "this_model"
    assert statement.source_ref == "#/cardData/base_model"
    assert statement.span is None
    assert statement.rule == Rule("frontmatter", "1")
    assert statement.id == "fm:base_model:0"
    assert statement.standing == Standing(
        status=Status.KNOWN,
        resolution=Resolution.RESOLVED,
        warrant=(Provenance(EvidenceType.BASE_MODEL, "#/cardData/base_model", "frontmatter"),),
    )


def test_base_model_list_gives_one_statement_per_item() -> None:
    statements = read_frontmatter(_card("base_model:\n- org/a\n- org/b\n"))
    assert len(statements) == 2
    assert [lit.value for lit in _literals(statements)] == ["org/a", "org/b"]
    assert [s.id for s in statements] == ["fm:base_model:0", "fm:base_model:1"]


def test_base_model_relation_quantized_gives_quantized_from() -> None:
    [statement] = read_frontmatter(_card("base_model: org/m\nbase_model_relation: quantized\n"))
    assert _literals([statement])[0].predicate == "quantized_from"
    assert statement.standing.warrant[0].source_type is EvidenceType.BASE_MODEL


def test_base_model_relation_merge_gives_merged_from() -> None:
    [statement] = read_frontmatter(_card("base_model: org/m\nbase_model_relation: merge\n"))
    assert _literals([statement])[0].predicate == "merged_from"


def test_license_gives_a_known_license_statement() -> None:
    [statement] = read_frontmatter(_card("license: apache-2.0\n"))
    assert _literals([statement])[0].predicate == "license"
    assert _literals([statement])[0].value == "apache-2.0"
    assert statement.standing == Standing(
        status=Status.KNOWN,
        resolution=Resolution.RESOLVED,
        warrant=(Provenance(EvidenceType.LICENSE, "#/cardData/license", "frontmatter"),),
    )


def test_pipeline_tag_gives_task() -> None:
    [statement] = read_frontmatter(_card("pipeline_tag: text-generation\n"))
    assert _literals([statement])[0].predicate == "task"
    assert _literals([statement])[0].value == "text-generation"
    assert statement.standing.warrant[0].source_type is EvidenceType.PIPELINE_TAG


def test_absent_field_gives_no_statement() -> None:
    statements = read_frontmatter(_card("pipeline_tag: text-generation\n"))
    assert [lit.predicate for lit in _literals(statements)] == ["task"]


def test_card_without_front_matter_gives_no_statements() -> None:
    assert read_frontmatter("# Model\n\nNo front matter here.\n") == []


def test_tags_map_concepts_and_skip_unmapped_tags() -> None:
    statements = read_frontmatter(_card('tags: [gguf, "7b", text-generation, my-cool-model]\n'))
    assert [lit.predicate for lit in _literals(statements)] == [
        "quant_format",
        "parameter_size",
        "task",
    ]
    assert [lit.value for lit in _literals(statements)] == ["gguf", "7b", "text-generation"]
    assert [s.id for s in statements] == [
        "fm:quant_format:0",
        "fm:parameter_size:1",
        "fm:task:2",
    ]
    for statement in statements:
        assert statement.source_ref == "#/cardData/tags"
        assert statement.standing.warrant[0].source_type is EvidenceType.TAG_STRING


def test_bom_is_dropped_before_the_front_matter_is_read() -> None:
    assert read_frontmatter("\ufeff" + _card("base_model: org/m\n")) == read_frontmatter(
        _card("base_model: org/m\n")
    )


def test_crlf_card_reads_like_its_lf_form() -> None:
    lf = _card("base_model: org/m\nlicense: mit\n")
    crlf = lf.replace("\n", "\r\n")
    assert read_frontmatter(crlf) == read_frontmatter(lf)


def test_front_matter_without_a_closing_fence_gives_nothing() -> None:
    assert read_frontmatter("---\nbase_model: org/m\n") == []


def test_front_matter_must_open_on_the_first_line() -> None:
    assert read_frontmatter("intro\n---\nbase_model: org/m\n---\n") == []


def test_front_matter_that_is_not_a_mapping_gives_nothing() -> None:
    assert read_frontmatter("---\n- a\n- b\n---\n") == []


def test_empty_front_matter_gives_nothing() -> None:
    assert read_frontmatter("---\n---\n") == []


def test_yaml_scalars_stay_the_text_they_were_written_as() -> None:
    # BaseLoader reads `no` as the string "no"; YAML 1.1 typing would read it as False.
    statements = read_frontmatter(_card("language: [en, no]\n"))
    assert [lit.value for lit in _literals(statements)] == ["en", "no"]


def test_yes_and_numbers_stay_text() -> None:
    statements = read_frontmatter(_card("datasets: [yes, 2019]\n"))
    assert [lit.value for lit in _literals(statements)] == ["yes", "2019"]


def test_null_item_in_a_list_is_filtered_out() -> None:
    statements = read_frontmatter(_card("datasets: [a, null]\n"))
    assert [(lit.predicate, lit.value) for lit in _literals(statements)] == [
        ("training_data", "a")
    ]
    assert [s.id for s in statements] == ["fm:training_data:0"]


@pytest.mark.parametrize(
    "front",
    ["license: null\n", "license: ~\n", 'license: ""\n', "license:\n", "datasets: [null, '']\n"],
)
def test_null_or_empty_values_give_nothing(front: str) -> None:
    assert read_frontmatter(_card(front)) == []


def test_structured_scalar_value_is_skipped() -> None:
    assert read_frontmatter(_card("license:\n  name: custom\n")) == []


def test_structured_list_item_is_skipped_and_the_rest_kept() -> None:
    statements = read_frontmatter(_card("datasets:\n- a\n- name: b\n- c\n"))
    assert [lit.value for lit in _literals(statements)] == ["a", "c"]


def test_nested_list_item_is_skipped_and_the_rest_kept() -> None:
    statements = read_frontmatter(_card("datasets:\n- [a, b]\n- c\n"))
    assert [lit.value for lit in _literals(statements)] == ["c"]


def test_malformed_yaml_gives_nothing_and_does_not_raise() -> None:
    assert read_frontmatter(_card("base_model: [unclosed\n")) == []
    assert read_frontmatter(_card("a: 1\n  b: 2\n")) == []
