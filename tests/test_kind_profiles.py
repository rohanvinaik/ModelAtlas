"""Hand tests for the kind profiles (`kinds/profiles`) and their wiring into the card reader at ingest.

The seven families are transcribed from the v2 brief. A model's kind is read from the first entry of its config's
`architectures`. A class whose name carries no listed suffix, or that is listed as non-text, has no kind, and its card
reads exactly as it did before the profiles existed.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import model_atlas.ingest_model as im
from model_atlas.cards.read import read_card
from model_atlas.cards.statement import Literal
from model_atlas.extraction.deterministic import ModelInput
from model_atlas.ingest_model import build_model_record
from model_atlas.kinds.profiles import family_of, kind_rules
from model_atlas.kinds.rules import Censor
from model_atlas.sources.context import ModelContext
from model_atlas.standing import Resolution, Status

CAUSAL_CONFIG: dict[str, object] = {"architectures": ["LlamaForCausalLM"], "model_type": "llama"}
UNRECOGNIZED_CONFIG: dict[str, object] = {"architectures": ["BertModel"], "model_type": "bert"}
CAUSAL_CARD_CLAIMING_FILL_MASK = "---\npipeline_tag: fill-mask\n---\n\nThe 7B model is fast.\n"
PLAIN_CARD = "The 7B model is fast.\n"

# The seven families, transcribed from the brief: (architecture class, family, presumed values, censored values).
SEVEN_FAMILIES = [
    ("LlamaForCausalLM", "causal-lm", ["text-generation"], ["fill-mask"]),
    ("BertForMaskedLM", "masked-lm", ["fill-mask"], ["text-generation"]),
    ("T5ForConditionalGeneration", "seq2seq-lm", ["text-generation"], ["fill-mask"]),
    ("RobertaForSequenceClassification", "seq-classification", ["text-classification"], ["text-generation"]),
    ("BertForTokenClassification", "token-classification", ["token-classification"], []),
    ("BertForQuestionAnswering", "question-answering", ["question-answering"], []),
    (
        "ViTForImageClassification",
        "image-classification",
        ["image-classification"],
        ["text-generation", "fill-mask", "text-classification", "token-classification", "question-answering"],
    ),
]


def _ctx(config: dict[str, object] | None, card: str) -> ModelContext:
    model_input = ModelInput(model_id="acme/Plain-7B", author="acme", config=config)
    return ModelContext(model_input=model_input, card_text=card, base_model=None, last_modified=None)


@pytest.fixture
def fixed_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(im, "_utc_iso_z", lambda: "2026-01-01T00:00:00Z")


@pytest.mark.parametrize(("architecture", "family", "presumed", "censored"), SEVEN_FAMILIES)
def test_each_family_is_read_from_its_suffix_and_carries_its_transcribed_profile(
    architecture: str, family: str, presumed: list[str], censored: list[str]
) -> None:
    config: dict[str, object] = {"architectures": [architecture]}
    assert family_of(config) == family
    presumptions, censors = kind_rules(config)
    assert [p.value for p in presumptions] == presumed
    assert [c.forbidden for c in censors] == censored
    assert all(p.predicate == "task" and p.provenance == family for p in presumptions)
    assert all(c.predicate == "task" and c.provenance == family for c in censors)


@pytest.mark.parametrize(
    "config",
    [
        None,
        {},
        {"architectures": []},
        {"architectures": "LlamaForCausalLM"},
        {"architectures": [7]},
        {"architectures": ["BertModel"], "model_type": "bert"},
        {"architectures": ["MarianMTModel"]},
    ],
)
def test_a_class_with_no_listed_suffix_has_no_kind(config: dict[str, object] | None) -> None:
    assert family_of(config) is None
    assert kind_rules(config) == ((), ())


def test_only_the_first_architecture_class_names_the_kind() -> None:
    assert family_of({"architectures": ["BertModel", "LlamaForCausalLM"]}) is None
    assert family_of({"architectures": ["LlamaForCausalLM", "BertModel"]}) == "causal-lm"


def test_the_profile_rules_are_built_once_and_shared_across_cards() -> None:
    assert kind_rules(CAUSAL_CONFIG) is kind_rules(CAUSAL_CONFIG)


def test_a_causal_lm_card_claiming_fill_mask_keeps_the_statement_and_records_the_conflict() -> None:
    presumptions, censors = kind_rules(CAUSAL_CONFIG)
    reading = read_card(CAUSAL_CARD_CLAIMING_FILL_MASK, presumptions=presumptions, censors=censors)
    stated = [s for s in reading.statements if isinstance(s.body, Literal) and s.body.predicate == "task"]
    assert len(stated) == 1
    assert isinstance(stated[0].body, Literal) and stated[0].body.value == "fill-mask"
    assert stated[0].standing.status is Status.KNOWN
    assert stated[0].standing.resolution is Resolution.RESOLVED
    assert [r.detail for r in reading.residuals if r.reason == "conflict"] == ["task=fill-mask (censor: causal-lm)"]
    assert not any(s.id == "presumed:task" for s in reading.statements)


def test_a_causal_lm_card_with_no_stated_task_presumes_text_generation_as_an_interpolated_statement() -> None:
    presumptions, censors = kind_rules(CAUSAL_CONFIG)
    reading = read_card(PLAIN_CARD, presumptions=presumptions, censors=censors)
    presumed = [s for s in reading.statements if s.id == "presumed:task"]
    assert len(presumed) == 1
    assert isinstance(presumed[0].body, Literal) and presumed[0].body.value == "text-generation"
    assert presumed[0].standing.status is Status.INTERPOLATED
    assert presumed[0].standing.resolution is Resolution.RESOLVED
    assert not [r for r in reading.residuals if r.reason == "conflict"]


def test_a_presumed_value_that_a_censor_forbids_is_suppressed_and_surfaces_a_conflict() -> None:
    presumptions, _ = kind_rules(CAUSAL_CONFIG)
    censors = (Censor("task", "text-generation", "image-classification"),)
    reading = read_card(PLAIN_CARD, presumptions=presumptions, censors=censors)
    assert not any(s.id == "presumed:task" for s in reading.statements)
    assert [r.detail for r in reading.residuals if r.reason == "conflict"] == [
        "task=text-generation (censor: image-classification)"
    ]


def test_an_unrecognized_class_reads_exactly_as_the_plain_reader() -> None:
    presumptions, censors = kind_rules(UNRECOGNIZED_CONFIG)
    assert (presumptions, censors) == ((), ())
    assert read_card(CAUSAL_CARD_CLAIMING_FILL_MASK, presumptions=presumptions, censors=censors) == read_card(
        CAUSAL_CARD_CLAIMING_FILL_MASK
    )


def _capability_items(items: tuple[dict[str, Any], ...]) -> list[dict[str, Any]]:
    return [item for item in items if item["table"] == "model_positions" and item["key"]["bank"] == "CAPABILITY"]


def test_ingest_presumes_the_kind_task_into_the_capability_bank(fixed_clock: None) -> None:
    record = build_model_record(_ctx(CAUSAL_CONFIG, PLAIN_CARD))
    items = _capability_items(record.card_encode_output)
    assert len(items) == 1
    row = items[0]["row"]
    assert row["evidence"] == "card:task"
    assert row["status"] == "interpolated"
    # R61: a text-generation model lands at CAPABILITY (0, 0, text-generation).
    assert json.loads(row["path_nodes"]) == ["text-generation"]
    assert (row["path_sign"], row["path_depth"]) == (0, 0)


def test_ingest_keeps_a_stated_fill_mask_task_from_a_causal_lm_card(fixed_clock: None) -> None:
    record = build_model_record(_ctx(CAUSAL_CONFIG, CAUSAL_CARD_CLAIMING_FILL_MASK))
    items = _capability_items(record.card_encode_output)
    assert len(items) == 1
    row = items[0]["row"]
    # The stated fill-mask task is kept, not overridden by the causal-lm presumption; declared-support (a facet) is
    # among the evidence now (R61).
    assert "task" in row["evidence"].removeprefix("card:").split(",")
    assert row["status"] == "known"
    assert json.loads(row["path_nodes"]) == ["fill-mask"]


def test_ingest_with_an_unrecognized_class_writes_no_presumed_task(fixed_clock: None) -> None:
    record = build_model_record(_ctx(UNRECOGNIZED_CONFIG, PLAIN_CARD))
    assert not [item for item in record.card_encode_output if item["row"].get("evidence") == "card:task"]


def _bank_items(items: tuple[dict[str, Any], ...], bank: str) -> list[dict[str, Any]]:
    return [item for item in items if item["key"].get("bank") == bank]


def test_an_unrecognized_class_gives_the_same_card_output_as_a_model_with_no_config(fixed_clock: None) -> None:
    unrecognized = build_model_record(_ctx(UNRECOGNIZED_CONFIG, CAUSAL_CARD_CLAIMING_FILL_MASK))
    no_config = build_model_record(_ctx(None, CAUSAL_CARD_CLAIMING_FILL_MASK))
    # An unrecognized class presumes no task, so the CAPABILITY bank reads exactly as with no config. (The config
    # itself is now evidence for ARCHITECTURE, so the whole output legitimately differs there and in the snapshot.)
    assert _bank_items(unrecognized.card_encode_output, "CAPABILITY") == _bank_items(
        no_config.card_encode_output, "CAPABILITY"
    )
    assert _bank_items(unrecognized.card_encode_output, "CAPABILITY")


@pytest.mark.parametrize("architecture", ["GPT2LMHeadModel", "OpenAIGPTLMHeadModel"])
def test_a_gpt_style_lm_head_class_reads_as_causal_lm(architecture: str) -> None:
    config: dict[str, object] = {"architectures": [architecture]}
    assert family_of(config) == "causal-lm"
    presumptions, censors = kind_rules(config)
    assert [p.value for p in presumptions] == ["text-generation"]
    assert [c.forbidden for c in censors] == ["fill-mask"]


@pytest.mark.parametrize(
    "architecture",
    [
        "WhisperForConditionalGeneration",
        "Speech2TextForConditionalGeneration",
        "LlavaForConditionalGeneration",
        "Blip2ForConditionalGeneration",
        "Idefics3ForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
        "Gemma3ForConditionalGeneration",
        "Llama4ForConditionalGeneration",
        "MusicgenForCausalLM",
        "ImageGPTForCausalLM",
        "ViltForMaskedLM",
        "LayoutLMv3ForSequenceClassification",
    ],
)
def test_a_listed_non_text_class_has_no_kind(architecture: str) -> None:
    config: dict[str, object] = {"architectures": [architecture]}
    assert family_of(config) is None
    assert kind_rules(config) == ((), ())


@pytest.mark.parametrize(
    ("architecture", "family"),
    [
        ("Gemma3ForCausalLM", "causal-lm"),
        ("Llama4ForCausalLM", "causal-lm"),
        ("BartForConditionalGeneration", "seq2seq-lm"),
    ],
)
def test_text_siblings_of_listed_names_keep_their_family(architecture: str, family: str) -> None:
    assert family_of({"architectures": [architecture]}) == family


def test_ingest_presumes_text_generation_for_a_gpt2_lm_head_class(fixed_clock: None) -> None:
    record = build_model_record(_ctx({"architectures": ["GPT2LMHeadModel"], "model_type": "gpt2"}, PLAIN_CARD))
    items = _capability_items(record.card_encode_output)
    assert len(items) == 1
    assert items[0]["row"]["evidence"] == "card:task"
    assert items[0]["row"]["status"] == "interpolated"


def test_ingest_writes_no_presumed_task_for_a_speech_class(fixed_clock: None) -> None:
    record = build_model_record(
        _ctx({"architectures": ["WhisperForConditionalGeneration"], "model_type": "whisper"}, PLAIN_CARD)
    )
    assert not [item for item in record.card_encode_output if item["row"].get("evidence") == "card:task"]
