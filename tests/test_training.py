"""Tests for the training reader of model_atlas.cards.training (topology §3 TRAINING, task F3c).

Hand-written from the topology and the spec: the reader reads one contextual object and returns
statements / relations / residuals; trained_on carries the data, trained_by the actor and the method; a training
procedure that names its parent is recorded as BOTH the training relation and the derivation one; the subject of every
statement is bound and never assumed (no inheritance from a parent); polarity, modality, attribution and condition are
read separately; the unread is a typed residual with its source kept verbatim.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from model_atlas.cards.binding import frame_of
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import canonical, from_canonical
from model_atlas.cards.statement import Literal, Statement
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.training import empty_read, read_training
from model_atlas.cards.units import ContextReading, read_contexts
from model_atlas.contract import EvidenceType

FIXTURES = Path(__file__).parent / "fixtures" / "cards"
MODEL = "org/Foo-7B"


def _parts(card: str, model_id: str = MODEL) -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _read(card: str, model_id: str = MODEL) -> dict[str, list[Any]]:
    """The reading of every context of a card, each id kept once (what an orchestrator would hold)."""
    structure, readings, roster = _parts(card, model_id)
    merged: dict[str, dict[str, Any]] = {"statements": {}, "relations": {}, "residuals": {}}
    for context in readings.contexts:
        found = read_training(
            context,
            roster=roster,
            observations=structure.observations,
            frame=frame_of(structure, readings, roster, context),
        )
        for key, items in found.items():
            for item in items:
                merged[key].setdefault(item.id, item)
    return {key: list(items.values()) for key, items in merged.items()}


def _fixture(name: str) -> str:
    return (FIXTURES / f"{name}.md").read_text()


def _body(statement: Statement) -> Literal:
    assert isinstance(statement.body, Literal)
    return statement.body


def _find(reading: dict[str, list[Any]], predicate: str, value: str | None = None) -> list[Statement]:
    return [
        s
        for s in reading["statements"]
        if _body(s).predicate == predicate and (value is None or _body(s).value == value)
    ]


def _values(reading: dict[str, list[Any]], predicate: str) -> list[str]:
    return [_body(s).value for s in _find(reading, predicate)]


# ---------------------------------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------------------------------


def test_the_empty_read_has_the_three_keys() -> None:
    assert empty_read() == {"statements": [], "relations": [], "residuals": []}


def test_a_context_that_does_not_disclose_training_reads_as_nothing() -> None:
    card = "# Foo-7B\n\nHello.\n\n## License\n\nThe model was trained on Alpaca.\n"
    structure, readings, roster = _parts(card)
    licence = next(c for c in readings.contexts if c.purpose == "LICENSE")
    assert "TRAINING" not in licence.functions
    assert read_training(licence, roster=roster, observations=structure.observations) == empty_read()


def test_only_the_given_context_is_read() -> None:
    card = "## Training\n\nThe model was trained on Alpha.\n\n## Training data\n\nThe model was trained on Beta.\n"
    structure, readings, roster = _parts(card)
    first = next(c for c in readings.contexts if c.id == "section:0")
    second = next(c for c in readings.contexts if c.id == "section:2")
    read_first = read_training(first, roster=roster, observations=structure.observations)
    read_second = read_training(second, roster=roster, observations=structure.observations)
    assert _values(read_first, "trained_on") == ["Alpha"]
    assert _values(read_second, "trained_on") == ["Beta"]


def test_the_reading_is_deterministic_and_round_trips() -> None:
    card = _fixture("rlm_qwen3")
    first, second = _read(card, "mit-oasys/rlm-qwen3-8b-v0.1"), _read(card, "mit-oasys/rlm-qwen3-8b-v0.1")
    assert [canonical(s) for s in first["statements"]] == [canonical(s) for s in second["statements"]]
    for key in first:
        for item in first[key]:
            assert canonical(from_canonical(canonical(item))) == canonical(item)


# ---------------------------------------------------------------------------------------------------
# The real cards (topology §9: a post-train / finetune statement, a dataset, an actor)
# ---------------------------------------------------------------------------------------------------


def test_rlm_card_reads_the_post_training_and_its_parent_as_two_relations_and_the_data() -> None:
    reading = _read(_fixture("rlm_qwen3"), "mit-oasys/rlm-qwen3-8b-v0.1")
    method = _find(reading, "trained_by", "post-trained")
    parent = _find(reading, "finetuned_from", "Qwen3-8B")
    assert len(method) == 1 and len(parent) == 1  # both recorded, not collapsed
    assert _body(method[0]).subject == _body(parent[0]).subject == "artifact:0"
    kinds = {r.kind for r in reading["relations"]}
    assert {"trained_by", "finetuned_from", "trained_on"} <= kinds
    # the dataset: the open operand is the source's word, cut before the reduced relative clause
    assert _values(reading, "trained_on") == ["trajectories"]
    data = _find(reading, "trained_on", "trajectories")[0]
    assert _body(data).subject == "artifact:0"
    assert _body(data).polarity == "positive" and _body(data).modality == "asserted"
    assert reading["residuals"] == []


def test_rlm_card_does_not_take_the_prompt_the_trajectories_were_produced_with_for_a_training_method() -> None:
    reading = _read(_fixture("rlm_qwen3"), "mit-oasys/rlm-qwen3-8b-v0.1")
    assert _find(reading, "trained_by", "a fixed system prompt") == []


def test_unsloth_card_reads_the_finetune_lead_in_and_the_training_tools() -> None:
    reading = _read(_fixture("qwen3_embedding_unsloth"), "itsbohara/qwen3_embedding_4b_q8_0")
    parent = _find(reading, "finetuned_from", "Qwen/Qwen3-Embedding-4B")
    assert len(parent) == 1 and _body(parent[0]).subject == "artifact:0"
    assert _find(reading, "trained_by", "Finetuned")  # the lead-in's own procedure, beside the derivation
    methods = _values(reading, "trained_by")
    assert "Unsloth" in methods and "Huggingface's TRL library" in methods
    tools = _find(reading, "trained_by", "Unsloth")[0]
    assert _body(tools).subject == "artifact:0"  # "This qwen3 model": deixis, the disclosed model
    assert tools.rule.premises == ("deixis",)


def test_the_unsloth_card_names_the_parent_without_attaching_it_to_the_disclosed_model_by_inheritance() -> None:
    reading = _read(_fixture("qwen3_embedding_unsloth"), "itsbohara/qwen3_embedding_4b_q8_0")
    subjects = {_body(s).subject for s in reading["statements"]}
    assert subjects == {"artifact:0"}  # nothing is said of the parent, artifact:1


def test_cards_that_disclose_no_training_read_as_nothing() -> None:
    for name, model_id in (
        ("llama33_awq", "kosbu/Llama-3.3-70B-Instruct-AWQ"),
        ("gpt_oss_mxfp4", "bartowski/openai_gpt-oss-120b-GGUF-MXFP4"),
        ("huihui_vl_gguf", "noctrex/Huihui-Qwen3-VL-4B-Instruct-abliterated-GGUF"),
        ("glm47_flash", "zai-org/GLM-4.7-Flash"),
        ("sdxl_base", "stabilityai/stable-diffusion-xl-base-1.0"),
    ):
        reading = _read(_fixture(name), model_id)
        assert reading == {"statements": [], "relations": [], "residuals": []}, name


def test_the_merge_card_reads_a_possible_further_finetune_as_no_training_claim() -> None:
    # "this model can be fine-tuned to be, very good": a possibility, not a training the model had.
    reading = _read(_fixture("phi4_mini_merge"), "Pinkstack/Phi-4-mini-6b-merge")
    assert reading["statements"] == []


# ---------------------------------------------------------------------------------------------------
# The relationships: data, actor, method, parent
# ---------------------------------------------------------------------------------------------------


def test_data_and_actor_are_read_with_their_roles_and_the_data_is_a_group() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was trained on the Pile and Dolly by Acme Labs.\n")
    assert _values(reading, "trained_on") == ["the Pile", "Dolly"]
    assert _values(reading, "trained_by") == ["Acme Labs"]
    roles = {r.operands[0].text: r.operands[0].role for r in reading["relations"] if r.kind in {"trained_on", "trained_by"}}
    assert roles == {"the Pile": "dataset", "Dolly": "dataset", "Acme Labs": "actor"}
    assert {_body(s).subject for s in reading["statements"]} == {"artifact:0"}
    group = [r for r in reading["relations"] if r.kind == "CONJUNCTION"]
    assert len(group) == 1 and len(group[0].operands) == 2


def test_a_relation_points_at_its_statement_and_is_read() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was trained on Alpaca.\n")
    (relation,) = [r for r in reading["relations"] if r.kind == "trained_on"]
    (statement,) = reading["statements"]
    assert relation.status == "READ"
    assert any(o.kind == "STATEMENT" and o.ref == statement.id for o in relation.operands)
    assert relation.operands[0].kind == "TERM" and relation.operands[0].text == "Alpaca"


def test_method_and_data_after_a_tuning_verb_are_typed_role_first() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was fine-tuned using LoRA on a mixture of public web data and code.\n")
    assert _find(reading, "trained_by", "LoRA")  # `using` + a non-data noun: the method
    # "mixture of A and B" is one operand: no split inside "of"
    assert _values(reading, "trained_on") == ["a mixture of public web data and code"]
    assert _find(reading, "trained_by", "fine-tuned")  # the procedure itself


def test_using_a_data_noun_is_data_not_a_method() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was trained using the Alpaca dataset.\n")
    assert _values(reading, "trained_on") == ["the Alpaca dataset"]
    assert _values(reading, "trained_by") == []


def test_a_participle_that_names_its_parent_records_both_relations() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B is fine-tuned from Bar-7B.\n")
    assert _values(reading, "finetuned_from") == ["Bar-7B"]
    assert _values(reading, "trained_by") == ["fine-tuned"]


def test_distillation_is_derived_from_not_finetuned_from() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B is a model that was distilled from Teacher-70B.\n")
    assert _values(reading, "derived_from") == ["Teacher-70B"]
    assert _find(reading, "finetuned_from") == []


def test_trained_on_top_of_is_a_derivation_and_from_scratch_is_none() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was trained on top of Qwen3-8B. It was trained from scratch.\n")
    assert _values(reading, "finetuned_from") == ["Qwen3-8B"]
    assert _find(reading, "trained_on") == []


def test_a_coordinated_verb_takes_the_subject_of_the_one_before() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was pre-trained on A-Corpus and then fine-tuned on B-Corpus.\n")
    assert _values(reading, "trained_on") == ["A-Corpus", "B-Corpus"]
    assert {_body(s).subject for s in reading["statements"]} == {"artifact:0"}
    assert set(_values(reading, "trained_by")) == {"pre-trained", "fine-tuned"}


def test_an_operand_the_source_supplies_is_kept_verbatim_with_a_trailing_parenthesis_dropped() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B was trained on Frobnicated ZetaCorp-9 Dumps (2024) and Wikipedia.\n")
    assert _values(reading, "trained_on") == ["Frobnicated ZetaCorp-9 Dumps", "Wikipedia"]


def test_a_statement_after_the_operand_list_that_a_comma_opens_is_not_an_operand() -> None:
    reading = _read("# Foo-7B\n\nFoo-7B, fine-tuned on Alpaca, supports vision.\n")
    assert _values(reading, "trained_on") == ["Alpaca"]


def test_a_participle_that_modifies_a_noun_is_not_a_training_clause() -> None:
    reading = _read("# Foo-7B\n\nIt uses two fixed, pretrained text encoders.\n")
    assert reading["statements"] == [] and reading["relations"] == []


def test_a_version_of_is_the_derivation_readers_not_this_ones() -> None:
    reading = _read("# Foo-7B\n\nThis is a fine-tuned version of Bar-7B.\n")
    assert reading["statements"] == []


# ---------------------------------------------------------------------------------------------------
# The dimensions
# ---------------------------------------------------------------------------------------------------


def test_a_negated_training_keeps_its_own_polarity() -> None:
    reading = _read("# Foo-7B\n\nThe model was not trained on any code data.\n")
    (statement,) = _find(reading, "trained_on")
    assert _body(statement).value == "any code data" and _body(statement).polarity == "negative"
    assert _body(statement).modality == "asserted"


def test_a_planned_training_is_planned_and_names_no_method() -> None:
    reading = _read("# Foo-7B\n\nThe model will be fine-tuned on Alpaca.\n")
    (statement,) = reading["statements"]
    assert _body(statement).predicate == "trained_on" and _body(statement).modality == "planned"


def test_a_possible_training_with_an_operand_is_possible() -> None:
    reading = _read("# Foo-7B\n\nThe model can be fine-tuned on your own data.\n")
    (statement,) = reading["statements"]
    assert _body(statement).modality == "possible" and _body(statement).value == "your own data"


def test_a_necessary_and_a_recommended_use_have_their_own_modality() -> None:
    must = _read("# Foo-7B\n\nThe model must be trained with LoRA.\n")
    should = _read("# Foo-7B\n\nThe model should be fine-tuned on domain text.\n")
    assert [_body(s).modality for s in must["statements"]] == ["necessary"]
    assert [_body(s).modality for s in should["statements"]] == ["recommended"]


def test_attribution_is_who_the_source_says_holds_the_claim() -> None:
    lead = _read("# Foo-7B\n\nAccording to the authors, the model was trained on Alpaca.\n")
    tail = _read("# Foo-7B\n\nThe model was trained on Alpaca, according to the authors.\n")
    for reading in (lead, tail):
        (statement,) = reading["statements"]
        assert _body(statement).attribution == "the authors"
        assert _body(statement).value == "Alpaca"


def test_a_condition_is_the_sources_own_text_and_governs_the_statement() -> None:
    reading = _read("# Foo-7B\n\nThe model was fine-tuned on Alpaca only if the license allows it.\n")
    (statement,) = _find(reading, "trained_on")
    assert _body(statement).value == "Alpaca"
    assert _body(statement).condition == "only if the license allows it"


def test_the_dimensions_vary_independently() -> None:
    base = _body(_read("# Foo-7B\n\nThe model was trained on Alpaca.\n")["statements"][0])
    negated = _body(_read("# Foo-7B\n\nThe model was not trained on Alpaca.\n")["statements"][0])
    planned = _body(_read("# Foo-7B\n\nThe model will be trained on Alpaca.\n")["statements"][0])
    assert (base.polarity, base.modality) == ("positive", "asserted")
    assert (negated.polarity, negated.modality) == ("negative", "asserted")
    assert (planned.polarity, planned.modality) == ("positive", "planned")
    assert base.value == negated.value == planned.value == "Alpaca"


# ---------------------------------------------------------------------------------------------------
# A governing predicate over structure
# ---------------------------------------------------------------------------------------------------


def test_a_data_heading_gives_each_list_item_the_predicate() -> None:
    reading = _read("## Training data\n\n- The Pile\n- Alpaca (52k)\n- [Dolly](https://example.org/dolly)\n")
    assert _values(reading, "trained_on") == ["The Pile", "Alpaca", "Dolly"]
    assert all(_body(s).polarity == "positive" for s in reading["statements"])


def test_an_introducing_sentence_gives_the_list_its_predicate_and_its_modality() -> None:
    reading = _read("## Training\n\nThe model was not trained on the following datasets:\n\n- A-Corpus\n- B-Corpus\n")
    assert _values(reading, "trained_on") == ["A-Corpus", "B-Corpus"]
    assert {_body(s).polarity for s in reading["statements"]} == {"negative"}
    assert reading["residuals"] == []


def test_an_item_that_is_itself_a_clause_is_read_as_one() -> None:
    reading = _read("## Training data\n\n- The model was trained on Alpaca.\n")
    assert _values(reading, "trained_on") == ["Alpaca"]


def test_a_lead_in_gives_its_value_the_predicate() -> None:
    reading = _read("## Details\n\n- **Training data:** Alpaca, Dolly\n- **Trained by:** Acme Labs\n- **License:** mit\n")
    assert _values(reading, "trained_on") == ["Alpaca", "Dolly"]
    assert _values(reading, "trained_by") == ["Acme Labs"]


def test_a_lead_in_that_names_no_training_gives_nothing() -> None:
    reading = _read("## Details\n\n- **License:** mit\n- **Model type:** causal LM\n")
    assert reading["statements"] == []


def test_a_prose_lead_in_is_read_like_a_list_lead_in() -> None:
    reading = _read("# Foo-7B\n\nTraining data: Alpaca\n")
    assert _values(reading, "trained_on") == ["Alpaca"]


def test_hyperparameters_are_not_training_operands() -> None:
    reading = _read("## Training procedure\n\n- learning_rate: 2e-5\n- epochs: 3\n")
    assert reading["statements"] == []


def test_a_governed_table_is_left_as_an_unread_residual() -> None:
    reading = _read("## Training data\n\n| name | size |\n|---|---|\n| a | 1 |\n")
    assert reading["statements"] == []
    (residual,) = reading["residuals"]
    assert residual.reason == "UNREAD_LITERAL" and "| a | 1 |" in residual.source


def test_front_matter_datasets_are_trained_on_the_disclosed_model() -> None:
    reading = _read("---\ndatasets:\n- a/b\n- c\n---\nHello.\n")
    assert _values(reading, "trained_on") == ["a/b", "c"]
    assert {_body(s).subject for s in reading["statements"]} == {"artifact:0"}
    assert all(_body(s).evidence[0].source_type is EvidenceType.DATASETS for s in reading["statements"])


def test_front_matter_placeholders_are_not_datasets() -> None:
    assert _read("---\ndatasets:\n- none\n---\nHello.\n")["statements"] == []


# ---------------------------------------------------------------------------------------------------
# Subject binding: established, never assumed; no inheritance
# ---------------------------------------------------------------------------------------------------


def test_a_bare_the_model_in_a_derivative_card_is_an_unresolved_reference_with_its_candidates() -> None:
    reading = _read("---\nbase_model: org/Base-7B\n---\n## Training\n\nThe model was trained on Wikipedia.\n")
    assert reading["statements"] == []  # no statement is attributed to either artifact
    (relation,) = [r for r in reading["relations"] if r.kind == "trained_on"]
    assert relation.status == "PARTIAL"
    assert relation.operands[0].kind == "REFERENCE" and relation.operands[0].candidates == ("artifact:0", "artifact:1")
    assert any(o.kind == "TERM" and o.text == "Wikipedia" for o in relation.operands)  # the operand is kept
    (residual,) = reading["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and residual.candidates == ("artifact:0", "artifact:1")
    assert residual.relation == relation.id and residual.source == "The model"


def test_a_quant_cards_copied_description_keeps_the_training_on_the_base() -> None:
    card = (
        "---\nbase_model: org/Base-7B\n---\nThis is a quantized version of Base-7B.\n\n"
        "## Original model card\n\nThe model was trained on Wikipedia.\n"
    )
    reading = _read(card, "org/Foo-7B-GGUF")
    (statement,) = reading["statements"]
    assert _body(statement).subject == "artifact:1" and statement.scope == "base"
    assert not [s for s in reading["statements"] if _body(s).subject == "artifact:0"]


def test_a_stated_designation_binds_explicitly() -> None:
    reading = _read("---\nbase_model: org/Base-7B\n---\n## Notes\n\nFoo-7B was trained on Alpaca. Base-7B was trained on the Pile.\n")
    by_value = {_body(s).value: s for s in reading["statements"]}
    assert _body(by_value["Alpaca"]).subject == "artifact:0"
    assert _body(by_value["the Pile"]).subject == "artifact:1"
    assert by_value["the Pile"].scope == "base"


def test_a_section_headed_by_the_disclosed_model_speaks_for_it() -> None:
    reading = _read("---\nbase_model: org/Base-7B\n---\n# Foo-7B\n\nThe model was trained on Alpaca.\n")
    (statement,) = reading["statements"]
    assert _body(statement).subject == "artifact:0"
    assert statement.rule.premises == ("frame",)


def test_the_model_that_is_the_operand_of_a_derivation_is_not_its_subject() -> None:
    # "a post-trained Base-7B model": between the disclosed model and its parent, the parent is the operand.
    reading = _read("---\nbase_model: org/Base-7B\n---\n## Notes\n\nA post-trained Base-7B model from our experiments.\n")
    (statement,) = _find(reading, "finetuned_from", "Base-7B")
    assert _body(statement).subject == "artifact:0" and statement.rule.premises == ("elimination",)


def test_a_derivation_licenses_no_inheritance_of_the_parents_training() -> None:
    # Only the parent is said to be trained on the Pile; the model derived from it gets no such statement.
    card = "---\nbase_model: org/Base-7B\n---\n## Notes\n\nFoo-7B is fine-tuned from Base-7B. Base-7B was trained on the Pile.\n"
    reading = _read(card)
    on_pile = _find(reading, "trained_on", "the Pile")
    assert [_body(s).subject for s in on_pile] == ["artifact:1"]


def test_an_unestablished_subject_is_unresolved_never_guessed() -> None:
    reading = _read("# Foo-7B\n\nThe Zeta checkpoint was trained on Alpaca.\n")
    assert reading["statements"] == []
    (residual,) = reading["residuals"]
    assert residual.reason == "UNRESOLVED_SUBJECT"


def test_we_is_the_card_author_when_exactly_one_is_established() -> None:
    reading = _read("# Foo-7B\n\n- **Developed by:** Acme\n\nWe trained Foo-7B on Alpaca.\n")
    assert _find(reading, "trained_by", "Acme")
    assert _values(reading, "trained_on") == ["Alpaca"]
    assert _body(_find(reading, "trained_on", "Alpaca")[0]).subject == "artifact:0"


def test_we_with_no_established_author_is_a_residual_and_the_data_is_still_read() -> None:
    reading = _read("# Foo-7B\n\nWe trained Foo-7B on Alpaca.\n")
    assert _values(reading, "trained_on") == ["Alpaca"]
    assert [r.reason for r in reading["residuals"]] == ["UNRESOLVED_SUBJECT"]
    assert reading["residuals"][0].source == "We"


# ---------------------------------------------------------------------------------------------------
# The unread is a typed residual
# ---------------------------------------------------------------------------------------------------


def test_a_quantity_is_kept_verbatim_as_an_unread_literal_not_called_data() -> None:
    reading = _read("# Foo-7B\n\nThe model was pre-trained on 1T tokens.\n")
    assert _find(reading, "trained_on") == []
    (residual,) = reading["residuals"]
    assert residual.reason == "UNREAD_LITERAL" and residual.source == "1T tokens"
    assert residual.family == "training"


def test_a_pronoun_operand_is_an_unresolved_reference() -> None:
    reading = _read("# Foo-7B\n\nThe model was trained on it.\n")
    assert reading["statements"] == []
    assert [r.reason for r in reading["residuals"]] == ["UNRESOLVED_REFERENCE"]


def test_a_dangling_the_following_is_an_unresolved_attachment() -> None:
    reading = _read("# Foo-7B\n\nThe model was trained on the following:\n")
    assert reading["statements"] == []
    assert [r.reason for r in reading["residuals"]] == ["UNRESOLVED_ATTACHMENT"]


def test_a_purpose_clause_is_not_an_operand() -> None:
    reading = _read("# Foo-7B\n\nThe model was not trained to be factual.\n")
    assert reading["statements"] == [] and reading["residuals"] == []


def test_a_training_duration_is_not_data() -> None:
    reading = _read("# Foo-7B\n\nThe model was trained for 3 days.\n")
    assert reading["statements"] == []


def test_every_residual_carries_a_known_reason_and_the_family() -> None:
    from model_atlas.cards.relations import RESIDUAL_REASONS

    cards = [
        "# Foo-7B\n\nThe model was pre-trained on 1T tokens. It was trained on it. We trained Foo-7B on Alpaca.\n",
        "---\nbase_model: org/Base-7B\n---\n## Training\n\nThe model was trained on Wikipedia.\n",
        "## Training data\n\n| name | size |\n|---|---|\n| a | 1 |\n",
    ]
    for card in cards:
        for residual in _read(card)["residuals"]:
            assert residual.reason in RESIDUAL_REASONS and residual.family == "training"
            assert residual.source


def test_the_reader_is_total_on_malformed_text() -> None:
    for card in ("", "---\n", "trained on", "## \n- \n", "was trained", "(", "---\ndatasets: [\n---\n", "\ufeff# Foo\n"):
        reading = _read(card)
        assert set(reading) == {"statements", "relations", "residuals"}
