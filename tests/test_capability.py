"""Tests for the capability / intended-use reader of model_atlas.cards.capability (topology §3, §6, §9).

Hand-written from the spec scenarios and the §9 perturbation set: a supported-inputs list is positive `supports`
with open operands; a fragment under a negating heading is negative; supported, planned, unsupported and "not tested"
read as four distinct things; a condition attaches to the capability it governs; an unknown capability keeps its
literal operand; a base model's capability stays on the base; a bare `base_model` inherits nothing; an ambiguous
reference stays an unresolved residual with both candidates.
"""

from __future__ import annotations

from typing import Any

from model_atlas.cards import capability
from model_atlas.cards.binding import frame_of
from model_atlas.cards.capability import (
    Governor,
    heading_governor,
    parse_clause,
    read_capability,
    sentence_governor,
    split_operands,
)
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import RESIDUAL_REASONS, Relation, Residual
from model_atlas.cards.relations import canonical as relations_canonical
from model_atlas.cards.relations import from_canonical as relations_from_canonical
from model_atlas.cards.statement import MODALITIES, Statement
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import ContextReading, read_contexts

MODEL = "me/Solo-7B"
QUANT = "me/Foo-7B-AWQ"

SOLO_HEAD = "# Solo-7B\n\n"
QUANT_HEAD = "---\nbase_model: acme/Base-7B\nbase_model_relation: quantized\n---\n# Foo-7B-AWQ\n\nThis is a quantized version of Base-7B.\n\n"


def _read(card: str, model_id: str = MODEL, *, units: bool = True) -> dict[str, list[Any]]:
    """Read every context of a card with this reader, as the orchestrator would, and merge the readings by id."""
    structure: CardStructure = read_structure(card)
    readings: ContextReading = read_contexts(structure, model_id)
    roster: Roster = read_participants(structure, readings, model_id)
    merged: dict[str, dict[str, Any]] = {"statements": {}, "relations": {}, "residuals": {}}
    for context in readings.contexts:
        out = read_capability(
            context,
            roster=roster,
            observations=structure.observations,
            units=readings.units_in(context.id) if units else None,
            frame=frame_of(structure, readings, roster, context),
            parent=readings.context(context.parent),
        )
        for key in merged:
            for item in out[key]:
                merged[key].setdefault(item.id, item)
    return {key: list(found.values()) for key, found in merged.items()}


def _statements(card: str, model_id: str = MODEL, **kwargs: Any) -> list[Statement]:
    return list(_read(card, model_id, **kwargs)["statements"])


def _bodies(card: str, model_id: str = MODEL) -> list[tuple[str, str, str, str, str]]:
    """(predicate, value, polarity, modality, subject) of each statement, in order."""
    return [
        (s.body.predicate, s.body.value, s.body.polarity, s.body.modality, s.body.subject)  # type: ignore[union-attr]
        for s in _statements(card, model_id)
    ]


def _one(card: str, value: str, model_id: str = MODEL) -> Statement:
    (found,) = [s for s in _statements(card, model_id) if s.body.value == value]  # type: ignore[union-attr]
    return found


# ---------------------------------------------------------------------------------------------------
# Meaning from structure and grammar
# ---------------------------------------------------------------------------------------------------

SUPPORTED_INPUTS = SOLO_HEAD + "## Supported inputs\n\n- Text\n- Images\n- Audio\n"


def test_a_bulleted_capability_list_is_read_as_positive_supports_with_open_operands() -> None:
    read = _bodies(SUPPORTED_INPUTS)
    assert read == [
        ("supports", "Text", "positive", "asserted", "artifact:0"),
        ("supports", "Images", "positive", "asserted", "artifact:0"),
        ("supports", "Audio", "positive", "asserted", "artifact:0"),
    ]


def test_a_fragment_under_a_negating_heading_is_read_with_the_headings_function() -> None:
    card = SOLO_HEAD + "## Unsupported inputs\n\n- Documents\n"
    assert _bodies(card) == [("supports", "Documents", "negative", "asserted", "artifact:0")]


def test_the_same_list_under_different_headings_changes_only_the_relationship() -> None:
    # Hold the literal material constant, vary the semantic relationship (topology §9).
    items = "\n- Video\n- Speech\n"
    cases = {
        "## Supported inputs": ("supports", "positive", "asserted"),
        "## Unsupported inputs": ("supports", "negative", "asserted"),
        "## Planned features": ("supports", "positive", "planned"),
        "## Not tested": ("evaluated_on", "negative", "asserted"),
        "## Intended uses": ("intended_for", "positive", "asserted"),
        "## Out-of-scope use": ("intended_for", "negative", "asserted"),
    }
    for heading, (predicate, polarity, modality) in cases.items():
        found = _bodies(f"{SOLO_HEAD}{heading}\n{items}")
        assert found == [
            (predicate, "Video", polarity, modality, "artifact:0"),
            (predicate, "Speech", polarity, modality, "artifact:0"),
        ], heading


def test_an_unseen_capability_under_a_supported_inputs_heading_keeps_its_exact_open_operand() -> None:
    card = SOLO_HEAD + "## Supported inputs\n\n- Automatic chord transcription\n"
    assert _bodies(card) == [("supports", "Automatic chord transcription", "positive", "asserted", "artifact:0")]


def test_an_unknown_capability_in_a_sentence_reads_with_the_literal_operand_preserved() -> None:
    card = SOLO_HEAD + "This model supports automatic chord transcription.\n"
    assert _bodies(card) == [("supports", "automatic chord transcription", "positive", "asserted", "artifact:0")]


def test_a_fragment_needs_no_complete_sentence_and_a_list_item_may_be_a_clause() -> None:
    card = SOLO_HEAD + "## Capabilities\n\n- Supports multilingual chat\n- Does not support function calling\n- Long context\n"
    assert _bodies(card) == [
        ("supports", "multilingual chat", "positive", "asserted", "artifact:0"),
        ("supports", "function calling", "negative", "asserted", "artifact:0"),
        ("supports", "Long context", "positive", "asserted", "artifact:0"),
    ]


def test_an_introducing_sentence_governs_its_list() -> None:
    card = SOLO_HEAD + "This model supports the following inputs:\n\n- Text\n- Images\n"
    assert _bodies(card) == [
        ("supports", "Text", "positive", "asserted", "artifact:0"),
        ("supports", "Images", "positive", "asserted", "artifact:0"),
    ]


def test_a_lead_in_label_governs_its_operands() -> None:
    card = SOLO_HEAD + "## Features\n\n**Supports:** function calling, JSON mode\n\n**Not supported:** image generation\n"
    assert _bodies(card) == [
        ("supports", "function calling", "positive", "asserted", "artifact:0"),
        ("supports", "JSON mode", "positive", "asserted", "artifact:0"),
        ("supports", "image generation", "negative", "asserted", "artifact:0"),
    ]


def test_a_list_item_label_is_the_operand_and_a_following_fragment_is_its_condition() -> None:
    card = SOLO_HEAD + "## Supported inputs\n\n- Text\n- **Audio:** only with the audio encoder\n"
    audio = _one(card, "Audio")
    assert audio.body.condition == "only with the audio encoder"  # type: ignore[union-attr]
    assert audio.body.polarity == "positive"  # type: ignore[union-attr]
    assert _one(card, "Text").body.condition == ""  # type: ignore[union-attr]


# ---------------------------------------------------------------------------------------------------
# The independent dimensions
# ---------------------------------------------------------------------------------------------------

DISTINCT = SOLO_HEAD + "This model does not support video. Video support is planned. Video has not been tested.\n"


def test_negated_planned_and_untested_capability_are_three_distinct_readings() -> None:
    assert _bodies(DISTINCT) == [
        ("supports", "video", "negative", "asserted", "artifact:0"),
        ("supports", "Video", "positive", "planned", "artifact:0"),
        ("evaluated_on", "Video", "negative", "asserted", "artifact:0"),
    ]


def test_an_untested_capability_sets_no_capability_position_either_way() -> None:
    card = SOLO_HEAD + "Video has not been tested.\n"
    assert _bodies(card) == [("evaluated_on", "Video", "negative", "asserted", "artifact:0")]
    # An evaluation-status claim leaves the capability unknown: no `supports` statement exists, of any polarity.
    assert not [s for s in _statements(card) if s.body.predicate == "supports"]  # type: ignore[union-attr]


def test_the_untested_claim_can_name_its_own_subject() -> None:
    card = QUANT_HEAD + "The base model has not been tested on video.\n"
    assert _bodies(card, QUANT) == [("evaluated_on", "video", "negative", "asserted", "artifact:1")]


def test_a_planned_capability_is_positive_in_the_planned_modality() -> None:
    for sentence in (
        "Video support is planned.",
        "Support for video is coming soon.",
        "We plan to add video support.",
        "Future versions will support video.",
        "This model will support video.",
    ):
        (found,) = _statements(SOLO_HEAD + sentence + "\n")
        assert (found.body.polarity, found.body.modality) == ("positive", "planned"), sentence  # type: ignore[union-attr]
        assert found.body.value.casefold() == "video", sentence  # type: ignore[union-attr]


def test_a_denied_future_is_negative_and_planned() -> None:
    (found,) = _statements(SOLO_HEAD + "This model will not support video.\n")
    assert (found.body.polarity, found.body.modality) == ("negative", "planned")  # type: ignore[union-attr]


def test_possible_and_negative_phrasings_are_separate_dimensions() -> None:
    cases = {
        "The model may support vision.": ("positive", "possible"),
        "The model does not support vision.": ("negative", "asserted"),
        "The model cannot support vision.": ("negative", "asserted"),
        "Vision is not supported.": ("negative", "asserted"),
        "Vision is supported.": ("positive", "asserted"),
        "The model has no vision support.": ("negative", "asserted"),
        "The model includes vision support.": ("positive", "asserted"),
        "Vision support is not available.": ("negative", "asserted"),
    }
    for sentence, dimensions in cases.items():
        (found,) = _statements(SOLO_HEAD + sentence + "\n")
        assert (found.body.polarity, found.body.modality) == dimensions, sentence  # type: ignore[union-attr]
        assert found.body.value.casefold() == "vision", sentence  # type: ignore[union-attr]


def test_a_condition_governs_its_capability_and_is_not_an_independent_fact() -> None:
    card = SOLO_HEAD + "This model supports vision only when the separate projector is loaded.\n"
    out = _read(card)
    (found,) = out["statements"]
    assert found.body.value == "vision"
    assert found.body.condition == "only when the separate projector is loaded"
    assert [s.body.value for s in out["statements"]] == ["vision"]  # the projector is no statement of its own
    (relation,) = [r for r in out["relations"] if r.kind == "CONDITION"]
    assert [(o.kind, o.ref or o.text) for o in relation.operands] == [
        ("STATEMENT", found.id),
        ("TERM", "only when the separate projector is loaded"),
    ]


def test_a_condition_may_lead_the_clause_or_sit_in_parentheses() -> None:
    lead = _one(SOLO_HEAD + "When the projector is loaded, the model supports vision.\n", "vision")
    assert lead.body.condition == "When the projector is loaded"  # type: ignore[union-attr]
    paren = _one(SOLO_HEAD + "## Supported inputs\n\n- Video (only when the projector is loaded)\n", "Video")
    assert paren.body.condition == "only when the projector is loaded"  # type: ignore[union-attr]


def test_only_for_or_in_is_a_restriction_of_the_operand_not_a_condition() -> None:
    found = _one(SOLO_HEAD + "This model supports only English.\n", "only English")
    assert found.body.condition == ""  # type: ignore[union-attr]


def test_attribution_is_kept_apart_and_the_cards_own_voice_is_the_default() -> None:
    own = _one(SOLO_HEAD + "According to the authors, the model supports 32 languages.\n", "32 languages")
    assert own.body.attribution == "source"  # type: ignore[union-attr]
    other = _one(
        SOLO_HEAD + "According to the upstream card, the model supports 32 languages.\n", "32 languages"
    )
    assert other.body.attribution == "the upstream card"  # type: ignore[union-attr]
    adverb = _one(SOLO_HEAD + "Reportedly, the model supports tool calling.\n", "tool calling")
    assert adverb.body.attribution == "reportedly"  # type: ignore[union-attr]


def test_intended_recommended_discouraged_excluded_and_prohibited_are_distinct() -> None:
    cases = {
        "This model is designed for lightweight deployment.": ("positive", "asserted"),
        "This model is ideal for lightweight deployment.": ("positive", "recommended"),
        "This model should not be used for lightweight deployment.": ("negative", "recommended"),
        "This model is not intended for lightweight deployment.": ("negative", "asserted"),
        "This model must not be used for lightweight deployment.": ("negative", "necessary"),
        "This model can be used for lightweight deployment.": ("positive", "asserted"),
        "This model might be used for lightweight deployment.": ("positive", "possible"),
    }
    for sentence, dimensions in cases.items():
        (found,) = _statements(SOLO_HEAD + sentence + "\n")
        assert found.body.predicate == "intended_for", sentence  # type: ignore[union-attr]
        assert (found.body.polarity, found.body.modality) == dimensions, sentence  # type: ignore[union-attr]
        assert found.body.value == "lightweight deployment", sentence  # type: ignore[union-attr]


def test_every_reading_carries_a_known_modality() -> None:
    for statement in _statements(DISTINCT) + _statements(SUPPORTED_INPUTS):
        assert statement.body.modality in MODALITIES  # type: ignore[union-attr]


# ---------------------------------------------------------------------------------------------------
# Subject binding and no inheritance
# ---------------------------------------------------------------------------------------------------


def test_a_base_models_capability_stays_on_the_base() -> None:
    card = QUANT_HEAD + "The base model supports vision.\n"
    (found,) = _statements(card, QUANT)
    assert found.body.subject == "artifact:1"  # type: ignore[union-attr]
    assert found.scope == "base"
    assert found.body.value == "vision"  # type: ignore[union-attr]


def test_a_bare_base_model_declaration_attaches_nothing_to_the_disclosed_model() -> None:
    card = "---\nbase_model: acme/Base-7B\n---\n# Foo\n\nA short description.\n"
    assert _read(card, QUANT) == {"statements": [], "relations": [], "residuals": []}


def test_a_quant_card_reproducing_the_base_description_keeps_the_base_capabilities_on_the_base() -> None:
    card = QUANT_HEAD + "## Original model card\n\nThe model supports vision and audio.\n"
    found = _statements(card, QUANT)
    assert [(s.body.subject, s.body.value) for s in found] == [  # type: ignore[union-attr]
        ("artifact:1", "vision"),
        ("artifact:1", "audio"),
    ]
    assert not [s for s in found if s.body.subject == "artifact:0"]  # type: ignore[union-attr]


def test_a_merge_with_distinct_parents_keeps_each_capability_on_its_own_parent() -> None:
    card = (
        "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\n"
        "Alpha-7B supports vision. Beta-7B does not support audio.\n"
    )
    found = _statements(card, "me/Mix")
    assert [(s.body.subject, s.body.value, s.body.polarity) for s in found] == [  # type: ignore[union-attr]
        ("artifact:1", "vision", "positive"),
        ("artifact:2", "audio", "negative"),
    ]


def test_an_ambiguous_reference_over_two_parents_is_an_unresolved_residual_with_both_candidates() -> None:
    card = (
        "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\n"
        "The base model supports vision.\n"
    )
    out = _read(card, "me/Mix")
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE"
    assert residual.candidates == ("artifact:1", "artifact:2")
    assert residual.source == "The base model supports vision."


def test_a_bare_the_model_in_a_derivative_card_binds_to_neither_artifact() -> None:
    out = _read(QUANT_HEAD + "The model supports vision.\n", QUANT)
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert (residual.reason, residual.candidates) == ("UNRESOLVED_REFERENCE", ("artifact:0", "artifact:1"))


def test_a_pronoun_with_a_single_artifact_binds_and_with_a_parent_does_not() -> None:
    assert _bodies(SOLO_HEAD + "It supports automatic chord transcription.\n") == [
        ("supports", "automatic chord transcription", "positive", "asserted", "artifact:0")
    ]
    assert _statements(QUANT_HEAD + "It supports automatic chord transcription.\n", QUANT) == []


def test_a_contrast_with_the_base_model_binds_the_clause_to_this_model_and_records_the_contrast() -> None:
    card = QUANT_HEAD + (
        "Unlike the base model, this quantized version supports vision only when the separate projector is loaded.\n"
    )
    out = _read(card, QUANT)
    (found,) = out["statements"]
    assert (found.body.subject, found.body.value, found.body.condition) == (
        "artifact:0",
        "vision",
        "only when the separate projector is loaded",
    )
    (contrast,) = [r for r in out["relations"] if r.kind == "CONTRAST"]
    assert contrast.operands[0].ref == found.id
    assert (contrast.operands[1].text, contrast.operands[1].ref) == ("the base model", "artifact:1")
    assert not [s for s in out["statements"] if s.body.subject == "artifact:1"]


def test_a_stated_inheritance_is_read_as_the_cards_claim_about_this_model() -> None:
    card = QUANT_HEAD + "This model inherits the base model's vision support.\n"
    (found,) = _statements(card, QUANT)
    assert (found.body.subject, found.body.value, found.body.polarity) == ("artifact:0", "vision", "positive")  # type: ignore[union-attr]
    assert found.rule.id == "capability:stated-inheritance"


def test_a_subject_the_card_never_established_is_not_a_model_capability() -> None:
    assert _statements(SOLO_HEAD + "vLLM supports this model.\n") == []
    assert _statements(SOLO_HEAD + "You can run it on a laptop.\n") == []


# ---------------------------------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------------------------------


def test_a_comma_list_is_cut_into_open_operands_joined_by_a_relation() -> None:
    out = _read(SOLO_HEAD + "This model supports text, images, and audio.\n")
    assert [s.body.value for s in out["statements"]] == ["text", "images", "audio"]
    (join,) = [r for r in out["relations"] if r.kind == "CONJUNCTION"]
    assert [o.ref for o in join.operands] == [s.id for s in out["statements"]]


def test_or_makes_an_alternative_and_a_long_conjunct_is_not_guessed_apart() -> None:
    out = _read(SOLO_HEAD + "This model supports text or images.\n")
    assert [s.body.value for s in out["statements"]] == ["text", "images"]
    assert [r.kind for r in out["relations"]] == ["ALTERNATIVE"]
    whole = _read(SOLO_HEAD + "This model supports question answering and summarization.\n")
    assert [s.body.value for s in whole["statements"]] == ["question answering and summarization"]


def test_split_operands_ignores_separators_inside_brackets() -> None:
    text = "text (plain, markdown), images"
    spans, connective = split_operands(text, (0, len(text)))
    assert [text[a:b] for a, b in spans] == ["text (plain, markdown)", "images"]
    assert connective == "CONJUNCTION"


def test_a_subordinate_operand_is_kept_whole_and_flagged_as_an_unresolved_attachment() -> None:
    out = _read(SOLO_HEAD + "This model supports tools that return JSON.\n")
    assert [s.body.value for s in out["statements"]] == ["tools that return JSON"]
    (residual,) = out["residuals"]
    assert (residual.reason, residual.source) == ("UNRESOLVED_ATTACHMENT", "tools that return JSON")


def test_an_ability_clause_reads_its_verb_phrase_as_the_open_operand() -> None:
    (found,) = _statements(SOLO_HEAD + "This model can generate images from text.\n")
    assert found.body.value == "generate images from text"  # type: ignore[union-attr]
    assert (found.body.polarity, found.body.modality) == ("positive", "asserted")  # type: ignore[union-attr]
    (denied,) = _statements(SOLO_HEAD + "It cannot render legible text.\n")
    assert (denied.body.value, denied.body.polarity) == ("render legible text", "negative")  # type: ignore[union-attr]


# ---------------------------------------------------------------------------------------------------
# Which contexts are read, residuals, front matter
# ---------------------------------------------------------------------------------------------------


def test_a_context_that_cannot_disclose_a_capability_is_not_read() -> None:
    card = SOLO_HEAD + "## Limitations\n\nThe model cannot render legible text and does not support video.\n"
    assert _read(card) == {"statements": [], "relations": [], "residuals": []}
    training = SOLO_HEAD + "## Training\n\nThe model supports 8 GPUs during training.\n"
    assert _statements(training) == []


def test_an_unread_capability_cue_in_a_resolved_context_is_a_typed_residual() -> None:
    out = _read(SOLO_HEAD + "## Capabilities\n\nSupported by many tools.\n")
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert residual.reason == "UNREAD_LITERAL"
    assert residual.source == "Supported by many tools."


def test_a_support_noun_that_is_not_a_capability_is_not_read() -> None:
    assert _statements(SOLO_HEAD + "Community support is available.\n") == []


def test_the_pipeline_tag_is_the_open_capability_of_the_front_matter() -> None:
    card = "---\npipeline_tag: text-generation\n---\n" + SOLO_HEAD
    (found,) = _statements(card)
    assert (found.body.predicate, found.body.value, found.body.subject) == ("supports", "text-generation", "artifact:0")  # type: ignore[union-attr]
    assert found.rule.id == "capability:pipeline-tag"
    assert found.body.evidence[0].source_ref == "text-generation"  # type: ignore[union-attr]


def test_the_reading_is_the_same_with_or_without_the_orchestrators_units() -> None:
    card = SOLO_HEAD + "## Supported inputs\n\n- Text\n- Images\n\n## Capabilities\n\nThis model supports vision only with the projector.\n"
    with_units = [(s.id, s.body.value) for s in _statements(card)]  # type: ignore[union-attr]
    without = [(s.id, s.body.value) for s in _statements(card, units=False)]  # type: ignore[union-attr]
    assert with_units == without
    assert len(with_units) == 3


# ---------------------------------------------------------------------------------------------------
# Records: ids, evidence, standing, determinism, canonical form
# ---------------------------------------------------------------------------------------------------

MIXED = QUANT_HEAD + (
    "Unlike the base model, this quantized version supports vision only when the separate projector is loaded.\n\n"
    "## Supported inputs\n\n- Text\n- Images\n\n## Original model card\n\nThe model supports audio.\n"
)


def test_the_reading_is_deterministic() -> None:
    assert _read(MIXED, QUANT) == _read(MIXED, QUANT)


def test_every_record_round_trips_through_its_canonical_form() -> None:
    out = _read(MIXED, QUANT)
    assert out["statements"] and out["relations"]
    for record in [*out["statements"], *out["relations"], *out["residuals"]]:
        assert relations_from_canonical(relations_canonical(record)) == record


def test_statements_carry_unique_ids_evidence_standing_and_a_source_span() -> None:
    out = _read(MIXED, QUANT)
    ids = [s.id for s in out["statements"]]
    assert len(set(ids)) == len(ids)
    card = read_structure(MIXED).text
    for statement in out["statements"]:
        assert statement.span is not None
        assert card[statement.span[0] : statement.span[1]] == statement.body.value  # type: ignore[union-attr]
        assert statement.body.evidence and statement.standing.warrant  # type: ignore[union-attr]
        assert statement.rule.id.startswith("capability:")


def test_a_looser_binding_is_a_weaker_standing() -> None:
    found = _statements(QUANT_HEAD + "The base model supports vision.\n", QUANT)
    assert found[0].standing.status.value == "interpolated"  # the base was reached by role, not by name
    named = _statements(QUANT_HEAD + "Base-7B supports vision.\n", QUANT)
    assert named[0].standing.status.value == "known"


def test_relations_and_residuals_are_typed_records() -> None:
    out = _read(MIXED + "\n## Capabilities\n\nThis model supports tools that return JSON.\n", QUANT)
    assert all(isinstance(r, Relation) and r.status == "READ" for r in out["relations"])
    assert all(isinstance(r, Residual) and r.reason in RESIDUAL_REASONS for r in out["residuals"])
    assert all(r.family == "capability" for r in out["residuals"])


def test_the_result_has_the_uniform_reader_shape() -> None:
    structure = read_structure(SUPPORTED_INPUTS)
    readings = read_contexts(structure, MODEL)
    roster = read_participants(structure, readings, MODEL)
    for context in readings.contexts:
        out = read_capability(context, roster=roster, observations=structure.observations)
        assert set(out) == {"statements", "relations", "residuals"}


# ---------------------------------------------------------------------------------------------------
# The governing-predicate and clause grammars on their own
# ---------------------------------------------------------------------------------------------------


def test_heading_governors() -> None:
    cases = {
        "Supported Inputs": ("supports", "positive", "asserted"),
        "Unsupported inputs": ("supports", "negative", "asserted"),
        "Not yet supported": ("supports", "negative", "asserted"),
        "Planned Features": ("supports", "positive", "planned"),
        "Coming soon": ("supports", "positive", "planned"),
        "Capabilities": ("supports", "positive", "asserted"),
        "Not tested": ("evaluated_on", "negative", "asserted"),
        "Intended Use": ("intended_for", "positive", "asserted"),
        "Direct Use": ("intended_for", "positive", "asserted"),
        "Out-of-Scope Use": ("intended_for", "negative", "asserted"),
        "Misuse and Malicious Use": ("intended_for", "negative", "necessary"),
        "Recommended uses": ("intended_for", "positive", "recommended"),
    }
    for heading, dimensions in cases.items():
        found = heading_governor(heading)
        assert found is not None, heading
        assert (found.predicate, found.polarity, found.modality) == dimensions, heading
    assert heading_governor("Training Details") is None
    assert heading_governor("Intended Uses & Limitations") is None  # a mixed heading names no one function


def test_sentence_governors_carry_their_subject() -> None:
    found = sentence_governor("The base model supports the following:")
    assert found == Governor("supports", "positive", "asserted", "sentence-support-verb", "The base model")
    assert sentence_governor("Supports:") == Governor("supports", "positive", "asserted", "sentence-support-verb", "")
    denied = sentence_governor("This model does not support:")
    assert denied is not None and (denied.polarity, denied.modality) == ("negative", "asserted")
    assert sentence_governor("Using the model in ways that violate policies:") is None


def test_parse_clause_returns_none_for_text_no_construction_reads() -> None:
    assert parse_clause("The weather is nice today.") is None
    assert parse_clause("") is None


def test_the_module_surface_is_stated() -> None:
    assert capability.FAMILY == "capability"
    assert capability.READ_FUNCTIONS == frozenset({"CAPABILITY", "INTENDED_USE"})
    assert set(capability.__all__) >= {"read_capability", "heading_governor", "sentence_governor"}


# ---------------------------------------------------------------------------------------------------
# Governing predicates inherited, defaulted and carried by relations
# ---------------------------------------------------------------------------------------------------


def test_a_list_introduced_by_a_sentence_that_names_no_function_takes_its_sections_heading() -> None:
    card = (
        SOLO_HEAD
        + "## Out-of-Scope Use\n\nUsing the model in ways that violate policies:\n\n- Generating harmful content\n"
    )
    assert _bodies(card) == [("intended_for", "Generating harmful content", "negative", "asserted", "artifact:0")]


def test_a_resolved_context_with_no_grammatical_governor_takes_the_predicate_of_its_function() -> None:
    from dataclasses import replace

    structure = read_structure(SUPPORTED_INPUTS)
    readings = read_contexts(structure, MODEL)
    roster = read_participants(structure, readings, MODEL)
    listing = next(c for c in readings.contexts if c.kind == "LIST")
    bare = replace(listing, introducer=(), standing="SUPPORTED")
    out = read_capability(bare, roster=roster, observations=structure.observations, units=readings.units_in(listing.id))
    assert [(s.body.predicate, s.body.value, s.body.polarity) for s in out["statements"]] == [  # type: ignore[union-attr]
        ("supports", "Text", "positive"),
        ("supports", "Images", "positive"),
        ("supports", "Audio", "positive"),
    ]
    assert {s.standing.status.value for s in out["statements"]} == {"interpolated"}  # arrangement, not the card's word
    assert {s.rule.id for s in out["statements"]} == {"capability:function-capability"}
    uses = replace(bare, functions=("INTENDED_USE",))
    again = read_capability(uses, roster=roster, observations=structure.observations, units=readings.units_in(listing.id))
    assert {s.body.predicate for s in again["statements"]} == {"intended_for"}  # type: ignore[union-attr]


def test_a_governed_member_is_related_to_its_context_and_a_clause_member_is_too() -> None:
    out = _read(SUPPORTED_INPUTS)
    elaborations = [r for r in out["relations"] if r.kind == "ELABORATION"]
    assert [(r.operands[0].kind, r.operands[1].ref) for r in elaborations] == [
        ("CONTEXT", s.id) for s in out["statements"]
    ]
    assert len({r.operands[0].ref for r in elaborations}) == 1


def test_an_unestablished_subject_in_a_resolved_context_is_an_unresolved_subject_residual() -> None:
    out = _read(SOLO_HEAD + "## Capabilities\n\nThe tokenizer supports special tokens.\n")
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert (residual.reason, residual.candidates) == ("UNRESOLVED_SUBJECT", ())
    # ... but the same sentence in an open context says nothing about a capability of the model, and is left unread.
    assert _read(SOLO_HEAD + "The tokenizer supports special tokens.\n")["residuals"] == []


def test_a_residual_is_anchored_to_the_source_it_could_not_settle() -> None:
    card = QUANT_HEAD + "The model supports vision.\n"
    (residual,) = _read(card, QUANT)["residuals"]
    text = read_structure(card).text
    assert text[residual.span[0] : residual.span[1]] == residual.source == "The model supports vision."
