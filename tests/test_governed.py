"""Tests for the compositional relations and governing predicates of model_atlas.cards.governed (F4).

Hand-written from the spec and topology §9: a condition governs a particular capability; a contrast links two
distinct artifacts; a comparison qualifies a measurement; a heading governs the members under it without setting
their polarity; a relation's operand may be a relation; the unread is a typed residual; nothing is inherited.
"""

from __future__ import annotations

from typing import Any

from model_atlas.cards.binding import frame_of
from model_atlas.cards.governed import Governor, governor_of, read_compositional, read_governed
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import (
    COMPOSITIONAL_KINDS,
    RESIDUAL_REASONS,
    Relation,
    Residual,
    canonical,
    from_canonical,
)
from model_atlas.cards.statement import MODALITIES, POLARITIES, SCOPES, Literal, Statement
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import Context, ContextReading, read_contexts

QUANT = "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Quant-AWQ\n\n"
MERGE = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\n"
MODEL = "me/Quant-AWQ"


class Card:
    """One card read to its structure, contexts and roster; `read()` runs the reader over every context."""

    def __init__(self, text: str, model_id: str = MODEL) -> None:
        self.text = text
        self.structure: CardStructure = read_structure(text)
        self.readings: ContextReading = read_contexts(self.structure, model_id)
        self.roster: Roster = read_participants(self.structure, self.readings, model_id)

    def context(self, ident: str) -> Context:
        found = self.readings.context(ident)
        assert found is not None
        return found

    def read_one(self, context: Context, *, with_readings: bool = True) -> dict[str, list[Any]]:
        return read_compositional(
            context,
            roster=self.roster,
            observations=self.structure.observations,
            readings=self.readings if with_readings else None,
        )

    def read(self, *, with_readings: bool = True) -> dict[str, list[Any]]:
        total: dict[str, list[Any]] = {"statements": [], "relations": [], "residuals": []}
        for context in self.readings.contexts:
            for key, found in self.read_one(context, with_readings=with_readings).items():
                total[key].extend(found)
        return total


def _read(body: str, head: str = QUANT, model_id: str = MODEL) -> dict[str, list[Any]]:
    return Card(head + body, model_id).read()


def _body(item: Statement) -> Literal:
    assert isinstance(item.body, Literal)
    return item.body


def _find(read: dict[str, list[Any]], predicate: str, value: str) -> Statement:
    (found,) = [s for s in read["statements"] if _body(s).predicate == predicate and _body(s).value == value]
    return found


def _relations(read: dict[str, list[Any]], kind: str) -> list[Relation]:
    return [r for r in read["relations"] if r.kind == kind]


def _kinds(relation: Relation) -> list[str]:
    return [o.kind for o in relation.operands]


# ---------------------------------------------------------------------------
# The reader contract
# ---------------------------------------------------------------------------


def test_the_read_is_the_three_lists_and_alias_is_the_same_reader() -> None:
    card = Card(QUANT + "This model supports vision.\n")
    contexts = card.readings.contexts
    out = card.read_one(contexts[0])
    assert set(out) == {"statements", "relations", "residuals"}
    assert read_governed is read_compositional


def test_a_context_that_holds_nothing_read_here_gives_empty_lists() -> None:
    card = Card(QUANT + "A plain sentence with no claim in it.\n")
    assert card.read() == {"statements": [], "relations": [], "residuals": []}


def test_a_heading_front_matter_and_a_code_fence_read_nothing() -> None:
    card = Card(QUANT + "```\nsupports: vision\n```\n")
    for context in card.readings.contexts:
        if context.kind in {"FRONT_MATTER", "CODE"}:
            assert card.read_one(context) == {"statements": [], "relations": [], "residuals": []}


def test_the_reading_is_deterministic_and_every_record_round_trips() -> None:
    text = QUANT + "Unlike the base model, this quantized version supports vision only when the projector is loaded.\n"
    first = Card(text).read()
    second = Card(text).read()
    assert first == second
    for item in [*first["statements"], *first["relations"], *first["residuals"]]:
        assert from_canonical(canonical(item)) == item


def test_every_dimension_value_is_a_member_of_its_vocabulary() -> None:
    read = _read(
        "This model may support video. This model will support audio. This model does not support text.\n"
        "This model must have the projector.\n"
    )
    assert read["statements"]
    for item in read["statements"]:
        body = _body(item)
        assert body.polarity in POLARITIES and body.modality in MODALITIES and item.scope in SCOPES
    for relation in read["relations"]:
        assert relation.kind in COMPOSITIONAL_KINDS
    for residual in read["residuals"]:
        assert residual.reason in RESIDUAL_REASONS


def test_statement_spans_index_the_card_text_and_ids_are_unique() -> None:
    card = Card(QUANT + "This model supports text, images and audio.\n- unused\n")
    read = card.read()
    values = {_body(s).value for s in read["statements"]}
    assert values == {"text", "images", "audio"}
    for item in read["statements"]:
        assert item.span is not None
        assert card.text[item.span[0] : item.span[1]] == _body(item).value
    ids = [x.id for x in (*read["statements"], *read["relations"], *read["residuals"])]
    assert len(ids) == len(set(ids))


def test_every_operand_that_names_a_record_names_one_that_was_read() -> None:
    read = _read(
        "According to the authors, this model supports text and images only when the projector is loaded, "
        "unlike the base model.\n"
    )
    known = {x.id for x in (*read["statements"], *read["relations"])} | {c.id for c in Card(QUANT).readings.contexts}
    for relation in read["relations"]:
        for operand in relation.operands:
            if operand.kind in {"STATEMENT", "RELATION"}:
                assert operand.ref in known


# ---------------------------------------------------------------------------
# The governing predicate
# ---------------------------------------------------------------------------


def test_the_governor_table_reads_headings_lead_ins_and_introducing_sentences() -> None:
    assert governor_of("Supported inputs") == Governor("supports", "positive", "asserted", False, "", "supported inputs")
    unsupported = governor_of("## **Unsupported inputs**")
    assert unsupported is not None and (unsupported.predicate, unsupported.polarity) == ("supports", "negative")
    assert governor_of("Requirements:").predicate == "requires"  # type: ignore[union-attr]
    out_of_scope = governor_of("Out-of-Scope Use")
    assert out_of_scope is not None and (out_of_scope.predicate, out_of_scope.polarity) == ("intended_for", "negative")
    sentence = governor_of("The base model supports the following:")
    assert sentence is not None and (sentence.predicate, sentence.subject) == ("supports", "The base model")
    negated = governor_of("This model does not support the following:")
    assert negated is not None and negated.polarity == "negative"
    planned = governor_of("Roadmap")
    assert planned is not None and planned.modality == "planned"
    assert governor_of("This model supports the following, for example:").example is True  # type: ignore[union-attr]


def test_a_heading_that_sets_function_but_not_polarity_governs_nothing() -> None:
    for heading in ("Limitations", "Bias, Risks, and Limitations", "Intended uses & limitations", "Usage", "Notes"):
        assert governor_of(heading) is None


def test_a_sentence_with_a_named_object_or_no_colon_sets_no_frame() -> None:
    assert governor_of("The model supports vision:") is None
    assert governor_of("The model supports the following") is None
    assert governor_of("") is None
    assert governor_of(":") is None


def test_a_bulleted_capability_list_is_read_as_positive_supports_on_the_model() -> None:
    read = _read("## Supported inputs\n\n- Text\n- Images\n- Audio\n")
    assert {_body(s).value for s in read["statements"]} == {"Text", "Images", "Audio"}
    for item in read["statements"]:
        body = _body(item)
        assert (body.subject, body.predicate, body.polarity, body.modality) == ("artifact:0", "supports", "positive", "asserted")
        assert item.scope == "this_model"


def test_a_fragment_under_a_negating_heading_is_read_with_negative_polarity() -> None:
    read = _read("## Unsupported inputs\n\n- Documents\n")
    (item,) = read["statements"]
    assert (_body(item).predicate, _body(item).value, _body(item).polarity) == ("supports", "Documents", "negative")


def test_an_unfamiliar_noun_phrase_under_a_frame_is_kept_verbatim() -> None:
    read = _read("## Capabilities\n\n- Automatic chord transcription\n")
    (item,) = read["statements"]
    assert (_body(item).predicate, _body(item).value, _body(item).polarity) == (
        "supports",
        "Automatic chord transcription",
        "positive",
    )


def test_a_list_is_a_group_whose_members_are_its_statements() -> None:
    read = _read("## Supported inputs\n\n- Text\n- Images\n- Audio\n")
    (group,) = _relations(read, "GROUP")
    assert _kinds(group) == ["CONTEXT", "STATEMENT", "STATEMENT", "STATEMENT"]
    assert group.operands[0].role == "group" and group.status == "READ"
    assert [o.ref for o in group.operands[1:]] == [s.id for s in read["statements"]]


def test_a_single_item_list_is_not_a_group() -> None:
    assert _relations(_read("## Supported inputs\n\n- Text\n"), "GROUP") == []


def test_a_requirements_list_and_an_out_of_scope_list_take_their_own_predicates() -> None:
    read = _read("## Requirements\n\n- A GPU\n\n## Out-of-Scope Use\n\n- Medical advice\n")
    gpu, advice = _find(read, "requires", "A GPU"), _find(read, "intended_for", "Medical advice")
    assert (_body(gpu).polarity, _body(advice).polarity) == ("positive", "negative")


def test_the_sentence_that_introduces_a_list_governs_its_members_and_asserts_nothing() -> None:
    read = _read("This model does not support the following:\n\n- Video\n- Audio\n")
    assert [(_body(s).value, _body(s).polarity) for s in read["statements"]] == [("Video", "negative"), ("Audio", "negative")]
    assert read["residuals"] == []


def test_an_exemplifying_introducer_makes_its_members_examples() -> None:
    read = _read("This model supports the following, for example:\n\n- Chat\n- Code\n")
    (example,) = _relations(read, "EXAMPLE")
    assert example.operands[0].kind == "CONTEXT" and len(example.operands) == 3


def test_a_member_that_asserts_something_of_its_own_is_read_as_its_own_clause() -> None:
    read = _read("## Supported inputs\n\n- Text\n- This model does not support video\n")
    assert [(_body(s).value, _body(s).polarity) for s in read["statements"]] == [("Text", "positive"), ("video", "negative")]


def test_a_lead_in_that_is_a_frame_governs_the_text_after_it() -> None:
    read = _read("- **Requires:** the projector\n- **Notes:** none\n")
    (item,) = read["statements"]
    assert (_body(item).predicate, _body(item).value) == ("requires", "the projector")


def test_a_lead_in_label_is_a_member_of_its_lists_frame_and_the_rest_is_its_condition() -> None:
    read = _read("## Supported inputs\n\n- Text\n- **Video:** only with the projector\n")
    video = _find(read, "supports", "Video")
    assert _body(video).condition == "only with the projector"
    (condition,) = _relations(read, "CONDITION")
    assert condition.operands[0].ref == video.id
    (group,) = _relations(read, "GROUP")
    assert len(group.operands) == 3  # the context, Text, and the lead-in item another context reads


def test_a_lead_in_label_with_no_condition_carries_the_rest_as_elaboration() -> None:
    read = _read("## Supported inputs\n\n- **Video:** frames are sampled at one per second\n")
    video = _find(read, "supports", "Video")
    (elaboration,) = _relations(read, "ELABORATION")
    assert elaboration.operands[0].ref == video.id
    assert elaboration.operands[1].text == "frames are sampled at one per second"


# ---------------------------------------------------------------------------
# A heading sets function, not polarity
# ---------------------------------------------------------------------------


def test_an_affirmative_statement_under_limitations_stays_affirmative() -> None:
    read = _read("## Limitations\n\n- Supports tiling\n- The model occasionally produces distorted hands\n")
    (item,) = read["statements"]
    assert (_body(item).value, _body(item).polarity) == ("tiling", "positive")


def test_a_negative_statement_under_limitations_keeps_its_own_polarity() -> None:
    read = _read("## Limitations\n\n- Does not support perfect photorealism\n")
    (item,) = read["statements"]
    assert (_body(item).value, _body(item).polarity) == ("perfect photorealism", "negative")


def test_a_limitations_sentence_with_no_table_verb_is_not_guessed() -> None:
    read = _read("## Limitations\n\nThe model occasionally produces distorted hands.\n")
    assert read["statements"] == [] and read["residuals"] == []


# ---------------------------------------------------------------------------
# CONDITION
# ---------------------------------------------------------------------------


def test_a_condition_governs_the_one_capability_it_sits_in() -> None:
    read = _read("This model supports vision only when the separate projector is loaded.\n")
    (item,) = read["statements"]
    assert (_body(item).predicate, _body(item).value) == ("supports", "vision")
    assert _body(item).condition == "only when the separate projector is loaded"
    (condition,) = _relations(read, "CONDITION")
    assert [(o.kind, o.ref) for o in condition.operands[:1]] == [("STATEMENT", item.id)]
    assert condition.operands[1].text == "only when the separate projector is loaded"
    assert condition.operands[1].role == "condition"


def test_a_condition_is_not_an_independent_fact() -> None:
    read = _read("This model supports vision only when the separate projector is loaded.\n")
    assert [_body(s).predicate for s in read["statements"]] == ["supports"]


def test_a_condition_that_follows_a_group_governs_the_group_of_alternatives() -> None:
    read = _read("This model supports text or images only when the projector is loaded.\n")
    (alternative,) = _relations(read, "ALTERNATIVE")
    (condition,) = _relations(read, "CONDITION")
    assert condition.operands[0].kind == "RELATION" and condition.operands[0].ref == alternative.id
    assert {_body(s).condition for s in read["statements"]} == {"only when the projector is loaded"}


def test_a_leading_if_clause_is_the_condition_of_the_claim() -> None:
    read = _read("If the projector is loaded, this model supports vision.\n")
    (item,) = read["statements"]
    assert _body(item).condition == "If the projector is loaded"
    assert [r.kind for r in read["relations"]] == ["CONDITION"]


def test_a_parenthetical_requirement_is_a_condition_on_its_own_member_only() -> None:
    read = _read("This model supports text and images (requires the projector).\n")
    text, images = _find(read, "supports", "text"), _find(read, "supports", "images")
    assert (_body(text).condition, _body(images).condition) == ("", "requires the projector")
    (condition,) = _relations(read, "CONDITION")
    assert condition.operands[0].ref == images.id


def test_a_when_clause_in_a_requirement_is_kept_as_condition_text() -> None:
    read = _read("## Requirements\n\n- A GPU, when running at full precision\n")
    (item,) = [s for s in read["statements"] if _body(s).predicate == "requires"]
    assert _body(item).condition == "when running at full precision"
    assert _body(item).value == "A GPU"


# ---------------------------------------------------------------------------
# CONTRAST
# ---------------------------------------------------------------------------


def test_a_contrast_with_the_base_model_wraps_the_conditioned_capability() -> None:
    read = _read(
        "Unlike the base model, this quantized version supports vision only when the separate projector is loaded.\n"
    )
    (item,) = read["statements"]
    (condition,) = _relations(read, "CONDITION")
    (contrast,) = _relations(read, "CONTRAST")
    # a relation between relations: the contrast's first operand is the condition over the capability
    assert (contrast.operands[0].kind, contrast.operands[0].ref) == ("RELATION", condition.id)
    assert (condition.operands[0].kind, condition.operands[0].ref) == ("STATEMENT", item.id)
    # and it links two distinct artifacts
    assert _body(item).subject == "artifact:0"
    other = contrast.operands[1]
    assert (other.kind, other.ref, other.text) == ("TERM", "artifact:1", "the base model")
    assert other.ref != _body(item).subject


def test_a_contrast_between_two_clauses_links_two_distinct_artifacts() -> None:
    read = _read("Quant-AWQ supports vision, whereas Base-7B does not support vision.\n")
    mine, base = (_body(s) for s in read["statements"])
    assert (mine.subject, mine.polarity) == ("artifact:0", "positive")
    assert (base.subject, base.polarity) == ("artifact:1", "negative")
    (contrast,) = _relations(read, "CONTRAST")
    assert [o.ref for o in contrast.operands] == [s.id for s in read["statements"]]
    assert [s.scope for s in read["statements"]] == ["this_model", "base"]


def test_but_not_is_a_contrast_with_the_elided_clause_negated() -> None:
    read = _read("This model supports text, but not images.\n")
    text, images = _find(read, "supports", "text"), _find(read, "supports", "images")
    assert (_body(text).polarity, _body(images).polarity) == ("positive", "negative")
    assert _body(images).subject == _body(text).subject
    (contrast,) = _relations(read, "CONTRAST")
    assert [o.ref for o in contrast.operands] == [text.id, images.id]


def test_a_contrast_against_an_unestablished_thing_keeps_its_literal_term() -> None:
    read = _read("Unlike GPT-Z, this model supports vision.\n")
    (contrast,) = _relations(read, "CONTRAST")
    assert (contrast.operands[1].kind, contrast.operands[1].ref, contrast.operands[1].text) == ("TERM", "", "GPT-Z")
    assert contrast.status == "READ" and read["residuals"] == []


def test_a_contrast_against_an_ambiguous_parent_stays_open_with_both_candidates() -> None:
    read = _read("Unlike the base model, this model supports vision.\n", MERGE, "me/Mix")
    (contrast,) = _relations(read, "CONTRAST")
    other = contrast.operands[1]
    assert other.kind == "REFERENCE" and set(other.candidates) == {"artifact:1", "artifact:2"}
    assert contrast.status == "PARTIAL"
    (residual,) = read["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and residual.relation == contrast.id
    assert set(residual.candidates) == {"artifact:1", "artifact:2"}


# ---------------------------------------------------------------------------
# COMPARISON
# ---------------------------------------------------------------------------


def test_a_comparison_qualifies_a_measurement_and_makes_no_statement_of_it() -> None:
    read = _read("This model outperforms Base-7B on MMLU.\n")
    assert read["statements"] == []
    (comparison,) = _relations(read, "COMPARISON")
    roles = {o.role: o for o in comparison.operands}
    assert roles["subject"].ref == "artifact:0" and roles["comparand"].ref == "artifact:1"
    assert roles["measurement"].text == "MMLU" and roles["measurement"].kind == "TERM"
    assert roles["subject"].ref != roles["comparand"].ref


def test_a_comparison_of_a_score_against_a_named_model() -> None:
    read = _read("This model scores 85 on MMLU, higher than Base-7B.\n")
    (comparison,) = _relations(read, "COMPARISON")
    roles = {o.role: o for o in comparison.operands}
    assert roles["measurement"].text == "85 on MMLU" and roles["comparand"].ref == "artifact:1"
    assert read["statements"] == []


def test_a_leading_compared_to_supplies_the_comparand_of_a_scored_measurement() -> None:
    read = _read("Compared to Base-7B, this model scores 85 on MMLU.\n")
    (comparison,) = _relations(read, "COMPARISON")
    roles = {o.role: o for o in comparison.operands}
    assert (roles["subject"].ref, roles["comparand"].ref, roles["measurement"].text) == ("artifact:0", "artifact:1", "85 on MMLU")


def test_a_score_with_no_comparand_is_not_a_comparison() -> None:
    assert _read("This model scores 85 on MMLU.\n")["relations"] == []


def test_a_comparison_attributed_to_the_authors_is_an_attribution_over_the_comparison() -> None:
    read = _read("According to the authors, this model outperforms Base-7B on MMLU.\n")
    (comparison,) = _relations(read, "COMPARISON")
    (attribution,) = _relations(read, "ATTRIBUTION")
    assert (attribution.operands[0].kind, attribution.operands[0].ref) == ("RELATION", comparison.id)
    assert attribution.operands[1].text == "the authors" and attribution.operands[1].role == "source"


# ---------------------------------------------------------------------------
# CONJUNCTION / ALTERNATIVE
# ---------------------------------------------------------------------------


def test_a_list_of_operands_is_one_statement_each_related_by_conjunction() -> None:
    read = _read("This model supports text, images and audio.\n")
    assert [_body(s).value for s in read["statements"]] == ["text", "images", "audio"]
    (conjunction,) = _relations(read, "CONJUNCTION")
    assert [o.ref for o in conjunction.operands] == [s.id for s in read["statements"]]


def test_or_is_an_alternative() -> None:
    read = _read("This model supports text or images.\n")
    (alternative,) = _relations(read, "ALTERNATIVE")
    assert len(alternative.operands) == 2 and _relations(read, "CONJUNCTION") == []


def test_and_with_or_at_one_level_is_kept_verbatim_with_an_unresolved_group() -> None:
    read = _read("This model supports text or images and audio.\n")
    (item,) = read["statements"]
    assert _body(item).value == "text or images and audio"
    (residual,) = read["residuals"]
    assert residual.reason == "UNRESOLVED_GROUP" and residual.candidates == (item.id,)
    assert residual.source == "text or images and audio"


def test_a_continuation_is_not_a_second_operand() -> None:
    read = _read("## Requirements\n\n- Python 3.10 or later\n")
    (item,) = [s for s in read["statements"] if _body(s).predicate == "requires"]
    assert _body(item).value == "Python 3.10 or later"
    assert _relations(read, "ALTERNATIVE") == []


def test_a_member_with_several_operands_is_a_conjunction_inside_the_group() -> None:
    read = _read("## Supported inputs\n\n- Text\n- Images, Audio\n")
    (conjunction,) = _relations(read, "CONJUNCTION")
    (group,) = _relations(read, "GROUP")
    assert conjunction.id in [o.ref for o in group.operands]
    assert {_body(s).value for s in read["statements"]} == {"Text", "Images", "Audio"}


# ---------------------------------------------------------------------------
# ATTRIBUTION
# ---------------------------------------------------------------------------


def test_according_to_sets_the_statements_attribution_and_an_attribution_relation() -> None:
    read = _read("According to Base-7B, this model supports vision.\n")
    (item,) = read["statements"]
    assert _body(item).attribution == "artifact:1"
    (attribution,) = _relations(read, "ATTRIBUTION")
    assert attribution.operands[0].ref == item.id
    assert (attribution.operands[1].ref, attribution.operands[1].text) == ("artifact:1", "Base-7B")


def test_an_unestablished_holder_is_kept_as_the_literal_attribution() -> None:
    read = _read("The authors report that this model supports vision.\n")
    (item,) = read["statements"]
    assert _body(item).attribution == "The authors"
    assert _relations(read, "ATTRIBUTION")[0].operands[1].ref == ""


def test_a_trailing_according_to_is_an_attribution() -> None:
    read = _read("This model supports vision, according to the authors.\n")
    (item,) = read["statements"]
    assert _body(item).attribution == "the authors"


def test_a_claim_with_no_attribution_is_the_cards_own() -> None:
    (item,) = _read("This model supports vision.\n")["statements"]
    assert _body(item).attribution == "source"


# ---------------------------------------------------------------------------
# PURPOSE / ELABORATION / EXAMPLE / REFERENCE / DEFINITION
# ---------------------------------------------------------------------------


def test_a_purpose_clause_is_a_purpose_relation_over_the_claim() -> None:
    read = _read("This model supports vision in order to caption images.\n")
    (item,) = read["statements"]
    (purpose,) = _relations(read, "PURPOSE")
    assert purpose.operands[0].ref == item.id and purpose.operands[1].text == "caption images"
    assert _body(item).value == "vision"


def test_an_elaboration_follows_its_claim() -> None:
    read = _read("This model supports vision, namely image captioning.\n")
    (item,) = read["statements"]
    (elaboration,) = _relations(read, "ELABORATION")
    assert elaboration.operands[0].ref == item.id and elaboration.operands[1].text == "image captioning"


def test_an_example_clause_lists_its_examples() -> None:
    read = _read("This model supports many formats, such as GGUF and AWQ.\n")
    (item,) = read["statements"]
    (example,) = _relations(read, "EXAMPLE")
    assert _body(item).value == "many formats"
    assert [o.text for o in example.operands[1:]] == ["GGUF", "AWQ"]


def test_a_reference_names_its_target_and_the_links_address() -> None:
    read = _read("This model supports vision, see [the docs](https://example.org/docs) for details.\n")
    (item,) = read["statements"]
    (reference,) = _relations(read, "REFERENCE")
    roles = {o.role: o for o in reference.operands if o.role}
    assert reference.operands[0].ref == item.id
    assert (roles["target"].text, roles["href"].text) == ("the docs", "https://example.org/docs")


def test_a_reference_with_no_claim_is_from_its_context() -> None:
    read = _read("See Base-7B for details.\n")
    (reference,) = _relations(read, "REFERENCE")
    assert reference.operands[0].kind == "CONTEXT"
    assert (reference.operands[1].text, reference.operands[1].ref) == ("Base-7B", "artifact:1")


def test_a_defining_sentence_is_a_definition_and_makes_no_statement() -> None:
    read = _read("MoE stands for mixture of experts.\n")
    assert read["statements"] == []
    (definition,) = _relations(read, "DEFINITION")
    assert [(o.role, o.text) for o in definition.operands] == [("term", "MoE"), ("definition", "mixture of experts")]


def test_a_parenthetical_short_for_is_a_definition() -> None:
    read = _read("The projector (short for multimodal projector) is separate.\n")
    (definition,) = _relations(read, "DEFINITION")
    assert [o.text for o in definition.operands] == ["projector", "multimodal projector"]


def test_this_model_refers_to_is_not_a_definition() -> None:
    assert _relations(_read("This model refers to the base weights.\n"), "DEFINITION") == []


# ---------------------------------------------------------------------------
# Dimensions
# ---------------------------------------------------------------------------


def _one(sentence: str) -> Literal:
    (item,) = _read(sentence + "\n")["statements"]
    return _body(item)


def test_polarity_and_modality_are_independent_dimensions() -> None:
    assert (_one("This model does not support video.").polarity, _one("This model does not support video.").modality) == (
        "negative",
        "asserted",
    )
    assert (_one("This model will support video.").polarity, _one("This model will support video.").modality) == (
        "positive",
        "planned",
    )
    assert _one("This model may support video.").modality == "possible"
    assert _one("This model should support video.").modality == "recommended"
    assert (_one("This model must have the projector.").predicate, _one("This model must have the projector.").modality) == (
        "requires",
        "necessary",
    )
    assert _one("This model is not planned to support video.").modality == "planned"
    assert _one("This model is not planned to support video.").polarity == "negative"


def test_a_contraction_negates() -> None:
    assert _one("This model doesn't support video.").polarity == "negative"
    assert _one("This model cannot support video.").polarity == "negative"
    assert _one("This model cannot support video.").modality == "asserted"


def test_a_verb_led_fragment_is_read_of_the_sections_artifact() -> None:
    body = _one("Supports 8k context.")
    assert (body.subject, body.value) == ("artifact:0", "8k context")


def test_the_table_predicates_read_their_operands() -> None:
    assert _one("This model was trained on the Foo dataset.").predicate == "trained_on"
    assert _one("This model is not intended for medical use.").polarity == "negative"
    assert _one("This model is not intended for medical use.").predicate == "intended_for"
    assert _one("This model runs with vLLM.").predicate == "runs_with"
    assert _one("This model was developed by Acme.").predicate == "developed_by"


# ---------------------------------------------------------------------------
# Subject binding: established, never assumed, never inherited
# ---------------------------------------------------------------------------


def test_a_base_models_capability_stays_on_the_base() -> None:
    read = _read("The base model supports vision.\n")
    (item,) = read["statements"]
    assert (_body(item).subject, item.scope) == ("artifact:1", "base")
    assert [s for s in read["statements"] if _body(s).subject == "artifact:0"] == []


def test_this_quantized_version_is_the_disclosed_model_not_the_base() -> None:
    (item,) = _read("This quantized version supports vision.\n")["statements"]
    assert (_body(item).subject, item.scope) == ("artifact:0", "this_model")


def test_two_coordinate_clauses_each_keep_their_own_subject() -> None:
    read = _read("Base-7B supports vision and Quant-AWQ supports text.\n")
    mine, base = _find(read, "supports", "text"), _find(read, "supports", "vision")
    assert (_body(base).subject, base.scope, _body(mine).subject, mine.scope) == ("artifact:1", "base", "artifact:0", "this_model")
    (conjunction,) = _relations(read, "CONJUNCTION")
    assert [o.ref for o in conjunction.operands] == [base.id, mine.id]


def test_a_coordinate_clause_with_no_subject_takes_the_first_clauses() -> None:
    read = _read("This model supports text, requires a GPU.\n")
    text, gpu = _find(read, "supports", "text"), _find(read, "requires", "a GPU")
    assert _body(text).subject == _body(gpu).subject == "artifact:0"
    assert len(_relations(read, "CONJUNCTION")) == 1


def test_a_coordinate_clause_whose_subject_is_ambiguous_is_a_residual() -> None:
    read = _read("This model supports text and it requires a GPU.\n")
    assert [_body(s).value for s in read["statements"]] == ["text"]
    (residual,) = read["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and residual.source == "it requires a GPU"


def test_a_bare_base_model_inherits_nothing() -> None:
    read = _read("A short description of the model.\n")
    assert [s for s in read["statements"] if _body(s).subject == "artifact:0"] == []
    assert read["statements"] == []


def test_the_model_over_two_parents_is_an_unresolved_reference_with_both_candidates() -> None:
    read = _read("The base model supports vision.\n", MERGE, "me/Mix")
    assert read["statements"] == []
    (residual,) = read["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE"
    assert set(residual.candidates) == {"artifact:1", "artifact:2"}
    assert residual.source == "The base model supports vision"


def test_a_bare_the_model_in_a_derivative_card_does_not_say_whose_vision() -> None:
    read = _read("The model supports vision.\n")
    assert read["statements"] == []
    (residual,) = read["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and "artifact:0" in residual.candidates


def test_an_unestablished_subject_gives_a_residual_not_a_statement() -> None:
    read = _read("GPT-Z supports vision.\n")
    assert read["statements"] == []
    (residual,) = read["residuals"]
    assert (residual.reason, residual.candidates) == ("UNRESOLVED_SUBJECT", ())


def test_a_list_under_an_ambiguous_frame_subject_is_a_residual_per_member() -> None:
    read = _read("The base model supports the following:\n\n- Text\n- Images\n", MERGE, "me/Mix")
    assert read["statements"] == []
    assert [r.source for r in read["residuals"]] == ["Text", "Images"]


def test_a_frames_named_subject_binds_the_members_to_it() -> None:
    read = _read("The base model supports the following:\n\n- Text\n- Images\n")
    assert {(_body(s).subject, s.scope) for s in read["statements"]} == {("artifact:1", "base")}


def test_a_second_person_subject_names_no_artifact_and_is_not_read() -> None:
    read = _read("You must use that branch to run it.\n")
    assert read == {"statements": [], "relations": [], "residuals": []}


def test_a_frame_sets_a_copied_description_aside_for_its_own_artifact() -> None:
    card = Card(QUANT + "## Original model card\n\nThis model supports vision.\n")
    section = next(c for c in card.readings.contexts if c.kind == "NATIVE_SECTION" and c.introducer[0].block == 2)
    frame = frame_of(card.structure, card.readings, card.roster, section)
    assert frame is not None
    out = read_compositional(
        section, roster=card.roster, observations=card.structure.observations, readings=card.readings, frame=frame
    )
    (item,) = out["statements"]
    assert (_body(item).subject, item.scope) == ("artifact:1", "base")
    unframed = card.read_one(section)
    assert _body(unframed["statements"][0]).subject == "artifact:0"  # the disclosed model, absent a frame


def test_standing_follows_the_binding_and_the_contexts_standing() -> None:
    read = _read("This model supports vision.\n")
    (item,) = read["statements"]
    assert item.standing.status.value in {"known", "interpolated"}
    assert item.standing.resolution.value == "resolved"
    assert item.rule.id == "source-governed-clause"
    assert item.standing.warrant and item.standing.warrant[0].source_ref.startswith("#body[")


# ---------------------------------------------------------------------------
# The two ways of finding a context's units agree
# ---------------------------------------------------------------------------


def test_reading_without_the_context_readings_gives_the_same_statements_for_a_list() -> None:
    card = Card(QUANT + "## Supported inputs\n\n- Text\n- Images, Audio\n\n## Unsupported inputs\n\n- Documents\n")
    with_readings = card.read()
    without = card.read(with_readings=False)
    assert [(_body(s).value, _body(s).polarity) for s in with_readings["statements"]] == [
        (_body(s).value, _body(s).polarity) for s in without["statements"]
    ]


def test_reading_without_the_context_readings_reads_a_lead_in_item_once() -> None:
    card = Card(QUANT + "## Supported inputs\n\n- Text\n- **Video:** only with the projector\n")
    without = card.read(with_readings=False)
    videos = [s for s in without["statements"] if _body(s).value == "Video"]
    assert len(videos) >= 1 and _body(videos[0]).condition == "only with the projector"


def test_a_local_context_reads_only_its_own_sentence() -> None:
    card = Card(QUANT + "Quant-AWQ is a merged version of Alpha-7B. This model supports vision.\n")
    local = [c for c in card.readings.contexts if c.kind == "LOCAL_SENTENCE"]
    assert local
    for context in local:
        out = card.read_one(context)
        out_without = card.read_one(context, with_readings=False)
        assert out["statements"] == [] and out_without["statements"] == []


# ---------------------------------------------------------------------------
# Typed residual and relation shape
# ---------------------------------------------------------------------------


def test_a_relation_with_an_open_operand_is_partial_and_its_residual_names_it() -> None:
    read = _read("Unlike the base model, this model supports vision.\n", MERGE, "me/Mix")
    relation = _relations(read, "CONTRAST")[0]
    residual: Residual = read["residuals"][0]
    assert relation.status == "PARTIAL" and residual.relation == relation.id
    assert residual.family == "governed" and residual.context == relation.context


def test_residual_spans_index_the_card_and_hold_the_verbatim_source() -> None:
    card = Card(QUANT + "GPT-Z supports vision.\n")
    (residual,) = card.read()["residuals"]
    assert card.text[residual.span[0] : residual.span[1]] == residual.source == "GPT-Z supports vision"


def test_the_context_inside_a_section_without_a_frame_is_read_of_the_disclosed_model() -> None:
    card = Card(QUANT + "## Original model card\n\nThis model supports vision.\n")
    section = next(c for c in card.readings.contexts if c.kind == "NATIVE_SECTION" and c.introducer[0].block == 2)
    (item,) = card.read_one(section)["statements"]
    assert _body(item).subject == "artifact:0"


def test_a_list_run_reads_its_items_without_the_context_readings() -> None:
    card = Card(QUANT + "## Supported inputs\n\n- Text\n\n* Images\n")
    runs = [c for c in card.readings.contexts if c.kind == "LIST_RUN"]
    assert runs
    out = card.read_one(runs[0], with_readings=False)
    assert {_body(s).value for s in out["statements"]} == {"Text", "Images"}
    assert len(_relations(out, "GROUP")) == 1


def test_a_sentence_that_only_introduces_a_list_is_not_read_as_a_claim_without_the_readings() -> None:
    card = Card(QUANT + "This model supports the following:\n\n- Chat\n- Code\n")
    section = next(c for c in card.readings.contexts if c.kind == "NATIVE_SECTION")
    assert card.read_one(section, with_readings=False) == {"statements": [], "relations": [], "residuals": []}


def test_a_lead_in_context_read_without_the_readings_takes_its_enclosing_headings_frame() -> None:
    card = Card(QUANT + "## Supported inputs\n\n- Text\n- **Video:** only with the projector\n")
    lead = next(c for c in card.readings.contexts if c.kind == "ITEM_INTRODUCTION")
    out = card.read_one(lead, with_readings=False)
    (item,) = out["statements"]
    assert (_body(item).value, _body(item).condition) == ("Video", "only with the projector")


def test_a_lead_in_with_no_frame_and_no_clause_reads_nothing() -> None:
    card = Card(QUANT + "- **Notes:** none\n- **Tip:** use it\n")
    assert card.read()["statements"] == []


def test_a_lead_in_with_no_frame_reads_its_sentences_as_clauses() -> None:
    read = _read("- **Note:** this model supports vision\n")
    (item,) = read["statements"]
    assert _body(item).value == "vision"


def test_a_list_with_no_introducer_takes_the_nearest_enclosing_heading() -> None:
    read = _read("## Supported inputs\n\nThe list below is exhaustive.\n\n- Text\n- Images\n")
    assert {_body(s).value for s in read["statements"]} == {"Text", "Images"}


def test_a_requires_object_that_is_an_infinitive_is_not_a_requirement() -> None:
    assert _read("This model needs to be loaded first.\n")["statements"] == []


def test_requires_that_clause_drops_the_complementizer() -> None:
    (item,) = _read("This model requires that the projector be present.\n")["statements"]
    assert _body(item).value == "the projector be present"


def test_a_parenthetical_example_and_elaboration_follow_their_member() -> None:
    read = _read("This model supports images (e.g. PNG) and audio (i.e. speech).\n")
    images, audio = _find(read, "supports", "images"), _find(read, "supports", "audio")
    (example,) = _relations(read, "EXAMPLE")
    (elaboration,) = _relations(read, "ELABORATION")
    assert (example.operands[0].ref, elaboration.operands[0].ref) == (images.id, audio.id)
    assert (example.operands[1].text, elaboration.operands[1].text) == ("PNG", "speech")


def test_a_parenthetical_see_is_a_reference_on_its_member() -> None:
    read = _read("This model supports vision (see Base-7B).\n")
    (item,) = read["statements"]
    (reference,) = _relations(read, "REFERENCE")
    assert reference.operands[0].ref == item.id and reference.operands[1].ref == "artifact:1"


def test_an_unfinished_object_makes_no_statement() -> None:
    assert _read("This model supports.\n") == {"statements": [], "relations": [], "residuals": []}


def test_a_long_subject_is_not_a_subject() -> None:
    assert _read("The extremely long preamble that goes on and on and on here supports vision.\n")["statements"] == []


def test_quoted_and_parenthesised_cues_are_not_the_sentences_own() -> None:
    read = _read('This model supports "text and images" (only when asked).\n')
    (item,) = [s for s in read["statements"] if _body(s).value.startswith('"text')]
    assert _body(item).value == '"text and images"'
