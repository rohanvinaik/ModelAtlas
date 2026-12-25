"""Tests for model_atlas.cards.claims: the pure decisions and the prose reader of capability claims.

Hand-written from the spec (docs/card-reader-port.md, "prose capability facet vocabulary"). Detective pins
classify_filler and facet_polarity separately, under tests/detective.
"""

from __future__ import annotations

from model_atlas.cards.claims import ClaimHole, classify_filler, facet_polarity, read_claims
from model_atlas.cards.statement import Literal, Statement
from model_atlas.contract import EvidenceType
from model_atlas.standing import Resolution, Status


def test_classify_names_facet_and_bank() -> None:
    assert classify_filler("powerful reasoning") == "reasoning|CAPABILITY"
    assert classify_filler("efficient single-gpu deployment") == "on-device|COMPATIBILITY"
    assert classify_filler("clinical notes") == "medical|DOMAIN"
    assert classify_filler("multilingual") == "multilingual|DOMAIN"
    assert classify_filler("quantized") == "quantized|EFFICIENCY"


def test_classify_junk_head_token_drops() -> None:
    assert classify_filler("the most compelling application") == "junk"
    assert classify_filler("deliver strong results") == "junk"


def test_classify_disclaimer_frame_drops_whatever_the_head() -> None:
    assert classify_filler("intended for research purposes") == "junk"
    assert classify_filler("illustrative examples") == "junk"


def test_classify_unmodelled_content_is_a_hole() -> None:
    assert classify_filler("quantum widgets") == "hole"


def test_classify_matches_letters_only_not_inside_a_word() -> None:
    assert classify_filler("knowledge base") == "hole"
    assert classify_filler("arm64 inference") == "on-device|COMPATIBILITY"


def test_classify_facet_decides_before_junk() -> None:
    assert classify_filler("deliver multilingual") == "multilingual|DOMAIN"


def test_classify_longest_synonym_first() -> None:
    assert classify_filler("agentic reasoning") == "reasoning|CAPABILITY"


def test_classify_equal_length_ties_take_facet_declaration_order() -> None:
    assert classify_filler("code math") == "code|CAPABILITY"
    assert classify_filler("image audio") == "vision|CAPABILITY"


def test_polarity_not_before_synonym_is_negative() -> None:
    assert facet_polarity("not multilingual", "multilingual") == "negative"
    assert facet_polarity("not   multilingual", "multilingual") == "negative"


def test_polarity_attached_prefix_at_word_start_is_negative() -> None:
    assert facet_polarity("non-multilingual", "multilingual") == "negative"
    assert facet_polarity("un-quantized", "quantized") == "negative"


def test_polarity_word_inside_another_word_is_positive() -> None:
    assert facet_polarity("knot multilingual", "multilingual") == "positive"
    assert facet_polarity("anon-multilingual", "multilingual") == "positive"


def test_polarity_plain_facet_is_positive() -> None:
    assert facet_polarity("powerful reasoning", "reasoning") == "positive"


def test_polarity_reads_the_leftmost_occurrence() -> None:
    assert facet_polarity("multilingual not multilingual", "multilingual") == "positive"


def test_polarity_reads_the_matched_synonym() -> None:
    assert facet_polarity("non-conversational chat", "conversational") == "negative"


def test_polarity_synonym_absent_is_positive() -> None:
    assert facet_polarity("quantum widgets", "multilingual") == "positive"


def _literal(st: Statement) -> Literal:
    assert isinstance(st.body, Literal)
    return st.body


def test_read_reasoning_model_is_one_known_capability_fit() -> None:
    statements, holes = read_claims("This is a reasoning model.")
    assert holes == []
    assert len(statements) == 1
    st = statements[0]
    body = _literal(st)
    assert (body.subject, body.predicate, body.value, body.polarity) == (
        "this_model",
        "facet",
        "reasoning",
        "positive",
    )
    assert st.scope == "this_model"
    assert st.span == (10, 19)
    assert st.source_ref == "#body[10:19]"
    assert st.id == "claim::0"
    assert st.standing.status is Status.KNOWN
    assert st.standing.resolution is Resolution.RESOLVED
    assert [p.source_type for p in st.standing.warrant] == [EvidenceType.MODEL_CARD]
    assert [p.source_ref for p in st.standing.warrant] == ["#body[10:19]"]


def test_not_multilingual_is_one_negative_capability_fit() -> None:
    statements, holes = read_claims("It is not multilingual.")
    assert holes == []
    assert len(statements) == 1
    body = _literal(statements[0])
    assert (body.predicate, body.value, body.polarity) == ("facet", "multilingual", "negative")
    assert statements[0].span == (6, 22)


def test_is_instruction_tuned_is_a_chat_fit() -> None:
    statements, holes = read_claims("It is instruction-tuned.")
    assert holes == []
    body = _literal(statements[0])
    assert (body.predicate, body.value, body.polarity) == ("facet", "chat", "positive")


def test_fit_only_is_x_emits_nothing_for_a_non_facet() -> None:
    assert read_claims("It is quantum.") == ([], [])


def test_is_a_model_with_unmodelled_filler_is_one_hole() -> None:
    statements, holes = read_claims("This is a quantum model.")
    assert statements == []
    assert holes == [ClaimHole("is_a_X_model", "quantum", (10, 17))]


def test_supports_unmodelled_filler_is_one_hole() -> None:
    statements, holes = read_claims("supports flux-dev")
    assert statements == []
    assert holes == [ClaimHole("supports_X", "flux-dev", (9, 17))]


def test_junk_filler_from_a_construction_emits_nothing() -> None:
    assert read_claims("designed to deliver value") == ([], [])


def test_spans_are_absolute_given_offset() -> None:
    statements, _ = read_claims("This is a reasoning model.", source_id="card", offset=100)
    assert statements[0].span == (110, 119)
    assert statements[0].source_ref == "#body[110:119]"
    assert statements[0].id == "claim:card:0"


def test_statement_ids_count_emitted_statements_not_holes() -> None:
    statements, holes = read_claims("Supports flux-dev. Designed for code.", source_id="c")
    assert holes == [ClaimHole("supports_X", "flux-dev", (9, 17))]
    assert [st.id for st in statements] == ["claim:c:0"]
    assert _literal(statements[0]).value == "code"


def test_statements_follow_construction_order() -> None:
    statements, _ = read_claims("This is a reasoning model. It supports multilingual chat.", source_id="c")
    assert [st.id for st in statements] == ["claim:c:0", "claim:c:1"]
    assert [_literal(st).value for st in statements] == ["reasoning", "multilingual"]


def test_polarity_from_attached_prefix_in_a_supports_filler() -> None:
    statements, _ = read_claims("It supports non-multilingual inputs.")
    body = _literal(statements[0])
    assert (body.value, body.polarity) == ("multilingual", "negative")


def test_verb_negation_is_an_accepted_positive_miss() -> None:
    # Accepted bounded miss (lead ruling, 2026-12-25): `not` negates the verb, not the facet, so the facet stays positive.
    statements, _ = read_claims("It does not support multilingual.")
    assert _literal(statements[0]).polarity == "positive"


def test_every_facet_statement_has_the_facet_predicate() -> None:
    statements, _ = read_claims("It supports on-device deployment. This is a medical model.")
    assert [(_literal(st).predicate, _literal(st).value) for st in statements] == [
        ("facet", "medical"),
        ("facet", "on-device"),
    ]


def test_empty_text_reads_nothing() -> None:
    assert read_claims("") == ([], [])
