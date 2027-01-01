"""Tests for the reader entry: model_atlas.cards.read.

Hand-written from the T-D6 checks and the rulings on residuals, byte order marks and the kind hook. Residual checks use
membership (any, not any), never exact counts, so a correct extra residual is not read as a defect. Idempotency is the
one place a full equality is asserted. `read_card` is a shell over pinned readers, so it has hand tests only.
"""

from __future__ import annotations

import ast
import inspect

from model_atlas.cards import read as read_module
from model_atlas.cards.read import CardReading, Residual, read_card
from model_atlas.cards.statement import Literal, Rule, Statement
from model_atlas.kinds.rules import Censor, Presumption
from model_atlas.standing import Resolution, Status

CARD = (
    "---\n"
    "base_model: meta-llama/Llama-3.1-8B\n"
    "license: apache-2.0\n"
    "pipeline_tag: text-generation\n"
    "---\n"
    "It is a reasoning model. It is multilingual. It is not quantized. The 7B model is fast.\n"
)

# The modules read.py may import: the stdlib, `contract`, `standing`, `kinds.rules` and the card modules. Level 0 is
# absolute. read.py is the kind hook and compatibility view over the semantic reader, so it reaches the card modules
# `objects`, `relations`, `semantic_read` and `statement`, and nothing else.
ALLOWED_IMPORTS = frozenset(
    {
        (0, "__future__"),
        (0, "collections"),
        (0, "dataclasses"),
        (1, "objects"),
        (1, "relations"),
        (1, "semantic_read"),
        (1, "statement"),
        (2, "contract"),
        (2, "kinds.rules"),
        (2, "standing"),
    }
)

# Prose is read from a headed body with an explicit subject: the semantic reader reads "This model supports X" as a
# `supports` statement (and a negation as a negative one). A bare "It is ..." sentence is not read and surfaces as an
# UNREAD_LITERAL residual, never dropped.
PROSE_CARD = "# T\n\nThis model supports reasoning. This model does not support vision.\n"


def _statements_for(reading: CardReading, predicate: str) -> list[Statement]:
    return [s for s in reading.statements if isinstance(s.body, Literal) and s.body.predicate == predicate]


def _literals(reading: CardReading, predicate: str) -> list[Literal]:
    return [s.body for s in reading.statements if isinstance(s.body, Literal) and s.body.predicate == predicate]


def _residuals(reading: CardReading, reason: str) -> list[Residual]:
    return [r for r in reading.residuals if r.reason == reason]


def _presumed(reading: CardReading, predicate: str) -> list[Statement]:
    return [s for s in reading.statements if s.id == f"presumed:{predicate}"]


def test_front_matter_is_bound_as_known_resolved_statements() -> None:
    reading = read_card(CARD)
    assert [lit.value for lit in _literals(reading, "base_model")] == ["meta-llama/Llama-3.1-8B"]
    assert [lit.value for lit in _literals(reading, "license")] == ["apache-2.0"]
    assert [lit.value for lit in _literals(reading, "task")] == ["text-generation"]
    for statement in _statements_for(reading, "license"):
        assert statement.standing.status is Status.KNOWN
        assert statement.standing.resolution is Resolution.RESOLVED


def test_prose_capabilities_become_supports_statements_with_their_polarity() -> None:
    supports = {(lit.value, lit.polarity) for lit in _literals(read_card(PROSE_CARD), "supports")}
    assert supports == {("reasoning", "positive"), ("vision", "negative")}
    assert not _residuals(read_card(PROSE_CARD), "UNREAD_LITERAL")


def test_a_bare_prose_sentence_is_an_unread_literal_residual_not_a_statement() -> None:
    # The old prose-claim reader turned "It is a reasoning model." into a facet statement. The semantic reader does not
    # read an unanchored "It is ..." sentence; it is named, with its span, not dropped and not invented into a fact.
    reading = read_card(CARD)
    assert _literals(reading, "facet") == []
    unread = {CARD[r.span[0] : r.span[1]] for r in _residuals(reading, "UNREAD_LITERAL") if r.span is not None}
    assert {"It is a reasoning model.", "It is multilingual.", "It is not quantized."} <= unread


def test_a_body_size_atom_is_an_unread_literal_residual_not_a_parameter_size_statement() -> None:
    reading = read_card(CARD)
    assert _literals(reading, "parameter_size") == []
    assert any(
        "7B" in r.detail and r.span is not None and CARD[r.span[0] : r.span[1]] == r.detail
        for r in _residuals(reading, "UNREAD_LITERAL")
    )


def test_a_capability_no_vocabulary_knows_is_read_with_its_exact_operand() -> None:
    reading = read_card("---\nlicense: mit\n---\n\n## Model Description\n\nThis model supports flux-dev.\n")
    assert [(lit.value, lit.polarity) for lit in _literals(reading, "supports")] == [("flux-dev", "positive")]
    assert not _residuals(reading, "unmodelled_facet")


def test_an_unknown_heading_section_body_is_an_unread_literal_residual_at_its_span() -> None:
    text = "---\nlicense: mit\n---\n\n## Totally Bespoke\n\nSome text here.\n"
    reading = read_card(text)
    start = text.index("Some text here.")
    assert any(r.span is not None and r.span[0] == start for r in _residuals(reading, "UNREAD_LITERAL"))


def test_a_described_section_atoms_still_surface() -> None:
    reading = read_card("---\nlicense: mit\n---\n\n## Model Description\n\nA 7B model.\n")
    assert any("7B" in r.detail for r in _residuals(reading, "UNREAD_LITERAL"))


def test_residuals_are_body_only_so_front_matter_is_never_a_residual() -> None:
    text = (
        "---\n"
        "base_model: meta-llama/Llama-3.1-8B\n"
        "license: apache-2.0\n"
        "---\n"
        "\n"
        "## Totally Bespoke\n"
        "\n"
        "The 7B model is fast.\n"
    )
    reading = read_card(text)
    body_start = text.index("## Totally Bespoke")
    assert not any(r.detail in {"meta-llama/Llama-3.1-8B", "apache-2.0"} for r in reading.residuals)
    for r in reading.residuals:
        assert r.span is not None
        assert r.span[0] >= body_start
    assert any("7B" in r.detail for r in _residuals(reading, "UNREAD_LITERAL"))


def test_a_headingless_body_under_front_matter_surfaces_its_atoms() -> None:
    reading = read_card("---\nlicense: mit\n---\n\nThe 7B model is fast.\n")
    assert any("7B" in r.detail for r in _residuals(reading, "UNREAD_LITERAL"))


def test_headingless_prose_without_front_matter_surfaces_from_the_start() -> None:
    reading = read_card("The 7B model is fast.\n")
    assert any(r.span is not None and r.span[0] == 0 for r in _residuals(reading, "UNREAD_LITERAL"))


def test_read_card_is_idempotent() -> None:
    assert read_card(CARD) == read_card(CARD)
    presumptions = (Presumption("quant_format", "gguf", "kindX"),)
    assert read_card(CARD, presumptions=presumptions) == read_card(CARD, presumptions=presumptions)


def test_every_leading_byte_order_mark_is_dropped_so_all_spans_share_one_frame() -> None:
    plain = read_card(CARD)
    assert read_card("\ufeff" + CARD) == plain
    assert read_card("\ufeff\ufeff\ufeff" + CARD) == plain


def test_spans_index_the_text_after_the_byte_order_marks() -> None:
    reading = read_card("\ufeff\ufeff" + CARD)
    assert any(
        r.span is not None and CARD[r.span[0] : r.span[1]] == "The 7B model is fast."
        for r in _residuals(reading, "UNREAD_LITERAL")
    )
    prose = read_card("\ufeff\ufeff" + PROSE_CARD)
    spans = [s.span for s in prose.statements if isinstance(s.body, Literal) and s.body.value == "reasoning"]
    assert any(span is not None and PROSE_CARD[span[0] : span[1]] == "reasoning" for span in spans)


def test_an_empty_card_gives_an_empty_reading_named_by_its_version() -> None:
    assert read_card("") == CardReading((), (), "card_reader:2")


def test_with_no_presumptions_the_kind_hook_appends_nothing() -> None:
    assert not any(s.id.startswith("presumed:") for s in read_card(CARD).statements)


def test_a_presumption_with_no_stated_value_becomes_an_interpolated_statement() -> None:
    reading = read_card(CARD, presumptions=(Presumption("quant_format", "gguf", "kindX"),))
    presumed = _presumed(reading, "quant_format")
    assert len(presumed) == 1
    statement = presumed[0]
    assert isinstance(statement.body, Literal)
    assert statement.body.value == "gguf"
    assert statement.body.predicate == "quant_format"
    assert statement.standing.status is Status.INTERPOLATED
    assert statement.standing.resolution is Resolution.RESOLVED
    assert statement.scope == "this_model"
    assert statement.span is None
    assert statement.source_ref == "#kind/quant_format"
    assert statement.rule == Rule("kind_presumed", "1")


def test_a_stated_predicate_is_not_overridden_by_a_presumption() -> None:
    reading = read_card(CARD, presumptions=(Presumption("license", "mit", "kindX"),))
    assert not _presumed(reading, "license")
    assert [lit.value for lit in _literals(reading, "license")] == ["apache-2.0"]


def test_a_multi_valued_stated_predicate_still_blocks_its_presumption() -> None:
    text = "---\nlicense: apache-2.0\ntags:\n  - apache-2.0\n---\n\nThe 7B model is fast.\n"
    reading = read_card(text, presumptions=(Presumption("license", "mit", "kindX"),))
    assert [lit.value for lit in _literals(reading, "license")] == ["apache-2.0", "apache-2.0"]
    assert not _presumed(reading, "license")


def test_a_prose_negation_does_not_fill_the_quant_format_the_presumption_names() -> None:
    text = "# T\n\nThis model does not support gguf.\n"
    reading = read_card(text, presumptions=(Presumption("quant_format", "gguf", "kindX"),))
    assert any(lit.value == "gguf" and lit.polarity == "negative" for lit in _literals(reading, "supports"))
    assert len(_presumed(reading, "quant_format")) == 1


def test_a_facet_presumption_is_a_plain_presumption_like_any_other_predicate() -> None:
    # The facet predicate is no longer special-cased (the prose-claim reader that stated facets is retired): a presumption
    # with no stated value becomes one interpolated statement, as for every predicate.
    reading = read_card(CARD, presumptions=(Presumption("facet", "reasoning", "kindX"),))
    (presumed,) = _presumed(reading, "facet")
    assert isinstance(presumed.body, Literal) and presumed.body.value == "reasoning"
    assert presumed.standing.status is Status.INTERPOLATED


def test_with_no_censors_there_are_no_conflict_residuals() -> None:
    assert not _residuals(read_card(CARD), "conflict")


def test_a_censor_on_a_stated_value_surfaces_a_conflict_and_keeps_the_statement() -> None:
    reading = read_card(CARD, censors=(Censor("license", "apache-2.0", "kindX"),))
    assert any(
        r.reason == "conflict" and r.span is None and r.detail == "license=apache-2.0 (censor: kindX)"
        for r in reading.residuals
    )
    assert [lit.value for lit in _literals(reading, "license")] == ["apache-2.0"]
    assert all(s.standing.status is Status.KNOWN for s in _statements_for(reading, "license"))
    assert not _presumed(reading, "license")


def test_a_censor_on_a_presumed_value_surfaces_a_conflict_and_presumes_nothing() -> None:
    reading = read_card(
        CARD,
        presumptions=(Presumption("quant_format", "gguf", "kindX"),),
        censors=(Censor("quant_format", "gguf", "kindY"),),
    )
    assert any(
        r.reason == "conflict" and r.detail == "quant_format=gguf (censor: kindY)" for r in reading.residuals
    )
    assert not _presumed(reading, "quant_format")


def test_a_censor_on_one_of_several_stated_values_surfaces_a_conflict_and_keeps_both_statements() -> None:
    text = "---\nlanguage:\n  - en\n  - fr\n---\n\nThe 7B model is fast.\n"
    reading = read_card(text, censors=(Censor("language", "fr", "kindX"),))
    conflicts = _residuals(reading, "conflict")
    assert [r.detail for r in conflicts] == ["language=fr (censor: kindX)"]
    assert all(r.span is None for r in conflicts)
    assert [lit.value for lit in _literals(reading, "language")] == ["en", "fr"]
    assert all(s.standing.status is Status.KNOWN for s in _statements_for(reading, "language"))


def test_a_censor_on_a_single_valued_stated_value_is_surfaced_once() -> None:
    reading = read_card(CARD, censors=(Censor("license", "apache-2.0", "kindX"),))
    assert [r.detail for r in _residuals(reading, "conflict")] == ["license=apache-2.0 (censor: kindX)"]


def test_two_identical_censors_surface_one_conflict() -> None:
    text = "---\nlanguage:\n  - en\n  - fr\n---\n\nThe 7B model is fast.\n"
    censor = Censor("language", "fr", "kindX")
    reading = read_card(text, censors=(censor, censor))
    assert [r.detail for r in _residuals(reading, "conflict")] == ["language=fr (censor: kindX)"]


def test_a_conflict_reached_by_a_presumption_and_by_a_stated_value_is_surfaced_once() -> None:
    text = "---\nlicense: apache-2.0\ntags:\n  - mit\n---\n\nThe 7B model is fast.\n"
    reading = read_card(
        text,
        presumptions=(Presumption("license", "mit", "kindX"),),
        censors=(Censor("license", "mit", "kindY"),),
    )
    assert [r.detail for r in _residuals(reading, "conflict")] == ["license=mit (censor: kindY)"]
    assert not _presumed(reading, "license")


def test_a_censor_on_a_value_nothing_states_surfaces_no_conflict() -> None:
    reading = read_card(CARD, censors=(Censor("facet", "reasoning", "kindX"),))
    assert not _residuals(reading, "conflict")


def test_a_censored_facet_presumption_surfaces_a_conflict_and_presumes_nothing() -> None:
    reading = read_card(
        CARD,
        presumptions=(Presumption("facet", "reasoning", "kindX"),),
        censors=(Censor("facet", "reasoning", "kindX"),),
    )
    assert [r.detail for r in _residuals(reading, "conflict")] == ["facet=reasoning (censor: kindX)"]
    assert not _presumed(reading, "facet")


def test_read_py_imports_only_the_stdlib_the_card_modules_and_the_kind_rules() -> None:
    tree = ast.parse(inspect.getsource(read_module))
    imported: set[tuple[int, str]] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add((node.level, node.module or ""))
        elif isinstance(node, ast.Import):
            imported.update((0, alias.name) for alias in node.names)
    assert imported <= ALLOWED_IMPORTS
