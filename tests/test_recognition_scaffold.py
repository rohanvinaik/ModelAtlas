"""Tests for the recognition scaffold of model_atlas.cards.semantic_read (card-position-encode, F-B0).

`CardReading` carries two additive, default-empty maps: `governing_context` (record id to the id of the context that
governs it) and `context_functions` (context id to its candidate functions and standing). The pre-existing fields
(statements, relations, residuals, reader_version) are unchanged: their digests below were taken from the reader as it
was before the scaffold was added.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from model_atlas.cards.frontmatter import read_frontmatter
from model_atlas.cards.sections import FUNCTIONS, STANDINGS
from model_atlas.cards.semantic_read import CardReading, read_semantic_card

FIXTURES = Path(__file__).parent / "fixtures" / "cards"
CARD = "# Foo\n\n## Capabilities\nIt can summarize text.\n\n## Limitations\nIt cannot render images.\n"
MODEL = "me/Foo"

# sha256[:16] of repr((statements, relations, residuals, reader_version)) taken before the scaffold fields existed.
# sdxl_base.md and the inline card were re-taken when an unambiguous bare self-reference became EXPLICIT: the only
# changes are those statements' standing (interpolated -> known) and rule token (sole-artifact -> sole-self).
BASELINE = {
    "glm47_flash.md": "b16ecd2669cd9c2c",
    "gpt_oss_mxfp4.md": "8e6f37c34f4056a4",
    "gpt_oss_quant_table.md": "31742e91066529ca",
    "huihui_vl_gguf.md": "413a660eb77cd5d3",
    "llama33_awq.md": "212a210cdb8366ae",
    "phi4_mini_merge.md": "15ee319731d8f823",
    "qwen3_embedding_unsloth.md": "bb84c97724432223",
    "rlm_qwen3.md": "dc7a22d91801eb25",
    "sdxl_base.md": "2ec4043c196dba4a",
}
INLINE_BASELINE = "1867b77c5b330596"


def _digest(reading: CardReading) -> str:
    text = repr(
        (
            reading.statements,
            reading.relations,
            reading.residuals,
            reading.reader_version,
        )
    )
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _functions_of(reading: CardReading, record_id: str) -> tuple[tuple[str, ...], str]:
    return reading.context_functions[reading.governing_context[record_id]]


def test_default_construction_is_empty_and_unaffected() -> None:
    bare = CardReading(statements=(), relations=(), residuals=(), reader_version="x")
    assert bare.governing_context == {}
    assert bare.context_functions == {}
    assert bare == CardReading(
        (), (), (), "x", {"a": "b"}, {}
    )  # the scaffold is not part of a reading's identity
    assert hash(bare) == hash(CardReading((), (), (), "x", {"a": "b"}, {}))


def test_body_statements_resolve_to_their_region_function_and_standing() -> None:
    reading = read_semantic_card(CARD, MODEL)
    capability = [s for s in reading.statements if s.id.startswith("stmt:capability:")]
    limited = [s for s in reading.statements if s.id.startswith("s:limited_by:")]
    assert capability
    assert limited
    for statement in capability:
        assert _functions_of(reading, statement.id) == (("CAPABILITY",), "EXPLICIT")
    for statement in limited:
        assert _functions_of(reading, statement.id) == (("LIMITATIONS",), "EXPLICIT")
    for relation in reading.relations:
        assert _functions_of(reading, relation.id)[0] == ("LIMITATIONS",)


def test_every_context_is_described_in_canonical_function_order() -> None:
    for path in sorted(FIXTURES.glob("*.md")):
        reading = read_semantic_card(path.read_text(), MODEL)
        assert reading.context_functions
        for functions, standing in reading.context_functions.values():
            assert standing in STANDINGS
            assert list(functions) == sorted(functions, key=FUNCTIONS.index)
        for record_id, context_id in reading.governing_context.items():
            assert context_id in reading.context_functions, record_id


def test_a_record_with_no_governing_context_is_absent_not_an_error() -> None:
    text = "---\nbase_model: org/Base-7B\n---\n" + CARD
    reading = read_semantic_card(text, MODEL)
    front = {s.id for s in read_frontmatter(text)}
    assert front
    for ident in front:
        assert ident not in reading.governing_context
    assert reading.governing_context.get("no-such-record") is None
    empty = read_semantic_card("", MODEL)
    assert empty.governing_context == {}


def test_governing_context_covers_every_body_statement_relation_and_residual() -> None:
    for path in sorted(FIXTURES.glob("*.md")):
        text = path.read_text()
        reading = read_semantic_card(text, MODEL)
        front = {s.id for s in read_frontmatter(text)}
        for statement in reading.statements:
            if statement.id not in front:
                assert statement.id in reading.governing_context, (
                    path.name,
                    statement.id,
                )
        for relation in reading.relations:
            assert relation.id in reading.governing_context, (path.name, relation.id)


def test_the_scaffold_is_deterministic() -> None:
    first = read_semantic_card(CARD, MODEL)
    second = read_semantic_card(CARD, MODEL)
    assert first.governing_context == second.governing_context
    assert first.context_functions == second.context_functions


@pytest.mark.parametrize("name", sorted(BASELINE))
def test_pre_existing_fields_are_unchanged_on_fixture_cards(name: str) -> None:
    reading = read_semantic_card((FIXTURES / name).read_text(), MODEL)
    assert _digest(reading) == BASELINE[name]


def test_pre_existing_fields_are_unchanged_on_the_sample_card() -> None:
    reading = read_semantic_card(CARD, MODEL)
    assert _digest(reading) == INLINE_BASELINE
