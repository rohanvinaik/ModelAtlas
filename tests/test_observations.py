"""Tests for the block observations: model_atlas.cards.observations."""

from __future__ import annotations

import pytest

from model_atlas.cards.blocks import split_card
from model_atlas.cards.observations import Observation, read_observations


def _observe(card: str) -> tuple[Observation, ...]:
    return read_observations(card, split_card(card))


def test_a_heading_shows_its_text_without_hashes_and_a_closing_run() -> None:
    observations = _observe("## Model Details ##\n#### C# notes\n")
    assert [o.text for o in observations] == ["Model Details", "C# notes"]
    assert [o.heading_level for o in observations] == [2, 4]


def test_an_item_shows_its_text_without_its_marker_and_a_bold_lead_in_is_a_mark() -> None:
    card = "- **Developed by:** itsbohara\n"
    (item,) = _observe(card)
    assert item.text == "Developed by: itsbohara"
    assert [(item.text[p.span[0] : p.span[1]], p.emphasis) for p in item.pieces] == [
        ("Developed by:", ("strong",)),
        (" itsbohara", ()),
    ]
    assert card[slice(*item.source_span(0, 13))] == "Developed by:"
    assert item.source_span(0, 13) == (4, 17)


def test_a_wrapped_item_and_a_quote_lose_their_line_markers_and_keep_a_newline() -> None:
    observations = _observe("- one\n  two\n\n> a\n> b\n")
    assert [o.text for o in observations] == ["one\ntwo", "a\nb"]
    assert [o.kind for o in observations] == ["ITEM", "QUOTE"]


def test_paragraph_lines_lose_their_surrounding_whitespace() -> None:
    (prose,) = _observe("  one  \n two\n")
    assert prose.text == "one\ntwo"


def test_a_code_block_shows_the_lines_between_its_fences_exactly() -> None:
    card = "```python\n# comment\n**not bold**\n\n```\n"
    (code,) = _observe(card)
    assert code.text == "# comment\n**not bold**\n"
    assert not any(p.emphasis for p in code.pieces)


def test_an_unclosed_code_fence_shows_every_line_after_the_opener() -> None:
    (code,) = _observe("```\nx\ny")
    assert code.text == "x\ny"


def test_front_matter_shows_its_yaml_and_a_comment_its_inner_text() -> None:
    header, comment = _observe("---\ntitle: x\nbase_model: y\n---\n<!-- note\nmore -->\n")
    assert header.kind == "HEADER" and header.text == "title: x\nbase_model: y"
    assert comment.kind == "COMMENT" and comment.text == " note\nmore "


def test_a_table_block_shows_its_rows_exactly() -> None:
    card = "| a | **b** |\n|---|---|\n"
    (table,) = _observe(card)
    assert table.text == "| a | **b** |\n|---|---|"


def test_every_piece_of_every_observation_carries_its_exact_source() -> None:
    card = (
        "---\nk: v\n---\n# **Title** [x](u)\n\n- a *b*\n  wrapped `c`\n> q **r**\n\n"
        "```\nz\n```\n| a | b |\n|---|---|\n"
    )
    for observation in _observe(card):
        covered = 0
        for piece in observation.pieces:
            assert card[piece.source[0] : piece.source[1]] == observation.text[piece.span[0] : piece.span[1]]
            covered += piece.span[1] - piece.span[0]
        assert covered == len(observation.text)


def test_source_span_maps_a_visible_range_to_the_card() -> None:
    card = "- see [the docs](u) now\n"
    (item,) = _observe(card)
    assert item.text == "see the docs now"
    assert card[slice(*item.source_span(4, 12))] == "the docs"
    assert item.source_span(0, 3) == (2, 5)
    assert item.source_span(len(item.text), len(item.text)) == (item.content[1],) * 2


def test_an_empty_range_maps_to_a_point_and_an_outside_index_raises() -> None:
    (item,) = _observe("- abc\n")
    assert item.source_span(1, 1) == (3, 3)
    with pytest.raises(IndexError):
        item.source_offset(99)


def test_list_context_nests_and_names_the_list_of_each_enclosing_item() -> None:
    observations = _observe("- a\n  - b\n    - c\n  - d\n- e\n")
    assert [o.item_path for o in observations] == [(0,), (0, 1), (0, 1, 2), (0, 3), (4,)]
    assert [o.list_path for o in observations] == [(0,), (0, 1), (0, 1, 2), (0, 1), (0,)]


def test_a_paragraph_closes_a_list_and_a_blank_line_does_not() -> None:
    observations = _observe("- a\n\n- b\n\npara\n\n- c\n")
    assert [o.list_path for o in observations] == [(0,), (0,), (), (3,)]


def test_a_change_of_bullet_or_ordered_delimiter_starts_another_list() -> None:
    observations = _observe("- a\n* b\n1. c\n2) d\n")
    assert [o.list_path for o in observations] == [(0,), (1,), (2,), (3,)]


def test_a_block_inside_an_item_has_the_item_in_its_path_but_is_not_one() -> None:
    observations = _observe("- a\n\n  para\n  ```\n  x\n  ```\n- b\n")
    assert [(o.kind, o.item_path) for o in observations] == [
        ("ITEM", (0,)),
        ("PROSE", (0,)),
        ("CODE", (0,)),
        ("ITEM", (3,)),
    ]
    assert observations[1].list_path == (0,)
