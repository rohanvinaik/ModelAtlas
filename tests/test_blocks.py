"""Tests for the markdown block reader: model_atlas.cards.blocks.

Hand-written from the T-D1 checks and the ratified split_card rules. Detective pins line_role
separately, under tests/detective.
"""

from __future__ import annotations

from model_atlas.cards.blocks import BLOCK_KINDS, Block, line_role, split_card


def test_fence_opener_is_fence() -> None:
    assert line_role("```python", False) == "FENCE"


def test_tilde_line_is_fence_as_opener_and_as_closing_candidate() -> None:
    assert line_role("~~~", False) == "FENCE"
    assert line_role("~~~", True) == "FENCE"


def test_atx_heading_is_heading() -> None:
    assert line_role("# Title", False) == "HEADING"


def test_heading_inside_code_fence_is_text() -> None:
    assert line_role("# Title", True) == "TEXT"


def test_dash_item_is_item() -> None:
    assert line_role("- item", False) == "ITEM"


def test_pipe_line_is_table_row() -> None:
    assert line_role("| a | b |", False) == "TABLE_ROW"


def test_greater_than_line_is_quote() -> None:
    assert line_role("> quote", False) == "QUOTE"


def test_empty_line_is_blank() -> None:
    assert line_role("", False) == "BLANK"


def test_bare_dashes_is_front_matter_fence() -> None:
    assert line_role("---", False) == "FRONT_MATTER_FENCE"


def _kinds(blocks: list[Block]) -> list[str]:
    return [block.kind for block in blocks]


def test_empty_text_has_no_blocks() -> None:
    assert split_card("") == []


def test_front_matter_is_the_first_header_block() -> None:
    blocks = split_card("---\ntitle: x\n---\n# Title\n")
    assert _kinds(blocks) == ["HEADER", "HEADING"]
    assert blocks[0].text == "---\ntitle: x\n---\n"
    assert blocks[0].path == ()


def test_a_leading_byte_order_mark_is_dropped_before_front_matter() -> None:
    body = "---\ntitle: x\n---\n# Title\n"
    blocks = split_card("\ufeff" + body)
    assert blocks == split_card(body)
    assert _kinds(blocks) == ["HEADER", "HEADING"]
    assert blocks[0].text == "---\ntitle: x\n---\n"


def test_only_one_leading_byte_order_mark_is_dropped() -> None:
    blocks = split_card("\ufeff\ufeff# A\n")
    assert _kinds(blocks) == ["PROSE"]
    assert blocks[0].text == "\ufeff# A\n"
    assert split_card("\ufeff") == []


def test_fenced_code_is_one_block_and_a_hash_inside_it_is_not_a_heading() -> None:
    text = "```python\n# comment\n- item\n\n```\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_tilde_fenced_code_is_one_block_and_a_hash_inside_it_is_not_a_heading() -> None:
    text = "~~~python\n# not a heading\n~~~\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_a_hash_inside_a_tilde_fence_does_not_shift_later_paths() -> None:
    blocks = split_card("# A\n~~~\n# x\n~~~\ntext\n")
    assert [(block.kind, block.path) for block in blocks] == [
        ("HEADING", ()),
        ("CODE", (0,)),
        ("PROSE", (0,)),
    ]


def test_a_backtick_line_does_not_close_a_tilde_fence() -> None:
    text = "~~~\n```\n# x\n~~~\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_a_tilde_line_does_not_close_a_backtick_fence() -> None:
    text = "```\n~~~\n# x\n```\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_a_tilde_closer_needs_at_least_the_opener_length() -> None:
    text = "~~~~\n~~~\n# x\n~~~~\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_crlf_text_splits_with_exact_terminated_spans() -> None:
    blocks = split_card("---\r\ntitle: x\r\n---\r\n# Title\r\nBody\r\n")
    assert _kinds(blocks) == ["HEADER", "HEADING", "PROSE"]
    assert [block.text for block in blocks] == [
        "---\r\ntitle: x\r\n---\r\n",
        "# Title\r\n",
        "Body\r\n",
    ]


def test_heading_level_is_its_depth() -> None:
    blocks = split_card("## Sub\n")
    assert _kinds(blocks) == ["HEADING"]
    assert blocks[0].level == 2


def test_table_is_one_block() -> None:
    text = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["TABLE"]
    assert blocks[0].text == text


def test_every_span_is_the_exact_source_slice_and_spans_do_not_overlap() -> None:
    text = (
        "---\nk: v\n---\n# H\n\nPara one\nstill para\n- i1\n- i2\n"
        "```\ncode # x\n```\n> q\n| t |\r\n"
    )
    blocks = split_card(text)
    assert _kinds(blocks) == [
        "HEADER",
        "HEADING",
        "PROSE",
        "ITEM",
        "ITEM",
        "CODE",
        "QUOTE",
        "TABLE",
    ]
    for block in blocks:
        assert block.text == text[block.span[0] : block.span[1]]
        assert block.kind in BLOCK_KINDS
    for before, after in zip(blocks, blocks[1:]):
        assert before.span[1] <= after.span[0]


def test_a_block_before_the_first_heading_has_an_empty_path() -> None:
    blocks = split_card("intro\n# A\n")
    assert [(block.kind, block.path) for block in blocks] == [("PROSE", ()), ("HEADING", ())]


def test_path_lists_the_enclosing_headings_outermost_first() -> None:
    blocks = split_card("# A\n## B\ntext\n# C\nmore\n")
    assert [(block.kind, block.path) for block in blocks] == [
        ("HEADING", ()),
        ("HEADING", (0,)),
        ("PROSE", (0, 1)),
        ("HEADING", ()),
        ("PROSE", (3,)),
    ]


def test_thematic_break_ends_a_block_and_emits_nothing() -> None:
    blocks = split_card("a\n---\nb\n")
    assert _kinds(blocks) == ["PROSE", "PROSE"]
    assert [block.text for block in blocks] == ["a\n", "b\n"]


def test_unclosed_leading_fence_is_body_not_front_matter() -> None:
    blocks = split_card("---\ntitle: x\n# T\n")
    assert _kinds(blocks) == ["PROSE", "HEADING"]
    assert [block.text for block in blocks] == ["title: x\n", "# T\n"]


def test_unclosed_code_fence_runs_to_the_end_of_the_text() -> None:
    text = "```\ncode\n# x"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_an_unclosed_tilde_fence_runs_to_the_end_of_the_text() -> None:
    text = "~~~\ncode\n# x"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_a_shorter_backtick_line_does_not_close_a_longer_fence() -> None:
    text = "````\n```\n# x\n````\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["CODE"]
    assert blocks[0].text == text


def test_each_list_item_is_its_own_block() -> None:
    blocks = split_card("- a\n- b\n")
    assert _kinds(blocks) == ["ITEM", "ITEM"]
    assert [block.text for block in blocks] == ["- a\n", "- b\n"]


def test_consecutive_quote_lines_form_one_block() -> None:
    assert _kinds(split_card("> a\n> b\n")) == ["QUOTE"]


def test_whitespace_only_lines_produce_no_block() -> None:
    assert _kinds(split_card("# A\n   \n\t\n")) == ["HEADING"]


# --- the rebuilt structure reader: list items, nesting, wrapped items, indented fences, comments, tables ---


def test_every_bullet_and_ordered_marker_opens_an_item_with_its_marker() -> None:
    blocks = split_card("- a\n* b\n+ c\n1. d\n2) e\n")
    assert _kinds(blocks) == ["ITEM"] * 5
    assert [block.marker for block in blocks] == ["-", "*", "+", "1.", "2)"]


def test_a_marker_without_a_following_space_is_not_an_item() -> None:
    assert _kinds(split_card("-a\n+1 point\n**bold**\n")) == ["PROSE"]


def test_an_indented_item_is_one_level_deeper_and_a_sibling_is_not() -> None:
    blocks = split_card("- a\n  - b\n    - c\n  - d\n- e\n")
    assert [(block.kind, block.depth) for block in blocks] == [("ITEM", d) for d in (0, 1, 2, 1, 0)]


def test_a_wrapped_item_line_belongs_to_the_item_above_it() -> None:
    text = "- a\n  wrapped\n- b\nplain\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["ITEM", "ITEM", "PROSE"]
    assert blocks[0].text == "- a\n  wrapped\n"


def test_an_unindented_line_after_an_item_is_a_paragraph_of_its_own() -> None:
    assert _kinds(split_card("- a\nnot wrapped\n")) == ["ITEM", "PROSE"]


def test_items_split_by_a_blank_line_stay_open_and_a_paragraph_closes_the_list() -> None:
    blocks = split_card("- a\n\n- b\n\npara\n\n  - c\n")
    assert [(block.kind, block.depth) for block in blocks] == [
        ("ITEM", 0),
        ("ITEM", 0),
        ("PROSE", 0),
        ("ITEM", 0),
    ]


def test_a_paragraph_indented_under_an_item_sits_inside_it() -> None:
    blocks = split_card("- a\n\n  para\n- b\n")
    assert [(block.kind, block.depth) for block in blocks] == [("ITEM", 0), ("PROSE", 1), ("ITEM", 0)]


def test_a_thematic_break_closes_every_list_and_emits_nothing() -> None:
    blocks = split_card("- a\n  - b\n***\n  - c\n* * *\n- - -\n___\n")
    assert [(block.kind, block.depth) for block in blocks] == [("ITEM", 0), ("ITEM", 1), ("ITEM", 0)]


def test_an_ordered_line_that_does_not_count_from_one_cannot_interrupt_a_paragraph() -> None:
    blocks = split_card("born in\n2019. Then moved\n1. real item\n")
    assert _kinds(blocks) == ["PROSE", "ITEM"]
    assert blocks[0].text == "born in\n2019. Then moved\n"


def test_an_indented_fence_is_code_with_its_info_string_and_its_depth() -> None:
    text = "1. run\n   ```sh title\n   # not a heading\n   ```\nafter\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["ITEM", "CODE", "PROSE"]
    assert (blocks[1].info, blocks[1].depth) == ("sh title", 1)
    assert blocks[1].text == "   ```sh title\n   # not a heading\n   ```\n"


def test_a_backtick_fence_whose_line_holds_another_backtick_is_text() -> None:
    assert _kinds(split_card("```a`b\n")) == ["PROSE"]
    assert line_role("```a`b", False) == "TEXT"
    assert line_role("~~~a`b", False) == "FENCE"


def test_an_html_comment_is_one_block_and_hides_what_looks_like_structure() -> None:
    text = "<!-- generated\n# not a heading\n- not an item\n-->\n# Real\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["COMMENT", "HEADING"]
    assert blocks[0].text == "<!-- generated\n# not a heading\n- not an item\n-->\n"
    assert blocks[1].path == ()


def test_an_unclosed_comment_runs_to_the_end_and_a_one_line_comment_is_one_line() -> None:
    assert _kinds(split_card("<!-- never\n# x\n")) == ["COMMENT"]
    assert _kinds(split_card("<!-- one -->\ntext\n")) == ["COMMENT", "PROSE"]


def test_a_table_without_a_leading_pipe_is_one_table_block() -> None:
    text = "a | b\n--- | ---\n1 | 2\n3 | 4\n\nplain\n"
    blocks = split_card(text)
    assert _kinds(blocks) == ["TABLE", "PROSE"]
    assert blocks[0].text == "a | b\n--- | ---\n1 | 2\n3 | 4\n"


def test_a_line_with_a_pipe_but_no_delimiter_row_under_it_is_prose() -> None:
    assert _kinds(split_card("a | b\nplain\n")) == ["PROSE"]


def test_a_table_header_after_a_paragraph_line_ends_that_paragraph() -> None:
    blocks = split_card("intro\na | b\n--- | ---\n1 | 2\n")
    assert _kinds(blocks) == ["PROSE", "TABLE"]


def test_headings_allow_a_little_indent_and_an_empty_heading_is_a_heading() -> None:
    blocks = split_card("  ## Two\n#\n####### seven\n")
    assert [(block.kind, block.level) for block in blocks] == [("HEADING", 2), ("HEADING", 1), ("PROSE", 0)]


def test_a_closing_fence_may_be_indented() -> None:
    blocks = split_card("```\ncode\n  ```\ntext\n")
    assert _kinds(blocks) == ["CODE", "PROSE"]


def test_the_new_roles() -> None:
    assert line_role("  - nested", False) == "ITEM"
    assert line_role("1) x", False) == "ITEM"
    assert line_role("* * *", False) == "BREAK"
    assert line_role("<!-- c", False) == "COMMENT"
    assert line_role("   ```py", False) == "FENCE"
    assert line_role("  ```", True) == "FENCE"
