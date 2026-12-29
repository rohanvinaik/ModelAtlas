"""Tests for the structural regions: model_atlas.cards.regions."""

from __future__ import annotations

from model_atlas.cards.regions import Region
from model_atlas.cards.structure import CardStructure, read_structure


def _kinds(structure: CardStructure) -> list[str]:
    return [region.kind for region in structure.regions]


def _region(structure: CardStructure, ident: str) -> Region:
    (found,) = [region for region in structure.regions if region.id == ident]
    return found


def _intro(structure: CardStructure, region: Region) -> list[str]:
    return [structure.observations[a.block].text[a.span[0] : a.span[1]] for a in region.introducer]


def test_front_matter_is_a_region_of_its_own() -> None:
    structure = read_structure("---\nk: v\n---\n# T\n")
    front = _region(structure, "front-matter")
    assert (front.kind, front.extent, front.span, front.enclosing_sections) == ("FRONT_MATTER", (0, 1), (0, 13), ())


def test_a_heading_section_runs_to_the_next_heading_of_its_level_or_above() -> None:
    structure = read_structure("# A\n## B\ntext\n### C\nmore\n## D\nlast\n# E\n")
    assert [(r.id, r.extent) for r in structure.regions if r.kind == "NATIVE_SECTION"] == [
        ("section:0", (0, 7)),
        ("section:1", (1, 5)),
        ("section:3", (3, 5)),
        ("section:5", (5, 7)),
        ("section:7", (7, 8)),
    ]
    assert _intro(structure, _region(structure, "section:3")) == ["C"]


def test_sections_enclose_what_they_hold_outermost_first() -> None:
    structure = read_structure("# A\n## B\ntext\n### C\n- x\n")
    assert _region(structure, "section:1").enclosing_sections == ("section:0",)
    assert _region(structure, "region:list:4").enclosing_sections == ("section:0", "section:1", "section:3")
    assert _region(structure, "section:0").enclosing_sections == ()


def test_a_list_is_introduced_by_the_heading_a_bold_line_or_a_colon_line_before_it() -> None:
    for card, expected in [
        ("## Supported inputs\n- Text\n", ["Supported inputs"]),
        ("**Default Settings**\n- a\n", ["Default Settings"]),
        ("Supported inputs:\n- a\n", ["Supported inputs:"]),
        ("Some text\n- a\n", []),
    ]:
        structure = read_structure(card)
        (region,) = [r for r in structure.regions if r.kind == "LIST"]
        assert _intro(structure, region) == expected


def test_a_list_right_after_another_list_is_not_introduced_by_its_last_item() -> None:
    structure = read_structure("- a:\n- b:\n\n* c\n")
    lists = [r for r in structure.regions if r.kind == "LIST"]
    assert [_intro(structure, r) for r in lists] == [[], []]


def test_a_nested_list_is_introduced_by_its_parent_item_when_that_ends_in_a_colon() -> None:
    structure = read_structure("- Install:\n  - pip\n  - uv\n")
    nested = _region(structure, "region:list:1")
    assert _intro(structure, nested) == ["Install:"]


def test_a_run_of_lists_is_a_region_and_a_table_a_region() -> None:
    structure = read_structure("Models:\n- a\n* b\n\nResults\n\n| x |\n|---|\n| 1 |\n")
    run = _region(structure, "region:run:1")
    assert (run.kind, run.groups, run.extent) == ("LIST_RUN", ("list:1", "list:2"), (1, 3))
    assert _intro(structure, run) == ["Models:"]
    table = _region(structure, "region:table:4")
    assert (table.kind, table.groups, table.extent) == ("TABLE", ("table:4",), (4, 5))
    assert _intro(structure, table) == []  # "Results" is plain text, not a lead-in


def test_a_code_fence_is_a_region_introduced_by_a_colon_line() -> None:
    structure = read_structure("## Use\nthen run:\n\n```sh\nx\n```\n")
    code = _region(structure, "code:2")
    assert (code.kind, code.extent) == ("CODE", (2, 3))
    assert _intro(structure, code) == ["then run:"]
    assert code.enclosing_sections == ("section:0",)


def test_a_lead_in_item_is_a_region_covering_the_item_and_what_is_nested_in_it() -> None:
    card = "- **Developed by:** itsbohara\n- **License:** mit\n  - nested\n- plain item\n- key: value\n"
    structure = read_structure(card)
    intros = [r for r in structure.regions if r.kind == "ITEM_INTRODUCTION"]
    assert [(r.id, r.extent, _intro(structure, r)) for r in intros] == [
        ("item-introduction:list:0:0", (0, 1), ["Developed by:"]),
        ("item-introduction:list:0:1", (1, 3), ["License:"]),
        ("item-introduction:list:0:4", (4, 5), ["key:"]),
    ]
    assert intros[1].item is not None and (intros[1].item.group, intros[1].item.block) == ("list:0", 1)


def test_a_colon_inside_quotes_brackets_parentheses_or_code_is_no_lead_in() -> None:
    card = '- "a: b" c\n- (a: b) c\n- [a: b] c\n- `a: b` c\n- a:b\n- 1: x\n- a:\n'
    structure = read_structure(card)
    assert [r for r in structure.regions if r.kind == "ITEM_INTRODUCTION"] == []


def test_a_fully_bold_single_block_item_has_no_lead_in_but_a_bold_prefix_ending_in_a_stop_does() -> None:
    structure = read_structure("- **Only bold**\n- **Note.** then text\n")
    intros = [r for r in structure.regions if r.kind == "ITEM_INTRODUCTION"]
    assert [_intro(structure, r) for r in intros] == [["Note."]]


def test_a_bold_line_that_introduces_nothing_else_is_a_styled_section() -> None:
    card = "## H\n\n**Standalone label**\n\ntext\n\n**Next label**\n\nmore\n## J\n"
    structure = read_structure(card)
    styled = [r for r in structure.regions if r.kind == "STYLED_SECTION"]
    assert [(r.id, r.extent) for r in styled] == [("styled-section:1", (1, 3)), ("styled-section:3", (3, 5))]
    assert styled[0].enclosing_sections == ("section:0",)


def test_a_bold_line_that_introduces_a_list_is_its_introducer_not_a_styled_section() -> None:
    structure = read_structure("**Settings**\n- a\n")
    assert "STYLED_SECTION" not in _kinds(structure)


def test_a_bold_item_or_inline_bold_is_no_styled_section() -> None:
    structure = read_structure("- **x**\n\nsome **bold** text\n")
    assert "STYLED_SECTION" not in _kinds(structure)


def test_every_region_span_is_the_card_range_of_its_blocks() -> None:
    card = "---\nk: v\n---\n# A\n\n- a\n- b\n\n```\nx\n```\n"
    structure = read_structure(card)
    for region in structure.regions:
        first, last = region.extent
        assert region.span == (structure.blocks[first].span[0], structure.blocks[last - 1].span[1])


def test_regions_are_sorted_by_extent_kind_and_id() -> None:
    structure = read_structure("# A\n- a\n- b\n")
    keys = [(*r.extent, r.kind, r.id) for r in structure.regions]
    assert keys == sorted(keys)


def test_an_empty_card_has_no_regions() -> None:
    assert read_structure("").regions == ()
