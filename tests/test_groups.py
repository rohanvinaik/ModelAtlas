"""Tests for the list and table groups: model_atlas.cards.groups."""

from __future__ import annotations

from model_atlas.cards.groups import Group, Run
from model_atlas.cards.structure import read_structure


def _groups(card: str) -> tuple[tuple[Group, ...], tuple[Run, ...]]:
    structure = read_structure(card)
    return structure.groups, structure.runs


def test_a_list_has_its_items_markers_and_extent() -> None:
    groups, runs = _groups("## Supported inputs\n- Text\n- Images\n- Audio\n")
    (group,) = groups
    assert (group.id, group.kind, group.tag, group.node, group.extent) == ("list:1", "LIST", "unordered", 1, (1, 4))
    assert [(item.block, item.marker, item.blocks) for item in group.items] == [
        (1, "-", (1,)),
        (2, "-", (2,)),
        (3, "-", (3,)),
    ]
    assert (group.parent, group.parent_item, group.table) == (None, None, None)
    assert runs == ()


def test_an_ordered_list_is_tagged_ordered() -> None:
    (group,), _ = _groups("1. a\n2. b\n")
    assert group.tag == "ordered"


def test_a_nested_list_names_its_parent_group_and_parent_item() -> None:
    groups, _ = _groups("- a\n  - b\n  - c\n- d\n")
    assert [group.id for group in groups] == ["list:0", "list:1"]
    outer, inner = groups
    assert outer.extent == (0, 4)
    assert [item.block for item in outer.items] == [0, 3]
    assert (inner.parent, inner.parent_item, inner.extent) == ("list:0", 0, (1, 3))
    assert [item.block for item in inner.items] == [1, 2]


def test_the_blocks_inside_an_item_are_its_direct_blocks_and_nested_lists_are_not() -> None:
    card = "- a\n\n  para\n  ```\n  x\n  ```\n  - n\n- b\n"
    groups, _ = _groups(card)
    outer, inner = groups
    assert [(item.block, item.blocks) for item in outer.items] == [(0, (0, 1, 2)), (4, (4,))]
    assert (inner.id, inner.parent_item, inner.extent) == ("list:3", 0, (3, 4))
    assert outer.extent == (0, 5)


def test_a_table_is_a_group_with_its_table_and_no_items() -> None:
    groups, _ = _groups("# T\n| a | b |\n|---|---|\n| 1 | 2 |\n")
    (group,) = groups
    assert (group.id, group.kind, group.tag, group.extent, group.items) == ("table:1", "TABLE", "table", (1, 2), ())
    assert group.table is not None and group.table.id == "table:1"
    assert [c.text for c in group.table.rows[1].cells] == ["1", "2"]


def test_a_table_inside_a_list_item_names_that_item() -> None:
    structure = read_structure("- a\n\n  | x |\n  |---|\n  | 1 |\n")
    list_group, table_group = structure.groups
    assert (table_group.id, table_group.parent, table_group.parent_item) == ("table:1", "list:0", 0)
    assert [item.blocks for item in list_group.items] == [(0, 1)]
    assert table_group.table is not None
    assert [c.text for row in table_group.table.rows for c in row.cells] == ["x", "1"]


def test_lists_that_follow_each_other_with_a_changed_bullet_form_a_run() -> None:
    groups, runs = _groups("- a\n- b\n* c\n* d\n")
    assert [group.id for group in groups] == ["list:0", "list:2"]
    (run,) = runs
    assert (run.id, run.groups, run.extent) == ("run:0", ("list:0", "list:2"), (0, 4))


def test_lists_with_a_block_between_them_are_no_run() -> None:
    _, runs = _groups("- a\n\ntext\n\n* b\n")
    assert runs == ()


def test_lists_of_different_tags_are_no_run() -> None:
    _, runs = _groups("- a\n1. b\n")
    assert runs == ()


def test_nested_runs_are_found_under_their_own_parent() -> None:
    groups, runs = _groups("- p\n  - a\n  * b\n- q\n")
    assert [run.groups for run in runs] == [("list:1", "list:2")]
    assert runs[0].extent == (1, 3)


def test_a_card_with_no_list_or_table_has_no_groups() -> None:
    assert _groups("plain\n") == ((), ())
