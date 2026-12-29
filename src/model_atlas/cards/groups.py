r"""Groups: the lists and tables of a card, recovered from the blocks (the Story Engine's source_groups).

`read_groups(card, blocks, observations)` returns the card's groups and the runs they form.

A `Group` is one list or one table, with an id, a place in the group nesting, and its members:
- LIST: a list of ITEM blocks (`observations` says which items form one list). Its id is `list:<n>`, `n` the block
  index of its first item. `tag` is "ordered" or "unordered". `items` are its items in order; each `GroupItem`
  holds the item's block, its marker, and its direct blocks: the ITEM block, then the non-item blocks that sit
  inside the item itself (a code fence or a paragraph under it) but in none of its nested lists. A list nested
  under an item has that item's list as `parent` and the item's block as `parent_item`.
- TABLE: one TABLE block, read into a `tables.Table`. Its id is `table:<n>`, `tag` is "table" and `items` is empty.
  A table inside a list item has that item's list as `parent` and the item's block as `parent_item`.
`extent` is the half-open range of block indices the group covers, nested lists and the blocks inside items
included.

A `Run` is two or more lists that follow one another with no block between, under the same parent and with the same
tag: lists that only a change of bullet character separates. `extent` is the range they cover together.

The Story Engine's literal lists (list markers typed as characters inside text) and fragment lists have no
counterpart: a markdown list marker always starts a block, so every list is a native one.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `blocks`, `observations`
and `tables`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block
from .observations import Observation
from .tables import Table, read_table


@dataclass(frozen=True)
class GroupItem:
    """One item of a list: its ITEM block, its marker and its direct blocks (the ITEM block first)."""

    block: int
    marker: str
    blocks: tuple[int, ...]


@dataclass(frozen=True)
class Group:
    """One list or one table. The module docstring says what each field holds."""

    id: str
    kind: str
    tag: str
    node: int
    parent: str | None
    parent_item: int | None
    extent: tuple[int, int]
    items: tuple[GroupItem, ...] = ()
    table: Table | None = None


@dataclass(frozen=True)
class Run:
    """Lists that follow one another: the ids of the groups, in order, and the range of blocks they cover."""

    id: str
    groups: tuple[str, ...]
    extent: tuple[int, int]


def read_groups(
    card: str, blocks: list[Block], observations: tuple[Observation, ...]
) -> tuple[tuple[Group, ...], tuple[Run, ...]]:
    """The groups of the card, in order of their first block, and its runs."""
    members: dict[int, list[int]] = {}  # a list id -> the ITEM blocks of the list
    direct: dict[int, list[int]] = {}  # an item block -> the non-item blocks directly inside it
    covered: dict[int, list[int]] = {}  # a list id -> every block in the list
    groups: list[Group] = []
    for index, observation in enumerate(observations):
        for list_id in observation.list_path:
            covered.setdefault(list_id, []).append(index)
        if observation.kind == "ITEM":
            members.setdefault(observation.list_path[-1], []).append(index)
        elif observation.item_path:
            direct.setdefault(observation.item_path[-1], []).append(index)
    for list_id, items in members.items():
        first = observations[list_id]
        depth = len(first.item_path)
        groups.append(
            Group(
                id=f"list:{list_id}",
                kind="LIST",
                tag="ordered" if blocks[list_id].marker[0].isdigit() else "unordered",
                node=list_id,
                parent=f"list:{first.list_path[depth - 2]}" if depth > 1 else None,
                parent_item=first.item_path[depth - 2] if depth > 1 else None,
                extent=(covered[list_id][0], covered[list_id][-1] + 1),
                items=tuple(
                    GroupItem(item, blocks[item].marker, (item, *direct.get(item, ())))
                    for item in items
                ),
            )
        )
    for index, block in enumerate(blocks):
        if block.kind != "TABLE":
            continue
        path = observations[index].item_path
        groups.append(
            Group(
                id=f"table:{index}",
                kind="TABLE",
                tag="table",
                node=index,
                parent=f"list:{observations[index].list_path[-1]}" if path else None,
                parent_item=path[-1] if path else None,
                extent=(index, index + 1),
                table=read_table(card, index, block),
            )
        )
    groups.sort(key=lambda group: group.node)
    return tuple(groups), _runs(groups)


def _runs(groups: list[Group]) -> tuple[Run, ...]:
    """The runs of two or more lists that follow one another under one parent with one tag."""
    siblings: dict[tuple[str | None, int | None], list[Group]] = {}
    for group in groups:
        if group.kind == "LIST":
            siblings.setdefault((group.parent, group.parent_item), []).append(group)
    runs: list[Run] = []
    for lists in siblings.values():
        current: list[Group] = []
        for group in sorted(lists, key=lambda g: g.extent):
            if current and not _follows(current[-1], group):
                _close_run(runs, current)
                current = []
            current.append(group)
        _close_run(runs, current)
    return tuple(sorted(runs, key=lambda run: run.extent))


def _follows(before: Group, after: Group) -> bool:
    """Whether the list `after` begins where the list `before` ends, as a sibling with the same tag."""
    return (
        after.extent[0] == before.extent[1]
        and after.parent == before.parent
        and after.parent_item == before.parent_item
        and after.tag == before.tag
    )


def _close_run(runs: list[Run], current: list[Group]) -> None:
    """Append the run that `current` makes, when it holds at least two lists."""
    if len(current) >= 2:
        runs.append(
            Run(
                id=f"run:{current[0].node}",
                groups=tuple(group.id for group in current),
                extent=(current[0].extent[0], current[-1].extent[1]),
            )
        )
