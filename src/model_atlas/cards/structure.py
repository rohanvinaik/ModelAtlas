r"""Structure: the markdown structure reader of a model card, blocks to regions in one call.

`read_structure(card_text)` reads a card into a `CardStructure`, the Story Engine's source structure chain
(source_structure -> source_blocks -> source_observations -> source_groups -> source_regions) carried over to
markdown, YAML front matter, tables and code fences:

1. `blocks.split_card`: the blocks, with their exact spans and the headings that enclose them.
2. `observations.read_observations`: each block's visible text, its pieces and its list context.
3. `groups.read_groups`: the lists and tables (with row, column, header and cell identities) and the runs.
4. `regions.read_regions`: the sections, lists, tables, code fences and lead-in items the structure sets apart.

One leading byte order mark is dropped first, as `split_card` does; `text` is the text every span indexes. The
reading is deterministic and total: any text gives a structure, and the structure invents nothing, so the card's
usage sections, download instructions and code fences are kept as blocks and regions whatever they say.

The structure reads no meaning. It holds no subject, polarity or predicate; those are the channel readers'.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`blocks`, `groups`, `observations` and `regions`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block, split_card
from .groups import Group, Run, read_groups
from .observations import Observation, read_observations
from .regions import Region, read_regions

_BOM = "\ufeff"


@dataclass(frozen=True)
class CardStructure:
    """The structure of one card. `text` is the card text (one leading BOM dropped) that every span indexes."""

    text: str
    blocks: tuple[Block, ...]
    observations: tuple[Observation, ...]
    groups: tuple[Group, ...]
    runs: tuple[Run, ...]
    regions: tuple[Region, ...]


def read_structure(card_text: str) -> CardStructure:
    """The structure of `card_text`, from its blocks to its regions."""
    text = card_text[len(_BOM) :] if card_text.startswith(_BOM) else card_text
    blocks = split_card(card_text)  # drops the same one BOM, so its spans index `text`
    observations = read_observations(text, blocks)
    groups, runs = read_groups(text, blocks, observations)
    regions = read_regions(blocks, observations, groups, runs)
    return CardStructure(text, tuple(blocks), observations, groups, runs, regions)
