"""Tests for the contexts and units of model_atlas.cards.units (`read_contexts`).

Hand-written from the Story Engine's `contextual_units` mechanism carried to the card: a region is a bounded context
with its function standing and parent; a unit is governed by the narrowest resolved context around its block; a
sentence that announces its own function refines a region that left several open, and never overrides a settled one.
"""

from __future__ import annotations

from model_atlas.cards.structure import read_structure
from model_atlas.cards.units import (
    LOCAL_KIND,
    UNIT_KINDS,
    ContextReading,
    Unit,
    announced,
    read_contexts,
    sentence_cuts,
)

CARD = """---
base_model: meta-llama/Llama-3.3-70B-Instruct
---
# Llama-3.3-70B-Instruct-AWQ

This is an AWQ 4-bit quantized version of Llama-3.3-70B-Instruct. It supports e.g. tool calling.

## Capabilities

Supported inputs:

- Text
- Images

- **Developed by:** kosbu

## Usage

```python
print("hi.  Next")
```
"""


def _read(card: str = CARD) -> ContextReading:
    return read_contexts(read_structure(card), "kosbu/Llama-3.3-70B-Instruct-AWQ")


def _unit(reading: ContextReading, text: str) -> Unit:
    (found,) = [unit for unit in reading.units if unit.text == text]
    return found


def test_every_region_has_a_context_with_its_hypothesis() -> None:
    structure = read_structure(CARD)
    reading = read_contexts(structure)
    regions = {region.id for region in structure.regions}
    assert regions <= {context.id for context in reading.contexts}
    heading = reading.context("section:3")
    assert heading is not None
    assert heading.functions == ("CAPABILITY",)
    assert heading.standing == "EXPLICIT"
    assert heading.parent == "section:1"
    assert heading.inherited_from is None
    assert heading.enclosing == ("section:1",)


def test_a_list_its_own_introducer_settles_keeps_the_section_as_parent_only() -> None:
    reading = _read()
    items = reading.context("region:list:5")
    assert items is not None
    assert items.functions == ("CAPABILITY",)
    assert items.inherited_from is None
    assert items.parent == "section:3"


def test_an_inherited_list_names_its_source_as_parent() -> None:
    reading = read_contexts(read_structure("## Capabilities\n\nSome words about it.\n\n- Text\n- Images\n"))
    (items,) = [c for c in reading.contexts if c.kind == "LIST"]
    assert items.functions == ("CAPABILITY",)
    assert items.standing == "SUPPORTED"
    assert items.inherited_from == "section:0"
    assert items.parent == "section:0"
    # An inherited prior has the extent of its source: the item's context is the list, the narrower of the two.
    assert reading.block_contexts[2] == items.id


def test_an_unresolved_heading_keeps_all_functions_and_its_enclosing_context() -> None:
    reading = _read()
    title = reading.context("section:1")
    assert title is not None
    assert title.standing == "UNRESOLVED"
    assert len(title.functions) == 10
    assert title.parent is None


def test_units_are_cut_into_sentences_and_keep_exact_spans() -> None:
    reading = _read()
    structure = read_structure(CARD)
    texts = [unit.text for unit in reading.units if unit.block == 2]
    assert texts == [
        "This is an AWQ 4-bit quantized version of Llama-3.3-70B-Instruct.",
        "It supports e.g. tool calling.",
    ]
    for unit in reading.units:
        assert structure.observations[unit.block].text[unit.span[0] : unit.span[1]] == unit.text
        assert unit.kind in UNIT_KINDS
    assert [unit.index for unit in reading.units] == list(range(len(reading.units)))


def test_an_abbreviation_and_a_code_span_end_no_sentence() -> None:
    structure = read_structure("See e.g. the card, i.e. this one. Next `a. B` here.\n")
    observation = structure.observations[0]
    assert [observation.text[cut:].split()[0] for cut in sentence_cuts(observation)] == ["Next"]


def test_a_lead_in_is_its_own_unit_and_the_context_is_the_item() -> None:
    reading = _read()
    lead = _unit(reading, "Developed by:")
    assert lead.kind == "ITEM_INTRODUCTION"
    assert lead.introduces == ("item-introduction:list:5:7",)
    body = _unit(reading, "kosbu")
    assert body.kind == "BODY"
    assert body.context == lead.context == "item-introduction:list:5:7"
    context = reading.context(body.context)
    assert context is not None
    assert context.functions == ("PROVENANCE",)


def test_the_sentence_that_introduces_a_list_is_governed_by_the_list() -> None:
    reading = _read()
    intro = _unit(reading, "Supported inputs:")
    assert intro.kind == "GROUP_INTRODUCTION"
    assert intro.context == "region:list:5"
    assert intro.introduces == ("region:list:5",)
    assert _unit(reading, "Text").context == "region:list:5"


def test_whole_blocks_are_single_units() -> None:
    reading = _read()
    kinds = {unit.kind for unit in reading.units}
    assert {"FRONT_MATTER", "HEADING", "CODE"} <= kinds
    code = _unit(reading, 'print("hi.  Next")')
    assert code.kind == "CODE"
    assert code.context == "code:9"


def test_a_resolved_context_beats_an_unresolved_one_around_the_same_block() -> None:
    reading = _read()
    # The H1 section encloses every block with all ten functions open; the list's single function wins.
    assert reading.block_contexts[5] == "region:list:5"
    assert reading.block_contexts[2] == "local:2:0:65" or reading.block_contexts[2] == "section:1"


def test_a_sentence_announcing_its_kind_refines_an_open_region() -> None:
    reading = _read()
    unit = _unit(reading, "This is an AWQ 4-bit quantized version of Llama-3.3-70B-Instruct.")
    assert unit.context == "local:2:0:65"
    local = reading.context(unit.context)
    assert local is not None
    assert local.kind == LOCAL_KIND
    assert local.functions == ("DERIVATION",)
    assert local.standing == "EXPLICIT"
    assert local.parent == "section:1"
    assert local.local_span is not None
    assert local.local_span.span == (0, 65)
    assert local.evidence[0].rule == "explicit-local-sentence"
    # The next sentence says nothing about its own function: it stays under the region.
    assert _unit(reading, "It supports e.g. tool calling.").context == "section:1"


def test_a_sentence_never_overrides_a_settled_single_function_context() -> None:
    card = "## Limitations\n\nThis is a merged version of Foo-7B.\n"
    reading = read_contexts(read_structure(card))
    unit = _unit(reading, "This is a merged version of Foo-7B.")
    assert unit.context == "section:0"
    assert not any(context.kind == LOCAL_KIND for context in reading.contexts)


def test_announced_respects_the_candidate_functions() -> None:
    text = "This is a merged version of Foo-7B."
    found = announced(text, ("DERIVATION", "CAPABILITY"))
    assert found is not None
    assert found.functions == ("DERIVATION",)
    assert text[found.operand :] == "Foo-7B."
    assert announced(text, ("CAPABILITY",)) is None
    assert announced("It is fast.", ("DERIVATION",)) is None
    by = announced("Quantized by bartowski.", ("DERIVATION", "PROVENANCE"))
    assert by is not None
    assert by.functions == ("DERIVATION", "PROVENANCE")


def test_a_card_with_no_structure_has_no_contexts_and_a_block_with_no_region_no_context() -> None:
    empty = read_contexts(read_structure(""))
    assert empty.contexts == () and empty.units == () and empty.block_contexts == ()
    plain = read_contexts(read_structure("Just a paragraph.\n"))
    assert plain.contexts == ()
    assert plain.units[0].context is None
    assert plain.units[0].regions == ()


def test_the_reading_is_deterministic() -> None:
    assert _read() == _read()
