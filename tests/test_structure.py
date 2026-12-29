"""Tests for the card structure reader over real cards: model_atlas.cards.structure.

The nine fixture cards in tests/fixtures/cards are verbatim captures from the ingest store: the eight cards of
docs/internal/card-reader-topology.md section 10 (the bartowski MXFP4 repo as its experimental card) and a card
with a long markdown quant table.
"""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from model_atlas.cards.structure import CardStructure, read_structure

FIXTURES = Path(__file__).parent / "fixtures" / "cards"
CARDS = sorted(path.stem for path in FIXTURES.glob("*.md"))


def _card(name: str) -> str:
    return (FIXTURES / f"{name}.md").read_bytes().decode("utf-8")


def _check_invariants(structure: CardStructure) -> None:
    """Every span, anchor and extent of a structure is exact and in range."""
    text, blocks = structure.text, structure.blocks
    previous_end = 0
    for block in blocks:
        assert block.text == text[block.span[0] : block.span[1]]
        assert previous_end <= block.span[0] < block.span[1]
        previous_end = block.span[1]
        assert all(0 <= p < len(blocks) and blocks[p].kind == "HEADING" for p in block.path)
    assert len(structure.observations) == len(blocks)
    for observation in structure.observations:
        covered = 0
        for piece in observation.pieces:
            assert text[piece.source[0] : piece.source[1]] == observation.text[piece.span[0] : piece.span[1]]
            covered += piece.span[1] - piece.span[0]
        assert covered == len(observation.text)
        assert all(blocks[i].kind == "ITEM" for i in observation.item_path if i != observation.block)
    for group in structure.groups:
        assert 0 <= group.extent[0] < group.extent[1] <= len(blocks)
        if group.table is not None:
            for row in group.table.rows:
                for cell in row.cells:
                    assert group.table.span[0] <= cell.span[0] <= cell.span[1] <= group.table.span[1]
                    assert cell.text == "".join(text[p.source[0] : p.source[1]] for p in cell.pieces)
    for region in structure.regions:
        assert 0 <= region.extent[0] < region.extent[1] <= len(blocks)
        for anchor in region.introducer:
            assert 0 <= anchor.block < len(blocks)
            assert 0 <= anchor.span[0] <= anchor.span[1] <= len(structure.observations[anchor.block].text)


@pytest.mark.parametrize("name", CARDS)
def test_each_real_card_reads_without_crashing_and_with_exact_spans(name: str) -> None:
    structure = read_structure(_card(name))
    assert structure.blocks
    _check_invariants(structure)


def test_the_fixture_set_is_the_nine_cards() -> None:
    assert len(CARDS) == 9


def test_reading_is_deterministic() -> None:
    card = _card("sdxl_base")
    assert read_structure(card) == read_structure(card)


def test_a_leading_byte_order_mark_is_dropped_and_spans_index_the_rest() -> None:
    card = _card("phi4_mini_merge")
    structure = read_structure("\ufeff" + card)
    assert structure == read_structure(card)
    assert structure.text == card


def test_the_merge_card_is_front_matter_and_two_paragraphs() -> None:
    structure = read_structure(_card("phi4_mini_merge"))
    assert [block.kind for block in structure.blocks] == ["HEADER", "PROSE", "PROSE"]
    assert "base_model:" in structure.observations[0].text
    assert structure.observations[2].text.startswith("Layers 18-22 are merged from microsoft/Phi-4-mini-reasoning")
    assert [region.kind for region in structure.regions] == ["FRONT_MATTER"]


def test_the_unsloth_card_has_its_bold_lead_in_items_with_exact_anchors() -> None:
    card = _card("qwen3_embedding_unsloth")
    structure = read_structure(card)
    (group,) = [g for g in structure.groups if g.kind == "LIST"]
    assert [structure.observations[item.block].text for item in group.items] == [
        "Developed by: itsbohara",
        "License: apache-2.0",
        "Finetuned from model : Qwen/Qwen3-Embedding-4B",
    ]
    leads = [r for r in structure.regions if r.kind == "ITEM_INTRODUCTION"]
    assert len(leads) == 3
    found = []
    for region in leads:
        (anchor,) = region.introducer
        observation = structure.observations[anchor.block]
        start, end = observation.source_span(*anchor.span)
        found.append(card[start:end])
    assert found == ["Developed by:", "License:", "Finetuned from model :"]
    assert [r for r in structure.regions if r.kind == "LIST"][0].introducer[0].block == 1


def test_a_code_fence_is_one_code_block_not_prose() -> None:
    structure = read_structure(_card("glm47_flash"))
    code = [block for block in structure.blocks if block.kind == "CODE"]
    assert [block.info for block in code] == ["shell", "shell", "shell", "python", "shell", "shell", "bibtex"]
    python = [block for block in code if block.info == "python"][0]
    assert python.text.startswith("```python\nimport torch\n")
    assert python.text.rstrip().endswith("```")
    inside = structure.observations[structure.blocks.index(python)].text
    assert "tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)" in inside
    # Nothing inside a fence became a heading, an item or a paragraph of its own.
    assert not any(b.kind != "CODE" and "AutoTokenizer.from_pretrained" in b.text for b in structure.blocks)


def test_fenced_content_that_looks_like_markdown_stays_inside_the_fence() -> None:
    structure = read_structure(_card("sdxl_base"))
    for block, observation in zip(structure.blocks, structure.observations):
        if block.kind == "CODE" and "# if using torch < 2.0" in observation.text:
            return
    raise AssertionError("the commented line was not inside a code block")


def test_a_diff_fence_keeps_its_minus_lines_as_code_not_items() -> None:
    structure = read_structure(_card("sdxl_base"))
    diffs = [b for b in structure.blocks if b.kind == "CODE" and b.info == "diff"]
    assert len(diffs) == 3
    assert all("\n- " in b.text for b in diffs)
    assert not any(b.kind == "ITEM" and b.text.startswith("- pipe") for b in structure.blocks)


def test_the_benchmark_table_recovers_every_row_column_header_and_cell() -> None:
    card = _card("glm47_flash")
    structure = read_structure(card)
    (group,) = [g for g in structure.groups if g.kind == "TABLE"]
    table = group.table
    assert table is not None and table.header is not None
    assert [c.text for c in table.header.cells] == [
        "Benchmark",
        "GLM-4.7-Flash",
        "Qwen3-30B-A3B-Thinking-2507",
        "GPT-OSS-20B",
    ]
    assert [row.cells[0].text for row in table.rows[1:]] == [
        "AIME 25",
        "GPQA",
        "LCB v6",
        "HLE",
        "SWE-bench Verified",
        "τ²-Bench",
        "BrowseComp",
    ]
    cell = table.cell(7, 2)
    assert cell is not None and cell.text == "2.29"
    assert card[cell.span[0] : cell.span[1]] == "2.29"
    assert cell.header_id == "cell:%d:0:2" % group.node
    header = table.cell(0, 2)
    assert header is not None and header.id == cell.header_id and header.text == "Qwen3-30B-A3B-Thinking-2507"
    assert all(len(row.cells) == 4 for row in table.rows)
    region = [r for r in structure.regions if r.kind == "TABLE"][0]
    assert [structure.observations[a.block].text for a in region.introducer] == ["Performances on Benchmarks"]


def test_reordering_table_columns_gives_the_same_score_to_model_bindings() -> None:
    def bindings(card: str) -> dict[tuple[str, str], str]:
        table = [g for g in read_structure(card).groups if g.kind == "TABLE"][0].table
        assert table is not None and table.header is not None
        names = {cell.id: cell.text for cell in table.header.cells}
        result = {}
        for row in table.rows[1:]:
            for cell in row.cells[1:]:
                assert cell.header_id is not None
                result[(row.cells[0].text, names[cell.header_id])] = cell.text
        return result

    original = "| Bench | A | B | C |\n|---|---|---|---|\n| x | 1 | 2 | 3 |\n| y | 4 | 5 | 6 |\n"
    reordered = "| Bench | C | A | B |\n|---|---|---|---|\n| x | 3 | 1 | 2 |\n| y | 6 | 4 | 5 |\n"
    assert bindings(original) == bindings(reordered)
    assert bindings(original)[("y", "B")] == "5"


def test_the_quant_table_cells_keep_their_links_as_marks_over_exact_spans() -> None:
    card = _card("gpt_oss_quant_table")
    structure = read_structure(card)
    tables = [g.table for g in structure.groups if g.kind == "TABLE" and g.table is not None]
    assert [len(t.rows) for t in tables] == [2, 17, 19]
    table = tables[0]
    assert [c.text for c in table.header.cells] == ["Filename", "Quant type", "File Size", "Split", "Description"]  # type: ignore[union-attr]
    filename = table.cell(1, 0)
    assert filename is not None
    assert filename.text == "gpt-oss-120b-MXFP4_MOE.gguf"
    assert all(p.href and p.href.startswith("https://huggingface.co/bartowski/") for p in filename.pieces)
    assert card[filename.span[0] : filename.span[1]].startswith("[gpt-oss-120b-MXFP4_MOE.gguf](https://")
    assert table.cell(1, 1) is not None and table.cell(1, 1).text == "MXFP4_MOE"  # type: ignore[union-attr]


def test_the_sdxl_card_sections_lists_and_lead_ins() -> None:
    card = _card("sdxl_base")
    structure = read_structure(card)
    headings = [(b.level, structure.observations[i].text) for i, b in enumerate(structure.blocks) if b.kind == "HEADING"]
    assert (3, "Model Description") in headings and (2, "Evaluation") in headings
    assert any(text.startswith("\U0001F9E8 Diffusers") for _, text in headings)
    leads = [
        card[slice(*structure.observations[r.introducer[0].block].source_span(*r.introducer[0].span))]
        for r in structure.regions
        if r.kind == "ITEM_INTRODUCTION"
    ]
    assert leads[:4] == ["Developed by:", "Model type:", "License:", "Model Description:"]


def test_the_glm_lists_are_introduced_by_their_bold_labels() -> None:
    structure = read_structure(_card("glm47_flash"))
    lists = [r for r in structure.regions if r.kind == "LIST"]
    labels = [[structure.observations[a.block].text for a in r.introducer] for r in lists]
    assert labels[:3] == [["Default Settings (Most Tasks)"], ["Terminal Bench, SWE Bench Verified"], ["τ^2-Bench"]]
    first = [g for g in structure.groups if g.kind == "LIST"][0]
    assert [structure.observations[i.block].text for i in first.items] == [
        "temperature: 1.0",
        "top-p: 0.95",
        "max new tokens: 131072",
    ]
    assert {b.marker for b in structure.blocks if b.kind == "ITEM"} == {"*", "+"}


def test_a_markdown_card_without_headings_or_front_matter_reads() -> None:
    structure = read_structure(_card("huihui_vl_gguf").split("---\n", 2)[2])
    assert [b.kind for b in structure.blocks] == ["PROSE"] * 5
    assert structure.regions == ()


@pytest.mark.parametrize("seed", range(40))
def test_arbitrary_marked_up_text_always_reads_with_exact_spans(seed: int) -> None:
    rng = random.Random(seed)
    pieces = [
        "---\n", "\n", "\r\n", "# ", "## h\n", "- ", "* ", "1. ", "  ", "\t", "| a | b |\n", "|---|---|\n", "a | b\n",
        "```", "~~~", "<!--", "-->", "**", "*", "_", "`", "[x](y)", "![i](j)", "\\", "> ", ":", "text ", "word",
        "\ufeff", "|", "***\n", "\n\n",
    ]
    card = "".join(rng.choice(pieces) for _ in range(rng.randrange(1, 120)))
    structure = read_structure(card)
    _check_invariants(structure)
    assert structure == read_structure(card)


def test_only_one_leading_byte_order_mark_is_dropped() -> None:
    structure = read_structure("\ufeff\ufeff# A\n")
    assert structure.text == "\ufeff# A\n"
    assert [b.kind for b in structure.blocks] == ["PROSE"]
    _check_invariants(structure)
