"""Tests for the table reader: model_atlas.cards.tables."""

from __future__ import annotations

from model_atlas.cards.blocks import split_card
from model_atlas.cards.tables import Table, read_table

BENCH = (
    "| Benchmark | Model A | **Model B** |\n"
    "|:----------|--------:|:-----------:|\n"
    "| AIME 25   | 91.6    | 85.0        |\n"
    "| GPQA      | 75.2    | 73.4        |\n"
)


def _table(card: str) -> Table:
    blocks = split_card(card)
    assert [block.kind for block in blocks] == ["TABLE"]
    return read_table(card, 0, blocks[0])


def test_the_first_row_is_the_header_when_a_delimiter_row_follows() -> None:
    table = _table(BENCH)
    assert table.header is not None and table.header.header
    assert [cell.text for cell in table.header.cells] == ["Benchmark", "Model A", "Model B"]
    assert len(table.rows) == 3
    assert table.alignments == ("left", "right", "center")
    assert table.columns == ("column:0:0", "column:0:1", "column:0:2")


def test_cells_carry_row_column_and_cell_identities() -> None:
    table = _table(BENCH)
    cell = table.cell(2, 1)
    assert cell is not None
    assert (cell.id, cell.row_id, cell.column_id) == ("cell:0:2:1", "row:0:2", "column:0:1")
    assert (cell.row, cell.column, cell.header, cell.text) == (2, 1, False, "75.2")
    assert table.rows[2].id == "row:0:2"


def test_a_body_cell_names_the_header_cell_of_its_column() -> None:
    table = _table(BENCH)
    header = table.cell(0, 1)
    body = table.cell(1, 1)
    assert header is not None and body is not None
    assert header.header_id is None
    assert body.header_id == header.id == "cell:0:0:1"
    assert table.cell(1, 2) is not None and table.cell(1, 2).header_id == "cell:0:0:2"  # type: ignore[union-attr]


def test_every_cell_span_is_its_trimmed_content_in_the_card() -> None:
    table = _table(BENCH)
    assert [BENCH[c.span[0] : c.span[1]] for row in table.rows for c in row.cells] == [
        "Benchmark",
        "Model A",
        "**Model B**",
        "AIME 25",
        "91.6",
        "85.0",
        "GPQA",
        "75.2",
        "73.4",
    ]
    for row in table.rows:
        assert BENCH[row.span[0] : row.span[1]].startswith("|")


def test_a_cell_is_read_as_inline_markdown_with_anchored_pieces() -> None:
    table = _table(BENCH)
    cell = table.cell(0, 2)
    assert cell is not None
    assert cell.text == "Model B"
    assert [piece.emphasis for piece in cell.pieces] == [("strong",)]
    piece = cell.pieces[0]
    assert BENCH[piece.source[0] : piece.source[1]] == "Model B"


def test_the_delimiter_row_is_not_a_row_and_rows_count_from_the_header() -> None:
    table = _table(BENCH)
    assert [row.index for row in table.rows] == [0, 1, 2]
    assert table.rows[1].cells[0].text == "AIME 25"


def test_a_table_with_no_delimiter_row_has_no_header() -> None:
    table = _table("| a | b |\n| c | d |\n")
    assert table.header is None
    assert table.alignments == ()
    assert [c.header for row in table.rows for c in row.cells] == [False] * 4
    assert all(c.header_id is None for row in table.rows for c in row.cells)


def test_ragged_rows_keep_what_they_have_and_nothing_is_padded_or_dropped() -> None:
    table = _table("| a | b |\n|---|---|\n| 1 |\n| 2 | 3 | 4 |\n")
    assert [len(row.cells) for row in table.rows] == [2, 1, 3]
    extra = table.cell(2, 2)
    assert extra is not None and extra.text == "4" and extra.header_id is None
    assert table.cell(1, 1) is None
    assert len(table.columns) == 3


def test_an_empty_cell_has_empty_text_and_an_empty_span() -> None:
    table = _table("| a | b |\n|---|---|\n| | x |\n")
    empty = table.cell(1, 0)
    assert empty is not None and empty.text == "" and empty.span[0] == empty.span[1]


def test_an_escaped_pipe_stays_inside_its_cell() -> None:
    table = _table("| a | b |\n|---|---|\n| x\\|y | z |\n")
    cell = table.cell(1, 0)
    assert cell is not None and cell.text == "x|y"
    assert len(table.rows[1].cells) == 2


def test_the_block_index_is_part_of_every_identity() -> None:
    card = "# T\n\n| a |\n|---|\n| 1 |\n"
    blocks = split_card(card)
    table = read_table(card, 1, blocks[1])
    assert table.id == "table:1"
    cell = table.cell(1, 0)
    assert cell is not None and cell.id == "cell:1:1:0"


def test_a_table_inside_a_crlf_card_reads_the_same_cells() -> None:
    card = BENCH.replace("\n", "\r\n")
    table = _table(card)
    assert [cell.text for cell in table.rows[2].cells] == ["GPQA", "75.2", "73.4"]
    cell = table.cell(2, 0)
    assert cell is not None and card[cell.span[0] : cell.span[1]] == "GPQA"
