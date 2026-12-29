r"""Tables: a TABLE block read into rows, columns, header and cells, each with an identity and a source anchor.

`read_table(card, block_index, block)` reads one TABLE block of `card` (the text `split_card` read) into a
`Table`. The table is a grid of `Cell`s; a cell is a *source-local identity* before it is anything else, so a
reader that binds a benchmark score to the model of its column can do so from identities, not from position
in a string.

- Row `r`'s id is `row:<block>:<r>`; column `c`'s id is `column:<block>:<c>`; the cell at both has the id
  `cell:<block>:<r>:<c>`. `<block>` is the block's index in the card's block list, `r` counts every row of the
  block from 0 (the header row is row 0 when there is one) and the delimiter row is not a row.
- The header is the first row when the second row is a delimiter row (`is_delimiter_row`); a table with no
  delimiter row has no header, and every row is a body row.
- A body cell's `header_id` is the id of the header cell of its column, or None when the table has no header or
  the cell sits past the header's width. A header cell's `header_id` is None.
- A cell's `text` is its content read as inline markdown (`inline.read_inline`), whose `pieces` give each
  visible character its source offset; `span` is the cell's trimmed content range in the card. A cell with no
  content has an empty text and an empty span.
- A row with fewer cells than the header keeps the cells it has; a row with more keeps all of them. Nothing
  is padded and nothing is dropped.
- `alignments` is the delimiter row's alignment of each column ("left", "right", "center" or ""), and () when
  there is no header.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `blocks`, `inline`
and `lines`.
"""

from __future__ import annotations

from dataclasses import dataclass

from .blocks import Block
from .inline import Piece, read_inline
from .lines import delimiter_alignments, is_delimiter_row, row_cells, split_lines


@dataclass(frozen=True)
class Cell:
    """One table cell: its identities, its visible text and the anchor of its content in the card."""

    id: str
    row_id: str
    column_id: str
    header_id: str | None
    row: int
    column: int
    header: bool
    text: str
    span: tuple[int, int]
    pieces: tuple[Piece, ...]


@dataclass(frozen=True)
class Row:
    """One table row: its identity, its source span (without the line terminator) and its cells."""

    id: str
    index: int
    header: bool
    span: tuple[int, int]
    cells: tuple[Cell, ...]


@dataclass(frozen=True)
class Table:
    """One table: the rows (the header first when there is one), the alignments and the column ids."""

    id: str
    block: int
    span: tuple[int, int]
    rows: tuple[Row, ...]
    alignments: tuple[str, ...]
    columns: tuple[str, ...]

    @property
    def header(self) -> Row | None:
        """The header row, or None when the table has none."""
        return self.rows[0] if self.rows and self.rows[0].header else None

    def cell(self, row: int, column: int) -> Cell | None:
        """The cell at `row`, `column`, or None when the row or the column is absent."""
        if row < 0 or row >= len(self.rows):
            return None
        cells = self.rows[row].cells
        return cells[column] if 0 <= column < len(cells) else None


def read_table(card: str, block_index: int, block: Block) -> Table:
    """The table that the TABLE `block` (at `block_index`) holds. `card` is the text its span indexes."""
    lines = [
        (start + block.span[0], end + block.span[0], content)
        for start, end, content in split_lines(block.text)
    ]
    header = len(lines) > 1 and is_delimiter_row(lines[1][2])
    alignments = delimiter_alignments(lines[1][2]) if header else ()
    rows: list[Row] = []
    header_ids: list[str] = []
    for number, (start, end, content) in enumerate(lines):
        if header and number == 1:
            continue
        row = len(rows)
        is_header = header and row == 0
        cells: list[Cell] = []
        for column, (low, high) in enumerate(row_cells(card, start, start + len(content))):
            text, pieces = read_inline(card, [(low, high)])
            cell_id = f"cell:{block_index}:{row}:{column}"
            cells.append(
                Cell(
                    id=cell_id,
                    row_id=f"row:{block_index}:{row}",
                    column_id=f"column:{block_index}:{column}",
                    header_id=None if is_header or column >= len(header_ids) else header_ids[column],
                    row=row,
                    column=column,
                    header=is_header,
                    text=text,
                    span=(low, high),
                    pieces=pieces,
                )
            )
        if is_header:
            header_ids = [cell.id for cell in cells]
        rows.append(
            Row(
                id=f"row:{block_index}:{row}",
                index=row,
                header=is_header,
                span=(start, start + len(content)),
                cells=tuple(cells),
            )
        )
    width = max((len(row.cells) for row in rows), default=0)
    return Table(
        id=f"table:{block_index}",
        block=block_index,
        span=block.span,
        rows=tuple(rows),
        alignments=alignments,
        columns=tuple(f"column:{block_index}:{column}" for column in range(width)),
    )
