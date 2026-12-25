"""Cell-state storage (T-B2): the table, its canonical registration, and the sanctioned write.

The encode (T-Enc1) is the writer of these rows; these tests cover only the schema
and the insert_canonical path that the encode will use.
"""

from __future__ import annotations

import pytest

from model_atlas import admin, cell


def _cell_row() -> dict[str, str]:
    return {
        "model_id": "m",
        "bank": "EFFICIENCY",
        "layer": "known",
        "mask": format(cell.start(True), "x"),
        "warrant": "[]",
        "reader_version": "d0",
    }


def _insert_parent_model(conn) -> None:
    admin.insert_canonical(
        "models",
        {"model_id": "m"},
        reason="test parent model",
        apply=True,
        conn=conn,
    )


def test_model_position_cells_schema_and_primary_key(conn):
    info = list(conn.execute("PRAGMA table_info(model_position_cells)"))
    assert [row[1] for row in info] == [
        "model_id",
        "bank",
        "layer",
        "mask",
        "warrant",
        "reader_version",
    ]
    # PRAGMA table_info's pk column is the 1-based position within the primary key,
    # and 0 for a column that is not part of it.
    assert {row[1]: row[5] for row in info} == {
        "model_id": 1,
        "bank": 2,
        "layer": 3,
        "mask": 0,
        "warrant": 0,
        "reader_version": 0,
    }


def test_model_position_cells_is_a_canonical_table():
    assert "model_position_cells" in admin.CANONICAL_TABLES


def test_sanctioned_insert_round_trips_the_six_fields(conn):
    _insert_parent_model(conn)
    row = _cell_row()
    result = admin.insert_canonical(
        table="model_position_cells",
        row=row,
        reason="test cell",
        apply=True,
        conn=conn,
    )
    assert result.inserted is True
    stored = conn.execute(
        "SELECT model_id, bank, layer, mask, warrant, reader_version "
        "FROM model_position_cells WHERE model_id = ? AND bank = ? AND layer = ?",
        ("m", "EFFICIENCY", "known"),
    ).fetchone()
    assert dict(stored) == row


def test_duplicate_cell_primary_key_raises_patch_error(conn):
    _insert_parent_model(conn)
    admin.insert_canonical(
        table="model_position_cells",
        row=_cell_row(),
        reason="test cell",
        apply=True,
        conn=conn,
    )
    with pytest.raises(admin.PatchError):
        admin.insert_canonical(
            table="model_position_cells",
            row=_cell_row(),
            reason="test cell again",
            apply=True,
            conn=conn,
        )
