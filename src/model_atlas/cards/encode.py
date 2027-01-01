"""Compatibility view for callers that already hold scoped statements.

New code supplies the complete semantic reading to place. A statement-only
call has no governing context and cannot manufacture a missing warrant.
"""

from __future__ import annotations

from .emission import Item
from .geometry_seed import SEED_GEOMETRY
from .object_theory_seed import SEED_THEORY
from .place import place
from .semantic_read import READER_VERSION, CardReading
from .statement import Statement


def encode(
    model_id: str, statements: list[Statement], captured_at: str = ""
) -> list[Item]:
    reading = CardReading(tuple(statements), (), (), READER_VERSION)
    return list(
        place(
            reading, model_id, SEED_GEOMETRY, SEED_THEORY, captured_at=captured_at
        ).items
    )
