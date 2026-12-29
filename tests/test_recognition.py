"""Tests for model_atlas.cards.recognition (card-position-encode, F-B1): the recognition frame.

The frame is a pure function of a `CardReading`: each record's governing disclosure function(s) and standing, taken from
`governing_context` and `context_functions`. It narrows; it decides no position, bank or sign.
"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import pytest

from model_atlas.cards.recognition import (
    UNRESOLVED_FUNCTIONS,
    Frame,
    Governance,
    recognition_frame,
)
from model_atlas.cards.sections import FUNCTIONS, STANDINGS, UNRESOLVED
from model_atlas.cards.semantic_read import CardReading, read_semantic_card

FIXTURES = Path(__file__).parent / "fixtures" / "cards"
MODEL = "me/Foo"
SAME_PHRASE = "# Foo\n\n## Capabilities\nIt can summarize text.\n\n## Limitations\nIt can summarize text.\n"


def _ids(reading: CardReading) -> list[str]:
    return [
        *(s.id for s in reading.statements),
        *(r.id for r in reading.relations),
        *(r.id for r in reading.residuals),
    ]


def _governed(
    governing: dict[int, str], functions: dict[str, tuple[tuple[str, ...], str]]
) -> tuple[Frame, list[str]]:
    """The frame of the sample reading with its scaffold replaced: `governing` maps a record's position to a context."""
    base = read_semantic_card(SAME_PHRASE, MODEL)
    ids = _ids(base)
    reading = replace(
        base,
        governing_context={ids[i]: context for i, context in governing.items()},
        context_functions=functions,
    )
    return recognition_frame(reading), ids


def test_identical_phrase_under_capability_and_limitations_has_different_governing_functions() -> (
    None
):
    reading = read_semantic_card(SAME_PHRASE, MODEL)
    frame = recognition_frame(reading)
    functions = {entry.functions for entry in frame}
    assert ("CAPABILITY",) in functions
    assert ("LIMITATIONS",) in functions
    capability = [e for e in frame if e.functions == ("CAPABILITY",)]
    limitations = [e for e in frame if e.functions == ("LIMITATIONS",)]
    assert {e.context for e in capability}.isdisjoint({e.context for e in limitations})
    for entry in (*capability, *limitations):
        assert entry.standing == "EXPLICIT"
        assert entry.resolved


def test_two_records_under_two_contexts_carry_two_functions() -> None:
    frame, ids = _governed(
        {0: "c1", 1: "c2"},
        {"c1": (("CAPABILITY",), "EXPLICIT"), "c2": (("LIMITATIONS",), "EXPLICIT")},
    )
    assert frame.of(ids[0]).functions == ("CAPABILITY",)
    assert frame.of(ids[1]).functions == ("LIMITATIONS",)
    assert frame.of(ids[0]) != frame.of(ids[1])


def test_a_region_with_several_functions_yields_the_full_tuple() -> None:
    reading = read_semantic_card(
        "# Foo\n\n## Model description\nIt can summarize text.\n", MODEL
    )
    frame = recognition_frame(reading)
    statement = next(s for s in reading.statements if s.id in reading.governing_context)
    entry = frame.of(statement.id)
    assert entry.functions == FUNCTIONS
    assert len(entry.functions) > 1
    assert entry.standing == "EXPLICIT"


def test_the_candidate_tuple_is_carried_in_the_readers_order_never_collapsed() -> None:
    functions = ("DERIVATION", "TRAINING", "PROVENANCE")
    frame, ids = _governed({0: "c"}, {"c": (functions, "SUPPORTED")})
    entry = frame.of(ids[0])
    assert entry.functions == functions
    assert entry.standing == "SUPPORTED"
    assert entry.context == "c"


def test_a_record_with_no_governing_context_is_unresolved() -> None:
    frame, ids = _governed({}, {"c": (("CAPABILITY",), "EXPLICIT")})
    entry = frame.of(ids[0])
    assert entry.functions == UNRESOLVED_FUNCTIONS == (UNRESOLVED,)
    assert entry.standing == UNRESOLVED
    assert entry.context is None
    assert not entry.resolved


def test_front_matter_statements_are_unresolved_in_a_real_reading() -> None:
    reading = read_semantic_card(
        "---\nbase_model: org/Base-7B\n---\n" + SAME_PHRASE, MODEL
    )
    frame = recognition_frame(reading)
    front = [s for s in reading.statements if s.id not in reading.governing_context]
    assert front
    for statement in front:
        entry = frame.of(statement.id)
        assert entry.functions == (UNRESOLVED,)
        assert entry.standing == UNRESOLVED
        assert entry.context is None


def test_a_context_of_unresolved_standing_yields_the_sentinel_not_a_guess() -> None:
    frame, ids = _governed({0: "c"}, {"c": (FUNCTIONS, UNRESOLVED)})
    entry = frame.of(ids[0])
    assert entry.functions == (UNRESOLVED,)
    assert entry.standing == UNRESOLVED
    assert entry.context == "c"
    assert not entry.resolved


def test_an_unlisted_context_an_empty_function_set_or_a_foreign_standing_yields_the_sentinel() -> (
    None
):
    frame, ids = _governed(
        {0: "missing", 1: "empty", 2: "odd"},
        {"empty": ((), "EXPLICIT"), "odd": (("CAPABILITY",), "WHATEVER")},
    )
    for record_id in ids[:3]:
        entry = frame.of(record_id)
        assert entry.functions == (UNRESOLVED,)
        assert entry.standing == UNRESOLVED


def test_a_real_unresolved_region_yields_the_sentinel() -> None:
    reading = read_semantic_card("# Foo\n\n## Zork\nIt can summarize text.\n", MODEL)
    frame = recognition_frame(reading)
    unresolved = [e for e in frame if e.context is not None and not e.resolved]
    assert unresolved
    for entry in unresolved:
        assert entry.functions == UNRESOLVED_FUNCTIONS
        assert entry.standing == UNRESOLVED


def test_the_frame_covers_every_record_and_only_those_in_the_readings_order() -> None:
    for path in sorted(FIXTURES.glob("*.md")):
        reading = read_semantic_card(path.read_text(), MODEL)
        frame = recognition_frame(reading)
        assert [e.record_id for e in frame] == _ids(reading), path.name
        for entry in frame:
            assert entry.standing in STANDINGS, path.name
            if entry.resolved:
                assert entry.functions
                assert list(entry.functions) == sorted(
                    entry.functions, key=FUNCTIONS.index
                )
                assert entry.standing != UNRESOLVED
            else:
                assert entry.functions == (UNRESOLVED,)
                assert entry.standing == UNRESOLVED


def test_an_unknown_record_id_is_an_error_not_a_guess() -> None:
    frame = recognition_frame(read_semantic_card(SAME_PHRASE, MODEL))
    with pytest.raises(KeyError):
        frame.of("no-such-record")


def test_the_frame_is_empty_for_an_empty_reading() -> None:
    bare = CardReading(statements=(), relations=(), residuals=(), reader_version="x")
    assert len(recognition_frame(bare)) == 0


def test_the_frame_is_deterministic_and_pure() -> None:
    reading = read_semantic_card(SAME_PHRASE, MODEL)
    before = (dict(reading.governing_context), dict(reading.context_functions))
    assert recognition_frame(reading) == recognition_frame(reading)
    assert (dict(reading.governing_context), dict(reading.context_functions)) == before


def test_the_frame_decides_no_position_bank_or_sign_and_has_no_card_type() -> None:
    names = {f.name for f in fields(Governance)} | {f.name for f in fields(Frame)}
    assert names == {"record_id", "context", "functions", "standing", "entries"}
