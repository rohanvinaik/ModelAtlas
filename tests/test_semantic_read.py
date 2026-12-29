"""Tests for the closure and the entry of model_atlas.cards.semantic_read (F6).

Hand-written from the spec and topology section 9: a later designation resolves an earlier reference (the earlier
context is read again and the graph rebuilt from the current evidence); the same card gives the same reading; the reader
needs no vocabulary, network, model or database, and still reads a capability no vocabulary knows; every unread BODY unit
is a typed residual; the six readers and the compositional reader are integrated under one reading whose subjects are
participants of the roster, correctly bound.
"""

from __future__ import annotations

import os
import socket
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from model_atlas.cards.binding import bind_subject
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.reconcile import Read
from model_atlas.cards.relations import RESIDUAL_REASONS, Relation, Residual
from model_atlas.cards.relations import canonical as relation_canonical
from model_atlas.cards.semantic_read import (
    CHANNEL_READERS,
    READER_VERSION,
    CardReading,
    Environment,
    absolute,
    close_reading,
    extend_roster,
    read_semantic_card,
)
from model_atlas.cards.statement import POLARITIES, SCOPES, Literal, Rule, Statement
from model_atlas.cards.statement import canonical as statement_canonical
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import Context, ContextReading, read_contexts
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.standing import Resolution, Standing, Status

FIXTURES = Path(__file__).parent / "fixtures" / "cards"
CARDS = sorted(FIXTURES.glob("*.md"))
QUANT = "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Foo-AWQ\n\n"
MODEL = "me/Foo-AWQ"


def _lit(statement: Statement) -> Literal:
    assert isinstance(statement.body, Literal)
    return statement.body


def _find(reading: CardReading, predicate: str, value: str) -> list[Statement]:
    return [s for s in reading.statements if _lit(s).predicate == predicate and _lit(s).value == value]


def _setup(card: str, model_id: str | None = MODEL) -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _limited(reading: CardReading) -> list[Statement]:
    """The statements a `limited_by` relation stands on: the limitations reader's claims keep the clause's own predicate."""
    refs = {
        o.ref for r in reading.relations if r.kind == "limited_by" for o in r.operands if o.kind == "STATEMENT"
    }
    return [s for s in reading.statements if s.id in refs]


def _ids(reading: CardReading) -> set[str]:
    return {s.id for s in reading.statements} | {r.id for r in reading.relations}


# --- the entry: one reading over the eight real cards ---------------------------------------------------------------


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.stem)
def test_each_real_card_reads_into_one_integrated_reading(card: Path) -> None:
    reading = read_semantic_card(card.read_text(), "me/" + card.stem)
    assert reading.reader_version == READER_VERSION
    assert reading.statements
    structure, readings, roster = _setup(card.read_text(), "me/" + card.stem)
    participants = {item.id for item in close_reading(structure, readings, roster).roster.participants}
    for statement in reading.statements:
        body = _lit(statement)
        assert body.subject in participants, (statement.id, body.subject)
        assert body.polarity in POLARITIES
        assert statement.scope in SCOPES
    ids = _ids(reading)
    for relation in reading.relations:
        for operand in relation.operands:
            if operand.kind in {"STATEMENT", "RELATION"}:
                assert operand.ref in ids, (relation.id, operand.ref)
    for residual in reading.residuals:
        assert residual.reason in RESIDUAL_REASONS
        assert residual.source


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.stem)
def test_each_real_card_reads_deterministically(card: Path) -> None:
    text = card.read_text()
    first = read_semantic_card(text, "me/" + card.stem)
    second = read_semantic_card(text, "me/" + card.stem)
    assert first == second
    assert [statement_canonical(s) for s in first.statements] == [statement_canonical(s) for s in second.statements]
    assert [relation_canonical(r) for r in first.relations] == [relation_canonical(r) for r in second.relations]
    assert [item.id for item in first.residuals] == [item.id for item in second.residuals]
    assert len({s.id for s in first.statements}) == len(first.statements)
    assert len({r.id for r in first.relations}) == len(first.relations)
    assert len({r.id for r in first.residuals}) == len(first.residuals)


def test_the_reading_is_in_card_order_front_matter_first() -> None:
    reading = read_semantic_card(QUANT + "This is a quantized version of Base-7B.\n\n## Supported inputs\n\n- Text\n", MODEL)
    spans = [s.span for s in reading.statements]
    assert spans[0] is None  # front matter first
    body = [s for s in spans if s is not None]
    assert body == sorted(body)
    assert [r.span for r in reading.residuals] == sorted(r.span for r in reading.residuals)


def test_a_byte_order_mark_does_not_change_the_reading() -> None:
    plain = read_semantic_card("# T\n\nThis model supports vision.\n")
    marked = read_semantic_card("\ufeff\ufeff# T\n\nThis model supports vision.\n")
    assert plain == marked


def test_an_empty_card_reads_as_nothing() -> None:
    reading = read_semantic_card("")
    assert (reading.statements, reading.relations, reading.residuals) == ((), (), ())
    assert reading.reader_version == READER_VERSION


def test_the_front_matter_is_read_as_known_statements_of_the_disclosed_model() -> None:
    reading = read_semantic_card(QUANT + "Text.\n", MODEL)
    fm = [s for s in reading.statements if s.span is None]
    assert fm
    assert all(s.standing.status is Status.KNOWN and s.standing.resolution is Resolution.RESOLVED for s in fm)
    assert {_lit(s).subject for s in fm} == {"artifact:0"}
    assert reading.statements[: len(fm)] == tuple(fm)


# --- bank-free, offline, no model, no database ---------------------------------------------------------------------


def test_an_unknown_capability_is_read_with_its_exact_operand() -> None:
    reading = read_semantic_card("# Foo\n\nThis model supports automatic chord transcription.\n")
    (found,) = _find(reading, "supports", "automatic chord transcription")
    body = _lit(found)
    assert (body.subject, body.polarity, body.modality) == ("artifact:0", "positive", "asserted")
    assert found.scope == "this_model"


def test_an_unknown_capability_under_a_heading_is_read_positive() -> None:
    reading = read_semantic_card("# Foo\n\n## Supported inputs\n\n- Text\n- Automatic chord transcription\n", MODEL)
    values = {_lit(s).value: _lit(s).polarity for s in reading.statements if _lit(s).predicate == "supports"}
    assert values == {"Text": "positive", "Automatic chord transcription": "positive"}


def test_a_fragment_under_a_negating_heading_keeps_the_headings_function() -> None:
    reading = read_semantic_card("# Foo\n\n## Unsupported inputs\n\n- Documents\n", MODEL)
    (found,) = _find(reading, "supports", "Documents")
    assert _lit(found).polarity == "negative"


def test_the_reader_uses_no_network_and_no_database(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the reader reached outside the card")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(sqlite3, "connect", refuse)
    for card in CARDS:
        assert read_semantic_card(card.read_text(), "me/" + card.stem).statements


def test_the_reader_loads_no_vocabulary_and_does_not_touch_the_live_path() -> None:
    code = (
        "import sys\n"
        "from importlib.abc import MetaPathFinder\n"
        "BLOCKED = ('model_atlas.cards.claims', 'model_atlas.cards.read', 'model_atlas.cards.encode', 'model_atlas.kinds')\n"
        "class Block(MetaPathFinder):\n"
        "    def find_spec(self, name, path, target=None):\n"
        "        if name in BLOCKED or name.startswith('model_atlas.kinds.'):\n"
        "            raise ImportError('blocked: ' + name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "from model_atlas.cards.semantic_read import read_semantic_card\n"
        "reading = read_semantic_card('# Foo\\n\\nThis model supports automatic chord transcription.\\n')\n"
        "assert [s.body.value for s in reading.statements] == ['automatic chord transcription'], reading\n"
        "loaded = [m for m in sys.modules if m in BLOCKED or m.startswith('model_atlas.kinds')]\n"
        "assert not loaded, loaded\n"
        "print('ok')\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)}
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


# --- the unread is a typed residual, never dropped ------------------------------------------------------------------


def test_an_unread_body_sentence_is_an_unread_literal_residual_with_its_verbatim_source() -> None:
    text = "# Foo\n\nThis model supports vision.\n\nQuantum bananas whisper.\n"
    reading = read_semantic_card(text)
    (found,) = [r for r in reading.residuals if r.reason == "UNREAD_LITERAL"]
    assert found.source == "Quantum bananas whisper."
    assert text[found.span[0] : found.span[1]] == found.source
    assert found.family
    assert found.context
    assert found.id.startswith("res:semantic_read:")


def _accounted(reading: CardReading, text: str, structure: CardStructure, readings: ContextReading) -> list[str]:
    """The ids of BODY units that nothing in the reading stands on, judged by the card text alone."""
    missing: list[str] = []
    for unit in readings.units:
        if unit.kind != "BODY":
            continue
        low, high = structure.observations[unit.block].source_span(*unit.span)
        spans = [s.span for s in reading.statements if s.span is not None]
        spans += [r.span for r in reading.relations if r.span is not None]
        spans += [r.span for r in reading.residuals if r.span[0] < r.span[1]]
        touched = any(a < high and low < b for a, b in spans)
        quoted = any(r.source.strip() and r.source.strip() in unit.text for r in reading.residuals)
        if not touched and not quoted:
            missing.append(unit.id)
    return missing


@pytest.mark.parametrize("card", CARDS, ids=lambda p: p.stem)
def test_no_body_unit_of_a_real_card_is_dropped(card: Path) -> None:
    text = card.read_text().lstrip("\ufeff")
    reading = read_semantic_card(text, "me/" + card.stem)
    structure, readings, _ = _setup(text, "me/" + card.stem)
    assert _accounted(reading, text, structure, readings) == []


def test_a_read_sentence_is_not_also_an_unread_residual() -> None:
    reading = read_semantic_card("# Foo\n\nThis model supports vision.\n")
    assert [r for r in reading.residuals if r.reason == "UNREAD_LITERAL"] == []


def test_the_unread_residual_family_names_the_single_function_or_source() -> None:
    card = "# Foo\n\n## Training\n\nQuantum bananas whisper.\n\n## Intended use\n\nLorem ipsum dolor.\n"
    reading = read_semantic_card(card)
    families = {r.source: r.family for r in reading.residuals if r.id.startswith("res:semantic_read:")}
    assert families == {"Quantum bananas whisper.": "source", "Lorem ipsum dolor.": "intended_use"}


# --- the six readers and the compositional reader, under one reading with subjects bound ---------------------------

INTEGRATED = QUANT + """This is a quantized version of Base-7B.

## Supported inputs

- Text
- Images

## Unsupported inputs

- Documents

## Training

The model was trained on Alpaca.

## Operating conditions

Vision is supported only when the separate projector is loaded. Requires transformers>=4.50.

## Evaluation

| Benchmark | Foo-AWQ | Base-7B |
|---|---|---|
| MMLU | 70.1 | 72.3 |

The base model supports audio.

## Limitations

The base model cannot render text.
"""


def test_every_family_is_integrated_into_one_reading() -> None:
    reading = read_semantic_card(INTEGRATED, MODEL)
    predicates = {_lit(s).predicate for s in reading.statements}
    assert {"quantized_from", "supports", "trained_on", "requires", "evaluated_on"} <= predicates
    kinds = {r.kind for r in reading.relations}
    assert {"quantized_from", "GROUP", "CONDITION", "evaluated_on", "limited_by"} <= kinds
    assert _limited(reading)


def test_subjects_are_bound_to_the_right_participants() -> None:
    reading = read_semantic_card(INTEGRATED, MODEL)
    (audio,) = _find(reading, "supports", "audio")
    assert (_lit(audio).subject, audio.scope) == ("artifact:1", "base")
    (limit,) = _limited(reading)
    assert (_lit(limit).subject, limit.scope, _lit(limit).polarity) == ("artifact:1", "base", "negative")
    (text,) = _find(reading, "supports", "Text")
    assert (_lit(text).subject, text.scope) == ("artifact:0", "this_model")
    (docs,) = _find(reading, "supports", "Documents")
    assert _lit(docs).polarity == "negative"


def test_a_condition_governs_its_capability() -> None:
    reading = read_semantic_card(INTEGRATED, MODEL)
    (vision,) = _find(reading, "supports", "Vision")
    assert _lit(vision).condition == "only when the separate projector is loaded"
    (condition,) = [r for r in reading.relations if r.kind == "CONDITION"]
    assert any(o.kind == "STATEMENT" and o.ref == vision.id for o in condition.operands)


def test_a_family_readers_dimensions_are_not_withheld_by_the_compositional_reader() -> None:
    reading = read_semantic_card(INTEGRATED, MODEL)
    (requires,) = _find(reading, "requires", "transformers>=4.50")
    assert _lit(requires).modality == "necessary"
    assert requires.standing.status is Status.KNOWN
    assert not [r for r in reading.residuals if r.reason == "COMPETING_SCOPE"]


def _scores(card: str) -> set[tuple[str, str]]:
    reading = read_semantic_card(card, MODEL)
    found: set[tuple[str, str]] = set()
    for relation in reading.relations:
        if relation.kind != "evaluated_on":
            continue
        terms = [o.text for o in relation.operands if o.kind == "TERM"]
        statement = next(o.ref for o in relation.operands if o.kind == "STATEMENT")
        subject = _lit(next(s for s in reading.statements if s.id == statement)).subject
        found.add((subject, terms[1]))
    return found


def test_benchmark_columns_reordered_give_identical_subject_to_score_bindings() -> None:
    forward = QUANT + "| Benchmark | Foo-AWQ | Base-7B |\n|---|---|---|\n| MMLU | 70.1 | 72.3 |\n"
    reverse = QUANT + "| Benchmark | Base-7B | Foo-AWQ |\n|---|---|---|\n| MMLU | 72.3 | 70.1 |\n"
    assert _scores(forward) == _scores(reverse) == {("artifact:0", "70.1"), ("artifact:1", "72.3")}


def test_a_bare_base_model_inherits_nothing() -> None:
    reading = read_semantic_card("---\nbase_model: org/X-7B\n---\n# Foo\n", MODEL)
    assert {_lit(s).predicate for s in reading.statements} <= {"base_model", "derived_from", "has_property"}
    assert not [s for s in reading.statements if _lit(s).predicate in {"supports", "limited_by", "evaluated_on"}]


def test_a_front_matter_value_the_body_contradicts_keeps_both_and_surfaces_the_conflict() -> None:
    card = "---\nbase_model: org/A-7B\nbase_model_relation: quantized\n---\n# Foo-AWQ\n\nThis is a quantized version of B-7B.\n"
    reading = read_semantic_card(card, MODEL)
    (conflict,) = [r for r in reading.residuals if r.reason == "CONFLICTING_DISCLOSURE"]
    lineage = [s for s in reading.statements if _lit(s).predicate == "quantized_from" and s.span is not None]
    assert {s.id for s in lineage} == set(conflict.candidates)
    assert len(lineage) == 2
    assert all(s.standing.status is Status.PROPOSED and s.standing.resolution is Resolution.CONFLICTING for s in lineage)


def test_an_ambiguous_pronoun_over_two_parents_stays_open_with_its_candidates() -> None:
    card = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\nIt supports vision.\n"
    reading = read_semantic_card(card, "me/Mix")
    assert not _find(reading, "supports", "vision")
    found = [r for r in reading.residuals if r.reason == "UNRESOLVED_REFERENCE"]
    assert found
    assert all(set(r.candidates) == {"artifact:0", "artifact:1", "artifact:2"} for r in found)


def test_an_affirmative_limitation_stays_affirmative() -> None:
    reading = read_semantic_card("# Foo\n\n## Limitations\n\nThis model occasionally produces distorted hands.\n", MODEL)
    (found,) = _limited(reading)
    assert (_lit(found).polarity, _lit(found).value) == ("positive", "distorted hands")
    assert not [r for r in reading.residuals if r.reason == "UNREAD_LITERAL" and r.family == "reconcile"]


def test_a_relation_never_stands_on_a_statement_the_reading_lacks() -> None:
    reading = read_semantic_card(INTEGRATED, MODEL)
    ids = _ids(reading)
    for relation in reading.relations:
        assert isinstance(relation, Relation)
        for operand in relation.operands:
            if operand.kind in {"STATEMENT", "RELATION"}:
                assert operand.ref in ids


# --- the spans of training and limitations are carried to card offsets -----------------------------------------------


def test_training_statement_spans_are_card_offsets() -> None:
    text = "# Foo\n\n## Training\n\nThe model was trained on Alpaca.\n"
    reading = read_semantic_card(text, MODEL)
    (found,) = _find(reading, "trained_on", "Alpaca")
    assert found.span is not None
    assert text[found.span[0] : found.span[1]] == "Alpaca"


def test_limitation_statement_spans_are_card_offsets() -> None:
    text = "# Foo\n\n## Limitations\n\nThis model cannot render text.\n"
    reading = read_semantic_card(text, MODEL)
    (found,) = _limited(reading)
    assert found.span is not None
    assert "cannot render text" in text[found.span[0] : found.span[1]]


def test_absolute_leaves_a_record_that_names_no_block_unchanged() -> None:
    structure = read_structure("# Foo\n\nSome text.\n")
    body = Literal("artifact:0", "supports", "x", "positive")
    statement = Statement("s", "elsewhere", body, Rule("r", "1"), (3, 5), Standing(Status.KNOWN, Resolution.RESOLVED), "this_model")
    residual = Residual("x", "elsewhere", "f", "UNREAD_LITERAL", (3, 5), "text")
    read: Read = {"statements": [statement], "relations": [], "residuals": [residual]}
    assert absolute(read, structure.observations) == read


def test_absolute_carries_a_block_local_span_to_the_card() -> None:
    text = "# Foo\n\nSome text here.\n"
    structure = read_structure(text)
    block = next(o.block for o in structure.observations if o.text.startswith("Some"))
    body = Literal("artifact:0", "supports", "text", "positive")
    statement = Statement(
        "s", f"block:{block}", body, Rule("r", "1"), (5, 9), Standing(Status.KNOWN, Resolution.RESOLVED), "this_model"
    )
    out = absolute({"statements": [statement], "relations": [], "residuals": []}, structure.observations)
    (moved,) = out["statements"]
    assert moved.span is not None
    assert text[moved.span[0] : moved.span[1]] == "text"


# --- the closure: a later designation resolves an earlier reference --------------------------------------------------

CLOSURE_CARD = "# Foo-AWQ\n\nThe base model supports vision.\n\nLineage note: Zed-9B.\n"


def _empty() -> Read:
    return {"statements": [], "relations": [], "residuals": []}


def _unit_statement(env: Environment, context: Context, prefix: str, text: str, subject: str, scope: str, predicate: str, value: str) -> Read:
    out = _empty()
    for unit in env.readings.units_in(context.id):
        if unit.kind == "BODY" and unit.text.startswith(prefix):
            span = env.structure.observations[unit.block].source_span(*unit.span)
            body = Literal(subject, predicate, value, "positive", (Provenance(EvidenceType.MODEL_CARD, unit.id, "test"),))
            out["statements"].append(
                Statement(
                    f"t:{predicate}:{span[0]}:{span[1]}",
                    unit.id,
                    body,
                    Rule("test", "1"),
                    span,
                    Standing(Status.KNOWN, Resolution.RESOLVED),
                    scope,
                )
            )
    return out


def _base_model_reader(env: Environment, context: Context) -> Read:
    """Reads "The base model supports vision.": bound by role against the current roster, else a typed residual."""
    out = _empty()
    for unit in env.readings.units_in(context.id):
        if unit.kind != "BODY" or not unit.text.startswith("The base model"):
            continue
        span = env.structure.observations[unit.block].source_span(*unit.span)
        binding = bind_subject("the base model", env.roster)
        if binding.participant:
            out["statements"].extend(
                _unit_statement(env, context, "The base model", unit.text, binding.participant, binding.scope, "supports", "vision")[
                    "statements"
                ]
            )
        else:
            out["residuals"].append(
                Residual(
                    f"t:res:{span[0]}",
                    unit.id,
                    "test",
                    binding.reason,
                    span,
                    unit.text,
                    context.id,
                    candidates=binding.candidates,
                )
            )
    return out


def _lineage_reader(env: Environment, context: Context) -> Read:
    """Reads "Lineage note: Zed-9B." as a finetuned_from statement about the disclosed model."""
    return _unit_statement(
        env, context, "Lineage note:", "", env.roster.this_model.id, "this_model", "finetuned_from", "Zed-9B"
    )


READERS = (("base", _base_model_reader), ("lineage", _lineage_reader))


def test_a_later_designation_resolves_an_earlier_reference() -> None:
    structure, readings, roster = _setup(CLOSURE_CARD)
    assert [p.id for p in roster.participants] == ["artifact:0"]
    before = close_reading(structure, readings, roster, READERS[:1])
    assert before.rounds == ()
    assert [r.reason for r in before.graph["residuals"]] == ["UNRESOLVED_SUBJECT"]
    assert not before.graph["statements"]

    closed = close_reading(structure, readings, roster, READERS)
    # the lineage statement established the parent, and the earlier unit was read again against it
    (step,) = closed.rounds
    assert step.established == ("artifact:1",)
    assert step.reread
    assert [p.designation for p in closed.roster.participants][-1] == "Zed-9B"
    assert closed.roster.participants[-1].scope == "base"
    assert closed.roster.participants[-1].standing == "SUPPORTED"
    # the dependent graph is rebuilt: the earlier sentence now carries the resolved subject, and no stale residual
    (supports,) = [s for s in closed.graph["statements"] if _lit(s).predicate == "supports"]
    assert (_lit(supports).subject, supports.scope) == ("artifact:1", "base")
    assert closed.graph["residuals"] == []


def test_the_closure_reaches_a_fixpoint_and_is_idempotent() -> None:
    structure, readings, roster = _setup(CLOSURE_CARD)
    closed = close_reading(structure, readings, roster, READERS)
    again = close_reading(structure, readings, closed.roster, READERS)
    assert again.rounds == ()
    assert again.graph == closed.graph
    assert again.roster is closed.roster


def test_the_closure_is_stable_whichever_way_the_roster_was_reached() -> None:
    structure, readings, roster = _setup(CLOSURE_CARD)
    closed = close_reading(structure, readings, roster, READERS)
    reversed_readers = (READERS[1], READERS[0])
    other = close_reading(structure, readings, roster, reversed_readers)
    assert {s.id for s in other.graph["statements"]} == {s.id for s in closed.graph["statements"]}
    assert [p.id for p in other.roster.participants] == [p.id for p in closed.roster.participants]


def test_a_context_whose_reading_did_not_change_is_not_reported_as_read_again() -> None:
    card = "# Foo-AWQ\n\nThe base model supports vision.\n\n## Notes\n\nLineage note: Zed-9B.\n\n## Other\n\nNothing here.\n"
    structure, readings, roster = _setup(card)
    closed = close_reading(structure, readings, roster, READERS)
    (step,) = closed.rounds
    sentence = next(u for u in readings.units if u.text.startswith("The base model"))
    other = next(u for u in readings.units if u.text == "Nothing here.")
    assert sentence.context in step.reread
    assert other.context not in step.reread


def test_a_dataset_a_later_section_names_re_settles_an_earlier_reference_in_the_real_readers() -> None:
    card = (
        "# Foo-AWQ\n\n## Limitations\n\nAlpaca is noisy.\n\n## Training\n\n"
        "The model was trained on Alpaca and finetuned from Zed-9B.\n"
    )
    structure, readings, roster = _setup(card)
    assert not roster.find("Alpaca")
    closed = close_reading(structure, readings, roster)
    (step,) = closed.rounds
    assert step.established == ("dataset:0",)
    assert closed.roster.find("Alpaca")[0].kind == "DATASET"
    section = next(c for c in readings.contexts if c.functions == ("LIMITATIONS",))
    assert section.id in step.reread
    limitations = dict(CHANNEL_READERS)["limitations"]
    stale = limitations(Environment(structure, readings, roster), section)
    fresh = limitations(Environment(structure, readings, closed.roster), section)
    # before: "Alpaca" named no participant, so the sentence was an open reference between the artifacts
    assert [r.reason for r in stale["residuals"]] == ["UNRESOLVED_REFERENCE"]
    # after: its subject is the dataset the card names, bound, and no reference is left open
    assert not fresh["residuals"]
    assert [_lit(s).subject for s in fresh["statements"]] == ["dataset:0"]
    assert not [r for r in closed.graph["residuals"] if r.reason == "UNRESOLVED_REFERENCE" and r.source == "Alpaca is noisy"]


def test_the_real_cards_need_no_closure_round_and_their_roster_is_unchanged() -> None:
    for card in CARDS:
        structure, readings, roster = _setup(card.read_text(), "me/" + card.stem)
        closed = close_reading(structure, readings, roster)
        assert all(step.established for step in closed.rounds)
        assert closed.roster.participants[: len(roster.participants)] == roster.participants


def test_the_channel_readers_are_the_seven_of_the_spec() -> None:
    assert [name for name, _ in CHANNEL_READERS] == [
        "derivation",
        "capability",
        "training",
        "operating",
        "reported",
        "limitations",
        "governed",
    ]


# --- extend_roster: what establishes a participant --------------------------------------------------------------------


def _statement(
    predicate: str,
    value: str,
    *,
    subject: str = "artifact:0",
    polarity: str = "positive",
    modality: str = "asserted",
    attribution: str = "source",
    condition: str = "",
    standing: Standing | None = None,
) -> Statement:
    body = Literal(subject, predicate, value, polarity, (), modality, attribution, condition)
    return Statement(
        f"s:{predicate}:{value}",
        "t",
        body,
        Rule("test", "1"),
        (0, 1),
        standing or Standing(Status.KNOWN, Resolution.RESOLVED),
        "this_model",
    )


def _roster() -> tuple[Roster, tuple[Any, ...]]:
    structure, readings, roster = _setup("# Foo-AWQ\n\nThis is a quantized version of Base-7B.\n")
    return roster, structure.observations


def test_a_lineage_statement_naming_a_new_designation_establishes_a_parent() -> None:
    roster, observations = _roster()
    grown = extend_roster(roster, [_statement("finetuned_from", "Zed-9B")], observations)
    added = grown.participants[-1]
    assert (added.id, added.kind, added.designation, added.relationships, added.standing) == (
        "artifact:2",
        "PARENT",
        "Zed-9B",
        ("finetuned_from",),
        "SUPPORTED",
    )
    assert added.scope == "base"
    assert added.bases[0].rule == "closure-statement"


def test_trained_on_and_developed_by_establish_a_dataset_and_an_agent() -> None:
    roster, observations = _roster()
    grown = extend_roster(roster, [_statement("trained_on", "Alpaca"), _statement("developed_by", "Acme")], observations)
    kinds = {p.id: (p.kind, p.designation) for p in grown.participants[len(roster.participants) :]}
    assert kinds == {"dataset:0": ("DATASET", "Alpaca"), "agent:0": ("AGENT", "Acme")}


def test_the_same_designation_is_established_once() -> None:
    roster, observations = _roster()
    grown = extend_roster(roster, [_statement("finetuned_from", "Zed-9B"), _statement("derived_from", "zed 9b")], observations)
    assert len(grown.participants) == len(roster.participants) + 1


def test_a_designation_the_roster_already_has_establishes_nothing() -> None:
    roster, observations = _roster()
    assert extend_roster(roster, [_statement("quantized_from", "Base-7B")], observations) is roster


@pytest.mark.parametrize(
    "statement",
    [
        _statement("finetuned_from", "Zed-9B", polarity="negative"),
        _statement("finetuned_from", "Zed-9B", polarity="unresolved"),
        _statement("finetuned_from", "Zed-9B", modality="planned"),
        _statement("finetuned_from", "Zed-9B", condition="only on Tuesdays"),
        _statement("finetuned_from", "Zed-9B", attribution="the authors of Base"),
        _statement("finetuned_from", "Zed-9B", subject="artifact:1"),
        _statement("finetuned_from", "Zed-9B", standing=Standing(Status.PROPOSED, Resolution.CONFLICTING)),
        _statement("finetuned_from", "Zed-9B", standing=Standing(Status.KNOWN, Resolution.UNRESOLVED)),
        _statement("finetuned_from", "a custom model"),
        _statement("finetuned_from", "zed"),
        _statement("finetuned_from", "   "),
        _statement("supports", "Zed-9B"),
        _statement("trained_by", "Zed-9B"),
    ],
)
def test_only_a_plain_resolved_statement_of_the_disclosed_model_establishes_a_participant(statement: Statement) -> None:
    roster, observations = _roster()
    assert extend_roster(roster, [statement], observations) is roster


def test_an_opaque_statement_establishes_nothing() -> None:
    from model_atlas.cards.statement import Opaque

    roster, observations = _roster()
    opaque = Statement("o", "t", Opaque("ref"), Rule("test", "1"), None, Standing(Status.KNOWN, Resolution.RESOLVED), "this_model")
    assert extend_roster(roster, [opaque], observations) is roster


def test_the_basis_of_an_established_participant_anchors_the_statement() -> None:
    text = "# Foo-AWQ\n\nLineage note: Zed-9B.\n"
    structure, readings, roster = _setup(text)
    start = text.index("Zed-9B")
    statement = _statement("finetuned_from", "Zed-9B")
    statement = Statement(
        statement.id, "t", statement.body, statement.rule, (start, start + 6), statement.standing, "this_model"
    )
    grown = extend_roster(roster, [statement], structure.observations)
    (basis,) = grown.participants[-1].bases
    assert basis.field == statement.id
    (anchor,) = basis.anchors
    assert structure.observations[anchor.block].text[anchor.span[0] : anchor.span[1]] == "Zed-9B"
