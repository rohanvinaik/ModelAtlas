"""Tests for the atom layer: model_atlas.cards.atoms.

Hand-written from the T-D3 checks. Detective pins atom_form separately, under tests/detective.
"""

from __future__ import annotations

import dataclasses

import pytest

from model_atlas.cards.atoms import ATOM_STATUSES, Atom, atom_form, read_atoms
from model_atlas.cards.blocks import Block


def test_the_declared_statuses() -> None:
    assert ATOM_STATUSES == frozenset({"parsed", "ambiguous", "abstained"})


def test_a_size_token_is_a_size_form() -> None:
    assert atom_form("7B") == "size"
    assert atom_form("1.5B") == "size"
    assert atom_form("355M") == "size"
    assert atom_form("70b") == "size"


def test_a_model_ref_token_is_a_model_ref_form() -> None:
    assert atom_form("meta-llama/Llama-3.1-8B") == "model_ref"


def test_a_quant_marker_is_a_quant_form() -> None:
    assert atom_form("Q4_K_M") == "quant"
    assert atom_form("Q8_0") == "quant"
    assert atom_form("IQ4_XS") == "quant"
    assert atom_form("gguf") == "quant"
    assert atom_form("GGUF") == "quant"


def test_a_quant_marker_matches_in_lower_case() -> None:
    assert atom_form("q4_k_m") == "quant"
    assert atom_form("iq4_xs") == "quant"


def test_a_license_id_is_a_license_form_in_any_case() -> None:
    assert atom_form("apache-2.0") == "license"
    assert atom_form("Apache-2.0") == "license"


def test_a_pipeline_tag_is_a_task_form_in_any_case() -> None:
    assert atom_form("text-generation") == "task"
    assert atom_form("Text-Generation") == "task"


def test_an_ordinary_word_or_an_empty_token_is_no_form() -> None:
    assert atom_form("hello") == ""
    assert atom_form("") == ""


def test_read_atoms_gives_a_size_and_a_license_atom_with_absolute_spans() -> None:
    text = "This 7B model is apache-2.0"
    block = Block(kind="PROSE", text=text, span=(100, 100 + len(text)), level=0, path=())
    atoms = read_atoms(block)
    assert atoms == [
        Atom(span=(105, 107), concept="size", mention="7B", rule_id="form:size", status="parsed"),
        Atom(
            span=(117, 127),
            concept="license",
            mention="apache-2.0",
            rule_id="form:license",
            status="parsed",
        ),
    ]
    for atom in atoms:
        assert text[atom.span[0] - 100 : atom.span[1] - 100] == atom.mention


def test_read_atoms_leaves_a_sentence_stop_out_of_the_mention() -> None:
    text = "Licensed under apache-2.0."
    block = Block(kind="PROSE", text=text, span=(50, 50 + len(text)), level=0, path=())
    assert read_atoms(block) == [
        Atom(
            span=(65, 75),
            concept="license",
            mention="apache-2.0",
            rule_id="form:license",
            status="parsed",
        ),
    ]


def test_read_atoms_leaves_surrounding_dots_out_of_the_span() -> None:
    text = "see ...7B... now"
    block = Block(kind="PROSE", text=text, span=(0, len(text)), level=0, path=())
    assert read_atoms(block) == [
        Atom(span=(7, 9), concept="size", mention="7B", rule_id="form:size", status="parsed"),
    ]


def test_read_atoms_leaves_brackets_out_of_the_mention() -> None:
    text = "a (7B) model"
    block = Block(kind="PROSE", text=text, span=(0, len(text)), level=0, path=())
    assert read_atoms(block) == [
        Atom(span=(3, 5), concept="size", mention="7B", rule_id="form:size", status="parsed"),
    ]


def test_read_atoms_keeps_the_mention_in_its_original_case() -> None:
    text = "Use q4_k_m or Text-Generation."
    block = Block(kind="PROSE", text=text, span=(0, len(text)), level=0, path=())
    assert read_atoms(block) == [
        Atom(span=(4, 10), concept="quant", mention="q4_k_m", rule_id="form:quant", status="parsed"),
        Atom(
            span=(14, 29),
            concept="task",
            mention="Text-Generation",
            rule_id="form:task",
            status="parsed",
        ),
    ]


def test_read_atoms_gives_nothing_for_a_block_with_no_form() -> None:
    text = "hello world ... ,"
    block = Block(kind="PROSE", text=text, span=(0, len(text)), level=0, path=())
    assert read_atoms(block) == []


def test_an_atom_has_no_polarity_subject_or_scope() -> None:
    names = {field.name for field in dataclasses.fields(Atom)}
    assert names == {"span", "concept", "mention", "rule_id", "status", "note"}


@pytest.mark.parametrize("status", ["parsed", "ambiguous", "abstained"])
def test_every_declared_status_is_accepted(status: str) -> None:
    Atom(span=(0, 2), concept="size", mention="7B", rule_id="form:size", status=status)


def test_an_out_of_set_status_raises_value_error() -> None:
    with pytest.raises(ValueError):
        Atom(span=(0, 2), concept="size", mention="7B", rule_id="form:size", status="guessed")
