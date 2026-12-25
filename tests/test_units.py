"""Tests for the contextual objects: model_atlas.cards.units.

Hand-written from the T-D3b checks and the readings the lead confirmed: a nested heading opens its own section, the
leading section holds the front matter, a duplicate points at the first copy, and a key trims both ends. Detective
pins `_object_standing` separately, under tests/detective.
"""

from __future__ import annotations

import dataclasses

from model_atlas.cards.blocks import split_card
from model_atlas.cards.sections import PURPOSES
from model_atlas.cards.units import OBJECT_STANDINGS, Object, _object_standing, read_objects


def _objects(text: str) -> list[Object]:
    return read_objects(split_card(text))


def test_the_declared_standings() -> None:
    assert OBJECT_STANDINGS == frozenset({"EXPLICIT", "UNRESOLVED"})


def test_a_named_purpose_is_explicit_and_unknown_is_unresolved() -> None:
    assert _object_standing("DESCRIPTION") == "EXPLICIT"
    assert _object_standing("CREDITS") == "EXPLICIT"
    assert _object_standing("UNKNOWN") == "UNRESOLVED"


def test_every_purpose_has_a_declared_standing() -> None:
    assert {_object_standing(purpose) for purpose in PURPOSES} <= OBJECT_STANDINGS


def test_described_sections_get_their_purposes_and_standing() -> None:
    text = (
        "## Model Description\n\nA 7B model.\n\n"
        "## License\n\nApache-2.0.\n\n"
        "## Acknowledgements\n\nThanks to apache-2.0 contributors.\n"
    )
    objects = _objects(text)
    assert [o.purpose for o in objects] == ["DESCRIPTION", "LICENSE", "CREDITS"]
    assert [o.id for o in objects] == ["obj:0", "obj:1", "obj:2"]
    assert [o.standing for o in objects] == ["EXPLICIT", "EXPLICIT", "EXPLICIT"]
    assert [o.boilerplate for o in objects] == [False, False, True]


def test_a_credits_section_is_boilerplate_and_yields_no_atoms() -> None:
    objects = _objects("## Acknowledgements\n\nThanks to apache-2.0 contributors.\n")
    assert objects[0].boilerplate is True
    assert objects[0].atoms == ()


def test_a_bespoke_heading_is_an_unknown_unresolved_object() -> None:
    objects = _objects("## Totally Bespoke\n\nSome text here.\n")
    assert len(objects) == 1
    assert objects[0].purpose == "UNKNOWN"
    assert objects[0].standing == "UNRESOLVED"
    assert objects[0].boilerplate is False


def test_blocks_before_any_heading_form_a_leading_unknown_unresolved_object() -> None:
    objects = _objects("Some preamble text.\n\n## Model Description\n\nA body.\n")
    assert [o.id for o in objects] == ["obj:0", "obj:1"]
    assert objects[0].purpose == "UNKNOWN"
    assert objects[0].standing == "UNRESOLVED"
    assert objects[1].purpose == "DESCRIPTION"


def test_the_front_matter_is_part_of_the_leading_object() -> None:
    objects = _objects("---\nlicense: apache-2.0\n---\n\n## Model Description\n\nA body.\n")
    assert objects[0].purpose == "UNKNOWN"
    assert [atom.mention for atom in objects[0].atoms] == ["apache-2.0"]
    assert objects[1].purpose == "DESCRIPTION"


def test_a_card_that_opens_with_a_heading_has_no_leading_object() -> None:
    objects = _objects("## Model Description\n\nA body.\n")
    assert [o.id for o in objects] == ["obj:0"]
    assert objects[0].purpose == "DESCRIPTION"


def test_no_blocks_give_no_objects() -> None:
    assert read_objects(split_card("")) == []


def test_atoms_from_a_body_land_on_its_object_with_absolute_spans() -> None:
    text = "## Model Description\n\nThe 7B model is apache-2.0.\n"
    objects = _objects(text)
    assert [atom.mention for atom in objects[0].atoms] == ["7B", "apache-2.0"]
    for atom in objects[0].atoms:
        assert text[atom.span[0] : atom.span[1]] == atom.mention
    assert objects[0].extent == (0, len(text))


def test_a_heading_with_no_body_has_its_heading_as_extent_and_no_atoms() -> None:
    text = "## Model Description\n## License\n\nApache-2.0.\n"
    objects = _objects(text)
    assert objects[0].extent == (0, len("## Model Description\n"))
    assert objects[0].atoms == ()


def test_a_nested_heading_opens_its_own_section_and_bounds_its_parent() -> None:
    text = "## Training\n\nThe parent body.\n\n### Sub Topic\n\nThe child body.\n"
    objects = _objects(text)
    assert [o.purpose for o in objects] == ["TRAINING", "UNKNOWN"]
    child_heading = text.index("### Sub Topic")
    parent_body_end = text.index("The parent body.") + len("The parent body.\n")
    assert objects[0].extent == (0, parent_body_end)
    assert objects[1].extent == (child_heading, len(text))


def test_a_section_repeating_an_earlier_body_is_its_duplicate() -> None:
    text = "## Usage\n\nThe same words here.\n\n## Uses\n\nThe same words here.\n"
    objects = _objects(text)
    assert [o.duplicate_of for o in objects] == [None, "obj:0"]


def test_a_later_copy_points_at_the_first_section_with_that_body() -> None:
    text = (
        "## Usage\n\nThe same words here.\n\n"
        "## Uses\n\nThe same words here.\n\n"
        "## Inference\n\nThe same words here.\n"
    )
    objects = _objects(text)
    assert [o.duplicate_of for o in objects] == [None, "obj:0", "obj:0"]


def test_a_body_that_differs_is_not_a_duplicate() -> None:
    objects = _objects("## Usage\n\nThe same words here.\n\n## Uses\n\nOther words here.\n")
    assert [o.duplicate_of for o in objects] == [None, None]


def test_a_duplicate_key_ignores_case_internal_spacing_and_final_newline() -> None:
    # The second copy ends without a newline and differs in case and internal spacing.
    objects = _objects("## Usage\n\nThe Same  words here.\n\n## Uses\n\nthe same words here.")
    assert objects[1].duplicate_of == "obj:0"


def test_a_translated_section_is_unresolved_and_not_a_duplicate() -> None:
    objects = _objects("## Model Description\n\nA 7B model.\n\n## Сипаттама\n\nҰлгі 7B.\n")
    assert objects[1].purpose == "UNKNOWN"
    assert objects[1].standing == "UNRESOLVED"
    assert objects[1].duplicate_of is None


def test_an_empty_heading_body_shares_the_empty_key_of_an_earlier_one() -> None:
    objects = _objects("## Usage\n## Uses\n")
    assert objects[1].duplicate_of == "obj:0"


def test_an_object_carries_no_subject_polarity_or_scope() -> None:
    names = {field.name for field in dataclasses.fields(Object)}
    assert names == {"id", "purpose", "standing", "extent", "atoms", "boilerplate", "duplicate_of"}
