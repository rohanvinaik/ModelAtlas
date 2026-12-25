"""Tests for the authored card section table: model_atlas.cards.sections.

Hand-written from the T-D2 checks, the rulings (R11 for the veto) and docs/card-reader-port.md §2.
Detective pins section_purpose and section_admission separately, under tests/detective.
"""

from __future__ import annotations

import pytest

from model_atlas.cards.sections import (
    FACT_TYPES,
    PURPOSES,
    SECTION_TABLE,
    _normalize_heading,
    section_admission,
    section_purpose,
)


def test_model_description_heading() -> None:
    assert section_purpose("## Model Description") == "DESCRIPTION"


def test_usage_at_depth_three() -> None:
    assert section_purpose("### Usage") == "USAGE"


def test_license_heading() -> None:
    assert section_purpose("## License") == "LICENSE"


def test_citation_heading() -> None:
    assert section_purpose("# Citation") == "CITATION"


def test_training_procedure_is_an_exact_entry() -> None:
    assert section_purpose("## Training Procedure") == "TRAINING"


def test_acknowledgements_is_credits() -> None:
    assert section_purpose("## Acknowledgements") == "CREDITS"


def test_bespoke_heading_is_unknown() -> None:
    assert section_purpose("## Some Bespoke Heading") == "UNKNOWN"


def test_link_heading_normalizes_to_its_text() -> None:
    assert section_purpose("## [Intended Use](#x)") == "INTENDED_USE"


def test_text_with_a_trailing_badge_keeps_its_text() -> None:
    assert section_purpose("## Usage ![badge](x)") == "USAGE"


def test_badge_only_heading_is_unknown() -> None:
    heading = "## [![Badge](https://img.shields.io/x)](https://example.com)"
    assert section_purpose(heading) == "UNKNOWN"


def test_family_rule_applies_after_an_exact_miss() -> None:
    assert section_purpose("## Quantization Details") == "FILES"


def test_faq_is_one_key_so_a_bare_faq_is_unknown() -> None:
    assert section_purpose("## FAQ") == "UNKNOWN"
    assert section_purpose("## FAQ / Model Request") == "CREDITS"


def test_leading_tab_is_trimmed() -> None:
    assert section_purpose("## \tUsage") == "USAGE"


@pytest.mark.parametrize(
    ("heading", "key"),
    [
        ("## **Model** Description:", "model description"),
        ("## Usage ![badge](x)", "usage"),
        ("## [Intended Use](#x)", "intended use"),
        ("## Model  \t Description\n", "model description"),
    ],
)
def test_normalize_heading(heading: str, key: str) -> None:
    assert _normalize_heading(heading) == key


def test_authored_table_has_the_56_keys() -> None:
    assert len(SECTION_TABLE) == 56


def test_every_table_key_is_already_normalized() -> None:
    for key in SECTION_TABLE:
        assert _normalize_heading(key) == key


def test_every_table_value_is_a_purpose() -> None:
    assert set(SECTION_TABLE.values()) <= PURPOSES


def test_purposes_has_twelve_members_including_unknown() -> None:
    assert len(PURPOSES) == 12
    assert "UNKNOWN" in PURPOSES


def test_fact_types_is_the_minimal_set() -> None:
    assert FACT_TYPES == frozenset(
        {"benchmark", "eval", "license", "capability", "size", "lineage", "other"}
    )


@pytest.mark.parametrize(
    ("fact_type", "purpose", "expected"),
    [
        ("benchmark", "EVALUATION", "held_content"),
        ("benchmark", "DESCRIPTION", "held_content"),
        ("benchmark", "LIMITATIONS", "held_content"),
        ("benchmark", "CREDITS", "censored"),
        ("eval", "UNKNOWN", "held_content"),
        ("license", "LICENSE", "held_content"),
        ("license", "CITATION", "censored"),
        ("license", "CREDITS", "censored"),
        ("size", "DESCRIPTION", "admitted"),
        ("capability", "CREDITS", "censored"),
        ("lineage", "USAGE", "admitted"),
        ("other", "UNKNOWN", "admitted"),
    ],
)
def test_section_admission(fact_type: str, purpose: str, expected: str) -> None:
    assert section_admission(fact_type, purpose) == expected


def test_unknown_fact_type_takes_the_general_rules() -> None:
    assert section_admission("architecture", "DESCRIPTION") == "admitted"
    assert section_admission("architecture", "CREDITS") == "censored"
