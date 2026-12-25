"""Tests for the statement record (T-0.2): model_atlas.cards.statement.

Hand-written from the brief. Detective pins admission_code separately, under tests/detective.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from model_atlas.cards.statement import (
    POLARITIES,
    SCOPES,
    UNRESOLVED_RULE,
    Literal,
    Opaque,
    Rule,
    Statement,
    StatementError,
    admission_code,
    canonical,
    from_canonical,
)
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.standing import Resolution, Standing, Status

PROVENANCE = Provenance(EvidenceType.CONFIG_JSON, "max_position_embeddings", "extract_deterministic")


def _literal_statement() -> Statement:
    return Statement(
        id="stmt-literal",
        source_ref="cards/model-a.md",
        body=Literal(
            subject="model-a",
            predicate="size",
            value="7B",
            polarity="positive",
            evidence=(PROVENANCE,),
        ),
        rule=UNRESOLVED_RULE,
        span=(3, 17),
        standing=Standing(Status.KNOWN, Resolution.RESOLVED, (PROVENANCE,)),
        scope="this_model",
    )


def _opaque_statement() -> Statement:
    return Statement(
        id="stmt-opaque",
        source_ref="cards/model-a.md",
        body=Opaque(ref="span:40-52"),
        rule=Rule("cite", "1", premises=("p1",), warrants=("w1",)),
        span=None,
        standing=Standing(Status.INTERPOLATED, Resolution.PARTIAL),
        scope="base",
    )


def _tree(s: Statement) -> dict[str, Any]:
    tree: dict[str, Any] = json.loads(canonical(s))
    return tree


def _code_of(text: str) -> str:
    with pytest.raises(StatementError) as excinfo:
        from_canonical(text)
    return str(excinfo.value)


# ---------------------------------------------------------------------------
# Vocabularies and the constructor checks
# ---------------------------------------------------------------------------


def test_vocabularies_are_the_closed_sets() -> None:
    assert POLARITIES == frozenset({"positive", "negative", "unresolved"})
    assert SCOPES == frozenset({"this_model", "base", "sibling", "variant", "general"})


def test_bad_polarity_raises() -> None:
    with pytest.raises(StatementError) as excinfo:
        Literal(subject="a", predicate="b", value="c", polarity="maybe")
    assert str(excinfo.value) == "bad_polarity"


def test_missing_id_raises() -> None:
    with pytest.raises(StatementError) as excinfo:
        Statement(
            id="",
            source_ref="r",
            body=Opaque(ref="x"),
            rule=UNRESOLVED_RULE,
            span=None,
            standing=Standing(Status.KNOWN, Resolution.RESOLVED),
            scope="general",
        )
    assert str(excinfo.value) == "missing_id"


def test_missing_rule_raises() -> None:
    with pytest.raises(StatementError) as excinfo:
        Statement(
            id="s",
            source_ref="r",
            body=Opaque(ref="x"),
            rule=None,  # type: ignore[arg-type]
            span=None,
            standing=Standing(Status.KNOWN, Resolution.RESOLVED),
            scope="general",
        )
    assert str(excinfo.value) == "missing_rule"


def test_bad_scope_raises() -> None:
    with pytest.raises(StatementError) as excinfo:
        Statement(
            id="s",
            source_ref="r",
            body=Opaque(ref="x"),
            rule=UNRESOLVED_RULE,
            span=None,
            standing=Standing(Status.KNOWN, Resolution.RESOLVED),
            scope="everywhere",
        )
    assert str(excinfo.value) == "bad_scope"


# ---------------------------------------------------------------------------
# admission_code: the precedence over all twelve status x resolution pairs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "resolution", "without_interpolated", "with_interpolated"),
    [
        (Status.KNOWN, Resolution.RESOLVED, "accepted", "accepted"),
        (Status.KNOWN, Resolution.PARTIAL, "resolution_unresolved", "resolution_unresolved"),
        (Status.KNOWN, Resolution.UNRESOLVED, "resolution_unresolved", "resolution_unresolved"),
        (Status.KNOWN, Resolution.CONFLICTING, "resolution_unresolved", "resolution_unresolved"),
        (Status.INTERPOLATED, Resolution.RESOLVED, "standing_not_accepted", "accepted"),
        (Status.INTERPOLATED, Resolution.PARTIAL, "resolution_unresolved", "resolution_unresolved"),
        (
            Status.INTERPOLATED,
            Resolution.UNRESOLVED,
            "resolution_unresolved",
            "resolution_unresolved",
        ),
        (
            Status.INTERPOLATED,
            Resolution.CONFLICTING,
            "resolution_unresolved",
            "resolution_unresolved",
        ),
        (Status.PROPOSED, Resolution.RESOLVED, "proposed_refused", "proposed_refused"),
        (Status.PROPOSED, Resolution.PARTIAL, "proposed_refused", "proposed_refused"),
        (Status.PROPOSED, Resolution.UNRESOLVED, "proposed_refused", "proposed_refused"),
        (Status.PROPOSED, Resolution.CONFLICTING, "proposed_refused", "proposed_refused"),
    ],
)
def test_admission_code_over_every_status_and_resolution(
    status: Status,
    resolution: Resolution,
    without_interpolated: str,
    with_interpolated: str,
) -> None:
    s = Standing(status, resolution)
    assert admission_code(s) == without_interpolated
    assert admission_code(s, accepts_interpolated=True) == with_interpolated


def test_conflicting_resolution_is_resolution_unresolved() -> None:
    conflicting = Statement(
        id="stmt-conflict",
        source_ref="cards/model-a.md",
        body=Opaque(ref="span:1-2"),
        rule=UNRESOLVED_RULE,
        span=None,
        standing=Standing(Status.KNOWN, Resolution.CONFLICTING),
        scope="general",
    )
    assert admission_code(conflicting.standing) == "resolution_unresolved"


# ---------------------------------------------------------------------------
# canonical / from_canonical: round trips
# ---------------------------------------------------------------------------


def test_literal_statement_round_trips() -> None:
    s = _literal_statement()
    text = canonical(s)
    assert from_canonical(text) == s
    assert canonical(from_canonical(text)) == text


def test_opaque_statement_round_trips() -> None:
    s = _opaque_statement()
    text = canonical(s)
    assert from_canonical(text) == s
    assert canonical(from_canonical(text)) == text


# ---------------------------------------------------------------------------
# canonical: the byte form, pinned for each class
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("obj", "text"),
    [
        (Opaque(ref="x"), '{"class":"Opaque","ref":"x"}'),
        (Opaque(ref="é"), '{"class":"Opaque","ref":"é"}'),
        (
            UNRESOLVED_RULE,
            '{"class":"Rule","id":"unresolved","premises":[],"version":"unresolved","warrants":[]}',
        ),
        (
            Standing(Status.KNOWN, Resolution.RESOLVED),
            '{"class":"Standing","resolution":"resolved","status":"known","warrant":[]}',
        ),
        (
            PROVENANCE,
            '{"class":"Provenance","extractor":"extract_deterministic",'
            '"source_ref":"max_position_embeddings","source_type":"config_json"}',
        ),
    ],
)
def test_canonical_byte_form(obj: object, text: str) -> None:
    assert canonical(obj) == text


# ---------------------------------------------------------------------------
# canonical: a top-level tuple or list is a JSON array of canonical nodes
# ---------------------------------------------------------------------------


def test_empty_tuple_is_empty_array() -> None:
    assert canonical(()) == "[]"


def test_tuple_of_one_provenance_is_array_of_one_node() -> None:
    license_p = Provenance(
        source_type=EvidenceType.LICENSE,
        source_ref="#/cardData/license",
        extractor="frontmatter",
    )
    assert canonical((license_p,)) == (
        '[{"class":"Provenance","extractor":"frontmatter",'
        '"source_ref":"#/cardData/license","source_type":"license"}]'
    )


def test_list_of_provenance_is_array_in_order() -> None:
    license_p = Provenance(
        source_type=EvidenceType.LICENSE,
        source_ref="#/cardData/license",
        extractor="frontmatter",
    )
    assert canonical([PROVENANCE, license_p]) == (
        '[{"class":"Provenance","extractor":"extract_deterministic",'
        '"source_ref":"max_position_embeddings","source_type":"config_json"},'
        '{"class":"Provenance","extractor":"frontmatter",'
        '"source_ref":"#/cardData/license","source_type":"license"}]'
    )


def test_single_statement_is_still_a_json_object() -> None:
    tree = _tree(_literal_statement())
    assert tree["class"] == "Statement"


# ---------------------------------------------------------------------------
# from_canonical: malformed input raises a code; re-validation runs again
# ---------------------------------------------------------------------------


def test_bad_json_raises() -> None:
    assert _code_of("{not json") == "bad_json"


def test_missing_class_raises() -> None:
    tree = _tree(_opaque_statement())
    del tree["class"]
    assert _code_of(json.dumps(tree)) == "missing_class"


def test_unknown_class_raises() -> None:
    tree = _tree(_opaque_statement())
    tree["body"]["class"] = "Bogus"
    assert _code_of(json.dumps(tree)) == "unknown_class"


def test_bad_enum_raises() -> None:
    tree = _tree(_opaque_statement())
    tree["standing"]["status"] = "bogus"
    assert _code_of(json.dumps(tree)) == "bad_enum"


def test_bad_enum_in_provenance_raises() -> None:
    tree = _tree(_literal_statement())
    tree["standing"]["warrant"][0]["source_type"] = "bogus"
    assert _code_of(json.dumps(tree)) == "bad_enum"


def test_missing_key_raises() -> None:
    tree = _tree(_opaque_statement())
    del tree["scope"]
    assert _code_of(json.dumps(tree)) == "missing_key"


def test_from_canonical_revalidates_the_constructor_checks() -> None:
    polarity = _tree(_literal_statement())
    polarity["body"]["polarity"] = "maybe"
    assert _code_of(json.dumps(polarity)) == "bad_polarity"

    scope = _tree(_opaque_statement())
    scope["scope"] = "everywhere"
    assert _code_of(json.dumps(scope)) == "bad_scope"

    unnamed = _tree(_opaque_statement())
    unnamed["id"] = ""
    assert _code_of(json.dumps(unnamed)) == "missing_id"
