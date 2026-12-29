"""Tests for the F0 scoped record: the independent dimensions, Relation, Operand, Residual.

Hand-written round-trip and validation checks for the shapes in
`model_atlas.cards.statement` and `model_atlas.cards.relations`.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from model_atlas.cards.relations import (
    ARTIFACT_KINDS,
    COMPOSITIONAL_KINDS,
    Operand,
    Relation,
    Residual,
    canonical,
    from_canonical,
    operand_from_canonical,
    relation_status,
)
from model_atlas.cards.statement import (
    MODALITIES,
    UNRESOLVED_RULE,
    Literal,
    Rule,
    Statement,
    StatementError,
)
from model_atlas.cards.statement import canonical as statement_canonical
from model_atlas.cards.statement import from_canonical as statement_from_canonical
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.standing import Resolution, Standing, Status

PROVENANCE = Provenance(EvidenceType.CONFIG_JSON, "architectures", "extract_deterministic")


def _statement(body: Literal) -> Statement:
    return Statement(
        id="s1",
        source_ref="card",
        body=body,
        rule=UNRESOLVED_RULE,
        span=(0, 20),
        standing=Standing(Status.KNOWN, Resolution.RESOLVED),
        scope="this_model",
    )


def _code(text: str) -> str:
    with pytest.raises(StatementError) as info:
        from_canonical(text)
    return str(info.value)


# ---------------------------------------------------------------------------
# Statement dimensions: polarity, modality, attribution, condition are independent
# ---------------------------------------------------------------------------


def test_literal_defaults_are_asserted_source_unconditional() -> None:
    body = Literal("m", "supports", "vision", "positive")
    assert (body.modality, body.attribution, body.condition) == ("asserted", "source", "")


def test_statement_carries_the_four_dimensions_independently() -> None:
    base = Literal("m", "supports", "vision", "positive")
    variants = [
        Literal("m", "supports", "vision", "negative"),
        Literal("m", "supports", "vision", "positive", modality="planned"),
        Literal("m", "supports", "vision", "positive", attribution="artifact:2"),
        Literal("m", "supports", "vision", "positive", condition="only with the projector"),
    ]
    for changed in variants:
        differing = [
            f
            for f in ("polarity", "modality", "attribution", "condition")
            if getattr(changed, f) != getattr(base, f)
        ]
        assert len(differing) == 1


def test_all_four_dimensions_set_at_once_are_each_kept() -> None:
    body = Literal(
        "base",
        "supports",
        "video",
        "negative",
        modality="possible",
        attribution="author",
        condition="when the projector is loaded",
    )
    back = statement_from_canonical(statement_canonical(_statement(body)))
    assert isinstance(back.body, Literal)
    assert back.body.polarity == "negative"
    assert back.body.modality == "possible"
    assert back.body.attribution == "author"
    assert back.body.condition == "when the projector is loaded"


@pytest.mark.parametrize("modality", sorted(MODALITIES))
def test_each_modality_round_trips(modality: str) -> None:
    s = _statement(Literal("m", "supports", "x", "positive", (PROVENANCE,), modality=modality))
    assert statement_from_canonical(statement_canonical(s)) == s


def test_bad_modality_and_empty_attribution_are_refused() -> None:
    with pytest.raises(StatementError, match="bad_modality"):
        Literal("m", "p", "v", "positive", modality="maybe")
    with pytest.raises(StatementError, match="missing_attribution"):
        Literal("m", "p", "v", "positive", attribution="")


def test_old_canonical_text_without_new_keys_reads_with_defaults() -> None:
    s = _statement(Literal("m", "p", "v", "positive"))
    tree = json.loads(statement_canonical(s))
    for key in ("modality", "attribution", "condition"):
        del tree["body"][key]
    assert statement_from_canonical(json.dumps(tree)) == s


def test_literal_canonical_includes_each_dimension_as_its_own_key() -> None:
    tree = json.loads(
        statement_canonical(_statement(Literal("m", "p", "v", "negative", modality="planned")))
    )
    body = tree["body"]
    assert (body["polarity"], body["modality"], body["attribution"], body["condition"]) == (
        "negative",
        "planned",
        "source",
        "",
    )


def test_event_node_shape_is_subject_predicate_value() -> None:
    body = Literal("model-a", "derived_from", "model-b", "positive")
    assert (body.subject, body.predicate, body.value) == ("model-a", "derived_from", "model-b")


# ---------------------------------------------------------------------------
# Operand
# ---------------------------------------------------------------------------

OPERANDS = [
    Operand("STATEMENT", ref="s1"),
    Operand("RELATION", ref="r1", role="governed"),
    Operand("CONTEXT", ref="c1"),
    Operand("TERM", text="AWQ", span=(4, 7), role="method"),
    Operand("SOURCE", span=(9, 14), expected="TERM"),
    Operand("REFERENCE", span=(9, 11), expected="artifact", candidates=("a1", "a2")),
]


@pytest.mark.parametrize("operand", OPERANDS)
def test_operand_round_trip(operand: Operand) -> None:
    text = canonical(operand)
    assert operand_from_canonical(text) == operand
    assert canonical(operand_from_canonical(text)) == text


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"kind": "NODE"}, "bad_operand_kind"),
        ({"kind": "STATEMENT"}, "missing_operand_ref"),
        ({"kind": "RELATION"}, "missing_operand_ref"),
        ({"kind": "CONTEXT"}, "missing_operand_ref"),
        ({"kind": "TERM"}, "missing_operand_text"),
        ({"kind": "SOURCE", "expected": "TERM"}, "missing_operand_source"),
        ({"kind": "REFERENCE", "span": (0, 1)}, "missing_operand_source"),
    ],
)
def test_operand_validation(kwargs: dict[str, Any], code: str) -> None:
    with pytest.raises(StatementError, match=code):
        Operand(**kwargs)


# ---------------------------------------------------------------------------
# Relation
# ---------------------------------------------------------------------------


def _relation(kind: str, *operands: Operand) -> Relation:
    return Relation(
        id="r:1",
        source_ref="card",
        kind=kind,
        operands=operands,
        status=relation_status(operands),
        rule=Rule("derive", "1", premises=("p",), warrants=("w",)),
        span=(2, 30),
        context="c1",
        evidence=(PROVENANCE,),
    )


def test_artifact_and_compositional_vocabularies_are_distinct() -> None:
    assert ARTIFACT_KINDS.isdisjoint(COMPOSITIONAL_KINDS)
    assert {"is_a", "quantized_from", "evaluated_on", "cites"} <= ARTIFACT_KINDS
    assert {"CONDITION", "CONTRAST", "COMPARISON", "REFERENCE"} <= COMPOSITIONAL_KINDS


@pytest.mark.parametrize("kind", sorted(ARTIFACT_KINDS | COMPOSITIONAL_KINDS))
def test_every_kind_round_trips(kind: str) -> None:
    r = _relation(kind, Operand("TERM", text="x", span=(0, 1)), Operand("STATEMENT", ref="s1"))
    text = canonical(r)
    assert from_canonical(text) == r
    assert canonical(from_canonical(text)) == text


def test_artifact_relation_with_operand_roles_round_trips() -> None:
    r = _relation(
        "quantized_from",
        Operand("TERM", text="Llama-3.3-70B", span=(10, 23), role="source"),
        Operand("TERM", text="AWQ", span=(0, 3), role="method"),
        Operand("TERM", text="GGUF", span=(25, 29), role="container"),
    )
    assert from_canonical(canonical(r)) == r


def test_relation_between_relations_round_trips() -> None:
    inner = _relation("supports", Operand("TERM", text="vision", span=(0, 6)))
    outer = Relation(
        id="r:2",
        source_ref="card",
        kind="CONDITION",
        operands=(Operand("RELATION", ref=inner.id), Operand("STATEMENT", ref="s9")),
        status="READ",
    )
    assert from_canonical(canonical(outer)) == outer


def test_relation_with_context_operand_round_trips() -> None:
    r = Relation("r:3", "card", "ATTRIBUTION", (Operand("CONTEXT", ref="c1"),), "READ")
    assert from_canonical(canonical(r)) == r


def test_status_is_partial_while_an_operand_is_open() -> None:
    open_ref = Operand("REFERENCE", span=(0, 2), expected="artifact", candidates=("a", "b"))
    open_src = Operand("SOURCE", span=(3, 9), expected="TERM")
    closed = Operand("TERM", text="x", span=(0, 1))
    assert relation_status((closed,)) == "READ"
    assert relation_status((closed, open_ref)) == "PARTIAL"
    assert relation_status((open_src,)) == "PARTIAL"
    assert relation_status(()) == "READ"
    r = _relation("CONTRAST", closed, open_ref)
    assert r.status == "PARTIAL"
    assert from_canonical(canonical(r)) == r


@pytest.mark.parametrize(
    ("kind", "status", "operands", "code"),
    [
        ("bogus", "READ", (), "bad_relation_kind"),
        ("supports", "DONE", (), "bad_status"),
        ("supports", "PARTIAL", (), "status_mismatch"),
        ("supports", "READ", (Operand("SOURCE", span=(0, 1), expected="TERM"),), "status_mismatch"),
    ],
)
def test_relation_validation(
    kind: str, status: str, operands: tuple[Operand, ...], code: str
) -> None:
    with pytest.raises(StatementError, match=code):
        Relation("r", "card", kind, operands, status)


def test_relation_without_id_is_refused() -> None:
    with pytest.raises(StatementError, match="missing_id"):
        Relation("", "card", "supports", (), "READ")


def test_relation_from_canonical_revalidates() -> None:
    tree = json.loads(canonical(_relation("supports", Operand("TERM", text="x"))))
    tree["status"] = "PARTIAL"
    assert _code(json.dumps(tree)) == "status_mismatch"
    tree["status"] = "READ"
    tree["kind"] = "nope"
    assert _code(json.dumps(tree)) == "bad_relation_kind"
    del tree["operands"]
    assert _code(json.dumps(tree)) == "missing_key"


# ---------------------------------------------------------------------------
# Residual
# ---------------------------------------------------------------------------


def test_residual_round_trip_keeps_source_and_candidates() -> None:
    res = Residual(
        id="x:1",
        source_ref="card",
        family="derivation",
        reason="UNRESOLVED_REFERENCE",
        span=(40, 44),
        source="this",
        context="c1",
        relation="r:1",
        candidates=("artifact:2", "artifact:3"),
        evidence=(PROVENANCE,),
    )
    text = canonical(res)
    assert from_canonical(text) == res
    assert canonical(from_canonical(text)) == text


def test_residual_minimal_round_trip_and_defaults() -> None:
    res = Residual("x:2", "card", "capability", "UNREAD_LITERAL", (0, 5), "héllo")
    assert (res.context, res.relation, res.candidates, res.evidence) == ("", "", (), ())
    assert from_canonical(canonical(res)) == res


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"id": ""}, "missing_id"),
        ({"reason": "WHATEVER"}, "bad_reason"),
        ({"span": (5, 1)}, "bad_span"),
    ],
)
def test_residual_validation(kwargs: dict[str, Any], code: str) -> None:
    base: dict[str, Any] = {
        "id": "x",
        "source_ref": "c",
        "family": "f",
        "reason": "UNREAD_LITERAL",
        "span": (0, 1),
        "source": "a",
    }
    with pytest.raises(StatementError, match=code):
        Residual(**{**base, **kwargs})


def test_residual_from_canonical_requires_a_span() -> None:
    tree = json.loads(canonical(Residual("x", "c", "f", "UNREAD_LITERAL", (0, 1), "a")))
    tree["span"] = None
    assert _code(json.dumps(tree)) == "missing_key"


# ---------------------------------------------------------------------------
# One pair of functions for the whole record
# ---------------------------------------------------------------------------


def test_canonical_here_accepts_statements_and_decodes_them() -> None:
    s = _statement(Literal("m", "supports", "x", "positive", modality="planned"))
    assert canonical(s) == statement_canonical(s)
    assert from_canonical(canonical(s)) == s


def test_a_mixed_sequence_is_a_json_array_of_canonical_nodes() -> None:
    s = _statement(Literal("m", "p", "v", "positive"))
    r = Relation("r", "card", "supports", (), "READ")
    res = Residual("x", "c", "f", "UNREAD_LITERAL", (0, 1), "a")
    nodes = json.loads(canonical((s, r, res)))
    assert [n["class"] for n in nodes] == ["Statement", "Relation", "Residual"]


def test_from_canonical_error_codes() -> None:
    assert _code("{not json") == "bad_json"
    assert _code(json.dumps({"id": "x"})) == "missing_class"
    assert _code(json.dumps({"class": "Operand"})) == "unknown_class"
