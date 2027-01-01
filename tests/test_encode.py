"""Tests for the encode contract (T-Enc1): the items encode emits for a card's statements.

`encode` is the statement-only compatibility view over `place`. Every call emits one `model_metadata`
`card_position_cell` snapshot item and stamps its rows `card_place:1`; per-node anchors accompany a position. So an
abstain case is asserted as the INVARIANT (no position, cell, anchor or link written for the bank), by
`_written`, which sets the always-emitted snapshot aside, and not as an exact `== []`.
"""

from __future__ import annotations

from typing import Any

import pytest

from model_atlas.cards.encode import encode
from model_atlas.cards.statement import Literal, Opaque, Rule, Statement, canonical
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.db_queries import is_trusted
from model_atlas.standing import Resolution, Standing, Status

MODEL = "org/model"
READER = "card_place:1"
SNAPSHOT_KEY = "card_position_cell"
WARRANT = (Provenance(EvidenceType.PIPELINE_TAG, "#/cardData/pipeline_tag", "frontmatter"),)


def _statement(
    predicate: str,
    value: str,
    *,
    warrant: tuple[Provenance, ...] = WARRANT,
    scope: str = "this_model",
    status: Status = Status.KNOWN,
    resolution: Resolution = Resolution.RESOLVED,
    polarity: str = "positive",
) -> Statement:
    """A frontmatter statement: KNOWN, RESOLVED, this_model and positive unless stated otherwise."""
    return Statement(
        id=f"fm:{predicate}:0",
        source_ref=f"#/cardData/{predicate}",
        body=Literal(subject="this_model", predicate=predicate, value=value, polarity=polarity),
        rule=Rule("frontmatter", "1"),
        span=None,
        standing=Standing(status=status, resolution=resolution, warrant=warrant),
        scope=scope,
    )


def _tables(items: list[dict[str, Any]], table: str) -> list[dict[str, Any]]:
    return [item for item in items if item["table"] == table]


def _is_snapshot(item: dict[str, Any]) -> bool:
    return item["table"] == "model_metadata" and item["key"]["key"] == SNAPSHOT_KEY


def _written(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every item but the snapshot `encode` emits on every call."""
    return [item for item in items if not _is_snapshot(item)]


def _bank(items: list[dict[str, Any]], table: str, bank: str) -> dict[str, Any]:
    """The one item of `table` for `bank`."""
    (found,) = [item for item in items if item["table"] == table and item["key"].get("bank") == bank]
    return found


def _held(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [item for item in _tables(items, "model_metadata") if not _is_snapshot(item)]


def _no_rows_for(items: list[dict[str, Any]], bank: str) -> bool:
    return not [item for item in items if item["key"].get("bank") == bank]


# ---------------------------------------------------------------------------
# encode: a card's statements as the canonical items.
# ---------------------------------------------------------------------------


def test_every_call_emits_one_snapshot_item_even_for_nothing() -> None:
    for statements in ([], [_statement("parameter_size", "7B")], [_statement("parameter_size", "big")]):
        items = encode(MODEL, statements, captured_at="T")
        snapshots = [item for item in items if _is_snapshot(item)]
        assert len(snapshots) == 1
        assert snapshots[0]["key"] == {"model_id": MODEL, "key": SNAPSHOT_KEY}
        assert snapshots[0]["captured_at"] == "T"


def test_parameter_size_writes_a_cell_a_position_and_its_node_anchor() -> None:
    items = encode(MODEL, [_statement("parameter_size", "7B")], captured_at="T")
    assert _bank(items, "model_position_cells", "EFFICIENCY") == {
        "op": "upsert",
        "table": "model_position_cells",
        "key": {"model_id": MODEL, "bank": "EFFICIENCY", "layer": "known"},
        "row": {
            "mask": "4",
            "warrant": canonical(WARRANT),
            "reader_version": READER,
        },
        "host": "card_encode",
        "captured_at": "T",
    }
    assert _bank(items, "model_positions", "EFFICIENCY") == {
        "op": "upsert",
        "table": "model_positions",
        "key": {"model_id": MODEL, "bank": "EFFICIENCY"},
        "row": {
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": '["7B-class"]',
            "zero_state": "~7B mainstream",
            "confidence": 1.0,
            "evidence": "card:parameter_size",
            "status": "known",
            "resolution": "resolved",
            "reader_version": READER,
        },
        "host": "card_encode",
        "captured_at": "T",
    }
    anchor = _bank(items, "model_anchors", "EFFICIENCY")
    assert anchor["key"] == {"model_id": MODEL, "bank": "EFFICIENCY", "anchor_label": "7B-class"}
    assert (anchor["row"]["status"], anchor["row"]["reader_version"]) == ("known", READER)


@pytest.mark.parametrize(
    ("size", "sign", "depth", "mask", "nodes"),
    [
        ("70B", 1, 3, "1", '["70B-class"]'),
        ("1B", -1, 2, "2", '["1B-class"]'),
    ],
)
def test_parameter_size_bands_set_sign_depth_and_mask(
    size: str, sign: int, depth: int, mask: str, nodes: str
) -> None:
    items = encode(MODEL, [_statement("parameter_size", size)])
    cell = _bank(items, "model_position_cells", "EFFICIENCY")
    position = _bank(items, "model_positions", "EFFICIENCY")
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth
    assert position["row"]["path_nodes"] == nodes


def test_unparseable_parameter_size_writes_nothing() -> None:
    items = encode(MODEL, [_statement("parameter_size", "big")])
    assert _written(items) == []


def test_architecture_llama_writes_the_decoder_only_zero() -> None:
    items = encode(MODEL, [_statement("architecture", "llama")])
    cell = _bank(items, "model_position_cells", "ARCHITECTURE")
    position = _bank(items, "model_positions", "ARCHITECTURE")
    assert cell["row"]["mask"] == "4"
    assert position["row"]["path_sign"] == 0
    assert position["row"]["path_depth"] == 0
    assert position["row"]["path_nodes"] == '["decoder-only"]'
    assert position["row"]["zero_state"] == "standard transformer decoder"
    assert _bank(items, "model_anchors", "ARCHITECTURE")["key"]["anchor_label"] == "decoder-only"


def test_unknown_architecture_writes_nothing() -> None:
    assert _written(encode(MODEL, [_statement("architecture", "made-up")])) == []


@pytest.mark.parametrize(
    ("value", "sign", "depth", "mask"),
    [
        ("text-generation", 0, 0, "4"),
        ("text-classification", 1, 1, "1"),
    ],
)
def test_task_writes_a_capability_position(value: str, sign: int, depth: int, mask: str) -> None:
    items = encode(MODEL, [_statement("task", value)])
    cell = _bank(items, "model_position_cells", "CAPABILITY")
    position = _bank(items, "model_positions", "CAPABILITY")
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth
    assert position["row"]["path_nodes"] == f'["{value}"]'  # R61: the task node itself, e.g. (0,0,text-generation)


def test_unknown_task_writes_nothing() -> None:
    assert _written(encode(MODEL, [_statement("task", "made-up")])) == []


@pytest.mark.parametrize(
    ("value", "sign", "depth", "mask"),
    [
        ("transformers", 0, 0, "4"),
        ("diffusers", 1, 1, "1"),
    ],
)
def test_library_writes_a_compatibility_position(value: str, sign: int, depth: int, mask: str) -> None:
    items = encode(MODEL, [_statement("library", value)])
    cell = _bank(items, "model_position_cells", "COMPATIBILITY")
    position = _bank(items, "model_positions", "COMPATIBILITY")
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth


def test_quant_format_is_recorded_as_a_compatibility_membership_cell_with_no_position() -> None:
    # The authored COMPATIBILITY geometry navigates by `runtimes` only (NavigationRule("membership", ("runtimes",))), so a
    # declared quant format is a membership constituent: a known cell, no signed-depth position.
    items = encode(MODEL, [_statement("quant_format", "gguf")])
    cell = _bank(items, "model_position_cells", "COMPATIBILITY")
    assert cell["key"]["layer"] == "known" and cell["row"]["reader_version"] == READER
    assert not _tables(items, "model_positions")


def test_unknown_library_writes_nothing() -> None:
    assert _written(encode(MODEL, [_statement("library", "made-up")])) == []


def test_base_model_writes_stub_link_cell_and_lineage_position() -> None:
    items = encode(MODEL, [_statement("base_model", "org/m")], captured_at="T")
    assert [item["table"] for item in _written(items)] == [
        "model_position_cells",
        "model_positions",
        "models",
        "model_links",
    ]
    cell, position, stub, link = _written(items)
    assert stub == {
        "op": "upsert",
        "table": "models",
        "key": {"model_id": "org/m"},
        "row": {"source": "stub", "author": "", "display_name": "m"},
        "host": "card_encode",
        "captured_at": "T",
    }
    # A bare base_model states descent without saying how: the relation is derived_from, not fine_tuned_from.
    assert link == {
        "op": "upsert",
        "table": "model_links",
        "key": {"source_id": MODEL, "target_id": "org/m", "relation": "derived_from"},
        "row": {
            "weight": 1.0,
            "reader_version": READER,
            "status": "known",
            "resolution": "resolved",
            "warrant": canonical(WARRANT),
        },
        "host": "card_encode",
        "captured_at": "T",
    }
    assert cell["key"] == {"model_id": MODEL, "bank": "LINEAGE", "layer": "known"}
    assert cell["row"]["mask"] == "1"
    assert position["key"] == {"model_id": MODEL, "bank": "LINEAGE"}
    assert position["row"]["path_sign"] == 1
    assert position["row"]["path_depth"] == 1
    assert position["row"]["path_nodes"] == '["derived_from"]'
    assert position["row"]["zero_state"] == "base/foundational model"


@pytest.mark.parametrize(
    ("predicate", "relation"),
    [
        ("base_model", "derived_from"),
        ("quantized_from", "quantized_from"),
        ("merged_from", "merged_from"),
    ],
)
def test_lineage_predicate_sets_its_link_relation(predicate: str, relation: str) -> None:
    items = encode(MODEL, [_statement(predicate, "org/m")])
    links = _tables(items, "model_links")
    assert len(links) == 1
    assert links[0]["key"]["relation"] == relation


@pytest.mark.parametrize(
    ("predicate", "value"),
    [("license", "apache-2.0"), ("benchmark", "MMLU=71.2")],
)
def test_held_content_writes_one_metadata_item_and_no_position(predicate: str, value: str) -> None:
    items = encode(MODEL, [_statement(predicate, value)], captured_at="T")
    assert _held(items) == [
        {
            "op": "upsert",
            "table": "model_metadata",
            "key": {"model_id": MODEL, "key": predicate},
            "row": {"value": value, "value_type": "held_content"},
            "host": "card_encode",
            "captured_at": "T",
        }
    ]
    assert not _tables(items, "model_positions")
    assert not _tables(items, "model_links")


def test_language_is_a_searchable_facet_not_a_domain_position() -> None:
    # R62: a natural language is a searchable FACET, not DOMAIN specialization travel — `en` is the
    # general-knowledge default (the zero), so a language establishes no signed DOMAIN position; it
    # is recorded for lookup but never moves sign/depth. DOMAIN +specialized travels on subject/code.
    items = encode(MODEL, [_statement("language", "en")])
    assert not _tables(items, "model_positions")
    # training_data likewise places no signed-depth DOMAIN position.
    items = encode(MODEL, [_statement("training_data", "en")])
    assert not _tables(items, "model_positions")
    assert _no_rows_for(items, "QUALITY")


def test_opaque_statement_writes_nothing() -> None:
    statement = Statement(
        id="op:0",
        source_ref="span",
        body=Opaque(ref="span-1"),
        rule=Rule("frontmatter", "1"),
        span=None,
        standing=Standing(status=Status.PROPOSED, resolution=Resolution.UNRESOLVED),
        scope="this_model",
    )
    assert _written(encode(MODEL, [statement])) == []


def test_cell_warrant_is_the_canonical_form_of_the_standing_warrant() -> None:
    warrant = (Provenance(EvidenceType.BASE_MODEL, "#/cardData/base_model", "frontmatter"),)
    statement = _statement("parameter_size", "7B", warrant=warrant)
    cell = _bank(encode(MODEL, [statement]), "model_position_cells", "EFFICIENCY")
    assert cell["row"]["warrant"] == canonical(statement.standing.warrant)
    assert cell["row"]["warrant"] == (
        '[{"class":"Provenance","extractor":"frontmatter",'
        '"source_ref":"#/cardData/base_model","source_type":"base_model"}]'
    )


def test_reader_version_is_the_placement_reader() -> None:
    cell = _bank(encode(MODEL, [_statement("parameter_size", "7B")]), "model_position_cells", "EFFICIENCY")
    assert cell["row"]["reader_version"] == READER


def test_a_lineage_statement_stamps_its_position_and_link_with_the_reader_and_standing() -> None:
    statement = _statement("base_model", "org/m")
    items = encode(MODEL, [statement])
    (position,) = _tables(items, "model_positions")
    (link,) = _tables(items, "model_links")
    assert position["row"]["reader_version"] == READER
    assert is_trusted(position["row"]["reader_version"])
    assert link["row"]["reader_version"] == READER
    assert is_trusted(link["row"]["reader_version"])
    assert link["row"]["status"] == statement.standing.status.value
    assert link["row"]["resolution"] == statement.standing.resolution.value
    assert link["row"]["warrant"] == canonical(statement.standing.warrant)


def test_items_come_in_a_deterministic_structural_order_independent_of_statement_order() -> None:
    # Held content first, then each bank in bank order (a bank's cell, position, anchors), then the snapshot last. The
    # order is a function of the reading, not of the order the statements were stated in.
    forward = encode(MODEL, [_statement("parameter_size", "7B"), _statement("license", "mit")])
    reverse = encode(MODEL, [_statement("license", "mit"), _statement("parameter_size", "7B")])
    assert forward == reverse
    assert [item["table"] for item in forward][:4] == [
        "model_metadata",
        "model_position_cells",
        "model_positions",
        "model_anchors",
    ]
    assert _is_snapshot(forward[-1])


# ---------------------------------------------------------------------------
# The gates: scope, admission, the cell layer, and polarity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["base", "sibling", "variant", "general"])
def test_a_statement_scoped_away_from_this_model_writes_no_position(scope: str) -> None:
    items = encode(MODEL, [_statement("parameter_size", "7B", scope=scope)])
    assert _written(items) == []
    assert _no_rows_for(items, "EFFICIENCY")


def test_a_proposed_statement_writes_no_position() -> None:
    assert _written(encode(MODEL, [_statement("parameter_size", "7B", status=Status.PROPOSED)])) == []


@pytest.mark.parametrize(
    "resolution", [Resolution.PARTIAL, Resolution.UNRESOLVED, Resolution.CONFLICTING]
)
def test_a_statement_not_resolved_writes_no_position(resolution: Resolution) -> None:
    assert _written(encode(MODEL, [_statement("parameter_size", "7B", resolution=resolution)])) == []


def test_an_interpolated_statement_writes_its_cell_on_the_interpolated_layer() -> None:
    items = encode(MODEL, [_statement("parameter_size", "7B", status=Status.INTERPOLATED)])
    cell = _bank(items, "model_position_cells", "EFFICIENCY")
    position = _bank(items, "model_positions", "EFFICIENCY")
    assert cell["key"] == {"model_id": MODEL, "bank": "EFFICIENCY", "layer": "interpolated"}
    assert cell["row"]["mask"] == "4"
    assert position["key"] == {"model_id": MODEL, "bank": "EFFICIENCY"}
    assert position["row"]["status"] == "interpolated"


def test_an_interpolated_lineage_statement_writes_its_cell_on_the_interpolated_layer() -> None:
    items = encode(MODEL, [_statement("base_model", "org/m", status=Status.INTERPOLATED)])
    cell = _bank(items, "model_position_cells", "LINEAGE")
    assert cell["key"]["layer"] == "interpolated"


@pytest.mark.parametrize("polarity", ["negative", "unresolved"])
def test_a_negative_or_unresolved_statement_writes_no_position(polarity: str) -> None:
    assert _written(encode(MODEL, [_statement("parameter_size", "7B", polarity=polarity)])) == []


@pytest.mark.parametrize("polarity", ["negative", "unresolved"])
def test_a_negative_or_unresolved_lineage_writes_no_link_and_no_position(polarity: str) -> None:
    items = encode(MODEL, [_statement("base_model", "org/m", polarity=polarity)])
    assert _written(items) == []
    assert not _tables(items, "model_links") and _no_rows_for(items, "LINEAGE")


@pytest.mark.parametrize(
    ("predicate", "value", "status"),
    [("license", "apache-2.0", Status.KNOWN), ("benchmark", "MMLU=71.2", Status.PROPOSED)],
)
def test_a_this_model_held_claim_is_recorded_whatever_its_standing(
    predicate: str, value: str, status: Status
) -> None:
    items = encode(MODEL, [_statement(predicate, value, status=status)])
    assert _held(items) == [
        {
            "op": "upsert",
            "table": "model_metadata",
            "key": {"model_id": MODEL, "key": predicate},
            "row": {"value": value, "value_type": "held_content"},
            "host": "card_encode",
            "captured_at": "",
        }
    ]


@pytest.mark.parametrize("scope", ["base", "sibling", "variant", "general"])
def test_held_content_scoped_away_from_this_model_writes_nothing(scope: str) -> None:
    assert _written(encode(MODEL, [_statement("license", "mit", scope=scope)])) == []


def test_quality_is_never_written_and_neither_are_its_anchors() -> None:
    # QUALITY is derive-only (R35): whatever the card states, no QUALITY position, cell, anchor or link is encoded.
    statements = [
        _statement("parameter_size", "7B"),
        _statement("architecture", "llama"),
        _statement("task", "text-generation"),
        _statement("library", "transformers"),
        _statement("base_model", "org/m"),
        _statement("license", "mit"),
        _statement("language", "en"),
    ]
    assert _no_rows_for(encode(MODEL, statements), "QUALITY")
