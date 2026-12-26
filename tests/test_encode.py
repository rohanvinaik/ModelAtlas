"""Tests for the encode contract (T-Enc1): the routing table, the value tables, the cell mask and the items encode emits."""

from __future__ import annotations

from typing import Any

import pytest

from model_atlas.cards.encode import (
    _LIBRARY_POSITION,
    _TASK_POSITION,
    _cell_mask,
    _position_for,
    encode,
    predicate_destination,
)
from model_atlas.cards.statement import Literal, Opaque, Rule, Statement, canonical
from model_atlas.cell import NEG, POS, ZERO
from model_atlas.contract import EvidenceType, Provenance
from model_atlas.db_queries import is_trusted
from model_atlas.standing import Resolution, Standing, Status

MODEL = "org/model-7b"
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


# ---------------------------------------------------------------------------
# predicate_destination: the routing decision.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("predicate", "destination"),
    [
        ("parameter_size", "EFFICIENCY"),
        ("architecture", "ARCHITECTURE"),
        ("task", "CAPABILITY"),
        ("library", "COMPATIBILITY"),
        ("quant_format", "COMPATIBILITY"),
        ("base_model", "LINEAGE"),
        ("quantized_from", "LINEAGE"),
        ("merged_from", "LINEAGE"),
        ("license", "HELD"),
        ("benchmark", "HELD"),
        ("language", "DEFERRED"),
        ("training_data", "DEFERRED"),
        ("facet", "ANCHOR"),
        ("capability", ""),
        ("compatibility_feature", ""),
        ("domain", ""),
        ("tags", ""),
        ("", ""),
        ("Task", ""),
    ],
)
def test_predicate_destination_routes_each_predicate(predicate: str, destination: str) -> None:
    assert predicate_destination(predicate) == destination


# ---------------------------------------------------------------------------
# The card-confirmed tables, transcribed exactly.
# ---------------------------------------------------------------------------


def test_task_table_is_the_card_confirmed_table() -> None:
    groups: list[tuple[list[str], tuple[int, int, list[str]]]] = [
        (
            ["text-generation", "text2text-generation", "fill-mask"],
            (0, 0, ["general-lm"]),
        ),
        (
            [
                "text-classification",
                "token-classification",
                "question-answering",
                "translation",
                "summarization",
                "sentence-similarity",
                "feature-extraction",
            ],
            (1, 1, ["nlp-task"]),
        ),
        (
            ["automatic-speech-recognition", "text-to-speech", "audio-to-audio"],
            (1, 2, ["audio"]),
        ),
        (
            [
                "text-to-image",
                "image-to-text",
                "image-text-to-text",
                "image-to-image",
                "image-classification",
                "text-to-video",
                "image-to-video",
                "any-to-any",
            ],
            (1, 2, ["vision"]),
        ),
    ]
    assert _TASK_POSITION == {value: position for values, position in groups for value in values}


def test_library_table_is_the_card_confirmed_table() -> None:
    groups: list[tuple[list[str], tuple[int, int, list[str]]]] = [
        (["transformers"], (0, 0, ["standard"])),
        (["diffusers"], (1, 1, ["diffusion-runtime"])),
        (["gguf", "llama.cpp"], (1, 1, ["gguf"])),
        (["mlx"], (1, 1, ["mlx"])),
        (["peft"], (1, 1, ["adapter-runtime"])),
        (
            [
                "sentence-transformers",
                "vllm",
                "onnx",
                "onnxruntime",
                "transformers.js",
                "timm",
                "nemo",
            ],
            (1, 1, ["specialized-runtime"]),
        ),
    ]
    assert _LIBRARY_POSITION == {value: position for values, position in groups for value in values}


# ---------------------------------------------------------------------------
# _position_for: a value of a position bank to (sign, depth, nodes), or None.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "position"),
    [
        ("7B", (0, 0, ["7B-class"])),
        ("70B", (1, 3, ["70B-class"])),
        ("1B", (-1, 2, ["1B-class"])),
    ],
)
def test_efficiency_position_reads_the_parameter_band(
    value: str, position: tuple[int, int, list[str]]
) -> None:
    assert _position_for("EFFICIENCY", value) == position


def test_efficiency_unparseable_size_has_no_position() -> None:
    assert _position_for("EFFICIENCY", "big") is None


def test_architecture_position_matches_the_lowercased_model_type() -> None:
    assert _position_for("ARCHITECTURE", "llama") == (0, 0, ["decoder-only"])
    assert _position_for("ARCHITECTURE", "Llama") == (0, 0, ["decoder-only"])
    assert _position_for("ARCHITECTURE", "made-up") is None


@pytest.mark.parametrize(
    ("value", "position"),
    [
        ("text-generation", (0, 0, ["general-lm"])),
        ("text-classification", (1, 1, ["nlp-task"])),
        ("any-to-any", (1, 2, ["vision"])),
    ],
)
def test_capability_position_reads_the_task_table(
    value: str, position: tuple[int, int, list[str]]
) -> None:
    assert _position_for("CAPABILITY", value) == position


def test_capability_unknown_or_differently_cased_task_has_no_position() -> None:
    assert _position_for("CAPABILITY", "made-up") is None
    assert _position_for("CAPABILITY", "Text-Generation") is None


@pytest.mark.parametrize(
    ("value", "position"),
    [
        ("transformers", (0, 0, ["standard"])),
        ("diffusers", (1, 1, ["diffusion-runtime"])),
        ("llama.cpp", (1, 1, ["gguf"])),
        ("vllm", (1, 1, ["specialized-runtime"])),
    ],
)
def test_compatibility_position_reads_the_library_table(
    value: str, position: tuple[int, int, list[str]]
) -> None:
    assert _position_for("COMPATIBILITY", value) == position


def test_compatibility_unknown_library_has_no_position() -> None:
    assert _position_for("COMPATIBILITY", "made-up") is None


# ---------------------------------------------------------------------------
# _cell_mask: the sign of a decided cell, as its four-state mask.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("sign", "mask"), [(1, POS), (0, ZERO), (-1, NEG)])
def test_cell_mask_of_each_decided_sign(sign: int, mask: int) -> None:
    assert _cell_mask(sign) == mask


@pytest.mark.parametrize("sign", [2, -2])
def test_cell_mask_rejects_any_other_sign(sign: int) -> None:
    with pytest.raises(ValueError):
        _cell_mask(sign)


# ---------------------------------------------------------------------------
# encode: a card's statements as the canonical items.
# ---------------------------------------------------------------------------


def test_parameter_size_writes_a_cell_and_a_position() -> None:
    cell, position = encode(MODEL, [_statement("parameter_size", "7B")], captured_at="T")
    assert cell == {
        "op": "upsert",
        "table": "model_position_cells",
        "key": {"model_id": MODEL, "bank": "EFFICIENCY", "layer": "known"},
        "row": {
            "mask": "4",
            "warrant": canonical(WARRANT),
            "reader_version": "frontmatter:1",
        },
        "host": "card_encode",
        "captured_at": "T",
    }
    assert position == {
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
            "reader_version": "frontmatter:1",
        },
        "host": "card_encode",
        "captured_at": "T",
    }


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
    cell, position = encode(MODEL, [_statement("parameter_size", size)])
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth
    assert position["row"]["path_nodes"] == nodes


def test_unparseable_parameter_size_writes_nothing() -> None:
    assert encode(MODEL, [_statement("parameter_size", "big")]) == []


def test_architecture_llama_writes_the_decoder_only_zero() -> None:
    cell, position = encode(MODEL, [_statement("architecture", "llama")])
    assert cell["key"]["bank"] == "ARCHITECTURE"
    assert cell["row"]["mask"] == "4"
    assert position["row"]["path_sign"] == 0
    assert position["row"]["path_depth"] == 0
    assert position["row"]["path_nodes"] == '["decoder-only"]'
    assert position["row"]["zero_state"] == "standard transformer decoder"


def test_unknown_architecture_writes_nothing() -> None:
    assert encode(MODEL, [_statement("architecture", "made-up")]) == []


@pytest.mark.parametrize(
    ("value", "sign", "depth", "mask"),
    [
        ("text-generation", 0, 0, "4"),
        ("text-classification", 1, 1, "1"),
    ],
)
def test_task_writes_a_capability_position(value: str, sign: int, depth: int, mask: str) -> None:
    cell, position = encode(MODEL, [_statement("task", value)])
    assert cell["key"]["bank"] == "CAPABILITY"
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth


def test_unknown_task_writes_nothing() -> None:
    assert encode(MODEL, [_statement("task", "made-up")]) == []


@pytest.mark.parametrize(
    ("predicate", "value", "sign", "depth", "mask"),
    [
        ("library", "transformers", 0, 0, "4"),
        ("library", "diffusers", 1, 1, "1"),
        ("quant_format", "gguf", 1, 1, "1"),
    ],
)
def test_library_and_quant_format_write_a_compatibility_position(
    predicate: str, value: str, sign: int, depth: int, mask: str
) -> None:
    cell, position = encode(MODEL, [_statement(predicate, value)])
    assert cell["key"]["bank"] == "COMPATIBILITY"
    assert cell["row"]["mask"] == mask
    assert position["row"]["path_sign"] == sign
    assert position["row"]["path_depth"] == depth


def test_unknown_library_writes_nothing() -> None:
    assert encode(MODEL, [_statement("library", "made-up")]) == []


def test_base_model_writes_stub_link_cell_and_lineage_position() -> None:
    items = encode(MODEL, [_statement("base_model", "org/m")], captured_at="T")
    assert [item["table"] for item in items] == [
        "models",
        "model_links",
        "model_position_cells",
        "model_positions",
    ]
    stub, link, cell, position = items
    assert stub == {
        "op": "upsert",
        "table": "models",
        "key": {"model_id": "org/m"},
        "row": {"source": "stub", "author": "", "display_name": "m"},
        "host": "card_encode",
        "captured_at": "T",
    }
    assert link == {
        "op": "upsert",
        "table": "model_links",
        "key": {"source_id": MODEL, "target_id": "org/m", "relation": "fine_tuned_from"},
        "row": {
            "weight": 1.0,
            "reader_version": "frontmatter:1",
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
    assert position["row"]["path_nodes"] == '["derived"]'
    assert position["row"]["zero_state"] == "base/foundational model"


@pytest.mark.parametrize(
    ("predicate", "relation"),
    [
        ("base_model", "fine_tuned_from"),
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
    assert items == [
        {
            "op": "upsert",
            "table": "model_metadata",
            "key": {"model_id": MODEL, "key": predicate},
            "row": {"value": value, "value_type": "held_content"},
            "host": "card_encode",
            "captured_at": "T",
        }
    ]


@pytest.mark.parametrize("predicate", ["language", "training_data"])
def test_deferred_predicates_write_nothing(predicate: str) -> None:
    assert encode(MODEL, [_statement(predicate, "en")]) == []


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
    assert encode(MODEL, [statement]) == []


def test_cell_warrant_is_the_canonical_form_of_the_standing_warrant() -> None:
    warrant = (Provenance(EvidenceType.BASE_MODEL, "#/cardData/base_model", "frontmatter"),)
    statement = _statement("parameter_size", "7B", warrant=warrant)
    cell = encode(MODEL, [statement])[0]
    assert cell["row"]["warrant"] == canonical(statement.standing.warrant)
    assert cell["row"]["warrant"] == (
        '[{"class":"Provenance","extractor":"frontmatter",'
        '"source_ref":"#/cardData/base_model","source_type":"base_model"}]'
    )


def test_reader_version_is_the_rule_id_and_version() -> None:
    cell = encode(MODEL, [_statement("parameter_size", "7B")])[0]
    assert cell["row"]["reader_version"] == "frontmatter:1"


def test_a_lineage_statement_stamps_its_position_and_link_with_the_reader_and_standing() -> None:
    statement = _statement("base_model", "org/m")
    items = encode(MODEL, [statement])
    (position,) = _tables(items, "model_positions")
    (link,) = _tables(items, "model_links")
    assert position["row"]["reader_version"] == "frontmatter:1"
    assert is_trusted(position["row"]["reader_version"])
    assert link["row"]["reader_version"] == "frontmatter:1"
    assert is_trusted(link["row"]["reader_version"])
    assert link["row"]["status"] == statement.standing.status.value
    assert link["row"]["resolution"] == statement.standing.resolution.value
    assert link["row"]["warrant"] == canonical(statement.standing.warrant)


def test_items_come_in_statement_order() -> None:
    items = encode(MODEL, [_statement("parameter_size", "7B"), _statement("license", "mit")])
    assert [item["table"] for item in items] == [
        "model_position_cells",
        "model_positions",
        "model_metadata",
    ]


# ---------------------------------------------------------------------------
# The gates: scope, admission, the cell layer, and polarity.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", ["base", "sibling", "variant", "general"])
def test_a_statement_scoped_away_from_this_model_writes_no_position(scope: str) -> None:
    assert encode(MODEL, [_statement("parameter_size", "7B", scope=scope)]) == []


def test_a_proposed_statement_writes_no_position() -> None:
    assert encode(MODEL, [_statement("parameter_size", "7B", status=Status.PROPOSED)]) == []


@pytest.mark.parametrize(
    "resolution", [Resolution.PARTIAL, Resolution.UNRESOLVED, Resolution.CONFLICTING]
)
def test_a_statement_not_resolved_writes_no_position(resolution: Resolution) -> None:
    assert encode(MODEL, [_statement("parameter_size", "7B", resolution=resolution)]) == []


def test_an_interpolated_statement_writes_its_cell_on_the_interpolated_layer() -> None:
    cell, position = encode(
        MODEL, [_statement("parameter_size", "7B", status=Status.INTERPOLATED)]
    )
    assert cell["key"] == {"model_id": MODEL, "bank": "EFFICIENCY", "layer": "interpolated"}
    assert cell["row"]["mask"] == "4"
    assert position["key"] == {"model_id": MODEL, "bank": "EFFICIENCY"}
    assert position["row"]["status"] == "interpolated"


def test_an_interpolated_lineage_statement_writes_its_cell_on_the_interpolated_layer() -> None:
    items = encode(MODEL, [_statement("base_model", "org/m", status=Status.INTERPOLATED)])
    cell = _tables(items, "model_position_cells")[0]
    assert cell["key"]["layer"] == "interpolated"


@pytest.mark.parametrize("polarity", ["negative", "unresolved"])
def test_a_negative_or_unresolved_statement_writes_no_position(polarity: str) -> None:
    assert encode(MODEL, [_statement("parameter_size", "7B", polarity=polarity)]) == []


@pytest.mark.parametrize("polarity", ["negative", "unresolved"])
def test_a_negative_or_unresolved_lineage_writes_no_link_and_no_position(polarity: str) -> None:
    assert encode(MODEL, [_statement("base_model", "org/m", polarity=polarity)]) == []


@pytest.mark.parametrize(
    ("predicate", "value", "status"),
    [("license", "apache-2.0", Status.KNOWN), ("benchmark", "MMLU=71.2", Status.PROPOSED)],
)
def test_a_this_model_held_claim_is_recorded_whatever_its_standing(
    predicate: str, value: str, status: Status
) -> None:
    items = encode(MODEL, [_statement(predicate, value, status=status)])
    assert items == [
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
    assert encode(MODEL, [_statement("license", "mit", scope=scope)]) == []


# ---------------------------------------------------------------------------
# Facet statements: one label-keyed model_anchors item each, weighted by polarity.
# ---------------------------------------------------------------------------


def test_positive_facet_writes_one_anchor_item() -> None:
    items = encode(MODEL, [_statement("facet", "multilingual")], captured_at="T")
    assert items == [
        {
            "op": "upsert",
            "table": "model_anchors",
            "key": {"model_id": MODEL, "anchor_label": "multilingual", "bank": "DOMAIN"},
            "row": {
                "weight": 1.0,
                "status": "known",
                "resolution": "resolved",
                "warrant": canonical(WARRANT),
                "reader_version": "frontmatter:1",
            },
            "host": "card_encode",
            "captured_at": "T",
        }
    ]


def test_negative_facet_writes_weight_minus_one() -> None:
    items = encode(MODEL, [_statement("facet", "multilingual", polarity="negative")])
    assert [item["table"] for item in items] == ["model_anchors"]
    assert items[0]["key"] == {
        "model_id": MODEL,
        "anchor_label": "multilingual",
        "bank": "DOMAIN",
    }
    assert items[0]["row"]["weight"] == -1.0
    assert items[0]["row"]["status"] == "known"
    assert items[0]["row"]["resolution"] == "resolved"


@pytest.mark.parametrize(
    ("predicate", "value", "bank"),
    [
        ("facet", "multilingual", "DOMAIN"),
        ("facet", "quantized", "EFFICIENCY"),
        ("facet", "reasoning", "CAPABILITY"),
        ("facet", "on-device", "COMPATIBILITY"),
    ],
)
def test_facet_predicate_writes_its_own_anchor_bank(predicate: str, value: str, bank: str) -> None:
    items = encode(MODEL, [_statement(predicate, value)])
    assert [item["table"] for item in items] == ["model_anchors"]
    assert items[0]["key"] == {"model_id": MODEL, "anchor_label": value, "bank": bank}


def test_interpolated_facet_is_accepted_and_carries_its_status() -> None:
    items = encode(MODEL, [_statement("facet", "medical", status=Status.INTERPOLATED)])
    assert [item["table"] for item in items] == ["model_anchors"]
    assert items[0]["row"]["status"] == "interpolated"


def test_unresolved_polarity_facet_writes_no_anchor() -> None:
    assert encode(MODEL, [_statement("facet", "multilingual", polarity="unresolved")]) == []


@pytest.mark.parametrize("scope", ["base", "sibling", "variant", "general"])
def test_facet_scoped_away_from_this_model_writes_no_anchor(scope: str) -> None:
    assert encode(MODEL, [_statement("facet", "multilingual", scope=scope)]) == []


def test_proposed_facet_writes_no_anchor() -> None:
    assert encode(MODEL, [_statement("facet", "medical", status=Status.PROPOSED)]) == []
