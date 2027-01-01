"""Unknown bank positions must stay absent, not be written as the zero state.

`BankPosition()` defaults to `sign=0, depth=0`, and `_extract_efficiency(None)`
returned exactly that — so a model whose parameter count could not be
extracted was recorded as sitting at the EFFICIENCY zero state, which *claims*
"this is a mainstream ~7B model".

Measured on the v0.4.0 corpus: 32,697 models sat at `(0,0)`, and 23,352 of
them — 71% — were there only because no size was known. `zai-org/GLM-4.6`
(~355B) is one, which is why it satisfies `efficiency=0` perfectly and no
`max_depth` ceiling can exclude it: depth 0 is inside every bound.

Absence is not a free pass — `_nav_bank_alignment` applies
`NAVIGATE_MISSING_BANK_PENALTY` to a bank with no position. Unknown should
cost something; it should not masquerade as a match.
"""

from __future__ import annotations

from model_atlas.extraction.deterministic import (
    ModelInput,
    _estimate_params_billions,
    _extract_architecture,
    _extract_efficiency,
    extract,
)
from model_atlas.extraction.primitives import BankPosition
from model_atlas.standing import Status


def test_a_known_size_is_positioned():
    pos, anchors = _extract_efficiency(7.0)
    assert pos.known is True
    assert (pos.sign, pos.depth) == (0, 0)  # 7B IS the zero state, legitimately
    assert anchors


def test_an_unknown_size_is_not_positioned():
    pos, _ = _extract_efficiency(None)
    assert pos.known is False


def test_unknown_is_distinguishable_from_a_genuine_zero_state():
    """The whole defect in one assertion: before this, both were (0, 0)."""
    genuine, _ = _extract_efficiency(7.0)
    unknown, _ = _extract_efficiency(None)
    assert (genuine.sign, genuine.depth) == (unknown.sign, unknown.depth)
    assert genuine.known != unknown.known


def test_a_size_outside_every_bucket_is_also_unknown():
    """Knowing the number but failing to place it on the bank is still not
    knowing the position."""
    pos, _ = _extract_efficiency(-1.0)
    assert pos.known is False


def test_small_and_large_sizes_stay_positioned():
    for size in (0.3, 1.5, 13.0, 70.0, 400.0):
        pos, _ = _extract_efficiency(size)
        assert pos.known is True, f"{size}B should be positionable"


def test_bank_position_defaults_to_known():
    """Only the extractors that lack a fact should opt out, so every other
    construction site keeps its current meaning."""
    assert BankPosition().known is True
    assert BankPosition(sign=1, depth=2).known is True


def test_unknown_positions_are_skipped_by_the_write_path():
    """Placement emits one position per bank it could place, so no `model_positions`
    row is written for a bank we could not place (a model whose name, card, config and safetensors state no size)."""
    from model_atlas.extraction.pipeline import build_placement
    from model_atlas.sources.context import ModelContext

    # No card, config or safetensors count states anything, and the name states no size.
    inp = ModelInput(model_id="org/Model", author="org", pipeline_tag=None, tags=["7B"])
    ctx = ModelContext(model_input=inp, card_text="", base_model=None, last_modified=None)
    items = build_placement(ctx, "2026-12-24T00:00:00Z").items
    banks = {i["key"]["bank"] for i in items if i["table"] == "model_positions"}
    assert "EFFICIENCY" not in banks  # unknown is absent, never the zero state
    assert "ARCHITECTURE" not in banks
    # And a model that DOES state a size is positioned on that bank.
    sized = ModelInput(
        model_id="org/Model-7B", author="org", tags=["7B"],
        safetensors_info={"parameters": {"BF16": 7_000_000_000}},
    )
    ctx = ModelContext(model_input=sized, card_text="", base_model=None, last_modified=None)
    items = build_placement(ctx, "2026-12-24T00:00:00Z").items
    assert "EFFICIENCY" in {i["key"]["bank"] for i in items if i["table"] == "model_positions"}


# --- A2b: an estimate is INTERPOLATED; a no-basis architecture is ABSENT ---


def test_a_name_parsed_size_reports_the_name_parse_basis():
    """A size read from the model ID is an estimate, and the basis says so."""
    assert _estimate_params_billions("meta/Llama-7B", [], None) == (7.0, "name_parse")


def test_a_safetensors_size_reports_the_safetensors_basis():
    result = _estimate_params_billions("x/y", [], {"total": 14_000_000_000})
    assert result is not None
    assert result[1] == "safetensors"


def test_no_size_in_the_name_or_safetensors_is_none():
    assert _estimate_params_billions("x/y", [], None) is None


def test_a_name_parsed_size_is_interpolated():
    pos, _ = _extract_efficiency(7.0, Status.INTERPOLATED)
    assert pos.status is Status.INTERPOLATED
    assert pos.known is True


def test_a_safetensors_size_is_known():
    pos, _ = _extract_efficiency(7.0, Status.KNOWN)
    assert pos.status is Status.KNOWN


def test_a_size_passed_without_a_status_is_known():
    pos, _ = _extract_efficiency(7.0)
    assert pos.status is Status.KNOWN


def test_the_no_basis_architecture_is_absent_with_no_nodes():
    """The old default wrote ['unknown'] as a KNOWN fact; now it is absent."""
    pos = _extract_architecture(None, "", "")
    assert pos.known is False
    assert pos.nodes == []


def test_a_config_architecture_stays_known():
    pos = _extract_architecture({"architectures": ["LlamaForCausalLM"]})
    assert pos.known is True
    assert pos.status is Status.KNOWN
    assert pos.nodes == ["decoder-only"]


def test_a_pipeline_tag_architecture_is_inferred():
    pos = _extract_architecture(None, "object-detection", "")
    assert pos.known is True
    assert pos.status is Status.INTERPOLATED
    assert (pos.sign, pos.depth) == (1, 1)


def test_extract_names_a_name_parsed_size_interpolated():
    result = extract(ModelInput(model_id="meta/Llama-7B"))
    assert result.efficiency.status is Status.INTERPOLATED
    assert result.efficiency.known is True
    assert "7B-class" in [a.label for a in result.anchors if a.bank == "EFFICIENCY"]


def test_extract_keeps_a_safetensors_size_known():
    result = extract(ModelInput(model_id="x/y", safetensors_info={"total": 14_000_000_000}))
    assert result.efficiency.status is Status.KNOWN
    assert result.efficiency.known is True


def test_extract_with_no_size_leaves_efficiency_absent():
    result = extract(ModelInput(model_id="x/y"))
    assert result.efficiency.known is False


def test_extract_with_no_basis_architecture_emits_no_unknown_anchor():
    result = extract(ModelInput(model_id="test/bare-model"))
    assert result.architecture.known is False
    assert [a for a in result.anchors if a.bank == "ARCHITECTURE"] == []


def test_extract_keeps_a_pipeline_tag_architecture_as_inferred():
    """The pipeline_tag fallback is a cross-domain guess, so it is INTERPOLATED (inferred, R36), not KNOWN."""
    result = extract(ModelInput(model_id="test/fill-mask-model", pipeline_tag="fill-mask"))
    assert result.architecture.known is True
    assert result.architecture.status is Status.INTERPOLATED
    assert result.architecture.nodes == ["encoder-only"]
