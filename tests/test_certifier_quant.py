"""The quantization rules at the certifier: triggered by the structural quantization_level, and GGUF has no quant rule.

The trusted-build check (the build fires the rules from config and never from the model name) lives in
test_model_record.py, beside the other certified-anchor assertions.
"""

from __future__ import annotations

from model_atlas.certifier import HFFacts, certify
from model_atlas.certifier.rules import ALL_RULES, QUANTIZATION_RULES, RuleTier, _sanity_check_rules
from model_atlas.contract import CertificationOutcome


def _auto_added(facts: HFFacts) -> set[str]:
    result = certify(facts, [])
    return {v.emission.label for v in result.verdicts if v.outcome is CertificationOutcome.AUTO_ADDED}


def test_gptq_quantization_level_auto_adds_the_gptq_set() -> None:
    assert _auto_added(HFFacts(model_id="x", quantization_level="gptq")) == {
        "GPTQ-available",
        "gptq-quantized",
        "quantized",
    }


def test_awq_quantization_level_auto_adds_the_awq_set() -> None:
    assert _auto_added(HFFacts(model_id="x", quantization_level="awq")) == {
        "AWQ-available",
        "awq-quantized",
        "quantized",
    }


def test_empty_quantization_level_fires_neither_quant_rule() -> None:
    assert _auto_added(HFFacts(model_id="x", quantization_level="")) == set()


def test_no_rule_named_quantization_gguf_exists() -> None:
    assert "quantization_gguf" not in {rule.name for rule in ALL_RULES}
    assert [rule.name for rule in QUANTIZATION_RULES] == ["quantization_gptq", "quantization_awq"]


def test_the_quantization_rules_stay_structural() -> None:
    assert all(rule.tier is RuleTier.STRUCTURAL for rule in QUANTIZATION_RULES)


def test_a_gguf_library_still_gets_gguf_available_from_library_gguf() -> None:
    labels = _auto_added(HFFacts(model_id="acme/x", library_name="gguf"))
    assert {"GGUF-available", "llama-cpp-compatible"} <= labels
    assert "quantized" not in labels


def test_a_gguf_tag_still_gets_gguf_available_from_tag_gguf_variant() -> None:
    assert "GGUF-available" in _auto_added(HFFacts(model_id="acme/x", tags=("gguf",)))


def test_sanity_check_rules_passes() -> None:
    _sanity_check_rules()
