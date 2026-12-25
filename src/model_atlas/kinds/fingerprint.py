"""Class-level fingerprint of one model's HF facts.

ARC design law: the fingerprint is class-level only. It is a pure function of
an HFFacts and reads nothing derived from the model id or the author/org.
"""

from __future__ import annotations

from ..certifier.rules import HFFacts

_FORMAT_MARKERS: tuple[str, ...] = ("gguf", "gptq", "awq", "exl2", "mlx", "onnx")


def fingerprint(facts: HFFacts) -> frozenset[str]:
    """Bucketed, class-level feature strings for one model's HF facts."""
    lowered_tags = [tag.lower() for tag in facts.tags]
    architectures = facts.config.get("architectures")
    if facts.model_type:
        arch = facts.model_type.lower()
    elif architectures:
        arch = architectures[0].lower()
    else:
        arch = "unknown"
    features: set[str] = {
        f"task:{facts.pipeline_tag or 'none'}",
        f"arch:{arch}",
        f"lib:{facts.library_name or 'none'}",
    }
    for marker in _FORMAT_MARKERS:
        if any(marker in tag for tag in lowered_tags):
            features.add(f"fmt:{marker}")
    if "peft_type" in facts.config or any(
        "adapter" in tag or "lora" in tag for tag in lowered_tags
    ):
        features.add("adapter")
    if facts.safetensors_present:
        features.add("safetensors")
    return frozenset(features)
