"""Tier 1: Deterministic extraction from HF API fields and config metadata.

Extracts bank positions and metadata from structured fields that have
unambiguous mappings: parameter count, architecture type, dates, downloads,
likes, license, etc.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

from ..standing import Status
from .primitives import (
    AnchorTag,
    ConfigSignals as ConfigSignals,
    _ARCH_MAP,
    _compute_structural_fingerprint as _compute_structural_fingerprint,
    _extract_from_config as _extract_from_config,
    _license_anchors as _license_anchors,
    _license_from_tags as _license_from_tags,
    parameter_totals,
    BankPosition,
    _MODEL_TYPE_MAP,
    _PARAM_RANGES,
    _parse_param_from_text,
)


@dataclass
class ModelInput:
    """Structured input from the HF API for one model."""

    model_id: str
    author: str = ""
    pipeline_tag: str = ""
    tags: list[str] = field(default_factory=list)
    library_name: str = ""
    likes: int = 0
    downloads: int = 0
    created_at: str | None = None
    license_str: str = ""
    safetensors_info: dict | None = None
    config: dict | None = None
    source: str = "huggingface"


@dataclass
class DeterministicResult:
    """Output of deterministic extraction for one model."""

    architecture: BankPosition = field(default_factory=BankPosition)
    efficiency: BankPosition = field(default_factory=BankPosition)
    metadata: dict[str, tuple[str, str]] = field(default_factory=dict)
    anchors: list[AnchorTag] = field(default_factory=list)


def _estimate_params_billions(
    model_id: str,
    tags: list[str],
    safetensors_info: dict | None,
) -> tuple[float, str] | None:
    """Estimate parameter count in billions, and the basis it came from.

    Returns `(value, "safetensors")` when the count came from `safetensors_info`,
    `(value, "name_parse")` when it was parsed from `model_id` or a tag, and None
    when no size is found.
    """
    # 1. Safetensors metadata (most accurate)
    if safetensors_info:
        totals = parameter_totals(safetensors_info)
        if totals:
            if len(set(totals.values())) != 1:
                return None
            return next(iter(totals.values())) / 1e9, "safetensors"

    # 2. Parse from model name (7B, 1.5B, 70b, 0.5b)
    for text in [model_id, *tags]:
        val = _parse_param_from_text(text)
        if val is not None:
            return val, "name_parse"
    return None


_PIPELINE_TAG_ARCH_MAP: dict[str, tuple[int, int, list[str]]] = {
    # text-generation is the canonical pipeline tag for decoder-only LLMs
    # (Llama, Mistral, DeepSeek, GPT-OSS, etc.). Maps to ARCHITECTURE
    # zero-state per docs/DESIGN.md (sign=0, depth=0). The "informative
    # pipeline_tag" carve-out in the DESIGN doc applies here.
    "text-generation": (0, 0, ["decoder-only"]),
    "text2text-generation": (1, 1, ["encoder-decoder"]),
    "object-detection": (1, 1, ["vision-transformer"]),
    "image-classification": (1, 1, ["vision-transformer"]),
    "text-to-image": (1, 2, ["diffusion"]),
    "fill-mask": (1, 1, ["encoder-only"]),
    "token-classification": (1, 1, ["encoder-only"]),
    "sentence-similarity": (1, 1, ["encoder-only"]),
    "translation": (1, 1, ["encoder-decoder"]),
    "summarization": (1, 1, ["encoder-decoder"]),
    "automatic-speech-recognition": (1, 1, ["encoder-decoder"]),
}


def _extract_architecture(
    config: dict | None,
    pipeline_tag: str = "",
    library_name: str = "",
) -> BankPosition:
    """Map model architecture class to ARCHITECTURE bank position.

    Tries architectures[0] in _ARCH_MAP first, then falls back to
    model_type in _MODEL_TYPE_MAP, then pipeline_tag heuristic.
    """
    arch_type = None
    if config and "architectures" in config:
        arch_list = config["architectures"]
        if isinstance(arch_list, list) and arch_list and isinstance(arch_list[0], str):
            arch_type = arch_list[0]

    if arch_type and arch_type in _ARCH_MAP:
        sign, depth, nodes = _ARCH_MAP[arch_type]
        return BankPosition(sign=sign, depth=depth, nodes=list(nodes))

    # Fallback: model_type string
    if config:
        model_type = config.get("model_type")
        if isinstance(model_type, str) and model_type in _MODEL_TYPE_MAP:
            sign, depth, nodes = _MODEL_TYPE_MAP[model_type]
            return BankPosition(sign=sign, depth=depth, nodes=list(nodes))

    # Fallback: pipeline_tag heuristic. A task does not determine the architecture, so this basis is
    # inferred (R36): INTERPOLATED, not KNOWN.
    if pipeline_tag and pipeline_tag in _PIPELINE_TAG_ARCH_MAP:
        sign, depth, nodes = _PIPELINE_TAG_ARCH_MAP[pipeline_tag]
        return BankPosition(sign=sign, depth=depth, nodes=list(nodes), status=Status.INTERPOLATED)

    # No basis for an architecture: leave the position ABSENT rather than write
    # a default as a fact. See BankPosition.known.
    return BankPosition(confidence=0.0, evidence="architecture=unknown")


def _extract_efficiency(
    param_b: float | None,
    status: Status = Status.KNOWN,
) -> tuple[BankPosition, list[str]]:
    """Map parameter count to EFFICIENCY bank position and size anchors.

    `status` is the standing of the size: KNOWN for a count from safetensors,
    INTERPOLATED for one parsed from a name. It is carried on the positioned
    return only; an absent position keeps the default.
    """
    anchors: list[str] = []
    if param_b is None:
        # No size fact — leave the bank UNPOSITIONED rather than asserting the
        # zero state. See BankPosition.known.
        return BankPosition(confidence=0.0, evidence="parameter_count_b=None"), anchors

    for min_b, max_b, sign, depth, anchor in _PARAM_RANGES:
        if min_b <= param_b < max_b:
            anchors.append(anchor)
            if param_b < 4:
                anchors.append("consumer-GPU-viable")
            if param_b < 1:
                anchors.append("edge-deployable")
            return BankPosition(
                sign=sign,
                depth=depth,
                evidence=f"parameter_count_b={param_b:g}",
                status=status,
            ), anchors
    # A count we could not place on the bank is still a position we do not
    # know, even though we know the number.
    return BankPosition(
        confidence=0.0, evidence=f"parameter_count_b={param_b:g} unbucketed"
    ), anchors


def _config_anchors(cfg: ConfigSignals) -> list[AnchorTag]:
    """Generate anchors from config signals."""
    anchors: list[AnchorTag] = []
    if cfg.uses_gqa:
        anchors.append(AnchorTag("grouped-query-attention", "ARCHITECTURE"))
    if cfg.rope_scaling_type:
        label = f"rope-{cfg.rope_scaling_type}"
        anchors.append(AnchorTag(label, "ARCHITECTURE"))
    if cfg.quantization_config:
        label = f"{cfg.quantization_config}-quantized"
        anchors.append(AnchorTag(label, "EFFICIENCY"))
    return anchors


@lru_cache(maxsize=256)
def _context_length_anchors(context_length: int | None) -> list[str]:
    """Emit the SINGLE tightest context-length tier the model qualifies for.

    Prior version appended every threshold the value crossed (e.g. a 200k-context
    model got both ``long-context-32k`` and ``long-context-128k``). Downstream
    that produced ~1,755 multi-tier stacks in the canonical DB because 32k
    already implies "≥32k" — any larger tier subsumes it. Keep the single
    tightest bound so the anchor set is minimally-redundant and merges don't
    accrete tier stacks on re-ingest.
    """
    if context_length is None:
        return []
    if context_length >= 1_000_000:
        return ["long-context-1m"]
    if context_length >= 131_072:
        return ["long-context-128k"]
    if context_length >= 32_768:
        return ["long-context-32k"]
    return []


def _add_if_truthy(
    meta: dict[str, tuple[str, str]],
    key: str,
    value: object,
    value_type: str,
) -> None:
    """Add a metadata entry if the value is truthy (not None/0/empty)."""
    if value is not None and value:
        meta[key] = (str(value), value_type)


def _add_if_not_none(
    meta: dict[str, tuple[str, str]],
    key: str,
    value: object,
    value_type: str,
) -> None:
    """Add a metadata entry if the value is not None (allows 0)."""
    if value is not None:
        meta[key] = (str(value), value_type)



def _collect_metadata(
    inp: ModelInput,
    param_b: float | None,
    cfg: ConfigSignals | None = None,
) -> dict[str, tuple[str, str]]:
    """Collect overflow metadata fields."""
    meta: dict[str, tuple[str, str]] = {}
    if param_b:
        meta["parameter_count_b"] = (str(round(param_b, 2)), "float")

    # License: HF's ModelInfo has no `.license` attribute — the value lives in
    # the tag list as `license:apache-2.0`. Every caller was reading a
    # `getattr(info, "license", "")` that is always empty, which is why the
    # corpus carries 0 license rows despite this line existing since day one.
    _add_if_truthy(meta, "license", inp.license_str or _license_from_tags(inp.tags), "str")
    _add_if_truthy(meta, "created_at", inp.created_at, "datetime")

    # ── Raw structural facts (step 1.5 of docs/architecture-upgrade.md) ──
    #
    # Extraction READS these and, until now, discarded them once positions and
    # anchors were derived. A coherence layer needs several INDEPENDENT
    # estimators per bank, and independence means "derived from a different
    # raw fact" — so the raw facts have to survive. Keeping them costs a few
    # metadata rows per model and is the precondition for asking, later,
    # whether the sources agreed.
    if inp.tags:
        meta["tags"] = (json.dumps(sorted(inp.tags)), "json")
    if inp.safetensors_info:
        total = inp.safetensors_info.get("total")
        if isinstance(total, int) and not isinstance(total, bool) and total > 0:
            meta["safetensors_total"] = (str(int(total)), "int")
        params = inp.safetensors_info.get("parameters")
        if isinstance(params, dict) and params:
            meta["safetensors_dtypes"] = (json.dumps(params), "json")
    if inp.config:
        archs = inp.config.get("architectures")
        if archs:
            meta["architectures"] = (json.dumps(archs), "json")
        quant = inp.config.get("quantization_config")
        if quant:
            meta["quantization_config"] = (json.dumps(quant), "json")
    _add_if_truthy(meta, "likes", inp.likes, "int")
    _add_if_truthy(meta, "downloads", inp.downloads, "int")
    _add_if_truthy(meta, "pipeline_tag", inp.pipeline_tag, "str")
    _add_if_truthy(meta, "library_name", inp.library_name, "str")

    if cfg:
        for key, val in [
            ("context_length", cfg.context_length),
            ("vocab_size", cfg.vocab_size),
            ("hidden_size", cfg.hidden_size),
            ("num_layers", cfg.num_layers),
            ("num_heads", cfg.num_heads),
            ("num_kv_heads", cfg.num_kv_heads),
            ("intermediate_size", cfg.intermediate_size),
        ]:
            _add_if_not_none(meta, key, val, "int")
        _add_if_truthy(meta, "model_type", cfg.model_type, "str")
        _add_if_truthy(meta, "torch_dtype", cfg.torch_dtype, "str")
        _add_if_truthy(
            meta, "structural_fingerprint", cfg.structural_fingerprint, "str"
        )

    return meta


def structural_metadata(inp: ModelInput) -> dict[str, tuple[str, str]]:
    """Retain raw fields without running legacy position or model-name inference."""
    return _collect_metadata(inp, None, _extract_from_config(inp.config or {}))


def extract(inp: ModelInput) -> DeterministicResult:
    """Extract deterministic signals from HF API model metadata."""
    # Architecture
    arch = _extract_architecture(inp.config, inp.pipeline_tag, inp.library_name)

    # Config-based signals
    cfg = _extract_from_config(inp.config)
    ctx_anchors = _context_length_anchors(cfg.context_length)
    cfg_anchors = _config_anchors(cfg)

    # Efficiency
    est = _estimate_params_billions(inp.model_id, inp.tags, inp.safetensors_info)
    param_b = est[0] if est is not None else None
    eff_status = Status.KNOWN if (est is None or est[1] == "safetensors") else Status.INTERPOLATED
    efficiency, eff_anchors = _extract_efficiency(param_b, status=eff_status)

    # License anchors
    lic_anchors = _license_anchors(inp.license_str or _license_from_tags(inp.tags))

    # Combine anchors. Each carries its basis (R36): an anchor is inferred when the fact it names rests on an
    # inferred basis, namely the architecture pipeline_tag fallback and the EFFICIENCY name parse. Config-observed and
    # author-stated anchors are not inferred.
    arch_inferred = arch.status is Status.INTERPOLATED
    eff_inferred = eff_status is Status.INTERPOLATED
    all_anchors: list[AnchorTag] = [
        AnchorTag(n, "ARCHITECTURE", inferred=arch_inferred) for n in arch.nodes
    ]
    all_anchors.extend(AnchorTag(a, "EFFICIENCY", inferred=eff_inferred) for a in eff_anchors)
    all_anchors.extend(AnchorTag(a, "EFFICIENCY") for a in ctx_anchors)
    all_anchors.extend(cfg_anchors)
    all_anchors.extend(lic_anchors)

    return DeterministicResult(
        architecture=arch,
        efficiency=efficiency,
        metadata=_collect_metadata(inp, param_b, cfg),
        anchors=all_anchors,
    )
