"""Tier 1: Deterministic extraction from HF API fields and config metadata.

Extracts bank positions and metadata from structured fields that have
unambiguous mappings: parameter count, architecture type, dates, downloads,
likes, license, etc.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from typing import NamedTuple

from ..standing import Resolution, Status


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
class BankPosition:
    """A position in one semantic bank."""

    sign: int = 0
    depth: int = 0
    nodes: list[str] = field(default_factory=list)
    confidence: float = 1.0
    """How much the underlying fact supports this position, in [0, 1].

    A bank emits a SIGNAL, not a bare coordinate — the same shape as
    TriageGeist's `BankSignal(esi_estimate, confidence, floor, ceiling,
    evidence)`. See docs/architecture-upgrade.md.

    `0.0` means the fact is missing and the position must not be written; see
    `known`. Values between are for extractors that place a position on weaker
    evidence than a measured number — a name pattern, a tag convention — so
    that a coherence layer can later tell a confident source from a guess
    without re-deriving where each came from."""
    evidence: str = ""
    """Which fact produced this position, e.g. `parameter_count_b=7.0`.

    Provenance is the half that makes over-attachment detectable: an anchor
    scraped from model-card boilerplate and one derived from `pipeline_tag`
    are indistinguishable once both are just a position."""
    status: Status = Status.KNOWN
    """Whether the position is measured or a heuristic placement.

    `KNOWN` is the default and the deterministic extractors keep it. The
    pattern extractors set `PROPOSED`: they match a blob of model ID, author and
    tags, so they cannot tell a stated tag from a name coincidence. See
    `standing.Status`."""
    resolution: Resolution = Resolution.RESOLVED
    """How fully the position is pinned down. Every extractor keeps `RESOLVED`
    for now. See `standing.Resolution`."""

    @property
    def known(self) -> bool:
        """Whether the underlying fact was available at all.

        An unknown position must NOT be written. The zero state is a claim —
        "we know this sits at the corpus mode" — while absence is the
        admission that we do not know. Writing `(0, 0)` for both makes every
        unmeasured model impersonate the single most-requested value.

        Measured on the v0.4.0 corpus: 32,697 models sat at EFFICIENCY
        `(0,0)`, and 23,352 of them — 71% — were there only because no
        parameter count was extracted. GLM-4.6 (~355B) is one, which is why it
        satisfies `efficiency=0` perfectly and survives every `max_depth`
        ceiling.

        An absent position is not silently favourable: `_nav_bank_alignment`
        applies `NAVIGATE_MISSING_BANK_PENALTY`. Unknown should cost
        something; it should not masquerade as a match.
        """
        return self.confidence > 0.0


class AnchorTag(NamedTuple):
    """An anchor with its bank and confidence score.

    NamedTuple is backward-compatible with a[0]/a[1] indexing,
    so existing code treating anchors as (label, bank) tuples
    continues to work.
    """

    label: str
    bank: str
    confidence: float | None = None


@dataclass
class DeterministicResult:
    """Output of deterministic extraction for one model."""

    architecture: BankPosition = field(default_factory=BankPosition)
    efficiency: BankPosition = field(default_factory=BankPosition)
    quality: BankPosition = field(default_factory=BankPosition)
    metadata: dict[str, tuple[str, str]] = field(default_factory=dict)
    anchors: list[AnchorTag] = field(default_factory=list)


# Architecture type -> (sign, depth, nodes)
_ARCH_MAP: dict[str, tuple[int, int, list[str]]] = {
    # Negative: simpler/older
    "BertModel": (-1, 1, ["encoder-only"]),
    "RobertaModel": (-1, 1, ["encoder-only"]),
    "AlbertModel": (-1, 1, ["encoder-only"]),
    "DistilBertModel": (-1, 1, ["encoder-only"]),
    "XLNetModel": (-1, 1, ["encoder-only"]),
    "ElectraModel": (-1, 1, ["encoder-only"]),
    "T5ForConditionalGeneration": (-1, 1, ["encoder-decoder"]),
    "BartForConditionalGeneration": (-1, 1, ["encoder-decoder"]),
    "MarianMTModel": (-1, 1, ["encoder-decoder"]),
    # Zero: standard transformer decoder (most common)
    "LlamaForCausalLM": (0, 0, ["decoder-only"]),
    "MistralForCausalLM": (0, 0, ["decoder-only"]),
    "GPT2LMHeadModel": (0, 0, ["decoder-only"]),
    "GPTNeoForCausalLM": (0, 0, ["decoder-only"]),
    "GPTNeoXForCausalLM": (0, 0, ["decoder-only"]),
    "GPTJForCausalLM": (0, 0, ["decoder-only"]),
    "Qwen2ForCausalLM": (0, 0, ["decoder-only"]),
    "PhiForCausalLM": (0, 0, ["decoder-only"]),
    "Phi3ForCausalLM": (0, 0, ["decoder-only"]),
    "GemmaForCausalLM": (0, 0, ["decoder-only"]),
    "Gemma2ForCausalLM": (0, 0, ["decoder-only"]),
    "FalconForCausalLM": (0, 0, ["decoder-only"]),
    "StableLmForCausalLM": (0, 0, ["decoder-only"]),
    "OPTForCausalLM": (0, 0, ["decoder-only"]),
    "BloomForCausalLM": (0, 0, ["decoder-only"]),
    # Positive: novel/specialized
    "MambaForCausalLM": (1, 2, ["mamba", "ssm"]),
    "RwkvForCausalLM": (1, 2, ["rwkv"]),
    "MixtralForCausalLM": (1, 1, ["mixture-of-experts"]),
    "DbrxForCausalLM": (1, 1, ["mixture-of-experts"]),
    "StableDiffusionPipeline": (1, 2, ["diffusion"]),
    "CLIPModel": (1, 1, ["vision-transformer"]),
    "ViTModel": (1, 1, ["vision-transformer"]),
}

# model_type string -> (sign, depth, nodes) — fallback when architectures[0] not in _ARCH_MAP
_MODEL_TYPE_MAP: dict[str, tuple[int, int, list[str]]] = {
    "llama": (0, 0, ["decoder-only"]),
    "mistral": (0, 0, ["decoder-only"]),
    "gpt2": (0, 0, ["decoder-only"]),
    "gpt_neo": (0, 0, ["decoder-only"]),
    "gpt_neox": (0, 0, ["decoder-only"]),
    "qwen2": (0, 0, ["decoder-only"]),
    "phi": (0, 0, ["decoder-only"]),
    "phi3": (0, 0, ["decoder-only"]),
    "gemma": (0, 0, ["decoder-only"]),
    "gemma2": (0, 0, ["decoder-only"]),
    "falcon": (0, 0, ["decoder-only"]),
    "opt": (0, 0, ["decoder-only"]),
    "bloom": (0, 0, ["decoder-only"]),
    "t5": (-1, 1, ["encoder-decoder"]),
    "bart": (-1, 1, ["encoder-decoder"]),
    "bert": (-1, 1, ["encoder-only"]),
    "roberta": (-1, 1, ["encoder-only"]),
    "mamba": (1, 2, ["mamba", "ssm"]),
    "rwkv": (1, 2, ["rwkv"]),
    "mixtral": (1, 1, ["mixture-of-experts"]),
    "clip": (1, 1, ["vision-transformer"]),
    "vit": (1, 1, ["vision-transformer"]),
}


@dataclass
class ConfigSignals:
    """All signals extracted from config.json."""

    context_length: int | None = None
    vocab_size: int | None = None
    hidden_size: int | None = None
    num_layers: int | None = None
    num_heads: int | None = None
    num_kv_heads: int | None = None
    intermediate_size: int | None = None
    model_type: str | None = None
    uses_gqa: bool = False
    rope_scaling_type: str | None = None
    quantization_config: str | None = None
    torch_dtype: str | None = None
    structural_fingerprint: str | None = None


# Parameter count -> (sign, depth, anchor_label)
_PARAM_RANGES: list[tuple[float, float, int, int, str]] = [
    (0, 0.5, -1, 3, "sub-1B"),
    (0.5, 1.5, -1, 2, "1B-class"),
    (1.5, 5, -1, 1, "3B-class"),
    (5, 10, 0, 0, "7B-class"),
    (10, 20, 1, 1, "13B-class"),
    (20, 50, 1, 2, "30B-class"),
    (50, 100, 1, 3, "70B-class"),
    (100, float("inf"), 1, 4, "frontier-class"),
]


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
        params = safetensors_info.get("parameters")
        if isinstance(params, dict):
            return sum(params.values()) / 1e9, "safetensors"
        if isinstance(params, (int, float)):
            return params / 1e9, "safetensors"
        total = safetensors_info.get("total")
        if isinstance(total, (int, float)):
            return total / 2 / 1e9, "safetensors"  # ~2 bytes per param (float16)

    # 2. Parse from model name (7B, 1.5B, 70b, 0.5b)
    for text in [model_id, *tags]:
        val = _parse_param_from_text(text)
        if val is not None:
            return val, "name_parse"
    return None


def _walk_number_backwards(text: str, end: int) -> str:
    """Walk backwards from position `end` to find the start of a number.

    Returns the numeric substring (may include one dot).
    """
    start = end
    has_dot = text[start] == "."
    while start > 0:
        prev = text[start - 1]
        if prev.isdigit():
            start -= 1
        elif prev == "." and not has_dot:
            has_dot = True
            start -= 1
        else:
            break
    return text[start:end]


def _validate_param_value(num_str: str) -> float | None:
    """Parse and validate a parameter count string. Returns billions or None."""
    if not num_str or num_str == ".":
        return None
    try:
        val = float(num_str)
    except ValueError:
        return None
    if 0.1 <= val <= 1000:
        return val
    return None


def _parse_param_from_text(text: str) -> float | None:
    """Extract parameter count from a string like '7B' or '1.5b' without regex."""
    for i, ch in enumerate(text):
        if ch in "bB" and i > 0 and (text[i - 1].isdigit() or text[i - 1] == "."):
            num_str = _walk_number_backwards(text, i)
            result = _validate_param_value(num_str)
            if result is not None:
                return result
    return None


_PIPELINE_TAG_ARCH_MAP: dict[str, tuple[int, int, list[str]]] = {
    # text-generation is the canonical pipeline tag for decoder-only LLMs
    # (Llama, Mistral, DeepSeek, GPT-OSS, etc.). Maps to ARCHITECTURE
    # zero-state per docs/DESIGN.md (sign=0, depth=0). The "informative
    # pipeline_tag" carve-out in the DESIGN doc applies here.
    "text-generation": (0, 0, ["decoder-only"]),
    "text2text-generation": (-1, 1, ["encoder-decoder"]),
    "object-detection": (1, 1, ["vision-transformer"]),
    "image-classification": (1, 1, ["vision-transformer"]),
    "text-to-image": (1, 2, ["diffusion"]),
    "fill-mask": (-1, 1, ["encoder-only"]),
    "token-classification": (-1, 1, ["encoder-only"]),
    "sentence-similarity": (-1, 1, ["encoder-only"]),
    "translation": (-1, 1, ["encoder-decoder"]),
    "summarization": (-1, 1, ["encoder-decoder"]),
    "automatic-speech-recognition": (-1, 1, ["encoder-decoder"]),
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
        if arch_list:
            arch_type = arch_list[0]

    if arch_type and arch_type in _ARCH_MAP:
        sign, depth, nodes = _ARCH_MAP[arch_type]
        return BankPosition(sign=sign, depth=depth, nodes=list(nodes))

    # Fallback: model_type string
    if config:
        model_type = config.get("model_type")
        if model_type and model_type in _MODEL_TYPE_MAP:
            sign, depth, nodes = _MODEL_TYPE_MAP[model_type]
            return BankPosition(sign=sign, depth=depth, nodes=list(nodes))

    # Fallback: pipeline_tag heuristic
    if pipeline_tag and pipeline_tag in _PIPELINE_TAG_ARCH_MAP:
        sign, depth, nodes = _PIPELINE_TAG_ARCH_MAP[pipeline_tag]
        return BankPosition(sign=sign, depth=depth, nodes=list(nodes))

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


def _extract_quality(
    likes: int, downloads: int, created_at: str | None
) -> tuple[BankPosition, list[str]]:
    """Map popularity signals to QUALITY bank position."""
    anchors: list[str] = []
    pop_score = math.log1p(likes) * 2 + math.log1p(downloads) * 0.5

    # Recency boost
    if created_at:
        try:
            dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            days = (datetime.now(timezone.utc) - dt).days
            if days < 90:
                pop_score *= 1.5
                anchors.append("trending")
        except (ValueError, TypeError):
            pass

    if downloads > 1_000_000:
        anchors.append("high-downloads")
    if likes > 1000:
        anchors.append("community-favorite")

    if pop_score > 25:
        return BankPosition(sign=1, depth=2), anchors
    if pop_score > 15:
        return BankPosition(sign=1, depth=1), anchors
    if pop_score > 5:
        return BankPosition(sign=0, depth=0), anchors
    if pop_score > 1:
        return BankPosition(sign=-1, depth=1), anchors
    return BankPosition(sign=-1, depth=2), anchors


def _compute_structural_fingerprint(cfg: ConfigSignals) -> str | None:
    """Hash key architectural dimensions into a stable fingerprint.

    Models with the same fingerprint likely share architecture (e.g. same
    base model with different fine-tunes). Returns None when insufficient
    dimensions are available.
    """
    parts = [cfg.hidden_size, cfg.num_layers, cfg.num_heads, cfg.vocab_size]
    if any(p is None for p in parts):
        return None
    raw = f"{cfg.hidden_size}:{cfg.num_layers}:{cfg.num_heads}:{cfg.vocab_size}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def _extract_from_config(config: dict | None) -> ConfigSignals:
    """Extract all structured signals from config.json."""
    if not config:
        return ConfigSignals()

    # Context length: try multiple keys in priority order
    context_length = None
    for key in (
        "max_position_embeddings",
        "max_seq_len",
        "n_positions",
        "max_sequence_length",
        "sliding_window",
    ):
        val = config.get(key)
        if isinstance(val, int) and val > 0:
            context_length = val
            break

    vocab_size = config.get("vocab_size")
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        vocab_size = None

    def _int_or_none(key: str) -> int | None:
        v = config.get(key)
        return v if isinstance(v, int) and v > 0 else None

    hidden_size = _int_or_none("hidden_size")
    num_layers = _int_or_none("num_hidden_layers")
    num_heads = _int_or_none("num_attention_heads")
    num_kv_heads = _int_or_none("num_key_value_heads")
    intermediate_size = _int_or_none("intermediate_size")

    model_type = config.get("model_type")
    if not isinstance(model_type, str):
        model_type = None

    # GQA detection: fewer KV heads than attention heads
    uses_gqa = (
        num_heads is not None and num_kv_heads is not None and num_kv_heads < num_heads
    )

    # RoPE scaling
    rope_scaling_type = None
    rope_cfg = config.get("rope_scaling")
    if isinstance(rope_cfg, dict):
        rt = rope_cfg.get("type") or rope_cfg.get("rope_type")
        if isinstance(rt, str):
            rope_scaling_type = rt.lower()

    # Quantization config
    quantization_config = None
    qcfg = config.get("quantization_config")
    if isinstance(qcfg, dict):
        quantization_config = qcfg.get("quant_method")
        if not isinstance(quantization_config, str):
            quantization_config = None

    torch_dtype = config.get("torch_dtype")
    if not isinstance(torch_dtype, str):
        torch_dtype = None

    cfg = ConfigSignals(
        context_length=context_length,
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        intermediate_size=intermediate_size,
        model_type=model_type,
        uses_gqa=uses_gqa,
        rope_scaling_type=rope_scaling_type,
        quantization_config=quantization_config,
        torch_dtype=torch_dtype,
    )
    cfg.structural_fingerprint = _compute_structural_fingerprint(cfg)
    return cfg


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


# License string -> anchor label (COMPATIBILITY/license)
_LICENSE_ANCHOR_MAP: dict[str, str] = {
    "apache-2.0": "commercial-use-allowed",
    "mit": "commercial-use-allowed",
    "bsd-2-clause": "commercial-use-allowed",
    "bsd-3-clause": "commercial-use-allowed",
    "openrail": "commercial-use-allowed",
    "openrail++": "commercial-use-allowed",
    "cc-by-4.0": "commercial-use-allowed",
    "cc-by-nc-4.0": "research-only",
    "cc-by-nc-sa-4.0": "research-only",
    "cc-by-nc-nd-4.0": "research-only",
    "cc-by-nc-3.0": "research-only",
    "cc-by-nc-sa-3.0": "research-only",
    "llama3.1": "llama-license",
    "llama3": "llama-license",
    "llama3.2": "llama-license",
    "llama2": "llama-license",
}


def _license_anchors(license_str: str) -> list[AnchorTag]:
    """Map license string to COMPATIBILITY anchors."""
    if not license_str:
        return []
    key = license_str.lower().strip()
    label = _LICENSE_ANCHOR_MAP.get(key)
    if label:
        return [AnchorTag(label, "COMPATIBILITY")]
    return []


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



def _license_from_tags(tags: list[str]) -> str:
    """HF encodes the license as a `license:xxx` tag, not a top-level field.

    `ModelInfo` has no `.license` attribute, so every `getattr(info, "license",
    "")` in the ingest paths returns "" — which is why the corpus holds zero
    license rows. Read it where it actually is.
    """
    for tag in tags or ():
        if tag.startswith("license:"):
            return tag.split(":", 1)[1]
    return ""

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
        if total:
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

    # Quality
    quality, qual_anchors = _extract_quality(inp.likes, inp.downloads, inp.created_at)

    # License anchors
    lic_anchors = _license_anchors(inp.license_str)

    # Combine anchors
    all_anchors: list[AnchorTag] = [AnchorTag(n, "ARCHITECTURE") for n in arch.nodes]
    all_anchors.extend(AnchorTag(a, "EFFICIENCY") for a in eff_anchors)
    all_anchors.extend(AnchorTag(a, "EFFICIENCY") for a in ctx_anchors)
    all_anchors.extend(AnchorTag(a, "QUALITY") for a in qual_anchors)
    all_anchors.extend(cfg_anchors)
    all_anchors.extend(lic_anchors)

    return DeterministicResult(
        architecture=arch,
        efficiency=efficiency,
        quality=quality,
        metadata=_collect_metadata(inp, param_b, cfg),
        anchors=all_anchors,
    )
