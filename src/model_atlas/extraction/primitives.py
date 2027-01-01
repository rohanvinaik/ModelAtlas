"""Shared extraction vocabulary: bank-position and anchor types, and parameter-count parsing.

Shared by structural extraction and the placement evidence bridge. It imports nothing from them.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import NamedTuple

from ..standing import Resolution, Status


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
    # True when the fact this anchor names rests on an inferred basis (R36): the architecture pipeline_tag
    # fallback, the EFFICIENCY name parse, or popularity. Config-observed and author-stated anchors are not.
    inferred: bool = False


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
    "t5": (1, 1, ["encoder-decoder"]),
    "bart": (1, 1, ["encoder-decoder"]),
    "bert": (1, 1, ["encoder-only"]),
    "roberta": (1, 1, ["encoder-only"]),
    "mamba": (1, 2, ["mamba", "ssm"]),
    "rwkv": (1, 2, ["rwkv"]),
    "mixtral": (1, 1, ["mixture-of-experts"]),
    "clip": (1, 1, ["vision-transformer"]),
    "vit": (1, 1, ["vision-transformer"]),
}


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


# Architecture type -> (sign, depth, nodes)
_ARCH_MAP: dict[str, tuple[int, int, list[str]]] = {
    # A one-step departure from the decoder reference (unipolar).
    "BertModel": (1, 1, ["encoder-only"]),
    "RobertaModel": (1, 1, ["encoder-only"]),
    "AlbertModel": (1, 1, ["encoder-only"]),
    "DistilBertModel": (1, 1, ["encoder-only"]),
    "XLNetModel": (1, 1, ["encoder-only"]),
    "ElectraModel": (1, 1, ["encoder-only"]),
    "T5ForConditionalGeneration": (1, 1, ["encoder-decoder"]),
    "BartForConditionalGeneration": (1, 1, ["encoder-decoder"]),
    "MarianMTModel": (1, 1, ["encoder-decoder"]),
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
        if type(val) is int and val > 0:
            context_length = val
            break

    vocab_size = config.get("vocab_size")
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        vocab_size = None

    def _int_or_none(key: str) -> int | None:
        v = config.get(key)
        return v if type(v) is int and v > 0 else None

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

def positive_count(value: object) -> bool:
    """A positive, representable count, excluding booleans and non-integral floats."""
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and 0 < value < 1e308 and math.isfinite(value) and value == int(value)
    )


def parameter_totals(info: dict) -> dict[str, float]:
    """HF safetensors fields count elements. An arbitrary byte size has no count semantics."""
    out: dict[str, float] = {}
    params = info.get("parameters")
    if isinstance(params, dict) and params and all(positive_count(x) for x in params.values()):
        params = sum(params.values())
    if params is not None and positive_count(params):
        out["parameters"] = float(params)
    if positive_count(info.get("total")):
        out["total"] = float(info["total"])
    return out


# --- name-band size and mixture-of-experts notation --------------------------------------------------
#
# A size read off a model NAME is a guess from a non-structural signal: the caller gives it an INTERPOLATED standing
# (find-only, never evidence). The mixture-of-experts naming notations are excluded because they systematically
# mislead (measured: they miss the true total by 3-4 size bands): `8x7B` names an expert shape, `A22B` an ACTIVE count,
# `16E` an expert count, and a leading figure beside them is an active or per-expert size, not the total.

_NUMBER = r"\d+(?:\.\d+)?"
_NOT_WORD = r"(?![A-Za-z0-9])"
_MOE_PRODUCT = re.compile(rf"\d+[xX]{_NUMBER}[bBmM]{_NOT_WORD}")
_MOE_EXPERTS = re.compile(rf"(?<![A-Za-z0-9.])\d+[eE]{_NOT_WORD}")
_ACTIVE_LABEL = re.compile(rf"(?<![A-Za-z0-9])[aA]({_NUMBER})[bB]{_NOT_WORD}")
_SIZE_TOKEN = re.compile(rf"(?<![A-Za-z0-9.])({_NUMBER})([bBmM]){_NOT_WORD}")

_EXPERT_COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")


def _repo_name(model_id: str) -> str:
    return model_id.rsplit("/", 1)[-1]


def has_moe_name_notation(model_id: str) -> bool:
    """Whether the name carries a mixture-of-experts notation (`8x7B`, `-A22B`, `-16E`)."""
    name = _repo_name(model_id)
    return bool(
        _MOE_PRODUCT.search(name)
        or _MOE_EXPERTS.search(name)
        or _ACTIVE_LABEL.search(name)
    )


def name_size_billions(model_id: str) -> float | None:
    """The total size, in billions of parameters, a model NAME states, or None.

    A number immediately followed by `B`/`b` (billions; 0.1 to 1000) or `M`/`m` (millions; 1 to 999), bounded so a
    longer word (`4bit`, `7b1`) is not a size. A billions token outranks a millions one. Two different sizes in one
    name, or any mixture-of-experts notation (`has_moe_name_notation`), abstain (None). The result is a guess from a
    non-structural signal; it is never evidence.
    """
    if has_moe_name_notation(model_id):
        return None
    billions: set[float] = set()
    millions: set[float] = set()
    for number, unit in _SIZE_TOKEN.findall(_repo_name(model_id)):
        value = float(number)
        if unit in "bB":
            if 0.1 <= value <= 1000:
                billions.add(value)
        elif 1 <= value <= 999:
            millions.add(round(value / 1000, 10))
    for found in (billions, millions):
        if found:
            return next(iter(found)) if len(found) == 1 else None
    return None


def name_active_billions(model_id: str) -> float | None:
    """The ACTIVE parameter count, in billions, a name labels `A<number>B` (`Qwen3-30B-A3B` -> 3.0), or None."""
    found = {
        float(number)
        for number in _ACTIVE_LABEL.findall(_repo_name(model_id))
        if 0.1 <= float(number) <= 1000
    }
    return next(iter(found)) if len(found) == 1 else None


def is_moe_config(config: dict | None) -> bool:
    """Whether the config declares a mixture of experts: an expert count above one, or an MoE architecture."""
    if not isinstance(config, dict):
        return False
    for scope in (config, config.get("text_config")):
        if not isinstance(scope, dict):
            continue
        for key in _EXPERT_COUNT_KEYS:
            count = scope.get(key)
            if positive_count(count) and count > 1:  # type: ignore[operator]
                return True
    architectures = config.get("architectures")
    if isinstance(architectures, list) and architectures and isinstance(architectures[0], str):
        shape = _ARCH_MAP.get(architectures[0])
        if shape and "mixture-of-experts" in shape[2]:
            return True
    shape = _MODEL_TYPE_MAP.get(str(config.get("model_type")))
    return bool(shape and "mixture-of-experts" in shape[2])
