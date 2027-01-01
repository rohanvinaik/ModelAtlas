"""Thin authored seven-bank geometry for review. QUALITY stays downstream."""

from __future__ import annotations

from ..contract import Bank
from .geometry import (
    BankGeometry,
    Graph,
    Magnitude,
    Membership,
    NavigationRule,
    Path,
    PathNode,
    compose_for_bank,
)

GEOMETRY_VERSION = "seed:2"


def _chain(axis: str, *nodes: str) -> Path:
    return Path(
        axis, tuple(PathNode(n, nodes[i - 1] if i else "") for i, n in enumerate(nodes))
    )


# Closed terminal classes. The historical sub-1B label denotes [0, 0.5) billion.
_SIZE = Magnitude(
    id="size",
    points=(
        "sub-1B",
        "1B-class",
        "3B-class",
        "7B-class",
        "13B-class",
        "30B-class",
        "70B-class",
        "frontier-class",
    ),
    reference="7B-class",
    boundaries=(0.5, 1.5, 5.0, 10.0, 20.0, 50.0, 100.0),
)
EFFICIENCY = compose_for_bank(
    Bank.EFFICIENCY,
    (
        _SIZE,
        Membership("quantization", ("quantized",)),
        Magnitude(
            "context",
            (
                "shorter-context",
                "long-context-32k",
                "long-context-128k",
                "long-context-1m",
            ),
            "shorter-context",
            boundaries=(32768, 131072, 1000000),
        ),
        Membership("deployment", ("consumer-GPU-viable", "edge-deployable")),
    ),
    GEOMETRY_VERSION,
    NavigationRule("scale", ("size",)),
)

# Type distance has parallel, equally distant branches. Attention and experts
# vary independently of the backbone.
ARCHITECTURE = compose_for_bank(
    Bank.ARCHITECTURE,
    (
        Path(
            "backbone",
            (
                PathNode("decoder-only"),
                PathNode("encoder-only", "decoder-only"),
                PathNode("encoder-decoder", "decoder-only"),
                PathNode("vision-transformer", "decoder-only"),
                PathNode("non-transformer", "decoder-only"),
                PathNode("mamba", "non-transformer"),
                PathNode("rwkv", "non-transformer"),
                PathNode("diffusion", "non-transformer"),
            ),
        ),
        # A mixture-of-experts structure is +novel (R62: a structural config fact, not a declaration —
        # the thesis names MoE a +novel architecture), orthogonal to the backbone, so it is its own
        # navigable axis. Grouped-query attention is a standard efficiency variant, not novel; it and
        # the redundant `ssm` (the novel state-space backbone already travels via the backbone path)
        # stay a non-navigational facet.
        Membership("expert_structure", ("mixture-of-experts",)),
        Membership("variants", ("grouped-query-attention", "ssm")),
        Membership(
            "position_encoding",
            ("rope-linear", "rope-dynamic", "rope-longrope", "rope-yarn"),
        ),
    ),
    GEOMETRY_VERSION,
    NavigationRule("paths", ("backbone", "expert_structure")),
)

CAPABILITY = compose_for_bank(
    Bank.CAPABILITY,
    (
        _chain(
            "mathematics", "general-lm", "math", "olympiad-math", "proof-level-math"
        ),
        _chain("programming", "general-lm", "code-completion", "code-generation"),
        Membership(
            "tasks",
            (
                "text-generation",
                "translation",
                "summarization",
                "question-answering",
                "fill-mask",
                "text2text-generation",
                "text-classification",
                "token-classification",
                "feature-extraction",
                "sentence-similarity",
                "image-classification",
                "automatic-speech-recognition",
                "text-to-image",
                "image-to-text",
                "image-text-to-text",
                "text-to-speech",
                "image-to-image",
                "object-detection",
            ),
        ),
        Membership("modalities", ("audio", "vision", "text")),
        # `support` is a recorded facet, NOT navigational (R61): a declaration of support is an
        # evidential qualifier on a supported capability, not a capability magnitude — making it
        # navigational would make the geometry sensitive to documentation practices (a general LM
        # that writes "supports English" would move off the very reference it exemplifies). The
        # magnitude comes from specialization depth + task/modality scope. (A fuller restructuring
        # — declared-basis as a warrant class on each supported capability, with a breadth-of-
        # coverage geometry — is a growth-loop enrichment.)
        Membership("support", ("declared-support",)),
    ),
    GEOMETRY_VERSION,
    NavigationRule("paths", ("mathematics", "programming", "tasks"), "text-generation"),
)

COMPATIBILITY = compose_for_bank(
    Bank.COMPATIBILITY,
    (
        Membership(
            "runtimes",
            (
                "transformers",
                "diffusers",
                "llama.cpp",
                "vllm",
                "peft",
                "sentence-transformers",
                "timm",
                "mlx",
                "onnx",
                "onnxruntime",
                "transformers.js",
                "nemo",
            ),
        ),
        Membership("supplied_formats", ("safetensors", "GGUF-available")),
        Membership("declared_formats", ("gguf", "gptq", "awq")),
        Membership("licenses", ("apache-2.0", "mit")),
        Membership(
            "license_categories",
            ("commercial-use-allowed", "research-only", "llama-license"),
        ),
        Membership("hardware", ("CPU-inference", "Apple-Silicon-native")),
    ),
    GEOMETRY_VERSION,
    NavigationRule("membership", ("runtimes",), "transformers"),
)

DOMAIN = compose_for_bank(
    Bank.DOMAIN,
    (
        # `languages` (natural languages) is a recorded, searchable FACET, NOT navigational (R62):
        # listing `en` must not move DOMAIN — `en` is the general-knowledge default (the zero), not a
        # specialization. DOMAIN +specialized travels on subject specialization (and code), per the
        # thesis (zero = general knowledge → +specialized: code, medical). A genuine language
        # specialization (a non-default-language model) would need an authored language-coverage
        # rule with `en` as its zero — a growth-loop item, not a flat "any language → +1".
        Membership("languages", ("en", "fr", "ja")),
        Membership("code_languages", ("Python", "Rust", "Go", "Java")),
        Membership("subjects", ("math", "medical", "science", "legal", "finance")),
        Membership("training_sources", ("declared-dataset",)),
    ),
    GEOMETRY_VERSION,
    NavigationRule("membership", ("code_languages", "subjects")),
)

TRAINING = compose_for_bank(
    Bank.TRAINING,
    (
        _chain("stage", "pretrain", "sft", "preference-opt"),
        Membership(
            "methods", ("fine-tune", "adapter-tuned", "lora-adapted", "dpo", "rlhf")
        ),
        Membership("data", ("dataset-disclosed", "trained-on-synthetic-data")),
    ),
    GEOMETRY_VERSION,
    NavigationRule("paths", ("stage",), "sft"),
)

LINEAGE = compose_for_bank(
    Bank.LINEAGE,
    (
        Graph(
            "descent",
            ("derived_from", "finetuned_from", "quantized_from", "merged_from"),
            "max_generational",
        ),
        Membership("family", ("Llama-family", "Mistral-family", "Qwen-family")),
    ),
    GEOMETRY_VERSION,
    NavigationRule("graph", ("descent",)),
)

SEED_GEOMETRY: dict[Bank, BankGeometry] = {
    Bank.EFFICIENCY: EFFICIENCY,
    Bank.ARCHITECTURE: ARCHITECTURE,
    Bank.CAPABILITY: CAPABILITY,
    Bank.COMPATIBILITY: COMPATIBILITY,
    Bank.DOMAIN: DOMAIN,
    Bank.TRAINING: TRAINING,
    Bank.LINEAGE: LINEAGE,
}
