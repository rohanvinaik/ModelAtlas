"""Kind profiles: the presumptions and censors of a model's kind, read from its architecture class.

A model's kind is its observed architecture class (R42): the first entry of its config's `architectures`. The class
names a task family through its `For<Task>` suffix, and the family's profile gives the task values a card may presume
and the task values it may not claim. A presumption is defeasible. A censor marks a conflict with a stated value and
keeps the statement (`cards/read.py`).

The families are authored from the HF transformers auto-model task mappings (the `MODEL_FOR_*_MAPPING` tables of
`models/auto/modeling_auto.py`), which name each class family and the pipeline task it serves. They were authored from
knowledge: transformers is not installed in the project's venvs, so they were not checked against that source.

The presumed and censored values are task values, carried by the predicate `task`. `cards/encode.py` routes that
predicate to the CAPABILITY bank as a position. They are not anchor labels.

This module is pure: no I/O, no database, no network. It imports only `kinds.rules`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .rules import Censor, Presumption

TASK_PREDICATE = "task"
"""The predicate that carries a model's task. `cards/encode.py` routes it to the CAPABILITY bank."""


@dataclass(frozen=True)
class KindProfile:
    """One task family's profile: the task values its cards may presume, and the task values they may not claim."""

    presumed: tuple[str, ...]
    censored: tuple[str, ...]


_KIND_PROFILES: dict[str, KindProfile] = {
    # *ForCausalLM.
    "causal-lm": KindProfile(presumed=("text-generation",), censored=("fill-mask",)),
    # *ForMaskedLM.
    "masked-lm": KindProfile(presumed=("fill-mask",), censored=("text-generation",)),
    # *ForConditionalGeneration.
    "seq2seq-lm": KindProfile(presumed=("text-generation",), censored=("fill-mask",)),
    # *ForSequenceClassification.
    "seq-classification": KindProfile(presumed=("text-classification",), censored=("text-generation",)),
    # *ForTokenClassification.
    "token-classification": KindProfile(presumed=("token-classification",), censored=()),
    # *ForQuestionAnswering.
    "question-answering": KindProfile(presumed=("question-answering",), censored=()),
    # *ForImageClassification. The censored values are the text families' presumed values in this table, taken as
    # the text families: causal-lm, masked-lm, seq2seq-lm, seq-classification, token-classification and
    # question-answering.
    "image-classification": KindProfile(
        presumed=("image-classification",),
        censored=("text-generation", "fill-mask", "text-classification", "token-classification", "question-answering"),
    ),
}

# The architecture-class suffix that names each family. A class whose name ends in none of these has no kind: bare
# backbones such as BertModel have none. LMHeadModel is the suffix of GPT-style causal classes (GPT2LMHeadModel).
_SUFFIX_FAMILY: tuple[tuple[str, str], ...] = (
    ("ForCausalLM", "causal-lm"),
    ("LMHeadModel", "causal-lm"),
    ("ForMaskedLM", "masked-lm"),
    ("ForConditionalGeneration", "seq2seq-lm"),
    ("ForSequenceClassification", "seq-classification"),
    ("ForTokenClassification", "token-classification"),
    ("ForQuestionAnswering", "question-answering"),
    ("ForImageClassification", "image-classification"),
)

# Classes whose modality is not text alone, or is ambiguous: speech, audio, vision, vision-language, document layout and
# other multimodal classes. A listed class has no kind whatever its suffix, so it never receives a text presumption.
# The list is conservative and not exhaustive: a class not listed here is read by its suffix. Names are exact, so a text
# sibling of a listed class (Gemma3ForCausalLM beside Gemma3ForConditionalGeneration) keeps its family.
_NON_TEXT_CLASSES: frozenset[str] = frozenset(
    {
        # speech and audio
        "WhisperForConditionalGeneration",
        "WhisperForCausalLM",
        "Speech2TextForConditionalGeneration",
        "MusicgenForConditionalGeneration",
        "MusicgenForCausalLM",
        "MusicgenMelodyForConditionalGeneration",
        "MusicgenMelodyForCausalLM",
        "Qwen2AudioForConditionalGeneration",
        # vision, vision-language and multimodal
        "Pix2StructForConditionalGeneration",
        "BlipForConditionalGeneration",
        "BlipForCausalLM",
        "Blip2ForConditionalGeneration",
        "LlavaForConditionalGeneration",
        "LlavaNextForConditionalGeneration",
        "LlavaOnevisionForConditionalGeneration",
        "LlavaNextVideoForConditionalGeneration",
        "Idefics2ForConditionalGeneration",
        "Idefics3ForConditionalGeneration",
        "SmolVLMForConditionalGeneration",
        "PaliGemmaForConditionalGeneration",
        "Kosmos2ForConditionalGeneration",
        "Florence2ForConditionalGeneration",
        "Qwen2VLForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen2_5OmniForConditionalGeneration",
        "Gemma3ForConditionalGeneration",
        "Gemma3nForConditionalGeneration",
        "MllamaForConditionalGeneration",
        "Llama4ForConditionalGeneration",
        "ChameleonForConditionalGeneration",
        "Emu3ForConditionalGeneration",
        "Mistral3ForConditionalGeneration",
        "InternVLForConditionalGeneration",
        "AriaForConditionalGeneration",
        "AyaVisionForConditionalGeneration",
        "GotOcr2ForConditionalGeneration",
        "ImageGPTForCausalLM",
        "GitForCausalLM",
        "Phi4MultimodalForCausalLM",
        "ViltForMaskedLM",
        "ViltForQuestionAnswering",
        "UdopForConditionalGeneration",
        # document layout: text with 2D layout, and image input in v2 and v3. Ambiguous, so listed.
        "LayoutLMForMaskedLM",
        "LayoutLMForSequenceClassification",
        "LayoutLMForTokenClassification",
        "LayoutLMForQuestionAnswering",
        "LayoutLMv2ForSequenceClassification",
        "LayoutLMv2ForTokenClassification",
        "LayoutLMv2ForQuestionAnswering",
        "LayoutLMv3ForSequenceClassification",
        "LayoutLMv3ForTokenClassification",
        "LayoutLMv3ForQuestionAnswering",
    }
)

_KIND_RULES: dict[str, tuple[tuple[Presumption, ...], tuple[Censor, ...]]] = {
    family: (
        tuple(Presumption(TASK_PREDICATE, value, family) for value in profile.presumed),
        tuple(Censor(TASK_PREDICATE, value, family) for value in profile.censored),
    )
    for family, profile in _KIND_PROFILES.items()
}
"""Each family's presumptions and censors, built once at import. The provenance of each is its family name."""


def family_of(config: Mapping[str, object] | None) -> str | None:
    """The task family of a model's architecture class, or None when the class names no listed family.

    The class is the first entry of the config's `architectures`. A model with no config, no architectures, a class
    listed in `_NON_TEXT_CLASSES`, or a class whose name carries no listed suffix has no kind.
    """
    if config is None:
        return None
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        return None
    architecture = architectures[0]
    if not isinstance(architecture, str) or architecture in _NON_TEXT_CLASSES:
        return None
    for suffix, family in _SUFFIX_FAMILY:
        if architecture.endswith(suffix):
            return family
    return None


def kind_rules(config: Mapping[str, object] | None) -> tuple[tuple[Presumption, ...], tuple[Censor, ...]]:
    """The presumptions and censors of the kind of a model with this config. Both are empty when it has no family."""
    family = family_of(config)
    if family is None:
        return (), ()
    return _KIND_RULES[family]
