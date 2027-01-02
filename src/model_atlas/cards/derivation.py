r"""Derivation: the identity / derivation / distribution reader (the Story Engine's channel reader, carried to cards).

`read_derivation(context, *, roster, observations)` reads ONE contextual object (a `units.Context`) for the three
functions that say what the disclosed artifact is, what it was made from and what the repository supplies
(`IDENTITY`, `DERIVATION`, `DISTRIBUTION`; topology §3), and returns the card analog of the Story Engine's
`empty_read()`: `{"statements": [...], "relations": [...], "residuals": [...]}`. A context that allows none of the three
functions returns the empty read. The reader reads only the blocks of the context's extent (the unit's own range for a
local context), binds every statement's subject through `binding.bind_subject` (never assuming `this_model`), leaves
every operand open (the source supplies the literal) and turns whatever it cannot settle into a typed `Residual`.

What is read, and the construction that warrants it:

- LINEAGE `derived_from` / `finetuned_from` / `merged_from` / `quantized_from`. From the front matter (`base_model`, kind
  from `base_model_relation`), a lead-in item ("**Base model:** X", "Quantized from: X"), a sentence that announces its
  derivation ("an AWQ 4-bit quantized version of X", "merged version of A, B and C": the cues of `units.announced`), and a
  merge configuration fence (`models:` / `slices:`). The parents are the roster's participants, found by the anchors their
  establishing basis holds inside the text being read, so the reader and the roster never disagree on who is named. A
  cue that names no established parent ("a quantized version of the base model") binds the phrase with `bind_subject`:
  one parent binds, several give an UNRESOLVED_REFERENCE residual with every candidate and a PARTIAL relation, and a
  name the card never established is kept verbatim as an open operand. A cue that ends in "by" ("quantized by X") names
  an actor, never a source: it is not read here.
- OPERAND ROLES. A relation carries, beside its `parent`, one operand per role the sentence names: the quantization
  `method` (AWQ, GPTQ), the `container` format (GGUF), the `numeric_format` (MXFP4), the llama.cpp `quant_type`
  (Q4_K_M), the `precision` ("4-bit") and, for a merge, the `layers` a parent contributes. A role is read from its
  grammatical slot first ("quantized using X" is a method, "X format" a format) and from the closed `FORMAT_ROLES`
  names to tell the roles apart; an unknown name in a slot is kept, role `method` or `format`.
- MERGE CONTRIBUTIONS. "Layers 18-22 from A", "A: layers 0-17", "A contributes layers 3-9" and a `slices:` source's
  `layer_range` each bind their range to the one parent named beside it; a parent never named beside a range gets none.
- IDENTITY. `is_a` ("is a text embedding model", operand kept verbatim) and `has_property` `size` ("30B-A3B",
  "7B parameters"), `architecture`, `modality` from the kind phrase and from lead-in items ("Parameters: 4B").
- DISTRIBUTION. `has_property` `license`, `license_name`, `license_link`, `access` (gated), `file` (a weight file named
  where the repository's files are listed, with the roster's variant as an operand), and, from a files table, each
  variant's own `quant_type` and `file_size`, whose predicate the column header supplies. A format sentence ("in GGUF
  format") gives the `container` / `numeric_format` / `format` property.

Records. A lineage or property is one `Statement` (`Literal(subject, predicate, value, ...)`: `subject` is a participant id,
`predicate` is a `relations.ARTIFACT_KINDS` member, `value` is the literal operand as the source wrote it) and one `Relation`
of the same kind whose operands carry the roles: a `STATEMENT` operand (role `proposition`), a `TERM` for the subject (role
`subject`) and one per other part. A `TERM` operand's `ref` is the participant id when the text names an established
participant. For `has_property` the `property` operand names the kind of the property (`license`, `size`, ...). Polarity,
modality, attribution and condition are read independently: "is not a merge of X" is negative, "a GGUF version is
planned" is `planned`, "only when ..." is the condition's literal text, "According to X, ..." is the attribution.

Derivation attaches nothing to the model that belongs to a parent: a statement is bound to exactly the participant its
subject mention names, and a contribution is bound to exactly the parent named beside it. Offsets in `span` fields are card
offsets (`Observation.source_span`); ids are `drv:<block>:<start>-<end>:<predicate>[:<detail>]` with text offsets.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `yaml` and the card modules
`binding`, `blocks`, `observations`, `participants`, `relations`, `statement`, `tables` and `units`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import yaml

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject
from .blocks import Block
from .observations import Observation
from .participants import Participant, Roster
from .relations import Operand, Relation, Residual, relation_status
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .tables import read_table
from .units import Announcement, Context, announced, sentence_cuts

FAMILY = "derivation"
"""The reading family a residual of this module names."""

READ_FUNCTIONS: frozenset[str] = frozenset({"IDENTITY", "DERIVATION", "DISTRIBUTION"})
"""The functions this reader reads; a context that allows none of them gives the empty read."""

LINEAGE_KINDS: tuple[str, ...] = ("derived_from", "finetuned_from", "merged_from", "quantized_from")

OPERAND_ROLES: frozenset[str] = frozenset(
    {
        "proposition",
        "subject",
        "parent",
        "property",
        "variant",
        "method",
        "container",
        "numeric_format",
        "quant_type",
        "precision",
        "format",
        "layers",
    }
)
"""The roles an operand of a relation read here may have."""

FORMAT_ROLES: dict[str, str] = {
    # how the weights were quantized
    "awq": "method",
    "autoawq": "method",
    "gptq": "method",
    "autogptq": "method",
    "exl2": "method",
    "exl3": "method",
    "hqq": "method",
    "aqlm": "method",
    "quip": "method",
    "quip#": "method",
    "smoothquant": "method",
    "bitsandbytes": "method",
    "bnb": "method",
    "marlin": "method",
    # the file container that holds them
    "gguf": "container",
    "ggml": "container",
    "safetensors": "container",
    "onnx": "container",
    "mlx": "container",
    "coreml": "container",
    "tflite": "container",
    "openvino": "container",
    # the number format the values are stored in
    "mxfp4": "numeric_format",
    "nvfp4": "numeric_format",
    "fp4": "numeric_format",
    "fp8": "numeric_format",
    "fp16": "numeric_format",
    "bf16": "numeric_format",
    "bfloat16": "numeric_format",
    "float16": "numeric_format",
    "fp32": "numeric_format",
    "f16": "numeric_format",
    "f32": "numeric_format",
    "int8": "numeric_format",
    "int4": "numeric_format",
    "w4a16": "numeric_format",
    "w8a8": "numeric_format",
    "w4a4": "numeric_format",
}
"""The closed names that tell the three role slots apart. Roles first come from the grammatical slot; this table
only says which role a recognised name plays. A llama.cpp type (`Q4_K_M`, `IQ3_XS`) is `quant_type` by shape."""

_QUANT_TYPE = re.compile(r"^i?q\d(?:_[a-z0-9]+)*$", re.IGNORECASE)
_PRECISION = re.compile(r"(?<![\w.])(\d{1,2})[- ]?bits?\b", re.IGNORECASE)
_NAME = r"[A-Za-z0-9](?:[\w.+#-]*[\w+#])?"
_WORD = re.compile(_NAME)
_METHOD_SLOT = re.compile(
    r"\bquanti[sz]\w*\s+(?:using|with|via|through)\s+(?:the\s+)?(?P<x>" + _NAME + ")", re.IGNORECASE
)
_FORMAT_SLOT = re.compile(r"(?P<x>" + _NAME + r")\s+format\b", re.IGNORECASE)
_SLOT_STOP = frozenset(
    {"the", "a", "an", "this", "that", "same", "our", "its", "file", "which", "each", "any", "new", "original", "weight"}
)

_LINEAGE_VERBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"merg", re.IGNORECASE), "merged_from"),
    (re.compile(r"quanti[zs]", re.IGNORECASE), "quantized_from"),
    (re.compile(r"fine-?tun", re.IGNORECASE), "finetuned_from"),
)
_ACTOR_CUE = re.compile(r"\bby\s*\Z", re.IGNORECASE)
_RELATION_OF_FIELD: dict[str, str] = {
    "quantized": "quantized_from",
    "merge": "merged_from",
    "finetune": "finetuned_from",
    "adapter": "finetuned_from",
}

# Lead-in label (lower case, markup and trailing colon removed) -> lineage kind, or property kind.
_LEAD_LINEAGE: dict[str, str] = {
    "base model": "derived_from",
    "parent model": "derived_from",
    "original model": "derived_from",
    "source model": "derived_from",
    "finetuned from model": "finetuned_from",
    "fine-tuned from model": "finetuned_from",
    "finetuned from": "finetuned_from",
    "fine-tuned from": "finetuned_from",
    "quantized from": "quantized_from",
    "merged from": "merged_from",
}
_LEAD_PROPERTY: dict[str, str] = {
    "parameters": "size",
    "parameter count": "size",
    "model size": "size",
    "size": "size",
    "model type": "architecture",
    "architecture": "architecture",
    "model architecture": "architecture",
    "context length": "context_length",
    "context window": "context_length",
    "vocab size": "vocab_size",
    "language": "language",
    "languages": "language",
    "language(s)": "language",
    "language(s) (nlp)": "language",
    "license": "license",
    "licence": "license",
    "format": "format",
    "file format": "format",
    "quantization": "quantization_method",
    "quantisation": "quantization_method",
    "quantization method": "quantization_method",
    "bits": "precision",
    "bit width": "precision",
    "precision": "precision",
    "merge method": "merge_method",
}
_LEAD_IN = re.compile(r"^(?P<label>[^:\n]{2,40}?)\s*:\s*(?P<value>\S.*)$", re.DOTALL)

_SIZE_TOKEN = re.compile(r"^\d+(?:\.\d+)?[bm](?:-a\d+(?:\.\d+)?[bm])?$", re.IGNORECASE)
_SIZE_PARAMS = re.compile(
    r"(?<![\w.])(?P<v>\d+(?:\.\d+)?\s?(?:[BM]|billion|million))\s+(?:(?P<role>total|active|trainable)\s+)?param(?:eter)?s?\b"
)
# The attributive parameter-size phrase: number -> scale -> "parameter" -> (up to two modifiers) -> head noun, as in
# "a 7-billion-parameter model", "a 7 billion parameter model", "the 1.5B-parameter variant". The compound adjective
# hyphenates or spaces its parts; the head noun is what the adjective modifies. A grammatical pattern, not a token table.
_SIZE_HEAD = (
    r"(?:model|llm|checkpoint|adapter|lora|encoder|decoder|merge|moe|transformer|quant|quantization|upload|finetune|"
    r"conversion|variant|version|release|edition)"
)
_SIZE_ATTRIBUTIVE = re.compile(
    r"(?<![\w.])(?P<op>~|≈|≥|≤|>=|<=|>|<)?\s?(?P<n>\d+(?:\.\d+)?)[-\s]?(?P<s>billion|million|[BM])"
    rf"[-\s]param(?:eter)?(?![\w])[-\s](?:[\w./+#-]+\s+){{0,2}}?(?P<head>{_SIZE_HEAD})\b"
)
_ATTRIBUTIVE_LEAD = re.compile(r"(?:\b(?:an?|the|this|that|our)\s+)$", re.IGNORECASE)
_COPULA_LEAD = re.compile(r"\b(?:is|are|was|were)\s+(?:not\s+)?$", re.IGNORECASE)
_EXACTNESS = {"~": "estimate", "≈": "estimate", "≥": "bound", "≤": "bound", ">": "bound", "<": "bound", ">=": "bound", "<=": "bound"}
_KIND_TOKEN = r"[\w./+#-]+"
_KIND_HEAD = r"(?:model|llm|checkpoint|adapter|lora|encoder|decoder|merge|moe|transformer|quant|quantization|upload|finetune|conversion)"
_KIND_PHRASE = re.compile(
    r"\b(?:is|are|was|were)\s+(?:not\s+)?(?:an?|the)\s+"
    rf"(?P<np>(?:{_KIND_TOKEN}\s+){{0,6}}?{_KIND_HEAD}(?:\s+(?:{_KIND_TOKEN}\s+){{0,2}}?{_KIND_HEAD})*)\b",
    re.IGNORECASE,
)
_ARCHITECTURES = frozenset(
    {"moe", "mixture-of-experts", "transformer", "decoder-only", "encoder-decoder", "mamba", "rwkv", "diffusion", "state-space", "hybrid"}
)
_MODALITIES = frozenset({"multimodal", "vision-language", "text-only", "image-text", "audio-text"})
_DERIVATIVE_WORDS = frozenset(
    {"merged", "quantized", "quantised", "fine-tuned", "finetuned", "converted", "distilled", "abliterated", "uncensored", "merge"}
)

_LICENSE_SENTENCE = re.compile(
    r"\b(?:released|licensed|distributed|published|available)\s+(?:under|as)\s+(?:the\s+)?(?P<v>[^,;]+?)\s+licen[cs]e\b",
    re.IGNORECASE,
)
_FORMAT_SENTENCE = re.compile(
    r"\b(?:in|as)\s+(?:(?:the|a|an|its|this)\s+)?(?:(?:new|same|native|single|original)\s+)?(?P<v>" + _NAME + r")\s+format\b",
    re.IGNORECASE,
)
_FORMAT_VARIANT = re.compile(
    r"\b(?:an?|the)\s+(?P<v>" + _NAME + r")\s+(?:version|variant|quant(?:ization|isation)?|release|build|conversion)s?\b",
    re.IGNORECASE,
)
_QUANT_METHOD_SENTENCE = _METHOD_SLOT
_ACCESS = re.compile(r"\bgated\b|\b(?:request|requires?)\s+access\b", re.IGNORECASE)
_FILE = re.compile(r"[\w.+\-]+\.(?:gguf|safetensors|bin|pt|pth|onnx|ckpt|npz|mlmodel)\b", re.IGNORECASE)
_CONTAINER_OF_EXTENSION = {
    "gguf": "GGUF",
    "safetensors": "safetensors",
    "onnx": "ONNX",
}

_RANGE = r"(?P<a>\d+)\s*(?:-|\u2013|\u2014|to|through)\s*(?P<b>\d+)"
_LAYERS_FIRST = re.compile(
    rf"\blayers?\s+{_RANGE}\s*(?:\([^)]*\)\s*)?(?:(?:are|is)\s+)?(?:(?:taken|copied|sourced|inherited|coming|come|merged|borrowed)\s+)?"
    rf"(?:from|of)\s+(?:the\s+)?(?P<name>[^\s,;:()]+)",
    re.IGNORECASE,
)
_NAME_FIRST = re.compile(
    rf"(?P<name>[^\s,;:()]+)\s*(?:[:(]|[-\u2013\u2014](?=\s)|\s(?:contributes|contributed|provides|supplies|supplied|donates)\b)\s*"
    rf"(?:the\s+|its\s+)?layers?\s+{_RANGE}",
    re.IGNORECASE,
)

_REMAINDER = re.compile(
    r"\b(?:others?|the\s+rest|the\s+remaining(?:\s+layers)?|all\s+other\s+layers)\s+(?:(?:are|is)\s+)?"
    r"(?:(?:taken|copied|sourced|inherited|coming|come|merged|borrowed)\s+)?from\s+(?:the\s+)?(?P<name>[^\s,;:()]+)",
    re.IGNORECASE,
)
_LOOSE_CUT = re.compile(
    r"(?<=[A-Za-z0-9)])\.\s+(?=(?:it|this|these|they|the|we|as|and|so|but|there)\b)"
)
_PLURAL_CUE = re.compile(
    r"\b(?:are|is)\s+(?:(?:an?|the)\s+)?(?:[\w-]+\s+){0,2}?(?:quantizations?|quantisations?|quants|merges|conversions?|fine-?tunes?)"
    r"\s+of\s+(?:the\s+(?:original\s+)?(?:model\s+)?)?",
    re.IGNORECASE,
)
_LABEL = re.compile(r"^[^:\n]{2,40}:\s+")
_PLANNED = re.compile(r"\b(?:will be|planned|upcoming|coming soon|forthcoming|to be released|in the works|soon)\b", re.IGNORECASE)
_NECESSARY = re.compile(r"\b(?:must|need(?:s)? to|has to|have to)\b", re.IGNORECASE)
_RECOMMENDED = re.compile(r"\b(?:recommended|we recommend|should)\b", re.IGNORECASE)
_POSSIBLE = re.compile(r"\b(?:can be|could be|may be|might be|optionally|optional)\b", re.IGNORECASE)
_NEGATION = re.compile(r"(?:\b(?:not|never|no longer)\b|n't\b)", re.IGNORECASE)
_CONDITION = re.compile(
    r"\b(?:only\s+when|only\s+if|only\s+with|when|if|unless|provided that|as long as|once)\b", re.IGNORECASE
)
_ATTRIBUTION = re.compile(r"^according to\s+(?P<who>[^,]+),\s*", re.IGNORECASE)
_LEADING = re.compile(
    r"^(?:(?:also|however|additionally|moreover|currently|furthermore|and|but|so|note that|please note that)\b[\s,]*)+",
    re.IGNORECASE,
)
_VERBISH = re.compile(
    r"\b(?:is|are|was|were|has|have|had|contains|comprises|features|can|will|may|comes|come|ships|released|"
    r"available|licensed|distributed|published|provided|provides|offers|offer|hosts|includes|presents|supports)\b",
    re.IGNORECASE,
)
_PRONOUNS = frozenset({"it", "this"})
_PLURAL_DEMONSTRATIVES = frozenset({"these", "they"})
_WEIGHTS = frozenset({"the weights", "weights", "model weights", "the model weights", "these weights", "the checkpoint"})

_PLACEHOLDERS = frozenset({"", "none", "n/a", "na", "tbd", "unknown", "-", "null", "~", "more information needed"})
_NOISE = "`*_\"'<>[]() \t\n"
_OPEN_PHRASE_LIMIT = 80
_OPEN_PHRASE = re.compile(
    r"(?P<x>\S.*?)(?=\s+(?:using|with|via|on|in|for|by|to|that|which|trained|released|available|and|as|at)\b|[,;(]|\.(?:\s|$)|$)"
)
_HEADER_KINDS: dict[str, str] = {
    "quant": "quant_type",
    "quant type": "quant_type",
    "quantization": "quant_type",
    "quantisation": "quant_type",
    "type": "quant_type",
    "size": "file_size",
    "file size": "file_size",
    "disk size": "file_size",
}


def _empty() -> dict[str, list[Any]]:
    return {"statements": [], "relations": [], "residuals": []}


# ---------------------------------------------------------------------------------------------------
# Small pure decisions
# ---------------------------------------------------------------------------------------------------


def _placeholder(text: str) -> bool:
    folded = text.strip().strip("[]()*_` ").strip(".").casefold()
    return folded in _PLACEHOLDERS or folded.startswith("more information")


def _format_name(word: str) -> bool:
    """Whether a word before "format" names one: a recognised format, or a proper-looking token (not "primary")."""
    return bool(token_role(word)) or word[:1].isupper() or any(ch.isdigit() for ch in word)


def lineage_kind(cue: str) -> str:
    """The lineage kind a derivation cue's verb gives: merge, quantize, fine-tune, else `derived_from`."""
    return next((kind for pattern, kind in _LINEAGE_VERBS if pattern.search(cue)), "derived_from")


def token_role(token: str) -> str:
    """The role a recognised format name plays ("method", "container", "numeric_format", "quant_type"), or ""."""
    found = FORMAT_ROLES.get(token.casefold(), "")
    if found:
        return found
    return "quant_type" if _QUANT_TYPE.match(token) else ""


@dataclass(frozen=True)
class _Dims:
    polarity: str = "positive"
    modality: str = ASSERTED
    attribution: str = DEFAULT_ATTRIBUTION
    condition: str = ""


def _dimensions(sentence: str, cue_start: int) -> _Dims:
    """Polarity, modality, condition and attribution of a sentence, each read apart from the others.

    Negation is the "not" / "never" / "n't" in the 40 characters before the cue; modality is the first of planned,
    necessary, recommended, possible that the sentence states; the condition is the literal text from the first
    "when" / "if" / "unless" / "only with" to the end; attribution is a leading "According to X,".
    """
    polarity = "negative" if _NEGATION.search(sentence[max(0, cue_start - 40) : cue_start]) else "positive"
    modality = ASSERTED
    for name, pattern in (
        ("planned", _PLANNED),
        ("necessary", _NECESSARY),
        ("recommended", _RECOMMENDED),
        ("possible", _POSSIBLE),
    ):
        if pattern.search(sentence):
            modality = name
            break
    found = _CONDITION.search(sentence)
    condition = sentence[found.start() :].strip().rstrip(".").strip() if found else ""
    cited = _ATTRIBUTION.match(sentence)
    return _Dims(polarity, modality, cited.group("who").strip() if cited else DEFAULT_ATTRIBUTION, condition)


@dataclass(frozen=True)
class _Role:
    role: str
    text: str
    span: tuple[int, int]


def _roles(text: str, masks: list[tuple[int, int]]) -> list[_Role]:
    """The operand roles a sentence names, in text order: precision, then recognised names, then slot names.

    A grammatical slot ("quantized using X", "X format") fixes the role of a name the table does not know. Text inside
    `masks` (the parents' names) is never read, so a model called "...-GGUF" gives no container.
    """

    def masked(start: int, end: int) -> bool:
        return any(start < high and low < end for low, high in masks)

    found: dict[tuple[int, int], _Role] = {}
    for hit in _PRECISION.finditer(text):
        if not masked(*hit.span()):
            found[hit.span()] = _Role("precision", hit.group(0), hit.span())
    for hit in _WORD.finditer(text):
        role = token_role(hit.group(0))
        if role and not masked(*hit.span()):
            found.setdefault(hit.span(), _Role(role, hit.group(0), hit.span()))
    for pattern, role in ((_METHOD_SLOT, "method"), (_FORMAT_SLOT, "format")):
        for hit in pattern.finditer(text):
            span = hit.span("x")
            word = hit.group("x")
            if word.casefold() in _SLOT_STOP or masked(*span) or any(low < span[1] and span[0] < high for low, high in found):
                continue
            found[span] = _Role(token_role(word) or role, word, span)
    return sorted(found.values(), key=lambda item: item.span)


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Parent:
    """One operand of a lineage: its literal text and range, the participant it names, or the binding that failed."""

    text: str
    span: tuple[int, int]
    participant: Participant | None = None
    binding: Binding | None = None


class _Reader:
    def __init__(
        self, context: Context, roster: Roster, observations: tuple[Observation, ...], frame: Frame | None
    ) -> None:
        self.context = context
        self.roster = roster
        self.observations = observations
        self.frame = frame
        self.out = _empty()
        self._seen: dict[str, int] = {}
        self.topic: Binding | None = None  # the subject of the previous sentence of this paragraph, for "it"

    # -- identities and evidence --------------------------------------------------------------------

    def ident(self, stem: str) -> str:
        count = self._seen.get(stem, 0)
        self._seen[stem] = count + 1
        return stem if count == 0 else f"{stem}#{count}"

    @staticmethod
    def card(o: Observation, a: int, b: int) -> tuple[int, int]:
        if not o.text:
            return (o.content[0], o.content[0])
        a = min(max(a, 0), len(o.text))
        b = min(max(b, a), len(o.text))
        return o.source_span(a, b)

    def evidence(self, o: Observation, a: int, b: int, kind: EvidenceType) -> tuple[Provenance, ...]:
        return (Provenance(kind, f"{o.block}:{a}-{b}", FAMILY),)

    def this_model(self) -> Binding:
        """The disclosed model, bound through `bind_subject` (a frame, when the section sets one, speaks for another)."""
        return bind_subject("this model", self.roster, self.frame)

    # -- emitting -----------------------------------------------------------------------------------

    def statement(
        self,
        o: Observation,
        a: int,
        b: int,
        subject: Binding,
        predicate: str,
        value: str,
        dims: _Dims,
        rule: str,
        kind: EvidenceType = EvidenceType.MODEL_CARD,
        detail: str = "",
        resolution: Resolution = Resolution.RESOLVED,
    ) -> Statement:
        provenance = self.evidence(o, a, b, kind)
        status = Status.KNOWN if subject.standing == "EXPLICIT" else Status.INTERPOLATED
        made = Statement(
            id=self.ident(f"drv:{o.block}:{a}-{b}:{predicate}" + (f":{detail}" if detail else "")),
            source_ref=self.context.id,
            body=Literal(
                subject=subject.participant,
                predicate=predicate,
                value=value,
                polarity=dims.polarity,
                evidence=provenance,
                modality=dims.modality,
                attribution=dims.attribution,
                condition=dims.condition,
            ),
            rule=Rule(rule, "1"),
            span=self.card(o, a, b),
            standing=Standing(status, resolution, warrant=provenance),
            scope=subject.scope,
        )
        self.out["statements"].append(made)
        return made

    def relation(
        self, o: Observation, a: int, b: int, made: Statement, subject_text: str, parts: list[Operand]
    ) -> Relation:
        subject = Operand(
            "TERM",
            ref=made.body.subject if isinstance(made.body, Literal) else "",
            text=subject_text or "this model",
            role="subject",
        )
        operands = (Operand("STATEMENT", ref=made.id, role="proposition"), subject, *parts)
        kind = made.body.predicate if isinstance(made.body, Literal) else ""
        rel = Relation(
            id=self.ident(f"rel:{made.id}"),
            source_ref=self.context.id,
            kind=kind,
            operands=operands,
            status=relation_status(operands),
            rule=made.rule,
            span=made.span,
            context=self.context.id,
            evidence=made.body.evidence if isinstance(made.body, Literal) else (),
        )
        self.out["relations"].append(rel)
        return rel

    def residual(
        self, o: Observation, a: int, b: int, reason: str, candidates: tuple[str, ...] = (), relation: str = ""
    ) -> None:
        self.out["residuals"].append(
            Residual(
                id=self.ident(f"res:{o.block}:{a}-{b}:{reason}"),
                source_ref=self.context.id,
                family=FAMILY,
                reason=reason,
                span=self.card(o, a, b),
                source=o.text[a:b],
                context=self.context.id,
                relation=relation,
                candidates=candidates,
                evidence=self.evidence(o, a, b, EvidenceType.MODEL_CARD),
            )
        )

    def term(self, o: Observation, text: str, span: tuple[int, int], role: str, ref: str = "") -> Operand:
        return Operand("TERM", ref=ref, text=text, span=self.card(o, *span), role=role)

    # -- subjects -----------------------------------------------------------------------------------

    def subject_of(
        self, text: str, limit: int, announcing: bool = False, fragment_ok: bool = False
    ) -> tuple[Binding, str]:
        """The binding of the subject of a sentence, whose cue starts at `limit`, and the subject's text.

        The subject is the text before the sentence's first verb ("This model", "Foo-7B", "The base model"). Nothing
        before the cue (or, for `fragment_ok`, no verb before it: "AWQ 4-bit quantized version of X") is a fragment,
        whose subject is the disclosed model through its frame. A subject that is there but binds to nothing the
        card established stays unbound; it is never defaulted to the disclosed model.

        With `announcing` (a sentence that gives its own kind, "This is a merged version of X"), a bare "this" /
        "it" / "the model" that the roster cannot settle is the artifact the sentence describes, SUPPORTED: the
        sentence's own operands are its sources and never its subject.
        """
        head = _LEADING.sub("", _ATTRIBUTION.sub("", _LABEL.sub("", text[:limit]))).strip()
        verb = _VERBISH.search(head)
        region = head[: verb.start()] if verb else ("" if fragment_ok else head)
        region = region.strip(" ,;:")
        if not region:
            return self.this_model(), ""
        if region.casefold() in _WEIGHTS:
            region = "the model"
        bound = bind_subject(region, self.roster, self.frame)
        if not bound.participant and region.casefold() in _PRONOUNS and self.topic is not None:
            bound = Binding(region, self.topic.participant, self.topic.scope, "SUPPORTED", "anaphora")
        elif announcing and not bound.participant and (
            bound.rule in {"bare-reference", "sole-artifact", "frame"} or region.casefold() in _PLURAL_DEMONSTRATIVES
        ):
            implicit = self.this_model()
            bound = Binding(region, implicit.participant, implicit.scope, "SUPPORTED", "kind-sentence")
        if bound.participant and bound.rule != "anaphora":
            self.topic = bound
        return bound, region

    def unresolved_subject(self, o: Observation, a: int, b: int, bound: Binding) -> bool:
        """Record an unbound subject as a residual; true when it was unbound (nothing is then read)."""
        if bound.participant:
            return False
        self.residual(o, a, b, bound.reason or "UNRESOLVED_SUBJECT", bound.candidates)
        return True

    # -- parents ------------------------------------------------------------------------------------

    def parents_in(self, o: Observation, low: int, high: int) -> list[_Parent]:
        """The roster's parents whose establishing anchor lies within `[low, high)` of this block, in text order."""
        found: dict[tuple[str, tuple[int, int]], _Parent] = {}
        for person in self.roster.parents():
            for basis in person.bases:
                for anchor in basis.anchors:
                    inside = anchor.block == o.block and low <= anchor.span[0] and anchor.span[1] <= high
                    if inside and any(ch.isalpha() for ch in o.text[anchor.span[0] : anchor.span[1]]):
                        found.setdefault(
                            (person.id, anchor.span),
                            _Parent(o.text[anchor.span[0] : anchor.span[1]], anchor.span, person),
                        )
        return sorted(found.values(), key=lambda item: item.span)

    def open_parent(self, o: Observation, low: int, high: int) -> _Parent | None:
        """The first phrase of `[low, high)` when no established parent stands there: bound, ambiguous or verbatim."""
        hit = _OPEN_PHRASE.match(o.text, low, high)
        if hit is None:
            return None
        span = hit.span("x")
        phrase = o.text[span[0] : span[1]].strip(_NOISE)
        if not phrase or _placeholder(phrase) or len(phrase) > _OPEN_PHRASE_LIMIT:
            return None
        bound = bind_subject(phrase, self.roster, self.frame)
        if bound.participant:
            person = self.roster.get(bound.participant)
            return _Parent(phrase, span, person) if person is not None and person.kind == "PARENT" else None
        if bound.reason == "UNRESOLVED_REFERENCE":
            return _Parent(phrase, span, None, bound)
        return _Parent(phrase, span)

    def operands_after(self, o: Observation, low: int, high: int) -> list[_Parent]:
        return self.parents_in(o, low, high) or [p for p in [self.open_parent(o, low, high)] if p is not None]

    # -- lineage ------------------------------------------------------------------------------------

    def lineage(
        self,
        o: Observation,
        a: int,
        b: int,
        subject: Binding,
        subject_text: str,
        kind: str,
        parents: list[_Parent],
        roles: list[_Role],
        dims: _Dims,
        rule: str,
        evidence: EvidenceType = EvidenceType.MODEL_CARD,
        layers: dict[tuple[int, int], _Role] | None = None,
    ) -> None:
        if self.unresolved_subject(o, a, b, subject):
            return
        for parent in parents:
            named = parent.participant is not None and parent.binding is None
            if parent.binding is not None and not named:
                self.open_reference(o, a, b, subject, subject_text, kind, parent)
                continue
            made = self.statement(
                o,
                parent.span[0],
                parent.span[1],
                subject,
                kind,
                parent.text,
                dims,
                rule,
                evidence,
                detail=parent.participant.id if parent.participant else "open",
                resolution=Resolution.RESOLVED if named else Resolution.PARTIAL,
            )
            extras = [
                self.term(o, parent.text, parent.span, "parent", parent.participant.id if parent.participant else "")
            ]
            extras += [self.term(o, role.text, role.span, role.role) for role in roles]
            if layers is not None and parent.span in layers:
                extras.append(self.term(o, layers[parent.span].text, layers[parent.span].span, "layers"))
            self.relation(o, a, b, made, subject_text, extras)

    def open_reference(
        self, o: Observation, a: int, b: int, subject: Binding, subject_text: str, kind: str, parent: _Parent
    ) -> None:
        """A parent phrase that names several candidates: a PARTIAL relation and an UNRESOLVED_REFERENCE residual."""
        binding = parent.binding
        candidates = binding.candidates if binding is not None else ()
        reference = Operand(
            "REFERENCE",
            text=parent.text,
            span=self.card(o, *parent.span),
            expected="parent",
            candidates=candidates,
            role="parent",
        )
        subject_operand = Operand("TERM", ref=subject.participant, text=subject_text or "this model", role="subject")
        operands = (subject_operand, reference)
        rel = Relation(
            id=self.ident(f"rel:drv:{o.block}:{parent.span[0]}-{parent.span[1]}:{kind}"),
            source_ref=self.context.id,
            kind=kind,
            operands=operands,
            status=relation_status(operands),
            rule=Rule("derivation.reference", "1"),
            span=self.card(o, *parent.span),
            context=self.context.id,
        )
        self.out["relations"].append(rel)
        self.residual(o, parent.span[0], parent.span[1], "UNRESOLVED_REFERENCE", candidates, rel.id)

    # -- properties ---------------------------------------------------------------------------------

    def prop(
        self,
        o: Observation,
        subject: Binding,
        subject_text: str,
        kind: str,
        value: str,
        span: tuple[int, int],
        dims: _Dims,
        evidence: EvidenceType = EvidenceType.MODEL_CARD,
        cue: tuple[int, int] | None = None,
        extras: list[Operand] | None = None,
    ) -> None:
        if not value.strip() or _placeholder(value):
            return
        made = self.statement(
            o, span[0], span[1], subject, "has_property", value, dims, f"derivation.{kind}", evidence, detail=kind
        )
        operands = [Operand("TERM", text=kind, span=None if cue is None else self.card(o, *cue), role="property")]
        operands += extras or []
        self.relation(o, span[0], span[1], made, subject_text, operands)

    # -- blocks -------------------------------------------------------------------------------------

    def run(self) -> dict[str, list[Any]]:
        low, high = self.context.extent
        for index in range(low, min(high, len(self.observations))):
            o = self.observations[index]
            window = (0, len(o.text))
            local = self.context.local_span
            if local is not None and local.block == index:
                window = local.span
            if o.kind == "HEADER":
                self.front_matter(o)
            elif o.kind == "CODE":
                self.merge_configuration(o)
            elif o.kind == "TABLE":
                self.files_table(o)
            elif o.kind in {"PROSE", "ITEM", "QUOTE"}:
                self.prose(o, window)
        return self.out

    # -- front matter -------------------------------------------------------------------------------

    def front_matter(self, o: Observation) -> None:
        try:
            data = yaml.load(o.text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return
        if not isinstance(data, dict):
            return
        subject = bind_subject("this model", self.roster)

        def values(key: str) -> list[str]:
            raw = data.get(key)
            items = raw if isinstance(raw, list) else [raw]
            return [item.strip() for item in items if isinstance(item, str) and not _placeholder(item)]

        def where(value: str) -> tuple[int, int]:
            found = o.text.find(value)
            return (found, found + len(value)) if found >= 0 else (0, len(o.text))

        declared = data.get("base_model_relation")
        kind = _RELATION_OF_FIELD.get(declared if isinstance(declared, str) else "", "derived_from")
        parents = []
        for value in values("base_model"):
            span = where(value)
            found = [p for p in self.roster.find(value) if p.kind == "PARENT"]
            parents.append(_Parent(value, span, found[0] if len(found) == 1 else None))
        self.lineage(
            o, 0, len(o.text), subject, "", kind, parents, [], _Dims(), "derivation.front-matter", EvidenceType.BASE_MODEL
        )
        for key, name, evidence in (
            ("license", "license", EvidenceType.LICENSE),
            ("license_name", "license_name", EvidenceType.LICENSE),
            ("license_link", "license_link", EvidenceType.LICENSE),
            ("gated", "access", EvidenceType.MODEL_CARD),
        ):
            for value in values(key):
                at = o.text.find(f"{key}:")
                cue = (at, at + len(key)) if at >= 0 else None
                self.prop(o, subject, "", name, value, where(value), _Dims(), evidence, cue)

    # -- merge configurations -----------------------------------------------------------------------

    def merge_configuration(self, o: Observation) -> None:
        """A mergekit-style fence: one lineage per distinct source model, each slice's `layer_range` bound to its model."""
        try:
            data = yaml.load(o.text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return
        if not isinstance(data, dict) or not ({"merge_method", "slices"} & data.keys() or "models" in data):
            return
        subject = self.this_model()
        positions: dict[str, list[int]] = {}

        def locate(name: str) -> tuple[int, int]:
            if name not in positions:
                positions[name] = [m.start() for m in re.finditer(re.escape(name), o.text)]
            starts = positions[name]
            at = starts.pop(0) if len(starts) > 1 else (starts[0] if starts else 0)
            return (at, at + len(name))

        named: list[tuple[str, tuple[str, str] | None]] = []
        for item in _listing(data.get("models")):
            name = _model_name(item.get("model") if isinstance(item, dict) else item)
            if name:
                named.append((name, None))
        for piece in _listing(data.get("slices")):
            for source in _listing(piece.get("sources") if isinstance(piece, dict) else None):
                if isinstance(source, dict) and _model_name(source.get("model")):
                    rng = source.get("layer_range")
                    pair = (rng[0], rng[1]) if isinstance(rng, list) and len(rng) == 2 else None
                    named.append((_model_name(source.get("model")), pair))
        base = data.get("base_model")
        if isinstance(base, str) and not _placeholder(base):
            named.append((base, None))
        done: set[str] = set()
        for name, pair in named:
            span = locate(name)
            found = [p for p in self.roster.find(name) if p.kind == "PARENT"]
            parent = _Parent(name, span, found[0] if len(found) == 1 else None)
            if parent.participant is None:
                self.residual(o, span[0], span[1], "UNRESOLVED_SUBJECT")
                continue
            roles: list[_Role] = []
            if pair is not None and pair[0].strip().isdigit() and pair[1].strip().isdigit():
                at = o.text.find("layer_range", span[1])
                text = f"{pair[0].strip()}-{pair[1].strip()}"
                roles = [_Role("layers", text, (at, at + len("layer_range")) if at >= 0 else span)]
            if not roles and parent.participant.id in done:
                continue
            done.add(parent.participant.id)
            self.contribution(o, subject, parent, roles, "derivation.merge-config")
        method = data.get("merge_method")
        if isinstance(method, str) and not _placeholder(method):
            at = o.text.find(method)
            self.prop(o, subject, "", "merge_method", method.strip(), (at, at + len(method)), _Dims())

    def contribution(
        self,
        o: Observation,
        subject: Binding,
        parent: _Parent,
        roles: list[_Role],
        rule: str,
        dims: _Dims | None = None,
        sentence: tuple[int, int] | None = None,
    ) -> None:
        """One merged_from lineage for `parent` with `roles` (its layers), bound to exactly that parent."""
        a, b = sentence or (parent.span[0], parent.span[1])
        if self.unresolved_subject(o, a, b, subject):
            return
        who = parent.participant.id if parent.participant else "open"
        made = self.statement(o, a, b, subject, "merged_from", parent.text, dims or _Dims(), rule, detail=who)
        extras = [self.term(o, parent.text, parent.span, "parent", who if parent.participant else "")]
        extras += [self.term(o, role.text, role.span, role.role) for role in roles]
        self.relation(o, a, b, made, "", extras)

    # -- files tables -------------------------------------------------------------------------------

    def files_table(self, o: Observation) -> None:
        """A table of the repository's files: each row's file and, by the column header, that variant's own properties."""
        if "DISTRIBUTION" not in self.context.functions:
            return
        table = read_table(o.text, o.block, Block("TABLE", o.text, (0, len(o.text)), 0, ()))
        header = table.header
        labels = (
            {}
            if header is None
            else {cell.column: " ".join(cell.text.casefold().split()) for cell in header.cells}
        )
        this = self.this_model()
        for row in table.rows:
            if row.header:
                continue
            file_cell = next((cell for cell in row.cells if _FILE.search(o.text[cell.span[0] : cell.span[1]])), None)
            if file_cell is None:
                continue
            hit = _FILE.search(o.text[file_cell.span[0] : file_cell.span[1]])
            if hit is None:
                continue
            span = (file_cell.span[0] + hit.start(), file_cell.span[0] + hit.end())
            variants = [p for p in self.roster.find(hit.group(0)) if p.kind == "VARIANT"]
            self.file(o, this, hit.group(0), span, variants)
            if len(variants) != 1:
                self.residual(o, span[0], span[1], "UNRESOLVED_SUBJECT")
                continue
            variant = Binding(hit.group(0), variants[0].id, variants[0].scope, "SUPPORTED", "table-row")
            for cell in row.cells:
                kind = _HEADER_KINDS.get(labels.get(cell.column, ""))
                if cell is file_cell or kind is None or not cell.text.strip():
                    continue
                self.prop(
                    o, variant, hit.group(0), kind, cell.text.strip(), (cell.span[0], cell.span[1]), _Dims(),
                    cue=None if header is None else header.cells[cell.column].span,
                )

    def file(
        self, o: Observation, subject: Binding, name: str, span: tuple[int, int], variants: list[Participant]
    ) -> None:
        extras = []
        if len(variants) == 1:
            extras.append(self.term(o, name, span, "variant", variants[0].id))
        extension = name.rsplit(".", 1)[-1].casefold()
        if extension in _CONTAINER_OF_EXTENSION:
            extras.append(Operand("TERM", text=_CONTAINER_OF_EXTENSION[extension], role="container"))
        self.prop(o, subject, "", "file", name, span, _Dims(), extras=extras)

    # -- prose --------------------------------------------------------------------------------------

    def prose(self, o: Observation, window: tuple[int, int]) -> None:
        text = o.text
        loose = {m.end() for m in _LOOSE_CUT.finditer(text)}
        points = sorted({0, len(text), *sentence_cuts(o), *loose})
        self.topic = None
        for low, high in zip(points, points[1:], strict=False):
            while low < high and text[low].isspace():
                low += 1
            while high > low and text[high - 1].isspace():
                high -= 1
            low, high = max(low, window[0]), min(high, window[1])
            if low < high:
                self.clause(o, low, high)

    def clause(self, o: Observation, a: int, b: int) -> None:
        text = o.text[a:b]
        lead = _LEAD_IN.match(text)
        if lead is not None and self.lead_in(o, a, b, lead):
            return
        cited = _ATTRIBUTION.match(text)
        cue = announced(text, ("DERIVATION",))
        if cue is None and (plural := _PLURAL_CUE.search(text)) is not None:
            cue = Announcement(("DERIVATION",), (plural.start(), plural.end()), plural.end())
        derivation = cue is not None and not _ACTOR_CUE.search(text[cue.cue[0] : cue.cue[1]])
        if derivation and cue is not None:
            self.announcement(o, a, b, text, cue.cue, cue.operand)
        self.contributions(o, a, b, text)
        if not derivation:
            self.identity(o, a, b, text, cited.end() if cited else 0)
        self.distribution(o, a, b, text, derivation)

    def lead_in(self, o: Observation, a: int, b: int, lead: re.Match[str]) -> bool:
        label = " ".join(lead.group("label").strip(_NOISE).casefold().split())
        value_at = a + lead.start("value")
        subject = self.this_model()
        if label in _LEAD_LINEAGE:
            parents = self.operands_after(o, value_at, b)
            if not parents:
                self.residual(o, value_at, b, "UNREAD_LITERAL")
                return True
            self.lineage(o, a, b, subject, "", _LEAD_LINEAGE[label], parents, [], _Dims(), "derivation.lead-in")
            return True
        kind = _LEAD_PROPERTY.get(label)
        if kind is None:
            return False
        value = o.text[value_at:b].strip().rstrip(".").strip(_NOISE)
        cue = (a + lead.start("label"), a + lead.end("label"))
        extras = []
        if kind == "format" or kind == "quantization_method":
            role = token_role(value) or ("format" if kind == "format" else "method")
            extras.append(Operand("TERM", text=value, role=role))
        self.prop(o, subject, "", kind, value, (value_at, value_at + len(value)), _Dims(), cue=cue, extras=extras)
        return True

    def announcement(self, o: Observation, a: int, b: int, text: str, cue: tuple[int, int], operand: int) -> None:
        """A sentence that announces its derivation: subject, kind, parents and the roles it names."""
        kind = lineage_kind(text[cue[0] : cue[1]])
        subject, mention = self.subject_of(text, cue[0], announcing=True, fragment_ok=True)
        dims = _dimensions(text, cue[0])
        low, high = a + operand, b
        parents = self.operands_after(o, low, high)
        if not parents:
            self.residual(o, a + cue[0], b, "UNRESOLVED_ATTACHMENT")
            return
        masks = [(p.span[0] - a, p.span[1] - a) for p in parents if p.participant is not None]
        roles = _roles(text, masks)
        shifted = [_Role(r.role, r.text, (r.span[0] + a, r.span[1] + a)) for r in roles]
        self.lineage(o, a, b, subject, mention, kind, parents, shifted, dims, "derivation.announcement")

    def contributions(self, o: Observation, a: int, b: int, text: str) -> None:
        """"Layers 18-22 from A", "A: layers 18-22", "the others from B": each range bound to the parent named beside it."""
        found: dict[tuple[int, int], tuple[str, tuple[int, int], _Role]] = {}
        chars = _NOISE + "."
        for pattern in (_LAYERS_FIRST, _NAME_FIRST, _REMAINDER):
            for hit in pattern.finditer(text):
                raw = hit.group("name")
                name = raw.strip(chars)
                if not name:
                    continue
                begin = a + hit.start("name") + len(raw) - len(raw.lstrip(chars))
                if pattern is _REMAINDER:
                    role = _Role("layers", text[hit.start() : hit.start() + len(hit.group(0).split()[0])], (a + hit.start(), a + hit.start() + len(hit.group(0).split()[0])))
                else:
                    role = _Role("layers", f"{hit.group('a')}-{hit.group('b')}", (a + hit.start("a"), a + hit.end("b")))
                found.setdefault(role.span, (name, (begin, begin + len(name)), role))
        if not found:
            return
        subject = self.this_model()
        for span in sorted(found):
            name, name_span, role = found[span]
            people = [p for p in self.roster.find(name) if p.kind == "PARENT"]
            if len(people) != 1:
                self.residual(o, name_span[0], name_span[1], "UNRESOLVED_SUBJECT")
                continue
            parent = _Parent(name, name_span, people[0])
            self.contribution(o, subject, parent, [role], "derivation.contribution", _dimensions(text, 0), (a, b))

    def identity(self, o: Observation, a: int, b: int, text: str, start: int) -> None:
        """`is_a` and the size, architecture and modality properties of a kind phrase; sizes of "N parameters"."""
        sized: set[int] = set()
        kind = _KIND_PHRASE.search(text, start)
        if kind is not None:
            np_span = (a + kind.start("np"), a + kind.end("np"))
            words = kind.group("np").split()
            if words and words[0].casefold() not in _DERIVATIVE_WORDS:
                subject, mention = self.subject_of(text, kind.start(), announcing=True)
                dims = _dimensions(text, kind.start("np"))
                if self.unresolved_subject(o, a, b, subject):
                    return
                self.prop_is_a(o, subject, mention, kind.group("np"), np_span, dims)
                offset = kind.start("np")
                for word in re.finditer(r"\S+", kind.group("np")):
                    token = word.group(0).strip(",.")
                    span = (a + offset + word.start(), a + offset + word.start() + len(token))
                    for name, test in (
                        ("size", lambda t: bool(_SIZE_TOKEN.match(t))),
                        ("architecture", lambda t: t.casefold() in _ARCHITECTURES),
                        ("modality", lambda t: t.casefold() in _MODALITIES),
                    ):
                        if test(token):
                            # A qualified number inside an arbitrary noun phrase cannot
                            # supply a bare magnitude. Keep the full kind operand.
                            if name == "size" and word.start() != 0:
                                continue
                            sized.add(span[0])
                            self.prop(o, subject, mention, name, token, span, dims)
        attributed: set[int] = set()
        for found in _SIZE_ATTRIBUTIVE.finditer(text):
            attributed.add(found.start("n"))
            self.attributive_size(o, a, b, text, found)
        previous_end: int | None = None
        for hit in _SIZE_PARAMS.finditer(text):
            span = (a + hit.start("v"), a + hit.end("v"))
            if span[0] in sized or hit.start("v") in attributed:
                continue
            subject, mention = self.subject_of(text, hit.start("v"))
            if self.unresolved_subject(o, a, b, subject):
                continue
            # Only a complete numeric slot establishes an exact measurement. An
            # intervening qualifier or the tail of a range is not a bare count.
            prefix = text[:hit.start("v")]
            verb = _VERBISH.search(prefix)
            modifier = prefix[verb.end() if verb else 0:].strip()
            if previous_end is not None and prefix[previous_end:].strip() in {",", "and", ", and"}:
                modifier = ""
            previous_end = hit.end()
            role = hit.group("role")
            extras = (
                [self.term(o, role, (a + hit.start("role"), a + hit.end("role")), "measurement_role")]
                if role else []
            )
            if modifier:
                precision = _EXACTNESS.get(modifier)
                if precision is None:
                    self.residual(o, a, b, "UNREAD_LITERAL")
                    continue
                extras.append(Operand("TERM", text=precision, role="measurement_exactness"))
            self.prop(o, subject, mention, "size", hit.group("v"), span,
                      _dimensions(text, hit.start("v")), extras=extras)

    def attributive_size(self, o: Observation, a: int, b: int, text: str, hit: re.Match[str]) -> None:
        """The size of an attributive phrase ("a 7-billion-parameter model"): the same `derivation.size` statement.

        The subject is the sentence's own: the words before "is a" / "are the" when the phrase is a predicate nominal
        ("This is a 7-billion-parameter model"), or the disclosed model when nothing precedes the phrase but its
        determiner (a fragment, "A 7-billion-parameter model."). A phrase anywhere else ("We trained a ...") is
        attached to nothing the sentence establishes: a residual, never a defaulted subject."""
        before = text[: hit.start()]
        lead = _ATTRIBUTIVE_LEAD.search(before)
        if lead is not None:
            before = before[: lead.start()]
        copula = _COPULA_LEAD.search(before)
        if copula is not None:
            subject, mention = self.subject_of(text, copula.start(), announcing=True)
        elif not before.strip(" ,;:"):
            subject, mention = self.subject_of(text, 0)
        else:
            self.residual(o, a + hit.start("n"), b, "UNRESOLVED_ATTACHMENT")
            return
        if self.unresolved_subject(o, a, b, subject):
            return
        op = hit.group("op")
        extras: list[Operand] = []
        if op:
            extras.append(Operand("TERM", text=_EXACTNESS[op], role="measurement_exactness"))
        scale = hit.group("s")
        value = f"{hit.group('n')}{scale}" if len(scale) == 1 else f"{hit.group('n')} {scale}"
        span = (a + hit.start("n"), a + hit.end("s"))
        self.prop(o, subject, mention, "size", value, span, _dimensions(text, hit.start("n")), extras=extras)

    def prop_is_a(
        self, o: Observation, subject: Binding, mention: str, value: str, span: tuple[int, int], dims: _Dims
    ) -> None:
        made = self.statement(o, span[0], span[1], subject, "is_a", value, dims, "derivation.is_a", detail="kind")
        self.relation(o, span[0], span[1], made, mention, [])

    def distribution(self, o: Observation, a: int, b: int, text: str, derivation: bool) -> None:
        dims = _dimensions(text, 0)
        subject: Binding | None = None

        def bound(limit: int) -> tuple[Binding, str] | None:
            found = self.subject_of(text, limit)
            return None if self.unresolved_subject(o, a, b, found[0]) else found

        hit = _LICENSE_SENTENCE.search(text)
        if hit is not None and (found := bound(hit.start())) is not None:
            self.prop(o, found[0], found[1], "license", hit.group("v").strip(), (a + hit.start("v"), a + hit.end("v")), dims, EvidenceType.LICENSE)
        if not derivation:
            hit = _FORMAT_SENTENCE.search(text)
            if hit is not None and _format_name(hit.group("v")) and (found := bound(hit.start())) is not None:
                word = hit.group("v")
                role = token_role(word) or "format"
                self.prop(
                    o, found[0], found[1], "format", word, (a + hit.start("v"), a + hit.end("v")), _dimensions(text, hit.start()),
                    extras=[Operand("TERM", text=word, role=role)],
                )
            hit = _FORMAT_VARIANT.search(text)
            if hit is not None and token_role(hit.group("v")) and (found := bound(hit.start())) is not None:
                word = hit.group("v")
                self.prop(
                    o, found[0], found[1], "format", word, (a + hit.start("v"), a + hit.end("v")), _dimensions(text, hit.start()),
                    extras=[Operand("TERM", text=word, role=token_role(word))],
                )
            hit = _QUANT_METHOD_SENTENCE.search(text)
            if hit is not None and (found := bound(hit.start())) is not None:
                word = hit.group("x")
                self.prop(
                    o, found[0], found[1], "quantization_method", word, (a + hit.start("x"), a + hit.end("x")), _dimensions(text, hit.start()),
                    extras=[Operand("TERM", text=word, role=token_role(word) or "method")],
                )
        hit = _ACCESS.search(text)
        if hit is not None and (found := bound(hit.start())) is not None:
            self.prop(o, found[0], found[1], "access", hit.group(0), (a + hit.start(), a + hit.end()), dims)
        if "DISTRIBUTION" in self.context.functions:
            for named in _FILE.finditer(text):
                variants = [p for p in self.roster.find(named.group(0)) if p.kind == "VARIANT"]
                if subject is None:
                    subject = self.this_model()
                self.file(o, subject, named.group(0), (a + named.start(), a + named.end()), variants)


def _listing(value: object) -> list[Any]:
    return list(value) if isinstance(value, list) else []


def _model_name(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict) and isinstance(value.get("path"), str):
        return str(value["path"]).strip()
    return ""


def read_derivation(
    context: Context,
    *,
    roster: Roster,
    observations: tuple[Observation, ...],
    frame: Frame | None = None,
) -> dict[str, list[Any]]:
    """Read one contextual object for identity, derivation and distribution.

    Returns `{"statements": [...], "relations": [...], "residuals": [...]}`. `frame` is the participant the context's
    section is set aside for (`binding.frame_of`), when the caller has one; without it the disclosed model speaks.
    """
    if not READ_FUNCTIONS & set(context.functions):
        return _empty()
    return _Reader(context, roster, observations, frame).run()


__all__ = [
    "FAMILY",
    "FORMAT_ROLES",
    "LINEAGE_KINDS",
    "OPERAND_ROLES",
    "READ_FUNCTIONS",
    "lineage_kind",
    "read_derivation",
    "token_role",
]
