"""Sections: the authored card section table, its purpose lookup, its admission veto, and the topology anchors.

`section_purpose(heading)` gives the purpose of a card heading, one of `PURPOSES`. The map is the
authored table in `docs/card-reader-port.md` §2 (card-confirmed 2026-12-25), not mined: `SECTION_TABLE`
is an exact map from a normalized heading, `_FAMILIES` is a short ordered list of substring rules
applied only after an exact miss, and any other heading is "UNKNOWN". An UNKNOWN heading is kept
UNRESOLVED by the caller; this module never guesses a purpose.

`section_admission(fact_type, purpose)` is the veto: whether a fact read under a section is admitted
as a position, recorded as held content (the author's claim, R11 in `docs/rulings.md`), or censored.

`resolve_heading(heading)` is the closed table read as a standing: a heading the table (or one of the
few regex families) knows is EXPLICIT with its purpose; any other heading is UNRESOLVED and is kept,
never guessed. `section_purpose` and its table are unchanged by it.

`read_topology_anchors(structure)` ports the mechanism of the Story Engine's `topology_anchors`
(`~/resume/Pipeline/tools/story_engine/topology_anchors.py`) to a card. It forms, for each region of the
card's structure, the bounded hypothesis of which of the ten construction-history functions
(`FUNCTIONS`: IDENTITY, DERIVATION, CAPABILITY, TRAINING, INTENDED_USE, OPERATING_CONDITIONS,
REPORTED_BEHAVIOR, LIMITATIONS, PROVENANCE, DISTRIBUTION; `docs/internal/card-reader-topology.md` §3) the
region discloses, with the provenance of each hypothesis. It produces hypotheses and evidence, never
statements: no subject, polarity or predicate is read here. The standing of a hypothesis is one of
`STANDINGS`:
- EXPLICIT: the region is introduced by a heading or lead-in the closed tables know (the direct literal
  tables `SECTION_TABLE`, `FUNCTION_HEADINGS`, `LEAD_IN_FUNCTIONS` and the regex families). Member cues
  are recorded as evidence but never change an EXPLICIT hypothesis.
- SUPPORTED: the region is not itself introduced by a known heading, and its functions come from the
  nearest enclosing EXPLICIT section (inheritance), a list run, a list's lead-in item, or from one
  function cued by the region's own members (local cue words).
- UNRESOLVED: nothing establishes a function; all ten stay open. The introducer (if any) and the
  enclosing sections are kept as context. Abstention is the rigor.
The FRONT_MATTER region is EXPLICIT by structure: the card's own YAML header.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card
modules `observations`, `regions` and `structure`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .observations import Anchor
from .regions import Region
from .structure import CardStructure

PURPOSES: frozenset[str] = frozenset(
    {
        "DESCRIPTION",
        "USAGE",
        "TRAINING",
        "EVALUATION",
        "LIMITATIONS",
        "INTENDED_USE",
        "LICENSE",
        "CITATION",
        "FILES",
        "COMPATIBILITY",
        "CREDITS",
        "UNKNOWN",
    }
)

# The minimal fact-type vocabulary. D4 extends it; a fact_type outside it takes the general rules.
FACT_TYPES: frozenset[str] = frozenset(
    {"benchmark", "eval", "license", "capability", "size", "lineage", "other"}
)

# The authored exact map: normalized heading -> purpose. Closed; a new heading falls to UNKNOWN.
SECTION_TABLE: dict[str, str] = {
    # DESCRIPTION
    "model description": "DESCRIPTION",
    "model details": "DESCRIPTION",
    "description": "DESCRIPTION",
    "introduction": "DESCRIPTION",
    "about": "DESCRIPTION",
    "overview": "DESCRIPTION",
    "model overview": "DESCRIPTION",
    "model architecture": "DESCRIPTION",
    "key features": "DESCRIPTION",
    "highlights": "DESCRIPTION",
    # USAGE
    "usage": "USAGE",
    "model usage": "USAGE",
    "how to use": "USAGE",
    "how to get started with the model": "USAGE",
    "quick start": "USAGE",
    "quickstart": "USAGE",
    "inference": "USAGE",
    "prompt format": "USAGE",
    "installation": "USAGE",
    "requirements": "USAGE",
    # TRAINING
    "training": "TRAINING",
    "training data": "TRAINING",
    "training dataset": "TRAINING",
    "training procedure": "TRAINING",
    "training details": "TRAINING",
    "training hyperparameters": "TRAINING",
    "framework versions": "TRAINING",
    # EVALUATION
    "evaluation": "EVALUATION",
    "evaluation results": "EVALUATION",
    "results": "EVALUATION",
    "performance": "EVALUATION",
    "benchmarks": "EVALUATION",
    "benchmark results": "EVALUATION",
    # LIMITATIONS
    "limitations": "LIMITATIONS",
    "bias risks and limitations": "LIMITATIONS",
    "ethical considerations": "LIMITATIONS",
    "out-of-scope use": "LIMITATIONS",
    "disclaimer": "LIMITATIONS",
    "intended uses & limitations": "LIMITATIONS",
    # INTENDED_USE
    "intended use": "INTENDED_USE",
    "intended uses": "INTENDED_USE",
    "uses": "INTENDED_USE",
    # LICENSE
    "license": "LICENSE",
    # CITATION
    "citation": "CITATION",
    # FILES
    "files": "FILES",
    "provided files": "FILES",
    "provided quants": "FILES",
    "repositories available": "FILES",
    # COMPATIBILITY
    "compatibility": "COMPATIBILITY",
    # CREDITS (boilerplate, low-information, set aside)
    "credits": "CREDITS",
    "acknowledgements": "CREDITS",
    "thanks": "CREDITS",
    "thanks and how to contribute": "CREDITS",
    "contact": "CREDITS",
    "discord": "CREDITS",
    "faq / model request": "CREDITS",
}

# Near-variant rules, applied in order after an exact miss: the first whose substring the normalized
# heading contains gives the purpose. Conservative by design; everything else is UNKNOWN.
_FAMILIES: tuple[tuple[str, str], ...] = (
    ("training", "TRAINING"),
    ("limitation", "LIMITATIONS"),
    ("license", "LICENSE"),
    ("citation", "CITATION"),
    ("benchmark", "EVALUATION"),
    ("evaluation", "EVALUATION"),
    ("intended use", "INTENDED_USE"),
    ("quant", "FILES"),
)

# A markdown image, `![alt](url)`: a badge is one of these, and it is removed whole.
_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
# [text](url) -> text. Bounded: the url ends at the first ")", so a ")" inside a url cuts it.
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
# Trailing punctuation and whitespace, trimmed: `:`, `-`, en dash (U+2013), em dash (U+2014).
_TRAILING = re.compile(r"[\s:\-–—]+\Z")
_WHITESPACE = re.compile(r"\s+")
# The markup characters ` * _ # > are removed wherever they occur in a heading.
_MARKUP = str.maketrans("", "", "`*_#>")


def _normalize_heading(heading: str) -> str:
    """The lookup key for a heading: lowercase; images removed; links replaced by their text; markup
    characters removed; leading whitespace and trailing punctuation trimmed; internal whitespace
    collapsed to single spaces."""
    text = heading.lower()
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = text.translate(_MARKUP)
    text = text.lstrip()
    text = _TRAILING.sub("", text)
    return _WHITESPACE.sub(" ", text)


def section_purpose(heading: str) -> str:
    """The purpose of a card heading, one of `PURPOSES`: the exact table first, then the first family
    substring, else "UNKNOWN". UNKNOWN is returned, never guessed."""
    key = _normalize_heading(heading)
    purpose = SECTION_TABLE.get(key)
    if purpose is not None:
        return purpose
    for needle, family_purpose in _FAMILIES:
        if needle in key:
            return family_purpose
    return "UNKNOWN"


def section_admission(fact_type: str, purpose: str) -> str:
    """The veto for a fact of `fact_type` read under the section `purpose`: "admitted" (it becomes a
    bank position), "held_content" (recorded as the author's claim, not a position), or "censored"
    (not recorded).

    Rules, per R11 in docs/rulings.md and docs/card-reader-port.md §2:
    - any fact under CREDITS is censored (boilerplate yields no facts);
    - a benchmark or eval fact is held content in every other section;
    - a license fact is censored under CITATION (a bibtex license field is not the model's license)
      and held content otherwise;
    - every other fact is admitted. A fact_type outside FACT_TYPES takes these same general rules.
    """
    if purpose == "CREDITS":
        return "censored"
    if fact_type in ("benchmark", "eval"):
        return "held_content"
    if fact_type == "license":
        return "censored" if purpose == "CITATION" else "held_content"
    return "admitted"


# ---------------------------------------------------------------------------------------------------
# The closed table read as a standing
# ---------------------------------------------------------------------------------------------------

UNRESOLVED = "UNRESOLVED"
"""The purpose of a heading the closed table does not know, and the standing of a hypothesis nothing
establishes."""

SECTION_PURPOSES: frozenset[str] = PURPOSES - {"UNKNOWN"}
"""The eleven purposes of the closed card section table (every purpose but UNKNOWN)."""

STANDINGS: tuple[str, ...] = ("EXPLICIT", "SUPPORTED", UNRESOLVED)

# Regex families, applied by `resolve_heading` after the exact table and the substring families miss. Each
# is matched against the whole normalized heading. Few and conservative: a heading none of them covers is
# UNRESOLVED. `section_purpose` does not consult these.
_REGEX_FAMILIES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), purpose)
    for pattern, purpose in (
        (
            r"(?:about|overview of|summary of|description of)(?: (?:this|the))? (?:model|model card|repo|repository)",
            "DESCRIPTION",
        ),
        (r"model summary|(?:short|brief|quick) (?:summary|overview|description|introduction)", "DESCRIPTION"),
        (
            r"how to (?:use|run|load)(?: (?:this|the|it))?(?: model)?(?: (?:with|in|using|via) [\w .+/-]+)?",
            "USAGE",
        ),
        (
            r"(?:use|run|load|using|running|loading) (?:this|the) model(?: (?:with|in|using|via) [\w .+/-]+)?",
            "USAGE",
        ),
        (
            r"usage (?:examples?|instructions?|guide|notes?)|usage (?:with|in|using) [\w .+/-]+"
            r"|getting started(?: with [\w .+/-]+)?|code examples?",
            "USAGE",
        ),
    )
)

_ABOUT = re.compile(r"about (\S.*)")
_NAME_SEPARATORS = re.compile(r"[-_.\s]+")
_MIN_ABOUT_NAME = 3


@dataclass(frozen=True)
class SectionReading:
    """A heading read through the closed table.

    `heading` is the normalized lookup key. `purpose` is one of `SECTION_PURPOSES`, or UNRESOLVED. `standing`
    is EXPLICIT when the table, a family or the named model gave the purpose, and UNRESOLVED otherwise.
    `rule` names what gave it: "table", "family", "regex-family", "about-model" or "unresolved".
    """

    heading: str
    purpose: str
    standing: str
    rule: str


def resolve_heading(heading: str, model_id: str | None = None) -> SectionReading:
    """The reading of a heading: its purpose with standing EXPLICIT when the closed table knows it, else
    purpose UNRESOLVED with standing UNRESOLVED. Never guessed.

    In order: the exact `SECTION_TABLE`, the substring families of `section_purpose`, the regex families,
    then "about <name>" where `<name>` (three or more characters) is the start of the model's own name
    (the part of `model_id` after the last "/", compared with "-", "_", "." and spaces equal). Anything
    else, and an empty heading, is UNRESOLVED.
    """
    key = _normalize_heading(heading)
    if key in SECTION_TABLE:
        return SectionReading(key, SECTION_TABLE[key], "EXPLICIT", "table")
    purpose = section_purpose(heading)
    if purpose != "UNKNOWN":
        return SectionReading(key, purpose, "EXPLICIT", "family")
    for pattern, family_purpose in _REGEX_FAMILIES:
        if pattern.fullmatch(key):
            return SectionReading(key, family_purpose, "EXPLICIT", "regex-family")
    if model_id is not None and _about_the_model(key, model_id):
        return SectionReading(key, "DESCRIPTION", "EXPLICIT", "about-model")
    return SectionReading(key, UNRESOLVED, UNRESOLVED, "unresolved")


def _about_the_model(key: str, model_id: str) -> bool:
    """Whether `key` is "about <start of the model's name>"."""
    found = _ABOUT.fullmatch(key)
    if found is None:
        return False
    named = _NAME_SEPARATORS.sub(" ", found.group(1)).strip()
    name = _NAME_SEPARATORS.sub(" ", model_id.rsplit("/", 1)[-1].lower()).strip()
    return len(named) >= _MIN_ABOUT_NAME and name.startswith(named)


# ---------------------------------------------------------------------------------------------------
# The ten functions and the authored function tables
# ---------------------------------------------------------------------------------------------------

FUNCTIONS: tuple[str, ...] = (
    "IDENTITY",
    "DERIVATION",
    "CAPABILITY",
    "TRAINING",
    "INTENDED_USE",
    "OPERATING_CONDITIONS",
    "REPORTED_BEHAVIOR",
    "LIMITATIONS",
    "PROVENANCE",
    "DISTRIBUTION",
)
"""The card topology's ten functions (topology §3), in their one canonical order."""

# The functions a section of each purpose may disclose. DESCRIPTION is where "it's one of those, except..."
# is told, so it stays open to all ten (as the Story Engine's "about the role"). TRAINING also holds the
# procedure that may take part in DERIVATION. CREDITS is boilerplate and only ever PROVENANCE. A heading in
# `FUNCTION_HEADINGS` takes its own functions over its purpose's (the excluded applications of SDXL's
# "Out-of-Scope Use" are INTENDED_USE as well as LIMITATIONS).
PURPOSE_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "DESCRIPTION": FUNCTIONS,
    "USAGE": ("CAPABILITY", "OPERATING_CONDITIONS"),
    "TRAINING": ("DERIVATION", "TRAINING"),
    "EVALUATION": ("REPORTED_BEHAVIOR",),
    "LIMITATIONS": ("LIMITATIONS",),
    "INTENDED_USE": ("INTENDED_USE",),
    "LICENSE": ("DISTRIBUTION",),
    "CITATION": ("PROVENANCE",),
    "FILES": ("DERIVATION", "OPERATING_CONDITIONS", "DISTRIBUTION"),
    "COMPATIBILITY": ("OPERATING_CONDITIONS",),
    "CREDITS": ("PROVENANCE",),
}

# The functions of the YAML front matter: the fields a card header carries (base_model, library_name,
# pipeline_tag, datasets, model-index, license, language, tags). Never INTENDED_USE, OPERATING_CONDITIONS
# or LIMITATIONS: no header field is one.
FRONT_MATTER_FUNCTIONS: tuple[str, ...] = (
    "IDENTITY",
    "DERIVATION",
    "CAPABILITY",
    "TRAINING",
    "REPORTED_BEHAVIOR",
    "PROVENANCE",
    "DISTRIBUTION",
)

# Direct literal headings that name their functions: headings that are not one of the eleven purposes (the
# purposes stay small and closed), and the two whose functions are finer than their purpose's. Keys are
# normalized headings (`_normalize_heading`).
FUNCTION_HEADINGS: dict[str, tuple[str, ...]] = {
    "out-of-scope use": ("INTENDED_USE", "LIMITATIONS"),
    "intended uses & limitations": ("INTENDED_USE", "LIMITATIONS"),
    "merge details": ("DERIVATION",),
    "merge method": ("DERIVATION",),
    "merge configuration": ("DERIVATION",),
    "models merged": ("DERIVATION",),
    "base model": ("DERIVATION",),
    "base models": ("DERIVATION",),
    "parent models": ("DERIVATION",),
    "model lineage": ("DERIVATION",),
    "capabilities": ("CAPABILITY",),
    "model capabilities": ("CAPABILITY",),
    "supported inputs": ("CAPABILITY",),
    "supported tasks": ("CAPABILITY",),
    "supported languages": ("CAPABILITY",),
    "specifications": ("IDENTITY",),
    "model specifications": ("IDENTITY",),
    "architecture": ("IDENTITY",),
    "dataset": ("TRAINING",),
    "datasets": ("TRAINING",),
    "use cases": ("INTENDED_USE",),
    "direct use": ("INTENDED_USE",),
    "downstream use": ("INTENDED_USE",),
    "applications": ("INTENDED_USE",),
    "hardware": ("OPERATING_CONDITIONS",),
    "hardware requirements": ("OPERATING_CONDITIONS",),
    "system requirements": ("OPERATING_CONDITIONS",),
    "memory requirements": ("OPERATING_CONDITIONS",),
    "serving": ("OPERATING_CONDITIONS",),
    "deployment": ("OPERATING_CONDITIONS",),
    "recommended settings": ("OPERATING_CONDITIONS",),
    "recommended parameters": ("OPERATING_CONDITIONS",),
    "inference parameters": ("OPERATING_CONDITIONS",),
    "comparison": ("REPORTED_BEHAVIOR",),
    "model comparison": ("REPORTED_BEHAVIOR",),
    "metrics": ("REPORTED_BEHAVIOR",),
    "known issues": ("LIMITATIONS",),
    "caveats": ("LIMITATIONS",),
    "risks": ("LIMITATIONS",),
    "bias": ("LIMITATIONS",),
    "authors": ("PROVENANCE",),
    "contributors": ("PROVENANCE",),
    "bibtex": ("PROVENANCE",),
    "references": ("PROVENANCE",),
    "download": ("DISTRIBUTION",),
    "downloads": ("DISTRIBUTION",),
    "how to download": ("DISTRIBUTION",),
    "download instructions": ("DISTRIBUTION",),
    "model files": ("DISTRIBUTION",),
}

# The lead-in labels of an item ("**Developed by:** x") that name a function. Keys are normalized lead-ins.
LEAD_IN_FUNCTIONS: dict[str, tuple[str, ...]] = {
    "developed by": ("PROVENANCE",),
    "funded by": ("PROVENANCE",),
    "shared by": ("PROVENANCE",),
    "created by": ("PROVENANCE",),
    "maintained by": ("PROVENANCE",),
    "author": ("PROVENANCE",),
    "authors": ("PROVENANCE",),
    "model developer": ("PROVENANCE",),
    "quantized by": ("DERIVATION", "PROVENANCE"),
    "finetuned from model": ("DERIVATION",),
    "fine-tuned from model": ("DERIVATION",),
    "finetuned from": ("DERIVATION",),
    "fine-tuned from": ("DERIVATION",),
    "base model": ("DERIVATION",),
    "parent model": ("DERIVATION",),
    "original model": ("DERIVATION",),
    "source model": ("DERIVATION",),
    "quantized from": ("DERIVATION",),
    "merged from": ("DERIVATION",),
    "merge method": ("DERIVATION",),
    "model type": ("IDENTITY",),
    "model architecture": ("IDENTITY",),
    "architecture": ("IDENTITY",),
    "parameters": ("IDENTITY",),
    "parameter count": ("IDENTITY",),
    "model size": ("IDENTITY",),
    "context length": ("IDENTITY",),
    "context window": ("IDENTITY",),
    "vocab size": ("IDENTITY",),
    "language": ("IDENTITY",),
    "languages": ("IDENTITY",),
    "language(s)": ("IDENTITY",),
    "language(s) (nlp)": ("IDENTITY",),
    "license": ("DISTRIBUTION",),
    "licence": ("DISTRIBUTION",),
    "repository": ("DISTRIBUTION",),
    "format": ("DISTRIBUTION",),
    "file format": ("DISTRIBUTION",),
    "training data": ("TRAINING",),
    "trained on": ("TRAINING",),
    "training procedure": ("TRAINING",),
    "dataset": ("TRAINING",),
    "datasets": ("TRAINING",),
    "epochs": ("TRAINING",),
    "learning rate": ("TRAINING",),
    "batch size": ("TRAINING",),
    "optimizer": ("TRAINING",),
    "intended use": ("INTENDED_USE",),
    "direct use": ("INTENDED_USE",),
    "use cases": ("INTENDED_USE",),
    "out-of-scope use": ("INTENDED_USE", "LIMITATIONS"),
    "limitations": ("LIMITATIONS",),
    "known issues": ("LIMITATIONS",),
    "caveats": ("LIMITATIONS",),
    "requirements": ("OPERATING_CONDITIONS",),
    "hardware": ("OPERATING_CONDITIONS",),
    "recommended settings": ("OPERATING_CONDITIONS",),
    "temperature": ("OPERATING_CONDITIONS",),
    "top-p": ("OPERATING_CONDITIONS",),
    "top-k": ("OPERATING_CONDITIONS",),
    "chat template": ("OPERATING_CONDITIONS",),
    "benchmark": ("REPORTED_BEHAVIOR",),
    "results": ("REPORTED_BEHAVIOR",),
    "accuracy": ("REPORTED_BEHAVIOR",),
}

# Local cue words: a closed list of (function, pattern). A pattern is searched in the casefolded text of one
# member (a list item body, a table header or first-column cell, a code fence). The Story Engine's
# `_member_cue`, over card words instead of hiring words.
_CUE_SOURCES: tuple[tuple[str, str], ...] = (
    ("IDENTITY", r"\b\d+(?:\.\d+)?\s?[bm]\s+param(?:eter)?s?\b|\b(?:parameters|layers|hidden size|vocab(?:ulary)? size|context (?:length|window)|mixture[- ]of[- ]experts|moe|architecture)\b"),
    ("DERIVATION", r"\b(?:merge[ds]?|merging|quantiz(?:ed|ation)|fine[- ]?tuned (?:from|on top of)|finetuned from|based on|derived from|base model|parent models?|converted from|distilled from)\b"),
    ("CAPABILITY", r"\b(?:supports?|supported|capable of|capabilit(?:y|ies)|able to|multimodal|vision|tool[- ]?calling|function[- ]?calling)\b"),
    ("TRAINING", r"\b(?:trained (?:on|with|using)|training (?:data|set|dataset|procedure|hyperparameters)|fine[- ]?tuned (?:on|with|using)|epochs?|learning rate|batch size|optimizer|dpo|sft|rlhf|post[- ]trained|pre[- ]?trained)\b"),
    ("INTENDED_USE", r"\b(?:intended (?:for|use|to be used)|designed for|meant for|use cases?|suitable for|ideal for|recommended for|out[- ]of[- ]scope)\b"),
    ("OPERATING_CONDITIONS", r"\b(?:requires?|required|needs?|must (?:use|have|be)|pip install|vram|gpu|cpu|ram|cuda|vllm|sglang|llama\.cpp|ollama|runtime|hardware|branch|dependenc(?:y|ies))\b"),
    ("REPORTED_BEHAVIOR", r"\b(?:benchmarks?|scores?|accuracy|mmlu|gsm8k|humaneval|bleu|perplexity|pass@\d+|f1|outperforms?|state[- ]of[- ]the[- ]art|sota|evaluat(?:ed|ion))\b"),
    ("LIMITATIONS", r"\b(?:limitations?|known issues?|struggles?|may (?:produce|generate|hallucinate|be inaccurate)|hallucinat\w*|biases|biased|not guaranteed|not suitable)\b"),
    ("PROVENANCE", r"\b(?:developed by|created by|authored by|maintained by|funded by|quantized by|citation|cite|bibtex|arxiv|et al)\b|@(?:article|misc|inproceedings)"),
    ("DISTRIBUTION", r"\b(?:licen[sc]e[ds]?|download(?:s|ing)?|gguf|safetensors|filename|file size|huggingface-cli)\b"),
)
_CUES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (function, re.compile(pattern)) for function, pattern in _CUE_SOURCES
)

_LIST_KINDS = frozenset({"LIST", "LIST_RUN"})
_INTRODUCED_KINDS = frozenset(
    {"NATIVE_SECTION", "STYLED_SECTION", "LIST", "LIST_RUN", "TABLE", "CODE", "ITEM_INTRODUCTION"}
)
_INHERITING_KINDS = _INTRODUCED_KINDS - {"ITEM_INTRODUCTION"}


@dataclass(frozen=True)
class Evidence:
    """One piece of provenance for a hypothesis.

    `rule` is one of: "front-matter", "explicit-heading", "explicit-function-heading", "explicit-lead-in",
    "unresolved-introduction", "inherited-context", "item-introduction", "member-context",
    "cooperating-member-scope". `anchors` are the ranges of visible text it rests on and `functions` the
    functions it speaks for. `relation` is set only on "member-context": how the cued function stands to
    the hypothesis it was found under ("agreement", "disagreement", "compatible-candidate" or
    "outside-candidate"), else "".
    """

    rule: str
    anchors: tuple[Anchor, ...]
    functions: tuple[str, ...]
    relation: str = ""


@dataclass(frozen=True)
class AnchorHypothesis:
    """The bounded function hypothesis of one region.

    `region` and `kind` are the region's id and kind; `functions` are the candidate functions in `FUNCTIONS`
    order (all ten when nothing narrows them); `standing` is one of `STANDINGS`; `purpose` is the section
    purpose the heading gave, inherited or not, or UNRESOLVED; `introduction` is the visible text of the
    region's introducer ("" when nothing introduces it); `enclosing` are the ids of the sections that enclose
    the region, outermost first, kept as its context; `inherited_from` is the id of the region the functions
    were taken from, or None; `evidence` is the provenance.
    """

    region: str
    kind: str
    functions: tuple[str, ...]
    standing: str
    purpose: str
    introduction: str
    enclosing: tuple[str, ...]
    inherited_from: str | None
    evidence: tuple[Evidence, ...]


@dataclass
class _Draft:
    """A hypothesis under construction."""

    region: Region
    functions: tuple[str, ...] = FUNCTIONS
    standing: str = UNRESOLVED
    purpose: str = UNRESOLVED
    introduction: str = ""
    inherited_from: str | None = None
    evidence: list[Evidence] = field(default_factory=list)

    def freeze(self) -> AnchorHypothesis:
        return AnchorHypothesis(
            self.region.id,
            self.region.kind,
            self.functions,
            self.standing,
            self.purpose,
            self.introduction,
            self.region.enclosing_sections,
            self.inherited_from,
            tuple(self.evidence),
        )


def _ordered(functions: set[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(function for function in FUNCTIONS if function in functions)


def _unique(anchors: list[Anchor]) -> tuple[Anchor, ...]:
    return tuple(dict.fromkeys(anchors))


def _visible(structure: CardStructure, anchors: tuple[Anchor, ...]) -> str:
    """The visible text the anchors cover, joined by a space."""
    return " ".join(structure.observations[a.block].text[a.span[0] : a.span[1]] for a in anchors)


# ---------------------------------------------------------------------------------------------------
# Direct hypotheses: the region's own introduction
# ---------------------------------------------------------------------------------------------------


def _direct(structure: CardStructure, region: Region, model_id: str | None) -> _Draft:
    """The hypothesis the region's own introducer establishes: EXPLICIT, or UNRESOLVED with the introducer kept."""
    draft = _Draft(region)
    if region.kind == "FRONT_MATTER":
        draft.functions = FRONT_MATTER_FUNCTIONS
        draft.standing = "EXPLICIT"
        anchor = structure.observations[region.extent[0]].anchor()
        draft.evidence.append(Evidence("front-matter", (anchor,), FRONT_MATTER_FUNCTIONS))
        return draft
    anchors = region.introducer
    draft.introduction = _visible(structure, anchors)
    if not anchors:
        return draft
    explicit = _explicit_functions(draft.introduction, region.kind, model_id)
    if explicit is None:
        draft.evidence.append(Evidence("unresolved-introduction", anchors, FUNCTIONS))
        return draft
    rule, purpose, functions = explicit
    draft.functions, draft.standing, draft.purpose = functions, "EXPLICIT", purpose
    draft.evidence.append(Evidence(rule, anchors, functions))
    return draft


def _explicit_functions(
    introduction: str, kind: str, model_id: str | None
) -> tuple[str, str, tuple[str, ...]] | None:
    """The (rule, purpose, functions) the closed tables give an introducer's text, or None."""
    key = _normalize_heading(introduction)
    if kind == "ITEM_INTRODUCTION" and key in LEAD_IN_FUNCTIONS:
        return "explicit-lead-in", resolve_heading(introduction, model_id).purpose, LEAD_IN_FUNCTIONS[key]
    reading = resolve_heading(introduction, model_id)
    if key in FUNCTION_HEADINGS:
        return "explicit-function-heading", reading.purpose, FUNCTION_HEADINGS[key]
    if reading.standing == "EXPLICIT":
        return "explicit-heading", reading.purpose, PURPOSE_FUNCTIONS[reading.purpose]
    return None


# ---------------------------------------------------------------------------------------------------
# Inheritance and run priors
# ---------------------------------------------------------------------------------------------------


def _inherit(draft: _Draft, direct: dict[str, _Draft]) -> None:
    """An UNRESOLVED region takes the functions of its nearest enclosing section that is EXPLICIT on its own."""
    if draft.standing != UNRESOLVED:
        return
    for parent_id in reversed(draft.region.enclosing_sections):
        parent = direct.get(parent_id)
        if parent is not None and parent.standing == "EXPLICIT":
            draft.functions = parent.functions
            draft.standing = "SUPPORTED"
            draft.purpose = parent.purpose
            draft.inherited_from = parent_id
            draft.evidence.append(Evidence("inherited-context", parent.evidence[0].anchors, parent.functions))
            return


def _copy_prior(draft: _Draft, prior: _Draft, rule: str | None) -> None:
    """`draft` takes the whole hypothesis of `prior` (a run for its lists, a list for its lead-in item), and
    `rule` is the evidence that says so (none for a list in a run: the run's own evidence is its)."""
    draft.functions, draft.standing, draft.purpose = prior.functions, prior.standing, prior.purpose
    draft.inherited_from = prior.region.id
    draft.evidence = list(prior.evidence)
    if rule is not None:
        draft.evidence.append(Evidence(rule, draft.region.introducer, prior.functions))


# ---------------------------------------------------------------------------------------------------
# Local cue words
# ---------------------------------------------------------------------------------------------------


def _members(structure: CardStructure, region: Region) -> list[tuple[str, Anchor]]:
    """The member texts of a region, each with its anchor: list item bodies, table header and first-column
    cells, or the code fence. A section has no members."""
    if region.kind in _LIST_KINDS or region.kind == "ITEM_INTRODUCTION":
        return _list_members(structure, region)
    if region.kind == "TABLE":
        return _table_members(structure, region)
    if region.kind == "CODE":
        observation = structure.observations[region.extent[0]]
        return [(observation.text, observation.anchor())] if observation.text.strip() else []
    return []


def _list_members(structure: CardStructure, region: Region) -> list[tuple[str, Anchor]]:
    """The first block of each item of the region's groups. For a lead-in item, the text after the lead-in."""
    by_id = {group.id: group for group in structure.groups}
    found: list[tuple[str, Anchor]] = []
    for group_id in region.groups:
        for item in by_id[group_id].items:
            if region.kind == "ITEM_INTRODUCTION" and not region.extent[0] <= item.block < region.extent[1]:
                continue
            text = structure.observations[item.block].text
            start = 0
            if region.kind == "ITEM_INTRODUCTION":
                start = region.introducer[0].span[1]
            body = text[start:].strip()
            if body:
                low = start + len(text[start:]) - len(text[start:].lstrip())
                found.append((body, Anchor(item.block, (low, low + len(body)))))
    return found


def _table_members(structure: CardStructure, region: Region) -> list[tuple[str, Anchor]]:
    """The header cells and the first-column cells of the region's table, each anchored in the block's text."""
    table = next(group.table for group in structure.groups if group.id == region.groups[0])
    if table is None:
        return []
    base = structure.observations[table.block].content[0]
    found: list[tuple[str, Anchor]] = []
    for row in table.rows:
        for cell in row.cells:
            if (cell.header or cell.column == 0) and cell.text.strip():
                found.append((cell.text, Anchor(table.block, (cell.span[0] - base, cell.span[1] - base))))
    return found


def _cued(text: str) -> tuple[str, ...]:
    """The functions whose cue words occur in `text`, in `FUNCTIONS` order."""
    folded = text.casefold()
    return _ordered({function for function, pattern in _CUES if pattern.search(folded)})


def _apply_cues(structure: CardStructure, draft: _Draft) -> None:
    """Record the region's member cues as evidence, and narrow a non-EXPLICIT hypothesis to the one function
    its members cue.

    Each cued function is recorded as "member-context" evidence with its relation to the hypothesis as it
    stood. A hypothesis that is SUPPORTED or UNRESOLVED narrows to the single function cued across all its
    members when that function is among its candidates and is cued in at least two distinct blocks (one,
    when the region has one member block); the result is SUPPORTED. An EXPLICIT hypothesis never narrows.
    """
    members = _members(structure, draft.region)
    cues: dict[str, list[Anchor]] = {}
    for text, anchor in members:
        for function in _cued(text):
            cues.setdefault(function, []).append(anchor)
    possible = draft.functions
    for function in FUNCTIONS:
        if function in cues:
            relation = (
                "agreement"
                if possible == (function,)
                else "disagreement"
                if len(possible) == 1
                else "compatible-candidate"
                if function in possible
                else "outside-candidate"
            )
            draft.evidence.append(Evidence("member-context", _unique(cues[function]), (function,), relation))
    needed = min(2, len({anchor.block for _, anchor in members}))
    if draft.standing == "EXPLICIT" or len(cues) != 1:
        return
    ((function, anchors),) = cues.items()
    if function in possible and len({anchor.block for anchor in anchors}) >= needed:
        draft.functions, draft.standing = (function,), "SUPPORTED"
        draft.evidence.append(Evidence("cooperating-member-scope", _unique(anchors), (function,)))


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


def read_topology_anchors(structure: CardStructure, model_id: str | None = None) -> tuple[AnchorHypothesis, ...]:
    """The bounded function hypothesis of every region of `structure`, in the order of `structure.regions`.

    `model_id` (for example "org/name"), when given, lets "About <name>" be read as DESCRIPTION. The reading
    is deterministic and total; it reads no meaning beyond the closed tables of this module.

    Order of work: each region's own introducer (direct); inheritance from the nearest explicit enclosing
    section for every section, list, run, table and code region still UNRESOLVED; list runs, then the other
    lists, tables and code, take their member cues (a list in a run takes its run's hypothesis); last, a
    lead-in item that its own lead-in does not make EXPLICIT takes its list's hypothesis, then its own cues.
    """
    regions = structure.regions
    drafts = {region.id: _direct(structure, region, model_id) for region in regions}
    for region in regions:
        if region.kind in _INHERITING_KINDS:
            _inherit(drafts[region.id], drafts)
    run_ids = [region.id for region in regions if region.kind == "LIST_RUN"]
    for ident in run_ids:
        _apply_cues(structure, drafts[ident])
    in_run = _lists_in_runs(regions)
    for region in regions:
        if region.kind in {"LIST", "TABLE", "CODE"}:
            if region.id in in_run:
                _copy_prior(drafts[region.id], drafts[in_run[region.id]], None)
            else:
                _apply_cues(structure, drafts[region.id])
    for region in regions:
        if region.kind == "ITEM_INTRODUCTION":
            _finish_lead_in_item(structure, region, drafts, regions)
    return tuple(drafts[region.id].freeze() for region in regions)


def _lists_in_runs(regions: tuple[Region, ...]) -> dict[str, str]:
    """For each LIST region that is one of a run's lists, the id of that run's region."""
    runs = [region for region in regions if region.kind == "LIST_RUN"]
    return {
        region.id: run.id
        for region in regions
        if region.kind == "LIST"
        for run in runs
        if set(region.groups) & set(run.groups)
    }


def _finish_lead_in_item(
    structure: CardStructure, region: Region, drafts: dict[str, _Draft], regions: tuple[Region, ...]
) -> None:
    """A lead-in item that is not EXPLICIT by its own lead-in takes its list's hypothesis, then reads its cues."""
    draft = drafts[region.id]
    if draft.standing != "EXPLICIT":
        parent = next(
            (found for found in regions if found.kind == "LIST" and set(region.groups) & set(found.groups)),
            None,
        )
        if parent is not None:
            _copy_prior(draft, drafts[parent.id], "item-introduction")
    _apply_cues(structure, draft)
