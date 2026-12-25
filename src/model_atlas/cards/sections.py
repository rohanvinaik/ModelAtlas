"""Sections: the authored card section table, its purpose lookup, and its admission veto.

`section_purpose(heading)` gives the purpose of a card heading, one of `PURPOSES`. The map is the
authored table in `docs/card-reader-port.md` §2 (card-confirmed 2026-12-25), not mined: `SECTION_TABLE`
is an exact map from a normalized heading, `_FAMILIES` is a short ordered list of substring rules
applied only after an exact miss, and any other heading is "UNKNOWN". An UNKNOWN heading is kept
UNRESOLVED by the caller; this module never guesses a purpose.

`section_admission(fact_type, purpose)` is the veto: whether a fact read under a section is admitted
as a position, recorded as held content (the author's claim, R11 in `docs/rulings.md`), or censored.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib.
"""

from __future__ import annotations

import re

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
