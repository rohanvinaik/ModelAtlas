"""Claims: the closed facet vocabulary, the pure decisions, and the prose reader of capability claims.

`classify_filler` names what a construction's filler phrase is: a facet and its bank, junk, or a hole.
`facet_polarity` reads whether a matched facet synonym is negated. Both are pure: no I/O, no DB access,
no side effects, and each returns a named string code.

`read_claims` runs the bounded constructions over a card body. A facet filler becomes a KNOWN, RESOLVED
`Statement` scoped this_model. A non-facet filler becomes a `ClaimHole`, the worklist of unmodelled
fillers, unless it is junk or its construction is fit-only (`is_X`), which emits nothing.

The vocabulary, its matching rule (letter-bounded, longest synonym first, facet declaration order breaks
ties), the junk filter and the negation rule are the ones recorded in `docs/card-reader-port.md`, under
"prose capability facet vocabulary". This module performs no I/O and imports only the stdlib, `standing`,
`contract` and `cards.statement`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .statement import Literal, Rule, Statement

_FACETS: dict[str, tuple[str, tuple[str, ...]]] = {
    "multilingual": (
        "CAPABILITY",
        ("multilingual", "multi-lingual", "cross-lingual", "bilingual", "multilanguage", "languages", "language"),
    ),
    "code": ("CAPABILITY", ("code", "coding", "programming", "code-generation", "code generation")),
    "reasoning": ("CAPABILITY", ("reasoning", "chain-of-thought", "chain of thought", "cot")),
    "vision": ("CAPABILITY", ("vision", "visual", "image", "multimodal", "multi-modal", "vlm", "video")),
    "audio": ("CAPABILITY", ("audio", "speech", "asr", "tts", "text-to-speech", "voice")),
    "embedding": ("CAPABILITY", ("embedding", "embeddings", "retrieval", "reranking", "sentence")),
    "chat": (
        "CAPABILITY",
        (
            "chat",
            "dialogue",
            "conversation",
            "conversational",
            "instruct",
            "instruction",
            "instruction-following",
            "instruction-tuned",
            "assistant",
        ),
    ),
    "agentic": (
        "CAPABILITY",
        ("agentic", "agent", "tool-use", "tool use", "function-calling", "function calling", "tool calling"),
    ),
    "long-context": (
        "CAPABILITY",
        ("long-context", "long context", "context length", "extended context", "128k", "32k"),
    ),
    "math": ("CAPABILITY", ("math", "mathematics", "mathematical", "arithmetic", "gsm8k")),
    "on-device": (
        "COMPATIBILITY",
        ("on-device", "edge", "mobile", "arm", "cpu", "gpu", "apple", "qualcomm", "snapdragon", "local", "metal"),
    ),
    "quantized": ("COMPATIBILITY", ("quantized", "quantization", "gguf", "gptq", "awq", "quant")),
    "medical": ("DOMAIN", ("medical", "clinical", "biomedical", "healthcare", "radiology")),
    "legal": ("DOMAIN", ("legal", "law")),
    "finance": ("DOMAIN", ("finance", "financial", "fintech")),
    "science": ("DOMAIN", ("scientific", "chemistry", "biology", "physics", "science")),
}

_SYNONYMS: tuple[tuple[str, str], ...] = tuple(
    sorted(
        ((synonym, facet) for facet, (_, synonyms) in _FACETS.items() for synonym in synonyms),
        key=lambda pair: -len(pair[0]),
    )
)
"""Every (synonym, facet) pair, longest synonym first. The sort is stable, so equal lengths keep facet
declaration order, which is the tie rule."""

_SYNONYM_PATTERNS: tuple[tuple[re.Pattern[str], str, str], ...] = tuple(
    (re.compile(r"(?<![a-z])" + re.escape(synonym) + r"(?![a-z])"), synonym, facet)
    for synonym, facet in _SYNONYMS
)
"""Each synonym as a letter-bounded pattern, in the same longest-first order, with its facet."""

_JUNK: frozenset[str] = frozenset(
    {
        # determiners
        "a", "an", "the", "this", "that", "these", "those", "both", "all", "many", "various", "some",
        "any", "each", "our", "their", "its", "your", "my", "his", "her",
        # prepositions and particles
        "for", "to", "on", "in", "of", "with", "from", "up", "at", "by", "as", "into", "over",
        # pronouns
        "it", "they", "we", "you",
        # copula and auxiliaries
        "be", "is", "are", "was", "were", "being", "been",
        # light and purpose verbs
        "use", "using", "used", "deliver", "delivering", "provide", "providing", "handle", "handling",
        "generate", "generating", "run", "running", "work", "working", "make", "making", "enable",
        "enabling", "allow", "allowing", "help", "helping", "improve", "improving", "enhance", "enhancing",
        "achieve", "perform", "performing", "create", "creating", "build", "building", "offer", "offering",
    }
)
"""The head tokens that make a filler junk. The word lists are the brief's; the recorded doc names the
five categories and gives no words."""

_DISCLAIMER_FRAMES: tuple[str, ...] = (
    "research purpose",
    "educational purpose",
    "illustrative",
    "factual information",
    "be factual",
    "be used",
    "demonstration",
    "non-commercial",
)
"""Substrings that make a filler junk wherever they occur in it."""

_NOT_BEFORE: re.Pattern[str] = re.compile(r"(?<![a-z])not\s+\Z")
_PREFIX_BEFORE: re.Pattern[str] = re.compile(r"(?<![a-z])(?:non|un)-\Z")


def _match(lowered: str) -> tuple[str, str] | None:
    """The (facet, synonym) of the first synonym, longest first, that occurs letter-bounded in `lowered`."""
    for pattern, synonym, facet in _SYNONYM_PATTERNS:
        if pattern.search(lowered) is not None:
            return facet, synonym
    return None


def _non_facet_code(filler: str) -> str:
    """"junk" when the filler holds a disclaimer frame or has a junk head token, else "hole"."""
    lowered = filler.lower()
    if any(frame in lowered for frame in _DISCLAIMER_FRAMES):
        return "junk"
    words = lowered.split()
    if words and words[0] in _JUNK:
        return "junk"
    return "hole"


def classify_filler(filler: str) -> str:
    """The code of a filler phrase: "<facet>|<bank>", "junk", or "hole".

    A facet synonym that occurs letter-bounded in the lowercased filler decides first, and the longest
    synonym is tried first. Without one, a disclaimer frame or a junk head token makes the filler "junk",
    and anything else is a "hole".
    """
    matched = _match(filler.lower())
    if matched is not None:
        facet = matched[0]
        return f"{facet}|{_FACETS[facet][0]}"
    return _non_facet_code(filler)


def _negated_before(head: str) -> bool:
    """True when `head` ends in the word `not` and whitespace, or in a `non-`/`un-` prefix at a word start."""
    return _NOT_BEFORE.search(head) is not None or _PREFIX_BEFORE.search(head) is not None


def facet_polarity(filler: str, synonym: str) -> str:
    """"negative" when the synonym's first letter-bounded occurrence in the lowercased filler is negated.

    Negated means the word `not` directly before it, separated by whitespace, or a `non-`/`un-` prefix
    attached to it at a word start. Otherwise "positive". A synonym that does not occur is not negated.
    """
    lowered = filler.lower()
    found = re.search(r"(?<![a-z])" + re.escape(synonym.lower()) + r"(?![a-z])", lowered)
    if found is None:
        return "positive"
    return "negative" if _negated_before(lowered[: found.start()]) else "positive"


@dataclass(frozen=True)
class ClaimHole:
    """A capability-shaped filler the vocabulary does not model: one entry of the worklist of holes."""

    construction: str
    filler: str
    span: tuple[int, int]


_BANK_PREDICATE: dict[str, str] = {
    "CAPABILITY": "capability",
    "COMPATIBILITY": "compatibility_feature",
    "DOMAIN": "domain",
}
"""The claim predicate that each bank's prose facet claims carry."""

CONSTRUCTIONS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("is_a_X_model", re.compile(r"\bis an?\s+([a-z0-9][a-z0-9\-, ]{2,38}?)\s+model\b", re.I)),
    ("supports_X", re.compile(r"\bsupports?\s+([a-z0-9][a-z0-9\- ]{2,30})", re.I)),
    ("for_X", re.compile(r"\b(?:designed|optimized|optimised|built|trained|fine[- ]?tuned|tuned|tailored|suited|intended)\s+(?:for|to)\s+([a-z0-9][a-z0-9\- ]{2,30})", re.I)),
    ("capable_of_X", re.compile(r"\bcapable of\s+([a-z0-9][a-z0-9\- ]{2,30})", re.I)),
    ("excels_at_X", re.compile(r"\bexcels?\s+(?:at|in)\s+([a-z0-9][a-z0-9\- ]{2,30})", re.I)),
    ("specialized_X", re.compile(r"\bspeciali[sz]ed\s+(?:in|for)\s+([a-z0-9][a-z0-9\- ]{2,30})", re.I)),
    ("is_X", re.compile(r"\b(?:is|are|was|were)\s+((?:not\s+)?[a-z][a-z0-9\-]*)\b", re.I)),
)
"""The bounded constructions, tried in this order. `is_X` is the last and the weakest."""

_FIT_ONLY: frozenset[str] = frozenset({"is_X"})
"""Constructions whose non-facet fillers emit nothing, not even a hole: too broad for the worklist."""


def read_claims(text: str, source_id: str = "", offset: int = 0) -> tuple[list[Statement], list[ClaimHole]]:
    """The statements and holes of a body text, from the constructions in order.

    Each match's filler is classified. A facet filler becomes a KNOWN, RESOLVED statement scoped this_model,
    whose Literal carries the facet, its bank's claim predicate, and the polarity of the matched synonym.
    A non-facet filler becomes a ClaimHole unless it is junk; a fit-only construction emits nothing for a
    non-facet filler. Spans are absolute: `offset` is added to each position. A statement's id counts the
    statements emitted before it, not the matches.
    """
    statements: list[Statement] = []
    holes: list[ClaimHole] = []
    for name, pattern in CONSTRUCTIONS:
        for m in pattern.finditer(text):
            start = offset + m.start(1)
            end = offset + m.end(1)
            filler = m.group(1).strip()
            matched = _match(filler.lower())
            if matched is None:
                if name not in _FIT_ONLY and _non_facet_code(filler) == "hole":
                    holes.append(ClaimHole(name, filler, (start, end)))
                continue
            facet, synonym = matched
            ref = f"#body[{start}:{end}]"
            statements.append(
                Statement(
                    id=f"claim:{source_id}:{len(statements)}",
                    source_ref=ref,
                    body=Literal(
                        subject="this_model",
                        predicate=_BANK_PREDICATE[_FACETS[facet][0]],
                        value=facet,
                        polarity=facet_polarity(filler, synonym),
                    ),
                    rule=Rule("prose_claim", "1"),
                    span=(start, end),
                    standing=Standing(
                        Status.KNOWN,
                        Resolution.RESOLVED,
                        warrant=(
                            Provenance(
                                source_type=EvidenceType.MODEL_CARD,
                                source_ref=ref,
                                extractor="prose_claim",
                            ),
                        ),
                    ),
                    scope="this_model",
                )
            )
    return statements, holes
