r"""Governed: the compositional relations among a card's claims, and the governing predicates (F4).

`read_compositional(context, *, roster, observations)` is the card's analog of the Story Engine's governed /
compositional relation readers (`governed_relationships`, `source_composition`, `contextual_relations`). It reads
ONLY within the one contextual object it is given (a `units.Context`), binds every statement's subject through
`binding.bind_subject` (the disclosed model is never assumed), and returns the read as the card analog of
`empty_read()`:

    {"statements": [Statement, ...], "relations": [Relation, ...], "residuals": [Residual, ...]}

Statements carry the independent dimensions (polarity, modality, attribution, condition); a statement's operand is
the source's literal text, left open. Whatever the reader cannot settle is a typed `Residual`, never a guess. The
reading is deterministic, pure and bank-free: it holds no facet or anchor vocabulary.

Two vocabularies are read (topology §5). The artifact verbs here are only the closed table `_PREDICATES` below,
which is the governing-predicate table; the artifact-relation readers proper (F3a-f) are separate. This module reads
how claims bear on one another:

- GROUP: a list sets its items beside each other; operands are the context (role "group") and each member.
- CONJUNCTION / ALTERNATIVE: one claim over several operands ("text, images and audio"; "A or B") is one statement
  per operand, related by the coordinator the source used. "and" and "or" mixed at one level is not settled: the
  operand stays verbatim and an UNRESOLVED_GROUP residual is kept.
- CONDITION: "only when the separate projector is loaded", "(requires the projector)", a leading "If ...,": the
  literal text is the statement's `condition`, and a CONDITION relation names the claim it governs. A condition
  governs the one claim it sits in, or the CONJUNCTION / ALTERNATIVE over a group of claims when it follows the group.
- PURPOSE ("in order to ..."), ELABORATION ("namely", "specifically", "i.e."), EXAMPLE ("such as", "e.g.",
  "including", or a list under an exemplifying lead-in), REFERENCE ("see ...", "as described in ...", a link),
  DEFINITION ("X is defined as Y", "X stands for Y", "X (short for Y)").
- CONTRAST: "Unlike the base model, this version ...", "..., whereas ...", "X, but not Y" link two claims or a claim
  and the artifact it is set against.
- COMPARISON: "X outperforms Y on MMLU", "X scores 85 on MMLU, higher than Y", "Compared to Y, X scores ..." relate
  a subject, a comparand and the measurement they are compared on. The measurement is held content: no statement is
  made of it here (F3e reads reported behavior).
- ATTRIBUTION: "According to the authors, ...", "X reports that ...": who holds the claim, kept as the statement's
  `attribution` and as an ATTRIBUTION relation.

Relations between relations. Each of these wraps the claim or relation built so far, innermost first: a CONDITION
over the claim; PURPOSE; ELABORATION, EXAMPLE and REFERENCE; then, from the leading adjuncts, a CONTRAST and an
ATTRIBUTION. A relation operand is therefore a STATEMENT or a RELATION: "Unlike the base model, this quantized
version supports vision only when the separate projector is loaded" is a CONTRAST whose first operand is the CONDITION
over `supports(vision)`, and whose second is the base model. A TERM operand that was bound to a participant carries
the participant's id in `ref`; one the card never established carries only its literal text.

Governing predicates (the port of `read_governed_relationships` / `read_governed_member`). A heading, a lead-in or
the sentence that introduces a list can govern the members under it: `governor_of(text)` reads a closed table of
frames ("Supported inputs", "Unsupported inputs", "Requirements", "Out-of-scope use", "The model supports the
following:", "Requires:", "Not supported:" ...) into a predicate, a polarity and a modality. Each member that is a
complement (a fragment that is not itself an assertion) is read through the frame: the heading supplies the
predicate and the list supplies the extent and the operands. A member that is an independent assertion is read as
its own clause. A heading sets communicative function, not logical polarity: "Limitations", "Uses & limitations" and
every heading not in the table govern nothing, so a statement under them keeps its own grammatical polarity. The
frame carries the polarity only where its words do ("Unsupported", "Not supported", "Out-of-scope").

Subject binding. A frame or a verb-led fragment with no subject of its own speaks of the section's artifact:
`bind_subject("this model", roster, frame)`, so a copied original description stays on its own artifact. A named
subject is bound by `bind_subject` too; one that cannot be settled gives no statement, only a residual
(UNRESOLVED_REFERENCE with the candidates, or UNRESOLVED_SUBJECT). A second-person subject ("you must ...") is a
usage instruction and names no artifact: it is left to the operating-conditions reader and read here as nothing.
Nothing is inherited along a derivation.

`read_compositional(context, *, roster, observations, readings=None, frame=None)`. `observations` is
`CardStructure.observations`. `readings` (the `ContextReading` that made `context`) gives the exact units the context
governs and lets a lead-in item find its list's introducer; without it the reader falls back to the blocks inside
`context.extent`, which is exact for a section, a list and a single item. `frame` is `binding.frame_of(...)`.

The ids are stable: a statement is `stmt:<start>:<end>:<predicate>.<n>`, a relation `rel:<KIND>:<start>:<end>.<n>`,
a residual `res:<reason>:<start>:<end>.<n>`, with the card offsets of the text they rest on.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `contract`, `standing` and
the card modules `binding`, `observations`, `participants`, `relations`, `statement` and `units`.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject
from .observations import Observation
from .participants import Roster
from .relations import Operand, Relation, Residual, relation_status
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .units import Context, ContextReading, sentence_cuts

FAMILY = "governed"
"""The reading family a residual names."""

_MASK = "\x00"
_TRAIL = " \t\n.,;:!"
_LEAD = " \t\n:,;"

# ---------------------------------------------------------------------------------------------------
# The governing-predicate table (closed)
# ---------------------------------------------------------------------------------------------------

# (predicate, verb phrase read after the auxiliaries, the modality the phrase forces or "", needs a necessary modal).
_PREDICATES: tuple[tuple[str, str, str, bool], ...] = (
    ("supports", r"capable\s+of", "", False),
    ("supports", r"(?:support|handle|accept)s?", "", False),
    ("requires", r"(?:require|need)s?", "", False),
    ("requires", r"depends?\s+on", "", False),
    ("requires", r"(?:use|load|install|have)", "necessary", True),
    ("runs_with", r"(?:run|work)s?\s+(?:with|on|using|under)", "", False),
    ("runs_with", r"compatible\s+(?:with|on)", "", False),
    ("intended_for", r"recommended\s+for", "recommended", False),
    (
        "intended_for",
        r"(?:intended|designed|meant|built|optimi[sz]ed|suited|suitable)\s+for",
        "",
        False,
    ),
    ("intended_for", r"used\s+for", "", False),
    ("trained_on", r"(?:pre-?trained|fine-?tuned|trained)\s+(?:on|with)", "", False),
    ("trained_by", r"trained\s+by", "", False),
    (
        "developed_by",
        r"(?:developed|created|built|released|maintained|published|authored)\s+by",
        "",
        False,
    ),
    ("limited_by", r"limited\s+(?:by|to)", "", False),
    (
        "evaluated_on",
        r"(?:evaluated|tested|benchmarked)\s+(?:on|against|with)",
        "",
        False,
    ),
    ("cites", r"cites?", "", False),
)

_NEGATIVE_TOKENS = frozenset(
    {
        "not",
        "never",
        "cannot",
        "can't",
        "doesn't",
        "don't",
        "isn't",
        "aren't",
        "won't",
        "shouldn't",
        "mustn't",
        "didn't",
        "wasn't",
        "weren't",
        "hasn't",
        "haven't",
        "couldn't",
        "wouldn't",
        "no longer",
    }
)
_PRE_ATOM = (
    r"(?:cannot|can['’]t|won['’]t|(?:needs?|has|have)\s+to|(?:plans?|planned|expected|scheduled|going)\s+to|"
    r"(?:does|do|did|is|are|was|were|has|have|had|will|would|shall|should|must|may|might|can|could)(?:n['’]t)?|"
    r"not|never|no\s+longer|also|currently|natively|officially|still|just|now|already|only|originally|initially|previously|recently|be|been|being)"
)
_PRE = rf"(?:{_PRE_ATOM}\s+)*"
_VERBS = "|".join(f"(?P<p{i}>{verb})" for i, (_, verb, _, _) in enumerate(_PREDICATES))
_CLAUSE = re.compile(
    rf"(?<![\w'’-])(?P<pre>{_PRE})(?P<verb>{_VERBS})(?![\w'’-])", re.IGNORECASE
)

_THIS_ARTIFACT = re.compile(
    r"(?:this|our|the\s+present)\s+(?:[\w-]+\s+){0,2}"
    r"(?:model|version|variant|build|release|checkpoint|repo|repository|quant|quantization|quantisation|merge"
    r"|adapter|fine-?tune|conversion|copy|upload)",
    re.IGNORECASE,
)
_DISCOURSE = re.compile(
    r"(?:however|also|additionally|moreover|note\s+that|and|but|so|then|currently),?\s+",
    re.IGNORECASE,
)
_PRONOUN_LED = re.compile(
    r"(?:it|they|we|you|this|these|those|our|your)\s+[a-z]", re.IGNORECASE
)
_SUBORDINATORS = frozenset(
    {
        "as",
        "because",
        "since",
        "which",
        "that",
        "who",
        "if",
        "although",
        "though",
        "unless",
        "whereas",
        "while",
        "so",
    }
)
_SECOND_PERSON = frozenset({"you", "we", "i", "your", "our", "us"})
_MAX_SUBJECT_WORDS = 5

# Heading / lead-in frames. key -> (predicate, polarity, modality).
_FRAMES: dict[str, tuple[str, str, str]] = {}


def _frames(
    keys: tuple[str, ...],
    predicate: str,
    polarity: str = "positive",
    modality: str = ASSERTED,
) -> None:
    for key in keys:
        _FRAMES[key] = (predicate, polarity, modality)


_frames(
    (
        "supported inputs",
        "supported input types",
        "supported input",
        "supported input modalities",
        "supported modalities",
        "supported tasks",
        "supported languages",
        "supported formats",
        "supported features",
        "supported file types",
        "capabilities",
        "key capabilities",
        "supports",
        "supported",
    ),
    "supports",
)
_frames(
    (
        "unsupported inputs",
        "unsupported input types",
        "unsupported modalities",
        "unsupported tasks",
        "unsupported languages",
        "unsupported formats",
        "unsupported features",
        "unsupported capabilities",
        "unsupported",
        "not supported",
        "does not support",
        "doesn't support",
        "not supported inputs",
    ),
    "supports",
    "negative",
)
_frames(
    (
        "planned features",
        "planned support",
        "planned",
        "roadmap",
        "coming soon",
        "upcoming features",
        "upcoming support",
    ),
    "supports",
    "positive",
    "planned",
)
_frames(
    (
        "requirements",
        "system requirements",
        "hardware requirements",
        "software requirements",
        "minimum requirements",
        "prerequisites",
        "dependencies",
        "requires",
        "required",
        "required dependencies",
    ),
    "requires",
)
_frames(
    ("recommended requirements", "recommended system requirements"),
    "requires",
    "positive",
    "recommended",
)
_frames(
    (
        "compatibility",
        "compatible with",
        "compatible runtimes",
        "works with",
        "runs with",
        "supported runtimes",
        "supported hardware",
        "supported frameworks",
        "supported platforms",
        "supported devices",
        "supported backends",
        "supported libraries",
    ),
    "runs_with",
)
_frames(("recommended hardware",), "runs_with", "positive", "recommended")
_frames(
    (
        "intended use",
        "intended uses",
        "intended use cases",
        "use cases",
        "direct use",
        "downstream use",
        "recommended uses",
        "primary use cases",
        "target use cases",
        "intended for",
        "uses",
    ),
    "intended_for",
)
_frames(
    (
        "out-of-scope use",
        "out-of-scope uses",
        "out of scope",
        "out-of-scope",
        "not intended for",
        "unintended uses",
        "prohibited uses",
        "prohibited use",
        "not recommended for",
    ),
    "intended_for",
    "negative",
)
_FRAME_MARKUP = str.maketrans("", "", "`*_#>")
_FRAME_OBJECT = re.compile(
    r"(?:the\s+following\b.*|these\b.*|those\b.*|(?:include|including|such\s+as)\b.*|)",
    re.IGNORECASE,
)
_EXEMPLIFYING = re.compile(
    r"\b(?:such\s+as|for\s+example|for\s+instance|e\.g\.?|including|include|includes)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Governor:
    """A governing predicate: what a heading, lead-in or introducing sentence says of the members under it.

    `predicate` is an artifact verb of the table, `polarity` and `modality` as the frame's own words give them,
    `example` is true when the members are examples ("including:", "such as:"), `subject` is the literal subject the
    frame names ("The base model") or "" when it names none, and `text` is the governing text, normalized.
    """

    predicate: str
    polarity: str
    modality: str
    example: bool
    subject: str
    text: str


def _frame_key(text: str) -> str:
    return " ".join(
        text.translate(_FRAME_MARKUP).strip().lower().rstrip(":-–—. ").split()
    )


def governor_of(text: str) -> Governor | None:
    """The governing predicate that `text` (a heading, a lead-in or a list-introducing sentence) sets, or None.

    A closed heading or lead-in is read from `_FRAMES`. Otherwise `text` must be a sentence that ends in a colon (or
    a bare verb phrase) whose verb is in the predicate table and whose object is open: nothing, "the following ...",
    "these", "including". A sentence with a named object ("The model supports vision:") sets no frame.
    """
    key = _frame_key(text)
    hit = _FRAMES.get(key)
    if hit is not None:
        return Governor(hit[0], hit[1], hit[2], False, "", key)
    stripped = text.strip()
    if not stripped.endswith(":"):
        return None
    body = stripped[:-1].strip()
    if not body:
        return None
    masked = _mask(body)
    found = _find_clause(masked, body, 0, len(body))
    if found is None:
        return None
    rest = body[found.verb_end :].strip()
    if _FRAME_OBJECT.fullmatch(rest) is None:
        return None
    subject = body[found.subject[0] : found.subject[1]].strip()
    return Governor(
        found.predicate,
        found.polarity,
        found.modality,
        bool(_EXEMPLIFYING.search(rest)),
        subject,
        _frame_key(body),
    )


# ---------------------------------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------------------------------


def _mask(text: str) -> str:
    """`text` with every balanced parenthesis, bracket and quote span (delimiters included) blanked by NUL.

    The mask has the length of `text`, so every offset in one indexes the other. The cues below are searched in the
    mask, so a cue inside parentheses or quotation marks is never read as the sentence's own.
    """
    out = list(text)
    stack: list[int] = []
    pairs: list[tuple[int, int]] = []
    quote: int | None = None
    closers = {")": "(", "]": "[", "}": "{"}
    for index, char in enumerate(text):
        if char in "([{":
            stack.append(index)
        elif char in closers:
            for position in range(len(stack) - 1, -1, -1):
                if text[stack[position]] == closers[char]:
                    pairs.append((stack[position], index))
                    del stack[position:]
                    break
        elif char == '"':
            if quote is None:
                quote = index
            else:
                pairs.append((quote, index))
                quote = None
    # Only the outermost pairs matter: blanking an inner pair inside an outer one changes nothing.
    for start, end in pairs:
        for position in range(start, end + 1):
            out[position] = _MASK
    return "".join(out)


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    """The range inside `[start, end)` without edge whitespace, a leading `:,;` or trailing `.,;:!`."""
    while start < end and text[start] in _LEAD:
        start += 1
    while end > start and text[end - 1] in _TRAIL:
        end -= 1
    return start, end


def _words(text: str) -> int:
    return len(text.split())


@dataclass(frozen=True)
class _Split:
    parts: tuple[tuple[int, int], ...]
    kind: str  # "" (one part), CONJUNCTION or ALTERNATIVE
    ambiguous: bool


_SEPARATOR = re.compile(
    r",\s+(?:and|or)\s+|\s+and/or\s+|;\s*|,\s+|\s+(?:and|or)\s+", re.IGNORECASE
)
_CONTINUATIONS = frozenset(
    {
        "later", "newer", "higher", "above", "below", "more", "less", "earlier", "lower", "greater", "older", "up",
        "beyond", "so", "but", "then", "because", "which", "while", "with", "without", "where", "that", "if", "when",
    }
)  # fmt: skip
_DANGLING = frozenset(
    {
        "in",
        "of",
        "on",
        "for",
        "to",
        "with",
        "by",
        "at",
        "from",
        "the",
        "a",
        "an",
        "its",
        "their",
    }
)
"""A part that ends on one of these has lost its complement to the next part, so the coordinator is not its own."""
_MAX_PART_WORDS = 4


def _split(masked: str, text: str, start: int, end: int) -> _Split:
    """Split `[start, end)` at its top-level coordinators, commas and semicolons.

    The coordinator the source used names the relation: "and" or commas alone CONJUNCTION, "or" ALTERNATIVE. "and"
    with "or" at one level is ambiguous and is not split. No split is made when a part would be empty, would continue
    the previous part ("Python 3.10 or later"), or is longer than a noun phrase.
    """
    whole = _trim(text, start, end)
    window = masked[whole[0] : whole[1]]
    cuts: list[tuple[int, int, str]] = []
    for match in _SEPARATOR.finditer(window):
        word = match.group(0).lower()
        cuts.append((whole[0] + match.start(), whole[0] + match.end(), word))
    if not cuts:
        return _Split((whole,), "", False)
    has_and = any(
        re.search(r"\band\b", word) and "and/or" not in word for _, _, word in cuts
    )
    has_or = any(
        re.search(r"\bor\b", word) and "and/or" not in word for _, _, word in cuts
    )
    if any("and/or" in word for _, _, word in cuts) or (has_and and has_or):
        return _Split((whole,), "", True)
    bounds = [whole[0]]
    for cut_start, cut_end, _ in cuts:
        bounds.extend((cut_start, cut_end))
    bounds.append(whole[1])
    parts = [_trim(text, bounds[i], bounds[i + 1]) for i in range(0, len(bounds), 2)]
    for part_start, part_end in parts:
        first = text[part_start:part_end].split(None, 1)
        if (
            not first
            or first[0].lower() in _CONTINUATIONS
            or text[part_start:part_end].split()[-1].lower() in _DANGLING
            or _words(text[part_start:part_end]) > _MAX_PART_WORDS
        ):
            return _Split((whole,), "", False)
    return _Split(tuple(parts), "ALTERNATIVE" if has_or else "CONJUNCTION", False)


# ---------------------------------------------------------------------------------------------------
# The clause
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Found:
    """A clause: a subject range (possibly empty), the verb range and the dimensions its auxiliaries give."""

    subject: tuple[int, int]
    verb_start: int
    verb_end: int
    predicate: str
    polarity: str
    modality: str


def _dimensions(pre: str, forced: str) -> tuple[str, str]:
    """The polarity and modality that the auxiliaries and negations in `pre` give."""
    tokens = [
        " ".join(token.lower().replace("’", "'").split())
        for token in re.findall(_PRE_ATOM, pre, re.IGNORECASE)
    ]
    polarity = (
        "negative" if any(token in _NEGATIVE_TOKENS for token in tokens) else "positive"
    )
    modality = ASSERTED
    if any(
        token in {"must", "mustn't", "need to", "needs to", "has to", "have to"}
        for token in tokens
    ):
        modality = "necessary"
    elif any(token in {"should", "shouldn't"} for token in tokens):
        modality = "recommended"
    elif any(
        token in {"will", "shall", "won't"}
        or token.split()[0]
        in {"plan", "plans", "planned", "expected", "scheduled", "going"}
        for token in tokens
    ):
        modality = "planned"
    elif any(token in {"may", "might", "could", "would"} for token in tokens):
        modality = "possible"
    return polarity, forced or modality


def _find_clause(masked: str, text: str, lo: int, hi: int) -> _Found | None:
    """The first clause in `[lo, hi)`: the leftmost verb of the predicate table with a plausible subject before it."""
    for found in _CLAUSE.finditer(masked, lo, hi):
        index = next(
            i for i in range(len(_PREDICATES)) if found.group(f"p{i}") is not None
        )
        predicate, _, forced, needs_modal = _PREDICATES[index]
        polarity, modality = _dimensions(found.group("pre"), "")
        if needs_modal and modality != "necessary":
            continue
        modality = forced or modality
        subject = _subject_range(masked, text, lo, found.start())
        if subject is None:
            continue
        return _Found(
            subject,
            found.start("verb"),
            found.end("verb"),
            predicate,
            polarity,
            modality,
        )
    return None


def _subject_range(
    masked: str, text: str, lo: int, verb_start: int
) -> tuple[int, int] | None:
    """The subject range before a verb: after the last top-level comma, past discourse words; None if implausible."""
    start, end = _trim(text, lo, verb_start)
    comma = masked.rfind(",", start, end)
    if comma != -1:
        start, end = _trim(text, comma + 1, end)
    while True:
        lead = _DISCOURSE.match(text, start, end)
        if lead is None:
            break
        start = lead.end()
    words = text[start:end].split()
    if len(words) > _MAX_SUBJECT_WORDS or (
        words and words[0].lower() in _SUBORDINATORS
    ):
        return None
    return start, end


# ---------------------------------------------------------------------------------------------------
# Tails: what a clause's object may carry after it
# ---------------------------------------------------------------------------------------------------

_COMMA = r"(?:,\s*)?"
_TAIL_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CONDITION",
        re.compile(
            _COMMA
            + r"\b(?:only\s+(?:when|if|with|on|in|after|via|through|under|using)|whenever|when|if|unless|once"
            r"|provided(?:\s+that)?|as\s+long\s+as)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PURPOSE",
        re.compile(
            _COMMA
            + r"\b(?:in\s+order\s+to|so\s+as\s+to|so\s+that|for\s+the\s+purpose\s+of)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ELABORATION",
        re.compile(
            _COMMA
            + r"\b(?:namely|specifically|in\s+particular|more\s+precisely|that\s+is|i\.e\.?)(?=[\s,:]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "EXAMPLE",
        re.compile(
            _COMMA
            + r"\b(?:for\s+example|for\s+instance|e\.g\.?|such\s+as|including)(?=[\s,:]|$)",
            re.IGNORECASE,
        ),
    ),
    (
        "ATTRIBUTION",
        re.compile(
            _COMMA
            + r"\b(?:according\s+to|as\s+(?:reported|stated|claimed|measured|described|noted)\s+by)\s+",
            re.IGNORECASE,
        ),
    ),
    (
        "REFERENCE",
        re.compile(
            _COMMA
            + r"\b(?:see|refer\s+to|cf\.|as\s+(?:described|documented|detailed|explained|specified|outlined)\s+in"
            r"|(?:described|documented|detailed|explained)\s+in)\s+",
            re.IGNORECASE,
        ),
    ),
    (
        "CONTRAST_TERM",
        re.compile(
            _COMMA + r"\b(?:unlike|in\s+contrast\s+to|as\s+opposed\s+to)\s+",
            re.IGNORECASE,
        ),
    ),
    ("CONTRAST_CLAUSE", re.compile(_COMMA + r"\b(?:whereas|while)\s+", re.IGNORECASE)),
    ("CONTRAST_CLAUSE", re.compile(r",\s*but\s+|\s+but\s+", re.IGNORECASE)),
)
_PAREN_TAILS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CONDITION",
        re.compile(
            r"\s*\((?P<body>(?:requires?|needs?|only\s+(?:with|when|if|on|in)|when|if|unless)\b[^()]*)\)\s*\Z",
            re.IGNORECASE,
        ),
    ),
    (
        "REFERENCE",
        re.compile(
            r"\s*\((?P<body>(?:see|refer\s+to|cf\.?)\s[^()]*)\)\s*\Z", re.IGNORECASE
        ),
    ),
    (
        "EXAMPLE",
        re.compile(
            r"\s*\((?:e\.g\.?|for\s+example|for\s+instance|such\s+as|including)[,:]?\s*(?P<body>[^()]*)\)\s*\Z",
            re.IGNORECASE,
        ),
    ),
    (
        "ELABORATION",
        re.compile(
            r"\s*\((?:i\.e\.?|that\s+is|namely)[,:]?\s*(?P<body>[^()]*)\)\s*\Z",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class _Tail:
    kind: str
    cue: int  # where the cue word begins
    body: tuple[int, int]  # the text the cue introduces
    end: int


def _tails(
    masked: str, text: str, lo: int, hi: int, *, clause_ok: bool = True
) -> list[_Tail]:
    """The top-level tails in `[lo, hi)`, in order. A tail runs from its cue to the next cue or to `hi`."""
    cues: list[
        tuple[int, int, int, str]
    ] = []  # (comma-or-cue start, cue word start, body start, kind)
    for kind, pattern in _TAIL_CUES:
        for found in pattern.finditer(masked, lo, hi):
            word = found.start() + (
                len(found.group(0)) - len(found.group(0).lstrip(", \t"))
            )
            if kind == "CONTRAST_CLAUSE":
                parses = (
                    clause_ok
                    and _find_clause(masked, text, found.end(), hi) is not None
                )
                if not parses and not _elided_negation(masked, found.end(), hi):
                    continue
            cues.append((found.start(), word, found.end(), kind))
    cues.sort()
    kept: list[tuple[int, int, int, str]] = []
    for cue in cues:
        if kept and cue[0] < kept[-1][2]:
            continue  # a cue inside the previous cue's own words
        kept.append(cue)
    tails: list[_Tail] = []
    for position, (_, word, body, kind) in enumerate(kept):
        end = kept[position + 1][0] if position + 1 < len(kept) else hi
        tails.append(_Tail(kind, word, (body, end), end))
    return tails


def _elided_negation(masked: str, start: int, hi: int) -> bool:
    """Whether `[start, hi)` is "not X" / "never X": a coordinate clause that elides subject and verb."""
    return re.match(r"(?:not|never)\s+\S", masked[start:hi], re.IGNORECASE) is not None


def _paren_tail(
    masked: str, text: str, start: int, end: int
) -> tuple[str, int, tuple[int, int]] | None:
    """A parenthetical that closes `[start, end)`: its kind, where it opens and the text inside it."""
    window = text[start:end]
    for kind, pattern in _PAREN_TAILS:
        found = pattern.search(window)
        if (
            found is not None
            and masked[start + found.start() : start + found.end()].strip(_MASK + " ")
            == ""
        ):
            body = found.span("body")
            return (
                kind,
                start
                + found.start()
                + (len(found.group(0)) - len(found.group(0).lstrip())),
                (
                    start + body[0],
                    start + body[1],
                ),
            )
    return None


# ---------------------------------------------------------------------------------------------------
# Leading adjuncts and other whole-sentence shapes
# ---------------------------------------------------------------------------------------------------

_LEADING: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "CONDITION",
        re.compile(
            r"(?P<cue>if|when|whenever|once|unless|provided\s+that|as\s+long\s+as)\s+(?P<x>[^,]{1,120}?)\s*,\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "CONTRAST",
        re.compile(
            r"(?P<cue>unlike|in\s+contrast\s+to|as\s+opposed\s+to)\s+(?P<x>[^,]{1,80}?)\s*,\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "COMPARISON",
        re.compile(
            r"(?P<cue>compared\s+(?:to|with)|relative\s+to|versus|vs\.?)\s+(?P<x>[^,]{1,80}?)\s*,\s*",
            re.IGNORECASE,
        ),
    ),
    (
        "ATTRIBUTION",
        re.compile(
            r"(?P<cue>according\s+to|per)\s+(?P<x>[^,]{1,80}?)\s*,\s*", re.IGNORECASE
        ),
    ),
)
_REPORTING = re.compile(
    r"(?P<x>[^,]{1,60}?)\s+(?:report|reports|reported|state|states|stated|claim|claims|claimed|say|says|said|note|notes"
    r"|noted|find|finds|found|show|shows|showed|observe|observes)\s+that\s+",
    re.IGNORECASE,
)
_DEFINITION = re.compile(
    r"(?P<t>[^,]{1,60}?)\s+(?:(?:is|are)\s+defined\s+as|refers?\s+to|stands?\s+for|denotes)\s+(?P<d>.+)",
    re.IGNORECASE,
)
_MEANS = re.compile(
    r"(?P<t>[\w][\w./+-]*(?:\s+[\w./+-]+){0,2}?)\s+means\s+(?P<d>.+)", re.IGNORECASE
)
_PAREN_DEFINITION = re.compile(
    r"(?P<t>[\w][\w./+-]*)\s*\((?:short\s+for|stands\s+for|aka|a\.k\.a\.|also\s+called|meaning)[,:]?\s*(?P<d>[^()]+)\)",
    re.IGNORECASE,
)
_NOT_A_TERM = frozenset(
    {
        "this",
        "it",
        "that",
        "these",
        "those",
        "which",
        "what",
        "he",
        "she",
        "they",
        "we",
        "you",
        "i",
    }
)
_COMPARE = re.compile(
    r"(?<![\w'’-])(?P<cmp>outperforms?|outperformed|beats?|exceeds?|surpass(?:es)?|rivals?"
    r"|(?:is|are)\s+(?:better|worse|faster|slower|larger|smaller|bigger|higher|lower|cheaper|more\s+\w+|less\s+\w+)\s+than"
    r"|(?:is|are)\s+(?:comparable\s+to|on\s+par\s+with|similar\s+to|equal\s+to)"
    r"|compares?\s+(?:favou?rably\s+)?(?:to|with|against))\s+",
    re.IGNORECASE,
)
_MEASURE_SPLIT = re.compile(r"\s+(?:on|in|at|across)\s+|\s+(?=by\s+\d)", re.IGNORECASE)
_MEASURE_CLAUSE = re.compile(
    r"(?P<verb>scores?|achieves?|reaches|gets|obtains|attains)\s+(?P<measure>\d[\d.,]*\s*%?(?:\s*points?)?\s+(?:on|in|at)\s+[^,;]+?)"
    r"(?=\s*[,;]|\s+(?:higher|lower|better|worse|above|below|ahead|behind|which|and\s+is)\b|\s*\Z)",
    re.IGNORECASE,
)
_RELATIVE = re.compile(
    r"\s*(?:,\s*)?(?:(?:which|that)\s+is\s+|and\s+is\s+)?(?:higher|lower|better|worse|above|below|ahead\s+of|behind)\s+(?:than\s+|of\s+)?"
    r"(?P<x>[^,;]+?)\s*\Z",
    re.IGNORECASE,
)
_STANDALONE_REFERENCE = re.compile(
    r"(?<![\w'’-])(?:see|refer\s+to|cf\.?|(?:as\s+)?(?:described|documented|detailed|explained|specified|outlined|reported)\s+in)\s+(?P<t>.+)",
    re.IGNORECASE,
)
_REFERENCE_TAIL = re.compile(
    r"\s+for\s+(?:more\s+)?(?:details|information|info|instructions|usage|specifics)\Z",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Adjunct:
    kind: str
    cue: str
    text: tuple[int, int]  # the adjunct's own range, cue included
    body: tuple[int, int]  # the mention or condition it names


def _leading(masked: str, text: str, lo: int, hi: int) -> tuple[list[_Adjunct], int]:
    """The leading adjuncts of `[lo, hi)` ("Unlike X,", "If Y,", "According to Z,", "X reports that") and where the core starts."""
    found: list[_Adjunct] = []
    position = lo
    progressed = True
    while progressed:
        progressed = False
        for kind, pattern in _LEADING:
            match = pattern.match(masked, position, hi)
            if match is None:
                continue
            body = match.span("x")
            cue_text = match.group("cue")
            span = (
                position,
                match.end()
                - (len(match.group(0)) - len(match.group(0).rstrip(", \t"))),
            )
            if kind == "CONDITION":
                found.append(_Adjunct(kind, cue_text, span, (position, body[1])))
            else:
                found.append(_Adjunct(kind, cue_text, span, _trim(text, *body)))
            position = match.end()
            progressed = True
            break
    match = _REPORTING.match(masked, position, hi)
    if match is not None and _find_clause(masked, text, match.end(), hi) is not None:
        found.append(
            _Adjunct(
                "ATTRIBUTION",
                "reports",
                (position, match.end()),
                _trim(text, *match.span("x")),
            )
        )
        position = match.end()
    return found, position


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------

Focus = tuple[str, str]  # ("STATEMENT" | "RELATION", id): what the next relation wraps


@dataclass(frozen=True)
class _Piece:
    """One literal source unit as this reader sees it."""

    block: int
    span: tuple[int, int]
    text: str
    kind: str
    item: int | None


@dataclass(frozen=True)
class _Member:
    """A list member's operand for the GROUP relation: the focus its reading ended in, or its literal text."""

    block: int
    focus: Focus | None
    text: str
    span: tuple[int, int]


class _Reader:
    def __init__(
        self,
        context: Context,
        roster: Roster,
        observations: tuple[Observation, ...],
        frame: Frame | None,
    ) -> None:
        self.context = context
        self.roster = roster
        self.observations = observations
        self.frame = frame
        self.statements: list[Statement] = []
        self.relations: list[Relation] = []
        self.residuals: list[Residual] = []
        self.members: list[_Member] = []
        self._counts: Counter[str] = Counter()
        self._masks: dict[int, str] = {}

    # --- identity, spans, evidence -------------------------------------------------------------------

    def unique(self, prefix: str) -> str:
        number = self._counts[prefix]
        self._counts[prefix] += 1
        return f"{prefix}.{number}"

    def mask(self, block: int) -> str:
        if block not in self._masks:
            self._masks[block] = _mask(self.observations[block].text)
        return self._masks[block]

    def absolute(self, block: int, start: int, end: int) -> tuple[int, int]:
        return self.observations[block].source_span(start, end)

    def evidence(
        self, block: int, start: int, end: int, rule: str
    ) -> tuple[Provenance, ...]:
        first, last = self.absolute(block, start, end)
        return (
            Provenance(
                EvidenceType.MODEL_CARD, f"#body[{first}:{last}]", f"governed:{rule}"
            ),
        )

    def rule(self, name: str, premises: tuple[str, ...] = ()) -> Rule:
        return Rule(name, "1", (self.context.id, *premises))

    # --- records -------------------------------------------------------------------------------------

    def statement(
        self,
        block: int,
        span: tuple[int, int],
        binding: Binding,
        predicate: str,
        value: str,
        polarity: str,
        modality: str,
        attribution: str,
        condition: str,
        rule: str,
    ) -> Statement:
        first, last = self.absolute(block, *span)
        evidence = self.evidence(block, span[0], span[1], rule)
        known = binding.standing == "EXPLICIT" and self.context.standing == "EXPLICIT"
        made = Statement(
            id=self.unique(f"stmt:{first}:{last}:{predicate}"),
            source_ref=f"#body[{first}:{last}]",
            body=Literal(
                subject=binding.participant,
                predicate=predicate,
                value=value,
                polarity=polarity,
                evidence=evidence,
                modality=modality,
                attribution=attribution,
                condition=condition,
            ),
            rule=self.rule(rule, (f"binding:{binding.rule}",)),
            span=(first, last),
            standing=Standing(
                Status.KNOWN if known else Status.INTERPOLATED,
                Resolution.RESOLVED,
                evidence,
            ),
            scope=binding.scope,
        )
        self.statements.append(made)
        return made

    def relation(
        self,
        kind: str,
        operands: list[Operand],
        block: int,
        span: tuple[int, int],
        rule: str,
    ) -> Relation:
        first, last = self.absolute(block, *span)
        made = Relation(
            id=self.unique(f"rel:{kind}:{first}:{last}"),
            source_ref=f"#body[{first}:{last}]",
            kind=kind,
            operands=tuple(operands),
            status=relation_status(tuple(operands)),
            rule=self.rule(rule),
            span=(first, last),
            context=self.context.id,
            evidence=self.evidence(block, span[0], span[1], rule),
        )
        self.relations.append(made)
        return made

    def residual(
        self,
        block: int,
        span: tuple[int, int],
        reason: str,
        candidates: tuple[str, ...] = (),
        relation: str = "",
    ) -> Residual:
        first, last = self.absolute(block, *span)
        made = Residual(
            id=self.unique(f"res:{reason}:{first}:{last}"),
            source_ref=f"#body[{first}:{last}]",
            family=FAMILY,
            reason=reason,
            span=(first, last),
            source=self.observations[block].text[span[0] : span[1]],
            context=self.context.id,
            relation=relation,
            candidates=candidates,
            evidence=self.evidence(block, span[0], span[1], "residual"),
        )
        self.residuals.append(made)
        return made

    # --- binding -------------------------------------------------------------------------------------

    def bind(self, mention: str) -> Binding:
        """Bind a subject mention. "this quantized version" is the deictic `this model`; no mention is the section's artifact."""
        phrase = " ".join(mention.split())
        if not phrase or _THIS_ARTIFACT.fullmatch(phrase.strip(" `*_\"'")):
            phrase = "this model"
        return bind_subject(phrase, self.roster, self.frame)

    def operand_of(
        self, block: int, span: tuple[int, int], role: str
    ) -> tuple[Operand, Binding | None]:
        """A TERM bound to its participant, a TERM left literal when the card never established it, or an open REFERENCE.

        A role mention that cannot be settled ("the base model" with two parents, or none) is an open REFERENCE
        carrying its candidates; a named thing the card never established is just its literal text.
        """
        obs = self.observations[block]
        mask = self.mask(block)
        start, end = _trim(obs.text, *span)
        literal = obs.text[start:end]
        mention = mask[start:end].replace(_MASK, "").strip()
        absolute = self.absolute(block, start, end)
        binding = self.bind(mention or literal)
        if binding.standing != "UNRESOLVED":
            return Operand(
                "TERM", text=literal, span=absolute, ref=binding.participant, role=role
            ), binding
        if binding.rule == "unestablished":
            return Operand("TERM", text=literal, span=absolute, role=role), None
        return (
            Operand(
                "REFERENCE",
                span=absolute,
                expected="artifact",
                candidates=binding.candidates,
                role=role,
            ),
            binding,
        )

    def settle(
        self,
        block: int,
        span: tuple[int, int],
        operand: Operand,
        binding: Binding | None,
        relation: Relation,
    ) -> None:
        """Keep the residual of an unresolved REFERENCE operand, tied to the relation that holds it."""
        if operand.kind == "REFERENCE" and binding is not None:
            self.residual(
                block,
                span,
                binding.reason or "UNRESOLVED_REFERENCE",
                binding.candidates,
                relation.id,
            )

    # --- context pieces ------------------------------------------------------------------------------

    def term(self, block: int, span: tuple[int, int], role: str) -> Operand:
        start, end = _trim(self.observations[block].text, *span)
        return Operand(
            "TERM",
            text=self.observations[block].text[start:end],
            span=self.absolute(block, start, end),
            role=role,
        )

    # --- reading a clause ----------------------------------------------------------------------------

    def focus_operand(self, focus: Focus, role: str = "") -> Operand:
        return Operand(focus[0], ref=focus[1], role=role)

    def claims(
        self,
        block: int,
        *,
        binding: Binding,
        predicate: str,
        polarity: str,
        modality: str,
        obj: tuple[int, int],
        label_end: int | None,
        attribution: str,
        pre_conditions: tuple[str, ...],
        rule: str,
        clause_ok: bool = True,
    ) -> Focus | None:
        """The statements one clause makes of its object, and the relations its tails and parts make over them.

        `obj` is the range of the object in the block's text. `label_end` is set for a lead-in item
        ("**Video:** only with the projector"): the label is the value and the rest is its tail. Returns the focus: the
        one statement, or the CONJUNCTION / ALTERNATIVE over several, or None when the object is empty.
        """
        text = self.observations[block].text
        mask = self.mask(block)
        lo, hi = _trim(text, *obj)
        if lo >= hi:
            return None
        tails = _tails(mask, text, lo, hi, clause_ok=clause_ok)
        core_end = tails[0].cue if tails else hi
        if label_end is not None:
            core_end = min(core_end, label_end)
            rest = _trim(text, label_end + 1, tails[0].cue if tails else hi)
            if rest[0] < rest[1] and (not tails or tails[0].cue > rest[0]):
                tails.insert(0, _Tail("ELABORATION", rest[0], rest, rest[1]))
        core = _trim(text, lo, core_end)
        if core[0] >= core[1]:
            return None
        attribution = next(
            (
                self.attribution_of(block, tail.body)
                for tail in tails
                if tail.kind == "ATTRIBUTION"
            ),
            attribution,
        )
        conditions = [
            *pre_conditions,
            *(
                text[tail.cue : tail.end].strip(_LEAD + _TRAIL)
                for tail in tails
                if tail.kind == "CONDITION"
            ),
        ]
        coordinate: tuple[str, tuple[int, int]] | None = None
        for separator in _SEPARATOR.finditer(mask, core[0], core[1]):
            if _find_clause(mask, text, separator.end(), core[1]) is not None:
                joined_by = (
                    "ALTERNATIVE"
                    if re.search(r"\bor\b", separator.group(0), re.IGNORECASE)
                    else "CONJUNCTION"
                )
                coordinate = (joined_by, (separator.end(), core[1]))
                core = _trim(text, core[0], separator.start())
                break
        split = _split(mask, text, *core)
        made: list[tuple[Statement, tuple[int, int]]] = []
        for part in split.parts:
            value_end = part[1]
            paren = (
                _paren_tail(mask, text, part[0], part[1])
                if len(split.parts) > 1 or True
                else None
            )
            part_conditions = list(conditions)
            if paren is not None:
                value_end = paren[1]
                if paren[0] == "CONDITION":
                    part_conditions.append(text[paren[2][0] : paren[2][1]].strip())
            value = _trim(text, part[0], value_end)
            if value[0] >= value[1]:
                continue
            made.append(
                (
                    self.statement(
                        block,
                        value,
                        binding,
                        predicate,
                        text[value[0] : value[1]],
                        polarity,
                        modality,
                        attribution,
                        "; ".join(part_conditions),
                        rule,
                    ),
                    paren[2]
                    if paren is not None and paren[0] != "CONDITION"
                    else (0, 0),
                )
            )
            if paren is not None:
                self.paren_relation(block, made[-1][0], paren)
        if not made:
            return None
        if split.ambiguous:
            self.residual(block, core, "UNRESOLVED_GROUP", (made[0][0].id,))
        focus: Focus = ("STATEMENT", made[0][0].id)
        if len(made) > 1:
            kind = split.kind or "CONJUNCTION"
            joined = self.relation(
                kind,
                [Operand("STATEMENT", ref=item.id) for item, _ in made],
                block,
                core,
                "source-governed-coordination",
            )
            focus = ("RELATION", joined.id)
        if coordinate is not None:
            other = self.elided(block, coordinate[1], binding, predicate, modality)
            if other is not None:
                together = self.relation(
                    coordinate[0],
                    [self.focus_operand(focus), self.focus_operand(other)],
                    block,
                    (core[0], coordinate[1][1]),
                    "source-governed-coordination",
                )
                focus = ("RELATION", together.id)
        order = {
            "CONDITION": 0,
            "PURPOSE": 1,
            "ELABORATION": 2,
            "EXAMPLE": 2,
            "REFERENCE": 2,
        }
        for tail in sorted(tails, key=lambda t: (order.get(t.kind, 3), t.cue)):
            focus = self.tail_relation(
                block, tail, focus, binding, predicate, modality, rule
            )
        return focus

    def attribution_of(self, block: int, span: tuple[int, int]) -> str:
        """Who holds a claim: the participant's id when the card establishes the holder, else the verbatim mention."""
        operand, _ = self.operand_of(block, span, "source")
        if operand.ref:
            return operand.ref
        start, end = _trim(self.observations[block].text, *span)
        return self.observations[block].text[start:end] or DEFAULT_ATTRIBUTION

    def paren_relation(
        self, block: int, made: Statement, paren: tuple[str, int, tuple[int, int]]
    ) -> None:
        kind, opening, body = paren
        end = body[1] + 1
        role = {
            "CONDITION": "condition",
            "REFERENCE": "target",
            "EXAMPLE": "example",
            "ELABORATION": "elaboration",
        }[kind]
        if kind == "REFERENCE":
            self.reference(
                block,
                self.focus_operand(("STATEMENT", made.id)),
                self.strip_cue(block, body),
                (opening, end),
            )
            return
        self.relation(
            kind,
            [Operand("STATEMENT", ref=made.id), self.term(block, body, role)],
            block,
            (opening, end),
            "source-governed-parenthetical",
        )

    def strip_cue(self, block: int, body: tuple[int, int]) -> tuple[int, int]:
        """The target of a reference whose body begins with "see" / "refer to" / "cf."."""
        text = self.observations[block].text
        found = re.match(
            r"(?:see|refer\s+to|cf\.?)\s+", text[body[0] : body[1]], re.IGNORECASE
        )
        return (body[0] + found.end(), body[1]) if found else body

    def reference(
        self, block: int, head: Operand, target: tuple[int, int], span: tuple[int, int]
    ) -> Relation | None:
        """A REFERENCE from `head` to the target text, with the link's address when the target is a link."""
        obs = self.observations[block]
        start, end = _trim(obs.text, *target)
        trimmed = _REFERENCE_TAIL.search(obs.text, start, end)
        if trimmed is not None:
            end = trimmed.start()
        if start >= end:
            return None
        operand, binding = self.operand_of(block, (start, end), "target")
        operands = [head, operand]
        for piece in obs.pieces:
            if piece.href and piece.span[0] < end and piece.span[1] > start:
                operands.append(
                    Operand(
                        "TERM",
                        text=piece.href,
                        span=obs.source_span(*piece.span),
                        role="href",
                    )
                )
                break
        made = self.relation(
            "REFERENCE", operands, block, span, "source-governed-reference"
        )
        self.settle(block, (start, end), operand, binding, made)
        return made

    def tail_relation(
        self,
        block: int,
        tail: _Tail,
        focus: Focus,
        binding: Binding,
        predicate: str,
        modality: str,
        rule: str,
    ) -> Focus:
        """The relation one tail makes over `focus`; the new focus is that relation."""
        text = self.observations[block].text
        head = self.focus_operand(focus)
        span = (tail.cue, tail.end)
        body = _trim(text, *tail.body)
        made: Relation | None = None
        if tail.kind == "CONDITION":
            made = self.relation(
                "CONDITION",
                [head, self.term(block, (tail.cue, tail.end), "condition")],
                block,
                span,
                rule,
            )
        elif tail.kind in {"PURPOSE", "ELABORATION"}:
            if body[0] < body[1]:
                role = "purpose" if tail.kind == "PURPOSE" else "elaboration"
                made = self.relation(
                    tail.kind, [head, self.term(block, body, role)], block, span, rule
                )
        elif tail.kind == "EXAMPLE":
            examples = _split(self.mask(block), text, *body)
            if body[0] < body[1]:
                operands = [
                    head,
                    *(self.term(block, part, "example") for part in examples.parts),
                ]
                made = self.relation("EXAMPLE", operands, block, span, rule)
        elif tail.kind == "REFERENCE":
            made = self.reference(block, head, tail.body, span)
        elif tail.kind == "ATTRIBUTION":
            operand, held = self.operand_of(block, body, "source")
            made = self.relation("ATTRIBUTION", [head, operand], block, span, rule)
            self.settle(block, body, operand, held, made)
        elif tail.kind == "CONTRAST_TERM":
            operand, held = self.operand_of(block, body, "contrasted")
            made = self.relation("CONTRAST", [head, operand], block, span, rule)
            self.settle(block, body, operand, held, made)
        elif tail.kind == "CONTRAST_CLAUSE":
            other = self.elided(block, body, binding, predicate, modality)
            if other is not None:
                made = self.relation(
                    "CONTRAST",
                    [head, self.focus_operand(other, "contrasted")],
                    block,
                    span,
                    rule,
                )
        return focus if made is None else ("RELATION", made.id)

    def elided(
        self,
        block: int,
        body: tuple[int, int],
        binding: Binding,
        predicate: str,
        modality: str,
    ) -> Focus | None:
        """A coordinate clause: its own clause, or "not X" taking the first clause's subject and verb."""
        text = self.observations[block].text
        mask = self.mask(block)
        negation = re.match(
            r"(?:not|never)\s+(?=\S)", mask[body[0] : body[1]], re.IGNORECASE
        )
        if negation is not None and _find_clause(mask, text, body[0], body[1]) is None:
            return self.claims(
                block,
                binding=binding,
                predicate=predicate,
                polarity="negative",
                modality=modality,
                obj=(body[0] + negation.end(), body[1]),
                label_end=None,
                attribution=DEFAULT_ATTRIBUTION,
                pre_conditions=(),
                rule="source-governed-contrast",
                clause_ok=False,
            )
        found = _find_clause(mask, text, body[0], body[1])
        if found is None:
            return None
        inherited = found.subject[0] >= found.subject[1]
        other = binding if inherited else self.subject_binding(block, found.subject)
        if other is None:
            return None
        if other.standing == "UNRESOLVED":
            self.residual(block, _trim(text, *body), other.reason, other.candidates)
            return None
        return self.claims(
            block,
            binding=other,
            predicate=found.predicate,
            polarity=found.polarity,
            modality=found.modality,
            obj=(found.verb_end, body[1]),
            label_end=None,
            attribution=DEFAULT_ATTRIBUTION,
            pre_conditions=(),
            rule="source-governed-contrast",
            clause_ok=False,
        )

    def subject_binding(self, block: int, span: tuple[int, int]) -> Binding | None:
        """Bind the subject at `span`; None for a second-person subject, which names no artifact."""
        text = self.observations[block].text
        start, end = _trim(text, *span)
        mention = self.mask(block)[start:end].replace(_MASK, "").strip()
        words = mention.lower().split()
        if words and words[0] in _SECOND_PERSON:
            return None
        return self.bind(mention)

    # --- reading a sentence --------------------------------------------------------------------------

    def sentence(self, block: int, lo: int, hi: int) -> Focus | None:
        """One sentence or fragment as an independent reading: its leading adjuncts, its core and the relations over it."""
        text = self.observations[block].text
        mask = self.mask(block)
        lo, hi = _trim(text, lo, hi)
        if lo >= hi:
            return None
        adjuncts, pos = _leading(mask, text, lo, hi)
        conditions = tuple(
            text[a.body[0] : a.body[1]].strip()
            for a in adjuncts
            if a.kind == "CONDITION"
        )
        attribution = next(
            (
                self.attribution_of(block, a.body)
                for a in adjuncts
                if a.kind == "ATTRIBUTION"
            ),
            DEFAULT_ATTRIBUTION,
        )
        focus = self.core(block, pos, hi, adjuncts, conditions, attribution)
        if focus is None:
            return None
        for kind in ("CONDITION", "CONTRAST", "ATTRIBUTION"):
            for adjunct in adjuncts:
                if adjunct.kind == kind:
                    focus = self.wrap(block, adjunct, focus)
        return focus

    def wrap(self, block: int, adjunct: _Adjunct, focus: Focus) -> Focus:
        head = self.focus_operand(focus)
        if adjunct.kind == "CONDITION":
            made = self.relation(
                "CONDITION",
                [head, self.term(block, adjunct.body, "condition")],
                block,
                adjunct.text,
                "source-governed-adjunct",
            )
            return ("RELATION", made.id)
        role = "contrasted" if adjunct.kind == "CONTRAST" else "source"
        operand, held = self.operand_of(block, adjunct.body, role)
        made = self.relation(
            adjunct.kind,
            [head, operand],
            block,
            adjunct.text,
            "source-governed-adjunct",
        )
        self.settle(block, adjunct.body, operand, held, made)
        return ("RELATION", made.id)

    def core(
        self,
        block: int,
        pos: int,
        hi: int,
        adjuncts: list[_Adjunct],
        conditions: tuple[str, ...],
        attribution: str,
    ) -> Focus | None:
        text = self.observations[block].text
        mask = self.mask(block)
        defined = self.definition(block, pos, hi)
        if defined is not None and defined[1]:
            return defined[0]
        compared = self.comparison(block, pos, hi, adjuncts)
        if compared is not None:
            return compared
        found = _find_clause(mask, text, pos, hi)
        if found is not None:
            focus = self.clause(block, found, hi, conditions, attribution)
            if focus is not None:
                return focus
        reference = _STANDALONE_REFERENCE.search(mask, pos, hi)
        if reference is not None:
            context = Operand("CONTEXT", ref=self.context.id, role="reference-from")
            made = self.reference(
                block, context, reference.span("t"), (reference.start(), hi)
            )
            if made is not None:
                return ("RELATION", made.id)
        return None if defined is None else defined[0]

    def clause(
        self,
        block: int,
        found: _Found,
        hi: int,
        conditions: tuple[str, ...],
        attribution: str,
    ) -> Focus | None:
        text = self.observations[block].text
        binding = self.subject_binding(block, found.subject)
        if binding is None:
            return None
        if binding.standing == "UNRESOLVED":
            start = (
                found.subject[0]
                if found.subject[0] < found.subject[1]
                else found.verb_start
            )
            self.residual(
                block, _trim(text, start, hi), binding.reason, binding.candidates
            )
            return None
        start = found.verb_end
        if found.predicate == "requires":
            lead = re.match(r"\s*that\s+", text[start:hi], re.IGNORECASE)
            if lead is not None:
                start += lead.end()
            if re.match(r"\s*to\s", text[start:hi], re.IGNORECASE):
                return None
        return self.claims(
            block,
            binding=binding,
            predicate=found.predicate,
            polarity=found.polarity,
            modality=found.modality,
            obj=(start, hi),
            label_end=None,
            attribution=attribution,
            pre_conditions=conditions,
            rule="source-governed-clause",
        )

    def definition(self, block: int, pos: int, hi: int) -> tuple[Focus, bool] | None:
        """A DEFINITION: the sentence "X is defined as Y" (whole, True) or a parenthetical "X (short for Y)" (part, False)."""
        text = self.observations[block].text
        mask = self.mask(block)
        for pattern, limit in ((_DEFINITION, 6), (_MEANS, 3)):
            found = pattern.match(mask, pos, hi)
            if found is None:
                continue
            term = _trim(text, *found.span("t"))
            if (
                text[term[0] : term[1]].split(None, 1)[0].lower() in _NOT_A_TERM
                or _words(text[term[0] : term[1]]) > limit
            ):
                continue
            meaning = _trim(text, *found.span("d"))
            if meaning[0] >= meaning[1]:
                continue
            made = self.relation(
                "DEFINITION",
                [
                    self.term(block, term, "term"),
                    self.term(block, meaning, "definition"),
                ],
                block,
                (term[0], meaning[1]),
                "source-governed-definition",
            )
            return ("RELATION", made.id), True
        parenthetical = _PAREN_DEFINITION.search(text, pos, hi)
        if parenthetical is not None:
            term = parenthetical.span("t")
            meaning = _trim(text, *parenthetical.span("d"))
            made = self.relation(
                "DEFINITION",
                [
                    self.term(block, term, "term"),
                    self.term(block, meaning, "definition"),
                ],
                block,
                (term[0], parenthetical.end()),
                "source-governed-definition",
            )
            return ("RELATION", made.id), False
        return None

    def comparison(
        self, block: int, pos: int, hi: int, adjuncts: list[_Adjunct]
    ) -> Focus | None:
        """A COMPARISON: a subject, a comparand, and the measurement the comparison qualifies. No statement is made of it."""
        text = self.observations[block].text
        mask = self.mask(block)
        subject: tuple[int, int] | None
        comparand: tuple[int, int] | None
        measure: tuple[int, int] | None = None
        found = _COMPARE.search(mask, pos, hi)
        if found is not None:
            subject = _subject_range(mask, text, pos, found.start())
            tail_start = found.end()
            split = _MEASURE_SPLIT.search(mask, tail_start, hi)
            comparand = _trim(text, tail_start, split.start() if split else hi)
            if split is not None:
                measure = _trim(text, split.end(), hi)
        else:
            clause = _MEASURE_CLAUSE.search(mask, pos, hi)
            if clause is None:
                return None
            subject = _subject_range(mask, text, pos, clause.start("verb"))
            measure = _trim(text, *clause.span("measure"))
            relative = _RELATIVE.match(mask, clause.end(), hi)
            if relative is not None:
                comparand = _trim(text, *relative.span("x"))
            else:
                lead = next((a for a in adjuncts if a.kind == "COMPARISON"), None)
                comparand = None if lead is None else lead.body
        if subject is None or comparand is None or comparand[0] >= comparand[1]:
            return None
        words = text[subject[0] : subject[1]].lower().split()
        if words and words[0] in _SECOND_PERSON:
            return None
        if subject[0] >= subject[1]:
            implicit = self.bind("")
            if implicit.standing == "UNRESOLVED":
                return None
            participant = self.roster.get(implicit.participant)
            name = (
                participant.designation if participant is not None else ""
            ) or implicit.participant
            subject_operand: Operand = Operand(
                "TERM", text=name, ref=implicit.participant, role="subject"
            )
            held: Binding | None = None
        else:
            subject_operand, held = self.operand_of(block, subject, "subject")
        comparand_operand, comparand_held = self.operand_of(
            block, comparand, "comparand"
        )
        operands = [subject_operand, comparand_operand]
        if measure is not None and measure[0] < measure[1]:
            operands.append(self.term(block, measure, "measurement"))
        made = self.relation(
            "COMPARISON",
            operands,
            block,
            (subject[0], hi),
            "source-governed-comparison",
        )
        if subject[0] < subject[1]:
            self.settle(block, subject, subject_operand, held, made)
        self.settle(block, comparand, comparand_operand, comparand_held, made)
        return ("RELATION", made.id)

    # --- reading a list member through its governing predicate ---------------------------------------

    def member(
        self,
        block: int,
        span: tuple[int, int],
        gov: Governor,
        label_end: int | None = None,
    ) -> Focus | None:
        """One list member as a complement of the governing predicate `gov` (the port of `read_governed_member`)."""
        text = self.observations[block].text
        binding = self.bind(gov.subject)
        if binding.standing == "UNRESOLVED":
            self.residual(block, _trim(text, *span), binding.reason, binding.candidates)
            return None
        return self.claims(
            block,
            binding=binding,
            predicate=gov.predicate,
            polarity=gov.polarity,
            modality=gov.modality,
            obj=span,
            label_end=label_end,
            attribution=DEFAULT_ATTRIBUTION,
            pre_conditions=(),
            rule="source-governed-member",
        )

    def independent(self, block: int, span: tuple[int, int]) -> bool:
        """Whether the member asserts something of its own (a clause with a verb of the table, or a pronoun-led one)."""
        text = self.observations[block].text
        lo, hi = _trim(text, *span)
        return (
            _find_clause(self.mask(block), text, lo, hi) is not None
            or _PRONOUN_LED.match(text, lo, hi) is not None
        )

    def register(self, piece: _Piece, focus: Focus | None) -> None:
        if piece.item is not None:
            self.members.append(_Member(piece.item, focus, piece.text, piece.span))

    def run(self, pieces: list[_Piece], gov: Governor | None) -> None:
        position = 0
        while position < len(pieces):
            piece = pieces[position]
            position += 1
            if piece.kind == "ITEM_INTRODUCTION":
                body = []
                while (
                    position < len(pieces)
                    and pieces[position].block == piece.block
                    and pieces[position].kind == "BODY"
                ):
                    body.append(pieces[position])
                    position += 1
                self.lead_in(piece, body, gov)
            elif (
                piece.kind not in {"BODY", "GROUP_INTRODUCTION"}
                or governor_of(piece.text) is not None
            ):
                continue  # not prose, or a sentence that only sets the frame of the members after it
            elif (
                piece.item is not None
                and gov is not None
                and not self.independent(piece.block, piece.span)
            ):
                self.register(piece, self.member(piece.block, piece.span, gov))
            else:
                self.register(piece, self.sentence(piece.block, *piece.span))

    def lead_in(self, lead: _Piece, body: list[_Piece], gov: Governor | None) -> None:
        """A lead-in item: its lead-in governs the rest ("Requires: ..."), or it labels a member of the list's frame."""
        own = governor_of(lead.text)
        if own is not None:
            for piece in body:
                self.register(piece, self.member(piece.block, piece.span, own))
            return
        if gov is not None:
            end = body[-1].span[1] if body else lead.span[1]
            label_end = _trim(
                self.observations[lead.block].text, lead.span[0], lead.span[1]
            )[1]
            focus = self.member(
                lead.block, (lead.span[0], end), gov, label_end if body else None
            )
            self.register(lead, focus)
            return
        for piece in body:
            self.register(piece, self.sentence(piece.block, *piece.span))

    # --- the lists of the context --------------------------------------------------------------------

    def groups(self, gov: Governor | None, held_elsewhere: list[_Member]) -> None:
        """The GROUP of a list: its context and each member. `held_elsewhere` are items another context reads."""
        if self.context.kind not in {"LIST", "LIST_RUN"}:
            return
        seen: dict[int, _Member] = {}
        for item in [*self.members, *held_elsewhere]:
            held = seen.get(item.block)
            if held is None or (held.focus is None and item.focus is not None):
                seen[item.block] = item
        members = [seen[block] for block in sorted(seen)]
        if len(members) < 2:
            return
        operands = [Operand("CONTEXT", ref=self.context.id, role="group")]
        for item in members:
            if item.focus is not None:
                operands.append(self.focus_operand(item.focus, "member"))
            elif item.text.strip():
                operands.append(self.term(item.block, item.span, "member"))
        first, last = members[0], members[-1]
        start = self.absolute(first.block, *first.span)[0]
        end = self.absolute(last.block, *last.span)[1]
        evidence = self.evidence(
            first.block, first.span[0], first.span[1], "source-governed-group"
        )
        group = Relation(
            id=self.unique(f"rel:GROUP:{start}:{end}"),
            source_ref=f"#body[{start}:{end}]",
            kind="GROUP",
            operands=tuple(operands),
            status=relation_status(tuple(operands)),
            rule=self.rule("source-governed-group"),
            span=(start, end),
            context=self.context.id,
            evidence=evidence,
        )
        self.relations.append(group)
        if gov is not None and gov.example:
            exemplified = [Operand("CONTEXT", ref=self.context.id, role="exemplified")]
            exemplified += [
                self.focus_operand(item.focus, "example")
                for item in members
                if item.focus is not None
            ]
            if len(exemplified) > 1:
                self.relations.append(
                    Relation(
                        id=self.unique(f"rel:EXAMPLE:{start}:{end}"),
                        source_ref=group.source_ref,
                        kind="EXAMPLE",
                        operands=tuple(exemplified),
                        status=relation_status(tuple(exemplified)),
                        rule=self.rule("source-governed-example"),
                        span=group.span,
                        context=self.context.id,
                        evidence=evidence,
                    )
                )


# ---------------------------------------------------------------------------------------------------
# The context's pieces and its governor
# ---------------------------------------------------------------------------------------------------

_SECTION_KINDS = frozenset({"NATIVE_SECTION", "STYLED_SECTION", "FRONT_MATTER"})


def _intervals(observation: Observation) -> list[tuple[int, int]]:
    text = observation.text
    bounds = [0, *sentence_cuts(observation), len(text)]
    out = []
    for first, last in zip(bounds, bounds[1:], strict=False):
        trimmed = _trim(text, first, last)
        if trimmed[0] < trimmed[1]:
            out.append(trimmed)
    return out


def _fallback_pieces(
    context: Context, observations: tuple[Observation, ...]
) -> list[_Piece]:
    """The pieces of `context` read from the blocks inside its extent, when no `ContextReading` is given."""
    pieces: list[_Piece] = []
    if context.local_span is not None:
        anchor = context.local_span
        text = observations[anchor.block].text[anchor.span[0] : anchor.span[1]]
        return [_Piece(anchor.block, anchor.span, text, "BODY", None)]
    first, last = context.extent[0], min(context.extent[1], len(observations))
    if context.kind == "ITEM_INTRODUCTION":
        head = observations[first]
        lead = context.introducer[0].span if context.introducer else (0, 0)
        pieces.append(
            _Piece(
                first, lead, head.text[lead[0] : lead[1]], "ITEM_INTRODUCTION", first
            )
        )
        for start, end in _intervals(head):
            start = max(start, lead[1])
            if start < end:
                pieces.append(
                    _Piece(first, (start, end), head.text[start:end], "BODY", first)
                )
        return pieces
    group = (
        int(context.id.rsplit(":", 1)[-1])
        if context.kind == "LIST" and context.id.rsplit(":", 1)[-1].isdigit()
        else None
    )
    depth = min(
        (len(o.item_path) for o in observations[first:last] if o.kind == "ITEM"),
        default=0,
    )
    for block in range(first, last):
        obs = observations[block]
        if context.kind in _SECTION_KINDS:
            wanted = obs.kind in {"PROSE", "QUOTE"} and not obs.item_path
        elif context.kind == "LIST":
            wanted = obs.kind == "ITEM" and obs.list_path[-1] == group
        elif context.kind == "LIST_RUN":
            wanted = obs.kind == "ITEM" and len(obs.item_path) == depth
        else:
            wanted = False
        if (
            wanted
            and obs.kind != "ITEM"
            and obs.text.rstrip().endswith(":")
            and governor_of(obs.text) is not None
        ):
            wanted = False  # a sentence that only introduces a list sets its frame and asserts nothing
        if wanted:
            item = block if obs.kind == "ITEM" else None
            pieces.extend(
                _Piece(block, span, obs.text[span[0] : span[1]], "BODY", item)
                for span in _intervals(obs)
            )
    return pieces


def _joined(
    pieces: list[_Piece], observations: tuple[Observation, ...]
) -> list[_Piece]:
    """Rejoin a sentence that the unit reader cut inside an open parenthesis ("(e.g. PNG)")."""
    out: list[_Piece] = []
    for piece in pieces:
        last = out[-1] if out else None
        if (
            last is not None
            and last.block == piece.block
            and last.kind == piece.kind == "BODY"
            and last.text.count("(") > last.text.count(")")
        ):
            span = (last.span[0], piece.span[1])
            out[-1] = _Piece(
                last.block,
                span,
                observations[last.block].text[span[0] : span[1]],
                "BODY",
                last.item,
            )
        else:
            out.append(piece)
    return out


def _pieces(
    context: Context,
    observations: tuple[Observation, ...],
    readings: ContextReading | None,
) -> list[_Piece]:
    if readings is None:
        return _joined(_fallback_pieces(context, observations), observations)
    return _joined(
        [
            _Piece(
                unit.block,
                unit.span,
                unit.text,
                unit.kind,
                None if unit.item is None else unit.item.block,
            )
            for unit in readings.units_in(context.id)
        ],
        observations,
    )


def _introducer_texts(
    context: Context, observations: tuple[Observation, ...]
) -> list[str]:
    return [
        observations[a.block].text[a.span[0] : a.span[1]]
        for a in context.introducer
        if a.block < len(observations)
    ]


def _heading_of(section: str, observations: tuple[Observation, ...]) -> str:
    tail = section.rsplit(":", 1)[-1]
    return (
        observations[int(tail)].text
        if tail.isdigit() and int(tail) < len(observations)
        else ""
    )


def _governor_for(
    context: Context,
    observations: tuple[Observation, ...],
    readings: ContextReading | None,
) -> Governor | None:
    """The governing predicate of a context: its introducer's (a list's: the heading or sentence before it).

    A lead-in item takes its list's introducer. A context with no introducer takes its nearest enclosing section's
    heading. Only the nearest word is read: a context whose own introducer sets no frame is governed by none.
    """
    texts: list[str]
    if context.kind == "ITEM_INTRODUCTION":
        parent = readings.context(context.parent) if readings is not None else None
        texts = _introducer_texts(parent, observations) if parent is not None else []
    else:
        texts = _introducer_texts(context, observations)
    if not texts and context.enclosing:
        texts = [_heading_of(context.enclosing[-1], observations)]
    for text in texts:
        found = governor_of(text)
        if found is not None:
            return found
    return None


def _other_items(
    context: Context,
    observations: tuple[Observation, ...],
    readings: ContextReading | None,
) -> list[_Member]:
    """The items of a list that a narrower context (a lead-in item) reads: members of the group, left as their text."""
    if readings is None or context.kind != "LIST":
        return []
    group = context.id.removeprefix("region:")
    out: dict[int, _Member] = {}
    for unit in readings.units:
        if unit.group == group and unit.item is not None and unit.context != context.id:
            block = unit.item.block
            text = observations[block].text
            out.setdefault(block, _Member(block, None, text, (0, len(text))))
    return list(out.values())


def read_compositional(
    context: Context,
    *,
    roster: Roster,
    observations: tuple[Observation, ...],
    readings: ContextReading | None = None,
    frame: Frame | None = None,
) -> dict[str, list[Any]]:
    """The compositional reading of one contextual object: statements, relations and residuals.

    See the module docstring. `{"statements": [], "relations": [], "residuals": []}` is the reading of a context that
    holds nothing this module reads (a heading, a code fence, front matter, a paragraph with no claim).
    """
    reader = _Reader(context, roster, observations, frame)
    governor = _governor_for(context, observations, readings)
    reader.run(_pieces(context, observations, readings), governor)
    reader.groups(governor, _other_items(context, observations, readings))
    return {
        "statements": list(reader.statements),
        "relations": list(reader.relations),
        "residuals": list(reader.residuals),
    }


read_governed = read_compositional

__all__ = [
    "FAMILY",
    "Governor",
    "governor_of",
    "read_compositional",
    "read_governed",
]
