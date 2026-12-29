r"""Limitations and provenance: the F3f channel reader (topology §3 LIMITATIONS and PROVENANCE, §5 `limited_by`,
`developed_by`, `cites`).

`read_limitations(context, *, roster, observations)` reads ONE contextual object of a card (`units.Context`) and
returns `{"statements": [...], "relations": [...], "residuals": [...]}`, the card's analogue of the Story Engine's
`empty_read()`. It reads only the units that `context` governs, binds every statement's subject with
`binding.bind_subject` over `roster` (it never assumes `this_model`), and keeps every operand open: the source
supplies the literal. What it cannot settle becomes a typed `Residual`, never a guess. `observations` is the card's
`CardStructure` (its blocks, observations, groups and regions); `readings`, the `ContextReading` the context came from,
may be passed to spare a recomputation and is otherwise rebuilt from the structure and the roster's disclosed model.

A reading is two records, the way the Story Engine keeps a proposition and its relation apart. The `Statement` is the
claim with its own independent dimensions (`Literal`: polarity, modality, attribution, condition). The `Relation`
names the artifact relationship the claim discloses (`limited_by`, `developed_by`, `cites`) and points at the
statement, with the exact literal as a `TERM` operand, in the context it was read in.

Limitations. LIMITATIONS is a *communicative function*, not a polarity. A statement under a limitations heading keeps
the polarity of its own grammar: "The model occasionally produces distorted hands" is an affirmative predicate
(polarity positive) that carries its limitation context (the `limited_by` relation, the LIMITATIONS context); "The
model does not achieve perfect photorealism" is negative because its own predicate is denied. Nothing here inverts a
polarity because of where the sentence stands, and nothing derives a bank sign from it. The clause grammar is
closed and small:

- an optional label ("Limitations:", "Note:"), an optional concession that is dropped ("While X, ...") and an
  optional leading condition ("When X, ...") or trailing one ("... only when X", "... if X", "... unless X");
- an optional attribution ("According to the authors, ...", "Users report that ..."), else the card's own voice;
- a subject mention, kept only when it is a way a card refers to an artifact (a deictic or role phrase, a roster
  designation, a pronoun, a name-shaped token) and bound with `bind_subject`; a fragment with no mention ("Distorted
  hands", "Cannot render legible text") has the bare subject "the model", which `binding` binds only when the card
  establishes one artifact or sets the section aside for one (`frame_of`), and otherwise leaves open with every
  candidate;
- the predicate head: negators ("not", "cannot", "never", "fails to", "unable to") set polarity; modals set modality
  ("may" possible, "will" planned, "should" recommended, "must" necessary; "can" possible, "cannot" a stated inability,
  asserted and negative); frequency adverbs stay in the predicate. The object is the source's own words, verbatim.
- a subject that is a noun phrase, not an artifact ("Faces in general may not be generated properly"), is the operand
  and the rest of the clause the predicate; a fragment with no predicate head keeps the fragment as the operand.

A pointer ("See the paper for details") is no disclosure: it is an UNREAD_LITERAL residual. A placeholder ("More
information needed") and an introducer ending in a colon say nothing and are passed over.

Where a context is read. A context whose only function is LIMITATIONS is read unit by unit. A context that merely
includes LIMITATIONS among several functions (an open description, "Out-of-Scope Use") is read only at the units that
carry limitation-specific vocabulary (a failure mode, "may produce", "known issue"), never at a generic negation: "does
not support video" is a capability and belongs to the capability reader.

Provenance. `developed_by` is read from the roster's own agents: the participants `participants.read_participants`
established from a lead-in ("**Developed by:** X") or an announcing sentence ("Developed by X", "P was created by
X"), found here at the unit their anchors lie in; the operand text is the anchored source text and its role
("developer", "maintainer", "publisher", "funder", "quantizer") rides on the TERM operand. Items under an authors
heading are `developed_by` with role "author". `cites` is read from a citation context: each BibTeX entry of a code
fence (its title, else its key), each item under a references heading (as written), and each scholarly link or arXiv
identifier of a citation section's prose. The ask "please cite ..." is no citation. A context whose purpose is CREDITS
(acknowledgements, thanks, contact) is boilerplate and is set aside whole, and so are the sections it encloses: the
reader never mines it.

Standing. A statement is KNOWN only when its context and its subject binding are both EXPLICIT, and INTERPOLATED
otherwise (a binding by frame or sole artifact, a context its function was only inherited by); either way it is
RESOLVED, since a subject left open is a Relation and a Residual, never a statement.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `contract`, `standing`
and the card modules `binding`, `observations`, `participants`, `relations`, `sections`, `statement`, `structure`
and `units`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject, frame_of
from .observations import Observation
from .participants import Roster
from .relations import Operand, Relation, Residual
from .sections import UNRESOLVED
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .structure import CardStructure
from .units import Context, ContextReading, Unit, announced, read_contexts

FAMILY = "limitations"
"""The name this reading family carries on its residuals."""

RULE_VERSION = "1"

_MARKS = "`*_\"'<>[]() \t\n"
_SKIPPED_UNITS = frozenset({"HEADING", "FRONT_MATTER", "GROUP_INTRODUCTION", "ITEM_INTRODUCTION", "COMMENT", "TABLE"})
_SECTION_KINDS = frozenset({"NATIVE_SECTION", "STYLED_SECTION"})

# ---------------------------------------------------------------------------------------------------
# Closed vocabularies
# ---------------------------------------------------------------------------------------------------

_PLACEHOLDERS = frozenset(
    {"", "none", "n/a", "na", "tbd", "unknown", "-", "null", "~", "more information needed", "to be added", "none known"}
)
_LABEL = re.compile(
    r"^(?:known\s+)?(?:limitations?|issues?|caveats?|shortcomings?|drawbacks?|note|notes|warning|disclaimer)\s*[:\-\u2013\u2014]\s*",
    re.IGNORECASE,
)
_CONCESSION = re.compile(r"^(?:while|although|though|even though|whereas)\b[^,]*,\s*", re.IGNORECASE)
_ACCORDING = re.compile(r"^according to (?P<holder>[^,]{1,60}),\s*", re.IGNORECASE)
_REPORTED = re.compile(
    r"^(?P<holder>(?:the\s+)?(?:authors?|developers?|maintainers?|creators?|users?|community|testers?|reviewers?|researchers?))"
    r"\s+(?:report|reported|note|noted|observe|observed|found|find|say|said|state|stated|warn|warned|acknowledge|"
    r"acknowledged|admit|admitted)s?\b(?:\s+that)?\s+",
    re.IGNORECASE,
)
_LEADING_CONDITION = re.compile(
    r"^(?P<condition>(?:when|whenever|if|unless|in case)\b[^,]{3,}),\s*(?=\S)", re.IGNORECASE
)
_TRAILING_CONDITION = re.compile(
    r"(?:,\s*|\s+)(?P<condition>(?:(?:only|especially|particularly|mainly|mostly)\s+)?"
    r"(?:when|whenever|if|unless|provided\s+that|as\s+long\s+as|in\s+case)\b.+)$",
    re.IGNORECASE,
)
_POINTER = re.compile(r"^(?:see|refer to|cf\.?|read)\b", re.IGNORECASE)
_PLANNED = re.compile(r"\b(?:planned|coming soon|(?:in|for)\s+(?:a\s+|the\s+)?(?:future|upcoming|next)\b)", re.IGNORECASE)
_TRAILING_PUNCTUATION = ".!?;: \t"

_NEGATORS = frozenset(
    {"not", "never", "cannot", "can't", "cant", "won't", "doesn't", "don't", "didn't", "isn't", "aren't", "wasn't"}
    | {"weren't", "shouldn't", "mustn't", "couldn't", "wouldn't", "hasn't", "haven't", "hadn't"}
)
_NEGATING_VERBS = frozenset({"fails", "fail", "failed", "unable", "incapable"})
_MODALS: dict[str, str] = {
    "may": "possible",
    "might": "possible",
    "could": "possible",
    "can": "possible",
    "cannot": ASSERTED,
    "can't": ASSERTED,
    "will": "planned",
    "shall": "planned",
    "won't": "planned",
    "should": "recommended",
    "shouldn't": "recommended",
    "must": "necessary",
    "mustn't": "necessary",
}
_SUPPORT_AUX = frozenset({"does", "do", "did"})
_COPULAS = frozenset({"is", "are", "was", "were", "be", "been", "being", "has", "have", "had"})
_ADVERBS = frozenset(
    {
        "occasionally",
        "sometimes",
        "often",
        "frequently",
        "rarely",
        "seldom",
        "currently",
        "still",
        "also",
        "generally",
        "typically",
        "usually",
        "always",
        "mostly",
        "mainly",
        "primarily",
        "yet",
        "just",
        "simply",
        "really",
        "sometimes",
    }
)
_HEAD = _NEGATORS | _NEGATING_VERBS | frozenset(_MODALS) | _SUPPORT_AUX | _COPULAS | _ADVERBS
_PRONOUNS = frozenset({"it", "they", "this", "that", "these", "those", "he", "she"})
_MAX_SUBJECT_TOKENS = 8
_MAX_MENTION_TOKENS = 4
_TOKEN = re.compile(r"\S+")
_EDGE = ",;:.!?()[]\"'*`_"

# What a context that only includes LIMITATIONS among several functions must carry to be read: a failure mode,
# never a generic negation (which is a capability's).
_LIMITATION_CUE = re.compile(
    r"\b(?:limitations?|known issues?|caveats?|shortcomings?|drawbacks?)\b"
    r"|\b(?:may|might)\s+(?:sometimes\s+|occasionally\s+)?(?:not\s+)?(?:produce|generate|output|return|hallucinate|fail|"
    r"struggle|be\s+(?:inaccurate|biased|wrong|unreliable|incorrect|slow|misleading))\b"
    r"|\b(?:occasionally|sometimes|often|frequently|rarely)\s+(?:produces?|generates?|fails?|struggles?|hallucinates?|"
    r"returns?|outputs?)\b"
    r"|\b(?:struggles?|struggling|hallucinat\w*|biased|inaccura\w+|unreliable|error[- ]prone|cannot guarantee|"
    r"no guarantee|not guaranteed)\b",
    re.IGNORECASE,
)

_AUTHOR_HEADINGS = frozenset(
    {"authors", "author", "author(s)", "contributors", "contributor", "maintainers", "creators", "the team", "team"}
)
_CITE_HEADING = re.compile(r"\b(?:cit(?:e|ation|ations)|references?|bibtex|bibliography|papers?)\b", re.IGNORECASE)
_REFERENCES_HEADING = re.compile(r"\b(?:references?|bibliography)\b", re.IGNORECASE)
_CITE_ASK = re.compile(
    r"\b(?:please\s+cite|if you use|if you find|cite (?:this|the|our|us)|how to cite|to cite|when citing|you can cite|"
    r"bibtex entry|use the following)\b",
    re.IGNORECASE,
)
_SCHOLARLY_HOST = re.compile(
    r"(?:arxiv\.org|doi\.org|aclanthology\.org|openreview\.net|semanticscholar\.org|proceedings\.mlr\.press|"
    r"papers\.nips\.cc|dl\.acm\.org|ieeexplore\.ieee\.org)",
    re.IGNORECASE,
)
_ARXIV_ID = re.compile(r"\barxiv\s*:\s*\d{4}\.\d{4,5}(?:v\d+)?\b", re.IGNORECASE)
_GENERIC_LINK_TEXT = frozenset({"paper", "arxiv", "link", "here", "pdf", "doi", "preprint", "read the paper", "the paper"})
_BIB_ENTRY = re.compile(r"@(?P<type>\w+)\s*\{\s*(?P<key>[^,\s}]*)\s*,?")
_BIB_SKIPPED = frozenset({"comment", "string", "preamble"})
_TITLE_FIELD = re.compile(r"\btitle\s*=\s*", re.IGNORECASE)
_AUXILIARIES = re.compile(r"(?:\s+(?:was|were|is|are|has been|have been|been|originally|initially|primarily|jointly|also))+$")


# ---------------------------------------------------------------------------------------------------
# The shape of a clause read from a sentence of limitation grammar
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Clause:
    """One limitation clause, offsets indexing the unit's text.

    `mention` is the artifact-referring words the sentence opens with, or None. `literal` is the range of the
    disclosure (after the mention, the label, the concession, the attribution and a leading condition; before a
    trailing condition). `predicate` and `value` are the Literal's slots; `polarity`, `modality`, `attribution` and
    `condition` its independent dimensions.
    """

    mention: tuple[int, int] | None
    literal: tuple[int, int]
    predicate: str
    value: str
    polarity: str
    modality: str
    attribution: str
    condition: str


@dataclass(frozen=True)
class _Token:
    text: str
    start: int
    end: int

    @property
    def norm(self) -> str:
        return self.text.strip(_EDGE).lower()


def _tokens(text: str, lo: int, hi: int) -> list[_Token]:
    return [_Token(found.group(0), found.start(), found.end()) for found in _TOKEN.finditer(text, lo, hi)]


def _is_placeholder(text: str) -> bool:
    folded = text.strip(_MARKS).strip(".").casefold()
    return folded in _PLACEHOLDERS or folded.startswith("more information")


def _name_shaped(token: str) -> bool:
    """Whether a single token is shaped like an artifact name: a digit, a joiner or an inner capital in it."""
    body = token.strip(_EDGE)
    return len(body) > 1 and (
        any(char.isdigit() or char in "-_/." for char in body) or any(char.isupper() for char in body[1:])
    )


def _mention_length(text: str, tokens: list[_Token], roster: Roster, frame: Frame | None) -> int:
    """How many leading tokens are words a card uses for an artifact, 0 when none: the longest prefix that
    `bind_subject` establishes, or a pronoun, or a name-shaped single token."""
    for count in range(min(_MAX_MENTION_TOKENS, len(tokens)), 0, -1):
        words = text[tokens[0].start : tokens[count - 1].end]
        if bind_subject(words, roster, frame).rule != "unestablished":
            return count
    first = tokens[0]
    if first.norm in _PRONOUNS or _name_shaped(first.text):
        return 1
    return 0


def _strip(text: str, lo: int, hi: int) -> tuple[int, int]:
    while lo < hi and text[lo].isspace():
        lo += 1
    while hi > lo and text[hi - 1] in _TRAILING_PUNCTUATION:
        hi -= 1
    return lo, hi


def _lead(text: str, lo: int, hi: int, pattern: re.Pattern[str]) -> tuple[re.Match[str] | None, int]:
    found = pattern.match(text, lo, hi)
    return (found, found.end()) if found else (None, lo)


def _read_clause(text: str, roster: Roster, frame: Frame | None) -> _Clause | None:
    """The clause of `text`, or None when it holds no word."""
    lo, hi = _strip(text, 0, len(text))
    if not re.search(r"\w", text[lo:hi]):
        return None
    attribution = DEFAULT_ATTRIBUTION
    condition = ""
    _, lo = _lead(text, lo, hi, _LABEL)
    _, lo = _lead(text, lo, hi, _CONCESSION)
    according, after = _lead(text, lo, hi, _ACCORDING)
    reported, after_reported = _lead(text, lo, hi, _REPORTED)
    if according is not None:
        attribution, lo = according.group("holder").strip().lower(), after
    elif reported is not None:
        attribution, lo = reported.group("holder").strip().lower(), after_reported
    leading, after = _lead(text, lo, hi, _LEADING_CONDITION)
    if leading is not None:
        condition, lo = leading.group("condition").strip(), after
    trailing = _TRAILING_CONDITION.search(text, lo, hi)
    if trailing is not None and trailing.start("condition") - lo >= 2 and not condition:
        condition, hi = trailing.group("condition").strip(), _strip(text, lo, trailing.start())[1]
    tokens = _tokens(text, lo, hi)
    if not tokens:
        return None
    mention_end = _mention_length(text, tokens, roster, frame)
    mention = (tokens[0].start, tokens[mention_end - 1].end) if mention_end else None
    rest = tokens[mention_end:]
    pre: list[_Token] = []
    if mention is None:
        head = next((i for i, token in enumerate(rest) if token.norm in _HEAD), None)
        if head is not None and 0 < head <= _MAX_SUBJECT_TOKENS:
            pre, rest = rest[:head], rest[head:]
        elif not rest or rest[0].norm not in _HEAD:
            # A fragment with no mention and no predicate head: the fragment is the open operand.
            return _Clause(None, (lo, hi), "", text[lo:hi], "positive", _modality(text, lo, hi, ASSERTED), attribution, condition)
    start = pre[0].start if pre else rest[0].start if rest else tokens[mention_end - 1].end
    polarity, modality, predicate, object_start = _predicate(rest, hi)
    modality = _modality(text, start, hi, modality)
    value = text[object_start:hi].strip()
    if pre:
        # A noun phrase that is no artifact is the operand; the rest of the clause is what is said of it.
        predicate, value = f"{predicate} {value}".strip(), text[pre[0].start : pre[-1].end]
    return _Clause(mention, (start, hi), predicate, value, polarity, modality, attribution, condition)


def _modality(text: str, lo: int, hi: int, current: str) -> str:
    """A clause that says it is planned ("in a future release") is planned unless a modal already set it."""
    return "planned" if current == ASSERTED and _PLANNED.search(text, lo, hi) else current


def _predicate(tokens: list[_Token], hi: int) -> tuple[str, str, str, int]:
    """(polarity, modality, predicate text, where the object begins) of the head and verb that open `tokens`."""
    negative = False
    modality = ASSERTED
    modal_word = ""
    kept: list[str] = []
    index = 0
    object_start = hi
    while index < len(tokens):
        word = tokens[index].norm
        if word in _NEGATORS:
            negative = True
            if word in _MODALS:
                modality, modal_word = _MODALS[word], word
        elif word in _NEGATING_VERBS:
            negative = True
            kept = [item for item in kept if item.lower() not in _COPULAS]
            if index + 1 < len(tokens) and tokens[index + 1].norm in {"to", "of"}:
                index += 1
        elif word in _MODALS:
            modality, modal_word = _MODALS[word], word
        elif word in _SUPPORT_AUX:
            pass
        elif word == "able" and negative and index + 1 < len(tokens) and tokens[index + 1].norm == "to":
            kept = [item for item in kept if item.lower() not in _COPULAS]
            index += 1
        elif word in _COPULAS or word in _ADVERBS:
            kept.append(tokens[index].text.strip(_EDGE))
        else:
            kept.append(tokens[index].text.strip(_EDGE))
            object_start = tokens[index].end
            break
        index += 1
    if modal_word == "can" and negative:
        modality = ASSERTED
    return "negative" if negative else "positive", modality, " ".join(kept), object_start


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


def _empty() -> dict[str, list[Any]]:
    return {"statements": [], "relations": [], "residuals": []}


class _Reading:
    """The working state of one `read_limitations` call: the context, the roster, the frame and what was read."""

    def __init__(
        self,
        context: Context,
        roster: Roster,
        structure: CardStructure,
        readings: ContextReading,
    ) -> None:
        self.context = context
        self.roster = roster
        self.structure = structure
        self.readings = readings
        self.frame = frame_of(structure, readings, roster, context)
        self.out = _empty()
        self._count: dict[str, int] = {}

    def bind(self, mention: str) -> Binding:
        return bind_subject(mention, self.roster, self.frame)

    def observation(self, unit: Unit) -> Observation:
        return self.structure.observations[unit.block]

    def _ordinal(self, kind: str, unit: Unit) -> int:
        key = f"{kind}:{unit.id}"
        number = self._count.get(key, 0)
        self._count[key] = number + 1
        return number

    def emit(
        self,
        kind: str,
        unit: Unit,
        binding: Binding,
        mention: tuple[int, int] | None,
        literal: Literal,
        span: tuple[int, int],
        term: tuple[str, tuple[int, int], str],
        rule: str,
    ) -> None:
        """One reading: a statement and its relation when the subject is bound, a PARTIAL relation and a residual when not.

        `span` and every range are ranges of the unit's block's visible text. `term` is the exact literal operand:
        its text, its range and its role. `literal.subject` is replaced by the bound participant's id.
        """
        number = self._ordinal(kind, unit)
        proof = Provenance(EvidenceType.MODEL_CARD, unit.id, FAMILY)
        used = Rule(f"{FAMILY}:{rule}", RULE_VERSION, (self.context.id,), (f"binding:{binding.rule}",))
        relation_id = f"r:{kind}:{unit.id}:{number}"
        text, term_span, role = term
        literal_operand = Operand("TERM", text=text, span=term_span, role=role)
        if binding.standing == UNRESOLVED:
            where = mention if mention is not None else (span[0], span[0])
            reference = Operand("REFERENCE", span=where, expected="artifact", candidates=binding.candidates, role="subject")
            self.out["relations"].append(
                Relation(relation_id, unit.id, kind, (reference, literal_operand), "PARTIAL", used, span, self.context.id, (proof,))
            )
            verbatim = self.observation(unit).text[span[0] : span[1]]
            self.out["residuals"].append(
                Residual(
                    f"x:{kind}:{unit.id}:{number}",
                    unit.id,
                    FAMILY,
                    binding.reason,
                    span,
                    verbatim,
                    self.context.id,
                    relation_id,
                    binding.candidates,
                    (proof,),
                )
            )
            return
        explicit = binding.standing == "EXPLICIT" and self.context.standing == "EXPLICIT"
        standing = Standing(Status.KNOWN if explicit else Status.INTERPOLATED, Resolution.RESOLVED, (proof,))
        statement_id = f"s:{kind}:{unit.id}:{number}"
        body = Literal(
            binding.participant,
            literal.predicate,
            literal.value,
            literal.polarity,
            (proof,),
            literal.modality,
            literal.attribution,
            literal.condition,
        )
        self.out["statements"].append(Statement(statement_id, unit.id, body, used, span, standing, binding.scope))
        statement_operand = Operand("STATEMENT", ref=statement_id, role="claim")
        self.out["relations"].append(
            Relation(relation_id, unit.id, kind, (statement_operand, literal_operand), "READ", used, span, self.context.id, (proof,))
        )

    def residual(self, kind: str, unit: Unit, reason: str, span: tuple[int, int]) -> None:
        number = self._ordinal(f"{kind}-residual", unit)
        proof = Provenance(EvidenceType.MODEL_CARD, unit.id, FAMILY)
        verbatim = self.observation(unit).text[span[0] : span[1]]
        self.out["residuals"].append(
            Residual(f"x:{kind}:{unit.id}:u{number}", unit.id, FAMILY, reason, span, verbatim, self.context.id, "", (), (proof,))
        )


def _credits(context: Context, readings: ContextReading) -> bool:
    """Whether the context is boilerplate: its purpose, or the purpose of a section around it, is CREDITS."""
    chain = [context, *(readings.context(ident) for ident in context.enclosing)]
    return any(item is not None and item.purpose == "CREDITS" for item in chain)


def _heading(reading: _Reading) -> str:
    """The lower-case heading of the section that governs the context: its own introducer, else the nearest section's."""
    chain = [reading.context, *(reading.readings.context(ident) for ident in reversed(reading.context.enclosing))]
    for item in chain:
        if item is None or item.kind not in _SECTION_KINDS or not item.introducer:
            continue
        anchor = item.introducer[0]
        text = reading.structure.observations[anchor.block].text[anchor.span[0] : anchor.span[1]]
        return " ".join(text.strip(_MARKS).rstrip(":").casefold().split())
    return ""


def read_limitations(
    context: Context,
    *,
    roster: Roster,
    observations: CardStructure,
    readings: ContextReading | None = None,
) -> dict[str, list[Any]]:
    """Read the limitations and provenance disclosed inside `context`.

    Returns `{"statements": [...], "relations": [...], "residuals": [...]}`. A context that discloses neither
    function, or is boilerplate (CREDITS), reads as empty. The reading is deterministic and offline.
    """
    structure = observations
    found = readings if readings is not None else read_contexts(structure, roster.this_model.designation or None)
    functions = context.functions
    limitation = "LIMITATIONS" in functions
    provenance = "PROVENANCE" in functions
    if not (limitation or provenance) or _credits(context, found):
        return _empty()
    reading = _Reading(context, roster, structure, found)
    units = [unit for unit in found.units_in(context.id) if unit.kind not in _SKIPPED_UNITS]
    if limitation:
        for unit in units:
            if unit.kind == "BODY":
                _read_limitation(reading, unit, only_cued=len(functions) > 1)
    if provenance:
        _read_provenance(reading, units, singleton=len(functions) == 1)
    return reading.out


# ---------------------------------------------------------------------------------------------------
# limited_by
# ---------------------------------------------------------------------------------------------------


def _read_limitation(reading: _Reading, unit: Unit, *, only_cued: bool) -> None:
    text = unit.text
    stripped = text.strip()
    if _is_placeholder(stripped) or stripped.endswith(":"):
        return
    if only_cued and _LIMITATION_CUE.search(text) is None:
        return
    base = unit.span[0]
    if _POINTER.match(stripped):
        reading.residual("limited_by", unit, "UNREAD_LITERAL", unit.span)
        return
    clause = _read_clause(text, reading.roster, reading.frame)
    if clause is None:
        return
    mention = None if clause.mention is None else (base + clause.mention[0], base + clause.mention[1])
    words = text[clause.mention[0] : clause.mention[1]] if clause.mention else "the model"
    binding = reading.bind(words)
    literal_span = (base + clause.literal[0], base + clause.literal[1])
    claim = Literal("", clause.predicate, clause.value, clause.polarity, (), clause.modality, clause.attribution, clause.condition)
    spoken = text[clause.literal[0] : clause.literal[1]]
    whole = (mention[0] if mention else literal_span[0], literal_span[1])
    reading.emit("limited_by", unit, binding, mention, claim, whole, (spoken, literal_span, "literal"), "limitation-clause")


# ---------------------------------------------------------------------------------------------------
# developed_by and cites
# ---------------------------------------------------------------------------------------------------


def _read_provenance(reading: _Reading, units: list[Unit], *, singleton: bool) -> None:
    heading = _heading(reading)
    authors = heading in _AUTHOR_HEADINGS
    citing = singleton and not authors and (reading.context.purpose == "CITATION" or _CITE_HEADING.search(heading) is not None)
    credited: set[str] = set()
    for unit in units:
        if unit.kind == "BODY" and _read_agents(reading, unit):
            credited.add(unit.id)
    if authors:
        _read_authors(reading, [unit for unit in units if unit.id not in credited and unit.kind == "BODY"])
    elif citing:
        _read_citations(reading, [unit for unit in units if unit.id not in credited], heading)


def _agents_in(reading: _Reading, unit: Unit) -> list[tuple[str, tuple[int, int], str]]:
    """The roster's developers whose anchors lie in this unit: (their text, its range, their role)."""
    observation = reading.observation(unit)
    found: list[tuple[str, tuple[int, int], str]] = []
    for agent in reading.roster.of_kind("AGENT"):
        for basis in agent.bases:
            if basis.relationship != "developed_by":
                continue
            for anchor in basis.anchors:
                if anchor.block != unit.block or not (unit.span[0] <= anchor.span[0] and anchor.span[1] <= unit.span[1]):
                    continue
                low, high = anchor.span
                while low < high and observation.text[low] in _MARKS + ":":
                    low += 1
                while high > low and observation.text[high - 1] in _MARKS + ".,:;":
                    high -= 1
                if low < high:
                    found.append((observation.text[low:high], (low, high), agent.role or "developer"))
    return sorted(set(found), key=lambda item: item[1])


def _read_agents(reading: _Reading, unit: Unit) -> bool:
    """`developed_by` for each roster developer anchored in the unit. True when the unit held one."""
    agents = _agents_in(reading, unit)
    if not agents:
        return False
    cue = announced(unit.text, ("PROVENANCE",))
    subject = ""
    mention: tuple[int, int] | None = None
    if cue is not None:
        spoken = _AUXILIARIES.sub("", unit.text[: cue.cue[0]].rstrip())
        if spoken.strip():
            subject = spoken.strip()
            mention = (unit.span[0], unit.span[0] + len(spoken))
    binding = reading.bind(subject or "this model")
    for text, span, role in agents:
        claim = Literal("", "developed_by", text, "positive")
        whole = (unit.span[0], span[1]) if mention else span
        reading.emit("developed_by", unit, binding, mention, claim, whole, (text, span, role), "developed-by-roster")
    return True


def _item_groups(units: list[Unit]) -> list[list[Unit]]:
    """The units grouped by the list item they belong to; a unit outside an item stands alone."""
    groups: list[list[Unit]] = []
    for unit in units:
        if unit.kind != "BODY":
            groups.append([unit])
        elif groups and unit.item is not None and groups[-1][0].item == unit.item and groups[-1][0].kind == "BODY":
            groups[-1].append(unit)
        else:
            groups.append([unit])
    return groups


def _read_authors(reading: _Reading, units: list[Unit]) -> None:
    """Items under an authors heading: `developed_by`, role "author", the item as written."""
    binding = reading.bind("this model")
    for group in _item_groups(units):
        first, last = group[0], group[-1]
        if first.item is None:
            continue
        text = reading.observation(first).text
        low, high = _strip(text, first.span[0], last.span[1])
        if low >= high or _is_placeholder(text[low:high]):
            continue
        claim = Literal("", "developed_by", text[low:high], "positive")
        reading.emit("developed_by", first, binding, None, claim, (low, high), (text[low:high], (low, high), "author"), "developed-by-authors")


def _read_citations(reading: _Reading, units: list[Unit], heading: str) -> None:
    binding = reading.bind("this model")
    listed = _REFERENCES_HEADING.search(heading) is not None
    for group in _item_groups(units):
        first = group[0]
        if first.kind == "CODE":
            _read_bibtex(reading, first, binding)
        elif first.kind == "BODY":
            _read_cited_prose(reading, group, binding, listed)


def _brace_close(text: str, opening: int) -> int:
    """The index just past the brace that closes the one at `opening`, or the end of the text."""
    depth = 0
    for position in range(opening, len(text)):
        depth += {"{": 1, "}": -1}.get(text[position], 0)
        if depth == 0:
            return position + 1
    return len(text)


def _bib_title(body: str) -> str:
    found = _TITLE_FIELD.search(body)
    if found is None or found.end() >= len(body):
        return ""
    start = found.end()
    if body[start] == "{":
        raw = body[start + 1 : _brace_close(body, start) - 1]
    elif body[start] == '"':
        end = body.find('"', start + 1)
        raw = body[start + 1 : end if end >= 0 else len(body)]
    else:
        raw = re.split(r"[,}]", body[start:], maxsplit=1)[0]
    return " ".join(raw.replace("{", "").replace("}", "").split())


def _read_bibtex(reading: _Reading, unit: Unit, binding: Binding) -> None:
    text = reading.observation(unit).text
    for entry in _BIB_ENTRY.finditer(text, unit.span[0], unit.span[1]):
        if entry.group("type").lower() in _BIB_SKIPPED:
            continue
        opening = text.index("{", entry.start())
        end = _brace_close(text, opening)
        title = _bib_title(text[opening + 1 : end - 1]) or entry.group("key")
        if not title:
            continue
        claim = Literal("", "cites", title, "positive")
        span = (entry.start(), end)
        reading.emit("cites", unit, binding, None, claim, span, (title, span, "work"), "cites-bibtex")


def _cited_value(text: str, hrefs: list[str]) -> str:
    """The literal a citation item gives: its text, or its scholarly link when the text only labels the link."""
    if hrefs and text.strip(_MARKS + ".").casefold() in _GENERIC_LINK_TEXT:
        return hrefs[0]
    return text


def _read_cited_prose(reading: _Reading, group: list[Unit], binding: Binding, listed: bool) -> None:
    first, last = group[0], group[-1]
    observation = reading.observation(first)
    low, high = _strip(observation.text, first.span[0], last.span[1])
    text = observation.text[low:high]
    if low >= high or _is_placeholder(text) or any(_CITE_ASK.search(unit.text) for unit in group):
        return
    hrefs = [
        piece.href
        for piece in observation.pieces
        if piece.href is not None and piece.span[0] < high and low < piece.span[1] and _SCHOLARLY_HOST.search(piece.href)
    ]
    found = _ARXIV_ID.search(text)
    if listed and first.item is not None:
        value = _cited_value(text, hrefs)
        span = (low, high)
    elif hrefs:
        link = next(p for p in observation.pieces if p.href == hrefs[0] and p.span[0] < high and low < p.span[1])
        span = link.span
        value = _cited_value(observation.text[span[0] : span[1]].strip(), hrefs)
    elif found is not None:
        value, span = found.group(0), (low + found.start(), low + found.end())
    else:
        reading.residual("cites", first, "UNREAD_LITERAL", (low, high))
        return
    claim = Literal("", "cites", value, "positive")
    reading.emit("cites", first, binding, None, claim, span, (value, span, "work"), "cites-citation")


__all__ = ["FAMILY", "read_limitations"]
