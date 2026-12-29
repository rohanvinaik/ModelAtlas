r"""Training: what a card says about how its model was trained, and by whom (topology §3 TRAINING, the F3c reader).

`read_training(context, *, roster, observations, frame=None)` reads ONE contextual object (`units.Context`) of a
card and returns `{"statements": [...], "relations": [...], "residuals": [...]}`, the card's analogue of the Story
Engine's `empty_read()`. It is the training channel of the semantic reader: it carries over the mechanism of the
Story Engine's channel readers (a governing predicate that a heading, a lead-in or an introducing sentence supplies
to the members of a list; role-first, open operands; the unread kept as a typed residual) and replaces their
the source domain's grammar with the grammar of a card's training disclosures. It reads grammar and structure; it holds no list of
datasets, tools, methods or organisations, and no operand is ever looked up.

What it reads. Two artifact relationships, `trained_on` (the data) and `trained_by` (the actor and the method), and
the derivation a training procedure may also be: `finetuned_from` / `derived_from` (a parent). Each is one
`Statement` (the claim, with its independent dimensions) and one `Relation` of that kind. A procedure that names its
parent ("post-trained Qwen3-8B", "fine-tuned from X") is recorded as BOTH relations, the training one
(`trained_by`, role `method`) and the derivation one, and the two are never collapsed.

Constructions (the closed grammar):

1. A clause on a training verb (`train`, `post-train`, `pre-train`, `fine-tune`, `instruction-tune`, `distill` and
   their inflections). Its subject is read from the voice: passive ("X was trained on Y"), reduced passive
   ("X, fine-tuned on Y"), active ("We trained X on Y": the agent is the actor and X the subject), and the
   participle that modifies a named model ("a post-trained Qwen3-8B model": that model is derived). A coordinated
   verb takes the subject of the one before it ("pre-trained on A and then fine-tuned on B").
2. The prepositional slots after the verb, typed role-first by the preposition and the operand's shape: `on` the data;
   `on top of` and (after a tuning verb) `from` the parent; `by` the actor (or, before a gerund, the method); `with`,
   `using`, `via` the data when the operand's head noun is a data noun, the actor when it names an established
   agent, otherwise the method. An operand that starts with a number is a quantity and stays an `UNREAD_LITERAL`
   residual; a pronoun operand ("trained on it") is an `UNRESOLVED_REFERENCE`. The operand is the source's own text,
   cut at commas and at "and" (not inside "mixture of A and B"), at a trailing parenthesis, and before a reduced
   relative clause ("trajectories produced using X" is the data `trajectories`).
3. A governing predicate over a list: a heading or lead-in naming the data ("Training data", "Trained on:"), or an
   introducing sentence ("The model was trained on the following:"), gives each item (or the lead-in's value) the
   predicate; the item is the operand, whole, whatever it is. An item that is itself a clause is read as one.
4. The YAML front matter's `datasets`.

Dimensions. Polarity (`not`, `never`), modality (`can`/`may` possible; `will` planned; `must` necessary;
`should` recommended), attribution (`according to X`) and condition (a trailing `only when`/`if`/`unless` clause,
the source's own text) are read separately. "Can be fine-tuned" is a possibility of further training, not a
`trained_by`: a procedure is recorded as a method only when it is asserted, and a possible/planned/necessary use
with no operand is read as nothing.

Subject. Every statement's subject is bound by `binding.bind_subject` and never assumed. A mention that is bare
("the model") in a card whose section is headed by the disclosed model's own designation speaks for it (a synthesized
`Frame`, rule "heading-voice"). For a derivation, the model that is the operand cannot be its own parent: a bare
mention left ambiguous between the disclosed model and its parent resolves to the one that is not the operand
(SUPPORTED, rule "elimination"). Whatever still does not bind keeps its operand as a PARTIAL relation with a
REFERENCE operand, and a residual (`UNRESOLVED_REFERENCE` with the surviving candidates, or `UNRESOLVED_SUBJECT`).
"We" (the authors) resolves to the card's one `developed_by` agent, else to a residual. Nothing is inherited from a
parent along a derivation.

Not read here: tables and code fences (a governed table is left as an `UNREAD_LITERAL` residual), hyperparameters,
and a property of the training run (a duration, a token count). A statement's `span` is the operand's range in the
block's visible text, and `source_ref` is `block:<n>`.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `yaml`, `contract`,
`standing` and the card modules `binding`, `observations`, `participants`, `relations`, `sections`, `statement` and
`units`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import yaml

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject
from .observations import Observation
from .participants import Roster
from .relations import Operand, Relation, Residual
from .sections import UNRESOLVED
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .units import Context, sentence_cuts

FAMILY = "training"
"""The reading family this module is; the `family` of every residual it makes."""

EXTRACTOR = "card_reader:training:1"
RULE_ID = "training_reader"
RULE_VERSION = "1"

Reading = dict[str, list[Any]]

_DERIVING = frozenset({"finetuned_from", "derived_from"})
_TRAINING_FUNCTIONS = frozenset({"TRAINING", "DERIVATION"})
_SECTION_KINDS = frozenset({"NATIVE_SECTION", "STYLED_SECTION"})
_PROSE_KINDS = frozenset({"PROSE", "QUOTE"})


def empty_read() -> Reading:
    """The empty reading: the Story Engine's `empty_read()` for a card."""
    return {"statements": [], "relations": [], "residuals": []}


# ---------------------------------------------------------------------------------------------------
# Closed grammar
# ---------------------------------------------------------------------------------------------------

_VERB = re.compile(
    r"(?<![\w-])(?P<verb>"
    r"(?:(?:post|pre|re|further|continued|continual)[- ]?)?train(?:ed|s)?"
    r"|(?:(?:post|pre|re|further|continued|continual)[- ]?)?training(?=\s+(?:on|with|using|from|via)\b)"
    r"|(?:fine|instruction|chat|preference)[- ]?tun(?:e|ed|es)"
    r"|(?:fine|instruction|chat|preference)[- ]?tuning(?=\s+(?:on|with|using|from|via)\b)"
    r"|distill(?:ed|s)?"
    r")(?![\w-])",
    re.IGNORECASE,
)
_AUX_WORDS = (
    "can|could|may|might|should|must|will|would|shall|has|have|had|is|are|was|were|be|been|being|get|gets|got|"
    "do|does|did|not|never|also|then|first|only|fully|originally|extensively|recently|currently|already|"
    "previously|just|still|always|ever|now|later|soon|initially|subsequently|additionally|simply|newly|"
    "specifically|actually"
)
_CHAIN = re.compile(rf"(?:(?:\b(?:{_AUX_WORDS})\b|n['\u2019]t|,)\s*)+\Z", re.IGNORECASE)
_PASSIVE_WORDS = frozenset({"is", "are", "was", "were", "be", "been", "being", "get", "gets", "got"})
_NEGATION = re.compile(r"\b(?:not|never|no longer)\b|n['\u2019]t", re.IGNORECASE)
_MODALS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("planned", re.compile(r"\b(?:will|shall|(?:plan(?:s|ned)?|intend(?:s|ed)?|going|expected|about)\s+to)\b", re.IGNORECASE)),
    ("necessary", re.compile(r"\b(?:must|(?:need|needs|needed|has|have|required)\s+to)\b", re.IGNORECASE)),
    ("recommended", re.compile(r"\b(?:should|ought to|recommend(?:ed|s)?\s+(?:to\s+)?)", re.IGNORECASE)),
    ("possible", re.compile(r"\b(?:can|could|may|might)\b", re.IGNORECASE)),
)
_MODAL_WINDOW = 48
_SUBJECT_BREAK = re.compile(
    r"[;:]\s*|\s(?:because|since|while|whereas|although|though|but|after|before|when|if|unless)\s+",
    re.IGNORECASE,
)
_COPULA = re.compile(r"\b(?:is|are|was|were)\b", re.IGNORECASE)
_KIND_NOUN = r"(?:model|version|merge|quant\w*|fine-?tune\w*|checkpoint|release|variant|adapter|build)"
_KIND_SENTENCE = re.compile(rf"\b(?:an?|the)\b.*\b{_KIND_NOUN}\b", re.IGNORECASE)
_RELATIVE = re.compile(r"\s+(?:that|which|who)\s*\Z", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"(?:^|[\s,;:])(?:we|i|our (?:team|lab|group)|the authors|the team)\s*\Z", re.IGNORECASE)
_DETERMINER = re.compile(r"(?:the|an?)\s+", re.IGNORECASE)
_DEIXIS_NP = re.compile(
    r"(?:this|our)\s+(?:[\w.\-+/]+\s+){0,3}?(?P<head>model|repo|repository|checkpoint|release|version|quant|"
    r"quantization|merge|adapter|fine-?tune|variant)",
    re.IGNORECASE,
)
_TRAILING_HEAD = re.compile(r"\s+(?:model|checkpoint|release|version|variant)\Z", re.IGNORECASE)
_MARKERS = re.compile(r"\b(?P<marker>on top of|on|upon|over|with|using|via|through|by|from)\b", re.IGNORECASE)
_BOUNDARY = re.compile(
    r"\b(?:for|in|at|to|during|since|because|while|whereas|which|where|when|until|after|before|than|into)\b|[;:]",
    re.IGNORECASE,
)
_CONDITION = re.compile(r"\b(?:only\s+)?(?:when|if|unless|provided that|as long as)\b", re.IGNORECASE)
_ACCORDING_LEAD = re.compile(r"\s*according to (?P<who>[^,]+),\s*", re.IGNORECASE)
_ACCORDING_TAIL = re.compile(r",?\s*according to (?P<who>[^,.;]+?)\s*[.!?]?\s*\Z", re.IGNORECASE)
_ADVERBIAL_PATIENT = re.compile(
    r"(?:\w+ly|faster|slower|longer|more|less|again|well|further|also|then|first|only|not|never)\b",
    re.IGNORECASE,
)
_NAME_TOKEN = re.compile(r"[A-Za-z0-9][\w.\-/:]*")
_HEAD_NOUNS = frozenset({"model", "checkpoint", "variant", "version", "release", "build", "merge", "adapter", "copy"})
_PREPOSITION_BEFORE = re.compile(
    r"\b(?:of|from|on|with|using|over|than|by|to|as|into|for|upon|via)\s+(?:(?:an?|the|this|that|its|their|our|"
    r"some|small|large|tiny|base|new|\w+,?)\s*){0,4}\Z",
    re.IGNORECASE,
)
_PARTICIPLE_CUT = re.compile(
    r"(?<=\s)(?:\w+(?:ed|en)|made|built|run)(?=\s+(?:using|with|by|from|via|through|in|on|for|at|to)\b)",
    re.IGNORECASE,
)
_PRONOUNS = frozenset({"it", "this", "that", "these", "those", "them", "the same", "same", "such", "which"})
_PLACEHOLDER = re.compile(
    r"(?:(?:the\s+)?following\b.*|(?:as\s+)?follows|(?:the\s+)?(?:\w+\s+)?(?:listed\s+)?below|these|those|"
    r"(?:the\s+)?(?:data)?sets?\s+(?:listed|below))\Z",
    re.IGNORECASE,
)
_NOT_AN_OPERAND = frozenset({"scratch", "the ground up", "random initialization", "random initialisation", "zero"})
_DATA_NOUNS = frozenset(
    {
        "data",
        "dataset",
        "datasets",
        "corpus",
        "corpora",
        "set",
        "sets",
        "mixture",
        "mix",
        "samples",
        "examples",
        "instructions",
        "conversations",
        "trajectories",
        "pairs",
        "prompts",
        "texts",
        "documents",
        "annotations",
        "demonstrations",
        "transcripts",
    }
)
_PLACEHOLDER_VALUES = frozenset(
    {"", "none", "n/a", "na", "tbd", "unknown", "-", "null", "~", "more information needed", "to be added"}
)
_LABEL_NOISE = re.compile(r"[`*_:\u2013\u2014]+")
_LEAD = re.compile(r"(?P<label>[^:\n]{1,60}?)\s*:\s+\S")
_ITEM_CUT = re.compile(r"\s[\u2013\u2014-]\s|:\s|\s\(")
_SEPARATOR = re.compile(r"\s*(?:,|;|\s&\s|\s\+\s|\bplus\b|\bas well as\b)\s*|\s+and\s+", re.IGNORECASE)

_STAGE = r"(?:(?:pre|post|re)[- ]?training|fine[- ]?tuning|instruction[- ]?tuning|sft|rlhf|dpo|alignment|training)"
_DATA_NOUN = r"(?:data(?:[- ]?sets?|[- ]?sources?|[- ]?mix(?:ture)?)?|datasets?|corp(?:us|ora)|mixtures?|sets?|samples)"
_TRAINED = r"(?:(?:post|pre|re)[- ]?trained|trained|fine[- ]?tuned|finetuned|instruction[- ]?tuned|distilled)"
_TUNED = r"(?:post[- ]?trained|fine[- ]?tuned|finetuned|instruction[- ]?tuned|distilled)"
# A heading or lead-in label -> the preposition slot it governs (typed by `_typed` like any slot).
_LABELS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern, re.IGNORECASE), slot)
    for pattern, slot in (
        (rf"(?:{_STAGE}\s+{_DATA_NOUN}|data(?:sets?)?|datasets?(?: used)?|data sources?)", "on"),
        (rf"{_TRAINED}\s+on", "on"),
        (rf"{_TRAINED}\s+(?:with|using)", "with"),
        (rf"{_TRAINED}\s+by", "by"),
        (rf"{_STAGE}\s+(?:method|technique|recipe|approach|framework|algorithm)s?", "method"),
        (rf"{_TUNED}\s+from(?:\s+model)?", "from"),
    )
)

DEFAULT_RULE = Rule(RULE_ID, RULE_VERSION)


# ---------------------------------------------------------------------------------------------------
# The record of a clause
# ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Part:
    """One reading of a clause: its relationship `kind`, the operand `role`, the literal and its range."""

    kind: str
    role: str
    literal: str
    span: tuple[int, int]
    construction: str


@dataclass
class _Clause:
    """One clause, before its subject is bound."""

    block: int
    sentence: tuple[int, int]
    mention: str = ""
    mention_span: tuple[int, int] | None = None
    polarity: str = "positive"
    modality: str = ASSERTED
    attribution: str = DEFAULT_ATTRIBUTION
    condition: str = ""
    parts: list[_Part] = field(default_factory=list)
    open_slots: list[str] = field(default_factory=list)
    first_person: tuple[str, tuple[int, int]] | None = None
    procedure: _Part | None = None


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and (text[start].isspace() or text[start] in ":*_`\"'"):
        start += 1
    while end > start and (text[end - 1].isspace() or text[end - 1] in ".,;:*_`\"'"):
        end -= 1
    return start, end


def _placeholder_value(text: str) -> bool:
    folded = text.strip().strip("[]()*_` ").strip(".").casefold()
    return folded in _PLACEHOLDER_VALUES or folded.startswith("more information")


def _mask(text: str) -> str:
    """`text` with the inside of every parenthesis blanked (same length), so that no separator inside one cuts."""
    out: list[str] = []
    depth = 0
    for char in text:
        if char == "(":
            depth += 1
        out.append(" " if depth else char)
        if char == ")" and depth:
            depth -= 1
    return "".join(out)


def _operands(text: str, start: int, end: int) -> list[tuple[str, tuple[int, int]]]:
    """The operands in `text[start:end]`: each a literal of the source with its range.

    Cut at commas, semicolons, ampersands, "plus" and "and" (not inside a segment that holds " of "), the trailing
    parenthesis of an operand dropped, a leading "and"/"or" and the edge punctuation trimmed.
    """
    masked = _mask(text[start:end])
    found: list[tuple[str, tuple[int, int]]] = []
    for low, high in _segments(masked):
        low, high = _trim(text, start + low, start + high)
        piece = text[low:high]
        lead = re.match(r"(?:and|or|plus)\s+", piece, re.IGNORECASE)
        if lead:
            low = _trim(text, low + lead.end(), high)[0]
            piece = text[low:high]
        paren = piece.find(" (")
        if paren > 0:
            high = _trim(text, low, low + paren)[1]
            piece = text[low:high]
        if piece and any(ch.isalnum() for ch in piece) and not _placeholder_value(piece):
            found.append((piece, (low, high)))
    return found


def _segments(masked: str) -> list[tuple[int, int]]:
    """The ranges of `masked` between its separators; "and" separates only where the comma segment has no " of "."""
    out: list[tuple[int, int]] = []
    low = 0
    for hard in [*re.finditer(r"\s*[,;]\s*", masked), None]:
        high = len(masked) if hard is None else hard.start()
        chunk = masked[low:high]
        if " of " in chunk.casefold():
            out.append((low, high))
        else:
            cursor = low
            for soft in re.finditer(r"\s+(?:and|&|\+|plus|as well as)\s+", chunk, re.IGNORECASE):
                out.append((cursor, low + soft.start()))
                cursor = low + soft.end()
            out.append((cursor, high))
        if hard is not None:
            low = hard.end()
    return out


def _typed(slot: str, literal: str, roster: Roster, deriving: bool) -> tuple[str, str]:
    """The (kind, role) a slot gives an operand, read role-first; ("", why) when it gives none.

    `slot` is the preposition ("on", "on top of", "from", "with", "using", "via", "through", "by") or "method".
    `why` is "quantity", "pronoun" or "unusable".
    """
    folded = literal.casefold().strip()
    if folded in _NOT_AN_OPERAND:
        return "", "unusable"
    if folded in _PRONOUNS or folded.startswith(("the same ", "such ")):
        return "", "pronoun"
    if folded[:1].isdigit() or re.match(r"[~<>≈]?\s?\d", folded):
        return "", "quantity"
    if slot == "on top of":
        return "finetuned_from", "parent"
    if slot == "from":
        return ("finetuned_from" if deriving else ""), "parent" if deriving else "unusable"
    if slot in {"on", "upon", "over"}:
        return "trained_on", "dataset"
    if slot == "method":
        return "trained_by", "method"
    last = re.findall(r"[A-Za-z]+", folded)[-1:] or [""]
    if slot == "by":
        return ("trained_by", "method") if folded.split()[0].endswith("ing") else ("trained_by", "actor")
    if slot in {"with", "using", "via", "through"}:
        if last[0] in _DATA_NOUNS:
            return "trained_on", "dataset"
        if roster.find(literal) and any(p.kind == "AGENT" for p in roster.find(literal)):
            return "trained_by", "actor"
        return "trained_by", "method"
    return "", "unusable"


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


def read_training(
    context: Context,
    *,
    roster: Roster,
    observations: Sequence[Observation],
    frame: Frame | None = None,
) -> Reading:
    """The training reading of one contextual object.

    `observations` are the card's (`CardStructure.observations`), indexed by block; `roster` is the card's
    participants (`participants.read_participants`); `frame` is the participant the context's section sets its text
    aside for (`binding.frame_of`), or None. A context whose functions name neither TRAINING nor DERIVATION reads as
    nothing. The reading is deterministic and total.
    """
    if not _TRAINING_FUNCTIONS & set(context.functions):
        return empty_read()
    reader = _Reader(context, roster, tuple(observations), frame or _voice(context, roster, observations))
    reader.run()
    return reader.result()


def _heading_of(ident: str, observations: Sequence[Observation]) -> str:
    """The text of the heading of the section with this id (`section:<n>`, `styled-section:<n>`), or ''."""
    head, _, number = ident.rpartition(":")
    if head not in {"section", "styled-section"} or not number.isdigit() or int(number) >= len(observations):
        return ""
    return observations[int(number)].text


def _voice(context: Context, roster: Roster, observations: Sequence[Observation]) -> Frame | None:
    """The disclosed model's own voice: the nearest section headed by a participant's designation, when it is
    the disclosed model's. A text under such a heading speaks of that model, so a bare "the model" there is it."""
    chain = [*reversed(context.enclosing)]
    if context.kind in _SECTION_KINDS:
        chain.insert(0, context.id)
    for ident in chain:
        heading = _heading_of(ident, observations)
        named = roster.find(heading) if heading else ()
        if named:
            this = roster.this_model
            return Frame(this.id, ident, "heading-voice") if len(named) == 1 and named[0].id == this.id else None
    return None


class _Reader:
    def __init__(self, context: Context, roster: Roster, observations: tuple[Observation, ...], frame: Frame | None):
        self.context = context
        self.roster = roster
        self.observations = observations
        self.frame = frame
        self._statements: dict[str, Statement] = {}
        self._relations: dict[str, Relation] = {}
        self._residuals: dict[str, Residual] = {}

    def result(self) -> Reading:
        return {
            "statements": list(self._statements.values()),
            "relations": list(self._relations.values()),
            "residuals": list(self._residuals.values()),
        }

    # -- dispatch ---------------------------------------------------------------------------------

    def run(self) -> None:
        kind = self.context.kind
        if kind == "FRONT_MATTER":
            self._front_matter()
        elif kind == "LOCAL_SENTENCE":
            anchor = self.context.local_span
            if anchor is not None and anchor.block < len(self.observations):
                self._sentence(anchor.block, *anchor.span, next_is_list=False)
        elif kind == "ITEM_INTRODUCTION":
            self._lead_in_item()
        elif kind in {"LIST", "LIST_RUN"}:
            self._list()
        elif kind == "TABLE":
            self._table()
        elif kind in _SECTION_KINDS:
            self._section()

    # -- front matter -----------------------------------------------------------------------------

    def _front_matter(self) -> None:
        block = self.context.extent[0]
        observation = self.observations[block]
        try:
            data = yaml.load(observation.text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return
        if not isinstance(data, dict):
            return
        raw = data.get("datasets")
        values = [item.strip() for item in (raw if isinstance(raw, list) else [raw]) if isinstance(item, str)]
        for value in values:
            if not value or _placeholder_value(value):
                continue
            found = observation.text.find(value)
            span = (found, found + len(value)) if found >= 0 else (0, len(observation.text))
            clause = _Clause(block, (0, len(observation.text)), mention="this model")
            clause.parts.append(_Part("trained_on", "dataset", value, span, "front-matter"))
            self._commit(clause, EvidenceType.DATASETS)

    # -- sections and sentences -------------------------------------------------------------------

    def _section(self) -> None:
        start, end = self.context.extent
        for block in range(start + 1, min(end, len(self.observations))):
            observation = self.observations[block]
            if observation.kind == "HEADING":
                break
            if observation.kind not in _PROSE_KINDS:
                continue
            followed = block + 1 < len(self.observations) and self.observations[block + 1].kind == "ITEM"
            self._prose(block, followed)

    def _prose(self, block: int, next_is_list: bool) -> None:
        text = self.observations[block].text
        self._sentences(block, 0, len(text), next_is_list=next_is_list)

    def _sentences(self, block: int, start: int, end: int, *, next_is_list: bool) -> None:
        """Read `[start, end)` of a block's text one sentence at a time; only the last can introduce a list."""
        text = self.observations[block].text
        cuts = [cut for cut in sentence_cuts(self.observations[block]) if start < cut < end]
        edges = [start, *cuts, end]
        spans = [_trim(text, low, high) for low, high in zip(edges, edges[1:], strict=False)]
        spans = [span for span in spans if span[0] < span[1]]
        for number, (low, high) in enumerate(spans):
            self._sentence(block, low, high, next_is_list=next_is_list and number == len(spans) - 1)

    def _sentence(self, block: int, start: int, end: int, *, next_is_list: bool) -> None:
        text = self.observations[block].text
        lead = _LEAD.match(text[start:end])
        if lead is not None:
            label = (start + lead.start("label"), start + lead.end("label"))
            own = self._governing(text[label[0] : label[1]], block, label)
            if own is not None:
                for literal, span in _operands(text, label[1], end):
                    self._commit(self._governed(own, block, literal, span))
                return
        for clause in self._parse(block, start, end, next_is_list=next_is_list):
            self._commit(clause)

    # -- lists and lead-ins -----------------------------------------------------------------------

    def _introduction(self) -> tuple[str, tuple[int, int] | None, int]:
        """(the text that introduces the context, its range, its block) for the nearest introducer, else the
        nearest enclosing section's heading; ('', None, -1) when nothing does."""
        if self.context.introducer:
            anchor = self.context.introducer[0]
            text = self.observations[anchor.block].text[anchor.span[0] : anchor.span[1]]
            return text, anchor.span, anchor.block
        for ident in reversed(self.context.enclosing):
            heading = _heading_of(ident, self.observations)
            if heading:
                return heading, (0, len(heading)), int(ident.rpartition(":")[2])
        return "", None, -1

    def _governing(self, text: str, block: int, span: tuple[int, int] | None) -> _Clause | None:
        """The clause template a heading, lead-in or introducing sentence gives its members, or None."""
        if span is None or not text.strip():
            return None
        label = " ".join(_LABEL_NOISE.sub(" ", text).split()).casefold()
        for pattern, slot in _LABELS:
            if pattern.fullmatch(label):
                clause = _Clause(block, span)
                clause.open_slots.append(slot)
                verb = _VERB.search(text)
                if verb is not None and _procedure(verb.group("verb")):
                    where = (span[0] + verb.start(), span[0] + verb.end())
                    clause.procedure = _Part("trained_by", "method", verb.group("verb"), where, "governing-label")
                return clause
        if _VERB.search(text):
            observation = self.observations[block]
            low = observation.text.find(text)
            if low >= 0:
                for clause in self._parse(block, low, low + len(text), next_is_list=True):
                    if clause.open_slots:
                        return clause
        return None

    def _list(self) -> None:
        text, span, block = self._introduction()
        governing = self._governing(text, block, span)
        start, end = self.context.extent
        items = [
            b
            for b in range(start, min(end, len(self.observations)))
            if self.observations[b].kind == "ITEM"
        ]
        if not items:
            return
        depth = min(len(self.observations[b].item_path) for b in items)
        for item in items:
            observation = self.observations[item]
            if len(observation.item_path) != depth:
                continue
            self._item(item, governing)

    def _item(self, block: int, governing: _Clause | None) -> None:
        """One list item: its own lead-in or the list's governing predicate gives its operand; else it is a clause."""
        observation = self.observations[block]
        text = observation.text
        if governing is None:
            lead = _LEAD.match(text)
            own = self._governing(lead.group("label"), block, lead.span("label")) if lead else None
            if lead is not None and own is not None:
                self._lead_operands(block, lead.end("label"), own)
            else:
                self._sentences(block, 0, len(text), next_is_list=False)
            return
        if _VERB.search(text):
            self._sentences(block, 0, len(text), next_is_list=False)
            return
        cut = _ITEM_CUT.search(text)
        high = cut.start() if cut else len(text)
        for literal, span in _operands(text, 0, high):
            self._commit(self._governed(governing, block, literal, span))

    def _lead_operands(self, block: int, after: int, governing: _Clause) -> None:
        """The operands of a lead-in's value: the rest of the item's first sentence, read under the lead-in."""
        observation = self.observations[block]
        text = observation.text
        cuts = [cut for cut in sentence_cuts(observation) if cut > after]
        end = cuts[0] if cuts else len(text)
        for literal, span in _operands(text, after, end):
            self._commit(self._governed(governing, block, literal, span))

    def _governed(self, governing: _Clause, block: int, literal: str, span: tuple[int, int]) -> _Clause:
        clause = _Clause(
            block,
            governing.sentence,
            mention=governing.mention,
            mention_span=governing.mention_span,
            polarity=governing.polarity,
            modality=governing.modality,
            attribution=governing.attribution,
            condition=governing.condition,
            first_person=governing.first_person,
            procedure=governing.procedure,
        )
        deriving = any(s in {"from", "on top of"} for s in governing.open_slots)
        for slot in governing.open_slots:
            kind, role = _typed(slot, literal, self.roster, deriving or slot == "from")
            if kind:
                clause.parts.append(_Part(kind, role, literal, span, "governed-member"))
            else:
                self._unread(clause, role, span, literal)
        if governing.procedure is not None and clause.parts:
            clause.parts.append(governing.procedure)
        return clause

    def _lead_in_item(self) -> None:
        if not self.context.introducer:
            return
        anchor = self.context.introducer[0]
        observation = self.observations[anchor.block]
        label = observation.text[anchor.span[0] : anchor.span[1]]
        governing = self._governing(label, anchor.block, anchor.span)
        text = observation.text
        if governing is None:
            self._sentences(anchor.block, anchor.span[1], len(text), next_is_list=False)
            return
        self._lead_operands(anchor.block, anchor.span[1], governing)
        children = [
            b
            for b in range(anchor.block + 1, min(self.context.extent[1], len(self.observations)))
            if self.observations[b].kind == "ITEM"
        ]
        if children:
            depth = min(len(self.observations[b].item_path) for b in children)
            for child in children:
                if len(self.observations[child].item_path) == depth:
                    self._item(child, governing)

    def _table(self) -> None:
        text, span, block = self._introduction()
        governing = self._governing(text, block, span)
        if governing is None:
            return
        start = self.context.extent[0]
        observation = self.observations[start]
        residual = Residual(
            id=f"res:{FAMILY}:{start}:0:{len(observation.text)}:UNREAD_LITERAL",
            source_ref=f"block:{start}",
            family=FAMILY,
            reason="UNREAD_LITERAL",
            span=(0, len(observation.text)),
            source=observation.text,
            context=self.context.id,
            evidence=(self._provenance(start, (0, len(observation.text))),),
        )
        self._residuals.setdefault(residual.id, residual)

    # -- the clause grammar -----------------------------------------------------------------------

    def _parse(self, block: int, start: int, end: int, *, next_is_list: bool) -> list[_Clause]:
        text = self.observations[block].text
        attribution = DEFAULT_ATTRIBUTION
        lead = _ACCORDING_LEAD.match(text, start, end)
        if lead:
            attribution, start = lead.group("who").strip(), lead.end()
        tail = _ACCORDING_TAIL.search(text, start, end)
        if tail:
            attribution, end = tail.group("who").strip(), tail.start()
        start, end = _trim(text, start, end)
        sentence = text[start:end]
        if not sentence:
            return []
        clauses: list[_Clause] = []
        cursor = 0
        verbs = list(_VERB.finditer(sentence))
        previous: _Clause | None = None
        for index, verb in enumerate(verbs):
            limit = verbs[index + 1].start() if index + 1 < len(verbs) else len(sentence)
            limit = _before_next_verb(sentence, verb.end(), limit)
            clause = self._clause(block, start, sentence, cursor, verb, limit, previous, next_is_list)
            if clause is not None:
                clause.attribution = attribution
                clauses.append(clause)
                previous = clause
            cursor = limit
        return clauses

    def _clause(
        self,
        block: int,
        base: int,
        sentence: str,
        cursor: int,
        verb: re.Match[str],
        limit: int,
        previous: _Clause | None,
        next_is_list: bool,
    ) -> _Clause | None:
        before = sentence[cursor : verb.start()]
        body = sentence[verb.end() : limit]
        word = verb.group("verb")
        verb_span = (base + verb.start(), base + verb.end())
        clause = _Clause(block, (base, base + len(sentence)))
        chain = _CHAIN.search(before)
        chain_text = chain.group(0) if chain else ""
        window = before[-_MODAL_WINDOW:]
        clause.polarity = "negative" if _NEGATION.search(chain_text + " " + window[-24:]) else "positive"
        clause.modality = next((name for name, pattern in _MODALS if pattern.search(window)), ASSERTED)
        passive = bool(_PASSIVE_WORDS & set(re.findall(r"[a-z]+", chain_text.casefold())))
        head = before[: chain.start()] if chain else before
        deriving_verb = _derives(word)

        # The participle that modifies a named model: "a post-trained Qwen3-8B model".
        adjectival = self._adjectival(before, body, passive, word)
        if adjectival is not None:
            name, name_span = adjectival
            clause.mention = "the model"
            clause.mention_span = None
            kind = "derived_from" if word.casefold().startswith("distill") else "finetuned_from"
            if deriving_verb:
                clause.parts.append(
                    _Part(kind, "parent", name, (base + verb.end() + name_span[0], base + verb.end() + name_span[1]), "participle-modifier")
                )
                clause.procedure = _Part("trained_by", "method", word, verb_span, "participle-modifier")
                clause.parts.append(clause.procedure)
            return clause if clause.parts else None
        if re.match(rf"\s*(?:{_KIND_NOUN}|copy|build)\b", body, re.IGNORECASE):
            return None  # "a fine-tuned version of X": the derivation reader's

        appositive = before.rstrip().endswith(",") and bool(head.strip(" ,"))
        slots, patient = self._slots(sentence, verb.end(), limit, deriving_verb, appositive)
        agent = _FIRST_PERSON.search(head) if not passive else None
        if agent is not None:
            # Active voice, "We trained X on Y": the authors are the actor, the patient (when there is one) the subject.
            clause.first_person = (agent.group(0).strip(" ,;:"), (base + cursor + agent.start(), base + cursor + agent.end()))
            if patient is not None:
                clause.mention = patient[0]
                clause.mention_span = (base + patient[1][0], base + patient[1][1])
        elif previous is not None and not re.sub(r"\b(?:and|then|but)\b", "", head).strip(" ,"):
            clause.mention, clause.mention_span = previous.mention, previous.mention_span
            clause.first_person = previous.first_person
            if not _MODALS_IN(window):
                clause.modality = previous.modality
            if not _NEGATION.search(chain_text):
                clause.polarity = previous.polarity
        elif patient is not None and not passive:
            return None  # a participle that modifies a noun ("pretrained text encoders"): no clause of its own
        else:
            mention, span = _subject_np(head)
            if mention:
                clause.mention = mention
                clause.mention_span = (base + cursor + span[0], base + cursor + span[1])
        self._fill(clause, base, sentence, verb, limit, slots, word, verb_span, next_is_list, deriving_verb)
        return clause if (clause.parts or clause.open_slots or clause.first_person) else None

    def _adjectival(self, before: str, body: str, passive: bool, word: str) -> tuple[str, tuple[int, int]] | None:
        """The (name, range in `body`) of "<participle> <Name> model", or None."""
        if passive or word.casefold().endswith(("s", "ing")) or _PREPOSITION_BEFORE.search(before):
            return None
        found = re.match(r"\s+(?P<name>[A-Za-z0-9][\w.\-/:]*)\s+(?P<head>\w+)", body)
        if not found or found.group("head").casefold() not in _HEAD_NOUNS:
            return None
        name = found.group("name")
        if not (any(ch.isdigit() or ch in "-_/." for ch in name) or name[:1].isupper()):
            return None
        return name, found.span("name")

    def _slots(
        self, sentence: str, start: int, limit: int, deriving_verb: bool, appositive: bool = False
    ) -> tuple[list[tuple[str, int, int]], tuple[str, tuple[int, int]] | None]:
        """The prepositional slots of the tail `sentence[start:limit]` as (marker, operand start, operand end), and
        the patient (the text between the verb and its first slot) when there is one."""
        tail = _mask(sentence[start:limit])
        condition = _CONDITION.search(tail)
        stop = len(tail) if condition is None else condition.start()
        events: list[tuple[int, int, str]] = []
        for match in _MARKERS.finditer(tail, 0, stop):
            marker = re.sub(r"\s+", " ", match.group("marker").casefold())
            if marker == "from" and not (deriving_verb and _adverbs_only(tail[: match.start()])):
                continue
            events.append((match.start(), match.end(), marker))
        for match in _BOUNDARY.finditer(tail, 0, stop):
            events.append((match.start(), match.end(), "|"))
        events.sort()
        slots: list[tuple[str, int, int]] = []
        skip_until = -1
        for position, (low, high, marker) in enumerate(events):
            if marker == "|" or low < skip_until:
                continue
            nxt = next((ev[0] for ev in events[position + 1 :] if ev[0] >= high), stop)
            region_end = nxt
            cut = _PARTICIPLE_CUT.search(tail, high, stop)
            if cut and cut.start() < region_end:
                region_end = cut.start()
                comma = tail.find(",", region_end)
                skip_until = len(tail) if comma < 0 else comma
            if appositive:
                region_end = _close_appositive(tail, high, region_end)
            slots.append((marker, start + high, start + region_end))
        first = events[0][0] if events else stop
        segment = tail[:first]
        patient = None
        trimmed = _trim(segment, 0, len(segment))
        piece = segment[trimmed[0] : trimmed[1]]
        if piece and not piece[0].isdigit() and not _ADVERBIAL_PATIENT.match(piece):
            patient = (piece, (start + trimmed[0], start + trimmed[1]))
        return slots, patient

    def _fill(
        self,
        clause: _Clause,
        base: int,
        sentence: str,
        verb: re.Match[str],
        limit: int,
        slots: list[tuple[str, int, int]],
        word: str,
        verb_span: tuple[int, int],
        next_is_list: bool,
        deriving_verb: bool,
    ) -> None:
        tail = _mask(sentence[verb.end() : limit])
        condition = _CONDITION.search(tail)
        if condition is not None:
            low, high = _trim(sentence, verb.end() + condition.start(), limit)
            clause.condition = sentence[low:high]
        for marker, low, high in slots:
            for literal, (a, b) in _operands(sentence, low, high):
                if _PLACEHOLDER.fullmatch(literal.strip()):
                    self._open(clause, marker, base, (a, b), literal, next_is_list, deriving_verb)
                    continue
                kind, role = _typed(marker, literal, self.roster, deriving_verb)
                if kind == "finetuned_from" and word.casefold().startswith("distill"):
                    kind = "derived_from"
                if kind:
                    clause.parts.append(_Part(kind, role, literal, (base + a, base + b), "verb-slot"))
                else:
                    self._unread(clause, role, (base + a, base + b), literal)
        if clause.parts and _procedure(word) and clause.modality == ASSERTED and clause.procedure is None:
            clause.procedure = _Part("trained_by", "method", word, verb_span, "procedure-verb")
            clause.parts.append(clause.procedure)
        elif not clause.parts and not clause.open_slots and _procedure(word) and clause.modality == ASSERTED:
            clause.procedure = _Part("trained_by", "method", word, verb_span, "procedure-verb")
            clause.parts.append(clause.procedure)
        if clause.first_person is not None:
            self._first_person(clause)

    def _open(
        self,
        clause: _Clause,
        marker: str,
        base: int,
        span: tuple[int, int],
        literal: str,
        next_is_list: bool,
        deriving_verb: bool,
    ) -> None:
        """An operand that points at what follows ("the following:", "these"). A list that follows supplies it."""
        if next_is_list:
            clause.open_slots.append(marker if marker != "from" or deriving_verb else "on")
            return
        pronoun = literal.strip().casefold() in {"these", "those"}
        reason = "UNRESOLVED_REFERENCE" if pronoun else "UNRESOLVED_ATTACHMENT"
        candidates = tuple(p.id for p in self.roster.of_kind("DATASET")) if pronoun else ()
        self._residual(clause.block, (base + span[0], base + span[1]), literal, reason, candidates, relation="")

    def _first_person(self, clause: _Clause) -> None:
        """"We" is the card's one author when it names exactly one; otherwise the actor stays a residual."""
        assert clause.first_person is not None
        mention, span = clause.first_person
        authors = tuple(p for p in self.roster.of_kind("AGENT") if "developed_by" in p.relationships and p.designation)
        if len(authors) == 1:
            clause.parts.append(_Part("trained_by", "actor", authors[0].designation, span, "first-person-author"))
        else:
            reason = "UNRESOLVED_REFERENCE" if authors else "UNRESOLVED_SUBJECT"
            self._residual(clause.block, span, mention, reason, tuple(p.id for p in authors), relation="")

    def _unread(self, clause: _Clause, why: str, span: tuple[int, int], literal: str) -> None:
        """An operand the grammar warrants and cannot settle stays verbatim as a residual."""
        if why == "quantity":
            self._residual(clause.block, span, literal, "UNREAD_LITERAL", (), relation="")
        elif why == "pronoun":
            candidates = tuple(p.id for p in self.roster.of_kind("DATASET"))
            self._residual(clause.block, span, literal, "UNRESOLVED_REFERENCE", candidates, relation="")

    # -- emission ---------------------------------------------------------------------------------

    def _provenance(self, block: int, span: tuple[int, int], kind: EvidenceType = EvidenceType.MODEL_CARD) -> Provenance:
        return Provenance(kind, f"block:{block}:{span[0]}:{span[1]}", EXTRACTOR)

    def _residual(
        self,
        block: int,
        span: tuple[int, int],
        source: str,
        reason: str,
        candidates: tuple[str, ...],
        relation: str,
    ) -> None:
        residual = Residual(
            id=f"res:{FAMILY}:{block}:{span[0]}:{span[1]}:{reason}",
            source_ref=f"block:{block}",
            family=FAMILY,
            reason=reason,
            span=span,
            source=source,
            context=self.context.id,
            relation=relation,
            candidates=candidates,
            evidence=(self._provenance(block, span),),
        )
        self._residuals.setdefault(residual.id, residual)

    def _bind(self, clause: _Clause) -> Binding:
        """The subject of a clause, bound and never assumed; see the module docstring."""
        mention = clause.mention or "the model"
        found = _bind_np(mention, self.roster, self.frame)
        if found.standing == UNRESOLVED and found.rule == "bare-reference":
            operand_ids = {
                p.id for part in clause.parts if part.kind in _DERIVING for p in self.roster.find(part.literal)
            }
            left = tuple(ident for ident in found.candidates if ident not in operand_ids)
            chosen = self.roster.get(left[0]) if len(left) == 1 and operand_ids else None
            if chosen is not None:
                return Binding(mention, chosen.id, chosen.scope, "SUPPORTED", "elimination")
        return found

    def _commit(self, clause: _Clause, evidence_type: EvidenceType = EvidenceType.MODEL_CARD) -> None:
        if not clause.parts:
            return
        binding = self._bind(clause)
        made: list[Statement] = []
        for part in clause.parts:
            if binding.standing == UNRESOLVED:
                self._partial(clause, part, binding)
            else:
                made.append(self._statement(clause, part, binding, evidence_type))
        grouped: dict[tuple[str, str], list[Statement]] = {}
        for statement in made:
            body = statement.body
            assert isinstance(body, Literal)
            role = next(p.role for p in clause.parts if p.literal == body.value and p.kind == body.predicate)
            grouped.setdefault((body.predicate, role), []).append(statement)
        for (kind, role), items in grouped.items():
            if len(items) > 1 and role != "method":
                self._conjunction(clause, items)

    def _statement(self, clause: _Clause, part: _Part, binding: Binding, evidence_type: EvidenceType) -> Statement:
        ident = f"stmt:{FAMILY}:{clause.block}:{part.span[0]}:{part.span[1]}:{part.kind}"
        evidence = self._provenance(clause.block, part.span, evidence_type)
        explicit = binding.standing == "EXPLICIT"
        statement = Statement(
            id=ident,
            source_ref=f"block:{clause.block}",
            body=Literal(
                subject=binding.participant,
                predicate=part.kind,
                value=part.literal,
                polarity=clause.polarity,
                evidence=(evidence,),
                modality=clause.modality,
                attribution=clause.attribution,
                condition=clause.condition,
            ),
            rule=Rule(RULE_ID, RULE_VERSION, premises=(binding.rule,), warrants=(part.construction,)),
            span=part.span,
            standing=Standing(Status.KNOWN if explicit else Status.INTERPOLATED, Resolution.RESOLVED, (evidence,)),
            scope=binding.scope,
        )
        self._statements.setdefault(ident, statement)
        relation = Relation(
            id=f"rel:{FAMILY}:{clause.block}:{part.span[0]}:{part.span[1]}:{part.kind}",
            source_ref=f"block:{clause.block}",
            kind=part.kind,
            operands=(
                Operand("TERM", text=part.literal, span=part.span, role=part.role),
                Operand("STATEMENT", ref=ident, role="statement"),
            ),
            status="READ",
            rule=statement.rule,
            span=part.span,
            context=self.context.id,
            evidence=(evidence,),
        )
        self._relations.setdefault(relation.id, relation)
        return self._statements[ident]

    def _partial(self, clause: _Clause, part: _Part, binding: Binding) -> None:
        """A reading whose subject did not bind: the relation is PARTIAL, its subject an open REFERENCE."""
        where = clause.mention_span or clause.sentence
        relation = Relation(
            id=f"rel:{FAMILY}:{clause.block}:{part.span[0]}:{part.span[1]}:{part.kind}",
            source_ref=f"block:{clause.block}",
            kind=part.kind,
            operands=(
                Operand("REFERENCE", span=where, expected="subject", candidates=binding.candidates, role="subject"),
                Operand("TERM", text=part.literal, span=part.span, role=part.role),
            ),
            status="PARTIAL",
            rule=Rule(RULE_ID, RULE_VERSION, premises=(binding.rule,), warrants=(part.construction,)),
            span=part.span,
            context=self.context.id,
            evidence=(self._provenance(clause.block, part.span),),
        )
        self._relations.setdefault(relation.id, relation)
        text = self.observations[clause.block].text
        source = text[where[0] : where[1]] if clause.mention_span else text[clause.sentence[0] : clause.sentence[1]]
        self._residual(clause.block, where, source, binding.reason, binding.candidates, relation=relation.id)

    def _conjunction(self, clause: _Clause, items: list[Statement]) -> None:
        first = items[0].span or (0, 0)
        relation = Relation(
            id=f"rel:{FAMILY}:{clause.block}:{first[0]}:{first[1]}:CONJUNCTION",
            source_ref=f"block:{clause.block}",
            kind="CONJUNCTION",
            operands=tuple(Operand("STATEMENT", ref=item.id) for item in items),
            status="READ",
            rule=items[0].rule,
            span=first,
            context=self.context.id,
        )
        self._relations.setdefault(relation.id, relation)


# ---------------------------------------------------------------------------------------------------
# Small pure decisions
# ---------------------------------------------------------------------------------------------------


def _procedure(word: str) -> bool:
    """Whether the verb names a particular procedure (post-train, fine-tune, distill), not plain "trained"."""
    folded = word.casefold()
    return bool(re.search(r"tun|distill|^(?:post|pre|re|further|continu)", folded))


def _derives(word: str) -> bool:
    """Whether the procedure continues from a parent (so that `from` names one): tune, post-train, further-train."""
    return bool(re.search(r"tun|distill|^(?:post|further|continu)", word.casefold()))


def _MODALS_IN(window: str) -> bool:  # noqa: N802 - a predicate named for what it tests
    return any(pattern.search(window) for _, pattern in _MODALS)


def _adverbs_only(text: str) -> bool:
    """Whether `text` is empty or only adverbs ("extensively", "further"): the verb is followed directly."""
    words = re.findall(r"[A-Za-z0-9-]+", text)
    return all(_ADVERBIAL_PATIENT.fullmatch(word) for word in words)


def _close_appositive(tail: str, low: int, high: int) -> int:
    """The end of the operands of a clause an appositive comma opened ("Foo, fine-tuned on A, supports vision.").

    The clause ends at its last comma when what follows is several lower-case words with no "and": a new clause,
    not another operand."""
    comma = tail.rfind(",", low, high)
    if comma < 0:
        return high
    rest = tail[comma + 1 : high].strip()
    words = rest.split()
    if len(words) >= 2 and rest[:1].islower() and not re.search(r"\b(?:and|or|&)\b", rest, re.IGNORECASE):
        return comma
    return high


def _before_next_verb(sentence: str, start: int, limit: int) -> int:
    """`limit` pulled back over the conjunction and auxiliary words that lead into the next verb."""
    segment = sentence[start:limit]
    junk = re.search(
        r"(?:[\s,;]+(?:and|then|but|also|later|subsequently|was|were|is|are|been|being|be|has|have|had|not|never)\b|n['\u2019]t)*"
        r"[\s,;]*\Z",
        segment,
        re.IGNORECASE,
    )
    return start + (junk.start() if junk else len(segment))


def _subject_np(head: str) -> tuple[str, tuple[int, int]]:
    """The subject noun phrase of the text before a verb's auxiliaries, with its range in `head`, or ('', (0, 0)).

    Cut at the last clause break; a trailing relative pronoun dropped; around a copula the part before it
    ("Qwen3 is a model that ...": Qwen3), else the one after it. "This is a <kind of model> ..." is the card's own
    kind sentence: "this" there is the disclosed model.
    """
    cut = 0
    for found in _SUBJECT_BREAK.finditer(head):
        cut = found.end()
    low, high = cut, len(head)
    text = head[low:high]
    relative = _RELATIVE.search(text)
    if relative:
        text = text[: relative.start()]
        high = low + len(text)
    copula = _COPULA.search(text)
    if copula:
        lhs, rhs = text[: copula.start()], text[copula.end() :]
        if lhs.strip().casefold() == "this" and _KIND_SENTENCE.search(rhs):
            return "this model", (low, low + copula.start())
        if lhs.strip():
            high = low + copula.start()
        else:
            low = low + copula.end()
    start, end = _trim(head, low, high)
    return head[start:end], (start, end)


def _bind_np(mention: str, roster: Roster, frame: Frame | None) -> Binding:
    """Bind a subject noun phrase, trying it whole, as a deictic phrase, and as a bare designation."""
    text = mention.strip()
    variants = [text]
    deictic = _DEIXIS_NP.fullmatch(text)
    if deictic:
        variants.append(f"this {deictic.group('head').casefold()}")
    stripped = _DETERMINER.sub("", text, count=1) if _DETERMINER.match(text) else text
    for variant in (stripped, _TRAILING_HEAD.sub("", stripped)):
        if variant and variant not in variants:
            variants.append(variant)
    results = [bind_subject(variant, roster, frame) for variant in variants]
    for found in results:
        if found.standing != UNRESOLVED:
            return found
    return next((found for found in results if found.candidates), results[0])


__all__ = ["EXTRACTOR", "FAMILY", "Reading", "empty_read", "read_training"]
