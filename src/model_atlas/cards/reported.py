r"""Reported: what a card says was measured, held as the author's claim (topology §3 REPORTED_BEHAVIOR, §7 held-content veto).

`read_reported(context, *, roster, observations)` reads, within ONE contextual object (`units.Context`) and nowhere
else, the evaluations a card reports, and returns the uniform reader result
`{"statements": [...], "relations": [...], "residuals": [...]}`. It ports the mechanism of the Story Engine's
held-content reading (a claim the source holds, kept apart from the facts it asserts, its operands read by their
grammatical role and left open), and replaces the the source domain's grammar with the grammar of a model card's results.

What it reads. A context whose candidate functions include REPORTED_BEHAVIOR, and which `sections.section_admission`
does not censor (a CREDITS section yields nothing). `observations` are the `observations.Observation`s of the card
(or of the blocks the context governs); those outside `context.extent` are ignored, and for a local context
(`context.local_span`) only the unit's own range is read. In each observation:

- a TABLE whose model axis `participants` established (`roster.table`): each data cell is one reported score of the
  model of ITS OWN column (or row) on the benchmark of its own row (or column). The subject comes from the table's
  identities, confirmed by `binding.bind_subject` on the model's label, and never from a cell's position or from
  `this_model`; reordering the columns reorders the records and changes no subject-to-score binding. A table whose
  model axis is not established is one UNRESOLVED_SUBJECT residual, not a guess;
- a sentence or list item that states a measurement ("GLM scores 91.6 on AIME 25", "- MMLU (5-shot): 83.2%");
- a sentence that states an evaluation without a score ("It was evaluated on MMLU and GSM8K"), or the status of one
  ("video has not been tested": a negative evaluation-status claim, never a negative capability);
- a boast ("It is the strongest model in the 30B class", "outperforms X", "state-of-the-art"): kept as an
  attributed claim and given NO evaluation structure;
- the `model-index` of the YAML front matter.

What it returns. The fact of an evaluation and its score are two records:

- a `Statement` `EVENT[subject, "evaluated_on", benchmark]` (`EVALUATED_ON`): the fact that the subject was evaluated
  on the benchmark. Polarity positive, or negative for "has not been tested"; `condition` is the evaluation's
  configuration ("5-shot") when one is read; `attribution` is "source" (the card) or the party the sentence names
  ("according to X"); `scope` is the binding's scope. It carries no score;
- a `Relation` of kind `evaluated_on` (when a score is read) whose operands are the structured held claim:
  a STATEMENT operand (role "evaluation") for the fact, then TERM operands by role, each only when read:
  "benchmark", "metric", "value", "unit", "uncertainty", "configuration", one "comparison-artifact" per other model
  the same table scores (sorted by designation), and "attribution". The value is the source's literal text, never
  a number made from it. The relation's `evidence` are the anchors of the cell or sentence;
- a boast is one `Statement` with predicate `CLAIMS` and the verbatim claim as its value: no `evaluated_on`
  statement, no relation, no metric or value.

Held, not a position. Every record's `Rule` carries the warrant `HELD_WARRANT` and the `section_admission` verdict
("admitted:..." never appears: an evaluation is "held_content" in every section), so nothing here sets a capability
or quality position for a model: a downstream encode keeps these off the banks. `held_claims(reading)` rebuilds the
structured claim `{subject, benchmark, metric, value, unit, configuration, comparison-artifact, attribution, anchors}`
from the records.

Subject. Every statement's subject is bound by `binding.bind_subject` over `roster` (and the optional `frame` the
orchestrator found with `binding.frame_of`). A mention that binds to no one is a typed `Residual`
(UNRESOLVED_REFERENCE with its candidates, or UNRESOLVED_SUBJECT) carrying the verbatim source; nothing is attached
to `this_model` by default and no result of a parent or a sibling column moves to the model.

The unread. A cell whose text is no number and no placeholder, and text left over after a measurement that holds a
number, are UNREAD_LITERAL residuals preserving the source verbatim; a score that has no subject or no benchmark is
UNRESOLVED_SUBJECT / UNRESOLVED_ATTACHMENT. Empty cells and "-" are no claim and no residual.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `yaml` and the card modules
`binding`, `blocks`, `observations`, `participants`, `relations`, `sections`, `statement`, `tables` and `units`
(and `standing` and `contract` for the record types).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import yaml

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Standing, Status
from .binding import Binding, Frame, bind_subject
from .blocks import Block
from .observations import Anchor, Observation
from .participants import Roster, designation_key
from .relations import Operand, Relation, Residual, relation_status
from .sections import UNRESOLVED, section_admission
from .statement import DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .tables import Cell, read_table
from .units import Context, sentence_cuts

FAMILY = "reported"
EVALUATED_ON = "evaluated_on"
"""The predicate of the fact of an evaluation, and the kind of the relation that carries its score."""
CLAIMS = "claims"
"""The predicate of a boast: a claim the author makes, with no measurement structure."""
HELD_WARRANT = "held_content"
"""The warrant every rule of this reader carries: the claim is the author's, held off the model's positions."""
FUNCTION = "REPORTED_BEHAVIOR"
EXTRACTOR = "reported_reader"

_NUM = r"[-+]?\d[\d,]*(?:\.\d+)?"
_UNIT = r"(?:%|pts|points?|percent)"
_VALUE = re.compile(
    rf"^(?P<num>{_NUM})\s*(?P<unit>{_UNIT})?(?:\s*(?:±|\+/-|\+-)\s*(?P<err>\d[\d,]*(?:\.\d+)?)\s*(?:{_UNIT})?)?$",
    re.IGNORECASE,
)
_PLACEHOLDER_CELLS = frozenset({"", "-", "–", "—", "n/a", "na", "none", "null", "tbd", "?", "…", "..."})

_VERBS = (
    r"(?:scores?|scored|achieves?|achieved|attains?|attained|reaches|reached|obtains?|obtained|gets|got|records?"
    r"|recorded|reports?|reported|delivers?|delivered|gains?|gained|hits|posts?|posted|yields?|yielded|registers?"
    r"|registered|earns?|earned|manages|managed)"
)
_PREP = r"(?:on|in|at|for|across)"
_MEASURE = re.compile(
    rf"^(?P<subject>.+?)\s+{_VERBS}\s+(?:an?\s+|the\s+)?"
    rf"(?:(?P<pre>average|overall|accuracy|score|pass@\d+|f1)\s+(?:of\s+)?)?"
    rf"(?P<value>{_NUM})\s*(?P<unit>{_UNIT})?"
    rf"(?:\s+(?P<metric>(?!{_PREP}\b)[A-Za-z@][\w@.\-]*(?:\s+(?!{_PREP}\b)[A-Za-z@][\w@.\-]*)?))?"
    rf"\s+{_PREP}\s+(?:the\s+)?(?P<bench>(?:[^,;.()]|\.(?=\S))+?)(?=\s*(?:[(,;:]|\.?\s*$))",
    re.IGNORECASE,
)
_COLON = re.compile(
    rf"^(?P<bench>[A-Za-z][^:|]{{1,58}}?)\s*(?::|\s[–—-]\s)\s*(?P<value>{_NUM})\s*(?P<unit>{_UNIT})?\s*(?P<rest>.*)$",
    re.IGNORECASE,
)
_PASSIVE = re.compile(
    r"^(?P<subject>.+?)\s+(?P<aux>(?:has|have|had)\s+(?:not|never)\s+(?:yet\s+)?been"
    r"|(?:has|have)\s+been|(?:hasn|haven)[’']t\s+(?:yet\s+)?been|(?:was|were|is|are)\s+not(?:\s+yet)?"
    r"|was|were|is|are)\s+(?P<verb>evaluated|tested|benchmarked|assessed|validated)\b(?P<rest>.*)$",
    re.IGNORECASE,
)
_ACTIVE = re.compile(
    r"^(?P<agent>we|the authors|our team|the team|the developers)\s+(?P<aux>(?:(?:have|has|did)\s+)?(?:not|never)\s+"
    r"(?:yet\s+)?|(?:(?:have|has)\s+)?(?:yet\s+)?|(?:didn|haven|hasn)[’']t\s+(?:yet\s+)?)"
    r"(?P<verb>evaluated|tested|benchmarked|assessed|validated)\s+(?P<object>.+?)(?P<rest>\s+(?:on|against|using|across)\s+.+)?$",
    re.IGNORECASE,
)
_TARGET = re.compile(r"^\s*(?:on|against|using|across|with|for)\s+(?P<targets>.+?)\s*[.!]?\s*$", re.IGNORECASE)
_NEGATED = re.compile(r"\b(?:not|never)\b|n[’']t", re.IGNORECASE)
_SUPERLATIVE = re.compile(
    r"^(?P<subject>.+?)\s+(?P<claim>(?:is|are|remains?|stands as|ranks as)\s+(?:currently\s+|arguably\s+|simply\s+|easily\s+)?"
    r"(?:the|our)\s+(?P<sup>(?:most|least)\s+[\w-]+|[\w-]+est|best|top|leading|fastest|first)\b.*)$",
    re.IGNORECASE,
)
_NOT_PERFORMANCE = frozenset({"latest", "newest", "earliest", "oldest", "first"})
_COMPARATIVE = re.compile(
    r"^(?P<subject>.+?)\s+(?P<claim>(?:outperforms?|outperformed|surpass(?:es|ed)?|beats?|exceeds?|exceeded|rivals?"
    r"|(?:is|are)\s+(?:on par with|comparable to|competitive with|better than|faster than|stronger than))\s+.+)$",
    re.IGNORECASE,
)
_STATE_OF_THE_ART = re.compile(r"\b(?:state[- ]of[- ]the[- ]art|SOTA|best[- ]in[- ]class)\b", re.IGNORECASE)
_SOTA_SUBJECT = re.compile(
    r"^(?P<subject>.+?)\s+(?P<claim>(?:achieves?|delivers?|offers?|provides?|reaches|sets|attains?|is|are|gives?|obtains?"
    r"|shows?|demonstrates?)\b.*)$",
    re.IGNORECASE,
)
_ATTRIBUTED = re.compile(
    r"\b(?:according to|as (?:reported|measured|evaluated|published) (?:by|in)|reported (?:by|in)|measured by"
    r"|evaluated by|results? from)\s+(?:the\s+)?(?P<who>[^,.;()]+?)(?=\s*(?:[,;.()]|$)|\s+(?:on|for|in)\b)",
    re.IGNORECASE,
)
_LEAD_ADVERBIAL = re.compile(
    r"^(?:[A-Z][a-z]+ly|Overall|In (?:our|these|all|most) [^,]{1,40}|On [^,]{1,40}|Across [^,]{1,40}),\s+"
)
_PAREN = re.compile(r"\s*\(([^()]*)\)")
_CONFIG = re.compile(
    r"(?:\d+|zero|few|one)[- ]?shots?|cot|chain[- ]of[- ]thought|greedy|(?:temp(?:erature)?)\s*[=:]?\s*\d*\.?\d+"
    r"|(?:maj|avg|best)@\d+|n\s*=\s*\d+|(?:non[- ])?thinking(?:\s+mode)?|reasoning(?:\s+mode)?",
    re.IGNORECASE,
)
_METRIC = re.compile(
    r"pass@\d+|acc(?:uracy)?|exact[- ]match|em|f1|bleu|rouge(?:-\w+)?|win[- ]?rate|elo|perplexity|ppl|mrr"
    r"|ndcg(?:@\d+)?|recall(?:@\d+)?|precision|score|top-?\d+",
    re.IGNORECASE,
)
_UNIT_LABELS = frozenset({"%", "in %", "percent", "percentage"})
_TAIL_CONFIG = re.compile(r"^(?P<bench>.+?)[\s,]+(?P<config>(?:\d+|zero|few|one)[- ]shots?)$", re.IGNORECASE)
_SEPARATOR = re.compile(r"\s*(?:,|;|&|\band\b|\bor\b)\s*", re.IGNORECASE)
_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
_MODEL_KEYS = ("model-index", "model_index")
_VALUE_AT = re.compile(r"value:\s*['\"]?")


@dataclass(frozen=True)
class HeldClaim:
    """The structured held claim of one evaluation, rebuilt from the records by `held_claims`.

    `subject` is the participant id and `scope` its scope. `value`, `unit`, `metric`, `configuration` are the source's
    literal text ("" when not read). `comparison_artifacts` are the designations of the other models the same table
    scores. `polarity` is positive, or negative for "has not been tested". `statement` and `relation` are the ids
    of the fact of evaluation and of its score ("" when no score is read). `anchors` are where it rests.
    """

    subject: str
    scope: str
    benchmark: str
    polarity: str
    attribution: str
    statement: str
    relation: str = ""
    metric: str = ""
    value: str = ""
    unit: str = ""
    uncertainty: str = ""
    configuration: str = ""
    comparison_artifacts: tuple[str, ...] = ()
    anchors: tuple[Anchor, ...] = ()


@dataclass(frozen=True)
class _Score:
    """One measurement read from the source: its literal parts and the ranges (of the observation's text) they sit at."""

    benchmark: str
    benchmark_range: tuple[int, int]
    value: str
    value_range: tuple[int, int]
    unit: str = ""
    metric: str = ""
    uncertainty: str = ""
    configuration: str = ""
    comparison: tuple[str, ...] = ()
    anchors: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class _Label:
    benchmark: str
    metric: str = ""
    configuration: str = ""
    unit: str = ""


def read_reported(
    context: Context,
    *,
    roster: Roster,
    observations: Iterable[Observation],
    frame: Frame | None = None,
) -> dict[str, list[Any]]:
    """The reported behavior of `context`: `{"statements": [...], "relations": [...], "residuals": [...]}`.

    Empty when the context does not allow REPORTED_BEHAVIOR or is censored. `frame` is the optional participant a
    copied section is set aside for (`binding.frame_of`); it is only passed on to `binding.bind_subject`.
    """
    reading = _Reading(context, roster, frame)
    if FUNCTION not in context.functions or reading.admission == "censored":
        return reading.result()
    low, high = context.extent
    inside = sorted((item for item in observations if low <= item.block < high), key=lambda item: item.block)
    for position, observation in enumerate(inside):
        if observation.kind == "TABLE":
            lead = inside[position - 1] if position and inside[position - 1].block == observation.block - 1 else None
            reading.table(observation, _attribution(lead.text) if lead is not None and lead.kind == "PROSE" else "")
        elif observation.kind == "HEADER":
            reading.model_index(observation)
        elif observation.kind in {"PROSE", "ITEM", "QUOTE"}:
            reading.prose(observation)
    return reading.result()


def held_claims(reading: Mapping[str, Sequence[Any]]) -> tuple[HeldClaim, ...]:
    """The structured held claim of every `evaluated_on` statement of `reading`, in order, its score joined on."""
    scores: dict[str, Relation] = {}
    for relation in reading.get("relations", ()):
        if isinstance(relation, Relation) and relation.kind == EVALUATED_ON:
            for operand in relation.operands:
                if operand.kind == "STATEMENT":
                    scores[operand.ref] = relation
    claims: list[HeldClaim] = []
    for statement in reading.get("statements", ()):
        body = statement.body if isinstance(statement, Statement) else None
        if not isinstance(body, Literal) or body.predicate != EVALUATED_ON:
            continue
        relation = scores.get(statement.id)
        roles: dict[str, list[str]] = {}
        for operand in relation.operands if relation is not None else ():
            if operand.kind == "TERM":
                roles.setdefault(operand.role, []).append(operand.text)
        evidence = relation.evidence if relation is not None else statement.standing.warrant
        claims.append(
            HeldClaim(
                subject=body.subject,
                scope=statement.scope,
                benchmark=body.value,
                polarity=body.polarity,
                attribution=body.attribution,
                statement=statement.id,
                relation="" if relation is None else relation.id,
                metric=_first(roles, "metric"),
                value=_first(roles, "value"),
                unit=_first(roles, "unit"),
                uncertainty=_first(roles, "uncertainty"),
                configuration=_first(roles, "configuration"),
                comparison_artifacts=tuple(roles.get("comparison-artifact", ())),
                anchors=tuple(found for item in evidence if (found := _anchor_of(item)) is not None),
            )
        )
    return tuple(claims)


def _first(roles: Mapping[str, Sequence[str]], role: str) -> str:
    return roles[role][0] if role in roles else ""


def _anchor_of(provenance: Provenance) -> Anchor | None:
    parts = provenance.source_ref.split(":")
    if len(parts) != 4 or parts[0] != "anchor":
        return None
    return Anchor(int(parts[1]), (int(parts[2]), int(parts[3])))


# ---------------------------------------------------------------------------------------------------
# Grammar helpers (pure)
# ---------------------------------------------------------------------------------------------------


def _attribution(text: str) -> str:
    """The party a sentence names as the source of a result ("according to X"), else the default (the card)."""
    found = _ATTRIBUTED.search(text)
    return found.group("who").strip() if found is not None else DEFAULT_ATTRIBUTION


def _value(text: str) -> tuple[str, str, str] | None:
    """(value, unit, uncertainty) of a cell or phrase that is a number, in the source's own text; else None."""
    found = _VALUE.match(text.strip())
    if found is None:
        return None
    unit = found.group("unit") or ""
    return found.group("num"), "%" if unit.lower() == "percent" else unit, found.group("err") or ""


def _classify(content: str) -> str:
    """"configuration", "metric", "unit" or "" for the inside of a parenthetical after a benchmark label."""
    parts = [part.strip() for part in content.split(",") if part.strip()]
    if not parts:
        return ""
    if content.strip().casefold() in _UNIT_LABELS:
        return "unit"
    if all(_CONFIG.fullmatch(part) for part in parts):
        return "configuration"
    if all(_METRIC.fullmatch(part) for part in parts):
        return "metric"
    return ""


def _split_label(label: str) -> _Label:
    """A benchmark label read by role: ("MMLU (5-shot)" is benchmark MMLU, configuration 5-shot).

    A parenthetical that is not recognised as a configuration, metric or unit stays part of the benchmark's name
    ("GPQA (Diamond)"): it is preserved, never guessed.
    """
    benchmark, metric, config, unit = label.strip(), "", "", ""
    kept: list[str] = []
    cursor = 0
    for found in _PAREN.finditer(benchmark):
        role = _classify(found.group(1))
        if not role:
            continue
        kept.append(benchmark[cursor : found.start()])
        cursor = found.end()
        text = found.group(1).strip()
        if role == "configuration":
            config = f"{config}, {text}" if config else text
        elif role == "metric":
            metric = f"{metric}, {text}" if metric else text
        else:
            unit = "%"
    kept.append(benchmark[cursor:])
    stripped = " ".join("".join(kept).split())
    tail = _TAIL_CONFIG.match(stripped)
    if tail is not None:
        stripped = tail.group("bench").strip()
        config = f"{config}, {tail.group('config')}" if config else tail.group("config")
    return _Label(stripped or benchmark, metric, config, unit)


def _targets(text: str, base: int) -> list[tuple[str, int, int]]:
    """The evaluation targets of "MMLU, GSM8K and HumanEval": each verbatim text with its range in the sentence."""
    out: list[tuple[str, int, int]] = []
    cursor = 0
    for boundary in [*_SEPARATOR.finditer(text), None]:
        end = len(text) if boundary is None else boundary.start()
        piece = text[cursor:end]
        lead = len(piece) - len(piece.lstrip())
        article = _ARTICLE.match(piece.strip())
        offset = cursor + lead + (article.end() if article else 0)
        clean = piece.strip()[article.end() if article else 0 :].strip().rstrip(".!")
        if clean and any(ch.isalpha() for ch in clean):
            out.append((clean, base + offset, base + offset + len(clean)))
        if boundary is not None:
            cursor = boundary.end()
    return out


# ---------------------------------------------------------------------------------------------------
# The reading (collects the records of one context)
# ---------------------------------------------------------------------------------------------------


class _Reading:
    def __init__(self, context: Context, roster: Roster, frame: Frame | None) -> None:
        self.context = context
        self.roster = roster
        self.frame = frame
        self.admission = section_admission("eval", context.purpose)
        self.statements: list[Statement] = []
        self.relations: list[Relation] = []
        self.residuals: list[Residual] = []
        self._made: dict[str, int] = {}

    def result(self) -> dict[str, list[Any]]:
        return {
            "statements": list(self.statements),
            "relations": list(self.relations),
            "residuals": list(self.residuals),
        }

    # -- records ---------------------------------------------------------------------------------

    def _span(self, observation: Observation, low: int, high: int) -> tuple[int, int]:
        size = len(observation.text)
        low = min(max(low, 0), size)
        return observation.source_span(low, min(max(high, low), size))

    def _provenance(self, observation: Observation, low: int, high: int) -> Provenance:
        return Provenance(EvidenceType.MODEL_CARD, f"anchor:{observation.block}:{low}:{high}", EXTRACTOR)

    def _rule(self, name: str, *notes: str) -> Rule:
        return Rule(f"{FAMILY}:{name}", "1", warrants=(HELD_WARRANT, f"admission:{self.admission}", *notes))

    def _unique(self, key: str) -> str:
        count = self._made.get(key, 0)
        self._made[key] = count + 1
        return key if count == 0 else f"{key}#{count}"

    def residual(
        self,
        observation: Observation,
        key: str,
        reason: str,
        low: int,
        high: int,
        candidates: tuple[str, ...] = (),
    ) -> None:
        text = observation.text[low:high]
        self.residuals.append(
            Residual(
                id=f"{FAMILY}:{self._unique(key)}:residual",
                source_ref=f"anchor:{observation.block}:{low}:{high}",
                family=FAMILY,
                reason=reason,
                span=self._span(observation, low, high),
                source=text,
                context=self.context.id,
                candidates=candidates,
                evidence=(self._provenance(observation, low, high),),
            )
        )

    def unbound(self, observation: Observation, key: str, binding: Binding, low: int, high: int) -> None:
        self.residual(observation, key, binding.reason or "UNRESOLVED_SUBJECT", low, high, binding.candidates)

    def statement(
        self,
        observation: Observation,
        key: str,
        binding: Binding,
        predicate: str,
        value: str,
        span: tuple[int, int],
        *,
        polarity: str = "positive",
        attribution: str = DEFAULT_ATTRIBUTION,
        condition: str = "",
        name: str = "evaluation",
    ) -> Statement:
        provenance = self._provenance(observation, *span)
        made = Statement(
            id=f"{FAMILY}:{key}:{name}",
            source_ref=provenance.source_ref,
            body=Literal(
                subject=binding.participant,
                predicate=predicate,
                value=value,
                polarity=polarity,
                evidence=(provenance,),
                attribution=attribution,
                condition=condition,
            ),
            rule=self._rule(name, f"subject:{binding.rule}"),
            span=self._span(observation, *span),
            standing=Standing(Status.KNOWN, Resolution.RESOLVED, (provenance,)),
            scope=binding.scope,
        )
        self.statements.append(made)
        return made

    def score(
        self, observation: Observation, key: str, binding: Binding, found: _Score, attribution: str
    ) -> None:
        """The fact of the evaluation (a statement) and its held score (a relation)."""
        fact = self.statement(
            observation,
            key,
            binding,
            EVALUATED_ON,
            found.benchmark,
            found.value_range,
            attribution=attribution,
            condition=found.configuration,
        )

        def term(role: str, text: str, where: tuple[int, int] | None) -> Operand | None:
            if not text:
                return None
            return Operand("TERM", text=text, span=None if where is None else self._span(observation, *where), role=role)

        parts = [
            Operand("STATEMENT", ref=fact.id, role="evaluation"),
            term("benchmark", found.benchmark, found.benchmark_range),
            term("metric", found.metric, None),
            term("value", found.value, found.value_range),
            term("unit", found.unit, None),
            term("uncertainty", found.uncertainty, None),
            term("configuration", found.configuration, None),
            *(term("comparison-artifact", other, None) for other in found.comparison),
            term("attribution", attribution, None),
        ]
        operands = tuple(part for part in parts if part is not None)
        where = (found.value_range, found.benchmark_range, *found.anchors)
        self.relations.append(
            Relation(
                id=f"{FAMILY}:{key}:score",
                source_ref=fact.source_ref,
                kind=EVALUATED_ON,
                operands=operands,
                status=relation_status(operands),
                rule=self._rule("score", f"premise:{fact.id}"),
                span=fact.span,
                context=self.context.id,
                evidence=tuple(self._provenance(observation, *item) for item in dict.fromkeys(where)),
            )
        )

    # -- tables ----------------------------------------------------------------------------------

    def table(self, observation: Observation, attribution: str) -> None:
        text = observation.text
        table = read_table(text, observation.block, Block("TABLE", text, (0, len(text)), 0, ()))
        bound = self.roster.table(table.id)
        data = [cell for row in table.rows if not row.header for cell in row.cells if cell.column >= 1]
        if bound is None or bound.axis == UNRESOLVED:
            if any(_value(cell.text) for cell in data):
                self.residual(observation, f"table:{observation.block}", "UNRESOLVED_SUBJECT", 0, len(text))
            return
        columns = bound.axis == "COLUMNS"
        subjects, measures = dict(bound.subjects), dict(bound.measures)
        header = table.header
        models = sorted(
            {
                _model_label(table.rows, header, cell, columns).text.strip()
                for cell in data
                if bound.subject_of(cell) is not None
            },
            key=lambda name: (designation_key(name), name),
        )
        for cell in data:
            parsed = _value(cell.text)
            if parsed is None:
                if cell.text.strip().casefold() not in _PLACEHOLDER_CELLS:
                    self.residual(observation, cell.id, "UNREAD_LITERAL", *cell.span)
                continue
            subject_line = cell.column_id if columns else cell.row_id
            benchmark_line = cell.row_id if columns else cell.column_id
            label_cell = _model_label(table.rows, header, cell, columns)
            bench_cell = _benchmark_label(table.rows, header, cell, columns)
            if subjects.get(subject_line) is None or label_cell is None:
                self.residual(observation, cell.id, "UNRESOLVED_SUBJECT", *cell.span)
                continue
            if measures.get(benchmark_line) is None or bench_cell is None:
                self.residual(observation, cell.id, "UNRESOLVED_ATTACHMENT", *cell.span)
                continue
            binding = bind_subject(label_cell.text, self.roster, self.frame)
            if binding.standing == UNRESOLVED or binding.participant != subjects[subject_line]:
                reason = binding.reason or "UNRESOLVED_REFERENCE"
                self.residual(observation, cell.id, reason, *cell.span, candidates=binding.candidates)
                continue
            label = _split_label(bench_cell.text)
            own = label_cell.text.strip()
            others = tuple(name for name in models if designation_key(name) != designation_key(own))
            value, unit, uncertainty = parsed
            self.score(
                observation,
                cell.id,
                binding,
                _Score(
                    benchmark=label.benchmark,
                    benchmark_range=bench_cell.span,
                    value=value,
                    value_range=cell.span,
                    unit=unit or label.unit,
                    metric=label.metric,
                    uncertainty=uncertainty,
                    configuration=label.configuration,
                    comparison=tuple(dict.fromkeys(others)),
                    anchors=(label_cell.span,),
                ),
                attribution or DEFAULT_ATTRIBUTION,
            )

    # -- the front matter ------------------------------------------------------------------------

    def model_index(self, observation: Observation) -> None:
        try:
            data = yaml.load(observation.text, Loader=yaml.BaseLoader)
        except yaml.YAMLError:
            return
        entries = next((data[key] for key in _MODEL_KEYS if isinstance(data, dict) and key in data), None)
        if not isinstance(entries, list):
            return
        cursor = 0
        for number, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            name = str(entry.get("name", "")).strip()
            for index, result in enumerate(entry.get("results") or []):
                if not isinstance(result, dict):
                    continue
                dataset: dict[str, Any] = result["dataset"] if isinstance(result.get("dataset"), dict) else {}
                source: dict[str, Any] = result["source"] if isinstance(result.get("source"), dict) else {}
                bench = str(dataset.get("name") or dataset.get("type") or "").strip()
                config = ", ".join(
                    f"{key}: {value}"
                    for key, value in (*_pairs(dataset, "config", "split"), *_pairs(dataset.get("args"), None))
                )
                who = str(source.get("name") or "").strip() or DEFAULT_ATTRIBUTION
                for position, metric in enumerate(result.get("metrics") or []):
                    if not isinstance(metric, dict) or not bench:
                        continue
                    literal = str(metric.get("value", "")).strip()
                    where, cursor = _locate(observation.text, literal, cursor)
                    key = f"model-index:{number}:{index}:{position}"
                    parsed = _value(literal)
                    if parsed is None:
                        if literal.casefold() not in _PLACEHOLDER_CELLS:
                            self.residual(observation, key, "UNREAD_LITERAL", *where)
                        continue
                    binding = bind_subject(name, self.roster, self.frame)
                    if binding.standing == UNRESOLVED:
                        self.unbound(observation, key, binding, *where)
                        continue
                    self.score(
                        observation,
                        key,
                        binding,
                        _Score(
                            benchmark=bench,
                            benchmark_range=where,
                            value=parsed[0],
                            value_range=where,
                            unit=parsed[1],
                            metric=str(metric.get("type") or metric.get("name") or "").strip(),
                            configuration=config,
                        ),
                        who,
                    )

    # -- prose -----------------------------------------------------------------------------------

    def prose(self, observation: Observation) -> None:
        text = observation.text
        window = (0, len(text))
        local = self.context.local_span
        if local is not None:
            if local.block != observation.block:
                return
            window = local.span
        points = sorted({0, len(text), *sentence_cuts(observation)})
        for first, last in zip(points, points[1:], strict=False):
            piece = text[first:last]
            low = first + len(piece) - len(piece.lstrip())
            high = last - (len(piece) - len(piece.rstrip()))
            if low < high and window[0] <= low and high <= window[1]:
                self._sentence(observation, low, high)

    def _sentence(self, observation: Observation, low: int, high: int) -> None:
        text = observation.text
        key = f"u:{observation.block}:{low}:{high}"
        attribution = _attribution(text[low:high])
        lead = _ATTRIBUTED.match(text, low)
        if lead is not None and text.find(",", lead.end(), high) != -1:
            low = text.find(",", lead.end(), high) + 1
            low += len(text[low:high]) - len(text[low:high].lstrip())
        adverbial = _LEAD_ADVERBIAL.match(text[low:high])
        if adverbial is not None:
            low += adverbial.end()
        sentence = text[low:high]
        for attempt in (self._measurement, self._colon, self._evaluation, self._boast):
            if attempt(observation, key, low, high, sentence, attribution):
                return

    def _measurement(
        self, observation: Observation, key: str, low: int, high: int, sentence: str, attribution: str
    ) -> bool:
        found = _MEASURE.match(sentence)
        if found is None:
            return False
        binding = bind_subject(found.group("subject"), self.roster, self.frame)
        if binding.standing == UNRESOLVED:
            self.unbound(observation, key, binding, low, high)
            return True
        stop = found.end("bench")
        while (paren := _PAREN.match(sentence, stop)) is not None:
            stop = paren.end()
        label = _split_label(sentence[found.start("bench") : stop])
        pre = found.group("pre") or ""
        metric = label.metric or found.group("metric") or ("" if pre.casefold() in {"average", "overall", ""} else pre)
        unit = found.group("unit") or ""
        self.score(
            observation,
            key,
            binding,
            _Score(
                benchmark=label.benchmark,
                benchmark_range=(low + found.start("bench"), low + stop),
                value=found.group("value"),
                value_range=(low + found.start("value"), low + found.end("value")),
                unit="%" if unit.lower() == "percent" else unit or label.unit,
                metric=metric,
                configuration=label.configuration,
            ),
            attribution,
        )
        self._leftover(observation, key, low + stop, high, sentence[stop:])
        return True

    def _colon(
        self, observation: Observation, key: str, low: int, high: int, sentence: str, attribution: str
    ) -> bool:
        found = _COLON.match(sentence)
        if observation.kind != "ITEM" or found is None or len(found.group("bench").split()) > 6:
            return False
        binding = bind_subject("the model", self.roster, self.frame)
        if binding.standing == UNRESOLVED:
            self.unbound(observation, key, binding, low, high)
            return True
        label = _split_label(found.group("bench"))
        unit = found.group("unit") or ""
        rest = found.group("rest")
        where = low + found.start("rest")
        config = label.configuration
        paren = _PAREN.fullmatch(rest) if rest else None
        if paren is not None and _classify(paren.group(1)) == "configuration":
            config = f"{config}, {paren.group(1).strip()}" if config else paren.group(1).strip()
            rest = ""
        self.score(
            observation,
            key,
            binding,
            _Score(
                benchmark=label.benchmark,
                benchmark_range=(low + found.start("bench"), low + found.end("bench")),
                value=found.group("value"),
                value_range=(low + found.start("value"), low + found.end("value")),
                unit="%" if unit.lower() == "percent" else unit or label.unit,
                metric=label.metric,
                configuration=config,
            ),
            attribution,
        )
        self._leftover(observation, key, where, high, rest)
        return True

    def _leftover(self, observation: Observation, key: str, low: int, high: int, rest: str) -> None:
        """Text left after a read measurement that still holds a number is preserved verbatim, never dropped."""
        stripped = rest.strip(" \t,;.")
        if not any(ch.isdigit() for ch in stripped) or _ATTRIBUTED.search(rest) is not None:
            return
        start = low + len(rest) - len(rest.lstrip(" \t,;."))
        self.residual(observation, f"{key}:rest", "UNREAD_LITERAL", start, min(high, start + len(stripped)))

    def _evaluation(
        self, observation: Observation, key: str, low: int, high: int, sentence: str, attribution: str
    ) -> bool:
        passive = _PASSIVE.match(sentence)
        active = None if passive is not None else _ACTIVE.match(sentence)
        if passive is not None:
            subject, negated = passive.group("subject"), _NEGATED.search(passive.group("aux")) is not None
            rest, rest_at = passive.group("rest"), passive.start("rest")
        elif active is not None:
            subject, negated = active.group("object"), _NEGATED.search(active.group("aux")) is not None
            rest, rest_at = active.group("rest") or "", active.start("rest") if active.group("rest") else len(sentence)
        else:
            return False
        target = _TARGET.match(rest)
        targets = [] if target is None else _targets(target.group("targets"), rest_at + target.start("targets"))
        binding = bind_subject(subject, self.roster, self.frame)
        if not targets and binding.standing == UNRESOLVED and binding.reason == "UNRESOLVED_SUBJECT":
            # "video has not been tested": the passive's subject is what was tested, not a participant. The
            # tested thing is the target, and the evaluation is the disclosed model's, bound like any bare mention.
            subject_at = sentence.find(subject.strip())
            targets = [(subject.strip(), subject_at, subject_at + len(subject.strip()))]
            binding = bind_subject("the model", self.roster, self.frame)
        if binding.standing == UNRESOLVED:
            self.unbound(observation, key, binding, low, high)
            return True
        if not targets:
            self.residual(observation, key, "UNRESOLVED_ATTACHMENT", low, high)
            return True
        for number, (name, start, end) in enumerate(targets):
            self.statement(
                observation,
                f"{key}:{number}",
                binding,
                EVALUATED_ON,
                name,
                (low + start, low + end),
                polarity="negative" if negated else "positive",
                attribution=attribution,
            )
        return True

    def _boast(
        self, observation: Observation, key: str, low: int, high: int, sentence: str, attribution: str
    ) -> bool:
        found = _SUPERLATIVE.match(sentence)
        if found is not None and found.group("sup").casefold() in _NOT_PERFORMANCE:
            found = None
        found = found or _COMPARATIVE.match(sentence)
        if found is not None:
            subject, claim_at = found.group("subject"), found.start("claim")
        elif _STATE_OF_THE_ART.search(sentence) is not None:
            lead = _SOTA_SUBJECT.match(sentence)
            subject, claim_at = ("the model", 0) if lead is None else (lead.group("subject"), lead.start("claim"))
        else:
            return False
        binding = bind_subject(subject, self.roster, self.frame)
        if binding.standing == UNRESOLVED:
            self.unbound(observation, key, binding, low, high)
            return True
        claim = sentence[claim_at:].strip().rstrip(".!")
        self.statement(
            observation,
            key,
            binding,
            CLAIMS,
            claim,
            (low + claim_at, low + claim_at + len(claim)),
            attribution=attribution,
            name="boast",
        )
        return True


# ---------------------------------------------------------------------------------------------------
# Table and YAML helpers
# ---------------------------------------------------------------------------------------------------


def _model_label(rows: Sequence[Any], header: Any, cell: Cell, columns: bool) -> Cell:
    """The cell that names the model a data cell is about: its column's header, or its row's first cell."""
    if columns:
        return header.cells[cell.column] if header is not None and cell.column < len(header.cells) else cell
    return rows[cell.row].cells[0]


def _benchmark_label(rows: Sequence[Any], header: Any, cell: Cell, columns: bool) -> Cell | None:
    """The cell that names the benchmark of a data cell: its row's first cell, or its column's header."""
    if columns:
        return rows[cell.row].cells[0]
    return header.cells[cell.column] if header is not None and cell.column < len(header.cells) else None


def _pairs(mapping: object, *keys: str | None) -> list[tuple[str, str]]:
    """The non-empty (key, value) pairs of a YAML mapping: the named keys, or all of them when `keys` is (None,)."""
    if not isinstance(mapping, dict):
        return []
    names = list(mapping) if keys == (None,) else [key for key in keys if key in mapping]
    return [(str(name), str(mapping[name])) for name in names if str(mapping[name]).strip()]


def _locate(text: str, literal: str, cursor: int) -> tuple[tuple[int, int], int]:
    """The range of `value: <literal>` in the YAML text at or after `cursor`, else the whole text."""
    for found in _VALUE_AT.finditer(text, cursor) if literal else ():
        if text.startswith(literal, found.end()):
            return (found.end(), found.end() + len(literal)), found.end() + len(literal)
    return (0, len(text)), cursor


__all__ = [
    "CLAIMS",
    "EVALUATED_ON",
    "HELD_WARRANT",
    "HeldClaim",
    "held_claims",
    "read_reported",
]
