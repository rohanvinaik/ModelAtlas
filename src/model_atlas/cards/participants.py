r"""Participants: who and what a card is about, each with a source-local identity (topology §4).

`read_participants(structure, readings, model_id)` reads the roster of a card: the artifacts and the other
parties its text establishes, kept apart. A `Participant` has three things, never merged into one:

- a *source-local identity*: `artifact:3`, `dataset:0`, `agent:1`. It exists whatever the participant is called, and
  it is what a statement's subject points at;
- a *source-supported designation*: the name the source gives it ("Phi-4-mini-reasoning"), or "" when the source
  gives none. Two mentions are one participant when their `designation_key` is equal (case, punctuation and the
  organisation before a slash do not matter), and not otherwise: "Phi-4-mini" is not "Phi-4-mini-reasoning";
- its *relationships to the disclosed artifact*, the first one established listed first: `self`, a derivation
  (`derived_from`, `finetuned_from`, `merged_from`, `quantized_from`), `variant`, `sibling`, `compared_with`,
  `developed_by`, `trained_on`, `evaluated_on`, `runs_with`.

The disclosed model, `this_model`, is always `artifact:0`: the card was acquired as that repository's card, so its
existence is not in doubt. What it holds (quantizations, a projector, an adapter) are further participants, `variant`s,
and never the model itself. `Participant.scope` is *derived* from the relationship (`scope_of`), never assumed: the
parents of a derivation are scope `base`, a variant `variant`, a sibling `sibling`, and a comparison subject (a column
of a benchmark table) `general`, because it is an artifact the source sets beside the model and is no genealogical
relative of it.

Establishing. In the order the card gives them, a participant is established by:

1. the YAML front matter: `base_model` (one parent, or one per list item; `base_model_relation` names the kind of
   derivation, "derived_from" when it does not), `datasets`, `library_name`;
2. a lead-in item that names a parent, an author, a dataset or a family ("**Base model:** X", "Developed by: Y"),
   in the closed `_LEAD_INS`;
3. a sentence that announces its derivation or authorship ("This is a merged version of A, B and C",
   "Developed by Z"), by the cues of `units.announced`, the operands read one per comma or "and";
4. a merge configuration in a code fence (`models:` / `slices:` / `base_model:` of a mergekit YAML): one parent per
   distinct model it names;
5. a benchmark table in a reported-behavior context: the models of its model axis (columns, or rows) are
   `artifact` participants, the other axis' labels are `benchmark` participants. The axis is the one that holds the
   disclosed model's own designation; failing that, the corner cell ("Benchmark" or "Model"); failing that the
   table's subjects stay unbound (`TableSubjects.axis` is UNRESOLVED);
6. a weight file named in a distribution context (a table's first column, a list item): a `variant`; a
   `mmproj` file has role `projector`, a lora or adapter file role `adapter`.

An EXPLICIT participant is one a closed rule of the source's own structure names (front matter, a lead-in, an
announcing sentence, a merge configuration). A SUPPORTED one is established by arrangement only (a table's columns,
a file list). A mention that cannot be settled is not made a participant; subject binding returns it UNRESOLVED.

Nothing here reads a capability, a limitation, an evaluation or a requirement, and nothing is carried from one
participant to another: that a model derives from a parent is a relationship, and it licenses no inheritance
(`binding.holds_for`).

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `yaml` and the card modules
`observations`, `sections`, `structure`, `tables` and `units`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import yaml

from .observations import Anchor, Observation
from .sections import UNRESOLVED
from .structure import CardStructure
from .tables import Cell, Table
from .units import ContextReading, Unit, announced, sentence_cuts

PARTICIPANT_KINDS: frozenset[str] = frozenset(
    {"THIS_MODEL", "PARENT", "VARIANT", "SIBLING", "COMPARISON", "AGENT", "DATASET", "BENCHMARK", "RUNTIME"}
)
"""What a participant is. THIS_MODEL is the disclosed artifact, PARENT a source of its derivation, VARIANT another
artifact the repository holds, SIBLING a related release, COMPARISON an artifact a table sets beside it."""

ARTIFACT_KINDS: frozenset[str] = frozenset({"THIS_MODEL", "PARENT", "VARIANT", "SIBLING", "COMPARISON"})
"""The kinds that are artifacts: they share one identity space (`artifact:N`) and one designation space."""

PARENT_RELATIONSHIPS: frozenset[str] = frozenset(
    {"derived_from", "finetuned_from", "merged_from", "quantized_from"}
)
RELATIONSHIPS: frozenset[str] = PARENT_RELATIONSHIPS | {
    "self",
    "variant",
    "sibling",
    "compared_with",
    "developed_by",
    "trained_on",
    "evaluated_on",
    "runs_with",
}
STANDINGS: tuple[str, ...] = ("EXPLICIT", "SUPPORTED")
"""The standing of an established participant (an unsettled mention is no participant)."""

_ID_PREFIX: dict[str, str] = {
    "AGENT": "agent",
    "DATASET": "dataset",
    "BENCHMARK": "benchmark",
    "RUNTIME": "runtime",
}
_KIND_OF_RELATIONSHIP: dict[str, str] = {
    "self": "THIS_MODEL",
    "variant": "VARIANT",
    "sibling": "SIBLING",
    "compared_with": "COMPARISON",
    "developed_by": "AGENT",
    "trained_on": "DATASET",
    "evaluated_on": "BENCHMARK",
    "runs_with": "RUNTIME",
}


def scope_of(relationship: str) -> str:
    """The scope a participant with this first relationship has, one of `statement.SCOPES`.

    `self` is this_model; a derivation parent is base; a variant and a sibling keep their own; every other
    relationship (a comparison subject, an author, a dataset, a benchmark, a runtime) is general, held apart
    from this_model, base, sibling and variant: a comparison subject is not a genealogical sibling.
    """
    if relationship == "self":
        return "this_model"
    if relationship in PARENT_RELATIONSHIPS:
        return "base"
    if relationship in {"variant", "sibling"}:
        return relationship
    return "general"


_PUNCTUATION = re.compile(r"[^0-9a-z\u0080-\uffff]+")
_MARKS = "`*_\"'<>[]() \t\n"


def designation_key(text: str) -> str:
    """The key two designations share when they name one artifact: case, punctuation and an organisation
    before the last "/" are dropped. "meta-llama/Llama-3.3-70B-Instruct" and "llama 3.3 70b instruct" agree."""
    name = text.strip().strip(_MARKS).casefold().rsplit("/", 1)[-1]
    return _PUNCTUATION.sub("", name)


@dataclass(frozen=True)
class Basis:
    """One reason a participant stands: the closed `rule`, the `relationship` it established, where it rests.

    `field` names the front-matter field or table axis, when there is one.
    """

    rule: str
    relationship: str
    anchors: tuple[Anchor, ...] = ()
    field: str = ""


@dataclass(frozen=True)
class Participant:
    """One participant. The module docstring says what each field holds.

    `relationships` lists every relationship the card establishes, in the order established, without repeats.
    `role` is a finer name for the participant ("projector", "adapter", "merge-base", "quantization"), or "".
    """

    id: str
    kind: str
    designation: str
    relationships: tuple[str, ...]
    standing: str
    role: str = ""
    bases: tuple[Basis, ...] = ()

    @property
    def relationship(self) -> str:
        """The first relationship established."""
        return self.relationships[0]

    @property
    def scope(self) -> str:
        """The scope derived from the first relationship (`scope_of`)."""
        return scope_of(self.relationship)

    @property
    def key(self) -> str:
        """The designation key ("" when the source gives no designation)."""
        return designation_key(self.designation)


@dataclass(frozen=True)
class TableSubjects:
    """Which participant each line of a benchmark table is about.

    `axis` is COLUMNS (each column is a model), ROWS (each row is a model) or UNRESOLVED (the table is bound to
    nothing). `subjects` pairs a column id (or row id) with the id of the participant of that model; `measures`
    pairs the ids of the other axis with their `benchmark` participants.
    """

    table: str
    axis: str
    subjects: tuple[tuple[str, str], ...] = ()
    measures: tuple[tuple[str, str], ...] = ()

    def subject_of(self, cell: Cell) -> str | None:
        """The participant the cell's model axis names, or None (not a data cell, or the table is unbound)."""
        if cell.header and self.axis == "COLUMNS":
            return None
        line = cell.column_id if self.axis == "COLUMNS" else cell.row_id
        return dict(self.subjects).get(line) if self.axis != UNRESOLVED else None


@dataclass(frozen=True)
class Roster:
    """The participants of one card, in the order established, and its table bindings."""

    participants: tuple[Participant, ...]
    tables: tuple[TableSubjects, ...] = ()

    def get(self, ident: str) -> Participant | None:
        """The participant with this id, or None."""
        return next((item for item in self.participants if item.id == ident), None)

    @property
    def this_model(self) -> Participant:
        """The disclosed model, `artifact:0`."""
        return self.participants[0]

    def of_kind(self, kind: str) -> tuple[Participant, ...]:
        """The participants of one kind, in order."""
        return tuple(item for item in self.participants if item.kind == kind)

    def parents(self) -> tuple[Participant, ...]:
        """The sources of the disclosed model's derivation."""
        return self.of_kind("PARENT")

    def find(self, designation: str) -> tuple[Participant, ...]:
        """The participants whose designation key equals this text's. Empty text finds nothing."""
        key = designation_key(designation)
        return tuple(item for item in self.participants if key and item.key == key)

    def table(self, ident: str) -> TableSubjects | None:
        """The binding of the table with this id, or None."""
        return next((item for item in self.tables if item.table == ident), None)


# ---------------------------------------------------------------------------------------------------
# Closed tables
# ---------------------------------------------------------------------------------------------------

_RELATION_OF_FIELD: dict[str, tuple[str, str]] = {
    "quantized": ("quantized_from", "quantization"),
    "merge": ("merged_from", "merge"),
    "finetune": ("finetuned_from", "finetune"),
    "adapter": ("finetuned_from", "adapter"),
}

# Lead-in label (normalized, no trailing colon) -> (kind, relationship, role).
_LEAD_INS: dict[str, tuple[str, str, str]] = {
    "base model": ("PARENT", "derived_from", ""),
    "parent model": ("PARENT", "derived_from", ""),
    "original model": ("PARENT", "derived_from", ""),
    "source model": ("PARENT", "derived_from", ""),
    "finetuned from model": ("PARENT", "finetuned_from", ""),
    "fine-tuned from model": ("PARENT", "finetuned_from", ""),
    "finetuned from": ("PARENT", "finetuned_from", ""),
    "fine-tuned from": ("PARENT", "finetuned_from", ""),
    "quantized from": ("PARENT", "quantized_from", ""),
    "merged from": ("PARENT", "merged_from", ""),
    "developed by": ("AGENT", "developed_by", "developer"),
    "created by": ("AGENT", "developed_by", "developer"),
    "maintained by": ("AGENT", "developed_by", "maintainer"),
    "shared by": ("AGENT", "developed_by", "publisher"),
    "funded by": ("AGENT", "developed_by", "funder"),
    "model developer": ("AGENT", "developed_by", "developer"),
    "author": ("AGENT", "developed_by", "author"),
    "authors": ("AGENT", "developed_by", "author"),
    "quantized by": ("AGENT", "developed_by", "quantizer"),
    "training data": ("DATASET", "trained_on", ""),
    "trained on": ("DATASET", "trained_on", ""),
    "dataset": ("DATASET", "trained_on", ""),
    "datasets": ("DATASET", "trained_on", ""),
    "other variants": ("SIBLING", "sibling", ""),
    "other sizes": ("SIBLING", "sibling", ""),
    "other models": ("SIBLING", "sibling", ""),
    "related models": ("SIBLING", "sibling", ""),
    "model family": ("SIBLING", "sibling", ""),
}
_SIBLING_LABELS = frozenset(label for label, entry in _LEAD_INS.items() if entry[0] == "SIBLING") | {
    "models in this family",
    "family",
}

# The relationship an announcing sentence's verb gives its operands.
_VERB_RELATIONSHIPS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"merg", re.IGNORECASE), "merged_from"),
    (re.compile(r"quanti[zs]", re.IGNORECASE), "quantized_from"),
    (re.compile(r"fine-?tun", re.IGNORECASE), "finetuned_from"),
)
_AUTHOR_VERB = re.compile(r"(?:by)\s*\Z", re.IGNORECASE)

_PLACEHOLDERS = frozenset(
    {"", "none", "n/a", "na", "tbd", "unknown", "-", "null", "~", "more information needed", "to be added"}
)
_SEPARATOR = re.compile(r"\s*(?:[,;\n]|\s&\s|\s\+\s|(?<![\w-])and(?![\w-]))\s*")
_NAME_TOKEN = re.compile(r"[A-Za-z0-9][\w.\-/:]*")
_FILE = re.compile(r"[\w.+\-]+\.(?:gguf|safetensors|bin|pt|pth|onnx|ckpt|npz|mlmodel)\b", re.IGNORECASE)
_CORNER_MODELS = frozenset({"model", "models", "name", "system", "systems", "checkpoint", "variant"})
_CORNER_MEASURES = frozenset(
    {"benchmark", "benchmarks", "task", "tasks", "metric", "metrics", "dataset", "datasets", "eval", "evaluation", "test", "category"}
)
_AGGREGATES = frozenset({"average", "avg", "mean", "overall", "total", "score", "scores"})
_OPEN_NAME_LIMIT = 80


def _placeholder(text: str) -> bool:
    folded = text.strip().strip("[]()*_` ").strip(".").casefold()
    return folded in _PLACEHOLDERS or folded.startswith("more information")


# ---------------------------------------------------------------------------------------------------
# The builder
# ---------------------------------------------------------------------------------------------------


@dataclass
class _Draft:
    id: str
    kind: str
    designation: str
    relationships: list[str]
    standing: str
    role: str
    bases: list[Basis] = field(default_factory=list)

    def freeze(self) -> Participant:
        return Participant(
            self.id, self.kind, self.designation, tuple(self.relationships), self.standing, self.role, tuple(self.bases)
        )


class _Builder:
    """Collects participants, merging mentions that share a designation key within one identity space."""

    def __init__(self) -> None:
        self.drafts: list[_Draft] = []
        self._counts: dict[str, int] = {}

    def add(
        self,
        kind: str,
        designation: str,
        relationship: str,
        standing: str,
        rule: str,
        anchors: tuple[Anchor, ...] = (),
        role: str = "",
        origin: str = "",
    ) -> _Draft:
        found = self._find(kind, designation)
        if found is None:
            prefix = "artifact" if kind in ARTIFACT_KINDS else _ID_PREFIX[kind]
            number = self._counts.get(prefix, 0)
            self._counts[prefix] = number + 1
            found = _Draft(f"{prefix}:{number}", kind, designation, [relationship], standing, role)
            self.drafts.append(found)
        else:
            if relationship not in found.relationships:
                found.relationships.append(relationship)
            if standing == "EXPLICIT":
                found.standing = "EXPLICIT"
            if role and not found.role:
                found.role = role
        found.bases.append(Basis(rule, relationship, anchors, origin))
        return found

    def _find(self, kind: str, designation: str) -> _Draft | None:
        key = designation_key(designation)
        if not key:
            return None
        artifact = kind in ARTIFACT_KINDS
        for draft in self.drafts:
            if draft.kind == "THIS_MODEL" and kind != "THIS_MODEL":
                continue  # a mention never merges into the disclosed model; binding reports the clash
            same_space = (draft.kind in ARTIFACT_KINDS) == artifact and (artifact or draft.kind == kind)
            if same_space and designation_key(draft.designation) == key:
                return draft
        return None

    def roster(self, tables: list[TableSubjects]) -> Roster:
        return Roster(tuple(draft.freeze() for draft in self.drafts), tuple(tables))


# ---------------------------------------------------------------------------------------------------
# Operands
# ---------------------------------------------------------------------------------------------------


def _marked(observation: Observation, low: int, high: int) -> tuple[int, int] | None:
    """The range of the link or code run that starts the stretch `[low, high)`, or None."""
    for piece in observation.pieces:
        if (piece.code or piece.href is not None) and piece.span[0] <= low < piece.span[1] and not piece.image:
            return max(low, piece.span[0]), min(high, piece.span[1])
    return None


def _operands(
    observation: Observation, start: int, end: int, *, open_name: bool
) -> list[tuple[str, tuple[int, int]]]:
    """The designations in the stretch `[start, end)` of an observation's text, each with its range.

    The stretch is cut at commas, semicolons, ampersands, plus signs and "and". An operand is the whole text of a
    link or code span at its start; otherwise (for `open_name` operands, a person or an organisation) its whole
    text when short, and otherwise (a model) its first token when that is shaped like a model name: it holds a
    digit, a "-", "_", "/" or "." inside it, or starts with a capital. Placeholder operands ("TBD", "More
    information needed") and operands that fit none of these give nothing.
    """
    text = observation.text
    found: list[tuple[str, tuple[int, int]]] = []
    low = start
    for separator in [*_SEPARATOR.finditer(text, start, end), None]:
        high = end if separator is None else separator.start()
        item = _operand(observation, low, high, open_name)
        if item is not None:
            found.append(item)
        if separator is not None:
            low = separator.end()
    return found


def _operand(observation: Observation, low: int, high: int, open_name: bool) -> tuple[str, tuple[int, int]] | None:
    text = observation.text
    while low < high and text[low] in _MARKS:
        low += 1
    while high > low and text[high - 1] in " \t\n.:;,":
        high -= 1
    if low >= high or _placeholder(text[low:high]):
        return None
    mark = _marked(observation, low, high)
    if mark is not None:
        label = text[mark[0] : mark[1]].strip()
        return (label, mark) if label and not _placeholder(label) else None
    if open_name:
        label = text[low:high].strip(_MARKS)
        return (label, (low, low + len(label))) if label and len(label) <= _OPEN_NAME_LIMIT else None
    token = _NAME_TOKEN.match(text, low, high)
    if token is None:
        return None
    label = token.group(0).rstrip(".:/-")
    if not (any(ch.isdigit() or ch in "-_/." for ch in label) or label[:1].isupper()):
        return None
    return label, (token.start(), token.start() + len(label))


def _anchors(observation: Observation, span: tuple[int, int]) -> tuple[Anchor, ...]:
    return (Anchor(observation.block, span),)


# ---------------------------------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------------------------------


def read_participants(structure: CardStructure, readings: ContextReading, model_id: str | None = None) -> Roster:
    """The roster of a card.

    `readings` are the card's contexts and units (`units.read_contexts`) and `model_id` the repository id, the
    designation of the disclosed model. The reading is deterministic and total.
    """
    builder = _Builder()
    builder.add(
        "THIS_MODEL",
        model_id or "",
        "self",
        "EXPLICIT",
        "acquisition",
    )
    _front_matter(structure, builder)
    tables: list[TableSubjects] = []
    seen_files: set[str] = set()
    for unit in readings.units:
        context = readings.context(unit.context)
        functions = () if context is None else context.functions
        observation = structure.observations[unit.block]
        if unit.kind == "ITEM_INTRODUCTION":
            _lead_in(observation, unit, builder)
        elif unit.kind == "BODY":
            _sentence(observation, unit, functions, builder)
            _sibling_item(structure, readings, unit, observation, builder)
            _file_mention(observation, unit, functions, builder, seen_files)
        elif unit.kind == "CODE":
            _merge_configuration(observation, unit, builder)
        elif unit.kind == "TABLE":
            tables.append(_table(structure, observation, functions, builder, seen_files))
    return builder.roster(tables)


def _front_matter(structure: CardStructure, builder: _Builder) -> None:
    """Parents, datasets and the runtime library of the YAML front matter."""
    if not structure.blocks or structure.blocks[0].kind != "HEADER":
        return
    observation = structure.observations[0]
    try:
        data = yaml.load(observation.text, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return
    if not isinstance(data, dict):
        return

    def anchor(value: str) -> tuple[Anchor, ...]:
        found = observation.text.find(value)
        return _anchors(observation, (found, found + len(value)) if found >= 0 else (0, len(observation.text)))

    def values(key: str) -> list[str]:
        raw = data.get(key)
        items = raw if isinstance(raw, list) else [raw]
        return [item.strip() for item in items if isinstance(item, str) and not _placeholder(item)]

    declared = data.get("base_model_relation")
    relationship, role = _RELATION_OF_FIELD.get(declared if isinstance(declared, str) else "", ("derived_from", ""))
    for number, value in enumerate(values("base_model")):
        builder.add(
            "PARENT", value, relationship, "EXPLICIT", "front-matter", anchor(value), origin=f"base_model[{number}]"
        )
        if role and not builder.drafts[0].role:
            builder.drafts[0].role = role
    for number, value in enumerate(values("datasets")):
        builder.add("DATASET", value, "trained_on", "EXPLICIT", "front-matter", anchor(value), origin=f"datasets[{number}]")
    for value in values("library_name"):
        builder.add("RUNTIME", value, "runs_with", "EXPLICIT", "front-matter", anchor(value), origin="library_name")


def _lead_in_key(text: str) -> str:
    return text.strip().strip(_MARKS).rstrip(":").strip().casefold()


def _lead_in(observation: Observation, unit: Unit, builder: _Builder) -> None:
    """The participants a lead-in item ("**Developed by:** X") names, from the item's own text after the lead-in."""
    entry = _LEAD_INS.get(_lead_in_key(unit.text))
    if entry is None:
        return
    kind, relationship, role = entry
    text = observation.text
    end = next((cut for cut in sentence_cuts(observation) if cut > unit.span[1]), len(text))
    for designation, span in _operands(observation, unit.span[1], end, open_name=kind == "AGENT"):
        builder.add(
            kind,
            designation,
            relationship,
            "EXPLICIT" if kind != "SIBLING" else "SUPPORTED",
            "lead-in",
            _anchors(observation, span),
            role,
        )


def _sentence(observation: Observation, unit: Unit, functions: tuple[str, ...], builder: _Builder) -> None:
    """The parents and authors a sentence announces ("A merged version of X and Y", "Developed by Z")."""
    found = announced(unit.text, tuple(function for function in functions if function in ("DERIVATION", "PROVENANCE")))
    if found is None:
        return
    cue = unit.text[found.cue[0] : found.cue[1]]
    origin = unit.span[0] + found.operand
    end = next((cut for cut in sentence_cuts(observation) if cut > origin), len(observation.text))
    by_cue = _AUTHOR_VERB.search(cue) is not None
    for designation, span in _operands(observation, origin, end, open_name=by_cue):
        if by_cue:
            builder.add("AGENT", designation, "developed_by", "EXPLICIT", "announcement", _anchors(observation, span))
        else:
            builder.add(
                "PARENT", designation, _verb_relationship(cue), "EXPLICIT", "announcement", _anchors(observation, span)
            )


def _verb_relationship(cue: str) -> str:
    return next((relationship for pattern, relationship in _VERB_RELATIONSHIPS if pattern.search(cue)), "derived_from")


def _sibling_item(
    structure: CardStructure, readings: ContextReading, unit: Unit, observation: Observation, builder: _Builder
) -> None:
    """A list item under a sibling heading ("Other variants") names a sibling release."""
    context = readings.context(unit.context)
    if context is None or unit.item is None or not context.introducer:
        return
    anchor = context.introducer[0]
    label = _lead_in_key(structure.observations[anchor.block].text[anchor.span[0] : anchor.span[1]])
    if label not in _SIBLING_LABELS or unit.block == anchor.block:
        return
    for designation, span in _operands(observation, unit.span[0], unit.span[1], open_name=False)[:1]:
        builder.add("SIBLING", designation, "sibling", "SUPPORTED", "sibling-list", _anchors(observation, span))


def _file_mention(
    observation: Observation, unit: Unit, functions: tuple[str, ...], builder: _Builder, seen: set[str]
) -> None:
    """A weight file named in a distribution context is a variant the repository holds."""
    if unit.item is None or "DISTRIBUTION" not in functions:
        return
    found = _FILE.search(unit.text)
    if found is not None:
        _variant(observation, unit.span[0] + found.start(), unit.span[0] + found.end(), builder, seen)


def _variant(observation: Observation, low: int, high: int, builder: _Builder, seen: set[str]) -> None:
    name = observation.text[low:high]
    if name.casefold() in seen:
        return
    seen.add(name.casefold())
    lowered = name.casefold()
    role = "projector" if "mmproj" in lowered else "adapter" if ("lora" in lowered or "adapter" in lowered) else ""
    builder.add("VARIANT", name, "variant", "SUPPORTED", "distributed-file", _anchors(observation, (low, high)), role)


# ---------------------------------------------------------------------------------------------------
# Merge configurations
# ---------------------------------------------------------------------------------------------------


def _merge_configuration(observation: Observation, unit: Unit, builder: _Builder) -> None:
    """One parent per distinct model a mergekit-style YAML fence names, and its merge base."""
    try:
        data = yaml.load(observation.text, Loader=yaml.BaseLoader)
    except yaml.YAMLError:
        return
    if not isinstance(data, dict) or not ({"merge_method", "slices"} & data.keys() or "models" in data):
        return
    named: list[tuple[str, str]] = []
    for entry in _entries(data.get("models")):
        named.append((entry, ""))
    for piece in _entries_of(data.get("slices")):
        for source in _entries_of(piece.get("sources") if isinstance(piece, dict) else None):
            if isinstance(source, dict):
                named.append((_model_name(source.get("model")), ""))
    base = data.get("base_model")
    if isinstance(base, str):
        named.append((base, "merge-base"))
    for designation, role in named:
        value = designation.strip()
        if not value or _placeholder(value):
            continue
        found = observation.text.find(value)
        span = (found, found + len(value)) if found >= 0 else (0, len(observation.text))
        builder.add("PARENT", value, "merged_from", "EXPLICIT", "merge-config", _anchors(observation, span), role)


def _entries_of(value: object) -> list[object]:
    return list(value) if isinstance(value, list) else []


def _entries(value: object) -> list[str]:
    """The model names of a `models:` list: `- model: X`, `- model: {path: X}` or `- X`."""
    names: list[str] = []
    for item in _entries_of(value):
        if isinstance(item, dict):
            names.append(_model_name(item.get("model")))
        elif isinstance(item, str):
            names.append(item)
    return names


def _model_name(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and isinstance(value.get("path"), str):
        return str(value["path"])
    return ""


# ---------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------


def _subject_like(text: str) -> bool:
    folded = text.strip().casefold()
    return (
        bool(folded)
        and any(ch.isalpha() for ch in folded)
        and not _placeholder(folded)
        and folded not in _AGGREGATES
    )


def _table_of(structure: CardStructure, observation: Observation) -> Table | None:
    return next((g.table for g in structure.groups if g.table is not None and g.table.block == observation.block), None)


def _table(
    structure: CardStructure, observation: Observation, functions: tuple[str, ...], builder: _Builder, seen: set[str]
) -> TableSubjects:
    """Bind a table's model axis, and name the weight files of a distribution table."""
    table = _table_of(structure, observation)
    if table is None:
        return TableSubjects(f"table:{observation.block}", UNRESOLVED)
    if "DISTRIBUTION" in functions:
        base = observation.content[0]
        for row in table.rows:
            if not row.header and row.cells:
                first = row.cells[0]  # a TABLE observation keeps its rows exactly, markup included
                origin = first.span[0] - base
                found = _FILE.search(observation.text[origin : first.span[1] - base])
                if found is not None:
                    _variant(observation, origin + found.start(), origin + found.end(), builder, seen)
    if "REPORTED_BEHAVIOR" not in functions:
        return TableSubjects(table.id, UNRESOLVED)
    axis = _axis(table, builder.drafts[0].designation)
    if axis == UNRESOLVED:
        return TableSubjects(table.id, UNRESOLVED)
    return _bind_axis(table, axis, observation, builder)


def _lines(table: Table, axis: str) -> tuple[list[Cell], list[Cell]]:
    """(model-axis cells, measure-axis cells): the header cells past the corner, and the first-column body cells."""
    header = table.header
    heads = [] if header is None else [cell for cell in header.cells[1:]]
    sides = [row.cells[0] for row in table.rows if not row.header and row.cells]
    return (heads, sides) if axis == "COLUMNS" else (sides, heads)


def _axis(table: Table, this_designation: str) -> str:
    """COLUMNS or ROWS: which axis of the table holds the models; UNRESOLVED when nothing settles it."""
    header = table.header
    if header is None or len(header.cells) < 2 or len(table.rows) < 2:
        return UNRESOLVED
    key = designation_key(this_designation)
    holds = {
        axis: key != "" and any(designation_key(cell.text) == key for cell in _lines(table, axis)[0])
        for axis in ("COLUMNS", "ROWS")
    }
    if holds["COLUMNS"] != holds["ROWS"]:
        return "COLUMNS" if holds["COLUMNS"] else "ROWS"
    if holds["COLUMNS"]:
        return UNRESOLVED
    corner = header.cells[0].text.strip().casefold()
    if corner in _CORNER_MODELS:
        return "ROWS"
    if corner in _CORNER_MEASURES:
        return "COLUMNS"
    return UNRESOLVED


def _bind_axis(table: Table, axis: str, observation: Observation, builder: _Builder) -> TableSubjects:
    base = observation.content[0]
    models, measures = _lines(table, axis)
    subjects: list[tuple[str, str]] = []
    benches: list[tuple[str, str]] = []
    this_key = designation_key(builder.drafts[0].designation)

    def line(cell: Cell) -> str:
        return cell.column_id if cell.header else cell.row_id

    def where(cell: Cell) -> tuple[Anchor, ...]:
        return _anchors(observation, (cell.span[0] - base, cell.span[1] - base))

    for cell in models:
        if not _subject_like(cell.text):
            continue
        label = cell.text.strip()
        if this_key and designation_key(label) == this_key:
            builder.drafts[0].bases.append(Basis("table-axis", "self", where(cell), axis))
            subjects.append((_line_of(axis, cell), builder.drafts[0].id))
            continue
        draft = builder.add("COMPARISON", label, "compared_with", "SUPPORTED", "table-axis", where(cell), origin=axis)
        subjects.append((_line_of(axis, cell), draft.id))
    for cell in measures:
        if cell.text.strip() and any(ch.isalpha() for ch in cell.text) and not _placeholder(cell.text):
            draft = builder.add(
                "BENCHMARK", cell.text.strip(), "evaluated_on", "SUPPORTED", "table-axis", where(cell), origin=axis
            )
            benches.append((_line_of("ROWS" if axis == "COLUMNS" else "COLUMNS", cell), draft.id))
    return TableSubjects(table.id, axis, tuple(subjects), tuple(benches))


def _line_of(axis: str, cell: Cell) -> str:
    """The id of the line of `axis` a cell stands on: its column for COLUMNS, its row for ROWS."""
    return cell.column_id if axis == "COLUMNS" else cell.row_id
