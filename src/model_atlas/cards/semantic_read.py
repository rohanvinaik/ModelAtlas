r"""Semantic read: the closure and the entry of the semantic card reader (F6).

`read_semantic_card(card_text)` is the card analog of the Story Engine's `read_semantic_document` with its
`_close_reading` fixpoint. It reads one model card into a `CardReading`: warranted scoped statements, the relations
between them, and typed residuals for everything it could not settle. It is standalone and bank-free: no network, no
model, no database, and no facet or anchor vocabulary (topology section 7). A capability no vocabulary knows is read
all the same, with its exact literal operand.

The orchestration, in order:

1. Every leading byte order mark is dropped, so all the readers share one frame.
2. The structure (`structure.read_structure`), the contexts and units (`units.read_contexts`, over the topology
   anchors of `sections`) and the roster of participants (`participants.read_participants`) are read.
3. The YAML front matter is read as KNOWN statements (`frontmatter.read_frontmatter`). Its subject, which that module
   writes as the bare word `this_model`, is rebound to the roster's id of the disclosed model, so every statement of the
   reading names a participant of the roster.
4. The closure (`close_reading`, below) reads every contextual object with the seven channel readers (derivation,
   capability, training, operating conditions, reported behavior, limitations and provenance, and the compositional
   reader), reconciles them, and settles the roster until nothing new is established.
5. An `UNREAD_LITERAL` residual is added for every BODY unit that no statement, relation or residual accounts for:
   nothing the card says is dropped without a record.

The closure. A reading is a function of the card and the roster: the participants and their relationships to the
disclosed artifact. The roster is first read from the card's structure. A channel reader can establish a relationship
the structure did not: a lineage clause the roster reader did not cut, a dataset the card names, an author. Such a
statement, about the disclosed model, positive and asserted, resolved, and naming a designation no participant has,
ESTABLISHES that participant (`extend_roster`): a parent for a lineage kind, a dataset for `trained_on`, an agent for
`developed_by`. It is standing SUPPORTED, since it rests on a read statement and not on a closed rule of the source's
structure. A roster that grew changes what every earlier reading was bound against: "the base model" that named no
parent now names one, and "it" that was one of one artifact is now one of two. So the old readings are dropped, never
kept beside the new ones, and every contextual object is read again against the grown roster, the graph rebuilt from
the current evidence only. The loop repeats until a pass establishes nothing, and it must end: each pass adds at
least one participant, a designation that a participant has is never added again, and a statement's value is a
substring of the card. A reading that is read again with the same roster is the same reading: ids are built from
spans, predicates and participant ids, never from a counter of the pass.

Spans. The training and the limitations readers write a span as a range of one block's visible text and name the
block in the record's `source_ref`; the other readers and both reconcilers use card offsets. `absolute` carries the
first two to card offsets at the boundary, so every record of a reading is placed in one coordinate system. Ids are
unchanged (the block is already in them).

Where a statement stands. The seven readers read a context's whole extent, so a unit that a narrower context governs
(a sentence that announces its own kind inside a section, a list inside a section) is read by every context around it
too. The one context that governs a unit is `Unit.context`. The reads of one occurrence are therefore reconciled
together, in the context that governs it, as views of that one occurrence (`reconcile.reconcile_reads`): agreeing
views merge with the union of their evidence; views that disagree about the subject are kept, withheld and named as a
`COMPETING_SCOPE` residual unless the governing context settles it. A statement that lies in no unit is reconciled in
the first context that read it. A relation follows the statements it stands on, and a residual is reconciled in the
context it names.

Then the cross-occurrence reconciler (`reconcile.reconcile_occurrences`) compares what the card establishes about each
participant across different occurrences (front matter against body) and surfaces a conflict as a
`CONFLICTING_DISCLOSURE` residual, with both occurrences kept and the disputed statements withheld.

Order and identity. A statement's, relation's or residual's id is a function of its source span, predicate and
participants. The front-matter statements come first in their key order; the others follow in card order (span, then
id); relations and residuals are in card order too. The same card gives the same reading, value for value.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib, `contract` and `standing`, and
the card modules `binding`, `capability`, `derivation`, `frontmatter`, `governed`, `limitations`, `observations`,
`operating`, `participants`, `reconcile`, `relations`, `reported`, `statement`, `structure`, `training` and `units`.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from ..contract import EvidenceType, Provenance
from ..standing import Resolution, Status
from .binding import frame_of
from .capability import read_capability
from .derivation import read_derivation
from .frontmatter import read_frontmatter
from .governed import read_compositional
from .limitations import read_limitations
from .observations import Anchor, Observation
from .operating import read_operating
from .participants import Basis, Participant, Roster, designation_key, read_participants
from .reconcile import LINEAGE_KINDS, Read, reconcile_occurrences, reconcile_reads
from .relations import ARTIFACT_KINDS, Relation, Residual
from .reported import read_reported
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Statement
from .structure import CardStructure, read_structure
from .training import read_training
from .units import Context, ContextReading, Unit, read_contexts

READER_VERSION = "card_reader:2"
"""The version of this reader, which every `CardReading` it makes carries."""

FAMILY = "semantic_read"
"""The reading family of the residuals this module makes itself."""

SOURCE_FAMILY = "source"
"""The family of an unread unit whose governing context names no single function."""

_BOM = "\ufeff"
_NAME_SHAPE = re.compile(r"[A-Za-z0-9][\w.\-/:]*\Z")

_KIND_OF_PREDICATE: dict[str, str] = {
    **{kind: "PARENT" for kind in LINEAGE_KINDS},
    "trained_on": "DATASET",
    "developed_by": "AGENT",
}
"""The participant kind that a statement of this predicate, about the disclosed model, establishes."""

_ID_PREFIX: dict[str, str] = {"PARENT": "artifact", "DATASET": "dataset", "AGENT": "agent"}
_ESTABLISHED = "closure-statement"
"""The `Basis.rule` of a participant that a read statement established."""


@dataclass(frozen=True)
class CardReading:
    """The reading of one card: its statements, the relations between them, its residuals, and the reader's version.

    Every statement's subject is a participant of the roster. A residual is a span the reader could not settle, with
    its verbatim source and the alternatives that survive.

    The recognition scaffold (additive; both default empty, and neither takes part in equality or hashing, so a
    reading's identity is that of the four fields above). `governing_context` maps a record's id (a statement's, a
    relation's, a residual's) to the id of the context that governs it; a record the reader placed in no context
    (a front-matter statement, a relation or residual that names none) is absent. `context_functions` maps a
    context's id to `(its candidate functions in sections.FUNCTIONS order, its standing)`; it holds every context of
    the card. `source_text` holds the BOM-stripped input addressed by the records' absolute spans.
    It also stays out of comparison and hashing.
    """

    statements: tuple[Statement, ...]
    relations: tuple[Relation, ...]
    residuals: tuple[Residual, ...]
    reader_version: str
    governing_context: Mapping[str, str] = field(default_factory=dict, compare=False, hash=False)
    context_functions: Mapping[str, tuple[tuple[str, ...], str]] = field(
        default_factory=dict, compare=False, hash=False
    )
    source_text: str = field(default="", compare=False, hash=False, repr=False)


@dataclass(frozen=True)
class Environment:
    """What a channel reader reads against: the card's structure, its contexts and units, and the current roster."""

    structure: CardStructure
    readings: ContextReading
    roster: Roster


Reader = Callable[[Environment, Context], Read]
"""A channel reader as the orchestration calls it: one contextual object in, `{statements, relations, residuals}` out."""


def _derivation(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    return read_derivation(context, roster=env.roster, observations=env.structure.observations, frame=frame)


def _capability(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    return read_capability(
        context,
        roster=env.roster,
        observations=env.structure.observations,
        units=env.readings.units_in(context.id),
        frame=frame,
        parent=env.readings.context(context.parent),
    )


def _training(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    read = read_training(context, roster=env.roster, observations=env.structure.observations, frame=frame)
    return absolute(read, env.structure.observations)


def _operating(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    return read_operating(context, roster=env.roster, observations=env.structure.observations, frame=frame)


def _reported(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    return read_reported(context, roster=env.roster, observations=env.structure.observations, frame=frame)


def _limitations(env: Environment, context: Context) -> Read:
    read = read_limitations(context, roster=env.roster, observations=env.structure, readings=env.readings)
    return absolute(read, env.structure.observations)


def _compositional(env: Environment, context: Context) -> Read:
    frame = frame_of(env.structure, env.readings, env.roster, context)
    return read_compositional(
        context, roster=env.roster, observations=env.structure.observations, readings=env.readings, frame=frame
    )


CHANNEL_READERS: tuple[tuple[str, Reader], ...] = (
    ("derivation", _derivation),
    ("capability", _capability),
    ("training", _training),
    ("operating", _operating),
    ("reported", _reported),
    ("limitations", _limitations),
    ("governed", _compositional),
)
"""The six channel readers and the compositional reader, in the order their views are named and reconciled."""


_BLOCK_REF = re.compile(r"(?:block:|u:)(\d+)(?::|\Z)")


def _block_of_ref(source_ref: str) -> int | None:
    found = _BLOCK_REF.match(source_ref)
    return int(found.group(1)) if found else None


def absolute(read: Read, observations: Sequence[Observation]) -> Read:
    """`read` with every span in card offsets.

    Training and limitations write their spans as ranges of one block's visible text and name the block in the
    `source_ref` (`block:N`, or the unit id `u:N:lo:hi`); every other reader, and the reconcilers, use card offsets. A
    record whose `source_ref` names no block, or whose span does not lie in it, is unchanged. Ids and evidence are
    unchanged: the block is already in them.
    """

    def carried(source_ref: str, span: tuple[int, int] | None) -> tuple[int, int] | None:
        block = _block_of_ref(source_ref)
        if span is None or block is None or block >= len(observations):
            return span
        observation = observations[block]
        if span[0] < 0 or span[1] > len(observation.text) or span[0] > span[1]:
            return span
        return observation.source_span(*span)

    statements = [replace(item, span=carried(item.source_ref, item.span)) for item in read["statements"]]
    relations = []
    for relation in read["relations"]:
        operands = tuple(
            replace(item, span=carried(relation.source_ref, item.span)) if item.span is not None else item
            for item in relation.operands
        )
        relations.append(replace(relation, span=carried(relation.source_ref, relation.span), operands=operands))
    residuals = [replace(item, span=carried(item.source_ref, item.span) or item.span) for item in read["residuals"]]
    return {"statements": statements, "relations": relations, "residuals": residuals}


# ---------------------------------------------------------------------------
# Where a card span sits: the unit that governs it.
# ---------------------------------------------------------------------------


class _Units:
    """The units of a card by their card spans, which partition the card's blocks in document order."""

    def __init__(self, structure: CardStructure, readings: ContextReading) -> None:
        rows = [
            (*structure.observations[unit.block].source_span(*unit.span), unit)
            for unit in readings.units
            if unit.span[0] < unit.span[1]
        ]
        rows.sort(key=lambda row: (row[0], row[1], row[2].id))
        self.rows = rows
        self.starts = [row[0] for row in rows]

    def covering(self, span: tuple[int, int] | None) -> list[Unit]:
        """The units a card span overlaps; a span of no width, the unit that holds its offset."""
        if span is None:
            return []
        low, high = span
        found: list[Unit] = []
        index = max(bisect_right(self.starts, low) - 1, 0)
        while index < len(self.rows) and self.rows[index][0] <= max(high - 1, low):
            start, stop, unit = self.rows[index]
            if stop > low and start <= max(high - 1, low):
                found.append(unit)
            index += 1
        return found

    def owner(self, span: tuple[int, int] | None) -> str | None:
        """The id of the context that governs the unit holding the start of the span, or None."""
        if span is None:
            return None
        for unit in self.covering((span[0], span[0] + 1)):
            return unit.context
        return None

    def of_residual(self, residual: Residual) -> list[Unit]:
        """The units a residual stands on: the unit its `source_ref` names, else the units its card span overlaps,
        else (a span of no width) the units whose text holds its verbatim source."""
        by_id = [row[2] for row in self.rows if row[2].id == residual.source_ref]
        if by_id:
            return by_id
        if residual.span[0] < residual.span[1]:
            return self.covering(residual.span)
        verbatim = residual.source.strip()
        return [row[2] for row in self.rows if verbatim and verbatim in row[2].text]

    def card_span(self, unit: Unit, structure: CardStructure) -> tuple[int, int]:
        """The card range of a unit's text."""
        return structure.observations[unit.block].source_span(*unit.span)


# ---------------------------------------------------------------------------
# One pass: every contextual object read, reconciled, and assembled.
# ---------------------------------------------------------------------------


def _empty() -> Read:
    return {"statements": [], "relations": [], "residuals": []}


def _anchor_of(observations: Sequence[Observation], span: tuple[int, int] | None) -> tuple[Anchor, ...]:
    """The anchor of a card span: the block it starts in and its range in that block's visible text, or none."""
    if span is None:
        return ()
    for observation in observations:
        low, high = observation.content
        if low <= span[0] < high:
            start = _visible(observation, span[0], end=False)
            stop = _visible(observation, span[1], end=True)
            if start is None or stop is None or start >= stop:
                return ()
            return (Anchor(observation.block, (start, stop)),)
    return ()


def _visible(observation: Observation, offset: int, *, end: bool) -> int | None:
    for piece in observation.pieces:
        first, last = piece.source
        if (first < offset <= last) if end else (first <= offset < last):
            return piece.span[0] + offset - first
    return None


def _read_contexts(env: Environment, readers: Sequence[tuple[str, Reader]]) -> dict[str, list[tuple[str, Read]]]:
    """Every contextual object read by every channel reader against the roster of `env`, in context order."""
    return {
        context.id: [(name, reader(env, context)) for name, reader in readers] for context in env.readings.contexts
    }


def _assemble(
    env: Environment, reads: dict[str, list[tuple[str, Read]]], units: _Units
) -> tuple[Read, dict[str, str]]:
    """The graph of the reads: reconciled in the governing contexts, then across occurrences; and the context that
    governs each statement the contexts read (statement id to context id).

    The graph is built from `reads` alone, so a context that was read again leaves nothing of its old reading behind.
    """
    observations = env.structure.observations
    order = {context.id: number for number, context in enumerate(env.readings.contexts)}
    # Where each statement stands: the context that governs its unit, else the first that read it.
    statement_owner: dict[str, str] = {}
    for context in env.readings.contexts:
        for _, read in reads[context.id]:
            for statement in read["statements"]:
                statement_owner.setdefault(statement.id, units.owner(statement.span) or context.id)
    views: dict[str, dict[str, Read]] = {}
    for context in env.readings.contexts:
        for name, read in reads[context.id]:
            view = f"{context.id}:{name}"
            for statement in read["statements"]:
                _view(views, statement_owner[statement.id], view)["statements"].append(statement)
            for relation in read["relations"]:
                owner = _relation_owner(relation, statement_owner, units, order, context.id)
                _view(views, owner, view)["relations"].append(relation)
            for residual in read["residuals"]:
                owner = residual.context if residual.context in order else context.id
                _view(views, owner, view)["residuals"].append(residual)
    whole = _empty()
    seen: dict[str, set[str]] = {"statements": set(), "relations": set(), "residuals": set()}
    for owner in sorted(views, key=lambda ident: order[ident]):
        governing = env.readings.context(owner)
        assert governing is not None  # `owner` is a context id by construction
        frame = frame_of(env.structure, env.readings, env.roster, governing)
        closed, open_ = _split_open(_aligned(views[owner]))
        one = reconcile_reads(
            governing, list(closed.items()), roster=env.roster, observations=observations, frame=frame
        )
        one["statements"] = [*one["statements"], *open_]
        for key in whole:
            for item in one[key]:
                if item.id not in seen[key]:
                    seen[key].add(item.id)
                    whole[key].append(item)
    return reconcile_occurrences(whole, roster=env.roster, observations=observations), statement_owner


GENERAL_READER = "governed"
"""The name of the compositional reader: it reads a construction (a governing predicate over its members), not a family."""


def _dimensions(statement: Statement) -> tuple[str, str, str, str, str] | None:
    body = statement.body
    if not isinstance(body, Literal):
        return None
    return body.subject, body.polarity, body.modality, body.attribution, body.condition


def _aligned(views: dict[str, Read]) -> dict[str, Read]:
    """The views of one occurrence, with the compositional reader's dimensions aligned to a family reader's.

    A family reader reads its own grammar ("Requires X" is necessary); the compositional reader reads the
    construction, and puts X as an asserted member. Where the two read one literal (one span, predicate and value) of
    one subject with one polarity, and the family readers agree on the other dimensions (modality, attribution,
    condition), the compositional reader's statement takes theirs, so the reconciler merges the two as one reading
    instead of withholding both as competing. A different subject or polarity is a real disagreement and is left
    to the reconciler.
    """
    fixed: dict[tuple[object, ...], set[tuple[str, str, str, str, str]]] = {}
    for name, read in views.items():
        if name.rpartition(":")[2] != GENERAL_READER:
            for statement in read["statements"]:
                found = _dimensions(statement)
                if found is not None and isinstance(statement.body, Literal):
                    fixed.setdefault(_key(statement), set()).add(found)
    out: dict[str, Read] = {}
    for name, read in views.items():
        if name.rpartition(":")[2] != GENERAL_READER:
            out[name] = read
            continue
        statements: list[Statement] = []
        for statement in read["statements"]:
            statements.append(_aligned_statement(statement, fixed.get(_key(statement), set())))
        out[name] = {"statements": statements, "relations": read["relations"], "residuals": read["residuals"]}
    return out


def _key(statement: Statement) -> tuple[object, ...]:
    body = statement.body
    if not isinstance(body, Literal):
        return (statement.id,)
    return (statement.span, body.predicate, body.value)


def _aligned_statement(statement: Statement, readings: set[tuple[str, str, str, str, str]]) -> Statement:
    body = statement.body
    if not isinstance(body, Literal) or len(readings) != 1:
        return statement
    subject, polarity, modality, attribution, condition = next(iter(readings))
    if (subject, polarity) != (body.subject, body.polarity):
        return statement
    return replace(statement, body=replace(body, modality=modality, attribution=attribution, condition=condition))


def _split_open(views: dict[str, Read]) -> tuple[dict[str, Read], list[Statement]]:
    """The views for the reconciler, and the statements that stand outside it.

    `reconcile_reads` judges a literal by its predicate: one that is not an artifact relationship is dropped as
    unread. A claim the limitations reader reads has the clause's own words as its predicate ("produces", "cannot
    render") and names the artifact relationship in the `Relation` that stands on it (`limited_by`). It is a reading
    the reconciler has no key for, so it is kept as read, whole, once per id, with its relation. A statement with a
    blank operand, or with no artifact relation standing on it, stays with the reconciler, which sets it aside as
    unread.
    """
    carried = {
        operand.ref
        for read in views.values()
        for relation in read["relations"]
        if relation.kind in ARTIFACT_KINDS
        for operand in relation.operands
        if operand.kind == "STATEMENT"
    }
    closed: dict[str, Read] = {}
    kept: list[Statement] = []
    for name, read in views.items():
        statements: list[Statement] = []
        for statement in read["statements"]:
            body = statement.body
            if isinstance(body, Literal) and body.predicate not in ARTIFACT_KINDS and statement.id in carried and body.value.strip():
                kept.append(statement)
            else:
                statements.append(statement)
        closed[name] = {"statements": statements, "relations": read["relations"], "residuals": read["residuals"]}
    return closed, kept


def _view(views: dict[str, dict[str, Read]], owner: str, name: str) -> Read:
    return views.setdefault(owner, {}).setdefault(name, _empty())


def _relation_owner(
    relation: Relation, statement_owner: dict[str, str], units: _Units, order: dict[str, int], produced_in: str
) -> str:
    """The context a relation is reconciled in: that of the first statement it stands on, else of its own span."""
    for operand in relation.operands:
        if operand.kind == "STATEMENT" and operand.ref in statement_owner:
            return statement_owner[operand.ref]
    owner = units.owner(relation.span)
    if owner is not None:
        return owner
    return relation.context if relation.context in order else produced_in


# ---------------------------------------------------------------------------
# The roster, settled by what the reading establishes.
# ---------------------------------------------------------------------------


def _name_shaped(text: str) -> bool:
    """Whether a value is one token shaped like a name: it holds a digit or `-_/.:` inside it, or starts uppercase."""
    return bool(_NAME_SHAPE.match(text)) and (any(ch.isdigit() or ch in "-_/.:" for ch in text) or text[:1].isupper())


def _established(statement: Statement, roster: Roster) -> tuple[str, str] | None:
    """The `(kind, designation)` of the participant a statement establishes, or None.

    The statement must be a literal of the disclosed model, positive, asserted, unconditioned, made by the card itself,
    resolved and not withheld, with a predicate that names a participant and a value no participant already designates.
    """
    body = statement.body
    if not isinstance(body, Literal) or body.subject != roster.this_model.id:
        return None
    standing = statement.standing
    if standing.status is Status.PROPOSED or standing.resolution is not Resolution.RESOLVED:
        return None
    kind = _KIND_OF_PREDICATE.get(body.predicate)
    plain = body.polarity == "positive" and body.modality == ASSERTED and not body.condition
    value = body.value.strip()
    if kind is None or not plain or body.attribution != DEFAULT_ATTRIBUTION:
        return None
    if not designation_key(value) or roster.find(value) or not _name_shaped(value):
        return None
    return kind, value


def extend_roster(roster: Roster, statements: Sequence[Statement], observations: Sequence[Observation]) -> Roster:
    """The roster with every participant that `statements` establish, or `roster` itself when they establish none.

    The module docstring says what establishes a participant. A participant is added once per designation, in the order
    of the statements, with the next identity of its kind (`artifact:N`, `dataset:N`, `agent:N`), standing SUPPORTED,
    and a `Basis` whose rule is `closure-statement`, whose relationship is the statement's predicate, whose `field` is
    the statement's id and whose anchor is the statement's span.
    """
    counts: dict[str, int] = {}
    for item in roster.participants:
        head, _, tail = item.id.partition(":")
        counts[head] = max(counts.get(head, 0), int(tail) + 1)
    known = list(roster.participants)
    for statement in statements:
        found = _established(statement, Roster(tuple(known), roster.tables))
        if found is None or not isinstance(statement.body, Literal):
            continue
        kind, designation = found
        prefix = _ID_PREFIX[kind]
        number = counts.get(prefix, 0)
        counts[prefix] = number + 1
        predicate = statement.body.predicate
        role = "developer" if kind == "AGENT" else ""
        basis = Basis(_ESTABLISHED, predicate, _anchor_of(observations, statement.span), statement.id)
        known.append(Participant(f"{prefix}:{number}", kind, designation, (predicate,), "SUPPORTED", role, (basis,)))
    return Roster(tuple(known), roster.tables) if len(known) > len(roster.participants) else roster


@dataclass(frozen=True)
class Round:
    """One pass of the closure that changed the roster: the participants it established and the contexts it re-read.

    `reread` are the ids of the contexts whose reading differs from the pass before, in context order.
    """

    established: tuple[str, ...]
    reread: tuple[str, ...]


@dataclass(frozen=True)
class ClosedReading:
    """What the closure settled: the graph, the roster it ends with and the rounds that grew the roster."""

    graph: Read
    roster: Roster
    rounds: tuple[Round, ...]
    statement_owner: Mapping[str, str] = field(default_factory=dict)
    """Statement id to the id of the context that governs it, from the final pass (empty when not threaded)."""


def close_reading(
    structure: CardStructure,
    readings: ContextReading,
    roster: Roster,
    readers: Sequence[tuple[str, Reader]] = CHANNEL_READERS,
) -> ClosedReading:
    """Read every contextual object until no read statement establishes a participant the roster lacks.

    Each pass reads every context against the current roster, rebuilds the graph from those reads, and asks which
    participants the graph's statements establish (`extend_roster`). None: the graph is final. Some: they are added, the
    contexts are read again (the old reads are replaced) and the graph rebuilt from the new ones. The module docstring
    says why this ends.
    """
    units = _Units(structure, readings)
    env = Environment(structure, readings, roster)
    reads = _read_contexts(env, readers)
    rounds: list[Round] = []
    while True:
        graph, owner = _assemble(env, reads, units)
        grown = extend_roster(env.roster, graph["statements"], structure.observations)
        if grown is env.roster:
            return ClosedReading(graph, env.roster, tuple(rounds), owner)
        names = tuple(item.id for item in grown.participants[len(env.roster.participants) :])
        env = Environment(structure, readings, grown)
        fresh = _read_contexts(env, readers)
        changed = tuple(ident for ident in fresh if fresh[ident] != reads[ident])
        rounds.append(Round(names, changed))
        reads = fresh


# ---------------------------------------------------------------------------
# The residuals of the unread, and the entry.
# ---------------------------------------------------------------------------


def _unread(structure: CardStructure, readings: ContextReading, graph: Read, units: _Units) -> list[Residual]:
    """An `UNREAD_LITERAL` residual for every BODY unit that no statement, relation or residual stands on."""
    accounted: set[str] = set()
    for statement in graph["statements"]:
        accounted.update(unit.id for unit in units.covering(statement.span))
    for relation in graph["relations"]:
        if not any(operand.kind == "STATEMENT" for operand in relation.operands):
            accounted.update(unit.id for unit in units.covering(relation.span))
    for residual in graph["residuals"]:
        accounted.update(unit.id for unit in units.of_residual(residual))
    found: list[Residual] = []
    for unit in readings.units:
        if unit.kind != "BODY" or unit.id in accounted:
            continue
        context = readings.context(unit.context)
        functions = () if context is None else context.functions
        family = functions[0].lower() if len(functions) == 1 else SOURCE_FAMILY
        found.append(
            Residual(
                id=f"res:{FAMILY}:{unit.id}:UNREAD_LITERAL",
                source_ref=unit.id,
                family=family,
                reason="UNREAD_LITERAL",
                span=units.card_span(unit, structure),
                source=unit.text,
                context=unit.context or "",
                evidence=(Provenance(EvidenceType.MODEL_CARD, unit.id, f"{FAMILY}.unread"),),
            )
        )
    return found


def _span_order(span: tuple[int, int] | None) -> tuple[int, int, int]:
    return (1, 0, 0) if span is None else (0, span[0], span[1])


def _frontmatter(text: str, roster: Roster) -> list[Statement]:
    """The front-matter statements, their subject (`this_model`, bare) rebound to the disclosed model's id."""
    bound: list[Statement] = []
    for statement in read_frontmatter(text):
        body = statement.body
        if isinstance(body, Literal) and body.subject == "this_model":
            statement = replace(statement, body=replace(body, subject=roster.this_model.id))
        bound.append(statement)
    return bound


def _scaffold(
    readings: ContextReading, owner: Mapping[str, str], statements: Sequence[Statement], graph: Read, residuals: Sequence[Residual]
) -> tuple[dict[str, str], dict[str, tuple[tuple[str, ...], str]]]:
    """The recognition scaffold: the governing context of each record, and the functions and standing of each context.

    A statement's context is that the closure placed it in; a relation's and a residual's is its own `context`. A
    record with no governing context is left out.
    """
    known = {context.id for context in readings.contexts}
    governing: dict[str, str] = {}
    for statement in statements:
        if statement.id in owner:
            governing[statement.id] = owner[statement.id]
    for item in (*graph["relations"], *residuals):
        if item.context in known:
            governing[item.id] = item.context
    functions = {context.id: (tuple(context.functions), context.standing) for context in readings.contexts}
    return governing, functions


def read_semantic_card(card_text: str, model_id: str | None = None) -> CardReading:
    """The semantic reading of `card_text`. The same card gives the same reading.

    `model_id` is the repository id, the designation of the disclosed model; the reading does not need it. The module
    docstring gives the order of the reading, the closure and the residuals.
    """
    text = card_text.lstrip(_BOM)
    structure = read_structure(text)
    readings = read_contexts(structure, model_id)
    roster = read_participants(structure, readings, model_id)
    closed = close_reading(structure, readings, roster)
    graph = closed.graph
    unread = _unread(structure, readings, graph, _Units(structure, readings))
    statements = sorted(graph["statements"], key=lambda item: (*_span_order(item.span), item.id))
    relations = sorted(graph["relations"], key=lambda item: (*_span_order(item.span), item.id))
    residuals = sorted([*graph["residuals"], *unread], key=lambda item: (*_span_order(item.span), item.id))
    governing, functions = _scaffold(readings, closed.statement_owner, statements, graph, residuals)
    return CardReading(
        statements=(*_frontmatter(text, closed.roster), *statements),
        relations=tuple(relations),
        residuals=tuple(residuals),
        reader_version=READER_VERSION,
        governing_context=governing,
        context_functions=functions,
        source_text=text,
    )


__all__ = [
    "CHANNEL_READERS",
    "FAMILY",
    "READER_VERSION",
    "SOURCE_FAMILY",
    "CardReading",
    "ClosedReading",
    "Environment",
    "Reader",
    "Round",
    "absolute",
    "close_reading",
    "extend_roster",
    "read_semantic_card",
]
