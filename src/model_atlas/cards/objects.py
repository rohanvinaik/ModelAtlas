r"""Objects: what a card reading is about, built before anything is placed (card-position-encode, design section 4, stage 2).

`build_objects(reading, model_id)` builds, from one `CardReading`, the objects its records concern, and attaches every
statement and relation to the object it is about. It is structure over the reading and nothing more: it assigns no
bank, no sign, no anchor and no meaning to any phrase. Which bank an object's observation bears on, and at what sign,
is the projection stage's work over the object-theory (Wave C); a residual's significance is a discovery by hand. The
module only answers "which object is this record about", from what the reader already established.

The objects, each in its own record type:

- an `ArtifactObject` for every artifact participant the reading names (an id of the form `artifact:N`, the roster's
  identity space): the disclosed model (`artifact:0`, always present, whatever the reading holds: the card was acquired
  as that repository's card), and every other artifact the reading's statements or relations point at (a parent, a
  quantization the repository holds, a sibling, a comparison subject). The subject binding is the reader's
  (`binding.py`): a statement's `subject` already names a participant, and it is consumed here, never re-decided;
- a `ConfigurationObject`: a circumstance that several records of one artifact are held under, as one object. It is
  established only where the card gives the same literal circumstance more than once for the same artifact: the
  `condition` of two or more statements of the reported and operating channels (`evaluated_on`, `requires`,
  `runs_with`), counted with the score relations that follow them, compared by their literal text casefolded with
  punctuation folded (the comparison `reconcile` makes). A `requires` or `runs_with` statement with no condition of its
  own that states that same circumstance as its operand joins it ("24 GB VRAM" the condition of a score and the
  operand of a requirement). A configuration is the object the records share; it is not the union of the per-bank
  things each of them might bear on, and two configurations of one artifact stay two objects;
- a `Transformation`: a construction-history edge between two artifact objects, taken from a lineage relation
  (`derived_from`, `finetuned_from`, `merged_from`, `quantized_from`): the derived object (the relation's subject) and
  the base object (its `parent` operand), the kind the reader read, and the relations that state it. An edge exists
  only for a lineage the reading admits: its proposition statement positive, asserted, resolved and not proposed. A
  lineage that is withheld, negated or only planned leaves both artifacts as objects and makes no edge. Two kinds
  stated for one pair ("derived_from" in front matter, "quantized_from" in the body) are two edges: which of them
  holds is not decided here.

An `Attachment` pairs a record id with the id of the object it concerns:

- a statement attaches to its configuration when it belongs to one, else to the artifact object its subject names;
- a relation attaches to the object of the statements it stands on (a score relation follows its evaluation
  statement, so a score is held by the configuration its evaluation was made under); a relation with no statement
  operand attaches to the artifact its `subject` operand names;
- whatever has no single object (an `Opaque` statement, a statement about a dataset or an author, a relation that
  spans several objects or whose subject the reader left open) is listed in `ObjectSet.unattached`. Nothing is
  attached by guess, and no record is dropped.

A configuration of one artifact is not shared with another: the holder is part of its identity, so "5-shot" under the
model and "5-shot" under its parent are two configurations. A configuration's id is made from the holder and the
folded text, so the same card gives the same ids and the pairing "this configuration, that score" is the same value
however the card orders them.

Nothing here carries a property across a transformation edge: that a model derives from a parent licenses no
inheritance, and what travels is decided downstream (Wave C, `transform`).

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`participants`, `relations`, `semantic_read` and `statement`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .participants import PARENT_RELATIONSHIPS
from .relations import Operand, Relation
from .semantic_read import CardReading
from .statement import ASSERTED, Literal, Statement, admission_code

DISCLOSED = "artifact:0"
"""The participant id of the disclosed model: always `artifact:0` (`participants`)."""

CONFIGURED_PREDICATES: frozenset[str] = frozenset({"evaluated_on", "requires", "runs_with"})
"""The predicates whose `condition` states the circumstance the record was made or holds under (the `reported` and
`operating` channels): the only statements whose condition can establish a configuration."""

JOINING_PREDICATES: frozenset[str] = frozenset({"requires", "runs_with"})
"""The predicates whose operand may state a configuration's own circumstance and so join it."""

MODEL = "MODEL"
ARTIFACT = "ARTIFACT"

_ARTIFACT_ID = re.compile(r"artifact:(\d+)\Z")
_FOLD = re.compile(r"[\W_]+")


@dataclass(frozen=True)
class ArtifactObject:
    """An artifact participant as an object. `disclosed` is true for the model the card is about.

    `designation` is the source's name for it when the reading carries one (the disclosed model's is `model_id`; a
    parent's is the text of the `parent` operand that names it), else "".
    """

    id: str
    participant: str
    designation: str
    disclosed: bool

    @property
    def kind(self) -> str:
        return MODEL if self.disclosed else ARTIFACT


@dataclass(frozen=True)
class ConfigurationObject:
    """A circumstance shared by two or more records of one artifact.

    `holder` is the id of the artifact object it configures, `key` the folded circumstance (what identifies it),
    `text` the verbatim circumstance of its first record, and `members` the ids of the statements and relations
    that stand under it, in reading order.
    """

    id: str
    holder: str
    key: str
    text: str
    members: tuple[str, ...]


@dataclass(frozen=True)
class Transformation:
    """A construction-history edge: `derived` came from `base` by `kind`, stated by `relations`.

    `derived` and `base` are ids of artifact objects. `kind` is the lineage kind the reader read.
    """

    id: str
    kind: str
    derived: str
    base: str
    relations: tuple[str, ...]


@dataclass(frozen=True)
class Attachment:
    """One record and the one object it concerns. `kind` is "statement" or "relation"."""

    record: str
    kind: str
    object: str


@dataclass(frozen=True)
class ObjectSet:
    """The objects of one reading, the construction-history edges between them, and what each record concerns."""

    model_id: str
    artifacts: tuple[ArtifactObject, ...]
    configurations: tuple[ConfigurationObject, ...]
    transformations: tuple[Transformation, ...]
    attachments: tuple[Attachment, ...]
    unattached: tuple[str, ...]

    @property
    def model(self) -> ArtifactObject:
        """The disclosed model object."""
        return self.artifacts[0]

    @property
    def object_ids(self) -> tuple[str, ...]:
        """Every object id: artifacts, then configurations."""
        return (*(item.id for item in self.artifacts), *(item.id for item in self.configurations))

    def artifact(self, participant: str) -> ArtifactObject | None:
        """The artifact object of this participant id, or None."""
        return next((item for item in self.artifacts if item.participant == participant), None)

    def object_of(self, record: str) -> str | None:
        """The id of the object this record concerns, or None when it concerns no single one."""
        return next((item.object for item in self.attachments if item.record == record), None)

    def attached_to(self, object_id: str) -> tuple[str, ...]:
        """The ids of the records that concern this object, in reading order."""
        return tuple(item.record for item in self.attachments if item.object == object_id)


def build_objects(reading: CardReading, model_id: str | None = None) -> ObjectSet:
    """The objects `reading` is about and what each of its records concerns. The same reading gives the same set."""
    statements = {item.id: item for item in reading.statements}
    participants = _participants(reading)
    names = _designations(reading.relations)
    artifacts = tuple(
        ArtifactObject(
            id=_artifact_id(ident),
            participant=ident,
            designation=(model_id or "") if ident == DISCLOSED else names.get(ident, ""),
            disclosed=ident == DISCLOSED,
        )
        for ident in participants
    )
    groups = _groups(reading, statements)
    configurations = _configurations(groups, reading)
    configured = {record: config.id for config in configurations for record in config.members}

    attached: dict[str, str] = {}
    unattached: list[str] = []
    attachments: list[Attachment] = []
    for statement in reading.statements:
        target = configured.get(statement.id) or _subject_object(statement)
        if target is None:
            unattached.append(statement.id)
            continue
        attached[statement.id] = target
        attachments.append(Attachment(statement.id, "statement", target))
    for relation in reading.relations:
        target = configured.get(relation.id) or _relation_object(relation, attached)
        if target is None:
            unattached.append(relation.id)
            continue
        attachments.append(Attachment(relation.id, "relation", target))

    return ObjectSet(
        model_id=model_id or "",
        artifacts=artifacts,
        configurations=configurations,
        transformations=_transformations(reading.relations, statements),
        attachments=tuple(attachments),
        unattached=tuple(unattached),
    )


# ---------------------------------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------------------------------


def _artifact_id(participant: str) -> str:
    return f"obj:{participant}"


def _is_artifact(ident: str) -> bool:
    return _ARTIFACT_ID.match(ident) is not None


def _participants(reading: CardReading) -> tuple[str, ...]:
    """The artifact participant ids the reading names, the disclosed model first, then by number."""
    found = {DISCLOSED}
    for statement in reading.statements:
        if isinstance(statement.body, Literal) and _is_artifact(statement.body.subject):
            found.add(statement.body.subject)
    for relation in reading.relations:
        found.update(op.ref for op in relation.operands if op.kind == "TERM" and _is_artifact(op.ref))
    return tuple(sorted(found, key=_number))


def _number(participant: str) -> int:
    match = _ARTIFACT_ID.match(participant)
    return int(match.group(1)) if match else 0


def _designations(relations: Sequence[Relation]) -> dict[str, str]:
    """The text of the first `parent` operand that names each artifact."""
    names: dict[str, str] = {}
    for relation in relations:
        for op in relation.operands:
            if op.kind == "TERM" and op.role == "parent" and _is_artifact(op.ref) and op.text:
                names.setdefault(op.ref, op.text)
    return names


def _subject_object(statement: Statement) -> str | None:
    body = statement.body
    if isinstance(body, Literal) and _is_artifact(body.subject):
        return _artifact_id(body.subject)
    return None


# ---------------------------------------------------------------------------------------------------
# Configurations
# ---------------------------------------------------------------------------------------------------


def _fold(text: str) -> str:
    return _FOLD.sub(" ", text.casefold()).strip()


def _groups(reading: CardReading, statements: dict[str, Statement]) -> dict[tuple[str, str], list[str]]:
    """The statements that share a circumstance, by (holder participant, folded circumstance), in reading order.

    A statement of a configured predicate with a condition belongs to the group of that condition. A joining
    statement with none belongs to the group its operand states, when that group already exists.
    """
    groups: dict[tuple[str, str], list[str]] = {}
    pending: list[Statement] = []
    for statement in reading.statements:
        body = statement.body
        if not isinstance(body, Literal) or not _is_artifact(body.subject):
            continue
        if body.predicate not in CONFIGURED_PREDICATES:
            continue
        key = _fold(body.condition)
        if key:
            groups.setdefault((body.subject, key), []).append(statement.id)
        elif body.predicate in JOINING_PREDICATES:
            pending.append(statement)
    for statement in pending:
        body = statement.body
        assert isinstance(body, Literal)
        key = _fold(body.value)
        if key and (body.subject, key) in groups:
            groups[(body.subject, key)].append(statement.id)
    return groups


def _followers(relations: Sequence[Relation], home: dict[str, tuple[str, str]]) -> dict[tuple[str, str], list[str]]:
    """The relations that stand only on statements of one group (a score follows its evaluation)."""
    following: dict[tuple[str, str], list[str]] = {}
    for relation in relations:
        stood_on = [home.get(op.ref) for op in relation.operands if op.kind == "STATEMENT"]
        found = {item for item in stood_on if item is not None}
        if len(found) == 1 and None not in stood_on:
            following.setdefault(next(iter(found)), []).append(relation.id)
    return following


def _configurations(
    groups: dict[tuple[str, str], list[str]], reading: CardReading
) -> tuple[ConfigurationObject, ...]:
    """The groups of two or more records (statements and the relations that follow them), as objects."""
    home = {ident: group for group, members in groups.items() for ident in members}
    following = _followers(reading.relations, home)
    bodies = {item.id: item.body for item in reading.statements}
    ids = [*(item.id for item in reading.statements), *(item.id for item in reading.relations)]
    order = {ident: index for index, ident in enumerate(ids)}
    found: list[ConfigurationObject] = []
    for (holder, key), members in groups.items():
        records = [*members, *following.get((holder, key), [])]
        if len(records) < 2:
            continue
        first = bodies[members[0]]
        text = first.condition or first.value if isinstance(first, Literal) else key
        found.append(
            ConfigurationObject(
                id=f"cfg:{holder}:{key}",
                holder=_artifact_id(holder),
                key=key,
                text=text,
                members=tuple(sorted(records, key=lambda ident: order[ident])),
            )
        )
    return tuple(sorted(found, key=lambda item: order[item.members[0]]))


# ---------------------------------------------------------------------------------------------------
# Relations and transformations
# ---------------------------------------------------------------------------------------------------


def _relation_object(relation: Relation, attached: dict[str, str]) -> str | None:
    """The one object a relation concerns: that of the statements it stands on, else its subject; None if not one."""
    standing = {attached[op.ref] for op in relation.operands if op.kind == "STATEMENT" and op.ref in attached}
    if not standing:
        standing = {_artifact_id(op.ref) for op in _subjects(relation) if _is_artifact(op.ref)}
    return next(iter(standing)) if len(standing) == 1 else None


def _subjects(relation: Relation) -> tuple[Operand, ...]:
    return tuple(op for op in relation.operands if op.kind == "TERM" and op.role == "subject")


def _established(relation: Relation, statements: dict[str, Statement]) -> bool:
    """A lineage relation is an edge only if every statement it stands on is positive, asserted and admitted."""
    for op in relation.operands:
        if op.kind != "STATEMENT":
            continue
        statement = statements.get(op.ref)
        if statement is None or not isinstance(statement.body, Literal):
            return False
        body = statement.body
        if body.polarity != "positive" or body.modality != ASSERTED:
            return False
        if admission_code(statement.standing, accepts_interpolated=True) != "accepted":
            return False
    return True


def _transformations(relations: Sequence[Relation], statements: dict[str, Statement]) -> tuple[Transformation, ...]:
    """One edge per (kind, derived, base) the reading's admitted lineage relations state, in reading order."""
    edges: dict[tuple[str, str, str], list[str]] = {}
    for relation in relations:
        if relation.kind not in PARENT_RELATIONSHIPS or not _established(relation, statements):
            continue
        derived = [op.ref for op in _subjects(relation) if _is_artifact(op.ref)]
        bases = [op.ref for op in relation.operands if op.kind == "TERM" and op.role == "parent" and _is_artifact(op.ref)]
        for child in derived[:1]:
            for parent in bases:
                if parent != child:
                    edges.setdefault((relation.kind, child, parent), []).append(relation.id)
    return tuple(
        Transformation(
            id=f"xf:{kind}:{child}:{parent}",
            kind=kind,
            derived=_artifact_id(child),
            base=_artifact_id(parent),
            relations=tuple(ids),
        )
        for (kind, child, parent), ids in edges.items()
    )


__all__ = [
    "ARTIFACT",
    "CONFIGURED_PREDICATES",
    "DISCLOSED",
    "JOINING_PREDICATES",
    "MODEL",
    "ArtifactObject",
    "Attachment",
    "ConfigurationObject",
    "ObjectSet",
    "Transformation",
    "build_objects",
]
