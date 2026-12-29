r"""Reconcile: the occurrence-level reconciler and the cross-occurrence reconciler (F5).

Two reconcilers, kept apart because they answer different questions (design decision 5).

Occurrence-level: `reconcile_reads(context, reads, *, roster, observations, frame=None)` (the Story Engine's
`reconcile_reads`, carried to cards). `reads` is `[(name, read), ...]`, each `read` the card analog of `empty_read()`
that a channel reader returns, `{"statements": [...], "relations": [...], "residuals": [...]}`. The readers here are
competing or coincident descriptions of ONE source occurrence. The reconciler keys each literal statement by its
span and its semantic node, `(span, predicate, value)`, and, inside one key, by its *association*: how the occurrence
is asserted, `(subject, scope, polarity, modality, attribution, condition)`.

- Readings of one key with one association agree: they merge into one statement whose evidence, rule premises and
  warrants are the union of theirs, plus a `convergent-unit-reading` note naming the views (the readers' names).
  Where the context is EXPLICIT with one function, has an introducer and speaks for the statement's subject, the
  statement also gets a `contextual-literal-warrant` note and the context's id as a rule premise.
- Readings of one key with several associations compete. A source scope settles them only where it is established:
  the context is EXPLICIT with one function and exactly one association is about the subject the context speaks for
  (the `frame`'s participant, else the disclosed model). That association wins; the others are dropped, named in a
  `source-scope-reconciliation` note on the winner, and any relation that stood on one of them is dropped with a
  typed residual. Otherwise nothing is chosen: every competing association is KEPT, WITHHELD (standing PROPOSED /
  CONFLICTING, so `statement.admission_code` refuses it), and one `COMPETING_SCOPE` residual lists them all as its
  `candidates`. Their relations stay, since the statements they point at stay. (The Story Engine keeps the
  competing propositions inside the residual; a card `Residual` has only ids, so the card keeps the statements.)
- A literal that is not a readable artifact relationship (not in `relations.ARTIFACT_KINDS`, a blank value, or a value
  that is a bare function word) is dropped with an `UNREAD_LITERAL` residual naming it; relations on it are dropped.
- Distinct literals (another span, predicate or value) stay distinct. An `Opaque` statement is not a reading to
  reconcile and passes through. Relations and residuals pass through, deduplicated by id, with a relation's statement
  operands and rule premises remapped when a duplicate was merged.

Cross-occurrence: `reconcile_occurrences(read, *, roster, observations)`. The occurrence-level reconciler is keyed by
span and cannot see that a front-matter value and a body sentence, at different spans, disagree about the same
artifact. This one compares what the card establishes about each participant across DIFFERENT occurrences, and
YAML's structural explicitness does not make a front-matter value more accurate than the body. It compares only
statements that are plainly comparable: resolved and not already withheld, about an established participant, positive
and asserted for lineage. Two rules, each returning `CONFLICTING_DISCLOSURE`:

- POLARITY. The same subject, predicate, operand, modality, attribution and condition stated both positive and
  negative ("supports vision" and "does not support vision"). A different condition, modality, attribution or subject
  is a different claim and no conflict. Operands are compared by their literal text, casefolded with punctuation
  folded; a lineage operand by the participant it names. An operand that differs only in wording is not
  recognised as the same: that is concept normalization, which is downstream (topology section 7).
- LINEAGE SOURCE. Per participant, the parents each occurrence (one block of the card) names, over the lineage
  kinds, positive, asserted, unconditioned. Two occurrences conflict when both name parents, the parents are
  disjoint and some pair of their statements is of comparable kind (equal kinds, or either the generic
  `derived_from`). Overlap (front matter `A`, body "merged from A and B") is no conflict: the body extends the
  front matter and corroborates it. A parent is the participant a statement's `parent` operand names, else the one
  participant its value designates; a parent the card never established as one participant is not compared, because
  its distinctness is not established.

On a conflict BOTH occurrences are kept with their evidence, every disputed statement is withheld (standing PROPOSED
/ CONFLICTING), and a `CONFLICTING_DISCLOSURE` residual lists every disputed statement's id as `candidates` and
carries all their evidence. Nothing is chosen. Scalar properties (`license`, `size`) are not compared across
occurrences: equal values are worded too variously to compare without concept normalization.

Both functions are pure, deterministic, never mutate their input, and are idempotent (a reconciled read reconciles to
itself: evidence is deduplicated and a withheld statement stays withheld).

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`binding`, `observations`, `participants`, `relations`, `statement` and `units`, with `contract` and `standing`.
"""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from ..contract import EvidenceType, Provenance
from ..standing import STATUS_RANK, Resolution, Standing, Status
from .binding import Frame
from .observations import Observation
from .participants import Roster
from .relations import ARTIFACT_KINDS, Operand, Relation, Residual
from .statement import ASSERTED, DEFAULT_ATTRIBUTION, Literal, Rule, Statement
from .units import Context

FAMILY = "reconcile"
"""The reading family a residual of this module names."""

Read = dict[str, list[Any]]
"""The card analog of the Story Engine's `empty_read()`: `statements`, `relations`, `residuals`."""

LINEAGE_KINDS: frozenset[str] = frozenset({"derived_from", "finetuned_from", "merged_from", "quantized_from"})
GENERIC_LINEAGE = "derived_from"
"""The unspecific lineage kind (a front-matter `base_model` with no relation): comparable with every other kind."""

_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "this", "that", "these", "those", "where", "more", "most", "first", "second", "once", "under", "rather",
        "you", "we", "they", "if", "when", "what", "the", "a", "an", "and", "or", "at", "from", "by", "of", "in",
        "with", "for", "as",
    }
)  # fmt: skip
"""A value that is only one of these is no operand (the Story Engine's `_valid_activity` list, kept)."""

_FOLD = re.compile(r"[\W_]+")


def _empty() -> Read:
    return {"statements": [], "relations": [], "residuals": []}


def _fold(text: str) -> str:
    """`text` casefolded with every run of punctuation and space folded to one space."""
    return _FOLD.sub(" ", text.casefold()).strip()


def _unique(items: Any) -> tuple[Any, ...]:
    """The distinct items in first-seen order."""
    return tuple(dict.fromkeys(items))


def _literal(statement: Statement) -> Literal | None:
    return statement.body if isinstance(statement.body, Literal) else None


def _evidence_of(statement: Statement) -> tuple[Provenance, ...]:
    body = _literal(statement)
    return body.evidence if body is not None else ()


# ---------------------------------------------------------------------------
# Where a card span sits: its block and its visible text.
# ---------------------------------------------------------------------------


class _Blocks:
    """Finds the observation a card offset lies in, and the visible text of a card span."""

    def __init__(self, observations: Sequence[Observation]) -> None:
        self.observations = tuple(observations)
        self.starts = [item.content[0] for item in self.observations]

    def block_of(self, offset: int) -> int | None:
        index = bisect_right(self.starts, offset) - 1
        while index >= 0:
            low, high = self.observations[index].content
            if low <= offset < high:
                return index
            index -= 1
        return None

    def visible(self, span: tuple[int, int] | None) -> str:
        """The visible text a card span covers, or the whole block's text when its ends are not on visible characters."""
        if span is None or span[0] >= span[1]:
            return ""
        block = self.block_of(span[0])
        if block is None:
            return ""
        item = self.observations[block]
        low = _text_index(item, span[0], end=False)
        high = _text_index(item, span[1], end=True)
        if low is None or high is None or low > high:
            return item.text
        return item.text[low:high]


def _text_index(item: Observation, offset: int, *, end: bool) -> int | None:
    for piece in item.pieces:
        start, stop = piece.source
        if (start < offset <= stop) if end else (start <= offset < stop):
            return piece.span[0] + offset - start
    return None


# ---------------------------------------------------------------------------
# Records: evidence notes, withholding, residuals.
# ---------------------------------------------------------------------------


def _span_ref(span: tuple[int, int] | None) -> str:
    return "" if span is None else f"{span[0]}-{span[1]}"


def _note(rule: str, span: tuple[int, int] | None, detail: tuple[str, ...] = ()) -> Provenance:
    """A reconciliation note: the rule that settled the occurrence, where it stands and the views or ids it names."""
    extractor = f"{FAMILY}.{rule}" + (":" + "+".join(detail) if detail else "")
    return Provenance(EvidenceType.MODEL_CARD, _span_ref(span), extractor)


def _withheld(statement: Statement) -> Statement:
    """The statement kept but withheld: PROPOSED and CONFLICTING, so no consumer admits it as a premise."""
    return replace(
        statement,
        standing=Standing(Status.PROPOSED, Resolution.CONFLICTING, warrant=statement.standing.warrant),
    )


def _digest(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()[:10]


def _residual(
    reason: str,
    ids: Sequence[str],
    span: tuple[int, int] | None,
    blocks: _Blocks,
    *,
    source_ref: str,
    context: str,
    relation: str = "",
    evidence: tuple[Provenance, ...] = (),
) -> Residual:
    """A typed residual over the statements `ids`, at `span` (the empty span when there is none)."""
    span = span if span is not None else (0, 0)
    stem = f"rec:{reason.lower()}:{span[0]}-{span[1]}"
    return Residual(
        id=f"{stem}:{_digest(relation, *sorted(ids))}",
        source_ref=source_ref,
        family=FAMILY,
        reason=reason,
        span=span,
        source=blocks.visible(span),
        context=context,
        relation=relation,
        candidates=tuple(ids),
        evidence=evidence,
    )


def _span_key(statement: Statement) -> tuple[int, int, int, str]:
    span = statement.span
    return (0, span[0], span[1], statement.id) if span is not None else (1, 0, 0, statement.id)


# ---------------------------------------------------------------------------
# Occurrence level.
# ---------------------------------------------------------------------------


def _valid_literal(statement: Statement) -> bool:
    """Whether a literal reading is a readable artifact relationship: a known predicate and a real operand."""
    body = _literal(statement)
    if body is None:
        return False
    value = body.value.strip()
    return body.predicate in ARTIFACT_KINDS and bool(value) and value.casefold() not in _FUNCTION_WORDS


def _literal_key(statement: Statement) -> tuple[Any, ...]:
    body = statement.body
    assert isinstance(body, Literal)
    return (statement.span, body.predicate, body.value)


def _association(statement: Statement) -> tuple[str, ...]:
    body = statement.body
    assert isinstance(body, Literal)
    return (
        body.subject,
        statement.scope,
        body.polarity,
        body.modality,
        _fold(body.attribution),
        _fold(body.condition),
    )


def _strongest(rows: Sequence[Statement]) -> Standing:
    """The strongest standing among agreeing readings (KNOWN over INTERPOLATED over PROPOSED, resolved first)."""
    best = rows[0].standing

    def rank(standing: Standing) -> tuple[int, int]:
        return STATUS_RANK[standing.status], int(standing.resolution is Resolution.RESOLVED)

    for item in rows[1:]:
        if rank(item.standing) > rank(best):
            best = item.standing
    warrant = _unique(p for item in rows for p in item.standing.warrant)
    return Standing(best.status, best.resolution, warrant=warrant)


def _merged(
    rows: Sequence[tuple[str, Statement]],
    remap: dict[str, str],
    extra: tuple[Provenance, ...],
    premises: tuple[str, ...] = (),
) -> Statement:
    """One statement from agreeing readings: the first reading's id and words, every reading's evidence."""
    chosen = rows[0][1]
    body = chosen.body
    assert isinstance(body, Literal)
    statements = [item for _, item in rows]
    for _, other in rows[1:]:
        if other.id != chosen.id:
            remap[other.id] = chosen.id
    evidence = _unique(p for item in statements for p in _evidence_of(item))
    rule = Rule(
        chosen.rule.id,
        chosen.rule.version,
        premises=_unique(p for item in statements for p in (*item.rule.premises, *premises)),
        warrants=_unique(w for item in statements for w in item.rule.warrants),
    )
    return replace(
        chosen,
        body=replace(body, evidence=_unique((*evidence, *extra))),
        rule=rule,
        standing=_strongest(statements),
    )


def _explicit(context: Context) -> bool:
    return context.standing == "EXPLICIT" and len(context.functions) == 1


def reconcile_reads(
    context: Context,
    reads: Sequence[tuple[str, Read]],
    *,
    roster: Roster,
    observations: tuple[Observation, ...],
    frame: Frame | None = None,
) -> Read:
    """Reconcile the readers' descriptions of one contextual object. The module docstring says how."""
    blocks = _Blocks(observations)
    expected = frame.participant if frame is not None else roster.this_model.id
    out = _empty()
    groups: dict[tuple[Any, ...], list[tuple[str, Statement]]] = {}
    seen: dict[str, set[str]] = {"statements": set(), "relations": set(), "residuals": set()}
    relations: list[Relation] = []
    for name, read in reads:
        for statement in read["statements"]:
            if _literal(statement) is not None:
                groups.setdefault(_literal_key(statement), []).append((name, statement))
            elif statement.id not in seen["statements"]:
                seen["statements"].add(statement.id)
                out["statements"].append(statement)
        for relation in read["relations"]:
            if relation.id not in seen["relations"]:
                seen["relations"].add(relation.id)
                relations.append(relation)
        for residual in read["residuals"]:
            if residual.id not in seen["residuals"]:
                seen["residuals"].add(residual.id)
                out["residuals"].append(residual)

    remap: dict[str, str] = {}
    rejected: dict[str, str] = {}
    residuals: list[Residual] = []
    kept: list[Statement] = []

    def note(reason: str, ids: Sequence[str], anchor: Statement, evidence: tuple[Provenance, ...] = ()) -> None:
        residuals.append(
            _residual(reason, ids, anchor.span, blocks, source_ref=context.id, context=context.id, evidence=evidence)
        )

    for rows in groups.values():
        valid = [(name, item) for name, item in rows if _valid_literal(item)]
        invalid = [item for name, item in rows if not _valid_literal(item)]
        if invalid:
            rejected.update({item.id: "UNREAD_LITERAL" for item in invalid})
            note("UNREAD_LITERAL", [item.id for item in invalid], invalid[0])
        if not valid:
            continue
        scopes: dict[tuple[str, ...], list[tuple[str, Statement]]] = {}
        for name, item in valid:
            scopes.setdefault(_association(item), []).append((name, item))
        selected = list(scopes)
        if len(scopes) > 1:
            matching = [key for key in scopes if key[0] == expected]
            if _explicit(context) and len(matching) == 1:
                selected = matching
            else:
                # Incompatible associations over one literal cannot jointly be asserted: keep every complete
                # reading, withheld, and say so.
                merged = [
                    _merged(items, remap, _convergent(items)) for items in scopes.values()
                ]
                kept.extend(_withheld(item) for item in merged)
                evidence = _unique(p for item in merged for p in _evidence_of(item))
                note("COMPETING_SCOPE", [item.id for item in merged], merged[0], evidence)
                continue
        for key in selected:
            agreeing = scopes[key]
            extra = _convergent(agreeing)
            premises: tuple[str, ...] = ()
            chosen = agreeing[0][1]
            if _explicit(context) and key[0] == expected and context.introducer:
                extra = (*extra, _note("contextual-literal-warrant", chosen.span, (context.id,)))
                premises = (context.id,)
            if len(scopes) > 1:
                losers = [item for other, items in scopes.items() if other != key for _, item in items]
                rejected.update({item.id: "COMPETING_SCOPE" for item in losers})
                extra = (*extra, _note("source-scope-reconciliation", chosen.span, tuple(item.id for item in losers)))
            kept.append(_merged(agreeing, remap, extra, premises))

    kept_ids = {item.id for item in kept}
    rejected = {key: reason for key, reason in rejected.items() if key not in kept_ids}
    out["statements"] = [_premised(item, remap) for item in (*out["statements"], *kept)]
    out["relations"], dropped = _settle_relations(relations, remap, rejected)
    for relation, reason, ids in dropped:
        residuals.append(
            _residual(
                reason,
                ids,
                relation.span,
                blocks,
                source_ref=context.id,
                context=context.id,
                relation=relation.id,
            )
        )
    out["residuals"] = [*out["residuals"], *_fresh(residuals, out["residuals"])]
    return out


def _convergent(rows: Sequence[tuple[str, Statement]]) -> tuple[Provenance, ...]:
    """The note a convergent merge leaves: one per merge of more than one distinct reading."""
    distinct = _unique(item for _, item in rows)
    if len(distinct) < 2:
        return ()
    return (_note("convergent-unit-reading", rows[0][1].span, _unique(name for name, _ in rows)),)


def _premised(statement: Statement, remap: dict[str, str]) -> Statement:
    """The statement with rule premises that named a merged duplicate renamed to the survivor."""
    premises = _unique(remap.get(p, p) for p in statement.rule.premises)
    if premises == statement.rule.premises:
        return statement
    return replace(statement, rule=replace(statement.rule, premises=premises))


def _settle_relations(
    relations: Sequence[Relation], remap: dict[str, str], rejected: dict[str, str]
) -> tuple[list[Relation], list[tuple[Relation, str, tuple[str, ...]]]]:
    """Remap the statement operands of merged duplicates and drop every relation standing on a rejected reading.

    A relation whose operand is a dropped relation is dropped too, until none changes.
    """
    live = list(relations)
    dropped: list[tuple[Relation, str, tuple[str, ...]]] = []
    gone: dict[str, str] = dict(rejected)
    changed = True
    while changed:
        changed = False
        for relation in live[:]:
            hits = tuple(
                item.ref for item in relation.operands if item.kind in {"STATEMENT", "RELATION"} and item.ref in gone
            )
            if hits:
                live.remove(relation)
                reason = gone[hits[0]]
                dropped.append((relation, reason, hits))
                gone[relation.id] = reason
                changed = True
    settled = [_remapped(item, remap) for item in live]
    return settled, dropped


def _remapped(relation: Relation, remap: dict[str, str]) -> Relation:
    operands: tuple[Operand, ...] = tuple(
        replace(item, ref=remap[item.ref]) if item.kind == "STATEMENT" and item.ref in remap else item
        for item in relation.operands
    )
    premises = _unique(remap.get(p, p) for p in relation.rule.premises)
    return replace(relation, operands=operands, rule=replace(relation.rule, premises=premises))


def _fresh(found: Sequence[Residual], have: Sequence[Residual]) -> list[Residual]:
    """The residuals of `found` whose ids are not in `have` and not repeated in `found`."""
    ids = {item.id for item in have}
    out: list[Residual] = []
    for item in found:
        if item.id not in ids:
            ids.add(item.id)
            out.append(item)
    return out


# ---------------------------------------------------------------------------
# Cross-occurrence.
# ---------------------------------------------------------------------------


def _comparable(statement: Statement, roster: Roster) -> Literal | None:
    """The literal of a statement fit to compare across occurrences, else None.

    It is resolved and not withheld, and its subject is a participant the card established.
    """
    body = _literal(statement)
    if body is None:
        return None
    standing = statement.standing
    if standing.status is Status.PROPOSED or standing.resolution is not Resolution.RESOLVED:
        return None
    return body if roster.get(body.subject) is not None else None


def _parents(read: Read) -> dict[str, str]:
    """For each statement id, the participant id its relation's `parent` operand names."""
    found: dict[str, str] = {}
    for relation in read["relations"]:
        parent = next((item.ref for item in relation.operands if item.role == "parent" and item.ref), "")
        if not parent:
            continue
        for item in relation.operands:
            if item.kind == "STATEMENT":
                found.setdefault(item.ref, parent)
    return found


def _parent_of(statement: Statement, body: Literal, parents: dict[str, str], roster: Roster) -> str:
    """The one participant a lineage statement's parent is, or "" when the card does not establish it as one."""
    named = parents.get(statement.id, "")
    if named:
        return named
    hits = roster.find(body.value)
    return hits[0].id if len(hits) == 1 else ""


def _operand_key(statement: Statement, body: Literal, parents: dict[str, str], roster: Roster) -> str:
    if body.predicate in LINEAGE_KINDS:
        parent = _parent_of(statement, body, parents, roster)
        return f"participant:{parent}" if parent else f"text:{_fold(body.value)}"
    return f"text:{_fold(body.value)}"


def _polarity_conflicts(
    items: Sequence[tuple[Statement, Literal]], parents: dict[str, str], roster: Roster
) -> list[list[Statement]]:
    grouped: dict[tuple[str, ...], list[tuple[Statement, Literal]]] = {}
    for statement, body in items:
        if body.polarity not in {"positive", "negative"}:
            continue
        key = (
            body.subject,
            body.predicate,
            _operand_key(statement, body, parents, roster),
            body.modality,
            _fold(body.attribution),
            _fold(body.condition),
        )
        grouped.setdefault(key, []).append((statement, body))
    found: list[list[Statement]] = []
    for rows in grouped.values():
        if {body.polarity for _, body in rows} == {"positive", "negative"}:
            found.append(sorted((statement for statement, _ in rows), key=_span_key))
    return found


def _lineage_conflicts(
    items: Sequence[tuple[Statement, Literal]], parents: dict[str, str], roster: Roster, blocks: _Blocks
) -> list[list[Statement]]:
    # subject -> block -> [(statement, kind, parent)]
    declared: dict[str, dict[int, list[tuple[Statement, str, str]]]] = {}
    for statement, body in items:
        plain = (
            body.predicate in LINEAGE_KINDS
            and body.polarity == "positive"
            and body.modality == ASSERTED
            and not body.condition
            and _fold(body.attribution) == DEFAULT_ATTRIBUTION
            and statement.span is not None
        )
        if not plain:
            continue
        parent = _parent_of(statement, body, parents, roster)
        block = blocks.block_of(statement.span[0]) if statement.span is not None else None
        if parent and block is not None:
            declared.setdefault(body.subject, {}).setdefault(block, []).append((statement, body.predicate, parent))
    found: list[list[Statement]] = []
    for per_block in declared.values():
        numbers = sorted(per_block)
        for position, first in enumerate(numbers):
            for second in numbers[position + 1 :]:
                one, two = per_block[first], per_block[second]
                disjoint = {parent for _, _, parent in one}.isdisjoint({parent for _, _, parent in two})
                kinds = any(a == b or GENERIC_LINEAGE in {a, b} for _, a, _ in one for _, b, _ in two)
                if disjoint and kinds:
                    found.append(sorted((statement for statement, _, _ in (*one, *two)), key=_span_key))
    return found


def reconcile_occurrences(
    read: Read,
    *,
    roster: Roster,
    observations: tuple[Observation, ...],
) -> Read:
    """Compare what the card establishes across different occurrences, and surface what disagrees.

    Returns the read with every statement of a conflict withheld (and kept, with its evidence) and one
    `CONFLICTING_DISCLOSURE` residual per conflict. The module docstring says what a conflict is.
    """
    blocks = _Blocks(observations)
    parents = _parents(read)
    items = [(s, body) for s in read["statements"] if (body := _comparable(s, roster)) is not None]
    conflicts = [
        *_polarity_conflicts(items, parents, roster),
        *_lineage_conflicts(items, parents, roster, blocks),
    ]
    disputed = {statement.id for group in conflicts for statement in group}
    residuals: list[Residual] = []
    for group in conflicts:
        ids = _unique(statement.id for statement in group)
        first = group[0]
        evidence = _unique(p for statement in group for p in _evidence_of(statement))
        residuals.append(
            _residual(
                "CONFLICTING_DISCLOSURE",
                ids,
                first.span,
                blocks,
                source_ref=first.source_ref,
                context=first.source_ref,
                evidence=evidence,
            )
        )
    out = _empty()
    out["statements"] = [_withheld(s) if s.id in disputed else s for s in read["statements"]]
    out["relations"] = list(read["relations"])
    out["residuals"] = [*read["residuals"], *_fresh(residuals, read["residuals"])]
    return out


__all__ = [
    "FAMILY",
    "GENERIC_LINEAGE",
    "LINEAGE_KINDS",
    "Read",
    "reconcile_occurrences",
    "reconcile_reads",
]
