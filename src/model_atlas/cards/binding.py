r"""Binding: whose statement it is. Subject binding over the roster, with the no-inheritance invariant (topology §4).

`bind_subject(mention, roster, frame)` binds the words a card uses for a subject ("this model", "the base model",
"Phi-4-mini-reasoning", "it") to a participant of the roster, or leaves them unbound. A `Binding` carries the
participant's id, the scope derived from its relationships (`participants.scope_of`), its standing, the rule that
bound it and, when it did not, the candidates that survive and the reason. Order of work:

1. the mention is a designation of a participant (`participants.designation_key`): EXPLICIT, rule "designation". Two
   participants with that designation are a clash: UNRESOLVED_REFERENCE with both as candidates;
2. the mention is deictic ("this model", "this repo", "our model"): the disclosed model, EXPLICIT, rule "deixis";
   inside a `frame` (a section the card sets aside for another artifact) it is the frame's participant, SUPPORTED,
   rule "frame", because a copied description speaks in its own artifact's voice;
3. the mention is a role of a parent ("the base model", "the original", "the parent model"): the one parent when
   the card establishes exactly one (SUPPORTED, rule "role-parent"); UNRESOLVED_REFERENCE with every parent as a
   candidate when it establishes several; UNRESOLVED_SUBJECT when it establishes none;
4. the mention is a role of a variant the repository holds ("the projector", "the adapter"): the one variant with that
   role (SUPPORTED, rule "role-variant"), else as 3;
5. the mention is bare ("the model", "it", "this"): the frame's participant when there is a frame (SUPPORTED); the
   disclosed model when it is the only artifact the card establishes (EXPLICIT, rule "sole-self": no other subject
   it could mean); a sole parent or variant (SUPPORTED, rule "sole-artifact"); otherwise
   UNRESOLVED_REFERENCE with the disclosed model, the parents and the variants as candidates. A derivative card
   that says "the model supports vision" does not say whose vision, so no binding is made;
6. anything else is UNRESOLVED_SUBJECT: the card names something it never established.

`frame_of(structure, readings, roster, context)` finds that frame: the participant a section's heading sets the
following text aside for ("Original model card", "About Phi-4-mini-reasoning", or the participant's name as a
heading), taking the nearest enclosing section that names one.

No inheritance. Establishing that the disclosed model derives from a parent attaches nothing the parent has
to the model: a capability, a limitation, an evaluation result or an operating requirement bound to the parent holds
for the parent. `holds_for(binding, participant)` is true only for the participant the binding names, never along a
derivation, a variant or a sibling link; nothing in this module reads lineage to move a claim. A card that *states* an
inheritance ("inherits the base model's vision support") is itself evidence of one: `stated_inheritance` finds the
cue, and the claim it supports is read, attributed to the card, by the channel readers.

This module is pure: no I/O, no DB import, no side effects. It imports only the stdlib and the card modules
`observations`, `participants`, `sections`, `structure` and `units`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .participants import ARTIFACT_KINDS, Participant, Roster
from .sections import UNRESOLVED
from .structure import CardStructure
from .units import Context, ContextReading

BINDING_STANDINGS: tuple[str, ...] = ("EXPLICIT", "SUPPORTED", UNRESOLVED)

_NOISE = "`*_\"'<>[]().,:;!?- \t\n"

_DEIXIS = frozenset(
    {
        "this model",
        "this repo",
        "this repository",
        "this checkpoint",
        "this version",
        "this release",
        "this quant",
        "this quantization",
        "this merge",
        "this adapter",
        "this fine-tune",
        "this finetune",
        "our model",
        "our release",
    }
)
_PARENT_ROLES = frozenset(
    {
        "base model",
        "the base model",
        "base",
        "the base",
        "parent model",
        "the parent model",
        "parent",
        "original model",
        "the original model",
        "original",
        "the original",
        "source model",
        "the source model",
        "upstream model",
        "the upstream model",
        "base checkpoint",
        "the base checkpoint",
    }
)
_VARIANT_ROLES: dict[str, str] = {
    "the projector": "projector",
    "projector": "projector",
    "the mmproj": "projector",
    "mmproj": "projector",
    "the vision projector": "projector",
    "the adapter": "adapter",
    "adapter": "adapter",
    "the lora": "adapter",
    "lora": "adapter",
}
_BARE = frozenset({"the model", "model", "it", "this", "that", "the checkpoint", "checkpoint", "the repo", "the release"})

# Headings that set a section aside for the parent ("Original model card").
_PARENT_HEADINGS = frozenset(
    {
        "original model card",
        "original model",
        "original model description",
        "original description",
        "original readme",
        "base model card",
        "base model",
        "parent model card",
        "model card of the base model",
    }
)
_NAMED_HEADING = re.compile(
    r"^(?:about|model card for|model card of|model card:|original model card for|original model card:|original model:)\s+(?P<name>\S.*)$"
)

_INHERITANCE_CUES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("inherits", re.compile(r"\b(?:inherit(?:s|ed|ing)?|carr(?:y|ies|ied) over)\b", re.IGNORECASE)),
    ("retains", re.compile(r"\b(?:retain(?:s|ed|ing)?|preserve[sd]?|keep(?:s|ing)?|kept)\b[^.\n]{0,60}\b(?:from|of) the (?:base|original|parent)\b", re.IGNORECASE)),
    ("same-as", re.compile(r"\bsame\b[^.\n]{0,40}\bas (?:the )?(?:base|original|parent)\b", re.IGNORECASE)),
)


@dataclass(frozen=True)
class Binding:
    """The outcome of binding a mention. The module docstring says how each field is set.

    `participant` and `scope` are "" when the standing is UNRESOLVED. `reason` is "" when bound, else a member of
    `relations.RESIDUAL_REASONS`: UNRESOLVED_REFERENCE (candidates survive) or UNRESOLVED_SUBJECT (none does).
    """

    mention: str
    participant: str
    scope: str
    standing: str
    rule: str
    candidates: tuple[str, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class Frame:
    """The participant a section sets its text aside for, the section's id and the rule that found it."""

    participant: str
    section: str
    rule: str


@dataclass(frozen=True)
class StatedInheritance:
    """A stated inheritance: its cue kind ("inherits", "retains", "same-as") and its range in the text."""

    cue: str
    span: tuple[int, int]


def _phrase(mention: str) -> str:
    """The mention as a plain lower-case phrase, markup and edge punctuation removed."""
    return " ".join(mention.strip(_NOISE).casefold().split())


def _bound(mention: str, found: Participant, standing: str, rule: str) -> Binding:
    return Binding(mention, found.id, found.scope, standing, rule)


def _unbound(mention: str, candidates: tuple[Participant, ...], rule: str) -> Binding:
    """UNRESOLVED_REFERENCE when two or more candidates survive; UNRESOLVED_SUBJECT when none does.

    Exactly one candidate is bound by the caller and never reaches here."""
    ids = tuple(item.id for item in candidates)
    reason = "UNRESOLVED_REFERENCE" if ids else "UNRESOLVED_SUBJECT"
    return Binding(mention, "", "", UNRESOLVED, rule, ids, reason)


def bind_subject(mention: str, roster: Roster, frame: Frame | None = None) -> Binding:
    """Bind `mention` to a participant of `roster`, or return it UNRESOLVED. The module docstring gives the order."""
    phrase = _phrase(mention)
    named = roster.find(phrase) if phrase else ()
    if len(named) == 1:
        return _bound(mention, named[0], "EXPLICIT", "designation")
    if len(named) > 1:
        return _unbound(mention, named, "designation-clash")
    framed = None if frame is None else roster.get(frame.participant)
    if phrase in _DEIXIS:
        if framed is not None:
            return _bound(mention, framed, "SUPPORTED", "frame")
        return _bound(mention, roster.this_model, "EXPLICIT", "deixis")
    if phrase in _PARENT_ROLES:
        return _one_of(mention, roster.parents(), "role-parent")
    role = _VARIANT_ROLES.get(phrase)
    if role is not None:
        return _one_of(mention, tuple(item for item in roster.of_kind("VARIANT") if item.role == role), "role-variant")
    if phrase in _BARE:
        return _bare(mention, roster, framed)
    return _unbound(mention, (), "unestablished")


def _one_of(mention: str, candidates: tuple[Participant, ...], rule: str) -> Binding:
    if len(candidates) == 1:
        return _bound(mention, candidates[0], "SUPPORTED", rule)
    return _unbound(mention, candidates, rule)


def _bare(mention: str, roster: Roster, framed: Participant | None) -> Binding:
    if framed is not None:
        return _bound(mention, framed, "SUPPORTED", "frame")
    artifacts = tuple(item for item in roster.participants if item.kind in {"THIS_MODEL", "PARENT", "VARIANT"})
    if len(artifacts) == 1:
        if artifacts[0].kind == "THIS_MODEL":
            return _bound(mention, artifacts[0], "EXPLICIT", "sole-self")
        return _bound(mention, artifacts[0], "SUPPORTED", "sole-artifact")
    return _unbound(mention, artifacts, "bare-reference")


def holds_for(binding: Binding, participant: str) -> bool:
    """Whether a claim bound by `binding` holds for the participant with this id.

    Only for the participant it binds to. A claim about a parent does not hold for the model derived from it, nor
    the reverse, nor for a variant or a sibling: lineage is never consulted.
    """
    return binding.standing != UNRESOLVED and binding.participant == participant


def stated_inheritance(text: str) -> StatedInheritance | None:
    """The first cue in `text` that states an inheritance from the base model, or None.

    The cues are "inherits" and "carries over", "retains ... from the base", and "the same ... as the base". The
    cue says only that the card states an inheritance; whose property is inherited, and by whom, is read from its
    sentence, with `bind_subject`.
    """
    best: StatedInheritance | None = None
    for name, pattern in _INHERITANCE_CUES:
        found = pattern.search(text)
        if found is not None and (best is None or found.start() < best.span[0]):
            best = StatedInheritance(name, (found.start(), found.end()))
    return best


def frame_of(
    structure: CardStructure, readings: ContextReading, roster: Roster, context: Context | str | None
) -> Frame | None:
    """The frame of `context`: the participant the nearest enclosing section (or the context itself, when it is
    a section) sets its text aside for, or None.

    A heading sets a section aside for a participant when it is exactly that participant's designation, when it
    is "About <designation>" or "Model card for <designation>", or when it is a parent heading ("Original model
    card") and the card establishes exactly one parent. The disclosed model is never a frame.
    """
    found = readings.context(context) if isinstance(context, str) else context
    if found is None:
        return None
    chain = [*reversed(found.enclosing)]
    if found.kind in {"NATIVE_SECTION", "STYLED_SECTION"}:
        chain.insert(0, found.id)
    for ident in chain:
        section = readings.context(ident)
        if section is None or not section.introducer:
            continue
        anchor = section.introducer[0]
        heading = structure.observations[anchor.block].text[anchor.span[0] : anchor.span[1]]
        phrase = _phrase(heading)
        if phrase in _PARENT_HEADINGS:
            # The section is set aside for the parent: that is the nearest word on it, so a card with no single
            # parent leaves it unframed rather than falling back to an outer heading.
            parents = roster.parents()
            return Frame(parents[0].id, ident, "parent-heading") if len(parents) == 1 else None
        hit = _named_participant(phrase, roster)
        if hit is not None:
            return Frame(hit[0].id, ident, hit[1])
    return None


def _named_participant(phrase: str, roster: Roster) -> tuple[Participant, str] | None:
    """The one non-disclosed artifact a heading names ("Base-7B", "About Base-7B"), with the rule that found it.

    The disclosed model is not a frame: that is where the text is read from when nothing sets it aside."""
    named = _NAMED_HEADING.match(phrase)
    for text, rule in ((phrase, "heading-designation"), (named.group("name") if named else "", "named-heading")):
        hits = [item for item in roster.find(text) if item.kind in ARTIFACT_KINDS - {"THIS_MODEL"}] if text else []
        if len(hits) == 1:
            return hits[0], rule
    return None


__all__ = [
    "BINDING_STANDINGS",
    "Binding",
    "Frame",
    "StatedInheritance",
    "bind_subject",
    "frame_of",
    "holds_for",
    "stated_inheritance",
]
