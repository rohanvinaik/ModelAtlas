"""Tests for subject binding of model_atlas.cards.binding (topology §4, spec "The subject of every statement is established").

Hand-written from the spec scenarios: a base model's capability stays on the base; derivation licenses no
inheritance; an ambiguous reference over two parents stays open with both candidates; a copied original description
is bound to its own artifact by its frame; and a mention the card never established is unresolved.
"""

from __future__ import annotations

from model_atlas.cards.binding import (
    Binding,
    Frame,
    bind_subject,
    frame_of,
    holds_for,
    stated_inheritance,
)
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import RESIDUAL_REASONS
from model_atlas.cards.statement import SCOPES
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import Context, ContextReading, read_contexts

QUANT = "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Quant-AWQ\n"
MERGE = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n"


def _read(card: str, model_id: str = "me/Quant-AWQ") -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _roster(card: str, model_id: str = "me/Quant-AWQ") -> Roster:
    return _read(card, model_id)[2]


def _section(readings: ContextReading, heading_block: int) -> Context:
    return next(
        c
        for c in readings.contexts
        if c.kind == "NATIVE_SECTION" and c.introducer and c.introducer[0].block == heading_block
    )


def test_a_designation_binds_explicitly_with_the_scope_of_its_relationship() -> None:
    roster = _roster(QUANT)
    found = bind_subject("org/Base-7B", roster)
    assert (found.participant, found.scope, found.standing, found.rule) == ("artifact:1", "base", "EXPLICIT", "designation")
    assert bind_subject("`base-7b`", roster).participant == "artifact:1"
    own = bind_subject("Quant-AWQ", roster)
    assert (own.participant, own.scope) == ("artifact:0", "this_model")


def test_this_model_and_its_base_bind_to_different_participants() -> None:
    roster = _roster(QUANT)
    this = bind_subject("this model", roster)
    base = bind_subject("the base model", roster)
    assert (this.participant, this.scope, this.rule) == ("artifact:0", "this_model", "deixis")
    assert (base.participant, base.scope, base.rule, base.standing) == ("artifact:1", "base", "role-parent", "SUPPORTED")
    assert this.participant != base.participant
    assert {this.scope, base.scope} <= SCOPES


def test_a_base_models_capability_stays_on_the_base() -> None:
    roster = _roster(QUANT)
    subject = bind_subject("The base model", roster)  # "the base model supports vision"
    assert holds_for(subject, "artifact:1")
    assert not holds_for(subject, roster.this_model.id)


def test_derivation_licenses_no_inheritance_in_either_direction() -> None:
    roster = _roster(QUANT)
    parent = bind_subject("the original", roster)
    child = bind_subject("this model", roster)
    assert roster.parents()[0].relationship == "quantized_from"  # the lineage is established ...
    assert not holds_for(parent, child.participant)  # ... and moves nothing along it
    assert not holds_for(child, parent.participant)
    assert holds_for(child, child.participant)


def test_a_bare_base_model_leaves_the_model_with_nothing_of_the_parents() -> None:
    roster = _roster("---\nbase_model: org/Base-7B\n---\n# Quant-AWQ\n")
    assert [p.id for p in roster.participants] == ["artifact:0", "artifact:1"]
    assert not holds_for(bind_subject("org/Base-7B", roster), "artifact:0")
    assert not holds_for(bind_subject("the base model", roster), "artifact:0")


def test_an_unbound_binding_holds_for_nobody() -> None:
    roster = _roster(MERGE, "me/Mix")
    assert not holds_for(bind_subject("the base model", roster), "artifact:1")
    assert not holds_for(bind_subject("nothing known", roster), "artifact:0")


def test_a_merge_of_two_leaves_the_base_model_reference_ambiguous_with_both_candidates() -> None:
    roster = _roster(MERGE, "me/Mix")
    found = bind_subject("the base model", roster)
    assert found.standing == "UNRESOLVED"
    assert found.participant == "" and found.scope == ""
    assert found.candidates == ("artifact:1", "artifact:2")
    assert found.reason == "UNRESOLVED_REFERENCE"
    assert found.reason in RESIDUAL_REASONS
    assert bind_subject("Alpha-7B", roster).participant == "artifact:1"
    assert bind_subject("Beta-7B", roster).participant == "artifact:2"


def test_a_role_with_no_parent_is_an_unestablished_subject() -> None:
    roster = _roster("# X\n", "me/X")
    found = bind_subject("the base model", roster)
    assert (found.standing, found.reason, found.candidates) == ("UNRESOLVED", "UNRESOLVED_SUBJECT", ())
    assert found.reason in RESIDUAL_REASONS


def test_a_name_the_card_never_established_is_unresolved_not_guessed() -> None:
    found = bind_subject("Mistral-7B", _roster(QUANT))
    assert (found.standing, found.reason, found.rule) == ("UNRESOLVED", "UNRESOLVED_SUBJECT", "unestablished")


def test_a_bare_reference_binds_only_when_the_card_has_one_artifact() -> None:
    alone = bind_subject("the model", _roster("# X\n", "me/X"))
    # the only artifact is the disclosed model: no other subject it could mean, so the reference is knowable
    assert (alone.participant, alone.standing, alone.rule) == ("artifact:0", "EXPLICIT", "sole-self")
    derived = bind_subject("it", _roster(QUANT))
    assert derived.standing == "UNRESOLVED"
    assert derived.candidates == ("artifact:0", "artifact:1")


def test_a_bare_reference_over_a_sole_self_is_explicit_but_a_frame_stays_supported() -> None:
    roster = _roster("# X\n", "me/X")
    assert bind_subject("it", roster).standing == "EXPLICIT"
    frame = Frame("artifact:0", "s", "x")
    assert bind_subject("it", roster, frame).standing == "SUPPORTED"


def test_variants_are_bound_by_their_role() -> None:
    card = "## Download\n\n| Filename | Size |\n|---|---|\n| mmproj-F16.gguf | 1GB |\n| m-Q4.gguf | 4GB |\n"
    roster = _roster(card, "me/X-GGUF")
    projector = bind_subject("the projector", roster)
    assert (projector.participant, projector.scope, projector.rule) == ("artifact:1", "variant", "role-variant")
    assert bind_subject("the adapter", roster).reason == "UNRESOLVED_SUBJECT"
    assert bind_subject("mmproj-F16.gguf", roster).participant == "artifact:1"


def test_a_comparison_subject_binds_with_general_scope_never_as_a_sibling() -> None:
    card = "## Evaluation\n\n| Benchmark | Quant-AWQ | Other-7B |\n|---|---|---|\n| MMLU | 1 | 2 |\n"
    found = bind_subject("Other-7B", _roster(card))
    assert (found.scope, found.standing) == ("general", "EXPLICIT")


def test_a_copied_original_description_is_framed_to_the_parent() -> None:
    card = (
        "---\nbase_model: org/Base-7B\n---\n# Quant-AWQ\n\nQuantized.\n\n"
        "## Original model card\n\n### Overview\n\nThis model supports vision.\n"
    )
    structure, readings, roster = _read(card)
    section = _section(readings, 3)
    inner = _section(readings, 4)
    for context in (section, inner, inner.id):
        frame = frame_of(structure, readings, roster, context)
        assert frame is not None
        assert (frame.participant, frame.section, frame.rule) == ("artifact:1", section.id, "parent-heading")
    framed = bind_subject("this model", roster, frame_of(structure, readings, roster, inner))
    assert (framed.participant, framed.standing, framed.rule) == ("artifact:1", "SUPPORTED", "frame")
    assert bind_subject("the model", roster, Frame("artifact:1", section.id, "x")).participant == "artifact:1"
    assert frame_of(structure, readings, roster, _section(readings, 1)) is None
    assert bind_subject("this model", roster).participant == "artifact:0"


def test_a_heading_that_names_a_participant_frames_its_section() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Quant\n\n## About Base-7B\n\nIt reads images.\n"
    structure, readings, roster = _read(card)
    frame = frame_of(structure, readings, roster, _section(readings, 2))
    assert frame is not None and (frame.participant, frame.rule) == ("artifact:1", "named-heading")
    assert frame_of(structure, readings, roster, None) is None


def test_a_parent_heading_frames_nothing_when_the_parents_are_several() -> None:
    card = MERGE + "\n## Original model card\n\nText.\n"
    structure, readings, roster = _read(card, "me/Mix")
    assert frame_of(structure, readings, roster, _section(readings, 2)) is None


def test_a_stated_inheritance_is_found_as_evidence() -> None:
    found = stated_inheritance("This model inherits the vision support of the base model.")
    assert found is not None and found.cue == "inherits"
    assert stated_inheritance("It retains the long context from the base model.") is not None
    same = stated_inheritance("The context window is the same as the original.")
    assert same is not None and same.cue == "same-as"
    assert stated_inheritance("This model is derived from the base model.") is None
    assert stated_inheritance("The base model supports vision.") is None


def test_a_binding_is_a_value() -> None:
    assert bind_subject("this model", _roster(QUANT)) == bind_subject("this model", _roster(QUANT))
    assert isinstance(bind_subject("x", _roster(QUANT)), Binding)
