"""Tests for the limitations / provenance reader of model_atlas.cards.limitations (F3f).

Hand-written from the spec and the topology §9 perturbations: an affirmative limitation stays affirmative and carries
its limitation context; polarity, modality, attribution and condition are read independently from the clause's own
grammar; subjects are bound by `binding`, never assumed, and a derivative card's bare "the model" stays open with its
candidates; provenance comes from the roster's developers, authors headings and citation contexts; CREDITS is never
mined; and the unread is a typed residual.
"""

from __future__ import annotations

from typing import Any

from model_atlas.cards.limitations import FAMILY, read_limitations
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import Relation, Residual
from model_atlas.cards.relations import canonical as relation_canonical
from model_atlas.cards.relations import from_canonical as relation_from_canonical
from model_atlas.cards.statement import Literal, Statement
from model_atlas.cards.statement import canonical, from_canonical
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import ContextReading, read_contexts

SOLO = "# Solo\n\n## Limitations\n\n{items}\n"
QUANT_HEAD = "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Quant-AWQ\n\nThis is a quantized version of Base-7B.\n\n"


def _setup(card: str, model_id: str = "me/Solo") -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _read(card: str, model_id: str = "me/Solo") -> dict[str, list[Any]]:
    """The reading of every context of the card, concatenated in context order."""
    structure, readings, roster = _setup(card, model_id)
    total: dict[str, list[Any]] = {"statements": [], "relations": [], "residuals": []}
    for context in readings.contexts:
        part = read_limitations(context, roster=roster, observations=structure, readings=readings)
        for key in total:
            total[key].extend(part[key])
    return total


def _limitations(text: str, model_id: str = "me/Solo") -> dict[str, list[Any]]:
    return _read(SOLO.format(items=text), model_id)


def _body(statement: Statement) -> Literal:
    assert isinstance(statement.body, Literal)
    return statement.body


def _one(text: str, model_id: str = "me/Solo") -> Literal:
    out = _limitations(text, model_id)
    assert len(out["statements"]) == 1, out
    return _body(out["statements"][0])


# --- the limitation function does not set polarity ---------------------------------------------------------------


def test_an_affirmative_limitation_reads_affirmative_with_its_limitation_context() -> None:
    out = _limitations("- The model occasionally produces distorted hands.")
    (statement,) = out["statements"]
    (relation,) = out["relations"]
    body = _body(statement)
    assert (body.polarity, body.modality) == ("positive", "asserted")
    assert (body.predicate, body.value) == ("occasionally produces", "distorted hands")
    assert body.subject == "artifact:0"
    assert relation.kind == "limited_by" and relation.status == "READ"
    assert relation.context.startswith("region:list") or relation.context.startswith("section")
    assert ("STATEMENT", statement.id) in [(o.kind, o.ref) for o in relation.operands]
    assert [o.text for o in relation.operands if o.kind == "TERM"] == ["occasionally produces distorted hands"]


def test_a_denied_predicate_keeps_its_own_negative_polarity() -> None:
    assert _one("- The model does not achieve perfect photorealism").polarity == "negative"
    cannot = _one("- The model cannot render legible text")
    assert (cannot.polarity, cannot.modality, cannot.predicate, cannot.value) == ("negative", "asserted", "render", "legible text")


def test_the_same_sentence_reads_the_same_under_any_heading() -> None:
    under_limitations = _one("- The model occasionally produces distorted hands.")
    under_caveats = _read("# Solo\n\n## Known issues\n\n- The model occasionally produces distorted hands.\n")
    (statement,) = under_caveats["statements"]
    assert (_body(statement).polarity, _body(statement).predicate) == (under_limitations.polarity, under_limitations.predicate)


def test_modality_is_read_apart_from_polarity() -> None:
    may = _one("- The model may produce inaccurate answers.")
    assert (may.polarity, may.modality) == ("positive", "possible")
    planned = _one("- The model will be improved in a future release.")
    assert planned.modality == "planned"
    advised = _one("- The model should not be used for medical advice.")
    assert (advised.polarity, advised.modality) == ("negative", "recommended")
    needed = _one("- The model must be given a system prompt.")
    assert needed.modality == "necessary"
    both = _one("- Faces and people in general may not be generated properly.")
    assert (both.polarity, both.modality) == ("negative", "possible")


def test_an_absence_of_a_guarantee_is_a_negative_predicate() -> None:
    body = _one("- The model cannot guarantee factual accuracy.")
    assert (body.polarity, body.predicate, body.value) == ("negative", "guarantee", "factual accuracy")


def test_a_condition_governs_the_claim_not_stands_apart() -> None:
    trailing = _one("- The model struggles with small text only when the font is under 8px.")
    assert trailing.condition == "only when the font is under 8px"
    assert trailing.value == "with small text"
    leading = _one("- When prompts are ambiguous, the model may guess.")
    assert leading.condition == "When prompts are ambiguous"
    assert (leading.modality, leading.predicate) == ("possible", "guess")
    assert _one("- The model occasionally produces distorted hands.").condition == ""


def test_attribution_is_who_holds_the_claim() -> None:
    assert _one("- Users report that the model sometimes ignores instructions.").attribution == "users"
    assert _one("- According to the authors, the model may hallucinate.").attribution == "the authors"
    assert _one("- The model may hallucinate.").attribution == "source"


def test_a_concession_is_dropped_and_its_pronoun_stays_unbound() -> None:
    out = _limitations("While the capabilities of image models are impressive, they can also reinforce social biases.")
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert residual.reason == "UNRESOLVED_SUBJECT" and residual.family == FAMILY
    (relation,) = out["relations"]
    assert relation.status == "PARTIAL" and residual.relation == relation.id


def test_a_fragment_keeps_its_words_as_the_open_operand() -> None:
    body = _one("- Poor performance on rare languages")
    assert (body.predicate, body.value, body.polarity) == ("", "Poor performance on rare languages", "positive")
    fragment = _one("- Cannot render legible text")
    assert (fragment.polarity, fragment.predicate, fragment.value) == ("negative", "render", "legible text")


def test_a_label_is_not_part_of_the_disclosure() -> None:
    body = _one("- Known issue: the model occasionally produces distorted hands")
    assert body.value == "distorted hands"


def test_a_placeholder_and_an_introducer_say_nothing() -> None:
    assert _limitations("- More information needed")["statements"] == []
    assert _limitations("The model has these limitations:\n\n- It may hallucinate.")["statements"][0].body.value == ""
    assert _limitations("- None")["residuals"] == []


def test_a_pointer_is_an_unread_literal_not_a_disclosure() -> None:
    out = _limitations("- See the paper for details.")
    (residual,) = out["residuals"]
    assert out["statements"] == [] and residual.reason == "UNREAD_LITERAL"
    assert residual.source == "See the paper for details."
    assert residual.family == FAMILY


# --- the subject is established, not assumed ---------------------------------------------------------------------


def test_a_single_artifact_card_binds_the_bare_subject_by_the_sole_self_rule() -> None:
    (statement,) = _limitations("- It may hallucinate.")["statements"]
    assert (_body(statement).subject, statement.scope) == ("artifact:0", "this_model")
    assert statement.standing.status.value == "known"  # no other subject "It" could mean


def test_a_derivative_card_does_not_say_whose_limitation_a_bare_the_model_is() -> None:
    out = _read(QUANT_HEAD + "## Limitations\n\n- The model may produce inaccurate answers.\n", "me/Quant-AWQ")
    assert out["statements"] == []
    (residual,) = out["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE"
    assert set(residual.candidates) == {"artifact:0", "artifact:1"}
    (relation,) = out["relations"]
    assert relation.status == "PARTIAL"
    (reference,) = [o for o in relation.operands if o.kind == "REFERENCE"]
    assert set(reference.candidates) == {"artifact:0", "artifact:1"}


def test_a_base_models_limitation_stays_on_the_base() -> None:
    out = _read(QUANT_HEAD + "## Limitations\n\n- The base model hallucinates facts.\n- This model is slower on CPUs.\n", "me/Quant-AWQ")
    base, own = out["statements"]
    assert (_body(base).subject, base.scope) == ("artifact:1", "base")
    assert (_body(own).subject, own.scope) == ("artifact:0", "this_model")
    assert (_body(own).predicate, _body(own).value) == ("is slower", "on CPUs")


def test_a_copied_original_description_is_bound_to_its_own_artifact_by_its_frame() -> None:
    card = QUANT_HEAD + "## Original model card\n\n### Limitations\n\n- The model hallucinates facts.\n"
    (statement,) = _read(card, "me/Quant-AWQ")["statements"]
    assert (_body(statement).subject, statement.scope) == ("artifact:1", "base")


def test_a_designation_binds_explicitly() -> None:
    card = QUANT_HEAD + "## Limitations\n\n- Base-7B occasionally repeats itself.\n"
    (statement,) = _read(card, "me/Quant-AWQ")["statements"]
    assert (_body(statement).subject, statement.standing.status.value) == ("artifact:1", "known")


def test_a_derivation_attaches_no_limitation_to_the_model() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n# Quant-AWQ\n\nA quantized version of Base-7B.\n"
    out = _read(card, "me/Quant-AWQ")
    assert out == {"statements": [], "relations": [], "residuals": []}


# --- where a context is read -------------------------------------------------------------------------------------


def test_an_open_description_is_read_only_at_limitation_vocabulary() -> None:
    card = "# Solo\n\n## Model description\n\nThe model does not support video. The model may hallucinate facts.\n"
    out = _read(card)
    assert [_body(s).value for s in out["statements"]] == ["facts"]


def test_a_context_that_discloses_neither_function_reads_empty() -> None:
    structure, readings, roster = _setup("# Solo\n\n## Capabilities\n\n- Text\n")
    for context in readings.contexts:
        assert read_limitations(context, roster=roster, observations=structure, readings=readings) == {
            "statements": [],
            "relations": [],
            "residuals": [],
        }


def test_a_context_reads_only_the_units_it_governs() -> None:
    card = "# Solo\n\n## Limitations\n\n- It may hallucinate.\n\n## Bias\n\nThe model may be biased.\n"
    structure, readings, roster = _setup(card)
    first, second = [c for c in readings.contexts if c.kind == "NATIVE_SECTION" and c.functions == ("LIMITATIONS",)]
    for context in (first, second):
        out = read_limitations(context, roster=roster, observations=structure, readings=readings)
        governed = {u.id for u in readings.units_in(context.id)}
        assert {s.source_ref for s in out["statements"]} <= governed


def test_the_readings_argument_is_optional_and_changes_nothing() -> None:
    structure, readings, roster = _setup(SOLO.format(items="- The model may hallucinate."))
    context = next(c for c in readings.contexts if c.kind == "LIST")
    assert read_limitations(context, roster=roster, observations=structure) == read_limitations(
        context, roster=roster, observations=structure, readings=readings
    )


# --- developed_by -------------------------------------------------------------------------------------------------


def test_a_lead_in_developer_is_read_from_the_roster() -> None:
    card = "# Solo\n\n- **Developed by:** itsbohara\n"
    out = _read(card)
    (statement,) = out["statements"]
    (relation,) = out["relations"]
    body = _body(statement)
    assert (body.subject, body.predicate, body.value, body.polarity) == ("artifact:0", "developed_by", "itsbohara", "positive")
    assert relation.kind == "developed_by"
    assert [(o.role, o.text) for o in relation.operands if o.kind == "TERM"] == [("developer", "itsbohara")]


def test_an_announcing_sentence_gives_the_developer_with_the_leading_colon_dropped() -> None:
    out = _read("# Solo\n\nThis is a base model. Developed by: Stability AI\n")
    (statement,) = out["statements"]
    assert _body(statement).value == "Stability AI"


def test_the_subject_of_an_authorship_sentence_is_bound_not_assumed() -> None:
    card = QUANT_HEAD + "## Model description\n\nBase-7B was developed by Acme Labs.\n"
    out = _read(card, "me/Quant-AWQ")
    (statement,) = out["statements"]
    assert (_body(statement).subject, statement.scope, _body(statement).value) == ("artifact:1", "base", "Acme Labs")
    unknown = _read(QUANT_HEAD + "## Model description\n\nThe pipeline was created by Acme Labs.\n", "me/Quant-AWQ")
    assert unknown["statements"] == []
    assert [r.reason for r in unknown["residuals"]] == ["UNRESOLVED_SUBJECT"]


def test_authors_under_an_authors_heading_are_authors() -> None:
    out = _read("# Solo\n\n## Authors\n\n- Alice Smith\n- Bob Jones\n")
    assert [_body(s).value for s in out["statements"]] == ["Alice Smith", "Bob Jones"]
    assert {o.role for r in out["relations"] for o in r.operands if o.kind == "TERM"} == {"author"}


def test_credits_boilerplate_is_set_aside_never_mined() -> None:
    card = "# Solo\n\n## Acknowledgements\n\nThanks to everyone. Developed by someone else.\n\n- **Developed by:** kosbu\n"
    assert _read(card) == {"statements": [], "relations": [], "residuals": []}


# --- cites --------------------------------------------------------------------------------------------------------


BIBTEX = """# Solo

## Citation

If you use this model, please cite:

```bibtex
@article{podell2023sdxl,
  title={SDXL: Improving {Latent} Diffusion Models},
  author={Podell, Dustin},
  year={2023}
}
@misc{keyonly,
  year={2024}
}
```
"""


def test_bibtex_entries_are_cites_by_title_then_key_and_the_ask_is_no_citation() -> None:
    out = _read(BIBTEX)
    assert [(_body(s).predicate, _body(s).value) for s in out["statements"]] == [
        ("cites", "SDXL: Improving Latent Diffusion Models"),
        ("cites", "keyonly"),
    ]
    assert out["residuals"] == []
    assert {r.kind for r in out["relations"]} == {"cites"}


def test_references_and_scholarly_links_are_cites() -> None:
    card = (
        "# Solo\n\n## References\n\n- Smith et al. 2020. A Paper Title.\n- [Paper](https://arxiv.org/abs/2001.00001)\n\n"
        "## Citation\n\nSee [Attention is all you need](https://arxiv.org/abs/1706.03762) and arXiv:2001.00002.\n"
    )
    values = [_body(s).value for s in _read(card)["statements"]]
    assert "Smith et al. 2020. A Paper Title" in values
    assert "https://arxiv.org/abs/2001.00001" in values
    assert "Attention is all you need" in values


def test_citation_prose_without_a_citation_is_an_unread_literal() -> None:
    out = _read("# Solo\n\n## Citation\n\nThe authors will publish later.\n")
    assert out["statements"] == []
    assert [r.reason for r in out["residuals"]] == ["UNREAD_LITERAL"]


# --- the contract -------------------------------------------------------------------------------------------------


def test_the_reading_has_the_uniform_shape_and_round_trips() -> None:
    out = _limitations("- The model occasionally produces distorted hands.\n- See the paper.")
    assert set(out) == {"statements", "relations", "residuals"}
    for statement in out["statements"]:
        assert from_canonical(canonical(statement)) == statement
    for relation in out["relations"]:
        assert isinstance(relation, Relation) and relation_from_canonical(relation_canonical(relation)) == relation
    for residual in out["residuals"]:
        assert isinstance(residual, Residual) and relation_from_canonical(relation_canonical(residual)) == residual


def test_the_reading_is_deterministic_with_stable_ids() -> None:
    card = BIBTEX + "\n## Limitations\n\n- The model may hallucinate.\n- It cannot see.\n"
    assert _read(card) == _read(card)
    ids = [s.id for s in _read(card)["statements"]]
    assert len(ids) == len(set(ids))


def test_a_statement_points_at_its_unit_and_its_evidence() -> None:
    structure, readings, roster = _setup(SOLO.format(items="- The model may hallucinate."))
    (statement,) = [
        s
        for c in readings.contexts
        for s in read_limitations(c, roster=roster, observations=structure, readings=readings)["statements"]
    ]
    unit = next(u for u in readings.units if u.id == statement.source_ref)
    assert statement.span is not None and unit.span[0] <= statement.span[0] and statement.span[1] <= unit.span[1]
    assert _body(statement).evidence and _body(statement).evidence[0].extractor == FAMILY
