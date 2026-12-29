"""Tests for the reported-behavior (held) reader of model_atlas.cards.reported (topology §3, §7, §9).

Hand-written from the spec: a benchmark table's columns bind to their OWN models and reordering the columns changes
no subject-to-score binding; a reported evaluation is held content (the fact of evaluation apart from the score,
nothing sets a position); a boast is preserved but given no evaluation structure; "not tested" is a negative
evaluation-status claim and never a capability; and the unread is a typed residual, never a guess.
"""

from __future__ import annotations

from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.relations import RESIDUAL_REASONS, canonical, from_canonical
from model_atlas.cards.reported import (
    CLAIMS,
    EVALUATED_ON,
    HELD_WARRANT,
    HeldClaim,
    held_claims,
    read_reported,
)
from model_atlas.cards.statement import SCOPES, Literal
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import Context, read_contexts

MODEL = "zai-org/GLM-4.7-Flash"
TABLE = """| Benchmark | GLM-4.7-Flash | Qwen3-30B-A3B | GPT-OSS-20B |
|---|---|---|---|
| AIME 25 | 91.6 | 85.0 | 91.7 |
| GPQA (Diamond) | 75.2% | 73.4 | OOM |
| MMLU (5-shot) | 83.0 | - | 71.5 |
"""
REORDERED = """| Benchmark | GPT-OSS-20B | GLM-4.7-Flash | Qwen3-30B-A3B |
|---|---|---|---|
| AIME 25 | 91.7 | 91.6 | 85.0 |
| GPQA (Diamond) | OOM | 75.2% | 73.4 |
| MMLU (5-shot) | 71.5 | 83.0 | - |
"""


def _card(table: str = TABLE, extra: str = "") -> str:
    return f"---\nlicense: mit\n---\n# GLM-4.7-Flash\n\nA 30B-A3B MoE model.\n\n## Performance\n\n{table}\n{extra}"


def _setup(card: str, model_id: str = MODEL) -> tuple[CardStructure, Roster, list[Context]]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    roster = read_participants(structure, readings, model_id)
    resolved = [c for c in readings.contexts if c.functions == ("REPORTED_BEHAVIOR",)]
    return structure, roster, resolved


def _read(card: str, model_id: str = MODEL, pick: int = 0) -> dict[str, list]:
    structure, roster, resolved = _setup(card, model_id)
    return read_reported(resolved[pick], roster=roster, observations=structure.observations)


def _read_all(card: str, model_id: str = MODEL) -> tuple[dict[str, list], Roster]:
    """The reading of the largest context that allows REPORTED_BEHAVIOR (the unresolved section of prose)."""
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    roster = read_participants(structure, readings, model_id)
    wide = [c for c in readings.contexts if "REPORTED_BEHAVIOR" in c.functions and c.kind == "NATIVE_SECTION"]
    context = max(wide, key=lambda c: c.extent[1] - c.extent[0])
    return read_reported(context, roster=roster, observations=structure.observations), roster


def _bindings(reading: dict[str, list], roster: Roster) -> set[tuple[str, str, str, str]]:
    """(subject designation, benchmark, value, configuration): identity-independent."""
    out = set()
    for claim in held_claims(reading):
        participant = roster.get(claim.subject)
        assert participant is not None
        out.add((participant.designation, claim.benchmark, claim.value, claim.configuration))
    return out


def test_each_score_binds_to_the_model_of_its_own_column() -> None:
    structure, roster, resolved = _setup(_card())
    reading = read_reported(resolved[0], roster=roster, observations=structure.observations)
    assert _bindings(reading, roster) == {
        (MODEL, "AIME 25", "91.6", ""),
        ("Qwen3-30B-A3B", "AIME 25", "85.0", ""),
        ("GPT-OSS-20B", "AIME 25", "91.7", ""),
        (MODEL, "GPQA (Diamond)", "75.2", ""),
        ("Qwen3-30B-A3B", "GPQA (Diamond)", "73.4", ""),
        (MODEL, "MMLU", "83.0", "5-shot"),
        ("GPT-OSS-20B", "MMLU", "71.5", "5-shot"),
    }


def test_reordering_the_columns_changes_no_subject_to_score_binding() -> None:
    first_structure, first_roster, first_context = _setup(_card())
    second_structure, second_roster, second_context = _setup(_card(REORDERED))
    first = read_reported(first_context[0], roster=first_roster, observations=first_structure.observations)
    second = read_reported(second_context[0], roster=second_roster, observations=second_structure.observations)
    assert _bindings(first, first_roster) == _bindings(second, second_roster)
    assert len(first["statements"]) == len(second["statements"]) == 7
    # the disclosed model keeps its own scores, whatever the column order
    own = {claim.value for claim in held_claims(second) if second_roster.get(claim.subject).scope == "this_model"}  # type: ignore[union-attr]
    assert own == {"91.6", "75.2", "83.0"}


def test_a_scores_subject_is_its_columns_model_never_this_model_by_default() -> None:
    structure, roster, resolved = _setup(_card())
    reading = read_reported(resolved[0], roster=roster, observations=structure.observations)
    scopes = {roster.get(c.subject).designation: c.scope for c in held_claims(reading)}  # type: ignore[union-attr]
    assert scopes[MODEL] == "this_model"
    assert scopes["Qwen3-30B-A3B"] == scopes["GPT-OSS-20B"] == "general"
    assert {c.scope for c in held_claims(reading)} <= SCOPES


def test_the_structured_held_claim_carries_its_fields_and_comparison_artifacts() -> None:
    structure, roster, resolved = _setup(_card())
    reading = read_reported(resolved[0], roster=roster, observations=structure.observations)
    claim = next(c for c in held_claims(reading) if c.benchmark == "GPQA (Diamond)" and c.scope == "this_model")
    assert (claim.value, claim.unit, claim.polarity, claim.attribution) == ("75.2", "%", "positive", "source")
    assert claim.comparison_artifacts == ("GPT-OSS-20B", "Qwen3-30B-A3B")
    assert claim.anchors and claim.relation and claim.statement
    assert isinstance(claim, HeldClaim)


def test_the_fact_of_evaluation_is_a_statement_and_the_score_is_a_separate_relation() -> None:
    reading = _read(_card())
    statement = reading["statements"][0]
    relation = reading["relations"][0]
    assert isinstance(statement.body, Literal) and statement.body.predicate == EVALUATED_ON
    assert statement.body.value == "AIME 25"
    assert relation.kind == EVALUATED_ON and relation.status == "READ"
    assert [o.ref for o in relation.operands if o.kind == "STATEMENT"] == [statement.id]
    assert "91.6" not in (statement.body.value, statement.body.predicate)
    assert {o.role for o in relation.operands if o.kind == "TERM"} >= {"benchmark", "value", "attribution"}


def test_nothing_reported_sets_a_position() -> None:
    reading = _read(_card(extra="GLM-4.7-Flash is the best model in its class.\n"))
    for record in (*reading["statements"], *reading["relations"]):
        assert HELD_WARRANT in record.rule.warrants
        assert "admission:held_content" in record.rule.warrants
    predicates = {s.body.predicate for s in reading["statements"]}
    assert predicates <= {EVALUATED_ON, CLAIMS}


def test_a_boast_is_kept_with_no_evaluation_structure() -> None:
    card = "# GLM-4.7-Flash\n\n## Performance\n\nIt is the strongest model in the 30B class. It outperforms Qwen3-30B-A3B.\n"
    reading, roster = _read_all(card)
    claims = [s for s in reading["statements"] if s.body.predicate == CLAIMS]
    assert [c.body.value for c in claims] == [
        "is the strongest model in the 30B class",
        "outperforms Qwen3-30B-A3B",
    ]
    assert not [s for s in reading["statements"] if s.body.predicate == EVALUATED_ON]
    assert reading["relations"] == []
    assert {c.body.subject for c in claims} == {roster.this_model.id}


def test_a_measurement_sentence_is_a_held_evaluation_with_its_configuration_and_attribution() -> None:
    card = (
        "# GLM-4.7-Flash\n\n## Evaluation\n\n"
        "According to the Open LLM Leaderboard, GLM-4.7-Flash scores 59.2% on SWE-bench Verified (pass@1).\n"
    )
    reading, _ = _read_all(card)
    (claim,) = held_claims(reading)
    assert (claim.benchmark, claim.value, claim.unit, claim.metric) == ("SWE-bench Verified", "59.2", "%", "pass@1")
    assert claim.attribution == "Open LLM Leaderboard"
    assert reading["residuals"] == []


def test_an_evaluation_without_a_score_is_only_the_fact() -> None:
    card = "# GLM-4.7-Flash\n\n## Evaluation\n\nIt was evaluated on MMLU and GSM8K.\n"
    reading, _ = _read_all(card)
    assert [(s.body.value, s.body.polarity) for s in reading["statements"]] == [("MMLU", "positive"), ("GSM8K", "positive")]
    assert reading["relations"] == []


def test_an_untested_capability_is_a_negative_evaluation_status_never_a_capability() -> None:
    card = "# GLM-4.7-Flash\n\n## Evaluation\n\nVideo has not been tested.\n"
    reading, roster = _read_all(card)
    (statement,) = reading["statements"]
    assert (statement.body.predicate, statement.body.value, statement.body.polarity) == (EVALUATED_ON, "Video", "negative")
    assert statement.body.subject == roster.this_model.id
    assert not [s for s in reading["statements"] if s.body.predicate == "supports"]


def test_a_derivative_cards_bare_result_list_is_unresolved_not_this_model() -> None:
    card = (
        "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\nbase_model_relation: merge\n---\n# Mix\n\n"
        "## Evaluation\n\n- MMLU: 83.2%\n"
    )
    reading, roster = _read_all(card, "me/Mix")
    assert reading["statements"] == [] and reading["relations"] == []
    (residual,) = reading["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and residual.reason in RESIDUAL_REASONS
    assert set(residual.candidates) >= {p.id for p in roster.parents()}
    assert residual.source == "MMLU: 83.2%"


def test_a_base_models_score_stays_on_the_base() -> None:
    table = "| Benchmark | Quant-AWQ | Base-7B |\n|---|---|---|\n| MMLU | 80.0 | 83.0 |\n"
    card = (
        "---\nbase_model: org/Base-7B\nbase_model_relation: quantized\n---\n# Quant-AWQ\n\n## Results\n\n" + table
    )
    structure, roster, resolved = _setup(card, "me/Quant-AWQ")
    reading = read_reported(resolved[0], roster=roster, observations=structure.observations)
    by_name = {roster.get(c.subject).designation: (c.value, c.scope) for c in held_claims(reading)}  # type: ignore[union-attr]
    assert by_name["me/Quant-AWQ"] == ("80.0", "this_model")
    assert by_name["org/Base-7B"] == ("83.0", "base")  # the column is the established parent, scored on its own


def test_a_table_whose_model_axis_is_not_established_is_one_unresolved_subject_residual() -> None:
    table = "| Thing | Size | Score |\n|---|---|---|\n| alpha | 7 | 81.5 |\n| beta | 13 | 88.0 |\n"
    reading = _read(f"# Mix\n\n## Results\n\n{table}", "me/Mix")
    assert reading["statements"] == [] and reading["relations"] == []
    (residual,) = reading["residuals"]
    assert residual.reason == "UNRESOLVED_SUBJECT"
    assert "alpha" in residual.source


def test_the_unread_is_preserved_verbatim_as_a_residual() -> None:
    reading = _read(_card())
    (residual,) = reading["residuals"]
    assert (residual.reason, residual.source, residual.family) == ("UNREAD_LITERAL", "OOM", "reported")
    assert residual.span[1] - residual.span[0] == 3  # card coordinates
    text = "# GLM-4.7-Flash\n\n## Evaluation\n\nGLM-4.7-Flash scores 59.2 on AIME 25, versus 22.0 for Qwen3.\n"
    left, _ = _read_all(text)
    assert [r.source for r in left["residuals"]] == ["versus 22.0 for Qwen3"]
    assert len(left["statements"]) == 1


def test_an_empty_or_placeholder_cell_is_no_claim_and_no_residual() -> None:
    reading = _read(_card())
    sources = [r.source for r in reading["residuals"]]
    assert "-" not in sources
    assert not any(c.benchmark == "MMLU" and c.comparison_artifacts and "Qwen3-30B-A3B" == c.value for c in held_claims(reading))
    assert len([c for c in held_claims(reading) if c.benchmark == "MMLU"]) == 2


def test_a_context_that_does_not_allow_reported_behavior_reads_nothing() -> None:
    structure = read_structure(_card(extra="\n## Usage\n\nRun it with transformers.\n"))
    readings = read_contexts(structure, MODEL)
    roster = read_participants(structure, readings, MODEL)
    other = next(c for c in readings.contexts if "REPORTED_BEHAVIOR" not in c.functions)
    assert read_reported(other, roster=roster, observations=structure.observations) == {
        "statements": [],
        "relations": [],
        "residuals": [],
    }


def test_the_reading_is_confined_to_the_given_context() -> None:
    structure, roster, resolved = _setup(_card(extra="\n## Notes\n\nGLM-4.7-Flash scores 10.0 on OTHER.\n"))
    reading = read_reported(resolved[0], roster=roster, observations=structure.observations)
    assert "OTHER" not in {c.benchmark for c in held_claims(reading)}


def test_the_model_index_of_the_front_matter_is_read() -> None:
    card = (
        "---\nmodel-index:\n- name: GLM-4.7-Flash\n  results:\n  - task:\n      type: text-generation\n"
        "    dataset:\n      name: AIME 2025\n      type: aime\n      args:\n        num_few_shot: 5\n"
        "    metrics:\n    - type: pass@1\n      value: 91.6\n    source:\n      name: Open LLM Leaderboard\n---\n# GLM-4.7-Flash\n"
    )
    structure = read_structure(card)
    readings = read_contexts(structure, MODEL)
    roster = read_participants(structure, readings, MODEL)
    front = next(c for c in readings.contexts if c.kind == "FRONT_MATTER")
    reading = read_reported(front, roster=roster, observations=structure.observations)
    (claim,) = held_claims(reading)
    assert (claim.benchmark, claim.value, claim.metric, claim.configuration) == ("AIME 2025", "91.6", "pass@1", "num_few_shot: 5")
    assert claim.attribution == "Open LLM Leaderboard" and claim.scope == "this_model"


def test_the_reading_is_deterministic_and_round_trips() -> None:
    first, second = _read(_card()), _read(_card())
    assert first == second
    for record in (*first["statements"], *first["relations"], *_read(_card())["residuals"]):
        assert from_canonical(canonical(record)) == record
