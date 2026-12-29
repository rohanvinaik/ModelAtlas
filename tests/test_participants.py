"""Tests for the participant roster of model_atlas.cards.participants (topology §4).

Hand-written from the topology: this_model is `artifact:0` and distinct from its base; a merge of three is three
distinct parents; a benchmark table's other columns are comparison subjects and never genealogical siblings; a
scope is derived from the relationship; and a mention that cannot be settled is no participant.
"""

from __future__ import annotations

from model_atlas.cards.participants import (
    ARTIFACT_KINDS,
    PARTICIPANT_KINDS,
    RELATIONSHIPS,
    Participant,
    Roster,
    designation_key,
    read_participants,
    scope_of,
)
from model_atlas.cards.statement import SCOPES
from model_atlas.cards.structure import read_structure
from model_atlas.cards.units import read_contexts


def _roster(card: str, model_id: str | None = "kosbu/Llama-3.3-70B-Instruct-AWQ") -> Roster:
    structure = read_structure(card)
    return read_participants(structure, read_contexts(structure, model_id), model_id)


def _named(roster: Roster, designation: str) -> Participant:
    (found,) = roster.find(designation)
    return found


QUANT = """---
base_model: meta-llama/Llama-3.3-70B-Instruct
base_model_relation: quantized
---
# Llama-3.3-70B-Instruct-AWQ

This is an AWQ 4-bit quantized version of Llama-3.3-70B-Instruct.
"""


def test_the_declared_vocabularies_are_consistent() -> None:
    assert ARTIFACT_KINDS <= PARTICIPANT_KINDS
    assert {scope_of(relationship) for relationship in RELATIONSHIPS} <= SCOPES


def test_scope_is_derived_from_the_relationship() -> None:
    assert scope_of("self") == "this_model"
    for parent in ("derived_from", "finetuned_from", "merged_from", "quantized_from"):
        assert scope_of(parent) == "base"
    assert scope_of("variant") == "variant"
    assert scope_of("sibling") == "sibling"
    assert scope_of("compared_with") == "general"
    assert scope_of("developed_by") == "general"


def test_designation_key_ignores_case_punctuation_and_organisation() -> None:
    assert designation_key("meta-llama/Llama-3.3-70B-Instruct") == designation_key("llama 3.3 70b instruct")
    assert designation_key("`Phi-4-mini`") != designation_key("Phi-4-mini-reasoning")
    assert designation_key("") == ""


def test_a_quant_card_binds_this_model_and_its_base_as_distinct_participants() -> None:
    roster = _roster(QUANT)
    this, base = roster.participants[0], roster.participants[1]
    assert (this.id, this.kind, this.scope) == ("artifact:0", "THIS_MODEL", "this_model")
    assert this.designation == "kosbu/Llama-3.3-70B-Instruct-AWQ"
    assert this.role == "quantization"
    assert (base.id, base.kind, base.scope) == ("artifact:1", "PARENT", "base")
    assert base.relationship == "quantized_from"
    assert base.designation == "meta-llama/Llama-3.3-70B-Instruct"
    assert this.id != base.id and this.key != base.key
    # The front matter and the announcing sentence name the same parent: one participant, two bases.
    assert [basis.rule for basis in base.bases] == ["front-matter", "announcement"]
    assert roster.this_model is this
    assert roster.parents() == (base,)


def test_a_merge_of_three_yields_three_distinct_parents_from_front_matter() -> None:
    card = "---\nbase_model:\n- org/Alpha-7B\n- org/Beta-7B\n- Gamma-7B\nbase_model_relation: merge\n---\n# Mix\n"
    roster = _roster(card, "me/Mix-21B")
    parents = roster.parents()
    assert [p.designation for p in parents] == ["org/Alpha-7B", "org/Beta-7B", "Gamma-7B"]
    assert len({p.id for p in parents}) == 3
    assert {p.relationship for p in parents} == {"merged_from"}
    assert {p.scope for p in parents} == {"base"}
    assert roster.this_model.role == "merge"


def test_a_merge_of_three_yields_three_distinct_parents_from_a_merge_configuration() -> None:
    card = (
        "# Mix\n\n## Merge Details\n\n```yaml\nmerge_method: linear\nmodels:\n"
        "  - model: org/Alpha-7B\n  - model: org/Beta-7B\n  - model: org/Gamma-7B\n"
        "dtype: bfloat16\n```\n"
    )
    parents = _roster(card, "me/Mix-21B").parents()
    assert [p.designation for p in parents] == ["org/Alpha-7B", "org/Beta-7B", "org/Gamma-7B"]
    assert {basis.rule for p in parents for basis in p.bases} == {"merge-config"}


def test_slices_name_each_source_once_and_the_merge_base_has_a_role() -> None:
    card = (
        "```yaml\nslices:\n- sources:\n  - model: A/One-1B\n    layer_range: [0, 8]\n"
        "  - model: B/Two-1B\n    layer_range: [0, 8]\n- sources:\n  - model: A/One-1B\n"
        "merge_method: slerp\nbase_model: C/Base-1B\n```\n"
    )
    parents = _roster(card, "me/M").parents()
    assert [p.designation for p in parents] == ["A/One-1B", "B/Two-1B", "C/Base-1B"]
    assert [p.role for p in parents] == ["", "", "merge-base"]


def test_a_merge_announced_in_prose_names_each_parent() -> None:
    card = "# Mix\n\nThis is a merge of Alpha-7B, Beta-7B and Gamma-7B using mergekit.\n"
    parents = _roster(card, "me/Mix").parents()
    assert [p.designation for p in parents] == ["Alpha-7B", "Beta-7B", "Gamma-7B"]
    assert {p.relationship for p in parents} == {"merged_from"}


def test_a_mention_that_is_no_name_is_no_participant() -> None:
    card = "# X\n\nThis is a fine-tuned version of the original model from scratch.\n"
    assert _roster(card, "me/X").parents() == ()


def test_a_bare_base_model_declares_a_parent_and_nothing_else() -> None:
    roster = _roster("---\nbase_model: org/Base-7B\n---\n# Tuned\n", "me/Tuned")
    assert [p.kind for p in roster.participants] == ["THIS_MODEL", "PARENT"]


def test_lead_ins_establish_authors_and_datasets_but_not_placeholders() -> None:
    card = (
        "# X\n\n- **Developed by:** itsbohara\n- **Funded by:** [More Information Needed]\n"
        "- **Training data:** [ds/web](https://x.y), `ds/code`\n- **Base model:** org/Base-7B\n"
    )
    roster = _roster(card, "me/X")
    assert [p.designation for p in roster.of_kind("AGENT")] == ["itsbohara"]
    assert roster.of_kind("AGENT")[0].id == "agent:0"
    assert [p.designation for p in roster.of_kind("DATASET")] == ["ds/web", "ds/code"]
    assert [p.designation for p in roster.parents()] == ["org/Base-7B"]
    assert roster.parents()[0].relationship == "derived_from"


def test_front_matter_datasets_and_library_are_participants() -> None:
    roster = _roster("---\ndatasets:\n- a/b\nlibrary_name: transformers\n---\n# X\n", "me/X")
    assert [(p.id, p.kind, p.relationship) for p in roster.participants[1:]] == [
        ("dataset:0", "DATASET", "trained_on"),
        ("runtime:0", "RUNTIME", "runs_with"),
    ]


TABLE = """## Evaluation

| Benchmark | GLM-4.7-Flash | Qwen3-30B-A3B | GPT-OSS-20B |
|---|---|---|---|
| AIME 25 | 91.6 | 85.0 | 91.7 |
| GPQA | 75.2 | 73.4 | 71.5 |
"""
REORDERED = """## Evaluation

| Benchmark | GPT-OSS-20B | GLM-4.7-Flash | Qwen3-30B-A3B |
|---|---|---|---|
| AIME 25 | 91.7 | 91.6 | 85.0 |
| GPQA | 71.5 | 75.2 | 73.4 |
"""


def _scores(card: str) -> dict[tuple[str, str], str]:
    """(subject designation, benchmark designation) -> the cell's score, from the table bindings alone."""
    structure = read_structure(card)
    roster = read_participants(structure, read_contexts(structure, "zai-org/GLM-4.7-Flash"), "zai-org/GLM-4.7-Flash")
    (group,) = [g for g in structure.groups if g.table is not None]
    assert group.table is not None
    binding = roster.table(group.table.id)
    assert binding is not None and binding.axis == "COLUMNS"
    measures = dict(binding.measures)
    found: dict[tuple[str, str], str] = {}
    for row in group.table.rows[1:]:
        for cell in row.cells[1:]:
            subject = binding.subject_of(cell)
            assert subject is not None
            participant, measure = roster.get(subject), roster.get(measures[cell.row_id])
            assert participant is not None and measure is not None
            found[(participant.designation or "this", measure.designation)] = cell.text
    return found


def test_a_benchmark_table_binds_each_column_to_its_own_model() -> None:
    scores = _scores(TABLE)
    assert scores[("zai-org/GLM-4.7-Flash", "AIME 25")] == "91.6"
    assert scores[("Qwen3-30B-A3B", "AIME 25")] == "85.0"
    assert scores[("GPT-OSS-20B", "GPQA")] == "71.5"


def test_reordering_the_columns_leaves_every_subject_to_score_binding_unchanged() -> None:
    assert _scores(TABLE) == _scores(REORDERED)


def test_a_benchmark_columns_other_models_are_comparison_subjects_not_siblings() -> None:
    structure = read_structure(TABLE)
    roster = read_participants(structure, read_contexts(structure, "zai-org/GLM-4.7-Flash"), "zai-org/GLM-4.7-Flash")
    other = _named(roster, "Qwen3-30B-A3B")
    assert (other.kind, other.relationship, other.scope, other.standing) == (
        "COMPARISON",
        "compared_with",
        "general",
        "SUPPORTED",
    )
    assert not roster.of_kind("SIBLING")
    assert [p.designation for p in roster.of_kind("BENCHMARK")] == ["AIME 25", "GPQA"]
    assert roster.this_model.id == "artifact:0"  # the disclosed column is the disclosed model, not a new participant
    assert len(roster.of_kind("COMPARISON")) == 2


def test_a_comparison_column_that_is_the_base_binds_to_the_parent() -> None:
    card = "---\nbase_model: org/Base-7B\n---\n" + TABLE.replace("Qwen3-30B-A3B", "Base-7B")
    structure = read_structure(card)
    roster = read_participants(structure, read_contexts(structure, "zai-org/GLM-4.7-Flash"), "zai-org/GLM-4.7-Flash")
    base = _named(roster, "Base-7B")
    assert base.kind == "PARENT" and base.scope == "base"
    assert base.relationships == ("derived_from", "compared_with")
    assert len(roster.of_kind("COMPARISON")) == 1


def test_a_table_with_models_in_its_rows_is_read_by_its_corner_cell() -> None:
    card = "## Results\n\n| Model | MMLU |\n|---|---|\n| Foo-7B | 60 |\n| Bar-7B | 55 |\n"
    structure = read_structure(card)
    roster = read_participants(structure, read_contexts(structure, "me/X"), "me/X")
    (group,) = [g for g in structure.groups if g.table is not None]
    assert group.table is not None
    binding = roster.table(group.table.id)
    assert binding is not None and binding.axis == "ROWS"
    cell = group.table.rows[1].cells[1]
    subject = binding.subject_of(cell)
    assert subject is not None
    found = roster.get(subject)
    assert found is not None and found.designation == "Foo-7B"
    assert binding.subject_of(group.table.rows[0].cells[1]) is None  # under ROWS a header cell names a measure


def test_a_table_whose_model_axis_nothing_settles_is_bound_to_nothing() -> None:
    card = "## Results\n\n| Thing | A | B |\n|---|---|---|\n| x | 1 | 2 |\n"
    structure = read_structure(card)
    roster = read_participants(structure, read_contexts(structure, "me/Q"), "me/Q")
    (binding,) = roster.tables
    assert binding.axis == "UNRESOLVED" and binding.subjects == ()
    assert [p.kind for p in roster.participants] == ["THIS_MODEL"]


def test_a_distribution_table_names_the_weight_files_as_variants_with_their_roles() -> None:
    card = (
        "## Download\n\n| Filename | Size |\n|---|---|\n| [m-Q4_K_M.gguf](https://x) | 4GB |\n"
        "| mmproj-F16.gguf | 1GB |\n| my-lora.safetensors | 1MB |\n"
    )
    variants = _roster(card, "me/X-GGUF").of_kind("VARIANT")
    assert [(p.designation, p.role, p.scope) for p in variants] == [
        ("m-Q4_K_M.gguf", "", "variant"),
        ("mmproj-F16.gguf", "projector", "variant"),
        ("my-lora.safetensors", "adapter", "variant"),
    ]
    assert [p.id for p in variants] == ["artifact:1", "artifact:2", "artifact:3"]
    assert all(p.relationship == "variant" for p in variants)


def test_siblings_come_from_a_sibling_heading_and_stay_apart_from_parents() -> None:
    card = "# X\n\n## Other variants\n\n- X-14B\n- X-32B\n"
    roster = _roster(card, "me/X-7B")
    assert [(p.designation, p.scope) for p in roster.of_kind("SIBLING")] == [("X-14B", "sibling"), ("X-32B", "sibling")]
    assert roster.parents() == ()


def test_a_model_id_less_card_still_has_a_disclosed_model() -> None:
    roster = _roster("# X\n", None)
    assert roster.this_model.id == "artifact:0" and roster.this_model.designation == ""
    assert roster.find("") == ()


def test_the_roster_is_deterministic() -> None:
    assert _roster(QUANT) == _roster(QUANT)
