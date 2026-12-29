"""Tests for the operating-conditions reader of model_atlas.cards.operating (`read_operating`, topology §3, §5, §9).

Hand-written from the topology: `requires` / `runs_with` are read from construction and structure, with the
operand left open for the source and its role named; polarity, modality and condition are separate dimensions; the
subject of every statement goes through `binding.bind_subject` (nothing is assumed, nothing is inherited); a
requirement the reader cannot hold to a participant is a PARTIAL relation beside a typed residual; and the reading
is deterministic. The §9 checks: a "must use that branch to run it" requirement is recovered, and two quantizations
with different hardware keep variant-specific requirements.
"""

from __future__ import annotations

from typing import Any

from model_atlas.cards import relations as rel
from model_atlas.cards import statement as stm
from model_atlas.cards.binding import frame_of
from model_atlas.cards.operating import ROLES, VERBS, operand_role, read_operating
from model_atlas.cards.participants import Roster, read_participants
from model_atlas.cards.structure import CardStructure, read_structure
from model_atlas.cards.units import ContextReading, read_contexts

Merged = dict[str, list[Any]]


def _setup(card: str, model_id: str = "acme/Solo") -> tuple[CardStructure, ContextReading, Roster]:
    structure = read_structure(card)
    readings = read_contexts(structure, model_id)
    return structure, readings, read_participants(structure, readings, model_id)


def _read(card: str, model_id: str = "acme/Solo", *, framed: bool = False) -> Merged:
    """Every context of the card read, the results merged with duplicate ids dropped (as the orchestrator will)."""
    structure, readings, roster = _setup(card, model_id)
    merged: Merged = {"statements": [], "relations": [], "residuals": []}
    seen: set[str] = set()
    for context in readings.contexts:
        frame = frame_of(structure, readings, roster, context) if framed else None
        result = read_operating(context, roster=roster, observations=structure.observations, frame=frame)
        for key, items in result.items():
            for item in items:
                if item.id not in seen:
                    seen.add(item.id)
                    merged[key].append(item)
    return merged


def _facts(card: str, model_id: str = "acme/Solo", **options: Any) -> list[tuple[str, str, str, str, str]]:
    """(predicate, value, polarity, modality, condition) of every statement, in reading order."""
    out = _read(card, model_id, **options)["statements"]
    return [(s.body.predicate, s.body.value, s.body.polarity, s.body.modality, s.body.condition) for s in out]


def _one(card: str, value: str, model_id: str = "acme/Solo", **options: Any) -> Any:
    (found,) = [s for s in _read(card, model_id, **options)["statements"] if s.body.value == value]
    return found


# ---------------------------------------------------------------------------------------------------
# The contract
# ---------------------------------------------------------------------------------------------------

BRANCH = """# Solo

## Usage

Only supported on the `gpt-oss` branch of llama.cpp. You must use that branch to run it.
"""


def test_the_result_is_the_card_analog_of_empty_read() -> None:
    structure, readings, roster = _setup(BRANCH)
    for context in readings.contexts:
        result = read_operating(context, roster=roster, observations=structure.observations)
        assert set(result) == {"statements", "relations", "residuals"}
    assert VERBS == {"requires", "runs_with"}
    assert ROLES == {"format", "runtime", "hardware", "dependency", "configuration"}


def test_a_context_that_leaves_operating_conditions_out_reads_nothing() -> None:
    card = "---\nbase_model: acme/Base\n---\n# Solo\n\n## Limitations\n\nThis model requires a lot of VRAM.\n"
    structure, readings, roster = _setup(card)
    for context in readings.contexts:
        result = read_operating(context, roster=roster, observations=structure.observations)
        assert "OPERATING_CONDITIONS" in context.functions or not any(result.values())
    assert _read(card)["statements"] == []


def test_a_derivation_licenses_no_operating_requirement() -> None:
    card = "---\nbase_model: acme/Base-7B\n---\n# Solo\n\nThis is a quantized version of Base-7B.\n"
    assert _read(card, "acme/Solo") == {"statements": [], "relations": [], "residuals": []}


# ---------------------------------------------------------------------------------------------------
# §9: a required runtime branch in usage prose is recovered
# ---------------------------------------------------------------------------------------------------


def test_a_must_use_that_branch_requirement_is_recovered() -> None:
    got = _read(BRANCH)
    required = [s for s in got["statements"] if s.body.value == "that branch"]
    (branch,) = required
    assert (branch.body.predicate, branch.body.polarity, branch.body.modality) == ("requires", "positive", "necessary")
    assert operand_role(branch) == "runtime"
    assert branch.body.subject == "artifact:0" and branch.scope == "this_model"
    # "that branch" is kept as written and linked to the one branch mentioned before it.
    (link,) = [r for r in got["relations"] if r.kind == "REFERENCE"]
    assert link.status == "READ"
    assert [o.text for o in link.operands] == ["that branch", "gpt-oss branch"]


def test_a_requirement_recovered_in_a_derivative_card_is_the_cards_own_not_the_parents() -> None:
    card = "---\nbase_model: acme/Base\n---\n# Solo\n\n## Usage\n\n" + BRANCH.split("## Usage\n\n")[1]
    branch = _one(card, "that branch")
    assert branch.body.subject == "artifact:0" and branch.scope == "this_model"
    assert branch.body.subject != "artifact:1"


def test_two_earlier_branches_leave_the_deictic_operand_an_unresolved_reference() -> None:
    card = "# Solo\n\n## Usage\n\nUse the vllm branch or the sglang branch. You must use that branch to run it.\n"
    got = _read(card)
    (residual,) = [r for r in got["residuals"] if r.reason == "UNRESOLVED_REFERENCE"]
    assert residual.source == "that branch" and len(residual.candidates) == 2
    (link,) = [r for r in got["relations"] if r.kind == "REFERENCE"]
    assert link.status == "PARTIAL"
    assert [o.kind for o in link.operands] == ["TERM", "REFERENCE"]
    assert link.operands[1].candidates == residual.candidates
    # The requirement itself is still read, with the operand as written.
    assert _one(card, "that branch").body.predicate == "requires"


def test_a_deictic_operand_with_no_earlier_mention_stays_open() -> None:
    card = "# Solo\n\n## Usage\n\nYou must use that branch.\n"
    got = _read(card)
    (residual,) = got["residuals"]
    assert (residual.reason, residual.candidates) == ("UNRESOLVED_REFERENCE", ())


# ---------------------------------------------------------------------------------------------------
# §9: two quantizations with different hardware keep variant-specific requirements
# ---------------------------------------------------------------------------------------------------

QUANTS = """---
base_model: acme/Model
---
# Model GGUF

## Files

| File | Size |
|---|---|
| Model-Q4_K_M.gguf | 4 GB |
| Model-Q8_0.gguf | 8 GB |

## Hardware requirements

- Q4_K_M: needs 24 GB VRAM
- Q8_0: requires 48 GB VRAM
"""


def test_two_quantizations_keep_their_own_hardware() -> None:
    structure, readings, roster = _setup(QUANTS, "acme/Model-GGUF")
    q4, q8 = roster.find("Model-Q4_K_M.gguf")[0], roster.find("Model-Q8_0.gguf")[0]
    got = {s.body.value: s for s in _read(QUANTS, "acme/Model-GGUF")["statements"]}
    assert got["24 GB VRAM"].body.subject == q4.id and got["48 GB VRAM"].body.subject == q8.id
    assert q4.id != q8.id
    for found in got.values():
        assert found.scope == "variant"
        assert (found.body.predicate, operand_role(found)) == ("requires", "hardware")
        assert found.body.subject != roster.this_model.id


def test_variant_requirements_in_a_table_bind_to_each_rows_variant() -> None:
    card = QUANTS.split("## Hardware")[0] + (
        "## Compatibility\n\n| Quant | VRAM | Runtime |\n|---|---|---|\n"
        "| Q4_K_M | 24 GB | llama.cpp |\n| Q8_0 | 48 GB | vLLM or SGLang |\n"
    )
    structure, readings, roster = _setup(card, "acme/Model-GGUF")
    q4, q8 = roster.find("Model-Q4_K_M.gguf")[0], roster.find("Model-Q8_0.gguf")[0]
    statements = _read(card, "acme/Model-GGUF")["statements"]
    by_subject = {(s.body.subject, s.body.value): s for s in statements}
    assert by_subject[(q4.id, "24 GB")].body.predicate == "requires"
    assert operand_role(by_subject[(q4.id, "24 GB")]) == "hardware"
    assert operand_role(by_subject[(q4.id, "llama.cpp")]) == "runtime"
    assert by_subject[(q8.id, "48 GB")].rule.warrants[-1] == "header=VRAM"
    assert {value for (subject, value) in by_subject if subject == q8.id} == {"48 GB", "vLLM", "SGLang"}


def test_a_variant_label_that_two_variants_hold_is_an_unresolved_reference_and_binds_nothing() -> None:
    card = QUANTS.replace("Q8_0.gguf", "Q4_0.gguf").replace("Q8_0:", "Q4:").replace("Q4_K_M:", "Q4:")
    got = _read(card, "acme/Model-GGUF")
    assert [s.body.value for s in got["statements"]] == []
    assert {r.reason for r in got["residuals"]} == {"UNRESOLVED_REFERENCE"}
    assert all(len(r.candidates) == 2 for r in got["residuals"])
    assert all(r.status == "PARTIAL" for r in got["relations"])


def test_a_variant_requirement_stays_on_the_variant_beside_a_base_requirement() -> None:
    card = QUANTS.replace(
        "- Q4_K_M: needs 24 GB VRAM", "The base model needs 80 GB VRAM.\n\n- Q4_K_M: needs 24 GB VRAM"
    )
    scopes = {s.body.value: s.scope for s in _read(card, "acme/Model-GGUF")["statements"]}
    assert scopes == {"80 GB VRAM": "base", "24 GB VRAM": "variant", "48 GB VRAM": "variant"}


def test_a_name_no_variant_holds_is_a_partial_relation_and_an_unresolved_subject() -> None:
    card = "# Solo\n\n## Hardware requirements\n\n- Q4_K_M: 24 GB VRAM\n"
    got = _read(card)
    assert got["statements"] == []
    (relation,) = got["relations"]
    assert (relation.kind, relation.status) == ("requires", "PARTIAL")
    assert relation.operands[0].kind == "REFERENCE" and relation.operands[1].text == "24 GB VRAM"
    assert relation.operands[1].role == "hardware"
    (residual,) = got["residuals"]
    assert (residual.reason, residual.source, residual.relation) == ("UNRESOLVED_SUBJECT", "Q4_K_M", relation.id)


# ---------------------------------------------------------------------------------------------------
# Subjects: bound, never assumed; nothing inherited
# ---------------------------------------------------------------------------------------------------

DERIVED = """---
base_model: acme/Base-7B
---
# Quant

This is a quantized version of Base-7B.

## Requirements

The base model needs 80 GB VRAM. This model needs 24 GB VRAM.
"""


def test_a_base_requirement_stays_on_the_base_and_the_models_on_the_model() -> None:
    got = {s.body.value: s for s in _read(DERIVED, "acme/Quant")["statements"]}
    assert (got["80 GB VRAM"].body.subject, got["80 GB VRAM"].scope) == ("artifact:1", "base")
    assert (got["24 GB VRAM"].body.subject, got["24 GB VRAM"].scope) == ("artifact:0", "this_model")


def test_a_named_parent_binds_by_designation() -> None:
    got = _one(DERIVED.replace("The base model needs", "Base-7B needs"), "80 GB VRAM", "acme/Quant")
    assert got.body.subject == "artifact:1" and got.scope == "base"
    assert got.standing.status.value == "known"  # the designation is explicit


def test_a_pronoun_over_a_model_and_its_parent_is_an_unresolved_reference() -> None:
    card = DERIVED.replace("The base model needs 80 GB VRAM. This model needs 24 GB VRAM.", "It needs 24 GB VRAM.")
    got = _read(card, "acme/Quant")
    assert got["statements"] == []
    (residual,) = got["residuals"]
    assert residual.reason == "UNRESOLVED_REFERENCE" and set(residual.candidates) == {"artifact:0", "artifact:1"}
    (relation,) = got["relations"]
    assert relation.status == "PARTIAL" and relation.operands[0].candidates == residual.candidates


def test_a_pronoun_over_the_only_artifact_binds_supported_not_explicit() -> None:
    got = _one("# Solo\n\n## Usage\n\nIt needs 24 GB VRAM.\n", "24 GB VRAM")
    assert got.body.subject == "artifact:0"
    assert got.standing.status.value == "interpolated"
    assert "binding=sole-artifact" in got.rule.warrants


def test_a_name_the_card_never_established_is_an_unresolved_subject() -> None:
    got = _read("# Solo\n\n## Usage\n\nvLLM requires CUDA 12.\n")
    assert got["statements"] == []
    assert [r.reason for r in got["residuals"]] == ["UNRESOLVED_SUBJECT"]
    assert got["residuals"][0].source == "vLLM"


def test_the_cards_own_voice_binds_as_this_model_and_a_frame_rebinds_it() -> None:
    card = (
        "---\nbase_model: acme/Base-7B\n---\n# Quant\n\n## Original model card\n\nThis model needs 80 GB VRAM.\n"
    )
    plain = _one(card, "80 GB VRAM", "acme/Quant")
    framed = _one(card, "80 GB VRAM", "acme/Quant", framed=True)
    assert plain.body.subject == "artifact:0" and plain.scope == "this_model"
    # A section the card sets aside for the base speaks in the base's voice.
    assert framed.body.subject == "artifact:1" and framed.scope == "base"


def test_a_purpose_adjunct_names_the_subject_by_its_object() -> None:
    card = "---\nbase_model: acme/Base-7B\n---\n# Quant\n\n## Usage\n\nTo run Base-7B, you need 80 GB VRAM.\n"
    got = _one(card, "80 GB VRAM", "acme/Quant")
    assert got.body.subject == "artifact:1"


# ---------------------------------------------------------------------------------------------------
# Dimensions: polarity, modality, condition, attribution are independent
# ---------------------------------------------------------------------------------------------------


def _usage(sentences: str) -> str:
    return f"# Solo\n\n## Usage\n\n{sentences}\n"


def test_the_modal_force_is_its_own_dimension() -> None:
    assert _facts(_usage("This model requires vLLM.")) == [("requires", "vLLM", "positive", "necessary", "")]
    assert _facts(_usage("This model may require vLLM.")) == [("requires", "vLLM", "positive", "possible", "")]
    assert _facts(_usage("You should use vLLM.")) == [("runs_with", "vLLM", "positive", "recommended", "")]
    assert _facts(_usage("We recommend vLLM.")) == [("runs_with", "vLLM", "positive", "recommended", "")]
    assert _facts(_usage("This model works with vLLM.")) == [("runs_with", "vLLM", "positive", "asserted", "")]
    assert _facts(_usage("This model only works with vLLM.")) == [("requires", "vLLM", "positive", "necessary", "")]


def test_a_denial_is_a_negative_polarity_not_an_absence() -> None:
    assert _facts(_usage("This model does not require a GPU.")) == [("requires", "a GPU", "negative", "necessary", "")]
    assert _facts(_usage("This model requires no GPU.")) == [("requires", "GPU", "negative", "necessary", "")]
    assert _facts(_usage("This model does not run on Windows.")) == [("runs_with", "Windows", "negative", "asserted", "")]
    assert _facts(_usage("This model is not compatible with vLLM.")) == [("runs_with", "vLLM", "negative", "asserted", "")]


def test_a_trailing_or_leading_clause_is_the_condition() -> None:
    assert _facts(_usage("This model needs the projector only when vision is used.")) == [
        ("requires", "the projector", "positive", "necessary", "only when vision is used")
    ]
    assert _facts(_usage("If you use Apple silicon, you must install mlx.")) == [
        ("requires", "mlx", "positive", "necessary", "If you use Apple silicon")
    ]
    assert _facts(_usage("The projector must be loaded when using vision.")) == [
        ("requires", "The projector", "positive", "necessary", "when using vision")
    ]


def test_a_qualified_list_of_runtimes_is_alternatives_under_one_condition() -> None:
    card = "# Solo\n\n## Serving\n\nvLLM/SGLang only on main branches.\n"
    got = _read(card)
    assert [(s.body.value, s.body.condition) for s in got["statements"]] == [
        ("vLLM", "only on main branches"),
        ("SGLang", "only on main branches"),
    ]
    (alternative,) = got["relations"]
    assert alternative.kind == "ALTERNATIVE" and alternative.status == "READ"
    assert [o.ref for o in alternative.operands] == [s.id for s in got["statements"]]


def test_coordinated_operands_are_a_conjunction_and_an_or_is_an_alternative() -> None:
    both = _read(_usage("This model requires transformers and torch."))
    assert [r.kind for r in both["relations"]] == ["CONJUNCTION"]
    either = _read(_usage("This model runs on vLLM, SGLang, or llama.cpp."))
    assert [s.body.value for s in either["statements"]] == ["vLLM", "SGLang", "llama.cpp"]
    assert [r.kind for r in either["relations"]] == ["ALTERNATIVE"]


def test_attribution_is_the_card_itself() -> None:
    (only,) = _read(_usage("We recommend 24 GB of VRAM."))["statements"]
    assert only.body.attribution == stm.DEFAULT_ATTRIBUTION


def test_an_unknown_operand_is_preserved_verbatim() -> None:
    (only,) = _read(_usage("This model requires a frobnicator-3000 coprocessor."))["statements"]
    assert only.body.value == "a frobnicator-3000 coprocessor"
    assert operand_role(only) == "dependency"


def test_a_cue_with_no_operand_is_an_unread_literal() -> None:
    got = _read(_usage("This model requires."))
    assert got["statements"] == [] and [r.reason for r in got["residuals"]] == ["UNREAD_LITERAL"]


# ---------------------------------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------------------------------


def test_the_role_comes_from_the_construction_then_the_operand_then_the_verb() -> None:
    roles = {
        s.body.value: operand_role(s)
        for s in _read(
            _usage(
                "This model requires 24 GB VRAM and GGUF and vLLM >= 0.6.\n\n"
                "This model works with llama.cpp. You must set enable_thinking. You must install mlx."
            )
        )["statements"]
    }
    assert roles == {
        "24 GB VRAM": "hardware",
        "GGUF": "format",
        "vLLM >= 0.6": "dependency",
        "llama.cpp": "runtime",
        "enable_thinking": "configuration",
        "mlx": "dependency",
    }


def test_a_lead_in_names_the_role_of_what_follows() -> None:
    card = "# Solo\n\n## Usage\n\n- **Runtime:** vLLM >= 0.6\n- **Hardware:** 24 GB VRAM\n- **Format:** GGUF\n"
    got = {s.body.value: s for s in _read(card)["statements"]}
    # "Format:" is DISTRIBUTION's lead-in (the file the repository supplies), so it is not read here.
    assert {value: operand_role(found) for value, found in got.items()} == {
        "vLLM >= 0.6": "runtime",
        "24 GB VRAM": "hardware",
    }
    assert got["vLLM >= 0.6"].body.predicate == "runs_with" and got["24 GB VRAM"].body.predicate == "requires"


def test_a_name_that_another_function_claims_is_not_read_as_operating() -> None:
    card = "# Solo\n\n## Usage\n\n- **Parameters:** 7B\n- **License:** apache-2.0\n"
    assert _read(card)["statements"] == []


# ---------------------------------------------------------------------------------------------------
# A heading or lead-in governs the members it introduces
# ---------------------------------------------------------------------------------------------------


def test_a_heading_supplies_the_predicate_to_a_bare_list() -> None:
    card = "# Solo\n\n## Hardware requirements\n\n- 24 GB VRAM\n- Apple silicon with 32 GB unified memory\n"
    got = _read(card)["statements"]
    assert [(s.body.predicate, s.body.value, operand_role(s)) for s in got] == [
        ("requires", "24 GB VRAM", "hardware"),
        ("requires", "Apple silicon with 32 GB unified memory", "hardware"),
    ]
    assert {s.rule.id for s in got} == {"operating:heading-governed"}


def test_a_recommended_heading_makes_the_members_recommendations() -> None:
    card = "# Solo\n\n## Recommended hardware\n\n- 24 GB VRAM\n"
    (only,) = _read(card)["statements"]
    assert (only.body.predicate, only.body.modality, operand_role(only)) == ("runs_with", "recommended", "hardware")


def test_a_sentence_that_ends_in_a_colon_governs_the_list_after_it() -> None:
    card = "# Solo\n\n## Usage\n\nYou will need the following:\n\n- transformers>=4.50\n- torch\n"
    got = _read(card)
    assert [(s.body.predicate, s.body.value, operand_role(s)) for s in got["statements"]] == [
        ("requires", "transformers>=4.50", "dependency"),
        ("requires", "torch", "dependency"),
    ]
    assert got["residuals"] == []


def test_a_list_item_under_a_heading_no_predicate_names_is_an_unresolved_attachment() -> None:
    card = "# Solo\n\n## Hardware requirements\n\nNotes:\n\n- something odd\n"
    got = _read(card)
    assert got["statements"] == []
    (residual,) = got["residuals"]
    assert (residual.reason, residual.source, residual.family) == ("UNRESOLVED_ATTACHMENT", "something odd", "operating")


def test_a_settings_heading_gives_configuration_pairs_their_label() -> None:
    card = (
        "# Solo\n\n## Recommended settings\n\n- temperature: 0.6\n- top_p: 0.95\n\n"
        "| Parameter | Value |\n|---|---|\n| top-k | 20 |\n"
    )
    got = _read(card)["statements"]
    assert [(s.body.value, s.body.modality, operand_role(s)) for s in got] == [
        ("temperature: 0.6", "recommended", "configuration"),
        ("top_p: 0.95", "recommended", "configuration"),
        ("top-k: 20", "recommended", "configuration"),
    ]
    assert all(s.body.predicate == "runs_with" for s in got)


# ---------------------------------------------------------------------------------------------------
# Code fences
# ---------------------------------------------------------------------------------------------------

CODE = """# Solo

## Usage

```bash
git clone -b gpt-oss https://github.com/ggml-org/llama.cpp
pip install "transformers>=4.50" torch --upgrade
CUDA_VISIBLE_DEVICES=0 vllm serve acme/Solo --tensor-parallel-size 4 --port 8000 --enable-auto-tool-choice
python -m sglang.launch_server --tp 2
cd llama.cpp
```

```python
import os
import torch
from transformers import AutoModel
model = AutoModel.from_pretrained("acme/Solo", trust_remote_code=True)
```
"""


def test_a_code_fence_in_a_usage_context_is_read_as_commands() -> None:
    got = {
        (s.rule.id.split(":", 1)[1], s.body.value): s
        for s in _read(CODE)["statements"]
    }
    assert got[("git-branch", "gpt-oss")].body.predicate == "requires"
    assert operand_role(got[("git-branch", "gpt-oss")]) == "runtime"
    assert operand_role(got[("pip-install", "transformers>=4.50")]) == "dependency"
    assert ("pip-install", "torch") in got and ("pip-install", "--upgrade") not in got
    assert got[("launch-command", "vllm")].body.predicate == "runs_with"
    assert operand_role(got[("launch-command", "sglang")]) == "runtime"
    assert operand_role(got[("launch-flag", "--tensor-parallel-size 4")]) == "configuration"
    assert ("launch-flag", "--enable-auto-tool-choice") in got and ("launch-flag", "--tp 2") in got
    assert ("environment-assignment", "CUDA_VISIBLE_DEVICES=0") in got
    # Where the model lives and which port is not an operating condition; neither is a directory change.
    assert not any(value in {"--port 8000", "--model", "acme/Solo", "llama.cpp"} for _, value in got)
    assert ("python-import", "torch") in got and ("python-import", "transformers") in got
    assert ("python-import", "os") not in got  # the standard library is not a requirement
    assert ("python-keyword", "trust_remote_code=True") in got
    assert operand_role(got[("python-keyword", "trust_remote_code=True")]) == "configuration"


def test_commands_bind_to_the_card_voice_and_are_necessary_or_asserted() -> None:
    got = _read(CODE)["statements"]
    assert {s.body.subject for s in got} == {"artifact:0"}
    assert {s.body.modality for s in got if s.body.predicate == "requires"} == {"necessary"}
    assert {s.body.modality for s in got if s.body.predicate == "runs_with"} == {"asserted"}
    assert len({s.id for s in got}) == len(got)  # two operands of one line never share an id


def test_a_fence_outside_an_operating_context_is_not_read() -> None:
    card = "# Solo\n\n## Merge configuration\n\n```yaml\nmodels:\n  - model: acme/A\nmerge_method: slerp\n```\n"
    assert _read(card)["statements"] == []


def test_prose_and_a_code_fence_in_one_usage_section_are_both_read() -> None:
    card = "# Solo\n\n## Usage\n\nYou must use the gpt-oss branch.\n\n```bash\npip install torch\n```\n"
    assert {s.rule.id for s in _read(card)["statements"]} == {"operating:requirement-sentence", "operating:pip-install"}


# ---------------------------------------------------------------------------------------------------
# Standing, spans, determinism, the record round-trip
# ---------------------------------------------------------------------------------------------------


def test_every_statement_is_a_valid_record_with_a_source_span_of_its_operand() -> None:
    card = QUANTS + "\n## Usage\n\nThis model requires vLLM >= 0.6.\n"
    structure = read_structure(card)
    for found in _read(card, "acme/Model-GGUF")["statements"]:
        assert found.scope in stm.SCOPES and found.body.predicate in VERBS
        assert found.id.startswith("op:") and found.source_ref.startswith("u:")
        assert found.span is not None
        assert structure.text[found.span[0] : found.span[1]] == found.body.value
        assert found.body.evidence and found.standing.warrant


def test_the_reading_is_deterministic_and_context_order_does_not_change_ids() -> None:
    card = QUANTS + "\n## Usage\n\nThis model requires vLLM >= 0.6.\n"
    first = _read(card, "acme/Model-GGUF")
    second = _read(card, "acme/Model-GGUF")
    for key in first:
        assert [item.id for item in first[key]] == [item.id for item in second[key]]
    # A section and the list inside it read the same statement under one id.
    structure, readings, roster = _setup(card, "acme/Model-GGUF")
    by_context = [
        {s.id for s in read_operating(c, roster=roster, observations=structure.observations)["statements"]}
        for c in readings.contexts
    ]
    nonempty = [ids for ids in by_context if ids]
    assert len(nonempty) > len({frozenset(ids) for ids in nonempty})


def test_the_records_round_trip_through_the_canonical_form() -> None:
    card = QUANTS + "\n## Usage\n\nvLLM/SGLang only on main branches. It needs a recent runtime.\n"
    got = _read(card, "acme/Model-GGUF")
    for found in [*got["statements"], *got["relations"], *got["residuals"]]:
        assert rel.from_canonical(rel.canonical(found)) == found
    assert got["relations"] and got["residuals"] or got["statements"]


def test_a_local_context_that_announces_a_derivation_reads_no_operating_condition() -> None:
    structure, readings, roster = _setup("# Solo\n\nThis is a merged version of A and B, requires vLLM.\n")
    local = [c for c in readings.contexts if c.kind == "LOCAL_SENTENCE"]
    for context in local:
        assert not any(read_operating(context, roster=roster, observations=structure.observations).values())


def test_a_sentence_on_each_line_of_one_paragraph_is_read_separately() -> None:
    card = "# Solo\n\n## Usage\n\nThis model runs only on GPU.\nvLLM requires CUDA 12.\n"
    got = _read(card)
    assert [s.body.value for s in got["statements"]] == ["GPU"]
    assert [r.source for r in got["residuals"]] == ["vLLM"]


def test_a_preference_and_an_instruction_to_run_it_are_read() -> None:
    card = (
        "---\nbase_model: acme/Base\n---\n# Solo\n\n## Usage\n\n"
        "Download the latest llama.cpp to use them.\n\nTry to use the F32 version as it will produce the best results.\n"
    )
    assert _facts(card) == [
        ("requires", "the latest llama.cpp", "positive", "necessary", ""),
        ("runs_with", "the F32 version", "positive", "recommended", ""),
    ]


def test_a_for_clause_that_names_a_participant_is_its_subject_and_otherwise_a_condition() -> None:
    card = (
        "# Solo\n\n## Files\n\n- mmproj-F16.gguf (the vision projector)\n\n## Usage\n\n"
        "For the mmproj, try to use the F32 version.\n\nFor chat, try to use the F32 version.\n"
    )
    structure, readings, roster = _setup(card)
    projector = roster.of_kind("VARIANT")[0]
    got = {s.body.condition: s for s in _read(card)["statements"] if s.body.value == "the F32 version"}
    assert got[""].body.subject == projector.id and got[""].scope == "variant"
    assert got["For chat"].body.subject == roster.this_model.id


def test_a_relative_clause_ends_the_operand() -> None:
    card = "# Solo\n\n## Usage\n\nWe recommend our `gen` repository, which implements the popular frameworks.\n"
    assert _facts(card) == [("runs_with", "our gen repository", "positive", "recommended", "")]


def test_runtimes_that_support_the_model_only_on_a_branch_are_its_runtimes_with_that_condition() -> None:
    card = "# Solo\n\n## Usage\n\nvLLM and SGLang only support Solo on their main branches.\n"
    assert _facts(card) == [
        ("runs_with", "vLLM", "positive", "asserted", "only on their main branches"),
        ("runs_with", "SGLang", "positive", "asserted", "only on their main branches"),
    ]


def test_a_model_that_supports_a_capability_is_not_a_runtime_support() -> None:
    assert _read("# Solo\n\n## Usage\n\nThis model supports vision.\n")["statements"] == []


def test_an_absence_is_not_a_negated_requirement() -> None:
    card = "# Solo\n\n## Prompt format\n\nNo prompt format found, check original model page\n"
    assert _read(card)["statements"] == []


def test_a_benchmark_table_in_an_open_context_is_not_read_as_operating_columns() -> None:
    card = (
        "# Solo\n\n## Notes\n\n| model | backend | t/s |\n|---|---|---|\n| qwen2 3B Q4_0 | CPU | 204 |\n"
    )
    assert _read(card) == {"statements": [], "relations": [], "residuals": []}


def test_another_models_row_is_not_a_variant_of_this_repository() -> None:
    card = QUANTS.split("## Hardware")[0] + (
        "## Compatibility\n\n| Model | Runtime |\n|---|---|\n| other 3B Q4_K_M | vLLM |\n"
    )
    got = _read(card, "acme/Model-GGUF")
    assert got["statements"] == []
    assert [r.reason for r in got["residuals"]] == ["UNRESOLVED_SUBJECT"]
