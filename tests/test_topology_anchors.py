"""Tests for the closed section table read as a standing, and the topology anchors, of model_atlas.cards.sections.

Hand-written from the topology (docs/internal/card-reader-topology.md §3) and the Story Engine's
`topology_anchors` mechanism: a known heading is EXPLICIT, an unknown one is UNRESOLVED and kept with its
enclosing context, a region inherits from its nearest explicit section, and local cue words narrow a
region that nothing else settled.
"""

from __future__ import annotations

import pytest

from model_atlas.cards.sections import (
    FRONT_MATTER_FUNCTIONS,
    FUNCTION_HEADINGS,
    FUNCTIONS,
    LEAD_IN_FUNCTIONS,
    PURPOSE_FUNCTIONS,
    SECTION_PURPOSES,
    SECTION_TABLE,
    STANDINGS,
    UNRESOLVED,
    AnchorHypothesis,
    SectionReading,
    _normalize_heading,
    read_topology_anchors,
    resolve_heading,
    section_purpose,
)
from model_atlas.cards.structure import CardStructure, read_structure


def _read(card: str, model_id: str | None = None) -> tuple[CardStructure, dict[str, AnchorHypothesis]]:
    structure = read_structure(card)
    return structure, {h.region: h for h in read_topology_anchors(structure, model_id)}


def _by_intro(hypotheses: dict[str, AnchorHypothesis], kind: str, introduction: str) -> AnchorHypothesis:
    (found,) = [h for h in hypotheses.values() if h.kind == kind and h.introduction == introduction]
    return found


def _section(hypotheses: dict[str, AnchorHypothesis], introduction: str) -> AnchorHypothesis:
    return _by_intro(hypotheses, "NATIVE_SECTION", introduction)


def _rules(hypothesis: AnchorHypothesis) -> list[str]:
    return [item.rule for item in hypothesis.evidence]


# --- the closed table read as a standing -----------------------------------------------------------


def test_a_known_heading_is_explicit_with_its_purpose() -> None:
    assert resolve_heading("## Training Procedure") == SectionReading("training procedure", "TRAINING", "EXPLICIT", "table")
    assert resolve_heading("## **License**:").purpose == "LICENSE"


def test_every_table_heading_resolves_to_its_own_purpose() -> None:
    for key, purpose in SECTION_TABLE.items():
        reading = resolve_heading(key)
        assert (reading.purpose, reading.standing) == (purpose, "EXPLICIT")


def test_a_substring_family_is_explicit_by_family() -> None:
    assert resolve_heading("## Quantization Details") == SectionReading("quantization details", "FILES", "EXPLICIT", "family")


@pytest.mark.parametrize(
    ("heading", "purpose"),
    [
        ("## About this model", "DESCRIPTION"),
        ("## Overview of the model", "DESCRIPTION"),
        ("## Model Summary", "DESCRIPTION"),
        ("## Brief overview", "DESCRIPTION"),
        ("## How to use this model", "USAGE"),
        ("## How to use", "USAGE"),
        ("## Run the model with vLLM", "USAGE"),
        ("## Usage with transformers", "USAGE"),
        ("## Usage Examples", "USAGE"),
        ("## Getting started", "USAGE"),
        ("## Model Description", "DESCRIPTION"),
        ("## Overview", "DESCRIPTION"),
        ("## About", "DESCRIPTION"),
    ],
)
def test_the_description_and_usage_families_match(heading: str, purpose: str) -> None:
    reading = resolve_heading(heading)
    assert (reading.purpose, reading.standing) == (purpose, "EXPLICIT")


def test_a_regex_family_is_named_as_one() -> None:
    assert resolve_heading("## About this model").rule == "regex-family"


@pytest.mark.parametrize("heading", ["## Some Bespoke Heading", "## FAQ", "", "##", "## [![Badge](https://x.io/b)](https://x.io)", "# Phi-4-mini-6b-merge"])
def test_an_unknown_heading_is_unresolved_never_guessed(heading: str) -> None:
    reading = resolve_heading(heading)
    assert (reading.purpose, reading.standing, reading.rule) == (UNRESOLVED, UNRESOLVED, "unresolved")


def test_about_the_models_own_name_is_description() -> None:
    reading = resolve_heading("## About Phi-4-mini", "Pinkstack/Phi-4-mini-6b-merge")
    assert (reading.purpose, reading.standing, reading.rule) == ("DESCRIPTION", "EXPLICIT", "about-model")
    assert resolve_heading("## About Phi 4 Mini 6B", "Pinkstack/Phi-4-mini-6b-merge").rule == "about-model"


def test_about_another_name_or_without_a_model_is_unresolved() -> None:
    assert resolve_heading("## About Llama", "Pinkstack/Phi-4-mini-6b-merge").purpose == UNRESOLVED
    assert resolve_heading("## About Phi-4-mini").purpose == UNRESOLVED
    assert resolve_heading("## About ph", "org/ph-model").purpose == UNRESOLVED  # under three characters


def test_section_purpose_still_calls_a_regex_family_heading_unknown() -> None:
    assert section_purpose("## About this model") == "UNKNOWN"


# --- the authored tables are well formed ----------------------------------------------------------


def test_there_are_ten_functions_and_eleven_purposes() -> None:
    assert len(FUNCTIONS) == 10
    assert len(set(FUNCTIONS)) == 10
    assert len(SECTION_PURPOSES) == 11
    assert STANDINGS == ("EXPLICIT", "SUPPORTED", "UNRESOLVED")


def test_every_purpose_has_functions_in_canonical_order() -> None:
    assert set(PURPOSE_FUNCTIONS) == SECTION_PURPOSES
    for functions in (*PURPOSE_FUNCTIONS.values(), FRONT_MATTER_FUNCTIONS, *FUNCTION_HEADINGS.values(), *LEAD_IN_FUNCTIONS.values()):
        assert functions
        assert set(functions) <= set(FUNCTIONS)
        assert list(functions) == [f for f in FUNCTIONS if f in functions]


def test_the_function_tables_are_keyed_by_normalized_headings() -> None:
    for key in (*FUNCTION_HEADINGS, *LEAD_IN_FUNCTIONS):
        assert _normalize_heading(key) == key


# --- topology anchors ------------------------------------------------------------------------------


def test_a_known_heading_anchors_its_region_as_explicit() -> None:
    _, found = _read("# T\n\n## Usage\n\ntext\n")
    usage = _section(found, "Usage")
    assert (usage.standing, usage.purpose, usage.functions) == ("EXPLICIT", "USAGE", ("CAPABILITY", "OPERATING_CONDITIONS"))
    assert usage.introduction == "Usage"
    assert _rules(usage) == ["explicit-heading"]
    assert usage.inherited_from is None


def test_an_unknown_heading_stays_unresolved_with_its_enclosing_context() -> None:
    _, found = _read("# Title\n\n## Some Bespoke Heading\n\ntext\n")
    bespoke = _section(found, "Some Bespoke Heading")
    assert (bespoke.standing, bespoke.purpose, bespoke.functions) == (UNRESOLVED, UNRESOLVED, FUNCTIONS)
    assert bespoke.introduction == "Some Bespoke Heading"
    assert bespoke.enclosing == ("section:0",)
    assert _rules(bespoke) == ["unresolved-introduction"]
    assert bespoke.inherited_from is None


def test_a_limitations_section_anchors_a_limitations_region() -> None:
    _, found = _read("# T\n\n## Limitations\n\n- The model occasionally produces distorted hands\n- Cannot render legible text\n")
    section = _section(found, "Limitations")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (section.standing, section.purpose, section.functions) == ("EXPLICIT", "LIMITATIONS", ("LIMITATIONS",))
    assert (items.standing, items.functions) == ("EXPLICIT", ("LIMITATIONS",))


def test_out_of_scope_use_is_both_intended_use_and_limitations() -> None:
    _, found = _read("# T\n\n## Out-of-Scope Use\n\ntext\n")
    hypothesis = _section(found, "Out-of-Scope Use")
    assert (hypothesis.purpose, hypothesis.functions) == ("LIMITATIONS", ("INTENDED_USE", "LIMITATIONS"))
    assert _rules(hypothesis) == ["explicit-function-heading"]


def test_a_function_heading_outside_the_purposes_is_explicit_with_no_purpose() -> None:
    _, found = _read("# T\n\n## Merge Details\n\ntext\n")
    hypothesis = _section(found, "Merge Details")
    assert (hypothesis.standing, hypothesis.purpose, hypothesis.functions) == ("EXPLICIT", UNRESOLVED, ("DERIVATION",))


def test_the_front_matter_is_explicit_by_structure() -> None:
    _, found = _read("---\nbase_model: x\n---\n# T\n")
    front = found["front-matter"]
    assert (front.standing, front.functions) == ("EXPLICIT", FRONT_MATTER_FUNCTIONS)
    assert _rules(front) == ["front-matter"]


def test_an_unresolved_section_inherits_from_its_nearest_explicit_section() -> None:
    card = "# T\n\n## Uses\n\n### Direct Context\n\n#### Deeper\n\n- Chat\n"
    _, found = _read(card)
    context = _section(found, "Direct Context")
    assert (context.standing, context.functions, context.inherited_from) == ("SUPPORTED", ("INTENDED_USE",), "section:1")
    deeper = _section(found, "Deeper")
    assert (deeper.standing, deeper.purpose, deeper.inherited_from) == ("SUPPORTED", "INTENDED_USE", "section:1")
    assert _rules(deeper) == ["unresolved-introduction", "inherited-context"]
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert items.inherited_from == "section:1"
    assert items.enclosing == ("section:0", "section:1", "section:2", "section:3")


def test_an_explicit_child_does_not_inherit_and_the_nearest_explicit_parent_wins() -> None:
    card = "# T\n\n## Training\n\n### Evaluation\n\n#### Odd\n\ntext\n"
    _, found = _read(card)
    child = _section(found, "Evaluation")
    assert (child.purpose, child.inherited_from) == ("EVALUATION", None)
    odd = _section(found, "Odd")
    assert (odd.purpose, odd.inherited_from) == ("EVALUATION", "section:2")


def test_nothing_is_inherited_from_an_unresolved_section() -> None:
    _, found = _read("# Title\n\n## Odd\n\n### Odder\n\ntext\n")
    assert _section(found, "Odder").standing == UNRESOLVED


def test_a_list_introduced_by_a_known_colon_line_is_explicit_under_an_unresolved_section() -> None:
    _, found = _read("# T\n\n## Odd\n\nRequirements:\n- one\n- two\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.purpose) == ("EXPLICIT", "USAGE")
    assert items.introduction == "Requirements:"


def test_two_cooperating_items_narrow_an_unresolved_list() -> None:
    _, found = _read("# T\n\n## Weird\n\n- requires vllm from the main branch\n- needs 24GB of VRAM\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == ("SUPPORTED", ("OPERATING_CONDITIONS",))
    assert _rules(items)[-1] == "cooperating-member-scope"
    assert items.inherited_from is None


def test_one_cueing_item_among_two_does_not_narrow() -> None:
    _, found = _read("# T\n\n## Weird\n\n- requires vllm\n- hello there\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == (UNRESOLVED, FUNCTIONS)


def test_a_single_item_list_narrows_on_its_one_cue() -> None:
    _, found = _read("# T\n\n## Weird\n\n- requires vllm\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == ("SUPPORTED", ("OPERATING_CONDITIONS",))


def test_cues_for_two_functions_do_not_narrow() -> None:
    _, found = _read("# T\n\n## Weird\n\n- requires vllm\n- trained on web data\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == (UNRESOLVED, FUNCTIONS)
    assert [(e.functions, e.relation) for e in items.evidence if e.rule == "member-context"] == [
        (("TRAINING",), "compatible-candidate"),
        (("OPERATING_CONDITIONS",), "compatible-candidate"),
    ]


def test_a_cue_never_narrows_an_explicit_region_but_is_kept_as_disagreement() -> None:
    _, found = _read("# T\n\n## Limitations\n\n- requires vllm\n- needs 24GB of VRAM\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == ("EXPLICIT", ("LIMITATIONS",))
    cue = [e for e in items.evidence if e.rule == "member-context"]
    assert [(e.functions, e.relation) for e in cue] == [(("OPERATING_CONDITIONS",), "disagreement")]
    assert len(cue[0].anchors) == 2


def test_a_cue_inside_a_broad_hypothesis_agrees_or_is_compatible_or_outside() -> None:
    _, found = _read("# T\n\n## Usage\n\n- supports vision\n- trained on web data\n")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    relations = {e.functions: e.relation for e in items.evidence if e.rule == "member-context"}
    assert relations == {("CAPABILITY",): "compatible-candidate", ("TRAINING",): "outside-candidate"}


def test_a_supported_region_narrows_to_its_one_cued_function_when_a_candidate() -> None:
    card = "# T\n\n## Usage\n\n### Odd\n\n- supports vision\n- supports audio\n"
    _, found = _read(card)
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions, items.purpose) == ("SUPPORTED", ("CAPABILITY",), "USAGE")
    assert items.inherited_from == "section:1"


def test_a_cued_function_outside_the_inherited_candidates_does_not_narrow() -> None:
    card = "# T\n\n## Evaluation\n\n### Odd\n\n- requires vllm\n- needs a GPU\n"
    _, found = _read(card)
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (items.standing, items.functions) == ("SUPPORTED", ("REPORTED_BEHAVIOR",))


def test_lists_in_a_run_take_the_runs_hypothesis() -> None:
    card = "# T\n\n## Weird\n\n- requires vllm\n- needs 24GB of VRAM\n\n* needs CUDA\n"
    structure, found = _read(card)
    run = next(h for h in found.values() if h.kind == "LIST_RUN")
    lists = [h for h in found.values() if h.kind == "LIST"]
    assert len(lists) == 2
    assert (run.standing, run.functions) == ("SUPPORTED", ("OPERATING_CONDITIONS",))
    for item in lists:
        assert (item.standing, item.functions, item.inherited_from) == (run.standing, run.functions, run.region)
    assert {region.kind for region in structure.regions} >= {"LIST_RUN", "LIST"}


def test_a_lead_in_item_with_a_known_lead_in_is_explicit() -> None:
    _, found = _read("# T\n\n## Model Details\n\n- **Developed by:** itsbohara\n- **License:** apache-2.0\n")
    developed = _by_intro(found, "ITEM_INTRODUCTION", "Developed by:")
    assert (developed.standing, developed.functions, developed.purpose) == ("EXPLICIT", ("PROVENANCE",), UNRESOLVED)
    assert _rules(developed) == ["explicit-lead-in"]
    licence = _by_intro(found, "ITEM_INTRODUCTION", "License:")
    assert (licence.functions, licence.purpose) == (("DISTRIBUTION",), "LICENSE")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert items.functions == FUNCTIONS and items.standing == "EXPLICIT"


def test_a_lead_in_item_with_an_unknown_lead_in_takes_its_lists_hypothesis() -> None:
    _, found = _read("# T\n\n## Usage\n\n- **Note:** supports vision\n- plain\n")
    note = _by_intro(found, "ITEM_INTRODUCTION", "Note:")
    (items,) = [h for h in found.values() if h.kind == "LIST"]
    assert (note.standing, note.functions, note.inherited_from) == ("EXPLICIT", items.functions, items.region)
    assert _rules(note)[-2:] == ["item-introduction", "member-context"]


def test_an_unknown_lead_in_item_under_an_unresolved_list_narrows_on_its_own_cue() -> None:
    _, found = _read("# T\n\n## Weird\n\n- **Note:** requires vllm\n- plain\n")
    note = _by_intro(found, "ITEM_INTRODUCTION", "Note:")
    assert (note.standing, note.functions) == ("SUPPORTED", ("OPERATING_CONDITIONS",))
    assert "item-introduction" in _rules(note)


def test_a_table_reads_its_header_and_first_column_cues() -> None:
    card = "# T\n\n## Weird\n\n| Benchmark | Score |\n|---|---|\n| MMLU | 80 |\n"
    structure, found = _read(card)
    (table,) = [h for h in found.values() if h.kind == "TABLE"]
    assert (table.standing, table.functions) == ("SUPPORTED", ("REPORTED_BEHAVIOR",))
    anchors = [a for e in table.evidence if e.rule == "cooperating-member-scope" for a in e.anchors]
    texts = [structure.observations[a.block].text[a.span[0] : a.span[1]] for a in anchors]
    assert texts == ["Benchmark", "Score", "MMLU"]


def test_a_code_fence_cues_its_own_text_and_is_explicit_under_usage() -> None:
    _, found = _read("# T\n\n## Weird\n\n```bash\npip install transformers\n```\n")
    (code,) = [h for h in found.values() if h.kind == "CODE"]
    assert (code.standing, code.functions) == ("SUPPORTED", ("OPERATING_CONDITIONS",))
    _, found = _read("# T\n\n## Usage\n\n```bash\npip install transformers\n```\n")
    (code,) = [h for h in found.values() if h.kind == "CODE"]
    assert (code.standing, code.purpose) == ("EXPLICIT", "USAGE")


def test_a_styled_section_is_read_like_a_heading() -> None:
    _, found = _read("# T\n\n**Limitations**\n\ntext\n")
    (styled,) = [h for h in found.values() if h.kind == "STYLED_SECTION"]
    assert (styled.standing, styled.functions) == ("EXPLICIT", ("LIMITATIONS",))


def test_every_region_has_a_hypothesis_in_region_order_and_the_reading_is_deterministic() -> None:
    card = (
        "---\nbase_model: x\n---\n# T\n\n## Model Details\n\n- **Developed by:** a\n\n## Odd\n\n- requires vllm\n\n"
        "## Benchmarks\n\n| a | b |\n|---|---|\n| c | d |\n\n```\ncode\n```\n"
    )
    structure = read_structure(card)
    first = read_topology_anchors(structure)
    assert [h.region for h in first] == [r.id for r in structure.regions]
    assert [h.kind for h in first] == [r.kind for r in structure.regions]
    assert first == read_topology_anchors(read_structure(card))


def test_every_hypothesis_is_well_formed() -> None:
    card = (
        "---\nbase_model: x\n---\n# T\n\n## Model Details\n\n- **Developed by:** a\n- b\n\n## Odd\n\n### Odder\n\n"
        "- requires vllm\n- needs a gpu\n\n## Uses\n\n- chat\n\n* other\n\n**Bold intro**\n\n1. one\n\n"
        "| a | b |\n|---|---|\n| c | d |\n"
    )
    structure = read_structure(card)
    for h in read_topology_anchors(structure):
        assert h.standing in STANDINGS
        assert h.functions and list(h.functions) == [f for f in FUNCTIONS if f in h.functions]
        assert h.purpose == UNRESOLVED or h.purpose in SECTION_PURPOSES
        assert h.evidence
        if h.standing == UNRESOLVED:
            assert h.functions == FUNCTIONS
        if h.standing == "SUPPORTED":
            assert h.inherited_from is not None or "cooperating-member-scope" in _rules(h)
        for item in h.evidence:
            for anchor in item.anchors:
                assert 0 <= anchor.span[0] <= anchor.span[1] <= len(structure.observations[anchor.block].text)


def test_a_card_with_no_regions_gives_no_hypotheses_and_any_text_is_total() -> None:
    assert read_topology_anchors(read_structure("")) == ()
    assert len(read_topology_anchors(read_structure("just text, no headings\n"))) == 0
    assert read_topology_anchors(read_structure("\ufeff## \n- \n|\n")) is not None


def test_about_the_model_in_a_card_uses_the_model_id() -> None:
    _, found = _read("# T\n\n## About Phi-4-mini\n\ntext\n", "Pinkstack/Phi-4-mini-6b-merge")
    about = _section(found, "About Phi-4-mini")
    assert (about.purpose, about.standing) == ("DESCRIPTION", "EXPLICIT")
    _, found = _read("# T\n\n## About Phi-4-mini\n\ntext\n")
    assert _section(found, "About Phi-4-mini").standing == UNRESOLVED
