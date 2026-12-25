"""Hand-written tests for the kind-recognition core: fingerprint, resemblance, import_set.

These are the real-object calls Detective captures its arguments from, and the
branch tests the converge report asks for.
"""

from __future__ import annotations

from model_atlas.certifier.rules import HFFacts
from model_atlas.kinds.fingerprint import fingerprint
from model_atlas.kinds.library import Exemplar, import_set, resemblance

_FP = frozenset({"f1", "f2", "f3", "f4"})


# ---------------------------------------------------------------------------
# fingerprint
# ---------------------------------------------------------------------------


def test_same_task_and_arch_with_different_ids_share_class_features_only():
    first = HFFacts(
        model_id="orgx/widget-7b", pipeline_tag="text-generation", model_type="llama"
    )
    second = HFFacts(
        model_id="orgy/other-13b-chat", pipeline_tag="text-generation", model_type="llama"
    )
    fp_first = fingerprint(first)
    fp_second = fingerprint(second)
    shared = fp_first & fp_second
    assert any(f.startswith("task:") for f in shared)
    assert any(f.startswith("arch:") for f in shared)
    for facts, fp in ((first, fp_first), (second, fp_second)):
        author = facts.model_id.split("/", 1)[0]
        for feature in fp:
            assert facts.model_id not in feature
            assert author not in feature


def test_gguf_safetensors_peft_adapter_model_has_its_features():
    facts = HFFacts(
        model_id="acme/tiny-probe",
        pipeline_tag="text-generation",
        model_type="qwen2",
        tags=("GGUF", "lora"),
        safetensors_present=True,
        config={"peft_type": "LORA"},
    )
    fp = fingerprint(facts)
    assert "fmt:gguf" in fp
    assert "safetensors" in fp
    assert "adapter" in fp
    assert "task:text-generation" in fp
    assert "arch:qwen2" in fp
    assert "lib:none" in fp
    assert "fmt:awq" not in fp


def test_every_format_marker_is_detected_case_insensitively():
    facts = HFFacts(
        model_id="acme/quant-set",
        tags=("exl2-4bit", "MLX-community", "onnx-export", "gptq", "AWQ"),
    )
    fp = fingerprint(facts)
    for marker in ("exl2", "mlx", "onnx", "gptq", "awq"):
        assert f"fmt:{marker}" in fp
    assert "fmt:gguf" not in fp


def test_plain_model_has_no_format_adapter_or_safetensors_feature():
    facts = HFFacts(
        model_id="acme/plain", pipeline_tag="text-generation", model_type="llama"
    )
    fp = fingerprint(facts)
    assert fp == frozenset({"task:text-generation", "arch:llama", "lib:none"})


def test_adapter_is_read_from_a_lora_or_adapter_tag_without_peft_config():
    lora_tag = HFFacts(model_id="acme/x", tags=("text-generation-lora-r8",))
    adapter_tag = HFFacts(model_id="acme/x", tags=("my-adapter",))
    assert "adapter" in fingerprint(lora_tag)
    assert "adapter" in fingerprint(adapter_tag)


def test_adapter_is_read_from_the_peft_type_key_alone():
    facts = HFFacts(model_id="acme/x", config={"peft_type": "LORA"})
    assert "adapter" in fingerprint(facts)


def test_adapter_needs_the_exact_peft_type_key():
    near_miss = HFFacts(model_id="acme/x", config={"peft_typ": "LORA"})
    empty_key = HFFacts(model_id="acme/x", config={"": None})
    assert "adapter" not in fingerprint(near_miss)
    assert "adapter" not in fingerprint(empty_key)


def test_empty_pipeline_library_and_arch_read_as_none_and_unknown():
    fp = fingerprint(HFFacts(model_id="acme/bare"))
    assert "task:none" in fp
    assert "lib:none" in fp
    assert "arch:unknown" in fp
    assert "safetensors" not in fp


def test_arch_falls_back_to_first_architecture_lowercased():
    facts = HFFacts(
        model_id="acme/x", config={"architectures": ["LlamaForCausalLM", "Other"]}
    )
    assert "arch:llamaforcausallm" in fingerprint(facts)


def test_model_type_takes_precedence_over_architectures():
    facts = HFFacts(
        model_id="acme/x",
        model_type="Mistral",
        config={"architectures": ["LlamaForCausalLM"]},
    )
    fp = fingerprint(facts)
    assert "arch:mistral" in fp
    assert "arch:llamaforcausallm" not in fp


def test_empty_architectures_list_reads_as_unknown():
    facts = HFFacts(model_id="acme/x", config={"architectures": []})
    assert "arch:unknown" in fingerprint(facts)


# ---------------------------------------------------------------------------
# resemblance
# ---------------------------------------------------------------------------


def test_resemblance_of_a_non_empty_set_with_itself_is_one():
    x = frozenset({"a", "b", "c"})
    assert resemblance(x, x) == 1.0


def test_resemblance_of_disjoint_sets_is_zero():
    assert resemblance(frozenset({"a"}), frozenset({"b"})) == 0.0


def test_resemblance_with_an_empty_set_is_zero_in_either_order():
    x = frozenset({"a", "b"})
    assert resemblance(x, frozenset()) == 0.0
    assert resemblance(frozenset(), x) == 0.0


def test_resemblance_is_graded_jaccard_on_partial_overlap():
    assert resemblance(frozenset({"a", "b"}), frozenset({"b", "c"})) == 1 / 3


# ---------------------------------------------------------------------------
# import_set
# ---------------------------------------------------------------------------


def test_identical_feature_exemplar_above_floor_is_returned():
    assert import_set(_FP, [Exemplar("solo", _FP, "RS")]) == ["RS"]


def test_exemplar_below_floor_is_excluded():
    zero_overlap = Exemplar("far", frozenset({"z"}), "RF")
    thin_overlap = Exemplar("thin", frozenset({"f1", "x", "y", "z"}), "RT")
    assert import_set(frozenset({"a", "b"}), [zero_overlap]) == []
    assert import_set(_FP, [thin_overlap]) == []


def test_empty_exemplars_give_an_empty_list():
    assert import_set(_FP, []) == []


def test_empty_fingerprint_gives_an_empty_list():
    assert import_set(frozenset(), [Exemplar("solo", _FP, "RS")]) == []


def test_top_k_cut_and_rule_root_dedup_in_ranked_order():
    # Scores against _FP: e1 1.0 (R1), e2 0.6 (R2), e3 0.5 (R2, duplicate root),
    # e4 0.4 (R4). Inserted out of rank order on purpose.
    e1 = Exemplar("e1", _FP, "R1")
    e2 = Exemplar("e2", frozenset({"f1", "f2", "f3", "x"}), "R2")
    e3 = Exemplar("e3", frozenset({"f1", "f2"}), "R2")
    e4 = Exemplar("e4", frozenset({"f1", "f2", "p"}), "R4")
    # Default k=3: top three by score are e1, e2, e3; e4 is cut by k.
    assert import_set(_FP, [e4, e2, e3, e1]) == ["R1", "R2"]
    # k=4 admits e4, and the duplicate R2 still appears once, in rank order.
    assert import_set(_FP, [e4, e2, e3, e1], k=4) == ["R1", "R2", "R4"]


def test_floor_excludes_an_exemplar_inside_k():
    e1 = Exemplar("e1", _FP, "R1")
    e2 = Exemplar("e2", frozenset({"f1", "f2", "f3", "x"}), "R2")
    e3 = Exemplar("e3", frozenset({"f1", "f2"}), "R2")
    e4 = Exemplar("e4", frozenset({"f1", "f2", "p"}), "R4")
    # e4 scores 0.4, below floor 0.45, so it is excluded although k=4 admits it.
    assert import_set(_FP, [e4, e2, e3, e1], k=4, floor=0.45) == ["R1", "R2"]


def test_equal_scores_are_ordered_by_exemplar_name_ascending():
    zeta = Exemplar("zeta", _FP, "RZ")
    alpha = Exemplar("alpha", _FP, "RA")
    assert import_set(_FP, [zeta, alpha], k=2) == ["RA", "RZ"]


def test_default_floor_admits_one_third_and_excludes_one_quarter():
    fp = frozenset({"a", "b", "c"})
    third = Exemplar("third", frozenset({"a"}), "R3")
    quarter = Exemplar("quarter", frozenset({"a", "x"}), "R4")
    assert import_set(fp, [third]) == ["R3"]
    assert import_set(fp, [quarter]) == []
