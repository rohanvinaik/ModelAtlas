"""Unit tests for the frozen HuggingFace observation types (`model_atlas.acquisition.observation`).

Pure types: each test builds an Observation directly, with no network, no database and no huggingface_hub. The exact
round trip, the null-versus-zero rule, the window labels and the unreachable-artifact rule are pinned here.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from model_atlas.acquisition import observation
from model_atlas.acquisition.observation import (
    Artifact,
    ArtifactBlock,
    CallParams,
    MetadataBlock,
    Metric,
    Observation,
    Probe,
    Reachability,
    ReachabilityBlock,
    Window,
    from_jsonl,
    to_jsonl,
)

SHA = "0123456789abcdef0123456789abcdef01234567"
CAPTURED = datetime(2026, 12, 28, 9, 30, 15, 123456, tzinfo=timezone.utc)

# The field names audit-04 §C.5 lists, as they appear in the line.
AUDIT_TOP_KEYS = {
    "schema",
    "model_id",
    "source",
    "captured_at",
    "huggingface_hub_version",
    "endpoint",
    "sha",
    "call_params",
    "metadata",
    "reachability",
    "artifacts",
}
AUDIT_CALL_PARAM_KEYS = {"expand", "files_metadata", "securityStatus"}
AUDIT_METADATA_KEYS = {
    "id",
    "author",
    "sha",
    "created_at",
    "last_modified",
    "private",
    "disabled",
    "gated",
    "downloads",
    "downloads_all_time",
    "likes",
    "trending_score",
    "library_name",
    "pipeline_tag",
    "tags",
    "safetensors",
    "spaces",
    "usedStorage",
    "gguf",
    "transformers_info",
    "mask_token",
    "inference",
    "inference_provider_mapping",
    "baseModels",
    "childrenModelCount",
    "eval_results",
    "model_index",
    "card_data",
    "config",
    "siblings",
    "security_repo_status",
}
AUDIT_REACHABILITY_KEYS = {"gated", "private", "disabled", "metadata", "config_json", "readme_md", "others"}
AUDIT_ARTIFACT_KEYS = {"config_json", "readme_md", "others"}


def _observation() -> Observation:
    """A fully populated observation: every block, every window, and a README that was unreachable."""
    return Observation(
        model_id="acme/Tiny-7B-Instruct",
        captured_at=CAPTURED,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=SHA,
        call_params=CallParams(
            expand=("downloadsAllTime", "trendingScore", "baseModels"),
            files_metadata=True,
            securityStatus=False,
        ),
        metadata=MetadataBlock(
            id="acme/Tiny-7B-Instruct",
            author="acme",
            sha=SHA,
            created_at=datetime(2025, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
            last_modified=datetime(2026, 11, 30, 12, 0, 0, 500000, tzinfo=timezone.utc),
            private=False,
            disabled=False,
            gated="auto",
            downloads=Metric(value=1234, window=Window.ROLLING_30D),
            downloads_all_time=Metric(value=98765, window=Window.CUMULATIVE),
            likes=Metric(value=42, window=Window.CUMULATIVE),
            trending_score=Metric(value=3.5, window=Window.HF_COMPUTED),
            library_name="transformers",
            pipeline_tag="text-generation",
            tags=("license:apache-2.0", "base_model:org/base", "en"),
            safetensors={"parameters": {"BF16": 7000000000}, "total": 7000000000},
            spaces=["org/space-a"],
            usedStorage=14000000000,
            gguf=None,
            transformers_info={"auto_model": "AutoModelForCausalLM", "processor": None},
            mask_token=None,
            inference="warm",
            inference_provider_mapping={},
            baseModels={"relation": "finetune", "models": [{"_id": "x", "id": "org/base"}]},
            childrenModelCount={"adapter": 0, "merge": 0, "quantized": 1, "drafter": 0, "finetune": 0},
            eval_results=[{"dataset_id": "d", "task_id": "t", "value": 0.5}],
            model_index=None,
            card_data={"license": "apache-2.0", "tags": ["x"]},
            config={"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
            siblings=[{"rfilename": "config.json", "size": 700, "blob_id": None, "lfs": None}],
            security_repo_status=None,
        ),
        reachability=ReachabilityBlock(
            gated="auto",
            private=False,
            disabled=False,
            metadata=Probe(state=Reachability.PRESENT, error_class=None),
            config_json=Probe(state=Reachability.PRESENT, error_class=None),
            readme_md=Probe(state=Reachability.UNREACHABLE, error_class="GatedRepoError"),
            others={"generation_config.json": Probe(state=Reachability.PRESENT, error_class=None)},
        ),
        artifacts=ArtifactBlock(
            config_json=Artifact(filename="config.json", revision=SHA, text='{"model_type": "llama"}\n'),
            readme_md=Artifact(filename="README.md", revision=SHA, text=None),
            others={"generation_config.json": Artifact(filename="generation_config.json", revision=SHA, text="{}")},
        ),
    )


def test_round_trip_is_exact() -> None:
    obs = _observation()
    line = to_jsonl(obs)
    assert from_jsonl(line) == obs
    assert to_jsonl(from_jsonl(line)) == line


def test_the_line_is_one_json_object_with_sorted_keys() -> None:
    line = to_jsonl(_observation())
    assert "\n" not in line
    payload = json.loads(line)
    assert list(payload) == sorted(payload)
    assert list(payload["metadata"]) == sorted(payload["metadata"])


def test_record_level_provenance_is_written() -> None:
    payload = json.loads(to_jsonl(_observation()))
    assert payload["schema"] == "model-atlas.hf-observation/1"
    assert payload["source"] == "huggingface"
    assert payload["model_id"] == "acme/Tiny-7B-Instruct"
    assert payload["captured_at"] == "2026-12-28T09:30:15.123456+00:00"
    assert payload["huggingface_hub_version"] == "1.4.1"
    assert payload["endpoint"] == "https://huggingface.co"
    assert payload["sha"] == SHA
    assert payload["call_params"] == {
        "expand": ["downloadsAllTime", "trendingScore", "baseModels"],
        "files_metadata": True,
        "securityStatus": False,
    }


def test_field_names_are_the_audit_contract_names() -> None:
    payload = json.loads(to_jsonl(_observation()))
    assert set(payload) == AUDIT_TOP_KEYS
    assert set(payload["call_params"]) == AUDIT_CALL_PARAM_KEYS
    assert set(payload["metadata"]) == AUDIT_METADATA_KEYS
    assert set(payload["reachability"]) == AUDIT_REACHABILITY_KEYS
    assert set(payload["artifacts"]) == AUDIT_ARTIFACT_KEYS


def test_a_missing_metric_round_trips_as_none_and_a_true_zero_as_zero() -> None:
    base = _observation()
    metadata = dataclasses.replace(
        base.metadata,
        downloads=Metric(value=None, window=Window.ROLLING_30D),
        likes=Metric(value=0, window=Window.CUMULATIVE),
    )
    obs = dataclasses.replace(base, metadata=metadata)
    line = to_jsonl(obs)
    back = from_jsonl(line)
    assert back.metadata.downloads.value is None
    assert back.metadata.likes.value == 0
    assert back.metadata.likes.value is not None
    assert back == obs
    payload = json.loads(line)
    assert payload["metadata"]["downloads"] == {"value": None, "window": "rolling-30d"}
    assert payload["metadata"]["likes"] == {"value": 0, "window": "cumulative"}
    assert Metric(value=None, window=Window.CUMULATIVE) != Metric(value=0, window=Window.CUMULATIVE)


def test_window_labels_survive_the_round_trip() -> None:
    obs = _observation()
    back = from_jsonl(to_jsonl(obs))
    assert back.metadata.downloads.window is Window.ROLLING_30D
    assert back.metadata.downloads_all_time.window is Window.CUMULATIVE
    assert back.metadata.likes.window is Window.CUMULATIVE
    assert back.metadata.trending_score.window is Window.HF_COMPUTED
    assert [window.value for window in Window] == ["rolling-30d", "cumulative", "hf-computed"]
    payload = json.loads(to_jsonl(obs))["metadata"]
    assert payload["downloads"]["window"] == "rolling-30d"
    assert payload["downloads_all_time"]["window"] == "cumulative"
    assert payload["likes"]["window"] == "cumulative"
    assert payload["trending_score"]["window"] == "hf-computed"


@pytest.mark.parametrize(
    ("state", "label"),
    [
        (Reachability.PRESENT, "present"),
        (Reachability.ABSENT, "absent"),
        (Reachability.UNREACHABLE, "unreachable"),
        (Reachability.REPO_MISSING, "repo-missing"),
    ],
)
def test_each_reachability_state_round_trips_under_its_label(state: Reachability, label: str) -> None:
    base = _observation()
    probe = Probe(state=state, error_class=None if state is Reachability.PRESENT else "RepositoryNotFoundError")
    obs = dataclasses.replace(base, reachability=dataclasses.replace(base.reachability, config_json=probe))
    line = to_jsonl(obs)
    assert json.loads(line)["reachability"]["config_json"]["state"] == label
    assert from_jsonl(line).reachability.config_json == probe


def test_an_unreachable_artifact_is_representable_and_is_not_empty_text() -> None:
    base = _observation()
    obs = dataclasses.replace(
        base,
        reachability=dataclasses.replace(
            base.reachability,
            readme_md=Probe(state=Reachability.UNREACHABLE, error_class="GatedRepoError"),
        ),
        artifacts=dataclasses.replace(
            base.artifacts,
            readme_md=Artifact(filename="README.md", revision=SHA, text=None),
        ),
    )
    back = from_jsonl(to_jsonl(obs))
    assert back.artifacts.readme_md.text is None
    assert back.artifacts.readme_md.text != ""
    assert back.artifacts.readme_md.filename == "README.md"
    assert back.artifacts.readme_md.revision == SHA
    assert back.reachability.readme_md == Probe(state=Reachability.UNREACHABLE, error_class="GatedRepoError")
    assert back == obs


def test_a_present_empty_file_is_empty_text_not_absent() -> None:
    base = _observation()
    obs = dataclasses.replace(
        base,
        artifacts=dataclasses.replace(
            base.artifacts,
            readme_md=Artifact(filename="README.md", revision=SHA, text=""),
        ),
    )
    back = from_jsonl(to_jsonl(obs))
    assert back.artifacts.readme_md.text == ""
    assert back.artifacts.readme_md.text is not None


def test_expand_none_and_an_empty_expand_list_round_trip_distinctly() -> None:
    base = _observation()
    no_expand = dataclasses.replace(base, call_params=dataclasses.replace(base.call_params, expand=None))
    empty_expand = dataclasses.replace(base, call_params=dataclasses.replace(base.call_params, expand=()))
    assert json.loads(to_jsonl(no_expand))["call_params"]["expand"] is None
    assert json.loads(to_jsonl(empty_expand))["call_params"]["expand"] == []
    assert from_jsonl(to_jsonl(no_expand)).call_params.expand is None
    assert from_jsonl(to_jsonl(empty_expand)).call_params.expand == ()
    assert from_jsonl(to_jsonl(empty_expand)) == empty_expand


def test_captured_at_round_trips_with_its_utc_offset() -> None:
    back = from_jsonl(to_jsonl(_observation()))
    assert back.captured_at == CAPTURED
    assert back.captured_at.utcoffset() == timedelta(0)


def test_absent_optional_values_round_trip_as_null() -> None:
    base = _observation()
    metadata = dataclasses.replace(
        base.metadata,
        author=None,
        sha=None,
        created_at=None,
        last_modified=None,
        tags=None,
        safetensors=None,
        usedStorage=None,
    )
    obs = dataclasses.replace(base, metadata=metadata)
    back = from_jsonl(to_jsonl(obs))
    assert back.metadata.created_at is None
    assert back.metadata.last_modified is None
    assert back.metadata.tags is None
    assert back.metadata.safetensors is None
    assert back == obs


def test_empty_others_round_trip() -> None:
    base = _observation()
    obs = dataclasses.replace(
        base,
        reachability=dataclasses.replace(base.reachability, others={}),
        artifacts=dataclasses.replace(base.artifacts, others={}),
    )
    assert from_jsonl(to_jsonl(obs)) == obs


def test_the_records_are_frozen() -> None:
    obs = _observation()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obs, "model_id", "other/model")


def test_an_unknown_reachability_state_is_rejected() -> None:
    payload = json.loads(to_jsonl(_observation()))
    payload["reachability"]["config_json"]["state"] = "maybe"
    with pytest.raises(ValueError):
        from_jsonl(json.dumps(payload))


def test_a_line_of_another_schema_is_rejected() -> None:
    payload = json.loads(to_jsonl(_observation()))
    payload["schema"] = "model-atlas.hf-observation/2"
    with pytest.raises(ValueError, match="hf-observation/2"):
        from_jsonl(json.dumps(payload))


def test_a_line_without_a_schema_is_rejected() -> None:
    payload = json.loads(to_jsonl(_observation()))
    del payload["schema"]
    with pytest.raises(ValueError, match="schema"):
        from_jsonl(json.dumps(payload))


@pytest.mark.parametrize("line", ["[]", "null", '"model-atlas.hf-observation/1"'])
def test_a_line_that_is_not_an_object_is_rejected(line: str) -> None:
    with pytest.raises(ValueError):
        from_jsonl(line)


def test_observation_module_imports_no_fetch_or_db_code() -> None:
    tree = ast.parse(Path(observation.__file__).read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    forbidden = {"huggingface_hub", "sources", "db", "db_queries", "reconciler"}
    for name in names:
        assert not set(name.lstrip(".").split(".")) & forbidden, name
