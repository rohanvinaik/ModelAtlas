"""Unit tests for the frozen HuggingFace observation types (`model_atlas.acquisition.observation`).

Pure types: each test builds an Observation directly, with no network, no database and no huggingface_hub. The exact
round trip over the dicts, a repo-missing record with sha None, the null-versus-zero rule, the window labels, the
unreachable-artifact rule and the present-empty-versus-absent rule are pinned here.
"""

from __future__ import annotations

import ast
import dataclasses
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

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

# The verbatim field names audit-04 §C.5 lists for the metadata block, as they appear in `fields`.
AUDIT_FIELDS = {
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
# The window-labelled counts the metadata block carries, by name.
AUDIT_METRICS = {"downloads", "downloads_all_time", "likes", "trending_score"}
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
AUDIT_REACHABILITY_KEYS = {"gated", "private", "disabled", "metadata", "artifacts"}


def _fields() -> dict[str, Any]:
    """A JSON-native model_info: every audit-04 §C.5 name, and one key this module does not name, as HuggingFace returns."""
    return {
        "id": "acme/Tiny-7B-Instruct",
        "author": "acme",
        "sha": SHA,
        "created_at": "2025-01-02T03:04:05+00:00",
        "last_modified": "2026-11-30T12:00:00.500000+00:00",
        "private": False,
        "disabled": False,
        "gated": "auto",
        "downloads": 1234,
        "downloads_all_time": 98765,
        "likes": 42,
        "trending_score": 3.5,
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "tags": ["license:apache-2.0", "base_model:org/base", "en"],
        "safetensors": {"parameters": {"BF16": 7000000000}, "total": 7000000000},
        "spaces": ["org/space-a"],
        "usedStorage": 14000000000,
        "gguf": None,
        "transformers_info": {"auto_model": "AutoModelForCausalLM", "processor": None},
        "mask_token": None,
        "inference": "warm",
        "inference_provider_mapping": {},
        "baseModels": {"relation": "finetune", "models": [{"_id": "x", "id": "org/base"}]},
        "childrenModelCount": {"adapter": 0, "merge": 0, "quantized": 1, "drafter": 0, "finetune": 0},
        "eval_results": [{"dataset_id": "d", "task_id": "t", "value": 0.5}],
        "model_index": None,
        "card_data": {"license": "apache-2.0", "tags": ["x"]},
        "config": {"architectures": ["LlamaForCausalLM"], "model_type": "llama"},
        "siblings": [{"rfilename": "config.json", "size": 700, "blob_id": None, "lfs": None}],
        "security_repo_status": None,
        "hashAlgorithm": "sha256",
    }


def _observation() -> Observation:
    """A fully populated observation: every block, a companion file, a window on each metric, and a README that was
    unreachable (a probe, and no file)."""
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
            fields=_fields(),
            metrics={
                "downloads": Metric(value=1234, window=Window.ROLLING_30D),
                "downloads_all_time": Metric(value=98765, window=Window.CUMULATIVE),
                "likes": Metric(value=42, window=Window.CUMULATIVE),
                "trending_score": Metric(value=3.5, window=Window.HF_COMPUTED),
            },
        ),
        reachability=ReachabilityBlock(
            gated="auto",
            private=False,
            disabled=False,
            metadata=Probe(state=Reachability.PRESENT, error_class=None),
            artifacts={
                "config.json": Probe(state=Reachability.PRESENT, error_class=None),
                "README.md": Probe(state=Reachability.UNREACHABLE, error_class="GatedRepoError"),
                "generation_config.json": Probe(state=Reachability.PRESENT, error_class=None),
            },
        ),
        artifacts=ArtifactBlock(
            files={
                "config.json": Artifact(filename="config.json", revision=SHA, text='{"model_type": "llama"}\n'),
                "generation_config.json": Artifact(filename="generation_config.json", revision=SHA, text="{}"),
            },
        ),
    )


def _repo_missing() -> Observation:
    """A repo-missing record: the metadata call found no repository, so no revision exists and sha is None."""
    return Observation(
        model_id="acme/Gone-7B",
        captured_at=CAPTURED,
        huggingface_hub_version="1.4.1",
        endpoint="https://huggingface.co",
        sha=None,
        call_params=CallParams(expand=None, files_metadata=False, securityStatus=False),
        metadata=MetadataBlock(fields={}, metrics={}),
        reachability=ReachabilityBlock(
            gated=None,
            private=None,
            disabled=None,
            metadata=Probe(state=Reachability.REPO_MISSING, error_class="RepositoryNotFoundError"),
            artifacts={},
        ),
        artifacts=ArtifactBlock(files={}),
    )


def test_round_trip_is_exact() -> None:
    obs = _observation()
    line = to_jsonl(obs)
    assert from_jsonl(line) == obs
    assert to_jsonl(from_jsonl(line)) == line


def test_a_repo_missing_record_round_trips_with_sha_null() -> None:
    obs = _repo_missing()
    line = to_jsonl(obs)
    payload = json.loads(line)
    assert payload["sha"] is None
    assert payload["metadata"] == {"fields": {}, "metrics": {}}
    assert payload["reachability"]["metadata"] == {"state": "repo-missing", "error_class": "RepositoryNotFoundError"}
    back = from_jsonl(line)
    assert back.sha is None
    assert back == obs
    assert to_jsonl(back) == line


def test_the_line_is_one_json_object_with_sorted_keys() -> None:
    line = to_jsonl(_observation())
    assert "\n" not in line
    payload = json.loads(line)
    assert list(payload) == sorted(payload)
    assert list(payload["metadata"]) == sorted(payload["metadata"])
    assert list(payload["metadata"]["fields"]) == sorted(payload["metadata"]["fields"])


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
    assert set(payload["metadata"]) == {"fields", "metrics"}
    assert set(payload["metadata"]["metrics"]) == AUDIT_METRICS
    assert set(payload["reachability"]) == AUDIT_REACHABILITY_KEYS
    assert set(payload["artifacts"]) == {"files"}


def test_the_verbatim_fields_keep_their_audit_names_and_every_key_hf_returned() -> None:
    obs = _observation()
    back = from_jsonl(to_jsonl(obs))
    assert AUDIT_FIELDS <= set(back.metadata.fields)
    # A key HuggingFace returned that this module does not name is kept, not dropped.
    assert back.metadata.fields["hashAlgorithm"] == "sha256"
    assert back.metadata.fields == obs.metadata.fields


def test_a_field_hf_did_not_return_is_absent_and_a_null_is_kept_as_null() -> None:
    base = _observation()
    fields = {name: value for name, value in base.metadata.fields.items() if name != "pipeline_tag"}
    obs = dataclasses.replace(base, metadata=dataclasses.replace(base.metadata, fields=fields))
    back = from_jsonl(to_jsonl(obs))
    assert "pipeline_tag" not in back.metadata.fields
    assert "gguf" in back.metadata.fields
    assert back.metadata.fields["gguf"] is None
    assert back == obs


def test_a_missing_metric_round_trips_as_none_and_a_true_zero_as_zero() -> None:
    base = _observation()
    metrics = {
        **base.metadata.metrics,
        "downloads": Metric(value=None, window=Window.ROLLING_30D),
        "likes": Metric(value=0, window=Window.CUMULATIVE),
    }
    obs = dataclasses.replace(base, metadata=dataclasses.replace(base.metadata, metrics=metrics))
    line = to_jsonl(obs)
    back = from_jsonl(line)
    assert back.metadata.metrics["downloads"].value is None
    assert back.metadata.metrics["likes"].value == 0
    assert back.metadata.metrics["likes"].value is not None
    assert back == obs
    payload = json.loads(line)
    assert payload["metadata"]["metrics"]["downloads"] == {"value": None, "window": "rolling-30d"}
    assert payload["metadata"]["metrics"]["likes"] == {"value": 0, "window": "cumulative"}
    assert Metric(value=None, window=Window.CUMULATIVE) != Metric(value=0, window=Window.CUMULATIVE)


def test_window_labels_survive_the_round_trip() -> None:
    obs = _observation()
    back = from_jsonl(to_jsonl(obs))
    assert back.metadata.metrics["downloads"].window is Window.ROLLING_30D
    assert back.metadata.metrics["downloads_all_time"].window is Window.CUMULATIVE
    assert back.metadata.metrics["likes"].window is Window.CUMULATIVE
    assert back.metadata.metrics["trending_score"].window is Window.HF_COMPUTED
    assert [window.value for window in Window] == ["rolling-30d", "cumulative", "hf-computed"]
    metrics = json.loads(to_jsonl(obs))["metadata"]["metrics"]
    assert metrics["downloads"]["window"] == "rolling-30d"
    assert metrics["downloads_all_time"]["window"] == "cumulative"
    assert metrics["likes"]["window"] == "cumulative"
    assert metrics["trending_score"]["window"] == "hf-computed"


def test_a_score_round_trips_as_a_float_and_a_count_as_an_int() -> None:
    back = from_jsonl(to_jsonl(_observation()))
    score = back.metadata.metrics["trending_score"].value
    count = back.metadata.metrics["downloads"].value
    assert score == 3.5
    assert isinstance(score, float)
    assert isinstance(count, int)
    assert back.metadata.metrics["trending_score"].window is Window.HF_COMPUTED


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
    artifacts = {**base.reachability.artifacts, "config.json": probe}
    obs = dataclasses.replace(base, reachability=dataclasses.replace(base.reachability, artifacts=artifacts))
    line = to_jsonl(obs)
    assert json.loads(line)["reachability"]["artifacts"]["config.json"]["state"] == label
    assert from_jsonl(line).reachability.artifacts["config.json"] == probe


def test_an_unreachable_artifact_is_a_probe_with_no_file_entry() -> None:
    obs = _observation()
    back = from_jsonl(to_jsonl(obs))
    assert back.reachability.artifacts["README.md"] == Probe(
        state=Reachability.UNREACHABLE,
        error_class="GatedRepoError",
    )
    assert "README.md" not in back.artifacts.files
    assert back == obs


def test_a_present_empty_file_is_empty_text_and_an_absent_file_has_no_entry() -> None:
    base = _observation()
    files = {
        "config.json": base.artifacts.files["config.json"],
        "README.md": Artifact(filename="README.md", revision=SHA, text=""),
    }
    probes = {
        "config.json": Probe(state=Reachability.PRESENT, error_class=None),
        "README.md": Probe(state=Reachability.PRESENT, error_class=None),
        "generation_config.json": Probe(state=Reachability.ABSENT, error_class=None),
    }
    obs = dataclasses.replace(
        base,
        reachability=dataclasses.replace(base.reachability, artifacts=probes),
        artifacts=ArtifactBlock(files=files),
    )
    line = to_jsonl(obs)
    back = from_jsonl(line)
    assert back.artifacts.files["README.md"].text == ""
    assert back.artifacts.files["README.md"].text is not None
    assert "generation_config.json" not in back.artifacts.files
    assert back.reachability.artifacts["generation_config.json"].state is Reachability.ABSENT
    payload = json.loads(line)
    assert payload["artifacts"]["files"]["README.md"]["text"] == ""
    assert "generation_config.json" not in payload["artifacts"]["files"]
    assert back == obs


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
    fields = {
        **base.metadata.fields,
        "author": None,
        "created_at": None,
        "tags": None,
        "safetensors": None,
        "usedStorage": None,
    }
    obs = dataclasses.replace(base, metadata=dataclasses.replace(base.metadata, fields=fields))
    back = from_jsonl(to_jsonl(obs))
    assert back.metadata.fields["created_at"] is None
    assert back.metadata.fields["tags"] is None
    assert back.metadata.fields["safetensors"] is None
    assert back == obs


def test_an_observation_with_no_files_and_no_probes_round_trips() -> None:
    base = _observation()
    obs = dataclasses.replace(
        base,
        reachability=dataclasses.replace(base.reachability, artifacts={}),
        artifacts=ArtifactBlock(files={}),
    )
    assert from_jsonl(to_jsonl(obs)) == obs


def test_the_records_are_frozen() -> None:
    obs = _observation()
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(obs, "model_id", "other/model")


def test_an_unknown_reachability_state_is_rejected() -> None:
    payload = json.loads(to_jsonl(_observation()))
    payload["reachability"]["artifacts"]["config.json"]["state"] = "maybe"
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
