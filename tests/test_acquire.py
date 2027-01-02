"""Unit tests for `model_atlas.acquisition.acquire.acquire_one` (W2.1).

The client is a mock standing in for the HF client, so nothing reaches the network; the store is a `tmp_path` root. Each
test builds a real `huggingface_hub.ModelInfo` from HF-style keys, so the projection runs on the library's own object.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, get_args
from unittest.mock import MagicMock

import httpx
import pytest
from huggingface_hub import ModelInfo
from huggingface_hub.errors import RepositoryNotFoundError
from huggingface_hub.hf_api import ExpandModelProperty_T

from model_atlas.acquisition.acquire import acquire_one
from model_atlas.acquisition.observation import Artifact, Metric, Probe, Reachability, Window
from model_atlas.acquisition.store import list_models, read_observation
from model_atlas.sources.huggingface import FULL_EXPAND, ClientProbe, HuggingFaceAdapter

MODEL = "acme/Tiny-7B"
SHA = "0123456789abcdef0123456789abcdef01234567"
CONFIG = '{"model_type": "llama"}\n'
README = "# Card\n"
ADAPTER = '{"peft_type": "LORA"}\n'
PRESENT = ClientProbe("present", None)
ABSENT = ClientProbe("absent", None)
BROKEN = ClientProbe("unreachable", ConnectionError("network down"))
MISSING = ClientProbe(
    "repo-missing",
    RepositoryNotFoundError(
        "missing",
        response=httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/api/models/acme/Tiny-7B")),
    ),
)

# The attributes ModelInfo models (every one is set by its __init__), and the three back-compat aliases it sets too.
MODELLED = frozenset(
    {
        "id",
        "author",
        "sha",
        "created_at",
        "last_modified",
        "private",
        "disabled",
        "downloads",
        "downloads_all_time",
        "gated",
        "gguf",
        "inference",
        "inference_provider_mapping",
        "likes",
        "library_name",
        "tags",
        "pipeline_tag",
        "mask_token",
        "card_data",
        "widget_data",
        "model_index",
        "config",
        "transformers_info",
        "trending_score",
        "siblings",
        "spaces",
        "safetensors",
        "security_repo_status",
        "eval_results",
    }
)
ALIASES = frozenset({"lastModified", "cardData", "transformersInfo"})


def _info(**overrides: Any) -> ModelInfo:
    """A ModelInfo built from HF-style keys, as the client's model_info call returns it."""
    raw: dict[str, Any] = {
        "id": MODEL,
        "author": "acme",
        "sha": SHA,
        "createdAt": "2026-01-02T03:04:05.000Z",
        "lastModified": "2026-02-03T04:05:06.000Z",
        "private": False,
        "disabled": False,
        "gated": False,
        "downloads": 5,
        "downloadsAllTime": 100,
        "likes": 0,
        "trendingScore": 0.5,
        "library_name": "transformers",
        "pipeline_tag": "text-generation",
        "tags": ["text-generation"],
        "cardData": {"license": "mit", "base_model": "acme/Base-7B"},
        "usedStorage": 123,
        "siblings": [{"rfilename": "config.json"}, {"rfilename": "README.md"}],
        "safetensors": {"parameters": {"F16": 7}, "total": 7},
    }
    raw.update(overrides)
    return ModelInfo(**raw)


def _client(
    info: ModelInfo | None = None,
    mprobe: ClientProbe = PRESENT,
    artifacts: dict[str, tuple[str | None, ClientProbe]] | None = None,
) -> Any:
    """A mock HF client. `artifacts` maps each filename it is asked for to the (text, probe) it returns."""
    if artifacts is None:
        artifacts = {"config.json": (CONFIG, PRESENT), "README.md": (README, PRESENT)}
    client: Any = MagicMock(spec=HuggingFaceAdapter)
    client.fetch_model_info.return_value = (info, mprobe)
    client.fetch_artifact.side_effect = lambda model_id, filename, *, revision=None: artifacts[filename]
    return client


def test_a_present_model_is_sealed_with_its_fields_metrics_files_and_probes(tmp_path):
    info = _info(
        siblings=[
            {"rfilename": "config.json"},
            {"rfilename": "README.md"},
            {"rfilename": "adapter_config.json"},
        ]
    )
    client = _client(
        info,
        artifacts={
            "config.json": (CONFIG, PRESENT),
            "README.md": (README, PRESENT),
            "adapter_config.json": (ADAPTER, PRESENT),
        },
    )
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is True
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.sha == SHA
    assert obs.call_params.expand == tuple(FULL_EXPAND)
    assert obs.call_params.files_metadata is False
    assert obs.call_params.securityStatus is False
    fields = obs.metadata.fields
    assert fields["id"] == MODEL
    assert datetime.fromisoformat(fields["created_at"]) == datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    assert fields["card_data"]["base_model"] == "acme/Base-7B"
    assert fields["safetensors"] == {"parameters": {"F16": 7}, "total": 7}
    assert fields["usedStorage"] == 123
    assert fields["siblings"][0] == {"rfilename": "config.json", "size": None, "blob_id": None, "lfs": None}
    assert obs.metadata.metrics == {
        "downloads": Metric(5, Window.ROLLING_30D),
        "downloads_all_time": Metric(100, Window.CUMULATIVE),
        "likes": Metric(0, Window.CUMULATIVE),
        "trending_score": Metric(0.5, Window.HF_COMPUTED),
    }
    assert set(obs.artifacts.files) == {"config.json", "README.md", "adapter_config.json"}
    assert obs.artifacts.files["README.md"] == Artifact(filename="README.md", revision=SHA, text=README)
    assert obs.reachability.metadata == Probe(Reachability.PRESENT, None)
    assert obs.reachability.artifacts == {name: Probe(Reachability.PRESENT, None) for name in obs.artifacts.files}
    assert (obs.reachability.gated, obs.reachability.private, obs.reachability.disabled) == (False, False, False)
    assert all(call.kwargs == {"revision": SHA} for call in client.fetch_artifact.call_args_list)


def test_every_modelled_attribute_is_present_and_an_unsent_one_is_null(tmp_path):
    client = _client(ModelInfo(id=MODEL, sha=SHA))
    acquire_one(MODEL, client=client, root=tmp_path)
    fields = read_observation(MODEL, root=tmp_path).metadata.fields
    assert set(fields) == MODELLED | ALIASES
    assert fields["safetensors"] is None
    assert fields["card_data"] is None
    assert fields["created_at"] is None


def test_a_count_hf_did_not_supply_is_null_and_a_true_zero_stays_zero(tmp_path):
    client = _client(_info(downloadsAllTime=None, likes=0))
    acquire_one(MODEL, client=client, root=tmp_path)
    metrics = read_observation(MODEL, root=tmp_path).metadata.metrics
    assert metrics["downloads_all_time"] == Metric(None, Window.CUMULATIVE)
    assert metrics["likes"] == Metric(0, Window.CUMULATIVE)


def test_an_unreachable_config_json_leaves_the_record_unsealed(tmp_path):
    client = _client(_info(), artifacts={"config.json": (None, BROKEN), "README.md": (README, PRESENT)})
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is False
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.reachability.artifacts["config.json"] == Probe(Reachability.UNREACHABLE, "ConnectionError")
    assert "config.json" not in obs.artifacts.files
    assert obs.artifacts.files["README.md"].text == README


def test_a_repo_missing_model_is_sealed_with_no_metadata_and_no_files(tmp_path):
    client = _client(None, mprobe=MISSING)
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is True
    assert entry.sha is None
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.sha is None
    assert obs.metadata.fields == {}
    assert obs.metadata.metrics == {}
    assert obs.artifacts.files == {}
    assert obs.reachability.metadata == Probe(Reachability.REPO_MISSING, "RepositoryNotFoundError")
    assert obs.reachability.artifacts == {}
    assert (obs.reachability.gated, obs.reachability.private, obs.reachability.disabled) == (None, None, None)
    client.fetch_artifact.assert_not_called()


def test_an_unreachable_metadata_call_is_unsealed_and_fetches_nothing(tmp_path):
    client = _client(None, mprobe=BROKEN)
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is False
    client.fetch_artifact.assert_not_called()
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.reachability.metadata == Probe(Reachability.UNREACHABLE, "ConnectionError")
    assert obs.reachability.artifacts == {}


def test_a_card_less_model_records_the_readme_absent_not_unreachable(tmp_path):
    client = _client(_info(), artifacts={"config.json": (CONFIG, PRESENT), "README.md": (None, ABSENT)})
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is True
    obs = read_observation(MODEL, root=tmp_path)
    assert "README.md" not in obs.artifacts.files
    assert obs.reachability.artifacts["README.md"] == Probe(Reachability.ABSENT, None)


@pytest.mark.parametrize(
    ("config", "readme", "sealed"),
    [
        ((CONFIG, PRESENT), (README, PRESENT), True),
        ((None, ABSENT), (README, PRESENT), True),
        ((CONFIG, PRESENT), (None, ABSENT), True),
        ((None, BROKEN), (README, PRESENT), False),
        ((CONFIG, PRESENT), (None, BROKEN), False),
        ((CONFIG, PRESENT), (None, MISSING), False),
    ],
    ids=[
        "both-present",
        "config-absent",
        "readme-absent",
        "config-unreachable",
        "readme-unreachable",
        "readme-repo-missing",
    ],
)
def test_the_seal_follows_the_mandatory_files_only(tmp_path, config, readme, sealed):
    client = _client(_info(), artifacts={"config.json": config, "README.md": readme})
    assert acquire_one(MODEL, client=client, root=tmp_path).sealed is sealed


def test_an_unreachable_companion_does_not_unseal_the_record(tmp_path):
    info = _info(
        siblings=[
            {"rfilename": "config.json"},
            {"rfilename": "README.md"},
            {"rfilename": "adapter_config.json"},
        ]
    )
    client = _client(
        info,
        artifacts={
            "config.json": (CONFIG, PRESENT),
            "README.md": (README, PRESENT),
            "adapter_config.json": (None, BROKEN),
        },
    )
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sealed is True
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.reachability.artifacts["adapter_config.json"] == Probe(Reachability.UNREACHABLE, "ConnectionError")
    assert "adapter_config.json" not in obs.artifacts.files


def test_only_listed_companions_are_fetched_at_the_pinned_revision(tmp_path):
    info = _info(
        siblings=[
            {"rfilename": "config.json"},
            {"rfilename": "README.md"},
            {"rfilename": "generation_config.json"},
            {"rfilename": "tokenizer.json"},
        ]
    )
    client = _client(
        info,
        artifacts={
            "config.json": (CONFIG, PRESENT),
            "README.md": (README, PRESENT),
            "generation_config.json": ('{"do_sample": true}\n', PRESENT),
        },
    )
    acquire_one(MODEL, client=client, root=tmp_path)
    fetched = [call.args[1] for call in client.fetch_artifact.call_args_list]
    assert fetched == ["config.json", "README.md", "generation_config.json"]
    assert all(call.kwargs == {"revision": SHA} for call in client.fetch_artifact.call_args_list)
    obs = read_observation(MODEL, root=tmp_path)
    assert set(obs.reachability.artifacts) == {"config.json", "README.md", "generation_config.json"}


@pytest.mark.parametrize("sha", [None, "", "  "])
def test_a_present_model_without_a_sha_is_retryable_and_never_reads_a_branch(tmp_path, sha):
    client = _client(_info(sha=sha))
    entry = acquire_one(MODEL, client=client, root=tmp_path)
    assert entry.sha is None
    assert not entry.sealed
    client.fetch_artifact.assert_not_called()
    obs = read_observation(MODEL, root=tmp_path)
    assert obs.sha is None
    assert obs.metadata.fields["id"] == MODEL
    assert obs.artifacts.files == {}


def test_fetch_model_info_is_called_with_the_full_expand_and_no_other_flag(tmp_path):
    client = _client(_info())
    acquire_one(MODEL, client=client, root=tmp_path)
    client.fetch_model_info.assert_called_once_with(MODEL, expand=FULL_EXPAND)


def test_full_expand_is_the_library_literal_with_each_name_once():
    literal = get_args(ExpandModelProperty_T)
    assert len(FULL_EXPAND) == len(set(FULL_EXPAND)) == len(literal)
    assert set(FULL_EXPAND) == set(literal)


def test_a_sub_object_is_converted_to_its_json_form(tmp_path):
    info = _info(
        transformersInfo={"auto_model": "AutoModelForCausalLM"},
        inferenceProviderMapping=[
            {
                "provider": "acme-host",
                "providerId": "acme/Tiny-7B-hosted",
                "status": "live",
                "task": "text-generation",
            }
        ],
        siblings=[
            {"rfilename": "config.json"},
            {"rfilename": "README.md"},
            {"rfilename": "model.safetensors", "lfs": {"size": 1, "sha256": "abc", "pointerSize": 2}},
        ],
    )
    acquire_one(MODEL, client=_client(info), root=tmp_path)
    fields = read_observation(MODEL, root=tmp_path).metadata.fields
    assert fields["transformers_info"] == {
        "auto_model": "AutoModelForCausalLM",
        "custom_class": None,
        "pipeline_tag": None,
        "processor": None,
    }
    assert fields["inference_provider_mapping"] == [
        {
            "provider": "acme-host",
            "hf_model_id": MODEL,
            "provider_id": "acme/Tiny-7B-hosted",
            "status": "live",
            "task": "text-generation",
            "adapter": None,
            "adapter_weights_path": None,
            "type": None,
        }
    ]
    assert fields["siblings"][2] == {
        "rfilename": "model.safetensors",
        "size": None,
        "blob_id": None,
        "lfs": {"size": 1, "sha256": "abc", "pointer_size": 2},
    }


def test_a_value_with_no_json_form_fails_at_the_write_and_stores_nothing(tmp_path):
    client = _client(_info(gguf=object()))
    with pytest.raises(TypeError):
        acquire_one(MODEL, client=client, root=tmp_path)
    assert list_models(tmp_path) == []
