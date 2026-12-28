"""Tests for MCP server tools with mocked DB."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
from huggingface_hub.errors import HFValidationError, RepositoryNotFoundError

from model_atlas import _formatting, db
from model_atlas.server import (
    hf_compare_models,
    hf_get_model_detail,
    navigate_models,
    search_models,
)
from model_atlas.sources.huggingface import ClientProbe, HuggingFaceAdapter


class _NoCloseConn:
    """Wrapper that delegates everything to conn but makes close() a no-op."""

    def __init__(self, conn):
        self._conn = conn

    def close(self):
        pass  # no-op to keep test connection alive

    def __getattr__(self, name):
        return getattr(self._conn, name)


def _patch_db(monkeypatch, conn):
    """Patch get_connection to return a non-closing wrapper around test conn."""
    monkeypatch.setattr(
        "model_atlas.server.db.get_connection", lambda: _NoCloseConn(conn)
    )


class TestHfGetModelDetail:
    def test_returns_network_data(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(hf_get_model_detail("meta-llama/Llama-3.1-8B-Instruct"))
        assert result["source"] == "network"
        assert result["model_id"] == "meta-llama/Llama-3.1-8B-Instruct"
        assert "positions" in result
        assert "anchors" in result

    def test_retired_metadata_is_not_surfaced(self, populated_conn, monkeypatch):
        """R32/D7: the vibe product, the legacy quality_* keys, the two LLM
        summaries and the retired audit_score are not surfaced. The stored rows
        persist; only the detail response drops them.
        """
        model_id = "meta-llama/Llama-3.1-8B-Instruct"
        retired = (
            "vibe_summary",
            "vibe_summary_source",
            "vibe_e",
            "vibe_p",
            "vibe_a",
            "quality_score",
            "smol_summary",
            "qwen_summary",
            "audit_score",
        )
        for key in retired:
            db.set_metadata(populated_conn, model_id, key, "x", "str")
        populated_conn.commit()
        _patch_db(monkeypatch, populated_conn)
        metadata = json.loads(hf_get_model_detail(model_id))["metadata"]
        assert not set(retired) & set(metadata)
        stored = db.get_model(populated_conn, model_id)["metadata"]
        assert set(retired) <= set(stored)

    def test_held_metadata_is_surfaced(self, populated_conn, monkeypatch):
        """R32 decision 2: gemini_*, web_* and benchmark:* are held content and
        are not filtered.
        """
        model_id = "meta-llama/Llama-3.1-8B-Instruct"
        held = (
            "license",
            "gemini_summary",
            "gemini_verdict",
            "web_summary",
            "benchmark:mmlu",
        )
        for key in held:
            db.set_metadata(populated_conn, model_id, key, "x", "str")
        populated_conn.commit()
        _patch_db(monkeypatch, populated_conn)
        metadata = json.loads(hf_get_model_detail(model_id))["metadata"]
        assert set(held) <= set(metadata)
        assert metadata["license"] == {"value": "x", "type": "str"}


class TestHfCompareModels:
    def test_compare_returns_structure(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(
            hf_compare_models(
                ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-Coder-1.5B"]
            )
        )
        assert len(result["models"]) == 2
        assert "shared_anchors" in result
        assert "jaccard_similarity" in result
        assert "bank_deltas" in result


class TestNavigateModels:
    def test_empty_network_returns_error(self, conn, monkeypatch):
        _patch_db(monkeypatch, conn)
        result = json.loads(navigate_models())
        assert "error" in result
        assert result["network_models"] == 0

    def test_returns_results_with_populated_db(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(efficiency=-1))
        assert result["network_models"] == 4
        assert result["result_count"] >= 1
        assert "results" in result

    def test_bank_directions_in_query(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(capability=1, domain=1))
        assert result["query"]["banks"]["CAPABILITY"] == 1
        assert result["query"]["banks"]["DOMAIN"] == 1

    def test_require_anchors_filter(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(require_anchors=["code-generation"]))
        assert result["query"]["require_anchors"] == ["code-generation"]
        # Only code model should match
        model_ids = [r["model_id"] for r in result["results"]]
        assert "Qwen/Qwen2.5-Coder-1.5B" in model_ids

    def test_prefer_anchors_boost(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(prefer_anchors=["medical-domain"]))
        assert result["query"]["prefer_anchors"] == ["medical-domain"]
        assert result["result_count"] >= 1

    def test_avoid_anchors_penalty(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(avoid_anchors=["quantized"]))
        assert result["query"]["avoid_anchors"] == ["quantized"]

    def test_similar_to(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(
            navigate_models(similar_to="meta-llama/Llama-3.1-8B-Instruct")
        )
        assert result["query"]["similar_to"] == "meta-llama/Llama-3.1-8B-Instruct"
        assert result["result_count"] >= 1

    def test_training_parameter(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(training=1))
        assert result["query"]["banks"]["TRAINING"] == 1
        assert result["result_count"] >= 1

    def test_limit_respected(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models(limit=2))
        assert result["result_count"] <= 2

    def test_result_structure(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        result = json.loads(navigate_models())
        if result["results"]:
            r = result["results"][0]
            assert "model_id" in r
            assert "score" in r
            assert "score_breakdown" in r
            assert "bank_alignment" in r["score_breakdown"]
            assert "anchor_relevance" in r["score_breakdown"]
            assert "seed_similarity" in r["score_breakdown"]
            assert "positions" in r
            assert "anchors" in r


def _not_found():
    return httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co/api/models/org/gone"))


def _live_info(**fields):
    """A model_info stand-in carrying the fields format_live_detail reads."""
    defaults = {
        "id": "org/live-model",
        "author": "org",
        "likes": 3,
        "downloads": 5,
        "pipeline_tag": "text-generation",
        "tags": ["a"],
        "library_name": "transformers",
    }
    defaults.update(fields)
    return SimpleNamespace(**defaults)


def _stub_fetch(monkeypatch, info=None, probe=None, raises=None):
    """Stand in for the unified client's fetch_model_info. Records each model id it is asked for."""
    asked = []

    def fetch_model_info(self, model_id, *, expand=None):
        asked.append(model_id)
        if raises is not None:
            raise raises
        return info, probe

    monkeypatch.setattr(HuggingFaceAdapter, "fetch_model_info", fetch_model_info)
    return asked


def _refuse_network(monkeypatch):
    """Fail the test if anything opens the network database."""

    def refuse():
        raise AssertionError("the network database was opened")

    monkeypatch.setattr("model_atlas.server.db.get_connection", refuse)


class TestHfGetModelDetailLive:
    def test_an_indexed_model_is_the_network_profile_by_default(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        asked = _stub_fetch(monkeypatch)
        result = json.loads(hf_get_model_detail("meta-llama/Llama-3.1-8B-Instruct"))
        assert result["source"] == "network"
        assert asked == []

    def test_live_true_skips_the_network_and_reads_through_the_one_client(self, monkeypatch):
        _refuse_network(monkeypatch)
        asked = _stub_fetch(
            monkeypatch, info=_live_info(id="org/live-model"), probe=ClientProbe("present", None)
        )
        result = json.loads(hf_get_model_detail("org/live-model", live=True))
        assert asked == ["org/live-model"]
        assert result == {
            "source": "live",
            "model_id": "org/live-model",
            "reachability": "present",
            "error_class": None,
            "author": "org",
            "likes": 3,
            "downloads": 5,
            "pipeline_tag": "text-generation",
            "tags": ["a"],
            "library_name": "transformers",
            "license": None,
            "hint": "Live external observation from the HuggingFace Hub, not a frozen-atlas profile.",
        }

    def test_live_true_on_an_indexed_model_is_live_not_the_network_profile(
        self, populated_conn, monkeypatch
    ):
        _patch_db(monkeypatch, populated_conn)
        model_id = "meta-llama/Llama-3.1-8B-Instruct"
        asked = _stub_fetch(monkeypatch, info=_live_info(id=model_id), probe=ClientProbe("present", None))
        result = json.loads(hf_get_model_detail(model_id, live=True))
        assert result["source"] == "live"
        assert "positions" not in result
        assert asked == [model_id]

    def test_an_unindexed_model_gets_the_explicit_live_read(self, populated_conn, monkeypatch):
        _patch_db(monkeypatch, populated_conn)
        asked = _stub_fetch(
            monkeypatch, info=_live_info(id="org/unindexed"), probe=ClientProbe("present", None)
        )
        result = json.loads(hf_get_model_detail("org/unindexed"))
        assert result["source"] == "live"
        assert result["model_id"] == "org/unindexed"
        assert asked == ["org/unindexed"]

    def test_a_repo_missing_probe_is_the_marked_error_shape_not_a_profile(self, monkeypatch):
        exc = RepositoryNotFoundError("Repository Not Found", response=_not_found())
        _stub_fetch(monkeypatch, info=None, probe=ClientProbe("repo-missing", exc))
        result = json.loads(hf_get_model_detail("org/gone", live=True))
        assert result == {
            "source": "live",
            "model_id": "org/gone",
            "reachability": "repo-missing",
            "error_class": "RepositoryNotFoundError",
        }

    def test_an_unreachable_probe_is_the_marked_error_shape_not_a_profile(self, monkeypatch):
        exc = httpx.ConnectError("refused")
        _stub_fetch(monkeypatch, info=None, probe=ClientProbe("unreachable", exc))
        result = json.loads(hf_get_model_detail("org/down", live=True))
        assert result == {
            "source": "live",
            "model_id": "org/down",
            "reachability": "unreachable",
            "error_class": "ConnectError",
        }

    def test_a_caller_error_keeps_the_error_reply_of_the_old_fallback(self, conn, monkeypatch):
        _patch_db(monkeypatch, conn)
        _stub_fetch(monkeypatch, raises=HFValidationError("Repo id must use alphanumeric chars"))
        result = json.loads(hf_get_model_detail("not a valid id"))
        assert result == {"error": "Failed to fetch model info: Repo id must use alphanumeric chars"}

    def test_the_retired_fetch_is_gone(self):
        assert not hasattr(_formatting, "fetch_from_hf_api")


class _RecordingAdapter:
    """A source adapter stand-in that records the arguments search_models forwards."""

    def __init__(self):
        self.calls = []

    def search(self, query, *, limit=20, filters=None):
        self.calls.append({"query": query, "limit": limit, "filters": filters})
        return []


class TestSearchModelsFilters:
    def test_the_filter_surface_is_forwarded_to_the_adapter(self, monkeypatch):
        adapter = _RecordingAdapter()
        monkeypatch.setattr("model_atlas.sources.get_source", lambda name: adapter)
        search_models(
            "code",
            limit=5,
            task="text-generation",
            author="org",
            library="gguf",
            language="en",
            tags=["pytorch"],
            sort="downloads",
            direction=-1,
        )
        assert adapter.calls == [
            {
                "query": "code",
                "limit": 5,
                "filters": {
                    "task": "text-generation",
                    "author": "org",
                    "library": "gguf",
                    "language": "en",
                    "tags": ["pytorch"],
                    "sort": "downloads",
                    "direction": -1,
                },
            }
        ]

    def test_omitted_filters_are_not_forwarded(self, monkeypatch):
        adapter = _RecordingAdapter()
        monkeypatch.setattr("model_atlas.sources.get_source", lambda name: adapter)
        search_models("code")
        assert adapter.calls == [{"query": "code", "limit": 20, "filters": {}}]
