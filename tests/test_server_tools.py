"""Tests for MCP server tools with mocked DB."""

from __future__ import annotations

import json

from model_atlas import db
from model_atlas.server import (
    hf_compare_models,
    hf_get_model_detail,
    navigate_models,
)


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
