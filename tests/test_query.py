"""Tests for the navigational query engine.

`search` (the additive scorer) and `similar_to` were retired with the legacy
hybrid search (R39/R41); the tests that pinned them went with them.
"""

from __future__ import annotations

from model_atlas.query import compare, invalidate_idf_cache, lineage, navigate
from model_atlas.query_types import StructuredQuery


class TestCompare:
    def test_compare_two_models(self, populated_conn):
        result = compare(
            populated_conn,
            ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-Coder-1.5B"],
        )
        assert len(result.models) == 2
        assert "decoder-only" in result.shared_anchors
        assert result.jaccard_similarity > 0
        assert result.jaccard_similarity < 1
        # Each should have unique anchors
        assert len(result.per_model_unique["meta-llama/Llama-3.1-8B-Instruct"]) > 0
        assert len(result.per_model_unique["Qwen/Qwen2.5-Coder-1.5B"]) > 0

    def test_compare_includes_bank_deltas(self, populated_conn):
        result = compare(
            populated_conn,
            ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-Coder-1.5B"],
        )
        assert "EFFICIENCY" in result.bank_deltas
        eff = result.bank_deltas["EFFICIENCY"]
        # Llama is 7B (0), Qwen is 1.5B (-2)
        assert eff["meta-llama/Llama-3.1-8B-Instruct"] == 0
        assert eff["Qwen/Qwen2.5-Coder-1.5B"] == -2


class TestLineage:
    def test_lineage_with_links(self, populated_conn):
        result = lineage(populated_conn, "TheBloke/Llama-3.1-8B-Instruct-GGUF")
        assert result["model_id"] == "TheBloke/Llama-3.1-8B-Instruct-GGUF"
        assert len(result["derived_from"]) == 1
        assert (
            result["derived_from"][0]["target_id"] == "meta-llama/Llama-3.1-8B-Instruct"
        )


class TestInvalidateIdfCache:
    def test_clears_cache(self, populated_conn):
        """invalidate_idf_cache resets the module-level IDF cache."""
        # Run a navigation to populate the IDF cache
        navigate(populated_conn, StructuredQuery(efficiency=-1, limit=1))
        # Clear it
        invalidate_idf_cache()
        # Should not raise — cache is just empty now
        results = navigate(populated_conn, StructuredQuery(efficiency=-1, limit=1))
        assert len(results) >= 0

    def test_idempotent(self):
        """Calling invalidate_idf_cache twice doesn't raise."""
        invalidate_idf_cache()
        invalidate_idf_cache()


class TestStructuredQueryBankDirections:
    def test_returns_only_set_banks(self):
        sq = StructuredQuery(efficiency=-1, capability=1)
        dirs = sq.bank_directions()
        assert dirs == {"EFFICIENCY": -1, "CAPABILITY": 1}
        assert "ARCHITECTURE" not in dirs

    def test_all_banks_set(self):
        sq = StructuredQuery(
            architecture=0,
            capability=1,
            efficiency=-1,
            compatibility=1,
            lineage=0,
            domain=1,
            quality=-1,
        )
        dirs = sq.bank_directions()
        assert len(dirs) == 7

    def test_no_banks_set(self):
        sq = StructuredQuery()
        assert sq.bank_directions() == {}

    def test_zero_is_included(self):
        """Direction 0 (near-zero) is a valid direction, not omitted."""
        sq = StructuredQuery(architecture=0)
        dirs = sq.bank_directions()
        assert dirs == {"ARCHITECTURE": 0}
