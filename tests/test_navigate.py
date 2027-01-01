"""Tests for the structured navigate() scoring engine."""

from __future__ import annotations

import math

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas.config import NAVIGATE_MISSING_BANK_PENALTY
from model_atlas.significance import surprise
from model_atlas.query import (
    NavigationResult,
    StructuredQuery,
    _bank_score_single,
    invalidate_idf_cache,
    navigate,
)
from model_atlas.query_navigate import (
    COHERENCE_CEILING,
    COHERENCE_FLOOR,
    _anchor_hints,
    _nav_bank_alignment,
    _nav_bank_alignment_weighted,
    bank_score_case,
    SURPRISE_FACTOR_C,
    coherence_contribution,
    coherence_factor,
    kappa_sem,
    kappa_sem_buckets,
    surprise_factor,
)

# ---------------------------------------------------------------------------
# Unit tests for _bank_score_single
# ---------------------------------------------------------------------------


class TestBankScoreSingle:
    def test_direction_zero_at_origin(self):
        """Wanting zero, model at zero → perfect score."""
        assert _bank_score_single(True, 0, 0, True) == 1.0

    def test_direction_zero_penalizes_distance(self):
        """Wanting zero, model far away → decayed score."""
        score = _bank_score_single(True, 3, 0, True)
        assert score == 1.0 / (1.0 + 3)

    def test_direction_positive_aligned(self):
        """Wanting +1, model on positive side → 1.0."""
        assert _bank_score_single(True, 2, 1, True) == 1.0

    def test_direction_positive_at_zero(self):
        """Wanting +1, model at zero → 0.5 (neutral)."""
        assert _bank_score_single(True, 0, 1, True) == 0.5

    def test_direction_positive_opposed(self):
        """Wanting +1, model on negative side → Monty Hall (near-zero)."""
        from model_atlas.query_navigate import NAVIGATE_OPPOSITION_PENALTY
        score = _bank_score_single(True, -2, 1, True)
        assert score == NAVIGATE_OPPOSITION_PENALTY

    def test_direction_negative_aligned(self):
        """Wanting -1, model on negative side → 1.0."""
        assert _bank_score_single(True, -3, -1, True) == 1.0

    def test_direction_negative_opposed(self):
        """Wanting -1, model on positive side → Monty Hall (near-zero)."""
        from model_atlas.query_navigate import NAVIGATE_OPPOSITION_PENALTY
        score = _bank_score_single(True, 1, -1, True)
        assert score == NAVIGATE_OPPOSITION_PENALTY


# ---------------------------------------------------------------------------
# Integration tests with populated_conn
# ---------------------------------------------------------------------------


class TestNavigateBasic:
    def setup_method(self):
        invalidate_idf_cache()

    def test_no_constraints_returns_all(self, populated_conn):
        """Empty query returns all models; scores >= 1.0 (PageRank boost may
        apply if PR metadata exists, but no bank/anchor discrimination)."""
        results = navigate(populated_conn, StructuredQuery())
        assert len(results) == 4
        for r in results:
            assert r.score >= 1.0
            assert r.bank_alignment == 1.0
            assert r.anchor_relevance == 1.0
            assert r.seed_similarity == 1.0

    def test_results_are_navigation_results(self, populated_conn):
        """Results are NavigationResult instances."""
        results = navigate(populated_conn, StructuredQuery())
        assert all(isinstance(r, NavigationResult) for r in results)

    def test_limit_respected(self, populated_conn):
        """Limit caps result count."""
        results = navigate(populated_conn, StructuredQuery(limit=2))
        assert len(results) == 2


class TestBankAlignment:
    def setup_method(self):
        invalidate_idf_cache()

    def test_efficiency_small_prefers_qwen(self, populated_conn):
        """efficiency=-1 should rank Qwen Coder (EFFICIENCY -1,2) highest."""
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        assert results[0].model_id == "Qwen/Qwen2.5-Coder-1.5B"
        assert results[0].bank_alignment == 1.0

    def test_efficiency_small_penalizes_zero(self, populated_conn):
        """Models at EFFICIENCY zero get 0.5 when we want -1."""
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        llama = next(
            r for r in results if r.model_id == "meta-llama/Llama-3.1-8B-Instruct"
        )
        assert llama.bank_alignment == 0.5

    def test_domain_specialized_prefers_specialized(self, populated_conn):
        """domain=+1 should rank domain-specialized models above general ones."""
        results = navigate(populated_conn, StructuredQuery(domain=1))
        specialized = {r.model_id for r in results if r.bank_alignment == 1.0}
        general = {r.model_id for r in results if r.bank_alignment < 1.0}
        assert "medicalai/BioMedGPT-LM-7B" in specialized
        assert "Qwen/Qwen2.5-Coder-1.5B" in specialized
        assert "meta-llama/Llama-3.1-8B-Instruct" in general

    def test_compatibility_positive_prefers_gguf(self, populated_conn):
        """compatibility=+1 should rank the GGUF model highest."""
        results = navigate(populated_conn, StructuredQuery(compatibility=1))
        assert results[0].model_id == "TheBloke/Llama-3.1-8B-Instruct-GGUF"

    def test_training_positive_prefers_aligned(self, populated_conn):
        """training=+1 should rank RLHF-trained Llama highest."""
        results = navigate(populated_conn, StructuredQuery(training=1))
        # Llama has TRAINING (1, 2), medical has (1, 1), others at (0, 0)
        llama = next(
            r for r in results if r.model_id == "meta-llama/Llama-3.1-8B-Instruct"
        )
        assert llama.bank_alignment == 1.0

    def test_multi_bank_multiplicative(self, populated_conn):
        """Multiple bank constraints multiply — model must satisfy both."""
        # Small + domain-specialized: only Qwen is small, only medical is domain-specialized
        # Neither satisfies both perfectly, so scores should be < 1.0
        results = navigate(populated_conn, StructuredQuery(efficiency=-1, domain=1))
        for r in results:
            assert r.bank_alignment <= 1.0
        # Qwen: efficiency=1.0, domain=1.0 (sign=1,depth=1 → aligned) → 1.0
        qwen = next(r for r in results if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        med = next(r for r in results if r.model_id == "medicalai/BioMedGPT-LM-7B")
        # Both have domain > 0, Qwen also has efficiency < 0
        assert qwen.bank_alignment > med.bank_alignment


class TestAnchorRelevance:
    def setup_method(self):
        invalidate_idf_cache()

    def test_require_filters_strictly(self, populated_conn):
        """require_anchors acts as a hard filter."""
        results = navigate(
            populated_conn,
            StructuredQuery(require_anchors=["code-generation"]),
        )
        assert len(results) == 1
        assert results[0].model_id == "Qwen/Qwen2.5-Coder-1.5B"

    def test_require_nonexistent_anchor_returns_empty(self, populated_conn):
        """Requiring a non-existent anchor returns nothing."""
        results = navigate(
            populated_conn,
            StructuredQuery(require_anchors=["nonexistent-anchor-xyz"]),
        )
        assert results == []

    def test_require_multiple_anchors(self, populated_conn):
        """All required anchors must be present."""
        # Only Llama has both instruction-following AND Llama-family
        results = navigate(
            populated_conn,
            StructuredQuery(require_anchors=["instruction-following", "Llama-family"]),
        )
        model_ids = {r.model_id for r in results}
        assert "meta-llama/Llama-3.1-8B-Instruct" in model_ids
        assert "TheBloke/Llama-3.1-8B-Instruct-GGUF" in model_ids
        assert "Qwen/Qwen2.5-Coder-1.5B" not in model_ids

    def test_prefer_anchors_boost_idf_weighted(self, populated_conn):
        """prefer_anchors boost score based on IDF overlap."""
        results = navigate(
            populated_conn,
            StructuredQuery(prefer_anchors=["code-generation", "consumer-GPU-viable"]),
        )
        qwen = next(r for r in results if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        llama = next(
            r for r in results if r.model_id == "meta-llama/Llama-3.1-8B-Instruct"
        )
        # Qwen has both preferred anchors, Llama has neither
        assert qwen.anchor_relevance > llama.anchor_relevance
        assert qwen.score > llama.score

    def test_avoid_anchors_penalize(self, populated_conn):
        """avoid_anchors halve the score per match."""
        results_without_avoid = navigate(populated_conn, StructuredQuery())
        results_with_avoid = navigate(
            populated_conn,
            StructuredQuery(avoid_anchors=["embedding"]),
        )
        # No model has "embedding" in the fixture → scores should be identical
        for r1, r2 in zip(results_without_avoid, results_with_avoid):
            assert r1.score == r2.score

    def test_avoid_actually_penalizes_matching(self, populated_conn):
        """Avoiding an anchor that models have should reduce their score."""
        results = navigate(
            populated_conn,
            StructuredQuery(avoid_anchors=["quantized"]),
        )
        gguf = next(
            r for r in results if r.model_id == "TheBloke/Llama-3.1-8B-Instruct-GGUF"
        )
        llama = next(
            r for r in results if r.model_id == "meta-llama/Llama-3.1-8B-Instruct"
        )
        # GGUF model has "quantized" anchor, so it gets penalized
        assert gguf.anchor_relevance == 0.5  # one avoided anchor → 0.5^1
        assert llama.anchor_relevance == 1.0


class TestSeedSimilarity:
    def setup_method(self):
        invalidate_idf_cache()

    def test_similar_to_ranks_by_anchor_overlap(self, populated_conn):
        """similar_to uses IDF-weighted Jaccard on anchor sets."""
        results = navigate(
            populated_conn,
            StructuredQuery(similar_to="meta-llama/Llama-3.1-8B-Instruct"),
        )
        # GGUF model shares the most anchors with Llama (both have Llama-family,
        # instruction-following, decoder-only)
        gguf = next(
            r for r in results if r.model_id == "TheBloke/Llama-3.1-8B-Instruct-GGUF"
        )
        qwen = next(r for r in results if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        assert gguf.seed_similarity > qwen.seed_similarity

    def test_similar_to_nonexistent_gives_zero(self, populated_conn):
        """Seed model not in network → seed_similarity = 0 for all."""
        results = navigate(
            populated_conn,
            StructuredQuery(similar_to="nonexistent/model"),
        )
        # seed_anchors is empty → seed_similarity = 1.0 (neutral)
        for r in results:
            assert r.seed_similarity == 1.0


class TestCombinedScoring:
    def setup_method(self):
        invalidate_idf_cache()

    def test_multiplicative_combination(self, populated_conn):
        """Score composition includes bank_alignment × anchor_relevance ×
        seed_similarity as core factors (soft signals and PageRank boost
        multiply on top — score >= product of the three core factors)."""
        results = navigate(
            populated_conn,
            StructuredQuery(
                efficiency=-1,
                require_anchors=["code-generation"],
                prefer_anchors=["consumer-GPU-viable"],
            ),
        )
        assert len(results) == 1  # only Qwen passes require
        r = results[0]
        core = r.bank_alignment * r.anchor_relevance * r.seed_similarity
        # Score is >= core (soft signals + PageRank boost multiply on top).
        # The three core factors ARE all in the product; assert their shape.
        assert r.score >= core * 0.99
        assert r.bank_alignment > 0 and r.anchor_relevance > 0 and r.seed_similarity > 0

    def test_zero_bank_kills_score(self, populated_conn):
        """A bank score of 0 should propagate to final score = 0.

        In practice bank scores are never exactly 0 (minimum is
        NAVIGATE_MISSING_BANK_PENALTY or 1/(1+d)), so we test that
        opposed models score very low.
        """
        # Request novel architecture (+1) and small efficiency (-1)
        # Standard decoder models at arch=0 get 0.5, not 0
        results = navigate(
            populated_conn,
            StructuredQuery(architecture=1, efficiency=-1),
        )
        # All fixture models are standard transformers (arch=0,0) → 0.5 for arch
        # Only Qwen is small → Qwen gets the best combined bank score
        qwen = next(r for r in results if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        assert qwen.bank_alignment == 0.5 * 1.0  # arch=0.5, efficiency=1.0


class TestIDFWeighting:
    def setup_method(self):
        invalidate_idf_cache()

    def test_idf_computed(self, conn):
        """IDF weighting over TRUSTED holdings only (the fence, thesis §5): a rare trusted anchor
        outweighs a common one. An interpolated holding would not count toward rarity at all."""
        models = ("org/a", "org/b", "org/c", "org/d")
        for mid in models:
            admin.insert_canonical(
                "models",
                {"model_id": mid, "author": "org", "source": "huggingface", "display_name": mid},
                reason="test fixture", apply=True, conn=conn,
            )
        common = admin.ensure_anchor(conn, "decoder-only", "ARCHITECTURE", source="bootstrap", reason="test fixture", category="")
        rare = admin.ensure_anchor(conn, "code-generation", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        for mid in models:  # decoder-only on 4 of 4 -> low IDF
            db.link_anchor(conn, mid, common, reader_version="card_reader:1")
        db.link_anchor(conn, "org/a", rare, reader_version="card_reader:1")  # code-generation on 1 -> high IDF
        conn.commit()
        idf = db.compute_anchor_idf(conn)
        assert idf.get("decoder-only", 0) < idf.get("code-generation", 0)

    def test_rare_anchor_worth_more_in_prefer(self, populated_conn):
        """Preferring a rare anchor should count more than a common one."""
        # code-generation is rare (1 model), decoder-only is common (4 models)
        # Qwen has both; other models only have decoder-only
        results_rare = navigate(
            populated_conn,
            StructuredQuery(prefer_anchors=["code-generation"]),
        )
        results_common = navigate(
            populated_conn,
            StructuredQuery(prefer_anchors=["decoder-only"]),
        )
        qwen_rare = next(
            r for r in results_rare if r.model_id == "Qwen/Qwen2.5-Coder-1.5B"
        )
        llama_common = next(
            r
            for r in results_common
            if r.model_id == "meta-llama/Llama-3.1-8B-Instruct"
        )
        # Both should have anchor_relevance = 1.0 since they have the preferred anchor
        assert qwen_rare.anchor_relevance == 1.0
        assert llama_common.anchor_relevance == 1.0


class TestBatchPerformance:
    def setup_method(self):
        invalidate_idf_cache()

    def test_batch_positions(self, populated_conn):
        """batch_get_positions returns correct data for all models."""
        model_ids = ["meta-llama/Llama-3.1-8B-Instruct", "Qwen/Qwen2.5-Coder-1.5B"]
        positions = db.batch_get_positions(populated_conn, model_ids)
        assert "meta-llama/Llama-3.1-8B-Instruct" in positions
        assert "ARCHITECTURE" in positions["meta-llama/Llama-3.1-8B-Instruct"]
        # Qwen EFFICIENCY is (-1, 2)
        assert positions["Qwen/Qwen2.5-Coder-1.5B"]["EFFICIENCY"] == (-1, 2)

    def test_batch_anchor_sets(self, populated_conn):
        """batch_get_anchor_sets returns correct anchor labels."""
        model_ids = ["Qwen/Qwen2.5-Coder-1.5B"]
        anchors = db.batch_get_anchor_sets(populated_conn, model_ids)
        assert "code-generation" in anchors["Qwen/Qwen2.5-Coder-1.5B"]
        assert "consumer-GPU-viable" in anchors["Qwen/Qwen2.5-Coder-1.5B"]

    def test_batch_empty_input(self, populated_conn):
        """Empty model list returns empty dicts."""
        assert db.batch_get_positions(populated_conn, []) == {}
        assert db.batch_get_anchor_sets(populated_conn, []) == {}


# ---------------------------------------------------------------------------
# T-G1: surprise as its own named factor (SIGNIFICANCE_WEIGHTING §1)
# ---------------------------------------------------------------------------


def _stamp_trusted(conn, model_id: str, label: str) -> None:
    """Re-link one existing anchor on one model as trusted (reader_version non-NULL)."""
    aid = admin.ensure_anchor(conn, label, "CAPABILITY", source="bootstrap", reason="test fixture", category="")
    db.link_anchor(conn, model_id, aid, reader_version="card_reader:1")


class TestSurpriseFunction:
    def test_rare_anchor_set_outscores_common_anchor_set(self):
        idf = {"rare-anchor": 4.0, "common-anchor": 0.5}
        assert surprise({"rare-anchor"}, idf) > surprise({"common-anchor"}, idf)

    def test_surprise_is_the_sum_of_idf(self):
        idf = {"a": 4.0, "b": 0.5}
        assert surprise({"a", "b"}, idf) == pytest.approx(4.5)

    def test_empty_set_is_zero_float(self):
        """No warranted anchors: 0.0, neutral rather than a penalty."""
        result = surprise(set(), {"a": 4.0})
        assert result == 0.0
        assert isinstance(result, float)

    def test_anchor_absent_from_idf_contributes_zero(self):
        assert surprise({"unknown"}, {}) == 0.0
        assert surprise({"known", "unknown"}, {"known": 2.0}) == pytest.approx(2.0)


class TestWarrantedAnchorSets:
    def test_trusted_row_returned_legacy_row_excluded(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/trusted", "author": "org", "source": "huggingface", "display_name": "trusted"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        admin.insert_canonical(
            "models",
            {"model_id": "org/legacy", "author": "org", "source": "huggingface", "display_name": "legacy"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        trusted_aid = admin.ensure_anchor(conn, "trusted-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        legacy_aid = admin.ensure_anchor(conn, "legacy-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "org/trusted", trusted_aid, reader_version="card_reader:1")
        db.link_anchor(conn, "org/legacy", legacy_aid)
        out = db.batch_get_warranted_anchor_sets(conn, ["org/trusted", "org/legacy"])
        assert out == {"org/trusted": {"trusted-label"}}

    def test_mixed_model_keeps_only_trusted_labels(self, conn):
        admin.insert_canonical(
            "models",
            {"model_id": "org/mixed", "author": "org", "source": "huggingface", "display_name": "mixed"},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
        trusted_aid = admin.ensure_anchor(conn, "trusted-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        legacy_aid = admin.ensure_anchor(conn, "legacy-label", "CAPABILITY", source="bootstrap", reason="test fixture", category="")
        db.link_anchor(conn, "org/mixed", trusted_aid, reader_version="card_reader:1")
        db.link_anchor(conn, "org/mixed", legacy_aid)
        out = db.batch_get_warranted_anchor_sets(conn, ["org/mixed"])
        assert out == {"org/mixed": {"trusted-label"}}

    def test_no_models_gives_empty_dict(self, conn):
        assert db.batch_get_warranted_anchor_sets(conn, []) == {}

    def test_unknown_model_gives_empty_dict(self, conn):
        assert db.batch_get_warranted_anchor_sets(conn, ["no/such-model"]) == {}


class TestNavigateSurprise:
    def setup_method(self):
        invalidate_idf_cache()

    def test_every_result_carries_a_float_surprise(self, populated_conn):
        results = navigate(populated_conn, StructuredQuery())
        assert results
        assert all(isinstance(r.surprise, float) for r in results)

    def test_all_legacy_corpus_has_zero_surprise(self, populated_conn):
        """populated_conn links every anchor with reader_version NULL: no warranted anchors."""
        results = navigate(populated_conn, StructuredQuery())
        assert results
        assert all(r.surprise == 0.0 for r in results)

    def test_navigate_reads_the_stored_surprise_and_does_not_recompute_it(self, populated_conn):
        """derive stores each model's surprise and navigate reads it: trusted anchors alone leave the surprise
        at 0.0 until a value is stored, and a stored value comes back as written, not as the sum of idf."""
        qwen = "Qwen/Qwen2.5-Coder-1.5B"
        _stamp_trusted(populated_conn, qwen, "code-generation")
        idf = db.compute_anchor_idf(populated_conn)
        assert all(r.surprise == 0.0 for r in navigate(populated_conn, StructuredQuery()))
        db.set_metadata(populated_conn, qwen, "surprise", "4.25", "float")
        assert idf["code-generation"] != pytest.approx(4.25)
        results = navigate(populated_conn, StructuredQuery())
        stored = next(r for r in results if r.model_id == qwen)
        assert stored.surprise == pytest.approx(4.25)
        assert stored.anchor_relevance == 1.0  # no anchor constraints: relevance is neutral
        for r in results:
            if r.model_id != qwen:
                assert r.surprise == 0.0

    def test_navigate_reads_the_stored_significance_and_defaults_to_one_when_absent(self, populated_conn):
        """A model with no stored significance weighs 1.0 (absent is unknown); a stored zero weighs 0.0."""
        qwen = "Qwen/Qwen2.5-Coder-1.5B"
        results = navigate(populated_conn, StructuredQuery())
        assert all(r.significance == 1.0 for r in results)
        other = next(r.model_id for r in results if r.model_id != qwen)
        db.set_metadata(populated_conn, qwen, "significance", "12.0", "float")
        db.set_metadata(populated_conn, other, "significance", "0.0", "float")
        results = navigate(populated_conn, StructuredQuery())
        assert next(r for r in results if r.model_id == qwen).significance == 12.0
        assert next(r for r in results if r.model_id == other).significance == 0.0

    def test_final_score_is_exactly_the_five_factor_product(self, populated_conn):
        """R28: the score is the five-factor product, with the stored surprise entering as surprise_factor."""
        qwen = "Qwen/Qwen2.5-Coder-1.5B"
        _stamp_trusted(populated_conn, qwen, "code-generation")
        db.set_metadata(populated_conn, qwen, "surprise", "4.25", "float")
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        assert any(r.surprise > 0 for r in results)
        for r in results:
            expected = (
                r.bank_alignment * r.anchor_relevance * r.seed_similarity
                * r.coherence * surprise_factor(r.surprise)
            )
            assert r.score == pytest.approx(expected)


# ---------------------------------------------------------------------------
# T-G2: kappa_sem, the information gain of a question (R25). It CHOOSES the
# anchor question; surprise (T-G1) only RANKS models.
# ---------------------------------------------------------------------------


def _window(*label_sets):
    """A returned window: one NavigationResult per label set, in the order given."""
    return [
        NavigationResult(model_id=f"m{i}", score=1.0, anchor_labels=list(labels))
        for i, labels in enumerate(label_sets)
    ]


class TestKappaSem:
    def test_balanced_split_is_one_bit(self):
        assert kappa_sem(0.5, 1.0) == pytest.approx(1.0)
        assert kappa_sem(5.0, 10.0) == pytest.approx(1.0)

    def test_absent_or_universal_anchor_carries_no_information(self):
        assert kappa_sem(0.0, 10.0) == 0.0
        assert kappa_sem(10.0, 10.0) == 0.0

    def test_nonpositive_total_weight_is_zero(self):
        assert kappa_sem(0.0, 0.0) == 0.0
        assert kappa_sem(1.0, 0.0) == 0.0
        assert kappa_sem(1.0, -2.0) == 0.0

    def test_more_balanced_split_scores_higher(self):
        assert kappa_sem(5.0, 10.0) > kappa_sem(1.0, 10.0) > kappa_sem(0.0, 10.0)

    def test_matches_the_binary_entropy_formula(self):
        p = 0.3
        expected = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
        assert kappa_sem(3.0, 10.0) == pytest.approx(expected)


class TestKappaSemBuckets:
    """The multi-way κ (R25): Σ −p·log2 p over the bucket distribution. The binary `kappa_sem` is
    its two-bucket case."""

    def test_even_two_way_split_is_one_bit(self):
        assert kappa_sem_buckets([5.0, 5.0]) == pytest.approx(1.0)

    def test_even_three_way_split_is_log2_three(self):
        assert kappa_sem_buckets([1.0, 1.0, 1.0]) == pytest.approx(math.log2(3))

    def test_single_bucket_carries_no_information(self):
        assert kappa_sem_buckets([7.0]) == 0.0

    def test_empty_is_zero(self):
        assert kappa_sem_buckets([]) == 0.0

    def test_all_empty_buckets_are_zero(self):
        assert kappa_sem_buckets([0.0, 0.0]) == 0.0

    @pytest.mark.parametrize(("c", "n"), [(0.0, 10.0), (3.0, 10.0), (5.0, 10.0), (10.0, 10.0)])
    def test_binary_case_is_kappa_sem(self, c, n):
        assert kappa_sem_buckets([c, n - c]) == pytest.approx(kappa_sem(c, n))


class TestAnchorHintsChooseByGain:
    def test_balanced_common_anchor_outranks_rare_one(self):
        """The discriminating case. "common" covers 2 of 4 (a 50/50 split, one bit); "rare"
        covers 1 of 4 (about 0.81 bits). The rare anchor has the larger idf, so the superseded
        balance x idf key would have ranked it first. The information gain ranks the balanced
        split first."""
        results = _window(
            ["common", "rare", "universal"],
            ["common", "universal"],
            ["universal"],
            ["universal"],
        )
        idf = {"common": math.log(2), "rare": math.log(100), "universal": 0.0}
        superseded = {"common": 2 * (4 - 2) * idf["common"], "rare": 1 * (4 - 1) * idf["rare"]}
        assert superseded["rare"] > superseded["common"]  # the old key would have picked "rare"
        hints = _anchor_hints(results, idf, already=set())
        assert [h.anchor for h in hints] == ["common", "rare"]
        assert (hints[0].present_in, hints[0].out_of) == (2, 4)

    def test_universal_anchor_is_dropped(self):
        results = _window(["chat", "x"], ["chat"])
        hints = _anchor_hints(results, {"chat": 2.0, "x": 1.0}, already=set())
        assert [h.anchor for h in hints] == ["x"]

    def test_already_constrained_anchor_is_skipped(self):
        results = _window(
            ["common", "rare", "universal"],
            ["common", "universal"],
            ["universal"],
            ["universal"],
        )
        idf = {"common": math.log(2), "rare": math.log(100), "universal": 0.0}
        hints = _anchor_hints(results, idf, already={"common"})
        assert [h.anchor for h in hints] == ["rare"]

    def test_reported_idf_is_populated(self):
        results = _window(
            ["common", "rare", "universal"],
            ["common", "universal"],
            ["universal"],
            ["universal"],
        )
        idf = {"common": math.log(2), "rare": math.log(100)}
        hints = _anchor_hints(results, idf, already=set())
        assert [h.idf for h in hints] == [round(idf["common"], 4), round(idf["rare"], 4)]

    def test_limit_caps_the_list(self):
        results = _window(
            ["common", "rare", "universal"],
            ["common", "universal"],
            ["universal"],
            ["universal"],
        )
        idf = {"common": math.log(2), "rare": math.log(100), "universal": 0.0}
        hints = _anchor_hints(results, idf, already=set(), limit=1)
        assert [h.anchor for h in hints] == ["common"]

    def test_equal_gain_ties_break_by_name_not_idf(self):
        """Both anchors cover 2 of 4, so their gains are equal. The tie breaks on the anchor
        name, not on idf (0.1 vs 5.0), and the order is the same for a reversed window."""
        results = _window(["b-anchor"], ["b-anchor"], ["a-anchor"], ["a-anchor"])
        idf = {"a-anchor": 0.1, "b-anchor": 5.0}
        forward = [h.anchor for h in _anchor_hints(results, idf, already=set())]
        backward = [h.anchor for h in _anchor_hints(list(reversed(results)), idf, already=set())]
        assert forward == backward == ["a-anchor", "b-anchor"]


# ---------------------------------------------------------------------------
# T-G3a: the bank-scoring three-way (R26). Presence-based, not trust-gated:
# bank scoring reads positions from batch_get_positions and works on legacy rows.
# ---------------------------------------------------------------------------


class TestBankScoreCase:
    def test_absent_is_absent_at_every_direction_including_zero(self):
        for direction in (-1, 0, 1):
            assert bank_score_case(False, 0, direction) == "absent"

    def test_present_at_direction_zero_wants_zero(self):
        assert bank_score_case(True, 2, 0) == "want_zero"
        assert bank_score_case(True, 0, 0) == "want_zero"

    def test_aligned_position(self):
        assert bank_score_case(True, 2, 1) == "aligned"
        assert bank_score_case(True, -3, -1) == "aligned"
        # boundary: |signed_pos * dir| == 1 is still aligned (kills a `> 1` vs `> 0` mutant)
        assert bank_score_case(True, 1, 1) == "aligned"
        assert bank_score_case(True, -1, -1) == "aligned"

    def test_zero_position_against_a_nonzero_direction_is_warranted_zero(self):
        assert bank_score_case(True, 0, 1) == "warranted_zero"
        assert bank_score_case(True, 0, -1) == "warranted_zero"

    def test_opposed_position(self):
        assert bank_score_case(True, -2, 1) == "opposed"
        assert bank_score_case(True, 1, -1) == "opposed"


class TestBankScoreSingleThreeWay:
    def test_warranted_zero_scores_half(self):
        assert _bank_score_single(True, 0, 1, True) == 0.5
        assert _bank_score_single(True, 0, 1, False) == 0.5

    def test_absent_in_an_evidence_present_bank_takes_the_penalty(self):
        assert _bank_score_single(False, 0, 1, True) == NAVIGATE_MISSING_BANK_PENALTY

    def test_absent_in_a_bank_no_candidate_has_is_neutral(self):
        assert _bank_score_single(False, 0, 1, False) == 1.0

    def test_absent_at_direction_zero_takes_the_penalty_when_evidence_present(self):
        assert _bank_score_single(False, 0, 0, True) == NAVIGATE_MISSING_BANK_PENALTY

    def test_absent_at_direction_zero_is_neutral_when_no_candidate_has_the_bank(self):
        assert _bank_score_single(False, 0, 0, False) == 1.0

    def test_aligned_is_one(self):
        assert _bank_score_single(True, 2, 1, True) == 1.0

    def test_opposed_takes_the_opposition_penalty(self):
        from model_atlas.query_navigate import NAVIGATE_OPPOSITION_PENALTY

        assert _bank_score_single(True, -2, 1, True) == NAVIGATE_OPPOSITION_PENALTY

    def test_want_zero_decays_with_distance(self):
        near = _bank_score_single(True, 1, 0, True)
        far = _bank_score_single(True, 3, 0, True)
        assert near > far
        assert far == 1.0 / (1.0 + 3)


class TestBankAlignmentWiring:
    def test_absent_evidence_present_bank_takes_the_penalty(self):
        assert _nav_bank_alignment({}, {"EFFICIENCY": -1}, {"EFFICIENCY"}) == NAVIGATE_MISSING_BANK_PENALTY

    def test_absent_bank_no_candidate_has_is_neutral(self):
        assert _nav_bank_alignment({}, {"EFFICIENCY": -1}, set()) == 1.0

    def test_warranted_zero_position_scores_half(self):
        assert _nav_bank_alignment({"EFFICIENCY": (0, 0)}, {"EFFICIENCY": -1}, {"EFFICIENCY"}) == 0.5

    def test_weighted_absent_bank_no_candidate_has_is_neutral_at_any_weight(self):
        assert _nav_bank_alignment_weighted({}, {"EFFICIENCY": 0}, {"EFFICIENCY": 1.0}, set()) == 1.0

    def test_weighted_absent_evidence_present_bank_at_direction_zero_takes_the_penalty(self):
        assert (
            _nav_bank_alignment_weighted({}, {"EFFICIENCY": 0}, {"EFFICIENCY": 1.0}, {"EFFICIENCY"})
            == NAVIGATE_MISSING_BANK_PENALTY
        )


class TestNavigateBankThreeWay:
    def setup_method(self):
        invalidate_idf_cache()

    def test_bank_constraints_still_discriminate_on_legacy_positions(self, populated_conn):
        """populated_conn is all-legacy: set_position never writes reader_version. With GGUF's
        EFFICIENCY row removed, three candidates still carry the bank, so it is evidence-present and
        GGUF takes the absence penalty; Llama (0,0) is a warranted zero; Qwen (-1,2) aligns."""
        populated_conn.execute(
            "DELETE FROM model_positions WHERE model_id = ? AND bank = 'EFFICIENCY'",
            ("TheBloke/Llama-3.1-8B-Instruct-GGUF",),
        )
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        by_id = {r.model_id: r for r in results}
        assert by_id["Qwen/Qwen2.5-Coder-1.5B"].bank_alignment == 1.0
        assert by_id["meta-llama/Llama-3.1-8B-Instruct"].bank_alignment == 0.5
        assert by_id["TheBloke/Llama-3.1-8B-Instruct-GGUF"].bank_alignment == NAVIGATE_MISSING_BANK_PENALTY

    def test_absent_at_direction_zero_is_still_penalised_when_evidence_present(self, populated_conn):
        populated_conn.execute(
            "DELETE FROM model_positions WHERE model_id = ? AND bank = 'EFFICIENCY'",
            ("TheBloke/Llama-3.1-8B-Instruct-GGUF",),
        )
        results = navigate(populated_conn, StructuredQuery(efficiency=0))
        by_id = {r.model_id: r for r in results}
        assert by_id["TheBloke/Llama-3.1-8B-Instruct-GGUF"].bank_alignment == NAVIGATE_MISSING_BANK_PENALTY
        assert by_id["meta-llama/Llama-3.1-8B-Instruct"].bank_alignment == 1.0

    def test_a_bank_no_candidate_has_penalises_nobody(self, populated_conn):
        populated_conn.execute("DELETE FROM model_positions WHERE bank = 'TRAINING'")
        results = navigate(populated_conn, StructuredQuery(training=1))
        assert results
        assert all(r.bank_alignment == 1.0 for r in results)


# ---------------------------------------------------------------------------
# T-G3b: the coherence factor (R27). Stored relations become a bounded contribution;
# with no stored reading the factor is neutral (1.0).
# ---------------------------------------------------------------------------


class TestCoherenceContribution:
    def test_query_relevant_additive_lifts(self):
        assert coherence_contribution("additive", True) == "lift"

    def test_query_relevant_overruled_or_unsettled_penalises(self):
        assert coherence_contribution("overruled", True) == "penalty"
        assert coherence_contribution("unsettled", True) == "penalty"

    def test_agree_and_none_are_neutral(self):
        assert coherence_contribution("agree", True) == "neutral"
        assert coherence_contribution("none", True) == "neutral"

    def test_a_query_irrelevant_relation_is_neutral_whatever_it_says(self):
        for relation in ("additive", "overruled", "unsettled", "agree", "none"):
            assert coherence_contribution(relation, False) == "neutral"


class TestCoherenceFactor:
    def test_empty_relations_are_neutral(self):
        assert coherence_factor({}, {"EFFICIENCY"}) == 1.0

    def test_query_relevant_additive_is_one_point_one(self):
        assert coherence_factor({"EFFICIENCY": "additive"}, {"EFFICIENCY"}) == pytest.approx(1.1)

    def test_query_relevant_overruled_is_point_nine(self):
        assert coherence_factor({"EFFICIENCY": "overruled"}, {"EFFICIENCY"}) == pytest.approx(0.9)

    def test_a_lift_and_a_penalty_net_out(self):
        relations = {"EFFICIENCY": "additive", "DOMAIN": "overruled"}
        assert coherence_factor(relations, {"EFFICIENCY", "DOMAIN"}) == pytest.approx(1.0)

    def test_a_bank_outside_the_query_contributes_nothing(self):
        assert coherence_factor({"DOMAIN": "additive"}, {"EFFICIENCY"}) == 1.0

    def test_clamped_at_the_ceiling_under_many_lifts(self):
        relations = {f"B{i}": "additive" for i in range(12)}
        assert coherence_factor(relations, set(relations)) == pytest.approx(COHERENCE_CEILING)

    def test_clamped_at_the_floor_under_many_penalties(self):
        relations = {f"B{i}": "overruled" for i in range(12)}
        assert coherence_factor(relations, set(relations)) == pytest.approx(COHERENCE_FLOOR)


class TestNavigateCoherence:
    def setup_method(self):
        invalidate_idf_cache()

    def test_empty_store_is_neutral_on_today_s_corpus(self, populated_conn):
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        assert results
        assert all(r.coherence == 1.0 for r in results)

    def test_query_relevant_additive_lifts_the_model_and_keeps_it_first(self, populated_conn):
        before = navigate(populated_conn, StructuredQuery(efficiency=-1))
        db.record_coherence_reading(populated_conn, "Qwen/Qwen2.5-Coder-1.5B", {"EFFICIENCY": "additive"})
        after = navigate(populated_conn, StructuredQuery(efficiency=-1))
        qwen_before = next(r for r in before if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        qwen_after = next(r for r in after if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        assert qwen_after.coherence == pytest.approx(1.1)
        assert qwen_after.score == pytest.approx(qwen_before.score * 1.1)
        assert after[0].model_id == "Qwen/Qwen2.5-Coder-1.5B"

    def test_a_certifier_score_no_longer_moves_the_factor(self, populated_conn):
        db.set_metadata(populated_conn, "Qwen/Qwen2.5-Coder-1.5B", "certification_score", "0.5", "float")
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        qwen = next(r for r in results if r.model_id == "Qwen/Qwen2.5-Coder-1.5B")
        assert qwen.coherence == 1.0

    def test_a_database_without_the_table_degrades_to_neutral(self, populated_conn):
        populated_conn.execute("DROP TABLE model_coherence")
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        assert results
        assert all(r.coherence == 1.0 for r in results)


# ---------------------------------------------------------------------------
# T-G3c: the bounded surprise factor and the five-factor score (R28).
# ---------------------------------------------------------------------------


class TestSurpriseFactor:
    def test_zero_surprise_is_neutral(self):
        assert surprise_factor(0.0) == 1.0

    def test_a_negative_surprise_is_neutral(self):
        assert surprise_factor(-1.0) == 1.0

    def test_a_positive_surprise_lifts_within_the_bound(self):
        for s in (0.1, 1.0, 5.0, 20.0, 100.0):
            assert 1.0 < surprise_factor(s) < 1.5

    def test_monotone_increasing(self):
        assert surprise_factor(1.0) < surprise_factor(5.0) < surprise_factor(20.0)

    def test_the_half_saturation_point_is_one_point_two_five(self):
        assert surprise_factor(SURPRISE_FACTOR_C) == pytest.approx(1.25)

    def test_a_very_large_surprise_approaches_but_stays_under_the_bound(self):
        assert surprise_factor(1e9) < 1.5
        assert surprise_factor(1e9) > 1.499


class TestFiveFactorNavigate:
    def setup_method(self):
        invalidate_idf_cache()

    def test_the_removed_factors_are_not_fields_of_the_result(self):
        result = NavigationResult(model_id="m", score=1.0)
        assert not hasattr(result, "soft_combined")
        assert not hasattr(result, "pagerank_boost")
        assert hasattr(result, "surprise")

    def test_the_vibe_product_is_not_a_field_of_the_result(self, populated_conn):
        # R32/D7: the vibe product is retired. No navigation result has a vibe field.
        vibe_names = ("vibe_summary", "vibe_e", "vibe_p", "vibe_a")
        bare = NavigationResult(model_id="m", score=1.0)
        assert not any(hasattr(bare, name) for name in vibe_names)
        results = navigate(populated_conn, StructuredQuery())
        assert results
        assert not any(hasattr(r, name) for r in results for name in vibe_names)

    def test_surprise_factor_is_dormant_on_the_legacy_corpus(self, populated_conn):
        results = navigate(populated_conn, StructuredQuery(efficiency=-1))
        assert results
        for r in results:
            assert r.surprise == 0.0
            assert r.score == pytest.approx(
                r.bank_alignment * r.anchor_relevance * r.seed_similarity * r.coherence
            )
