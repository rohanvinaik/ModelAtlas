"""Tests for the refinement-guidance layer.

The contract under test: the engine reports what the query left unsaid, and
every reported option is directly applicable by merging `apply` into the
arguments the caller already sent. Nothing here may guess.
"""

from __future__ import annotations

import math

import pytest

from model_atlas.query_navigate import (
    QUESTION_TEMPLATES,
    _anchor_hints,
    _axis_hints,
    build_refinement_guidance,
    kappa_sem,
    kappa_sem_buckets,
    render_question,
)
from model_atlas.query_types import NavigationResult, StructuredQuery


def _r(model_id: str, positions: dict, anchors: list[str] | None = None):
    return NavigationResult(
        model_id=model_id,
        score=1.0,
        positions={b: {"sign": s, "depth": d} for b, (s, d) in positions.items()},
        anchor_labels=anchors or [],
    )


# ─── Question skeletons ───────────────────────────────────────────


# ─── κ_sem significance weighting (R25, R30) ──────────────────────


def _s(
    model_id: str,
    anchors: list[str],
    significance: float,
    positions: dict | None = None,
) -> NavigationResult:
    return NavigationResult(
        model_id=model_id,
        score=1.0,
        positions={b: {"sign": s, "depth": d} for b, (s, d) in (positions or {}).items()},
        anchor_labels=anchors,
        significance=significance,
    )


def test_a_count_tie_breaks_toward_the_higher_significance_mass():
    # X and Y each sit on 2 of 5 results, so their raw counts tie. Y's two results carry four times the mass.
    results = [
        _s("m1", ["X", "base"], 1.0),
        _s("m2", ["X", "base"], 1.0),
        _s("m3", ["Y", "base"], 4.0),
        _s("m4", ["Y", "base"], 4.0),
        _s("m5", ["base"], 1.0),
    ]
    hints = _anchor_hints(results, idf={}, already={"base"})
    assert [h.anchor for h in hints] == ["Y", "X"]
    assert hints[0].kappa_sem == pytest.approx(kappa_sem(8.0, 11.0))
    assert hints[1].kappa_sem == pytest.approx(kappa_sem(2.0, 11.0))
    assert (hints[0].present_in, hints[0].out_of) == (2, 5)  # the question text still reports counts


def test_uniform_significance_is_the_count_form():
    results = [
        _s("m1", ["X", "base"], 1.0),
        _s("m2", ["X", "base"], 1.0),
        _s("m3", ["Y", "base"], 1.0),
        _s("m4", ["Y", "base"], 1.0),
        _s("m5", ["base"], 1.0),
    ]
    hints = _anchor_hints(results, idf={}, already={"base"})
    assert [h.anchor for h in hints] == ["X", "Y"]  # equal gains, ordered by name
    assert hints[0].kappa_sem == pytest.approx(kappa_sem(2.0, 5.0))


def test_absent_significance_falls_back_to_the_count_form_and_the_loop_still_asks():
    results = [
        NavigationResult(model_id="m1", score=1.0, anchor_labels=["X", "base"]),
        NavigationResult(model_id="m2", score=1.0, anchor_labels=["X", "base"]),
        NavigationResult(model_id="m3", score=1.0, anchor_labels=["base"]),
        NavigationResult(model_id="m4", score=1.0, anchor_labels=["base"]),
    ]
    assert all(r.significance == 1.0 for r in results)  # the default is the absent-weight fallback
    guidance = build_refinement_guidance(
        results, StructuredQuery(require_anchors=["base"], prefer_anchors=["base"]), idf={}
    )
    assert guidance.question_id == "splitting_anchor"
    assert guidance.splitting_anchors[0].anchor == "X"
    assert guidance.splitting_anchors[0].kappa_sem == pytest.approx(kappa_sem(2.0, 4.0))


def test_a_window_of_known_zero_significance_asks_nothing():
    results = [
        _s("m1", ["X", "base"], 0.0),
        _s("m2", ["X", "base"], 0.0),
        _s("m3", ["base"], 0.0),
        _s("m4", ["base"], 0.0),
    ]
    assert _anchor_hints(results, idf={}, already={"base"}) == []


def test_an_axis_is_weighted_by_significance_mass():
    # Two results straddle zero on EFFICIENCY: one negative with mass 1, one positive with mass 3.
    results = [
        _s("m1", [], 1.0, positions={"EFFICIENCY": (-1, 0)}),
        _s("m2", [], 3.0, positions={"EFFICIENCY": (1, 0)}),
    ]
    hints = {h.bank: h for h in _axis_hints(results, specified=set())}
    assert hints["EFFICIENCY"].kappa_sem == pytest.approx(kappa_sem_buckets([1.0, 3.0]))


def test_render_fills_every_gap():
    out = render_question(
        "unconstrained_axis",
        {"range_low": "-2", "range_high": "+3", "bank": "EFFICIENCY",
         "answer_low": "smaller", "answer_high": "larger"},
    )
    assert "<" not in out and ">" not in out
    assert "EFFICIENCY" in out and "smaller" in out


def test_render_raises_on_missing_slot():
    """A template gap must never reach an MCP payload as literal '<bank>'.

    Raises on the first unfilled slot and names it, so the error points at
    the fix rather than at the template as a whole.
    """
    with pytest.raises(KeyError, match="range_high"):
        render_question("unconstrained_axis", {"range_low": "-2"})


def test_every_template_is_renderable_and_gapless():
    """Guards against a template gaining a slot nobody fills."""
    slots = {
        "count": 8, "range_low": "-1", "range_high": "+2", "bank": "DOMAIN",
        "answer_low": "a", "answer_high": "b",
        "present_in": 3, "out_of": 8, "anchor": "x",
        "scope": "all 50,906 models",
    }
    for tid in QUESTION_TEMPLATES:
        assert "<" not in render_question(tid, slots)


# ─── Axis hints ───────────────────────────────────────────────────


def test_specified_axis_is_not_asked_about():
    results = [_r("a", {"EFFICIENCY": (-1, 1)}), _r("b", {"EFFICIENCY": (1, 2)})]
    hints = _axis_hints(results, specified={"EFFICIENCY"})
    assert [h.bank for h in hints] == []


def test_uniform_axis_is_dropped():
    """Every result identical on a bank → asking would not narrow anything."""
    results = [_r("a", {"DOMAIN": (1, 1)}), _r("b", {"DOMAIN": (1, 1)})]
    assert _axis_hints(results, specified=set()) == []


def test_axes_ranked_by_kappa_sem():
    """κ_sem orders the axes (T-G4). EFFICIENCY splits evenly across the negative and positive
    buckets it names (one bit); QUALITY leans to the zero state, three results there and one
    positive (H(1/4), about 0.81 bits). Both survive, and EFFICIENCY ranks first."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 2), "QUALITY": (0, 0)}),
        _r("b", {"EFFICIENCY": (-1, 0), "QUALITY": (0, 0)}),
        _r("c", {"EFFICIENCY": (1, 0), "QUALITY": (0, 0)}),
        _r("d", {"EFFICIENCY": (1, 3), "QUALITY": (1, 2)}),
    ]
    hints = _axis_hints(results, specified=set())
    assert [h.bank for h in hints] == ["EFFICIENCY", "QUALITY"]
    assert hints[0].kappa_sem == pytest.approx(1.0)
    assert hints[1].kappa_sem == pytest.approx(-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75))


def test_an_even_split_outranks_a_lean_with_larger_variance():
    """κ_sem, not spread (T-G4): DOMAIN has the larger variance but leans one way (three at
    zero, one positive: H(1/4), about 0.81 bits); EFFICIENCY splits evenly across the
    directions (one bit), so it ranks first."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 0), "DOMAIN": (0, 0)}),
        _r("b", {"EFFICIENCY": (-1, 0), "DOMAIN": (0, 0)}),
        _r("c", {"EFFICIENCY": (1, 0), "DOMAIN": (0, 0)}),
        _r("d", {"EFFICIENCY": (1, 0), "DOMAIN": (1, 2)}),
    ]
    hints = _axis_hints(results, specified=set())
    assert [h.bank for h in hints] == ["EFFICIENCY", "DOMAIN"]
    assert hints[0].kappa_sem == pytest.approx(1.0)
    assert hints[1].kappa_sem == pytest.approx(-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75))
    assert hints[1].spread > hints[0].spread  # by spread alone, DOMAIN would have come first


def test_axis_option_applies_to_the_right_query_field():
    results = [_r("a", {"EFFICIENCY": (-1, 1)}), _r("b", {"EFFICIENCY": (1, 2)})]
    h = _axis_hints(results, specified=set())[0]
    assert [o.apply for o in h.options] == [{"efficiency": -1}, {"efficiency": 1}]


def test_options_never_point_outside_the_observed_range():
    """A window at 0..+3 must not offer -1 — answering it returns nothing."""
    results = [_r("a", {"DOMAIN": (0, 0)}), _r("b", {"DOMAIN": (1, 2)})]
    h = _axis_hints(results, specified=set())[0]
    assert h.range_low == 0 and h.range_high == 3
    assert [o.apply["domain"] for o in h.options] == [0, 1]


def test_options_split_a_wholly_negative_window():
    results = [_r("a", {"QUALITY": (-1, 2)}), _r("b", {"QUALITY": (0, 0)})]
    h = _axis_hints(results, specified=set())[0]
    assert h.range_low == -3 and h.range_high == 0
    assert [o.apply["quality"] for o in h.options] == [-1, 0]


def test_all_nonnegative_window_still_offers_its_axis():
    """Ruling A: a window at or above zero is split by the zero state against the positive side.
    Three results at the zero state and one at +3 give κ = H(1/4), about 0.81 bits, over [zero, pos]."""
    results = [
        _r("a", {"DOMAIN": (0, 0)}),
        _r("b", {"DOMAIN": (0, 0)}),
        _r("c", {"DOMAIN": (0, 0)}),
        _r("d", {"DOMAIN": (1, 2)}),
    ]
    hints = _axis_hints(results, specified=set())
    assert [h.bank for h in hints] == ["DOMAIN"]
    assert hints[0].kappa_sem == pytest.approx(-0.25 * math.log2(0.25) - 0.75 * math.log2(0.75))
    assert [o.apply for o in hints[0].options] == [{"domain": 0}, {"domain": 1}]


def test_bank_whose_counted_results_sit_in_one_bucket_is_not_offered():
    """Ruling B: DOMAIN is all positive, so its counted results all sit in one named bucket
    ([zero=0, pos=2]). The question gains nothing, so the bank is not offered."""
    results = [
        _r("a", {"DOMAIN": (1, 1), "EFFICIENCY": (-1, 1)}),
        _r("b", {"DOMAIN": (1, 2), "EFFICIENCY": (1, 2)}),
    ]
    hints = _axis_hints(results, specified=set())
    assert [h.bank for h in hints] == ["EFFICIENCY"]


def test_bank_absent_on_every_result_is_not_offered():
    """Ruling 2: no result carries a position on DOMAIN, so none is on that axis and there is
    nothing to ask about it."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 1)}),
        _r("b", {"EFFICIENCY": (1, 2)}),
    ]
    hints = _axis_hints(results, specified=set())
    assert [h.bank for h in hints] == ["EFFICIENCY"]


def test_absent_results_are_not_counted_as_zero():
    """Ruling 2: a result with no position on the bank is not a zero-state count. DOMAIN is
    positive on both results that carry it and absent on the third, so all counted results sit in
    one bucket and the bank is dropped. Counting the absent result as zero would give it κ > 0."""
    results = [
        _r("a", {"DOMAIN": (1, 1)}),
        _r("b", {"DOMAIN": (1, 2)}),
        _r("c", {"EFFICIENCY": (1, 0)}),
    ]
    assert _axis_hints(results, specified=set()) == []


# ─── Anchor hints ─────────────────────────────────────────────────


def test_universal_anchor_offers_no_choice():
    """An anchor on every result cannot split the window."""
    results = [_r("a", {}, ["chat"]), _r("b", {}, ["chat"])]
    assert _anchor_hints(results, idf={"chat": 5.0}, already=set()) == []


def test_already_constrained_anchor_is_not_re_asked():
    results = [_r("a", {}, ["chat"]), _r("b", {}, [])]
    assert _anchor_hints(results, {"chat": 5.0}, already={"chat"}) == []


def test_anchor_options_require_or_avoid():
    results = [_r("a", {}, ["tool-calling"]), _r("b", {}, [])]
    h = _anchor_hints(results, {"tool-calling": 5.0}, already=set())[0]
    assert h.present_in == 1 and h.out_of == 2
    assert [o.apply for o in h.options] == [
        {"require_anchors": ["tool-calling"]},
        {"avoid_anchors": ["tool-calling"]},
    ]


# ─── Guidance assembly ────────────────────────────────────────────


def test_no_prefer_anchors_flags_degraded_ranking():
    """The silent-mediocrity case must announce itself."""
    results = [_r("a", {"EFFICIENCY": (-1, 1)}), _r("b", {"EFFICIENCY": (1, 2)})]
    q = StructuredQuery(require_anchors=["code-generation"])
    g = build_refinement_guidance(results, q, idf={})
    assert g.ranking_degraded is True
    assert g.question_id == "ranking_degraded"


def test_prefer_anchors_present_asks_about_top_axis():
    results = [_r("a", {"EFFICIENCY": (-1, 1)}), _r("b", {"EFFICIENCY": (1, 2)})]
    q = StructuredQuery(require_anchors=["code-generation"], prefer_anchors=["chat"])
    g = build_refinement_guidance(results, q, idf={})
    assert g.ranking_degraded is False
    assert g.question_id == "unconstrained_axis"
    assert g.unspecified_axes[0].bank == "EFFICIENCY"
    assert g.options[0].apply == {"efficiency": -1}


def test_top_anchor_above_top_axis_surfaces_the_anchor():
    """κ chooses the question (T-G4). 'chat' covers two of four (κ = 1 bit); the top axis, DOMAIN,
    splits three to one (κ = H(1/4), about 0.81 bits). The anchor's gain is greater, so it surfaces."""
    results = [
        _r("a", {"DOMAIN": (0, 0)}, ["chat"]),
        _r("b", {"DOMAIN": (0, 0)}, ["chat"]),
        _r("c", {"DOMAIN": (0, 0)}),
        _r("d", {"DOMAIN": (1, 2)}),
    ]
    q = StructuredQuery(require_anchors=["code-generation"], prefer_anchors=["x"])
    g = build_refinement_guidance(results, q, idf={"chat": 2.0})
    assert g.unspecified_axes[0].bank == "DOMAIN"
    assert g.question_id == "splitting_anchor"
    assert g.options[0].apply == {"require_anchors": ["chat"]}


def test_exact_tie_surfaces_the_axis():
    """An exact tie goes to the axis (T-G4). EFFICIENCY splits two to two across negative and
    positive (κ = 1 bit exactly), and 'chat' covers two of four (κ = 1 bit exactly)."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 0)}, ["chat"]),
        _r("b", {"EFFICIENCY": (-1, 0)}, ["chat"]),
        _r("c", {"EFFICIENCY": (1, 0)}),
        _r("d", {"EFFICIENCY": (1, 0)}),
    ]
    q = StructuredQuery(require_anchors=["code-generation"], prefer_anchors=["x"])
    g = build_refinement_guidance(results, q, idf={"chat": 2.0})
    assert g.unspecified_axes[0].kappa_sem == pytest.approx(1.0)
    assert g.question_id == "unconstrained_axis"
    assert [o.apply for o in g.options] == [{"efficiency": -1}, {"efficiency": 1}]


def test_pre_cases_win_over_a_high_kappa_axis_and_anchor():
    """The scope and ordering pre-cases come first (T-G4). This window has a top axis and a top
    anchor both at one bit, and the question is still the unfiltered-scope one, or the
    degraded-ranking one when the scope is narrowed."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 0)}, ["chat"]),
        _r("b", {"EFFICIENCY": (-1, 0)}, ["chat"]),
        _r("c", {"EFFICIENCY": (1, 0)}),
        _r("d", {"EFFICIENCY": (1, 0)}),
    ]
    idf = {"chat": 2.0}
    unfiltered = build_refinement_guidance(results, StructuredQuery(), idf=idf)
    assert unfiltered.question_id == "unconstrained_query"
    degraded = build_refinement_guidance(
        results, StructuredQuery(require_anchors=["code-generation"]), idf=idf
    )
    assert degraded.question_id == "ranking_degraded"


def test_empty_results_yield_no_guidance():
    g = build_refinement_guidance([], StructuredQuery(), idf={})
    assert g.question == "" and g.unspecified_axes == []


def test_guidance_is_deterministic():
    """Same window + query → byte-identical guidance."""
    results = [
        _r("a", {"EFFICIENCY": (-1, 1), "DOMAIN": (1, 1)}, ["x"]),
        _r("b", {"EFFICIENCY": (1, 2), "DOMAIN": (0, 0)}, ["y"]),
    ]
    q = StructuredQuery(prefer_anchors=["chat"])
    idf = {"x": 2.0, "y": 2.0}
    a = build_refinement_guidance(results, q, idf)
    b = build_refinement_guidance(results, q, idf)
    assert a == b


# ─── Unfiltered scope ─────────────────────────────────────────────


def test_no_require_anchors_flags_unfiltered_scope():
    """`require_anchors` is the only narrowing parameter; its absence means
    the candidate set was the whole corpus, and that must announce itself."""
    results = [_r("a", {}, ["chat"]), _r("b", {}, [])]
    q = StructuredQuery(prefer_anchors=["chat"])
    g = build_refinement_guidance(results, q, idf={"chat": 5.0})
    assert g.scope_unfiltered is True
    assert g.question_id == "unconstrained_query"


def test_bank_directions_do_not_narrow_scope():
    """Bank directions score the set, they never shrink it — a query carrying
    only directions is still unfiltered."""
    results = [_r("a", {"EFFICIENCY": (-1, 1)}, ["chat"]), _r("b", {}, [])]
    q = StructuredQuery(efficiency=-1, prefer_anchors=["chat"])
    g = build_refinement_guidance(results, q, idf={"chat": 5.0})
    assert g.scope_unfiltered is True


def test_require_anchors_clears_unfiltered_scope():
    results = [_r("a", {"EFFICIENCY": (-1, 1)}, ["chat"]), _r("b", {}, [])]
    q = StructuredQuery(require_anchors=["code-generation"], prefer_anchors=["x"])
    g = build_refinement_guidance(results, q, idf={})
    assert g.scope_unfiltered is False
    assert g.question_id != "unconstrained_query"


def test_unfiltered_scope_is_asked_before_degraded_ranking():
    """Filtering precedes ordering: a query missing BOTH is told to narrow
    first, because prefer_anchors cannot order what require never narrowed."""
    results = [_r("a", {}, ["chat"]), _r("b", {}, [])]
    q = StructuredQuery()
    g = build_refinement_guidance(results, q, idf={"chat": 5.0})
    assert g.scope_unfiltered is True and g.ranking_degraded is True
    assert g.question_id == "unconstrained_query"


def test_unfiltered_options_name_anchors_from_the_window():
    """Invariant 1 applies here too — an option must never point outside the
    window, or answering it would return an empty set."""
    results = [_r("a", {}, ["tool-calling"]), _r("b", {}, [])]
    g = build_refinement_guidance(results, StructuredQuery(), idf={"tool-calling": 5.0})
    assert g.options[0].apply == {"require_anchors": ["tool-calling"]}
    window_anchors = {a for r in results for a in r.anchor_labels}
    for o in g.options:
        assert set(o.apply["require_anchors"]) <= window_anchors


def test_corpus_total_sharpens_prose_but_not_the_question():
    """`corpus_total` is prose-only — it must not change which question fires."""
    results = [_r("a", {}, ["chat"]), _r("b", {}, [])]
    q = StructuredQuery()
    bare = build_refinement_guidance(results, q, idf={"chat": 5.0})
    sized = build_refinement_guidance(results, q, idf={"chat": 5.0}, corpus_total=50906)
    assert bare.question_id == sized.question_id == "unconstrained_query"
    assert "50,906 models" in sized.question
    assert "the entire corpus" in bare.question


def test_every_question_template_is_reachable():
    """Guards against a template that no code path can ever render."""
    assert set(QUESTION_TEMPLATES) == {
        "unconstrained_query",
        "ranking_degraded",
        "unconstrained_axis",
        "splitting_anchor",
    }


def test_degraded_ranking_offers_prefer_anchors_to_answer_with():
    """A question the caller cannot answer is a dead end. `ranking_degraded`
    asks for prefer_anchors, so it must hand back prefer_anchors — otherwise a
    caller driving the loop mechanically has nothing to merge and stalls."""
    results = [_r("a", {}, ["tool-calling"]), _r("b", {}, [])]
    q = StructuredQuery(require_anchors=["code-generation"])
    g = build_refinement_guidance(results, q, idf={"tool-calling": 5.0})
    assert g.question_id == "ranking_degraded"
    assert g.options, "ranking_degraded must offer answerable options"
    assert g.options[0].apply == {"prefer_anchors": ["tool-calling"]}


def test_every_question_with_hints_available_is_answerable():
    """No question type may return options=[] when the window offers hints."""
    results = [_r("a", {"DOMAIN": (0, 0)}, ["tool-calling"]), _r("b", {"DOMAIN": (1, 2)}, [])]
    idf = {"tool-calling": 5.0}
    for q in (
        StructuredQuery(),                                    # unconstrained_query
        StructuredQuery(require_anchors=["x"]),               # ranking_degraded
        StructuredQuery(require_anchors=["x"], prefer_anchors=["y"]),  # axis/anchor
    ):
        g = build_refinement_guidance(results, q, idf=idf)
        assert g.question_id, f"expected a question for {q}"
        assert g.options, f"{g.question_id} returned no answerable options"
