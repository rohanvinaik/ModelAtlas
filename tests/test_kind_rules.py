"""Tests for model_atlas.kinds.rules: classification and the kind reading."""

from __future__ import annotations

import itertools

import pytest

from model_atlas.kinds.rules import (
    Censor,
    Conflict,
    Fact,
    KindReading,
    Presumption,
    apply_kind,
    classify_predicate,
)
from model_atlas.standing import Resolution, Status


@pytest.mark.parametrize(
    "has_stated, stated_forbidden, has_presumed, presumed_forbidden, expected",
    [
        # A stated value wins; a forbidden stated value is kept and named as censored.
        (True, True, True, True, "stated_censored"),
        (True, True, True, False, "stated_censored"),
        (True, True, False, True, "stated_censored"),
        (True, True, False, False, "stated_censored"),
        (True, False, True, True, "stated"),
        (True, False, True, False, "stated"),
        (True, False, False, True, "stated"),
        (True, False, False, False, "stated"),
        # No stated value: a presumed value holds unless a censor forbids it.
        (False, True, True, True, "presumed_censored"),
        (False, False, True, True, "presumed_censored"),
        (False, True, True, False, "presumed"),
        (False, False, True, False, "presumed"),
        # Neither stated nor presumed: absent, whatever the censor bools say.
        (False, True, False, True, "absent"),
        (False, False, False, True, "absent"),
        (False, True, False, False, "absent"),
        (False, False, False, False, "absent"),
    ],
)
def test_classify_predicate_truth_table(
    has_stated: bool,
    stated_forbidden: bool,
    has_presumed: bool,
    presumed_forbidden: bool,
    expected: str,
) -> None:
    assert (
        classify_predicate(has_stated, stated_forbidden, has_presumed, presumed_forbidden)
        == expected
    )


def test_presumption_fires_interpolated_when_predicate_is_unstated() -> None:
    reading = apply_kind({}, [Presumption("p", "a", "kind-A")], [])
    assert reading == KindReading(
        facts={"p": Fact("a", Status.INTERPOLATED, Resolution.RESOLVED, "kind-A")},
        conflicts=(),
    )


def test_stated_fact_suppresses_the_presumption_without_conflict() -> None:
    reading = apply_kind({"p": "b"}, [Presumption("p", "a", "kind-A")], [])
    assert reading == KindReading(
        facts={"p": Fact("b", Status.KNOWN, Resolution.RESOLVED, "stated")},
        conflicts=(),
    )


def test_stated_value_hitting_a_censor_is_kept_proposed_and_conflicting() -> None:
    reading = apply_kind({"p": "a"}, [], [Censor("p", "a", "kind-C")])
    assert reading == KindReading(
        facts={"p": Fact("a", Status.PROPOSED, Resolution.CONFLICTING, "stated")},
        conflicts=(Conflict("p", "a", "kind-C"),),
    )


def test_presumed_value_hitting_a_censor_is_suppressed_with_a_conflict() -> None:
    reading = apply_kind(
        {}, [Presumption("p", "a", "kind-A")], [Censor("p", "a", "kind-C")]
    )
    assert reading == KindReading(facts={}, conflicts=(Conflict("p", "a", "kind-C"),))


def test_censor_with_no_match_has_no_effect() -> None:
    censors = [Censor("p", "z", "kind-C"), Censor("q", "a", "kind-D")]
    reading = apply_kind({}, [Presumption("p", "a", "kind-A")], censors)
    assert reading == KindReading(
        facts={"p": Fact("a", Status.INTERPOLATED, Resolution.RESOLVED, "kind-A")},
        conflicts=(),
    )


def test_duplicate_predicate_with_differing_values_is_malformed() -> None:
    presumptions = [Presumption("p", "a", "kind-A"), Presumption("p", "b", "kind-B")]
    for order in itertools.permutations(presumptions):
        with pytest.raises(ValueError) as info:
            apply_kind({}, list(order), [])
        assert str(info.value) == (
            "malformed kind: predicate 'p' has conflicting presumed values ['a', 'b']"
        )


def test_error_names_the_smallest_malformed_predicate_for_any_input_order() -> None:
    presumptions = [
        Presumption("q", "x", "kind-A"),
        Presumption("q", "y", "kind-B"),
        Presumption("p", "a", "kind-A"),
        Presumption("p", "b", "kind-B"),
    ]
    for order in itertools.permutations(presumptions):
        with pytest.raises(ValueError) as info:
            apply_kind({}, list(order), [])
        assert str(info.value) == (
            "malformed kind: predicate 'p' has conflicting presumed values ['a', 'b']"
        )


def test_shuffled_censor_order_gives_identical_conflicts() -> None:
    stated = {"p": "a", "q": "b"}
    censors = [
        Censor("p", "a", "kind-C1"),
        Censor("q", "b", "kind-C2"),
        Censor("p", "a", "kind-C3"),
    ]
    readings = [
        apply_kind(stated, [], list(order))
        for order in itertools.permutations(censors)
    ]
    assert readings[0].conflicts == (
        Conflict("p", "a", "kind-C1"),
        Conflict("p", "a", "kind-C3"),
        Conflict("q", "b", "kind-C2"),
    )
    assert all(reading == readings[0] for reading in readings)


def test_presumptions_agreeing_on_value_keep_every_provenance_in_one_fact() -> None:
    presumptions = [Presumption("p", "a", "kind-B"), Presumption("p", "a", "kind-A")]
    for order in itertools.permutations(presumptions):
        reading = apply_kind({}, list(order), [])
        assert reading == KindReading(
            facts={
                "p": Fact("a", Status.INTERPOLATED, Resolution.RESOLVED, "kind-A; kind-B")
            },
            conflicts=(),
        )


def test_malformed_kind_is_rejected_even_when_a_stated_value_overrides_it() -> None:
    presumptions = [Presumption("p", "a", "kind-A"), Presumption("p", "b", "kind-B")]
    with pytest.raises(ValueError, match="malformed kind: predicate 'p'"):
        apply_kind({"p": "a"}, presumptions, [])


def test_identical_censors_record_one_conflict() -> None:
    censors = [Censor("p", "a", "kind-C"), Censor("p", "a", "kind-C")]
    reading = apply_kind({"p": "a"}, [], censors)
    assert reading.conflicts == (Conflict("p", "a", "kind-C"),)


def test_censored_presumption_does_not_apply_when_a_stated_value_holds() -> None:
    reading = apply_kind(
        {"p": "b"}, [Presumption("p", "a", "kind-A")], [Censor("p", "a", "kind-C")]
    )
    assert reading == KindReading(
        facts={"p": Fact("b", Status.KNOWN, Resolution.RESOLVED, "stated")},
        conflicts=(),
    )
