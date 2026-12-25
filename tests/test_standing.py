"""Tests for model_atlas.standing: weakest and accepts."""

from __future__ import annotations

import pytest

from model_atlas.standing import Resolution, Standing, Status, accepts, weakest


def test_weakest_is_the_minimum_rank() -> None:
    statuses = [Status.KNOWN, Status.INTERPOLATED, Status.PROPOSED]
    assert weakest(statuses) == Status.PROPOSED


def test_weakest_of_known_only_is_known() -> None:
    assert weakest([Status.KNOWN, Status.KNOWN]) == Status.KNOWN


def test_weakest_of_empty_is_known() -> None:
    assert weakest([]) == Status.KNOWN


def test_weakest_rejects_a_non_status() -> None:
    with pytest.raises(ValueError):
        weakest(["x"])  # type: ignore[list-item]


def test_accepts_known_when_known_is_allowed() -> None:
    s = Standing(Status.KNOWN, Resolution.RESOLVED)
    assert accepts(s, frozenset({Status.KNOWN})) is True


def test_accepts_rejects_interpolated_when_only_known_is_allowed() -> None:
    s = Standing(Status.INTERPOLATED, Resolution.RESOLVED)
    assert accepts(s, frozenset({Status.KNOWN})) is False


def test_accepts_rejects_proposed_even_when_allowed() -> None:
    s = Standing(Status.PROPOSED, Resolution.RESOLVED)
    allow = frozenset({Status.KNOWN, Status.INTERPOLATED, Status.PROPOSED})
    assert accepts(s, allow) is False


def test_accepts_rejects_unresolved_under_default_require_resolved() -> None:
    s = Standing(Status.KNOWN, Resolution.UNRESOLVED)
    assert accepts(s, frozenset({Status.KNOWN})) is False


def test_accepts_interpolated_when_interpolated_is_allowed() -> None:
    s = Standing(Status.INTERPOLATED, Resolution.RESOLVED)
    allow = frozenset({Status.KNOWN, Status.INTERPOLATED})
    assert accepts(s, allow) is True
