"""Tests for model_atlas.cell: the GSE four-state truth table."""

from __future__ import annotations

from model_atlas.cell import (
    NEG,
    POS,
    SILENT,
    ZERO,
    entropy_bits,
    intersect,
    is_conflict,
    is_decided,
    is_residual,
    sign_of,
    start,
)


def test_start_bipolar_is_all_four_states() -> None:
    assert start(True) == 15


def test_start_unipolar_has_no_negative_pole() -> None:
    assert start(False) == 13


def test_bipolar_narrowed_to_pos_is_decided_plus_one() -> None:
    cell = intersect(start(True), POS)
    assert cell == POS
    assert is_decided(cell) is True
    assert sign_of(cell) == 1


def test_bipolar_narrowed_to_neg_is_decided_minus_one() -> None:
    cell = intersect(start(True), NEG)
    assert is_decided(cell) is True
    assert sign_of(cell) == -1


def test_bipolar_narrowed_to_zero_is_decided_zero() -> None:
    cell = intersect(start(True), ZERO)
    assert is_decided(cell) is True
    assert sign_of(cell) == 0


def test_unipolar_narrowed_to_neg_is_a_conflict() -> None:
    cell = intersect(start(False), NEG)
    assert cell == 0
    assert is_conflict(cell) is True
    assert sign_of(cell) is None


def test_two_states_remaining_is_residual() -> None:
    cell = POS | ZERO
    assert is_residual(cell) is True
    assert is_decided(cell) is False
    assert sign_of(cell) is None


def test_silent_alone_is_decided_with_no_sign() -> None:
    assert is_decided(SILENT) is True
    assert sign_of(SILENT) is None


def test_entropy_bits_sums_log2_of_popcount() -> None:
    assert entropy_bits([POS, POS | ZERO, 15]) == 0.0 + 1.0 + 2.0


def test_entropy_bits_of_nothing_is_zero() -> None:
    assert entropy_bits([]) == 0.0


def test_entropy_bits_conflict_contributes_zero() -> None:
    assert entropy_bits([0]) == 0.0
