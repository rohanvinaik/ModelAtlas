"""Tests for the bank-weight helpers of the navigate scoring layer.

The v0.4.1 soft-signal helpers (submodular combine, PMI, rare boost, absence bonus,
MMR, mechanical fraction, mode weights) were removed with the R28 cleanup, together
with their tests. What remains is the per-bank weighting and the bank-alignment
product that consumes it.
"""

from __future__ import annotations

from model_atlas.query_navigate import (
    _apply_bank_weights,
    _nav_bank_alignment_weighted,
)


# ─── Bank weights (pure, no DB) ───────────────────────────────────


def test_apply_bank_weights_none_returns_ones():
    """No override → every active bank gets weight 1.0 (default)."""
    dirs = {"CAPABILITY": 1, "EFFICIENCY": -1}
    out = _apply_bank_weights(dirs, None)
    assert out == {"CAPABILITY": 1.0, "EFFICIENCY": 1.0}


def test_apply_bank_weights_neutralize_renormalizes():
    """Zero on one bank → its factor becomes 0; the other renormalizes
    to preserve total mass (N_active / active_mass scaling)."""
    dirs = {"CAPABILITY": 1, "EFFICIENCY": -1, "QUALITY": 1}
    out = _apply_bank_weights(dirs, {"QUALITY": 0.0})
    assert out["QUALITY"] == 0.0
    # active = 2 banks each at raw 1.0, active_mass = 2, scale = 2/2 = 1
    assert out["CAPABILITY"] == 1.0
    assert out["EFFICIENCY"] == 1.0


def test_apply_bank_weights_amplify_renormalizes():
    """Weight of 2 on one bank; others stay 1. Renormalized so total = N."""
    dirs = {"CAPABILITY": 1, "EFFICIENCY": -1}
    out = _apply_bank_weights(dirs, {"CAPABILITY": 2.0})
    # raw = {C:2, E:1}, active_mass=3, active_count=2, scale=2/3
    assert abs(out["CAPABILITY"] - 2 * (2 / 3)) < 1e-9
    assert abs(out["EFFICIENCY"] - 1 * (2 / 3)) < 1e-9
    # Sum of weights equals active_count (mass preserved)
    assert abs(sum(out.values()) - 2.0) < 1e-9


def test_apply_bank_weights_all_zero_returns_ones():
    """If ALL banks are neutralized, fall back to defaults — otherwise
    the score collapses to 1.0 for every candidate."""
    dirs = {"CAPABILITY": 1, "EFFICIENCY": -1}
    out = _apply_bank_weights(dirs, {"CAPABILITY": 0.0, "EFFICIENCY": 0.0})
    assert out == {"CAPABILITY": 1.0, "EFFICIENCY": 1.0}


def test_nav_bank_alignment_weighted_zero_weight_neutralizes(conn):
    """Bank with weight 0 → its factor is 1.0 (no contribution)."""
    positions = {"CAPABILITY": (-1, 2)}  # opposed to query direction
    dirs = {"CAPABILITY": 1}
    # Full weight → Monty Hall penalty applies
    with_weight = _nav_bank_alignment_weighted(positions, dirs, {"CAPABILITY": 1.0}, {"CAPABILITY"})
    without_weight = _nav_bank_alignment_weighted(positions, dirs, {"CAPABILITY": 0.0}, {"CAPABILITY"})
    assert without_weight == 1.0
    assert with_weight < 1.0  # penalty applied
