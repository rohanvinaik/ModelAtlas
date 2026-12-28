"""Tests for the cross-bank decomposition (T-C1, R10/R19/R21), the presence measures, the
self-excluded spread (T-C2a), and the four-way coherence reading built on them (T-C2b).

`presence_state` is the pure decision. The readers and `decompose` run on the in-memory
`conn` fixture. A legacy position (reader_version NULL) is not trusted evidence, so an
all-legacy model decomposes to all "absent"; the trusted cases stamp a reader_version first.
"""

from __future__ import annotations

import math
from itertools import product

import pytest

from model_atlas import admin, db
from model_atlas.cell import NEG, POS, SILENT, ZERO
from model_atlas.contract import Bank
from model_atlas.cross_bank_coherence import (
    BankCell,
    BankDecomposition,
    _sign_to_mask,
    coherence_reading,
    coherence_readings,
    coherence_relation,
    config_surprise,
    corpus_patterns,
    decompose,
    known_signed_seeds,
    present_by_bank,
    presence_pattern,
    presence_state,
    spread_expected,
)
from model_atlas.db_queries import batch_get_position_cells, batch_get_position_signals
from model_atlas.graph import ModelGraph


def _stamp(conn, model_id, bank):
    """Mint a trusted position: a non-NULL reader_version (T-A3)."""
    conn.execute(
        "UPDATE model_positions SET reader_version = 'card_reader:1' "
        "WHERE model_id = ? AND bank = ?",
        (model_id, bank),
    )


def _cell(conn, model_id, bank, layer, mask, warrant):
    """One position cell, written through the sanctioned insert (as test_cell_storage does)."""
    admin.insert_canonical(
        table="model_position_cells",
        row={
            "model_id": model_id,
            "bank": bank,
            "layer": layer,
            "mask": format(mask, "x"),
            "warrant": warrant,
            "reader_version": "card_reader:1",
        },
        reason="test cell",
        apply=True,
        conn=conn,
    )


# ── presence_state: the pure decision ─────────────────────────────────


def test_an_untrusted_position_is_absent_whatever_else_it_says():
    assert presence_state(False, POS, False, "known") == "absent"
    assert presence_state(False, 0, True, "") == "absent"


def test_low_confidence_is_no_opinion():
    assert presence_state(True, POS, True, "known") == "no_opinion"


def test_an_empty_mask_is_conflict():
    assert presence_state(True, 0, False, "known") == "conflict"


def test_a_residual_mask_is_unsettled():
    assert presence_state(True, POS | NEG, False, "known") == "unsettled"


def test_silent_is_silent():
    assert presence_state(True, SILENT, False, "known") == "silent"


def test_zero_is_zero():
    assert presence_state(True, ZERO, False, "known") == "zero"


def test_a_decided_positive_cell_is_known_or_interpolated_by_its_layer():
    assert presence_state(True, POS, False, "known") == "known"
    assert presence_state(True, POS, False, "interpolated") == "interpolated"


def test_a_decided_negative_cell_is_known_or_interpolated_by_its_layer():
    assert presence_state(True, NEG, False, "known") == "known"
    assert presence_state(True, NEG, False, "interpolated") == "interpolated"


def test_a_stray_mask_is_conflict_not_present():
    """Only a decided POS or NEG is present; any other unexpected mask reads conflict."""
    assert presence_state(True, 16, False, "known") == "conflict"
    assert presence_state(True, -1, False, "known") == "conflict"


# ── the fallback mask from a sign ─────────────────────────────────────


@pytest.mark.parametrize("sign,mask", [(1, POS), (-1, NEG), (0, ZERO)])
def test_a_sign_maps_to_its_fallback_mask(sign, mask):
    assert _sign_to_mask(sign) == mask


# ── batch_get_position_signals / batch_get_position_cells ─────────────


def test_position_signals_round_trip_with_their_reader_version(conn):
    conn.execute(
        "INSERT INTO models (model_id, author, source, display_name) VALUES (?, ?, ?, ?)",
        ("m", "", "huggingface", "m"),
    )
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, NULL, ?, 0.4, '', 'interpolated', 'resolved')""",
        ("m", "CAPABILITY", -1, 2, db.ZERO_STATES["CAPABILITY"]),
    )
    _stamp(conn, "m", "CAPABILITY")
    conn.execute(
        """INSERT INTO model_positions
               (model_id, bank, path_sign, path_depth, path_nodes, zero_state,
                confidence, evidence, status, resolution)
           VALUES (?, ?, ?, ?, NULL, ?, 1.0, '', 'known', 'resolved')""",
        ("m", "EFFICIENCY", 0, 0, db.ZERO_STATES["EFFICIENCY"]),
    )
    assert batch_get_position_signals(conn, ["m"]) == {
        "m": {
            "CAPABILITY": (-1, 2, 0.4, "interpolated", "card_reader:1"),
            "EFFICIENCY": (0, 0, 1.0, "known", None),
        }
    }


def test_the_readers_return_nothing_for_no_models_or_unknown_ones(conn):
    assert batch_get_position_signals(conn, []) == {}
    assert batch_get_position_cells(conn, []) == {}
    assert batch_get_position_signals(conn, ["nobody"]) == {}
    assert batch_get_position_cells(conn, ["nobody"]) == {}


def test_a_cell_round_trips_its_layer_and_warrant(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _cell(conn, "m", "EFFICIENCY", "interpolated", ZERO | SILENT, '["card_reader:1"]')
    assert batch_get_position_cells(conn, ["m"]) == {
        "m": {"EFFICIENCY": (ZERO | SILENT, "interpolated", '["card_reader:1"]')}
    }


@pytest.mark.parametrize(
    "mask", [POS, NEG, ZERO, SILENT, POS | NEG, POS | NEG | ZERO | SILENT]
)
def test_a_cell_mask_round_trips_through_its_hex_storage(conn, mask):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _cell(conn, "m", "QUALITY", "known", mask, "[]")
    assert batch_get_position_cells(conn, ["m"]) == {"m": {"QUALITY": (mask, "known", "[]")}}


def test_the_known_layer_wins_over_interpolated_for_one_bank(conn):
    """Both insertion orders are written, so the result cannot depend on which came first."""
    admin.insert_canonical(
        "models",
        {"model_id": "a", "author": "", "source": "huggingface", "display_name": "a"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "b", "author": "", "source": "huggingface", "display_name": "b"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _cell(conn, "a", "QUALITY", "interpolated", POS, "[]")
    _cell(conn, "a", "QUALITY", "known", NEG, '["known"]')
    _cell(conn, "b", "QUALITY", "known", NEG, '["known"]')
    _cell(conn, "b", "QUALITY", "interpolated", POS, "[]")
    assert batch_get_position_cells(conn, ["a", "b"]) == {
        "a": {"QUALITY": (NEG, "known", '["known"]')},
        "b": {"QUALITY": (NEG, "known", '["known"]')},
    }


def test_a_null_warrant_reads_as_the_empty_string(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.execute(
        "INSERT INTO model_position_cells (model_id, bank, layer, mask, warrant) "
        "VALUES ('m', 'QUALITY', 'known', '1', NULL)"
    )
    assert batch_get_position_cells(conn, ["m"]) == {"m": {"QUALITY": (POS, "known", "")}}


# ── decompose ─────────────────────────────────────────────────────────


def test_every_bank_gets_a_cell_even_on_an_empty_model(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    d = decompose(conn, "m")
    assert d.model_id == "m"
    assert set(d.cells) == {b.value for b in Bank}
    assert len(d.cells) == 8
    for bank, cell in d.cells.items():
        assert cell.bank == bank
        assert cell.presence == "absent"
        assert cell.anchors == ()


def test_a_model_with_only_legacy_positions_is_absent_in_every_bank(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "EFFICIENCY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "QUALITY",
            "path_sign": -1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    d = decompose(conn, "m")
    assert {c.presence for c in d.cells.values()} == {"absent"}
    assert d.cells["EFFICIENCY"] == BankCell(
        bank="EFFICIENCY",
        presence="absent",
        sign=0,
        depth=0,
        confidence=0.0,
        layer="",
        anchors=(),
        warrant="",
    )


def test_a_trusted_position_with_its_cell_reads_presence_sign_depth_layer_and_warrant(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 0.9,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "QUALITY")
    _cell(conn, "m", "QUALITY", "known", POS, '["card_reader:1"]')
    assert decompose(conn, "m").cells["QUALITY"] == BankCell(
        bank="QUALITY",
        presence="known",
        sign=1,
        depth=2,
        confidence=0.9,
        layer="known",
        anchors=(),
        warrant='["card_reader:1"]',
    )


def test_the_cell_layer_wins_over_the_position_status(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "QUALITY")
    _cell(conn, "m", "QUALITY", "interpolated", POS, "[]")
    cell = decompose(conn, "m").cells["QUALITY"]
    assert (cell.presence, cell.layer) == ("interpolated", "interpolated")


def test_a_trusted_position_with_no_cell_reads_its_sign_as_mask_and_its_status_as_layer(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "LINEAGE",
            "path_sign": -1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "LINEAGE")
    assert decompose(conn, "m").cells["LINEAGE"] == BankCell(
        bank="LINEAGE",
        presence="known",
        sign=-1,
        depth=1,
        confidence=1.0,
        layer="known",
        anchors=(),
        warrant="",
    )


def test_a_stamped_interpolated_position_is_not_evidence_so_its_bank_reads_absent(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "LINEAGE",
            "path_sign": -1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "interpolated",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "LINEAGE")
    _cell(conn, "m", "LINEAGE", "interpolated", NEG, "[]")
    assert decompose(conn, "m").cells["LINEAGE"] == BankCell(
        bank="LINEAGE",
        presence="absent",
        sign=0,
        depth=0,
        confidence=0.0,
        layer="",
        anchors=(),
        warrant="",
    )


def test_a_trusted_zero_sign_with_no_cell_reads_zero(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "DOMAIN",
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("DOMAIN", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "DOMAIN")
    cell = decompose(conn, "m").cells["DOMAIN"]
    assert (cell.presence, cell.sign, cell.depth, cell.layer) == ("zero", 0, 0, "known")


@pytest.mark.parametrize(
    "confidence,presence",
    [(0.0, "no_opinion"), (0.05, "no_opinion"), (0.06, "known")],
)
def test_a_trusted_position_at_or_under_the_confidence_floor_reads_no_opinion(
    conn, confidence, presence
):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "TRAINING",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": confidence,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "TRAINING")
    cell = decompose(conn, "m").cells["TRAINING"]
    assert cell.presence == presence
    assert (cell.sign, cell.depth, cell.confidence) == (1, 1, confidence)


# ── the presence measures: hand-built decompositions ──────────────────
#
# present_by_bank, presence_pattern, corpus_patterns and config_surprise are pure structure over
# BankDecomposition, so the fixtures are built directly: all eight banks, the unnamed ones absent.


def _decomp(model_id: str, presences: dict[str, str]) -> BankDecomposition:
    cells = {
        bank: BankCell(
            bank=bank,
            presence=presences.get(bank, "absent"),
            sign=0,
            depth=0,
            confidence=0.0,
            layer="",
            anchors=(),
            warrant="",
        )
        for bank in (b.value for b in Bank)
    }
    return BankDecomposition(model_id=model_id, cells=cells)


# ── present_by_bank: which cells seed a bank ──────────────────────────


def test_only_a_known_or_interpolated_cell_seeds_its_bank():
    decomps = {
        "m1": _decomp("m1", {"QUALITY": "known", "LINEAGE": "interpolated"}),
        "m2": _decomp(
            "m2",
            {
                "QUALITY": "zero",
                "LINEAGE": "silent",
                "DOMAIN": "unsettled",
                "TRAINING": "no_opinion",
                "CAPABILITY": "conflict",
            },
        ),
    }
    assert present_by_bank(decomps) == {"QUALITY": {"m1"}, "LINEAGE": {"m1"}}


def test_present_by_bank_groups_the_model_ids_under_their_bank():
    decomps = {
        "m1": _decomp("m1", {"QUALITY": "known"}),
        "m2": _decomp("m2", {"QUALITY": "interpolated", "DOMAIN": "known"}),
        "m3": _decomp("m3", {"DOMAIN": "known"}),
    }
    assert present_by_bank(decomps) == {"QUALITY": {"m1", "m2"}, "DOMAIN": {"m2", "m3"}}


def test_an_all_absent_corpus_seeds_no_bank():
    decomps = {"m1": _decomp("m1", {}), "m2": _decomp("m2", {})}
    assert present_by_bank(decomps) == {}
    assert present_by_bank({}) == {}


# ── presence_pattern: the eight-bank key ──────────────────────────────


def test_a_presence_pattern_has_eight_entries_in_bank_order():
    d = _decomp("m", {"LINEAGE": "interpolated", "QUALITY": "known", "TRAINING": "zero"})
    assert len(presence_pattern(d)) == 8
    assert presence_pattern(d) == (False, False, False, False, True, False, True, False)


def test_a_presence_pattern_is_true_exactly_at_the_present_banks():
    order = [b.value for b in Bank]
    d = _decomp("m", {"ARCHITECTURE": "known", "TRAINING": "interpolated", "DOMAIN": "unsettled"})
    pattern = presence_pattern(d)
    present = [order[i] for i, is_present in enumerate(pattern) if is_present]
    assert present == ["ARCHITECTURE", "TRAINING"]


def test_all_known_is_all_true_and_no_cell_present_is_all_false():
    assert presence_pattern(_decomp("m", {b.value: "known" for b in Bank})) == (True,) * 8
    assert presence_pattern(_decomp("m", {})) == (False,) * 8


# ── corpus_patterns: frequencies and the total ────────────────────────


def test_identical_presence_patterns_are_counted_together():
    decomps = {
        "m1": _decomp("m1", {"QUALITY": "known"}),
        "m2": _decomp("m2", {"QUALITY": "interpolated"}),
        "m3": _decomp("m3", {"LINEAGE": "known"}),
    }
    counts, total = corpus_patterns(decomps)
    quality_pattern = presence_pattern(decomps["m1"])
    lineage_pattern = presence_pattern(decomps["m3"])
    assert counts == {quality_pattern: 2, lineage_pattern: 1}
    assert total == 3


def test_the_total_is_the_model_count_and_an_empty_corpus_counts_nothing():
    decomps = {f"m{i}": _decomp(f"m{i}", {}) for i in range(5)}
    counts, total = corpus_patterns(decomps)
    assert total == 5
    assert counts == {(False,) * 8: 5}
    assert corpus_patterns({}) == ({}, 0)


# ── config_surprise: −log P(pattern | corpus) ─────────────────────────


def test_an_unseen_pattern_has_no_surprise():
    counts = {(True,) + (False,) * 7: 3}
    assert config_surprise((False,) * 8, counts, 3) == 0.0


def test_an_empty_corpus_has_no_surprise():
    assert config_surprise((True,) + (False,) * 7, {}, 0) == 0.0


def test_a_pattern_in_half_the_corpus_has_surprise_minus_log_one_half():
    common = (True,) + (False,) * 7
    counts = {common: 2, (False,) * 7 + (True,): 1, (False,) * 8: 1}
    assert config_surprise(common, counts, 4) == pytest.approx(-math.log(0.5))


def test_a_rarer_pattern_is_more_surprising_than_a_common_one():
    common = (True,) + (False,) * 7
    rare = (False,) * 7 + (True,)
    counts = {common: 2, rare: 1, (False,) * 8: 1}
    assert config_surprise(rare, counts, 4) > config_surprise(common, counts, 4)
    assert config_surprise(rare, counts, 4) == pytest.approx(-math.log(0.25))


def test_corpus_patterns_feed_config_surprise_so_the_rarer_configuration_reads_larger():
    decomps = {
        "m1": _decomp("m1", {"QUALITY": "known"}),
        "m2": _decomp("m2", {"QUALITY": "known"}),
        "m3": _decomp("m3", {"LINEAGE": "known"}),
        "m4": _decomp("m4", {}),
    }
    counts, total = corpus_patterns(decomps)
    common = presence_pattern(decomps["m1"])
    rare = presence_pattern(decomps["m3"])
    assert config_surprise(common, counts, total) == pytest.approx(-math.log(0.5))
    assert config_surprise(rare, counts, total) == pytest.approx(-math.log(0.25))


# ── spread_expected: the self-excluded, source-tracking field (R22) ───


def _graph(edges: list[tuple[str, str, float]], kinds: dict[str, str]) -> ModelGraph:
    """An undirected ModelGraph: each (a, b, weight) edge is stored in both directions, as
    build_graph stores membership and anchor edges. `kinds` names every node and its kind."""
    adjacency: dict[str, dict[str, float]] = {}
    for a, b, w in edges:
        adjacency.setdefault(a, {})[b] = w
        adjacency.setdefault(b, {})[a] = w
    return ModelGraph(nodes=frozenset(kinds), adjacency=adjacency, node_kind=dict(kinds))


def test_a_model_whose_only_path_runs_through_a_non_present_neighbour_gets_no_expected():
    """The bounce-back case. Only A seeds B. A's seed reaches X at 0.7 and returns to A, but it
    carries origin A, so A gets no expected-B. X, a non-seed neighbour, gets A's origin at 0.7."""
    graph = _graph([("A", "X", 1.0)], {"A": "model", "X": "model"})
    result = spread_expected(graph, {"B": {"A"}})
    assert "A" not in result
    assert set(result) == {"X"}
    assert result["X"]["B"] == pytest.approx(0.7)


def test_a_present_neighbour_of_the_neighbour_reaches_the_model_from_its_own_origin():
    graph = _graph(
        [("A", "X", 1.0), ("C", "X", 1.0)],
        {"A": "model", "X": "model", "C": "model"},
    )
    result = spread_expected(graph, {"B": {"A", "C"}})
    assert set(result) == {"A", "C", "X"}
    assert result["A"]["B"] == pytest.approx(0.49)  # C's origin, through X: 0.7 * 0.7
    assert result["C"]["B"] == pytest.approx(0.49)  # A's origin, through X
    assert result["X"]["B"] == pytest.approx(0.7)   # either seed, one hop


def test_a_present_model_gets_expected_from_a_present_neighbour_but_not_from_itself():
    graph = _graph([("A", "X", 1.0)], {"A": "model", "X": "model"})
    result = spread_expected(graph, {"B": {"A", "X"}})
    assert set(result) == {"A", "X"}
    assert result["A"]["B"] == pytest.approx(0.7)  # X's origin
    assert result["X"]["B"] == pytest.approx(0.7)  # A's origin


def test_a_non_seed_neighbour_of_a_present_model_gets_a_positive_expected():
    graph = _graph([("P", "N", 1.0)], {"P": "model", "N": "model"})
    result = spread_expected(graph, {"B": {"P"}})
    assert set(result) == {"N"}
    assert result["N"]["B"] == pytest.approx(0.7)


def test_the_edge_weight_scales_the_contribution_by_w_over_w_max():
    graph = _graph(
        [("P", "N1", 1.0), ("P", "N2", 0.5)],
        {"P": "model", "N1": "model", "N2": "model"},
    )
    result = spread_expected(graph, {"B": {"P"}})
    assert "P" not in result
    assert result["N1"]["B"] == pytest.approx(0.7)   # w / w_max = 1.0
    assert result["N2"]["B"] == pytest.approx(0.35)  # w / w_max = 0.5


def test_a_path_under_the_threshold_contributes_nothing():
    graph = _graph(
        [("P", "N1", 1.0), ("P", "N2", 0.2), ("P", "N3", 0.25)],
        {"P": "model", "N1": "model", "N2": "model", "N3": "model"},
    )
    result = spread_expected(graph, {"B": {"P"}})
    assert result["N1"]["B"] == pytest.approx(0.7)
    assert "N2" not in result                         # 0.7 * 0.2 = 0.14, under 0.15
    assert result["N3"]["B"] == pytest.approx(0.175)  # 0.7 * 0.25 = 0.175, over 0.15


def test_max_depth_stops_a_long_path_before_the_threshold_does():
    names = ["P", "N1", "N2", "N3", "N4"]
    graph = _graph(
        [("P", "N1", 1.0), ("N1", "N2", 1.0), ("N2", "N3", 1.0), ("N3", "N4", 1.0)],
        {name: "model" for name in names},
    )
    result = spread_expected(graph, {"B": {"P"}})
    assert result["N3"]["B"] == pytest.approx(0.7**3)  # three hops
    assert "N4" not in result                          # four hops: cut by max_depth=3
    deeper = spread_expected(graph, {"B": {"P"}}, max_depth=4)
    assert deeper["N4"]["B"] == pytest.approx(0.7**4)  # 0.2401, still over the threshold


def test_only_model_nodes_get_an_expected_entry():
    graph = _graph(
        [
            ("M1", "org:Acme", 1.0),
            ("M2", "org:Acme", 1.0),
            ("M1", "anchor:X", 1.0),
            ("M2", "anchor:X", 1.0),
        ],
        {"M1": "model", "M2": "model", "org:Acme": "org", "anchor:X": "anchor"},
    )
    result = spread_expected(graph, {"B": {"M1"}})
    assert set(result) == {"M2"}
    assert result["M2"]["B"] == pytest.approx(0.49)  # M1 -> org or anchor -> M2: 0.7 * 0.7


def test_an_empty_seed_set_contributes_nothing():
    graph = _graph([("P", "N", 1.0)], {"P": "model", "N": "model"})
    assert spread_expected(graph, {"B": set()}) == {}
    result = spread_expected(graph, {"B": set(), "Q": {"P"}})
    assert set(result) == {"N"}
    assert set(result["N"]) == {"Q"}


def test_each_bank_is_spread_separately_and_excludes_its_own_seed():
    graph = _graph([("P", "N", 1.0)], {"P": "model", "N": "model"})
    result = spread_expected(graph, {"B": {"P"}, "Q": {"N"}})
    assert set(result) == {"N", "P"}
    assert result["N"]["B"] == pytest.approx(0.7)  # P's B-seed reaches N
    assert "Q" not in result["N"]                  # N's own Q-seed never returns to N
    assert result["P"]["Q"] == pytest.approx(0.7)  # N's Q-seed reaches P
    assert "B" not in result["P"]                  # P's own B-seed never returns to P


def test_expected_is_the_best_origin_not_a_sum():
    graph = _graph(
        [("P1", "N", 1.0), ("P2", "N", 1.0)],
        {"P1": "model", "P2": "model", "N": "model"},
    )
    result = spread_expected(graph, {"B": {"P1", "P2"}})
    assert result["N"]["B"] == pytest.approx(0.7)  # the best single origin, not 1.4
    assert result["P1"]["B"] == pytest.approx(0.49)  # P2's origin, through N
    assert result["P2"]["B"] == pytest.approx(0.49)  # P1's origin, through N


# ── the coherence reading (T-C2b): hand-built signed decompositions ───


def _signed(model_id: str, cells: dict[str, tuple[str, int]]) -> BankDecomposition:
    """A BankDecomposition whose named banks carry (presence, sign); every other bank is absent."""

    def cell_for(bank: str) -> BankCell:
        presence, sign = cells.get(bank, ("absent", 0))
        return BankCell(
            bank=bank,
            presence=presence,
            sign=sign,
            depth=0,
            confidence=0.0,
            layer="",
            anchors=(),
            warrant="",
        )

    return BankDecomposition(
        model_id=model_id, cells={b.value: cell_for(b.value) for b in Bank}
    )


# ── coherence_relation: the four-way relation, every branch (R19/R23) ─


def test_a_bank_the_model_does_not_assert_is_none_whatever_the_neighbourhood():
    assert coherence_relation(False, True, True, False, True) == "none"
    assert coherence_relation(False, False, False, True, False) == "none"
    assert coherence_relation(False, True, True, True, True) == "none"


def test_a_present_bank_with_a_silent_neighbourhood_is_additive():
    assert coherence_relation(True, True, False, False, True) == "additive"
    assert coherence_relation(True, False, False, False, False) == "additive"


def test_a_neighbourhood_with_the_same_sign_agrees_for_either_sign_and_either_layer():
    assert coherence_relation(True, True, True, False, True) == "agree"    # both +, own known
    assert coherence_relation(True, True, True, False, False) == "agree"   # both +, own interpolated
    assert coherence_relation(True, False, False, True, True) == "agree"   # both -, own known
    assert coherence_relation(True, False, False, True, False) == "agree"  # both -, own interpolated


def test_an_opposite_sign_neighbourhood_overrules_an_interpolated_own_position():
    assert coherence_relation(True, True, False, True, False) == "overruled"   # own +, known -
    assert coherence_relation(True, False, True, False, False) == "overruled"  # own -, known +


def test_an_opposite_sign_neighbourhood_leaves_a_known_own_position_unsettled():
    assert coherence_relation(True, True, False, True, True) == "unsettled"
    assert coherence_relation(True, False, True, False, True) == "unsettled"


def test_a_neighbourhood_split_both_ways_is_unsettled_whatever_own_is():
    for own_positive in (True, False):
        for own_known in (True, False):
            assert coherence_relation(True, own_positive, True, True, own_known) == "unsettled"


def test_coherence_relation_returns_one_of_the_five_relations_for_every_input():
    relations = {"none", "additive", "agree", "overruled", "unsettled"}
    for args in product((False, True), repeat=5):
        assert coherence_relation(*args) in relations


# ── known_signed_seeds: only known present cells seed, split by sign ──


def test_only_a_known_present_cell_seeds_and_it_seeds_by_its_sign():
    decomps = {
        "m1": _signed("m1", {"LINEAGE": ("known", 1), "DOMAIN": ("known", 1)}),
        "m2": _signed("m2", {"LINEAGE": ("known", -1)}),
        "m3": _signed("m3", {"DOMAIN": ("known", -1)}),
    }
    pos, neg = known_signed_seeds(decomps)
    assert pos == {"LINEAGE": {"m1"}, "DOMAIN": {"m1"}}
    assert neg == {"LINEAGE": {"m2"}, "DOMAIN": {"m3"}}


def test_an_interpolated_zero_absent_or_unsettled_cell_does_not_seed():
    decomps = {
        "m1": _signed(
            "m1",
            {
                "QUALITY": ("interpolated", 1),
                "TRAINING": ("interpolated", -1),
                "CAPABILITY": ("zero", 0),
                "EFFICIENCY": ("unsettled", 1),
                "COMPATIBILITY": ("no_opinion", 1),
            },
        ),
    }
    assert known_signed_seeds(decomps) == ({}, {})


def test_the_empty_corpus_seeds_nothing():
    assert known_signed_seeds({}) == ({}, {})


# ── coherence_reading: one model's relations and its carried surprise ─


def test_a_model_reads_each_bank_against_its_known_neighbourhood():
    decomp = _signed(
        "m",
        {
            "QUALITY": ("known", 1),
            "LINEAGE": ("known", 1),
            "DOMAIN": ("interpolated", 1),
        },
    )
    reading = coherence_reading(
        decomp,
        expected_pos={"QUALITY": 0.7, "TRAINING": 0.3},  # TRAINING: not asserted, so none
        expected_neg={"DOMAIN": 0.5},
        surprise=1.25,
    )
    assert reading.model_id == "m"
    assert reading.config_surprise == 1.25
    assert reading.relations == {
        "ARCHITECTURE": "none",
        "CAPABILITY": "none",
        "EFFICIENCY": "none",
        "COMPATIBILITY": "none",
        "LINEAGE": "additive",   # a standout: no known neighbourhood
        "DOMAIN": "overruled",   # interpolated own against a known opposite neighbourhood
        "QUALITY": "agree",      # corroborated by a known same-sign neighbourhood
        "TRAINING": "none",
    }


def test_a_split_known_neighbourhood_reads_unsettled_at_the_reading_level():
    decomp = _signed("m", {"QUALITY": ("interpolated", 1)})
    reading = coherence_reading(decomp, {"QUALITY": 0.7}, {"QUALITY": 0.7}, 0.0)
    assert reading.relations["QUALITY"] == "unsettled"


# ── coherence_readings: end to end through decompose and spread_expected ──


def test_a_corpus_with_only_legacy_positions_is_dormant_all_none_with_no_surprise(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m1", "author": "", "source": "huggingface", "display_name": "m1"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "m2", "author": "", "source": "huggingface", "display_name": "m2"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m1",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )  # legacy: no reader_version
    graph = _graph([("m1", "m2", 1.0)], {"m1": "model", "m2": "model"})
    readings = coherence_readings(graph, {m: decompose(conn, m) for m in ("m1", "m2")})
    for model_id in ("m1", "m2"):
        assert set(readings[model_id].relations.values()) == {"none"}
        assert readings[model_id].config_surprise == 0.0


def test_an_interpolated_position_is_not_evidence_so_it_neither_agrees_nor_overrules(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m1", "author": "", "source": "huggingface", "display_name": "m1"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "m2", "author": "", "source": "huggingface", "display_name": "m2"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m1",
            "bank": "QUALITY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("QUALITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "interpolated",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m1", "QUALITY")
    graph = _graph([("m1", "m2", 1.0)], {"m1": "model", "m2": "model"})
    readings = coherence_readings(graph, {m: decompose(conn, m) for m in ("m1", "m2")})
    # R43: the stamped INTERPOLATED position reads absent, so m1 does not assert QUALITY at all.
    assert readings["m1"].relations["QUALITY"] == "none"
    relations = [r for reading in readings.values() for r in reading.relations.values()]
    assert "agree" not in relations
    assert "overruled" not in relations


def test_a_known_neighbour_sharing_a_bank_agrees_and_a_lone_known_position_is_additive(conn):
    for model_id in ("m1", "n1", "lone"):
        admin.insert_canonical(
            "models",
            {"model_id": model_id, "author": "", "source": "huggingface", "display_name": model_id.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m1",
            "bank": "LINEAGE",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m1", "LINEAGE")
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "n1",
            "bank": "LINEAGE",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("LINEAGE", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "n1", "LINEAGE")
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "lone",
            "bank": "CAPABILITY",
            "path_sign": -1,
            "path_depth": 2,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("CAPABILITY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "lone", "CAPABILITY")
    graph = _graph([("m1", "n1", 1.0)], {"m1": "model", "n1": "model", "lone": "model"})
    decomps = {m: decompose(conn, m) for m in ("m1", "n1", "lone")}

    pos, neg = known_signed_seeds(decomps)
    assert pos == {"LINEAGE": {"m1", "n1"}}
    assert neg == {"CAPABILITY": {"lone"}}
    expected = spread_expected(graph, pos)
    assert set(expected) == {"m1", "n1"}
    assert expected["m1"]["LINEAGE"] == pytest.approx(0.7)  # n1's origin, one hop
    assert expected["n1"]["LINEAGE"] == pytest.approx(0.7)  # m1's origin, one hop

    counts, total = corpus_patterns(decomps)
    assert total == 3
    assert sorted(counts.values()) == [1, 2]

    readings = coherence_readings(graph, decomps)
    assert readings["m1"].relations["LINEAGE"] == "agree"
    assert readings["n1"].relations["LINEAGE"] == "agree"
    assert readings["lone"].relations["CAPABILITY"] == "additive"  # never agrees with itself
    assert readings["m1"].config_surprise == pytest.approx(-math.log(2 / 3))
    assert readings["lone"].config_surprise == pytest.approx(-math.log(1 / 3))


def test_an_interpolated_model_is_not_evidence_so_nothing_is_overruled(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m1", "author": "", "source": "huggingface", "display_name": "m1"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "n1", "author": "", "source": "huggingface", "display_name": "n1"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m1",
            "bank": "TRAINING",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "interpolated",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m1", "TRAINING")
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "n1",
            "bank": "TRAINING",
            "path_sign": -1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("TRAINING", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "n1", "TRAINING")
    graph = _graph([("m1", "n1", 1.0)], {"m1": "model", "n1": "model"})
    readings = coherence_readings(graph, {m: decompose(conn, m) for m in ("m1", "n1")})
    # R43: m1's stamped INTERPOLATED position is not evidence, so nothing overrules it: it reads none.
    assert readings["m1"].relations["TRAINING"] == "none"
    # n1's known position stands alone: its neighbour asserts nothing in TRAINING, so it is additive.
    assert readings["n1"].relations["TRAINING"] == "additive"


# ── R43: an inferred (interpolated) position is not evidence, even when stamped ───


def test_an_interpolated_only_model_gets_no_decompose_cell_while_a_known_one_does(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "observed", "author": "", "source": "huggingface", "display_name": "observed"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "inferred", "author": "", "source": "huggingface", "display_name": "inferred"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "observed",
            "bank": "EFFICIENCY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "observed", "EFFICIENCY")
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "inferred",
            "bank": "EFFICIENCY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "interpolated",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "inferred", "EFFICIENCY")

    assert decompose(conn, "observed").cells["EFFICIENCY"].presence == "known"
    assert decompose(conn, "inferred").cells["EFFICIENCY"].presence == "absent"
    decomps = {m: decompose(conn, m) for m in ("observed", "inferred")}
    assert present_by_bank(decomps)["EFFICIENCY"] == {"observed"}


# ── T-Enc2: a superseded position and its cell read absent (R36) ─────────────────────


def test_a_superseded_trusted_position_and_its_cell_read_absent(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "m", "author": "", "source": "huggingface", "display_name": "m"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "m",
            "bank": "EFFICIENCY",
            "path_sign": 1,
            "path_depth": 1,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get("EFFICIENCY", ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _stamp(conn, "m", "EFFICIENCY")
    _cell(conn, "m", "EFFICIENCY", "known", POS, "[]")
    assert decompose(conn, "m").cells["EFFICIENCY"].presence == "known"

    conn.execute("UPDATE model_positions SET status = 'superseded' WHERE model_id = 'm'")
    cell = decompose(conn, "m").cells["EFFICIENCY"]

    assert cell.presence == "absent"
    assert (cell.sign, cell.depth, cell.layer, cell.warrant) == (0, 0, "", "")
    assert "m" not in present_by_bank({"m": decompose(conn, "m")}).get("EFFICIENCY", set())
