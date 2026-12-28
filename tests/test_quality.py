"""Hand tests for the computed QUALITY position (T-Q4, R9/R13/R18).

The two pure str decisions (`quality_position_codes`, `quality_depth_layer`), the sign mask, the
reconciler items, the re-read set, and the `compute_quality` shell. The graph is the chain-under-a-hub
topology that test_significance.py pins: A -> B -> C share a publisher, and D is isolated.
"""

from __future__ import annotations

import json
from typing import Any

from model_atlas import admin
from model_atlas import db
from model_atlas import quality as quality_module
from model_atlas.cell import NEG, POS, is_decided, is_residual
from model_atlas.graph import ModelGraph, build_graph
from model_atlas.quality import (
    QUALITY_READER_VERSION,
    _quality_items,
    _quality_mask,
    _reread_models,
    compute_quality,
    quality_depth_layer,
    quality_items_from_significance,
    quality_position_codes,
)
from model_atlas.significance import measure_significance

CAPTURED = "2026-01-03T00:00:00Z"
T1 = "2026-01-01T00:00:00Z"
T2 = "2026-01-02T00:00:00Z"


def _chain_under_a_hub() -> ModelGraph:
    # A -> B -> C is a lineage chain, and A, B, C share the publisher "acme". D is blank-authored
    # and has no edges at all.
    return build_graph(
        lineage=[("A", "B", "fine_tuned_from"), ("B", "C", "fine_tuned_from")],
        authors={"A": "acme", "B": "acme", "C": "acme", "D": ""},
        anchors_by_model={},
        idf={},
    )


def _insert_models(conn) -> None:
    for model_id, author in (("A", "acme"), ("B", "acme"), ("C", "acme"), ("D", "")):
        admin.insert_canonical(
            "models",
            {"model_id": model_id, "author": author, "source": "huggingface", "display_name": model_id.split("/")[-1]},
            reason="test fixture",
            apply=True,
            conn=conn,
        )


def _trust(conn, model_id: str) -> None:
    """Give a model a trusted (re-read) position: a row stamped with a non-null reader_version."""
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": model_id,
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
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
    conn.execute(
        "UPDATE model_positions SET reader_version = 'card_reader:1' WHERE model_id = ?",
        (model_id,),
    )


def _row(items: list[dict[str, Any]], table: str) -> dict[str, Any]:
    return next(item for item in items if item["table"] == table)


# --- quality_position_codes: the pure str decision (R9, R18) ----------------------


def test_no_basis_is_absent_whatever_the_band_or_the_sign():
    """Not re-read (no basis) is absent, the trust fence, whatever the band or the dynamism sign."""
    for band in ("dead", "low", "mid", "high"):
        for sign in ("trending", "legacy", "unresolved"):
            assert quality_position_codes(band, sign, False) == "absent"


def test_a_dead_branch_with_basis_is_low_not_absent():
    """R9 verbatim: a sparse dead-branch model is low quality. With basis, dead reads as low."""
    assert quality_position_codes("dead", "trending", True) == "low:trending"
    assert quality_position_codes("dead", "unresolved", True) == "low:unresolved"


def test_low_mid_and_high_keep_their_band_with_basis():
    assert quality_position_codes("mid", "legacy", True) == "mid:legacy"
    assert quality_position_codes("low", "trending", True) == "low:trending"
    assert quality_position_codes("high", "trending", True) == "high:trending"


def test_depth_and_sign_resolve_independently():
    """A high band with no dynamism history keeps its depth and reads unresolved (R13 shift 4)."""
    assert quality_position_codes("high", "unresolved", True) == "high:unresolved"


def test_an_unknown_dynamism_word_is_unresolved():
    """Only 'trending' and 'legacy' are signs; any other word is the unresolved residual."""
    assert quality_position_codes("high", "", True) == "high:unresolved"


# --- quality_depth_layer: the depth's standing (R18) -------------------------------


def test_a_bridge_is_known_even_when_the_bands_differ():
    """A warranted bridge is a deterministic articulation fact: known, whatever the reach band."""
    assert quality_depth_layer("low", "high", True) == "known"


def test_a_band_equal_to_its_reach_band_is_known():
    """No raise: the band is the reach band, a stated connectivity count, so known."""
    assert quality_depth_layer("mid", "mid", False) == "known"


def test_a_raise_without_a_bridge_is_interpolated():
    """Activation or PageRank raised the band above reach: a heuristic, so interpolated."""
    assert quality_depth_layer("mid", "high", False) == "interpolated"


def test_a_dead_branch_at_dead_is_known_structure():
    assert quality_depth_layer("dead", "dead", False) == "known"


def test_a_dead_branch_raised_to_low_is_interpolated():
    assert quality_depth_layer("dead", "low", False) == "interpolated"


# --- _quality_mask: the four-state mask of the sign -------------------------------


def test_trending_is_the_positive_pole_and_decided():
    assert _quality_mask("trending") == POS
    assert is_decided(_quality_mask("trending"))


def test_legacy_is_the_negative_pole_and_decided():
    assert _quality_mask("legacy") == NEG
    assert is_decided(_quality_mask("legacy"))


def test_unresolved_keeps_both_poles_open_as_a_residual():
    assert _quality_mask("unresolved") == POS | NEG
    assert is_residual(_quality_mask("unresolved"))


# --- _quality_items: the reconciler items, the encode's shape ----------------------


def test_a_trending_known_position_is_resolved_with_a_positive_cell():
    items = _quality_items("m1", "high", "trending", "known", CAPTURED)
    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")

    assert position["op"] == "upsert"
    assert position["key"] == {"model_id": "m1", "bank": "QUALITY"}
    assert position["host"] == "compute_quality"
    assert position["captured_at"] == CAPTURED
    assert position["row"]["path_sign"] == 1
    assert position["row"]["path_depth"] == 3
    assert position["row"]["status"] == "known"
    assert position["row"]["resolution"] == "resolved"
    assert position["row"]["reader_version"] == QUALITY_READER_VERSION
    assert position["row"]["zero_state"] == db.ZERO_STATES["QUALITY"]
    assert position["row"]["evidence"] == "significance:high;dynamism:trending"
    assert cell["op"] == "upsert"
    assert cell["key"] == {"model_id": "m1", "bank": "QUALITY", "layer": "known"}
    assert cell["host"] == "compute_quality"
    assert cell["captured_at"] == CAPTURED
    assert cell["row"]["mask"] == format(POS, "x")
    assert cell["row"]["reader_version"] == QUALITY_READER_VERSION


def test_the_cell_warrant_carries_both_provenances_as_canonical_json():
    """The warrant holds a significance provenance (depth) and a dynamism provenance (sign), in
    canonical JSON: sorted keys, compact separators, non-ASCII kept."""
    items = _quality_items("m1", "high", "trending", "known", CAPTURED)
    warrant = _row(items, "model_position_cells")["row"]["warrant"]
    parsed = json.loads(warrant)

    assert [p["source_ref"] for p in parsed] == ["significance:high:known", "dynamism:trending"]
    assert all(
        p["class"] == "Provenance"
        and p["source_type"] == "derived"
        and p["extractor"] == "compute_quality"
        for p in parsed
    )
    assert json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False) == warrant


def test_an_unresolved_position_is_a_residual_cell_with_no_decided_sign():
    items = _quality_items("m2", "mid", "unresolved", "known", CAPTURED)
    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")

    assert position["row"]["path_sign"] == 0
    assert position["row"]["path_depth"] == 2
    assert position["row"]["resolution"] == "unresolved"
    assert cell["row"]["mask"] == "3"
    assert is_residual(int(cell["row"]["mask"], 16))


def test_an_interpolated_depth_sets_the_position_status_and_the_cell_layer():
    items = _quality_items("m3", "high", "legacy", "interpolated", CAPTURED)
    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")

    assert position["row"]["status"] == "interpolated"
    assert position["row"]["path_sign"] == -1
    assert position["row"]["resolution"] == "resolved"
    assert cell["key"] == {"model_id": "m3", "bank": "QUALITY", "layer": "interpolated"}
    assert cell["row"]["mask"] == format(NEG, "x")


# --- _reread_models: the trust fence over model_positions ---------------------------


def test_no_positions_means_no_model_has_basis(conn):
    assert _reread_models(conn) == set()


def test_only_models_with_a_trusted_position_have_basis(conn):
    admin.insert_canonical(
        "models",
        {"model_id": "trusted", "author": "", "source": "huggingface", "display_name": "trusted"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "legacy", "author": "", "source": "huggingface", "display_name": "legacy"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    _trust(conn, "trusted")
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "legacy",
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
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

    assert _reread_models(conn) == {"trusted"}


def test_a_quality_row_alone_is_not_basis(conn):
    """A QUALITY row is compute_quality's own output, not a reader's evidence. A model whose only
    trusted position is such a row has no basis; a model with a reader row does."""
    admin.insert_canonical(
        "models",
        {"model_id": "self", "author": "", "source": "huggingface", "display_name": "self"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "genuine", "author": "", "source": "huggingface", "display_name": "genuine"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "self",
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
    conn.execute(
        "UPDATE model_positions SET reader_version = ? WHERE model_id = ? AND bank = 'QUALITY'",
        (QUALITY_READER_VERSION, "self"),
    )
    _trust(conn, "genuine")

    assert _reread_models(conn) == {"genuine"}


def test_a_model_whose_only_stamped_position_is_interpolated_has_no_basis(conn):
    """R43: an inferred position is not evidence, so a stamped INTERPOLATED row gives no basis.
    A KNOWN stamped position of another model still does."""
    admin.insert_canonical(
        "models",
        {"model_id": "inferred", "author": "", "source": "huggingface", "display_name": "inferred"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "models",
        {"model_id": "observed", "author": "", "source": "huggingface", "display_name": "observed"},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "inferred",
            "bank": "EFFICIENCY",
            "path_sign": 0,
            "path_depth": 0,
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
    conn.execute(
        "UPDATE model_positions SET reader_version = 'card_reader:1' WHERE model_id = 'inferred'"
    )
    _trust(conn, "observed")

    assert _reread_models(conn) == {"observed"}


# --- compute_quality: the shell over the graph, the store and the trust fence -------


def test_with_no_re_read_positions_every_model_is_absent(conn):
    """The dormant case: on an all-legacy database no model has basis, so QUALITY emits nothing."""
    _insert_models(conn)

    assert compute_quality(_chain_under_a_hub(), conn, CAPTURED) == []


def test_only_a_re_read_dead_branch_emits_and_it_is_low(conn):
    """D is isolated (reach 0, dead). With basis it is low. The connected models have no basis and
    emit nothing. D has no dynamism history, so its sign is unresolved and its cell is residual."""
    _insert_models(conn)
    _trust(conn, "D")

    items = compute_quality(_chain_under_a_hub(), conn, CAPTURED)

    assert {item["key"]["model_id"] for item in items} == {"D"}
    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")
    assert position["row"]["path_depth"] == 1
    assert position["row"]["path_sign"] == 0
    assert position["row"]["resolution"] == "unresolved"
    assert position["row"]["status"] == "known"
    assert cell["key"]["layer"] == "known"
    assert cell["row"]["mask"] == "3"


def test_a_bridge_with_no_metric_history_is_high_and_unresolved(conn):
    """B is the cut vertex of the lineage chain, so it is high and known (a bridge). It has no
    metric history, so its sign is unresolved and its cell is residual."""
    _insert_models(conn)
    _trust(conn, "B")

    items = compute_quality(_chain_under_a_hub(), conn, CAPTURED)

    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")
    assert position["key"]["model_id"] == "B"
    assert position["row"]["path_depth"] == 3
    assert position["row"]["path_sign"] == 0
    assert position["row"]["resolution"] == "unresolved"
    assert position["row"]["status"] == "known"
    assert cell["row"]["mask"] == "3"


def test_a_growing_two_snapshot_model_is_trending_and_resolved(conn):
    """A has two snapshots with downloads rising, so its sign is resolved trending. Its band is mid,
    raised above reach by activation, so its depth is interpolated."""
    _insert_models(conn)
    _trust(conn, "A")
    db.record_metric_snapshot(conn, "A", {"downloads": {"value": 10.0, "window": "rolling-30d"}}, T1)
    db.record_metric_snapshot(conn, "A", {"downloads": {"value": 20.0, "window": "rolling-30d"}}, T2)

    items = compute_quality(_chain_under_a_hub(), conn, CAPTURED)

    position = _row(items, "model_positions")
    cell = _row(items, "model_position_cells")
    assert position["key"]["model_id"] == "A"
    assert position["row"]["path_sign"] == 1
    assert position["row"]["resolution"] == "resolved"
    assert position["row"]["path_depth"] == 2
    assert position["row"]["status"] == "interpolated"
    assert cell["key"]["layer"] == "interpolated"
    assert cell["row"]["mask"] == "1"


def test_compute_quality_returns_items_and_writes_nothing(conn):
    """The items are returned to the caller; compute_quality itself writes no QUALITY row."""
    _insert_models(conn)
    _trust(conn, "B")

    items = compute_quality(_chain_under_a_hub(), conn, CAPTURED)

    assert items
    quality_positions = conn.execute(
        "SELECT COUNT(*) FROM model_positions WHERE bank = 'QUALITY'"
    ).fetchone()[0]
    cells = conn.execute("SELECT COUNT(*) FROM model_position_cells").fetchone()[0]
    assert quality_positions == 0
    assert cells == 0


def test_a_second_pass_does_not_manufacture_basis_from_its_own_output(conn):
    """The first pass gives D its basis from a reader row, and its output is reconciled as a QUALITY
    row stamped by compute_quality. D's reader row is then gone. A second pass must emit nothing:
    compute_quality's own output is never the evidence that gives a model its basis."""
    _insert_models(conn)
    _trust(conn, "D")
    first = compute_quality(_chain_under_a_hub(), conn, CAPTURED)
    assert {item["key"]["model_id"] for item in first} == {"D"}

    position = _row(first, "model_positions")["row"]
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": "D",
            "bank": "QUALITY",
            "path_sign": position["path_sign"],
            "path_depth": position["path_depth"],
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
    conn.execute(
        "UPDATE model_positions SET reader_version = ? WHERE model_id = 'D' AND bank = 'QUALITY'",
        (QUALITY_READER_VERSION,),
    )
    conn.execute("DELETE FROM model_positions WHERE model_id = 'D' AND bank = 'EFFICIENCY'")

    assert compute_quality(_chain_under_a_hub(), conn, CAPTURED) == []


def test_measure_significance_runs_once_per_compute_quality(conn, monkeypatch):
    """One whole-graph significance pass per call, not one per model."""
    _insert_models(conn)
    _trust(conn, "B")
    calls: list[ModelGraph] = []
    original = quality_module.measure_significance

    def counted(graph: ModelGraph):
        calls.append(graph)
        return original(graph)

    monkeypatch.setattr(quality_module, "measure_significance", counted)
    compute_quality(_chain_under_a_hub(), conn, CAPTURED)

    assert len(calls) == 1


def test_the_quality_step_over_one_shared_pass_gives_compute_quality(conn):
    """derive shares one measured pass with the QUALITY step: the step over that pass's channels, stats and
    seed is exactly what compute_quality gives over the graph."""
    _insert_models(conn)
    _trust(conn, "B")
    graph = _chain_under_a_hub()
    channels, stats, seed = measure_significance(graph)
    assert quality_items_from_significance(channels, stats, seed, conn, CAPTURED) == compute_quality(
        graph, conn, CAPTURED
    )


# --- T-Enc2: a superseded card position is no QUALITY basis (R36) --------------------------


def _card_position(conn, model_id, bank, status):
    admin.insert_canonical(
        "model_positions",
        {
            "model_id": model_id,
            "bank": bank,
            "path_sign": 0,
            "path_depth": 0,
            "path_nodes": None,
            "zero_state": db.ZERO_STATES.get(bank, ""),
            "confidence": 1.0,
            "evidence": "",
            "status": "known",
            "resolution": "resolved",
        },
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    conn.execute(
        "UPDATE model_positions SET reader_version = 'frontmatter:1', status = ? "
        "WHERE model_id = ? AND bank = ?",
        (status, model_id, bank),
    )


def test_a_model_whose_only_card_position_is_superseded_has_no_basis(conn):
    _insert_models(conn)
    _card_position(conn, "A", "EFFICIENCY", "superseded")
    _card_position(conn, "B", "EFFICIENCY", "known")

    assert _reread_models(conn) == {"B"}
    written = {
        item["key"]["model_id"]
        for item in compute_quality(_chain_under_a_hub(), conn)
        if item["table"] == "model_positions"
    }
    assert "A" not in written


def test_a_model_with_one_live_card_position_keeps_its_basis(conn):
    _insert_models(conn)
    _card_position(conn, "C", "EFFICIENCY", "superseded")
    _card_position(conn, "C", "ARCHITECTURE", "known")

    assert "C" in _reread_models(conn)
