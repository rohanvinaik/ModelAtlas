"""Hand tests for dynamism and velocity (T-Q3, R9/R13).

Storage (record_metric_snapshot / fetch_metric_history), the pure velocity arithmetic, the pure
bool -> str sign, and the DB shell dynamism_of.
"""

from __future__ import annotations

from model_atlas import admin
from model_atlas import db
from model_atlas.dynamism import dynamism_of, dynamism_sign, velocity

MODEL = "test/Model-Dyn"
T1 = "2026-01-01T00:00:00Z"
T2 = "2026-01-02T00:00:00Z"
T3 = "2026-01-03T00:00:00Z"


# --- storage: record_metric_snapshot / fetch_metric_history ---


def test_snapshot_round_trip(conn):
    """A recorded snapshot reads back per metric, with its timestamp."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0, "likes": 5.0}, T1)

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [(T1, 100.0)]
    assert db.fetch_metric_history(conn, MODEL, "likes") == [(T1, 5.0)]


def test_snapshot_rerecord_same_key_replaces(conn):
    """Re-recording the same (model, metric, captured_at) replaces the row: one row remains."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 150.0}, T1)

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [(T1, 150.0)]
    count = conn.execute(
        "SELECT COUNT(*) FROM model_metric_history "
        "WHERE model_id = ? AND metric = ? AND captured_at = ?",
        (MODEL, "downloads", T1),
    ).fetchone()[0]
    assert count == 1


def test_fetch_returns_oldest_first_for_one_metric(conn):
    """History is ordered by captured_at ascending whatever the insertion order, and holds only
    the requested metric."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 300.0, "likes": 30.0}, T3)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 200.0}, T2)

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [
        (T1, 100.0),
        (T2, 200.0),
        (T3, 300.0),
    ]


# --- velocity: pure arithmetic over a (captured_at, value) history ---


def test_velocity_cold_start_is_none():
    """Fewer than two snapshots is cold-start: None, never a faked 0."""
    assert velocity([]) is None
    assert velocity([(T1, 10.0)]) is None


def test_velocity_growing_series():
    """Latest 20 against the prior-snapshot mean 10 gives (20 - 10) / 10 = 1.0."""
    assert velocity([(T1, 10.0), (T2, 20.0)]) == 1.0


def test_velocity_declining_series_is_negative():
    """Latest 10 against the prior mean 20 gives (10 - 20) / 20 = -0.5."""
    assert velocity([(T1, 20.0), (T2, 10.0)]) == -0.5


def test_velocity_flat_series_is_zero_not_none():
    """Two equal snapshots are a measured 0.0, not cold-start None."""
    assert velocity([(T1, 10.0), (T2, 10.0)]) == 0.0


def test_velocity_baseline_is_mean_of_all_prior_snapshots():
    """The baseline is the mean of every snapshot before the latest, not only the one before it."""
    # prior = [10, 30], mean 20; latest 40 gives (40 - 20) / 20 = 1.0
    assert velocity([(T1, 10.0), (T2, 30.0), (T3, 40.0)]) == 1.0


def test_velocity_zero_baseline_does_not_divide_by_zero():
    """A zero prior baseline uses a divisor of 1.0, so the result is the raw change 5.0 - 0.0."""
    assert velocity([(T1, 0.0), (T2, 5.0)]) == 5.0


# --- dynamism_sign: the pure bool -> str decision ---


def test_sign_cold_start_is_unresolved_whatever_growing():
    """No history means unresolved, whether or not growing is set."""
    assert dynamism_sign(False, False) == "unresolved"
    assert dynamism_sign(False, True) == "unresolved"


def test_sign_with_history_trending_or_legacy():
    """With history: growing is trending; flat or declining is legacy (well-connected but stale)."""
    assert dynamism_sign(True, True) == "trending"
    assert dynamism_sign(True, False) == "legacy"


# --- dynamism_of: the DB shell over the metric history ---


def test_dynamism_of_no_history_is_unresolved(conn):
    """A model with no snapshots at all is cold-start: unresolved."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )

    assert dynamism_of(conn, MODEL) == "unresolved"


def test_dynamism_of_one_snapshot_per_metric_is_unresolved(conn):
    """One snapshot per metric is still cold-start (fewer than two snapshots), however large."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 900.0, "likes": 90.0}, T1)

    assert dynamism_of(conn, MODEL) == "unresolved"


def test_dynamism_of_resolved_metric_decides_when_other_is_cold(conn):
    """One metric with two snapshots resolves the sign while the other is still cold-start."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 200.0}, T2)
    db.record_metric_snapshot(conn, MODEL, {"likes": 9.0}, T1)

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_growing_model_is_trending(conn):
    """Both metrics rising (velocity 1.0 each) gives trending."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0, "likes": 10.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 200.0, "likes": 20.0}, T2)

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_flat_model_is_legacy(conn):
    """Two snapshots with no change (velocity 0.0) is not growing: legacy, not unresolved."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0, "likes": 10.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0, "likes": 10.0}, T2)

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_declining_model_is_legacy(conn):
    """Both metrics falling (velocity -0.5 each) is legacy."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 200.0, "likes": 20.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 100.0, "likes": 10.0}, T2)

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_mixed_downloads_up_likes_flat_is_trending(conn):
    """Downloads doubled (velocity +1.0), likes flat (velocity 0.0): the mean +0.5 is above zero."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 10.0, "likes": 5.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 20.0, "likes": 5.0}, T2)

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_mixed_downloads_flat_likes_declining_is_legacy(conn):
    """Downloads flat (0.0), likes declining (-0.5): the mean -0.25 is not above zero: legacy."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 10.0, "likes": 8.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 10.0, "likes": 4.0}, T2)

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_small_up_large_down_is_legacy_mean_not_max(conn):
    """Downloads +0.1, likes -0.5: the MEAN -0.2 is legacy. An any-positive (max) rule would read
    the +0.1 as trending, so this pins the combination as the mean, not a max over the velocities."""
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": 10.0, "likes": 8.0}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": 11.0, "likes": 4.0}, T2)

    assert dynamism_of(conn, MODEL) == "legacy"
