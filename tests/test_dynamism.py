"""Hand tests for dynamism and velocity (T-Q3, R9/R13; W4.3 window labels and null policy).

Storage (record_metric_snapshot / fetch_metric_history), the pure velocity arithmetic over a
(captured_at, value, window) history with its null policy, the pure bool -> str sign, and the DB shell dynamism_of.
"""

from __future__ import annotations

import pytest

from model_atlas import admin
from model_atlas import db
from model_atlas.dynamism import dynamism_of, dynamism_sign, velocity

MODEL = "test/Model-Dyn"
T1 = "2026-01-01T00:00:00Z"
T2 = "2026-01-02T00:00:00Z"
T3 = "2026-01-03T00:00:00Z"
ROLL = "rolling-30d"
CUM = "cumulative"


def _insert_model(conn) -> None:
    admin.insert_canonical(
        "models",
        {"model_id": MODEL, "author": "", "source": "huggingface", "display_name": MODEL.split("/")[-1]},
        reason="test fixture",
        apply=True,
        conn=conn,
    )


# --- storage: record_metric_snapshot / fetch_metric_history ---


def test_snapshot_round_trip(conn):
    """A recorded snapshot reads back per metric, with its timestamp and its window."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 100.0, "window": ROLL}, "likes": {"value": 5.0, "window": CUM}},
        T1,
    )

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [(T1, 100.0, ROLL)]
    assert db.fetch_metric_history(conn, MODEL, "likes") == [(T1, 5.0, CUM)]


def test_snapshot_rerecord_same_key_replaces(conn):
    """Re-recording the same (model, metric, captured_at) replaces the row: one row remains."""
    _insert_model(conn)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 100.0, "window": ROLL}}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 150.0, "window": ROLL}}, T1)

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [(T1, 150.0, ROLL)]
    count = conn.execute(
        "SELECT COUNT(*) FROM model_metric_history "
        "WHERE model_id = ? AND metric = ? AND captured_at = ?",
        (MODEL, "downloads", T1),
    ).fetchone()[0]
    assert count == 1


def test_fetch_returns_oldest_first_for_one_metric(conn):
    """History is ordered by captured_at ascending whatever the insertion order, and holds only
    the requested metric."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 300.0, "window": ROLL}, "likes": {"value": 30.0, "window": CUM}},
        T3,
    )
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 100.0, "window": ROLL}}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 200.0, "window": ROLL}}, T2)

    assert db.fetch_metric_history(conn, MODEL, "downloads") == [
        (T1, 100.0, ROLL),
        (T2, 200.0, ROLL),
        (T3, 300.0, ROLL),
    ]


# --- velocity: pure arithmetic over a (captured_at, value, window) history ---


def test_velocity_cold_start_is_none():
    """Fewer than two snapshots is cold-start: None, never a faked 0."""
    assert velocity([]) is None
    assert velocity([(T1, 10.0, ROLL)]) is None


def test_velocity_growing_series():
    """Latest 20 against the prior-snapshot mean 10 gives (20 - 10) / 10 = 1.0."""
    assert velocity([(T1, 10.0, ROLL), (T2, 20.0, ROLL)]) == 1.0


def test_velocity_declining_series_is_negative():
    """Latest 10 against the prior mean 20 gives (10 - 20) / 20 = -0.5."""
    assert velocity([(T1, 20.0, ROLL), (T2, 10.0, ROLL)]) == -0.5


def test_velocity_flat_series_is_zero_not_none():
    """Two equal snapshots are a measured 0.0, not cold-start None."""
    assert velocity([(T1, 10.0, ROLL), (T2, 10.0, ROLL)]) == 0.0


def test_velocity_baseline_is_mean_of_all_prior_snapshots():
    """The baseline is the mean of every snapshot before the latest, not only the one before it."""
    # prior = [10, 30], mean 20; latest 40 gives (40 - 20) / 20 = 1.0
    assert velocity([(T1, 10.0, ROLL), (T2, 30.0, ROLL), (T3, 40.0, ROLL)]) == 1.0


def test_velocity_zero_baseline_does_not_divide_by_zero():
    """A zero prior baseline uses a divisor of 1.0, so the result is the raw change 5.0 - 0.0."""
    assert velocity([(T1, 0.0, CUM), (T2, 5.0, CUM)]) == 5.0


def test_velocity_drops_a_null_reading_in_the_middle():
    """A null reading is not a data point: [10, null, 20] reads as [10, 20], velocity 1.0."""
    assert velocity([(T1, 10.0, ROLL), (T2, None, ROLL), (T3, 20.0, ROLL)]) == 1.0


def test_velocity_drops_a_null_latest_reading_rather_than_reading_it_as_zero():
    """A null latest reading is dropped, so [10, 20, null] reads as [10, 20], velocity 1.0 (not a fall to 0)."""
    assert velocity([(T1, 10.0, ROLL), (T2, 20.0, ROLL), (T3, None, ROLL)]) == 1.0


def test_velocity_leading_null_is_dropped():
    """A leading null reading is dropped as well: [null, 10, 20] reads as [10, 20], velocity 1.0."""
    assert velocity([(T1, None, ROLL), (T2, 10.0, ROLL), (T3, 20.0, ROLL)]) == 1.0


def test_velocity_fewer_than_two_non_null_readings_is_none():
    """One non-null reading among several snapshots is cold-start: None, never a faked velocity."""
    assert velocity([(T1, 10.0, ROLL), (T2, None, ROLL)]) is None
    assert velocity([(T1, None, ROLL), (T2, None, ROLL)]) is None
    assert velocity([(T1, None, ROLL), (T2, 10.0, ROLL), (T3, None, ROLL)]) is None


def test_velocity_null_only_history_is_none():
    """A history of nulls alone has no readings: None."""
    assert velocity([(T1, None, ROLL)]) is None
    assert velocity([(T1, None, CUM), (T2, None, CUM)]) is None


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
    _insert_model(conn)

    assert dynamism_of(conn, MODEL) == "unresolved"


def test_dynamism_of_one_snapshot_per_metric_is_unresolved(conn):
    """One snapshot per metric is still cold-start (fewer than two snapshots), however large."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 900.0, "window": ROLL}, "likes": {"value": 90.0, "window": CUM}},
        T1,
    )

    assert dynamism_of(conn, MODEL) == "unresolved"


def test_dynamism_of_resolved_metric_decides_when_other_is_cold(conn):
    """One metric with two snapshots resolves the sign while the other is still cold-start."""
    _insert_model(conn)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 100.0, "window": ROLL}}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 200.0, "window": ROLL}}, T2)
    db.record_metric_snapshot(conn, MODEL, {"likes": {"value": 9.0, "window": CUM}}, T1)

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_growing_model_is_trending(conn):
    """Both metrics rising (velocity 1.0 each) gives trending."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 100.0, "window": ROLL}, "likes": {"value": 10.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 200.0, "window": ROLL}, "likes": {"value": 20.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_flat_model_is_legacy(conn):
    """Two snapshots with no change (velocity 0.0) is not growing: legacy, not unresolved."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 100.0, "window": ROLL}, "likes": {"value": 10.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 100.0, "window": ROLL}, "likes": {"value": 10.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_declining_model_is_legacy(conn):
    """Both metrics falling (velocity -0.5 each) is legacy."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 200.0, "window": ROLL}, "likes": {"value": 20.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 100.0, "window": ROLL}, "likes": {"value": 10.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_mixed_downloads_up_likes_flat_is_trending(conn):
    """Downloads doubled (velocity +1.0), likes flat (velocity 0.0): the mean +0.5 is above zero."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 10.0, "window": ROLL}, "likes": {"value": 5.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 20.0, "window": ROLL}, "likes": {"value": 5.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "trending"


def test_dynamism_of_mixed_downloads_flat_likes_declining_is_legacy(conn):
    """Downloads flat (0.0), likes declining (-0.5): the mean -0.25 is not above zero: legacy."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 10.0, "window": ROLL}, "likes": {"value": 8.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 10.0, "window": ROLL}, "likes": {"value": 4.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_small_up_large_down_is_legacy_mean_not_max(conn):
    """Downloads +0.1, likes -0.5: the MEAN -0.2 is legacy. An any-positive (max) rule would read
    the +0.1 as trending, so this pins the combination as the mean, not a max over the velocities."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 10.0, "window": ROLL}, "likes": {"value": 8.0, "window": CUM}},
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {"downloads": {"value": 11.0, "window": ROLL}, "likes": {"value": 4.0, "window": CUM}},
        T2,
    )

    assert dynamism_of(conn, MODEL) == "legacy"


def test_dynamism_of_null_reading_is_not_a_snapshot(conn):
    """A null reading does not count toward the two snapshots: one value and one null is cold-start, unresolved."""
    _insert_model(conn)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 100.0, "window": ROLL}}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": None, "window": ROLL}}, T2)

    assert dynamism_of(conn, MODEL) == "unresolved"


def test_dynamism_of_null_reading_is_dropped_from_the_velocity(conn):
    """downloads 10, null, 20 has velocity 1.0 (the null is dropped), so the sign is trending."""
    _insert_model(conn)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 10.0, "window": ROLL}}, T1)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": None, "window": ROLL}}, T2)
    db.record_metric_snapshot(conn, MODEL, {"downloads": {"value": 20.0, "window": ROLL}}, T3)

    assert dynamism_of(conn, MODEL) == "trending"


def test_rolling_and_cumulative_series_are_each_read_within_their_own_window(conn):
    """downloads (rolling-30d) and downloads_all_time (cumulative) are separate series. Each velocity reads only its own
    values, so a rolling count's change is never computed from a cumulative count's readings."""
    _insert_model(conn)
    db.record_metric_snapshot(
        conn,
        MODEL,
        {
            "downloads": {"value": 10.0, "window": ROLL},
            "downloads_all_time": {"value": 1000.0, "window": CUM},
        },
        T1,
    )
    db.record_metric_snapshot(
        conn,
        MODEL,
        {
            "downloads": {"value": 20.0, "window": ROLL},
            "downloads_all_time": {"value": 1001.0, "window": CUM},
        },
        T2,
    )

    assert velocity(db.fetch_metric_history(conn, MODEL, "downloads")) == 1.0
    assert velocity(db.fetch_metric_history(conn, MODEL, "downloads_all_time")) == pytest.approx(0.001)
    assert dynamism_of(conn, MODEL, metrics=("downloads_all_time",)) == "trending"
