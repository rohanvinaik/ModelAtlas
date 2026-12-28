"""Tests for the durable completion ledger (OpenSpec frozen-observation-repull, W3.1; design D5).

Every test runs on a tmp_path database. The ledger has no accessor for error_class, so the raw-row checks read the file
directly.
"""

from __future__ import annotations

import inspect
import sqlite3
from pathlib import Path

import pytest

from model_atlas.config import CACHE_DIR, LEDGER_DB_PATH
from model_atlas.reread.ledger import Disposition, Ledger

RUN = "run-1"
ALL = list(Disposition)
TERMINAL = [Disposition.ACQUIRED, Disposition.UNAVAILABLE, Disposition.EXCLUDED]


def _raw(path: Path, run_id: str, model_id: str) -> tuple[str, str | None] | None:
    """The stored (disposition, error_class) text for one row, read from the file with a separate connection."""
    conn = sqlite3.connect(str(path))
    try:
        return conn.execute(
            "SELECT disposition, error_class FROM dispositions WHERE run_id = ? AND model_id = ?",
            (run_id, model_id),
        ).fetchone()
    finally:
        conn.close()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "ledger.db"


@pytest.fixture
def ledger(path: Path) -> Ledger:
    return Ledger(path, run_id=RUN)


class TestDisposition:
    def test_the_five_named_states_in_order_and_each_is_a_str(self) -> None:
        assert [d.value for d in Disposition] == ["PLANNED", "ACQUIRED", "UNAVAILABLE", "EXCLUDED", "UNRESOLVED"]
        assert all(isinstance(d, str) for d in Disposition)


class TestConfigAndStorage:
    def test_ledger_db_path_is_reread_ledger_under_the_cache_dir(self) -> None:
        assert LEDGER_DB_PATH == CACHE_DIR / "reread-ledger.db"

    def test_the_default_path_argument_is_the_config_constant(self) -> None:
        default = inspect.signature(Ledger.__init__).parameters["path"].default
        assert default == LEDGER_DB_PATH

    def test_a_missing_parent_directory_is_created(self, tmp_path: Path) -> None:
        target = tmp_path / "nested" / "dir" / "ledger.db"
        Ledger(target, run_id=RUN)
        assert target.exists()

    @pytest.mark.parametrize("disposition", ALL, ids=lambda d: d.value)
    def test_each_disposition_is_stored_by_its_value(
        self, path: Path, ledger: Ledger, disposition: Disposition
    ) -> None:
        ledger.record("m", disposition)
        assert _raw(path, RUN, "m") == (disposition.value, None)


class TestPlan:
    def test_plan_inserts_each_id_as_planned(self, ledger: Ledger) -> None:
        ledger.plan(["a", "b"])
        assert ledger.disposition("a") is Disposition.PLANNED
        assert ledger.disposition("b") is Disposition.PLANNED

    def test_plan_is_idempotent(self, ledger: Ledger) -> None:
        ledger.plan(["a", "b"])
        ledger.plan(["a", "b", "a"])
        assert ledger.counts()[Disposition.PLANNED] == 2

    @pytest.mark.parametrize("held", ALL, ids=lambda d: d.value)
    def test_a_replan_keeps_whatever_disposition_an_item_holds(self, ledger: Ledger, held: Disposition) -> None:
        ledger.record("m", held)
        ledger.plan(["m"])
        assert ledger.disposition("m") is held


class TestRecordTransitions:
    @pytest.mark.parametrize("target", ALL, ids=lambda d: d.value)
    def test_a_planned_item_moves_to_any_disposition(self, ledger: Ledger, target: Disposition) -> None:
        ledger.plan(["m"])
        ledger.record("m", target)
        assert ledger.disposition("m") is target

    @pytest.mark.parametrize("target", ALL, ids=lambda d: d.value)
    def test_an_unresolved_item_moves_to_any_disposition(self, ledger: Ledger, target: Disposition) -> None:
        ledger.plan(["m"])
        ledger.record("m", Disposition.UNRESOLVED)
        ledger.record("m", target)
        assert ledger.disposition("m") is target

    def test_an_unresolved_item_is_acquired_on_retry(self, ledger: Ledger) -> None:
        ledger.plan(["m"])
        ledger.record("m", Disposition.UNRESOLVED, error_class="ConnectionError")
        ledger.record("m", Disposition.ACQUIRED)
        assert ledger.disposition("m") is Disposition.ACQUIRED
        assert ledger.unresolved() == []
        assert ledger.is_complete()

    @pytest.mark.parametrize("held", TERMINAL, ids=lambda d: d.value)
    @pytest.mark.parametrize("later", ALL, ids=lambda d: d.value)
    def test_a_terminal_disposition_is_sticky_against_every_later_record(
        self, ledger: Ledger, held: Disposition, later: Disposition
    ) -> None:
        ledger.plan(["m"])
        ledger.record("m", held)
        ledger.record("m", later)
        assert ledger.disposition("m") is held

    def test_an_acquired_item_ignores_a_later_unresolved(self, ledger: Ledger) -> None:
        ledger.plan(["m"])
        ledger.record("m", Disposition.ACQUIRED)
        ledger.record("m", Disposition.UNRESOLVED)
        assert ledger.disposition("m") is Disposition.ACQUIRED
        assert ledger.is_complete()

    def test_a_record_on_a_terminal_item_leaves_its_stored_error_class(self, path: Path, ledger: Ledger) -> None:
        ledger.plan(["m"])
        ledger.record("m", Disposition.ACQUIRED)
        ledger.record("m", Disposition.UNRESOLVED, error_class="Timeout")
        assert _raw(path, RUN, "m") == ("ACQUIRED", None)

    def test_a_later_record_on_an_unresolved_item_replaces_its_error_class(self, path: Path, ledger: Ledger) -> None:
        ledger.record("m", Disposition.UNRESOLVED, error_class="ConnectionError")
        ledger.record("m", Disposition.UNRESOLVED, error_class="Timeout")
        assert _raw(path, RUN, "m") == ("UNRESOLVED", "Timeout")

    def test_a_record_for_an_unplanned_id_inserts_it(self, ledger: Ledger) -> None:
        ledger.record("m", Disposition.ACQUIRED)
        assert ledger.disposition("m") is Disposition.ACQUIRED
        assert ledger.counts()[Disposition.ACQUIRED] == 1


class TestUnresolvedAndCompletion:
    def test_unresolved_is_exactly_the_planned_and_unresolved_ids_sorted_by_id(self, ledger: Ledger) -> None:
        ledger.plan(["d", "b", "a", "c"])
        ledger.record("b", Disposition.ACQUIRED)
        ledger.record("c", Disposition.UNRESOLVED)
        ledger.record("d", Disposition.UNAVAILABLE)
        assert ledger.unresolved() == ["a", "c"]

    def test_is_complete_is_false_while_any_item_is_planned(self, ledger: Ledger) -> None:
        ledger.plan(["a", "b"])
        ledger.record("a", Disposition.ACQUIRED)
        assert not ledger.is_complete()

    def test_is_complete_is_false_while_any_item_is_unresolved(self, ledger: Ledger) -> None:
        ledger.plan(["a"])
        ledger.record("a", Disposition.UNRESOLVED)
        assert not ledger.is_complete()

    def test_is_complete_is_true_once_every_item_is_terminal(self, ledger: Ledger) -> None:
        ledger.plan(["a", "b", "c"])
        ledger.record("a", Disposition.ACQUIRED)
        ledger.record("b", Disposition.UNAVAILABLE)
        ledger.record("c", Disposition.EXCLUDED)
        assert ledger.is_complete()
        assert ledger.unresolved() == []

    def test_a_run_with_no_items_is_complete_by_the_literal_rule(self, ledger: Ledger) -> None:
        """The predicate is 'no item is PLANNED or UNRESOLVED', so an empty run satisfies it.

        The ledger cannot see the planned membership, so the caller must verify coverage. This test pins the literal
        rule and is flagged to the lead.
        """
        assert ledger.is_complete()


class TestCounts:
    def test_counts_tallies_each_disposition_with_zeros_for_absent_ones(self, ledger: Ledger) -> None:
        ledger.plan(["a", "b", "c", "d", "e", "f"])
        ledger.record("b", Disposition.ACQUIRED)
        ledger.record("c", Disposition.ACQUIRED)
        ledger.record("d", Disposition.UNAVAILABLE)
        ledger.record("e", Disposition.UNRESOLVED)
        assert ledger.counts() == {
            Disposition.PLANNED: 2,
            Disposition.ACQUIRED: 2,
            Disposition.UNAVAILABLE: 1,
            Disposition.EXCLUDED: 0,
            Disposition.UNRESOLVED: 1,
        }

    def test_counts_of_a_run_with_no_records_are_all_zero(self, ledger: Ledger) -> None:
        assert ledger.counts() == {member: 0 for member in Disposition}


class TestResumability:
    def test_reopening_the_same_path_and_run_sees_the_prior_records(self, path: Path) -> None:
        first = Ledger(path, run_id=RUN)
        first.plan(["a", "b", "c"])
        first.record("a", Disposition.ACQUIRED)
        first.record("b", Disposition.UNRESOLVED, error_class="ConnectionError")

        second = Ledger(path, run_id=RUN)
        assert second.disposition("a") is Disposition.ACQUIRED
        assert second.disposition("b") is Disposition.UNRESOLVED
        assert second.disposition("c") is Disposition.PLANNED
        assert second.unresolved() == ["b", "c"]
        assert second.counts() == first.counts()

    def test_a_restart_that_replans_repeats_no_completed_work(self, path: Path) -> None:
        first = Ledger(path, run_id=RUN)
        first.plan(["a", "b", "c"])
        first.record("a", Disposition.ACQUIRED)
        first.record("b", Disposition.UNAVAILABLE)

        restarted = Ledger(path, run_id=RUN)
        restarted.plan(["a", "b", "c"])
        assert restarted.unresolved() == ["c"]
        restarted.record("a", Disposition.UNRESOLVED)
        restarted.record("b", Disposition.ACQUIRED)
        assert restarted.disposition("a") is Disposition.ACQUIRED
        assert restarted.disposition("b") is Disposition.UNAVAILABLE
        assert restarted.unresolved() == ["c"]

    def test_an_unresolved_item_left_by_an_interruption_is_retried_after_restart(self, path: Path) -> None:
        first = Ledger(path, run_id=RUN)
        first.plan(["a"])
        first.record("a", Disposition.UNRESOLVED)

        restarted = Ledger(path, run_id=RUN)
        assert restarted.unresolved() == ["a"]
        restarted.record("a", Disposition.ACQUIRED)
        assert restarted.disposition("a") is Disposition.ACQUIRED
        assert restarted.is_complete()

    def test_a_terminal_disposition_stays_sticky_across_a_reopen(self, path: Path) -> None:
        first = Ledger(path, run_id=RUN)
        first.plan(["a"])
        first.record("a", Disposition.EXCLUDED)

        second = Ledger(path, run_id=RUN)
        second.record("a", Disposition.UNRESOLVED)
        assert second.disposition("a") is Disposition.EXCLUDED


class TestRunIndependence:
    def test_two_runs_on_one_file_do_not_share_dispositions(self, path: Path) -> None:
        one = Ledger(path, run_id="run-1")
        two = Ledger(path, run_id="run-2")
        one.plan(["x"])
        one.record("x", Disposition.ACQUIRED)
        assert two.disposition("x") is None
        two.plan(["x"])
        assert two.disposition("x") is Disposition.PLANNED
        two.record("x", Disposition.UNRESOLVED)
        assert two.disposition("x") is Disposition.UNRESOLVED
        assert one.disposition("x") is Disposition.ACQUIRED

    def test_each_run_holds_its_own_unresolved_list_and_counts(self, path: Path) -> None:
        one = Ledger(path, run_id="run-1")
        two = Ledger(path, run_id="run-2")
        one.plan(["x", "y"])
        one.record("y", Disposition.ACQUIRED)
        two.plan(["z"])
        assert one.unresolved() == ["x"]
        assert two.unresolved() == ["z"]
        assert one.counts()[Disposition.PLANNED] == 1
        assert two.counts()[Disposition.PLANNED] == 1
        assert two.counts()[Disposition.ACQUIRED] == 0
