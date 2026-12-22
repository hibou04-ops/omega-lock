# SPDX-License-Identifier: Apache-2.0
"""Refusals stay blank while measured and partly observed rows keep their fields."""
from copy import deepcopy
import json
import sys
from typing import Any

import pytest

from omega_lock import CallableAdapter
from omega_lock.selected_comparison import selected_comparison_v1
from selected_comparison_demo import sample_run

MAX = sys.float_info.max
# Halfway between MAX and 2**1024. Rounding to even makes this the first overflow.
FIRST_OVERFLOW = 2**1024 - 2**970

both_evidence_paths = pytest.mark.parametrize("checked", [False, True], ids=["static", "returns"])


def _single(holdout: Any, test: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One grid row, selected and tested with the same parameters."""
    report: dict[str, Any] = {
        "schema_version": "omega-lock.p1-result.v2", "status": "PASS",
        "constraint_policy": "record", "config_full": {"constraint_policy": "record"},
        "search_settings": {"method": "grid", "walk_forward_top_n": 10},
        "grid_results": [{"idx": 0, "fitness": 5.0, "n_trials": 10, "unlocked": {"x": 1}}],
        "grid_best": {"idx": 0, "fitness": 5.0, "n_trials": 10, "unlocked": {"x": 1}},
        "walk_forward": {"top_n": 1, "train_fitnesses": [5.0], "test_fitnesses": [test],
                         "test_n_trials": [8], "test_best_params": {"x": 1},
                         "test_best_fitness": test, "test_best_trades": 8},
        "holdout_result": {"params": {"x": 1}, "fitness": holdout, "n_trials": 20},
    }
    calls: list[tuple[str, str, Any, int]] = [
        ("baseline", "train", 0.0, 10), ("grid", "train", 5.0, 10),
        ("walk_forward", "test", test, 8), ("holdout", "holdout", holdout, 20),
    ]
    trail: list[dict[str, Any]] = [
        {"call_index": i, "round_index": 0, "phase": phase, "target_role": role,
         "params": {"x": 1}, "fitness": fitness, "n_trials": trials, "constraints_failed": []}
        for i, (phase, role, fitness, trials) in enumerate(calls)
    ]
    return report, trail


def _view(holdout: Any, test: Any, checked: bool) -> dict[str, Any]:
    report, trail = _single(holdout, test)
    return selected_comparison_v1(report, returns=trail if checked else None)


def _refusal(reason: str) -> dict[str, Any]:
    """The complete refusal. Extra or populated fields must fail the comparison."""
    return {
        "schema": "omega-lock.selected-comparison.v1", "status": "INCONSISTENT",
        "reason": reason, "evidence": "NONE", "grid_idx": None, "train_rank": None,
        "test_index": None, "test_fitness": None, "holdout_fitness": None,
        "holdout_minus_selected_test": None,
    }


def _direct_lookup(report: dict[str, Any]) -> Any:
    """Control: sort by training score, then index the test list without any checks."""
    grid = report["grid_results"]
    order = sorted(range(len(grid)), key=lambda i: grid[i]["fitness"], reverse=True)
    rank = order.index(report["grid_best"]["idx"])
    return report["holdout_result"]["fitness"] - report["walk_forward"]["test_fitnesses"][rank]


@both_evidence_paths
@pytest.mark.parametrize(("a", "b"), [
    (1e308, -1e308), (10**400, 0.5), (2**1024, -1.0), (FIRST_OVERFLOW, 0.0),
], ids=["floats", "huge-int", "int-past-range", "first-overflow"])
def test_overflow_is_a_blank_refusal(a, b, checked):
    for holdout, test in [(a, b), (b, a)]:
        report, trail = _single(holdout, test)
        original = deepcopy((report, trail))
        view = selected_comparison_v1(report, returns=trail if checked else None)
        assert view == _refusal("DELTA_OVERFLOW")
        assert (report, trail) == original


@both_evidence_paths
def test_other_contradictions_share_the_blank_refusal(checked):
    assert _view(float("inf"), 1.0, checked) == _refusal("INVALID_SCORE")
    report, trail = _single(4.0, 1.0)
    report["holdout_result"]["params"] = {"x": 2}
    assert selected_comparison_v1(report, returns=trail if checked else None) == (
        _refusal("PARAMETERS"))


@both_evidence_paths
@pytest.mark.parametrize(("holdout", "test", "delta"), [
    (FIRST_OVERFLOW - 1, 0.0, MAX), (0.0, FIRST_OVERFLOW - 1, -MAX),
    (MAX / 2, -MAX / 2, MAX), (-MAX / 2, MAX / 2, -MAX), (1e308, 1e308, 0.0),
], ids=["mixed", "mixed-reversed", "floats", "floats-reversed", "tie"])
def test_largest_finite_differences_keep_the_full_measurement(holdout, test, delta, checked):
    assert _view(holdout, test, checked) == {
        "schema": "omega-lock.selected-comparison.v1", "status": "CONDITIONAL", "reason": None,
        "evidence": "RETURNS_MATCHED" if checked else "STATIC_REPORT",
        "grid_idx": 0, "train_rank": 0, "test_index": 0,
        "test_fitness": test, "holdout_fitness": holdout, "holdout_minus_selected_test": delta,
        "source_status": "PASS", "constraint_policy": "record",
        "selected_params": {"x": 1}, "train_fitness": 5.0,
    }


@both_evidence_paths
def test_untested_row_keeps_its_partial_observations(checked):
    result, records = sample_run(2)
    report = json.loads(json.dumps(vars(result)))
    walk, held = report["walk_forward"], report["holdout_result"]
    # The leader's score would overflow against this holdout. It must never be used.
    walk["test_fitnesses"][0] = walk["test_best_fitness"] = records[-3]["fitness"] = -1e308
    held["fitness"] = records[-1]["fitness"] = 1e308
    view = selected_comparison_v1(report, returns=records if checked else None)
    assert (view["status"], view["reason"]) == ("UNMEASURED", "OUTSIDE_TEST_TOP_N")
    assert view["evidence"] == ("RETURNS_MATCHED" if checked else "STATIC_REPORT")
    assert (view["grid_idx"], view["train_rank"]) == (1, 2)
    assert (view["train_fitness"], view["holdout_fitness"]) == (4.0, 1e308)
    assert view["selected_params"] == held["params"]
    assert view["source_status"] == result.status
    assert view["test_index"] is view["test_fitness"] is None
    assert view["holdout_minus_selected_test"] is None


@both_evidence_paths
@pytest.mark.parametrize("exponent", range(52, 63))
def test_neighbors_of_large_powers_keep_unit_differences(exponent, checked):
    for base in (2**exponent, -(2**exponent)):
        for step in (-1, 0, 1):
            for other, kind in [(base, int), (float(base), float)]:
                for holdout, test, delta in [(base + step, other, step),
                                             (other, base + step, -step)]:
                    view = _view(holdout, test, checked)
                    assert view["status"] == "CONDITIONAL"
                    assert type(view["holdout_minus_selected_test"]) is kind
                    assert view["holdout_minus_selected_test"] == delta


def test_reordered_records_are_refused_even_when_renumbered():
    result, records = sample_run(3)
    report = vars(result)
    swapped = [*records[:-3], records[-2], records[-3], records[-1]]
    assert selected_comparison_v1(report, returns=swapped) == _refusal("RETURN_ORDER")
    renumbered = [{**row, "call_index": i} for i, row in enumerate(swapped)]
    assert selected_comparison_v1(report, returns=renumbered) == _refusal("RETURN_COORDINATES")


def test_direct_lookup_agrees_on_clean_records_but_misses_a_contradiction():
    result, records = sample_run(3)
    report = json.loads(json.dumps(vars(result)))
    clean = selected_comparison_v1(report, returns=records)
    assert clean["holdout_minus_selected_test"] == _direct_lookup(report) == 7.0
    report["walk_forward"]["test_fitnesses"][2] = -4.0
    assert _direct_lookup(report) == 8.0
    assert selected_comparison_v1(report, returns=records) == _refusal("RETURN_VALUES")


def test_only_the_test_budget_adds_evaluations(monkeypatch):
    calls: list[dict[str, Any]] = []
    evaluate = CallableAdapter.evaluate

    def counted(self, params):
        calls.append(params)
        return evaluate(self, params)

    monkeypatch.setattr(CallableAdapter, "evaluate", counted)
    spent = []
    for budget in (2, 3):
        calls.clear()
        result, records = sample_run(budget)
        spent.append(len(calls))
        assert len(calls) == len(records)
        selected_comparison_v1(vars(result))
        selected_comparison_v1(vars(result), returns=records)
        assert len(calls) == spent[-1]
    assert spent[1] - spent[0] == 1
