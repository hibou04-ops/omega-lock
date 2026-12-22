# SPDX-License-Identifier: Apache-2.0
"""Copies of one score agree in type and value, and the status fits the return records."""
from collections.abc import Callable
from copy import deepcopy
from itertools import count
import json
from typing import Any

import pytest

from omega_lock import (
    AuditedRun, AuditingTarget, Constraint, EvalResult, KCThresholds, P1Config, ParamSpec, run_p1,
)
from omega_lock.selected_comparison import selected_comparison_v1

Convert = Callable[[int], int | float]

# Trail positions for one baseline, four stress, four grid, three test and one holdout call.
SCORED = range(5, 13)
LEADER_TEST, SELECTED_TEST, HOLDOUT = 9, 11, 12

both_evidence_paths = pytest.mark.parametrize("checked", [False, True], ids=["static", "returns"])


class _RawTarget:
    """A custom target. Unlike CallableAdapter it leaves integer scores unconverted."""

    def __init__(self, score: Callable[[dict[str, Any]], int | float]) -> None:
        self.score = score

    def param_space(self) -> list[ParamSpec]:
        return [ParamSpec("depth", "int", 2, 1, 4), ParamSpec("offset", "int", 0, -1, 1)]

    def evaluate(self, params: dict[str, Any]) -> EvalResult:
        return EvalResult(fitness=self.score(params), sample_count=1)


def _run(policy: str, limit: int, convert: Convert = int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run depths 1 to 4 through run_p1. Only depths up to the limit are feasible."""
    trail: list[AuditedRun] = []
    counter = count()

    def audit(role: str, score: Callable[[int], int]) -> AuditingTarget:
        depth_limit = Constraint("depth_limit", lambda p, r: p["depth"] <= limit)
        return AuditingTarget(
            _RawTarget(lambda p: convert(score(p["depth"]))), target_role=role,
            shared_trail=trail, shared_counter=counter,
            constraints=[depth_limit] if role == "train" else [],
        )

    config = P1Config(
        unlock_k=1, grid_points_per_axis=4, walk_forward_top_n=3, constraint_policy=policy,
        kc_thresholds=KCThresholds.pure_objective(), grid_verbose=False, stress_verbose=False,
    )
    result = run_p1(
        audit("train", lambda depth: 2 * depth), config,
        test_target=audit("test", lambda depth: 7 * depth - 17),
        holdout_target=audit("holdout", lambda depth: 2 * depth),
    )
    return json.loads(json.dumps(vars(result))), [dict(vars(row)) for row in trail]


def _refusal(reason: str) -> dict[str, Any]:
    """The complete refusal, without source_status or any other partial field."""
    return {
        "schema": "omega-lock.selected-comparison.v1", "status": "INCONSISTENT",
        "reason": reason, "evidence": "NONE", "grid_idx": None, "train_rank": None,
        "test_index": None, "test_fitness": None, "holdout_fitness": None,
        "holdout_minus_selected_test": None,
    }


def test_hard_fail_without_a_feasible_row_cannot_report_another_status():
    report, trail = _run("hard_fail", 0)
    assert report["status"] == "FAIL:CONSTRAINTS"
    for status in ("FAIL:CONSTRAINTS", "FAIL:CONSTRAINTS,KC-4,HOLDOUT"):
        view = selected_comparison_v1({**report, "status": status}, returns=trail)
        assert (view["status"], view["evidence"]) == ("CONDITIONAL", "RETURNS_MATCHED")
        assert (view["source_status"], view["train_rank"]) == (status, 0)
    for status in ("PASS", "FAIL:KC-4", "FAIL:HOLDOUT"):
        edited = {**report, "status": status}
        assert selected_comparison_v1(edited, returns=trail) == _refusal("RETURN_STATUS")
        # The report does not record feasibility, so it cannot show this contradiction.
        static = selected_comparison_v1(edited)
        assert (static["status"], static["evidence"]) == ("CONDITIONAL", "STATIC_REPORT")
        assert static["source_status"] == status


@pytest.mark.parametrize(("policy", "limit", "rank"), [
    ("record", 0, 0), ("record", 2, 0), ("prefer_feasible", 0, 0), ("prefer_feasible", 2, 2),
    ("hard_fail", 2, 2), ("hard_fail", 4, 0),
])
def test_other_policies_and_feasible_runs_can_pass(policy, limit, rank):
    report, trail = _run(policy, limit)
    assert report["status"] == "PASS"
    view = selected_comparison_v1(report, returns=trail)
    assert (view["status"], view["evidence"]) == ("CONDITIONAL", "RETURNS_MATCHED")
    assert (view["source_status"], view["train_rank"]) == ("PASS", rank)
    edited = {**report, "status": "FAIL:CONSTRAINTS"}
    assert selected_comparison_v1(edited, returns=trail) == _refusal("RETURN_STATUS")


@both_evidence_paths
@pytest.mark.parametrize(("original", "changed"), [(int, float), (float, int)])
@pytest.mark.parametrize(("path", "reason"), [
    (("grid_best", "fitness"), "SELECTED_ROW"),
    (("grid_results", 3, "fitness"), "SELECTED_ROW"),
    (("grid_results", 2, "fitness"), "TRAIN_ORDER"),
    (("walk_forward", "train_fitnesses", 0), "TRAIN_ORDER"),
    (("walk_forward", "test_fitnesses", 0), "TEST_LEADER"),
    (("walk_forward", "test_best_fitness"), "TEST_LEADER"),
])
def test_equal_report_copies_must_share_a_type(path, reason, original, changed, checked):
    report, trail = _run("hard_fail", 4, original)
    returns = trail if checked else None
    assert selected_comparison_v1(report, returns=returns)["status"] == "CONDITIONAL"
    *parents, last = path
    field: Any = report
    for key in parents:
        field = field[key]
    assert type(field[last]) is original
    field[last] = changed(field[last])
    before = deepcopy((report, trail))
    assert selected_comparison_v1(report, returns=returns) == _refusal(reason)
    assert (report, trail) == before


@both_evidence_paths
def test_a_retyped_leader_score_cannot_replace_an_overflow(checked):
    report, trail = _run("hard_fail", 4, float)
    returns = trail if checked else None
    walk = report["walk_forward"]
    walk["test_fitnesses"][0] = walk["test_best_fitness"] = trail[LEADER_TEST]["fitness"] = 0.0
    report["holdout_result"]["fitness"] = trail[HOLDOUT]["fitness"] = 10**400
    assert selected_comparison_v1(report, returns=returns) == _refusal("DELTA_OVERFLOW")
    walk["test_fitnesses"][0] = 0
    assert selected_comparison_v1(report, returns=returns) == _refusal("TEST_LEADER")
    walk["test_best_fitness"] = trail[LEADER_TEST]["fitness"] = 0
    view = selected_comparison_v1(report, returns=returns)
    assert view["status"] == "CONDITIONAL"
    assert type(view["holdout_minus_selected_test"]) is int
    assert view["holdout_minus_selected_test"] == 10**400


def test_returns_catch_a_retyped_score_that_the_report_stores_once():
    report, trail = _run("hard_fail", 2, float)
    report["walk_forward"]["test_fitnesses"][2] = 0
    trail[SELECTED_TEST]["fitness"] = 0.0
    report["holdout_result"]["fitness"] = trail[HOLDOUT]["fitness"] = 10**400
    assert selected_comparison_v1(report)["holdout_minus_selected_test"] == 10**400
    assert selected_comparison_v1(report, returns=trail) == _refusal("RETURN_VALUES")
    trail[SELECTED_TEST]["fitness"] = 0
    view = selected_comparison_v1(report, returns=trail)
    assert (view["evidence"], view["test_index"]) == ("RETURNS_MATCHED", 2)
    assert view["holdout_minus_selected_test"] == 10**400


@pytest.mark.parametrize("position", SCORED)
@pytest.mark.parametrize(("original", "changed"), [(int, float), (float, int)])
def test_a_trail_with_integers_must_match_every_type(original, changed, position):
    report, trail = _run("hard_fail", 2, original)
    for row in trail:
        row["fitness"] = original(row["fitness"])
    assert selected_comparison_v1(report, returns=trail)["evidence"] == "RETURNS_MATCHED"
    trail[position]["fitness"] = changed(trail[position]["fitness"])
    assert selected_comparison_v1(report, returns=trail) == _refusal("RETURN_VALUES")


@pytest.mark.parametrize(("convert", "delta"), [
    (int, 7), (float, 7.0), (lambda v: v if v > 0 else v + 0.5, 6.5),
], ids=["integers", "floats", "mixed"])
def test_audited_runs_match_whatever_type_the_target_returns(convert, delta):
    report, trail = _run("hard_fail", 2, convert)
    # AuditingTarget stores floats even when the report keeps the target's integers.
    assert all(type(row["fitness"]) is float for row in trail)
    for returns, evidence in [(None, "STATIC_REPORT"), (trail, "RETURNS_MATCHED")]:
        view = selected_comparison_v1(report, returns=returns)
        assert (view["status"], view["evidence"]) == ("CONDITIONAL", evidence)
        assert (view["grid_idx"], view["train_rank"], view["test_index"]) == (1, 2, 2)
        assert type(view["holdout_minus_selected_test"]) is type(delta)
        assert view["holdout_minus_selected_test"] == delta
    trail[HOLDOUT]["fitness"] += 1
    assert selected_comparison_v1(report, returns=trail) == _refusal("RETURN_VALUES")


def test_a_float_record_cannot_confirm_an_integer_it_rounded():
    report, trail = _run("hard_fail", 2)
    report["holdout_result"]["fitness"] = 2**53
    trail[HOLDOUT]["fitness"] = float(2**53)
    view = selected_comparison_v1(report, returns=trail)
    assert view["evidence"] == "RETURNS_MATCHED"
    assert view["holdout_minus_selected_test"] == 2**53 + 3
    report["holdout_result"]["fitness"] = 2**53 + 1
    assert selected_comparison_v1(report, returns=trail) == _refusal("RETURN_VALUES")


@both_evidence_paths
def test_distinct_rows_may_tie_across_types_and_keep_grid_order(checked):
    report, trail = _run("hard_fail", 4, lambda v: 6.0 if v == 8 else v)
    assert report["walk_forward"]["train_fitnesses"] == [6, 6.0, 4]
    assert [type(f) for f in report["walk_forward"]["train_fitnesses"]] == [int, float, int]
    view = selected_comparison_v1(report, returns=trail if checked else None)
    assert view["status"] == "CONDITIONAL"
    assert (view["grid_idx"], view["train_rank"], view["test_index"]) == (2, 0, 0)
    assert view["holdout_minus_selected_test"] == 2
