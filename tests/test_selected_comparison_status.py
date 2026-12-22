# SPDX-License-Identifier: Apache-2.0
"""The source status is well formed and its CONSTRAINTS entry fits the evidence."""
from copy import deepcopy
from itertools import combinations, count, product
from typing import Any

import pytest

from omega_lock import (
    AuditedRun, AuditingTarget, CallableAdapter, Constraint, KCThresholds, P1Config, ParamSpec,
    run_p1,
)
from omega_lock.selected_comparison import selected_comparison_v1

Report = dict[str, Any]
Trail = list[dict[str, Any]]

TOP_N = 2
# Training scores for depths 1 to 4.
RISING = (2.0, 4.0, 6.0, 8.0)
TIED_LEADERS = (8.0, 4.0, 8.0, 8.0)
ALL_TIED = (5.0, 5.0, 5.0, 5.0)
# Every set of allowed depths, from none to all four.
ALLOWED_SETS = [depths for size in range(5) for depths in combinations((1, 2, 3, 4), size)]

LENIENT: dict[str, Any] = {
    "kc_thresholds": KCThresholds.pure_objective(gini_min=0.0, pearson_min=-1.0),
}
# KC-1, KC-3, KC-4 and the holdout gate all fail. KC-2 passes, so the run completes.
STRICT: dict[str, Any] = {
    "kc_thresholds": KCThresholds(
        time_box_seconds=-1.0, gini_min=0.0, trade_count_min=50, trade_ratio_min=2.0),
    "holdout_mode": "gate", "holdout_min_fitness": 1e9,
}

both_evidence_paths = pytest.mark.parametrize("checked", [False, True], ids=["static", "returns"])


def _run(policy: str, scores: tuple[float, ...], allowed: tuple[int, ...],
         **settings: Any) -> tuple[Report, Trail]:
    """Run depths 1 to 4 through run_p1. Only the allowed depths are feasible."""
    specs = [ParamSpec("depth", "int", 2, 1, 4), ParamSpec("offset", "int", 0, -1, 1)]
    trail: list[AuditedRun] = []
    counter = count()
    allowed_depth = Constraint("allowed_depth", lambda p, r: p["depth"] in allowed)

    def audit(role: str, target: CallableAdapter) -> AuditingTarget:
        return AuditingTarget(
            target, target_role=role, shared_trail=trail, shared_counter=counter,
            constraints=[allowed_depth] if role == "train" else [],
        )

    config = P1Config(
        unlock_k=1, grid_points_per_axis=4, walk_forward_top_n=TOP_N, constraint_policy=policy,
        grid_verbose=False, stress_verbose=False, **{**LENIENT, **settings},
    )
    result = run_p1(
        audit("train", CallableAdapter(lambda p: scores[p["depth"] - 1], specs)), config,
        test_target=audit("test", CallableAdapter(lambda p: 7 * p["depth"] - 17, specs)),
        holdout_target=audit("holdout", CallableAdapter(lambda p: 2 * p["depth"], specs)),
    )
    return vars(result), [vars(row) for row in trail]


def _expected(report: Report, policy: str, allowed: tuple[int, ...]) -> tuple[bool, int]:
    """Control: whether hard_fail must block the run, and the selected training rank."""
    grid = report["grid_results"]
    rows = range(len(grid))
    feasible = [i for i in rows if grid[i]["unlocked"]["depth"] in allowed]
    pool = feasible if feasible and policy != "record" else list(rows)
    selected = max(pool, key=lambda i: grid[i]["fitness"])
    order = sorted(rows, key=lambda i: grid[i]["fitness"], reverse=True)
    return policy == "hard_fail" and not feasible, order.index(selected)


def _refusal(reason: str) -> dict[str, Any]:
    """The complete refusal, without source_status or any other partial field."""
    return {
        "schema": "omega-lock.selected-comparison.v1", "status": "INCONSISTENT",
        "reason": reason, "evidence": "NONE", "grid_idx": None, "train_rank": None,
        "test_index": None, "test_fitness": None, "holdout_fitness": None,
        "holdout_minus_selected_test": None,
    }


@pytest.mark.parametrize("zoom_rounds", [1, 2], ids=["grid", "zooming"])
@pytest.mark.parametrize("settings", [LENIENT, STRICT], ids=["lenient", "strict"])
@pytest.mark.parametrize("policy", ["record", "prefer_feasible", "hard_fail"])
def test_generated_runs_are_accepted_and_their_edited_status_is_not(policy, settings, zoom_rounds):
    undetermined = 0
    for scores, allowed in product((RISING, TIED_LEADERS, ALL_TIED), ALLOWED_SETS):
        report, trail = _run(policy, scores, allowed, zoom_rounds=zoom_rounds, **settings)
        blocked, rank = _expected(report, policy, allowed)
        status = report["status"]
        names = [] if status == "PASS" else status.removeprefix("FAIL:").split(",")
        assert ("CONSTRAINTS" in names) == blocked
        if settings is STRICT:
            assert names == ["CONSTRAINTS"] * blocked + ["KC-4", "KC-1", "KC-3", "HOLDOUT"]
        for returns, evidence in [(None, "STATIC_REPORT"), (trail, "RETURNS_MATCHED")]:
            view = selected_comparison_v1(report, returns=returns)
            assert view["status"] == ("CONDITIONAL" if rank < TOP_N else "UNMEASURED")
            assert (view["evidence"], view["source_status"]) == (evidence, status)
            assert view["train_rank"] == rank

        # Drop or add only the CONSTRAINTS entry.
        if blocked:
            names.remove("CONSTRAINTS")
        else:
            names.insert(0, "CONSTRAINTS")
        edited = {**report, "status": "FAIL:" + ",".join(names) if names else "PASS"}
        assert selected_comparison_v1(edited, returns=trail) == _refusal("RETURN_STATUS")
        static = selected_comparison_v1(edited)
        if policy == "hard_fail" and rank == 0:
            # Without returns the leader could be feasible or a fallback.
            assert (static["status"], static["evidence"]) == ("CONDITIONAL", "STATIC_REPORT")
            assert static["source_status"] == edited["status"]
            undetermined += 1
        else:
            assert static == _refusal("CONSTRAINT_STATUS")
    assert (undetermined > 0) == (policy == "hard_fail")


def test_a_row_tied_with_the_training_leader_is_not_the_fallback():
    report, trail = _run("hard_fail", TIED_LEADERS, (3,))
    view = selected_comparison_v1(report)
    assert (view["grid_idx"], view["train_rank"], view["train_fitness"]) == (2, 1, 8.0)
    edited = {**report, "status": "FAIL:CONSTRAINTS"}
    before = deepcopy((edited, trail))
    assert selected_comparison_v1(edited) == _refusal("CONSTRAINT_STATUS")
    assert selected_comparison_v1(edited, returns=trail) == _refusal("RETURN_STATUS")
    assert (edited, trail) == before


def test_a_status_contradiction_takes_precedence_over_outside_budget():
    report, _ = _run("hard_fail", RISING, (1, 2))
    assert selected_comparison_v1(report)["reason"] == "OUTSIDE_TEST_TOP_N"
    edited = {**report, "status": "FAIL:CONSTRAINTS"}
    assert selected_comparison_v1(edited) == _refusal("CONSTRAINT_STATUS")


@both_evidence_paths
@pytest.mark.parametrize(("allowed", "statuses"), [
    ((), ["FAIL:CONSTRAINTS", "FAIL:CONSTRAINTS,KC-4,KC-1,KC-3,HOLDOUT", "FAIL:KC-4,CONSTRAINTS"]),
    ((3,), ["PASS", "FAIL:KC-1", "FAIL:KC-2", "FAIL:KC-3", "FAIL:KC-4", "FAIL:HOLDOUT",
            "FAIL:KC-4,KC-1,KC-3,HOLDOUT", "FAIL:HOLDOUT,KC-4", "FAIL:KC-4a", "FAIL:KC-12",
            "FAIL:LATENCY_BUDGET", "FAIL:SLICE2-MIN_SCORE", "FAIL:CONSTRAINTS_SOFT"]),
], ids=["no-feasible-row", "feasible-row"])
def test_well_formed_names_are_kept(allowed, statuses, checked):
    report, trail = _run("hard_fail", RISING, allowed)
    for status in statuses:
        view = selected_comparison_v1(
            {**report, "status": status}, returns=trail if checked else None)
        assert (view["status"], view["source_status"]) == ("CONDITIONAL", status)


class _Text(str):
    """A string subclass, which decoded JSON never contains."""


MALFORMED: list[Any] = [
    # Neither PASS nor a FAIL list.
    "", " ", "FAIL", "PASS ", " PASS", "PASS\n", "pass", "PASS:CONSTRAINTS", "PASS,CONSTRAINTS",
    "fail:CONSTRAINTS", " FAIL:CONSTRAINTS", "FAIL :CONSTRAINTS", "FAILED:CONSTRAINTS",
    # Empty lists and empty names.
    "FAIL:", "FAIL:,", "FAIL: ", "FAIL:,CONSTRAINTS", "FAIL:CONSTRAINTS,", "FAIL:CONSTRAINTS,,KC-4",
    # Padding, including characters that are easy to miss.
    "FAIL: CONSTRAINTS", "FAIL:CONSTRAINTS ", "FAIL:CONSTRAINTS\n", "FAIL:CONSTRAINTS\t",
    "FAIL:CONSTRAINTS, KC-4", "FAIL:CONSTRAINTS ,KC-4", "FAIL:CONSTRAINTS\u00a0",
    "FAIL:CONSTRAINTS\u200b",
    # run_p1 reports each name at most once.
    "FAIL:CONSTRAINTS,CONSTRAINTS", "FAIL:CONSTRAINTS,KC-4,KC-4",
    # Case variants and lookalikes of a known name.
    "FAIL:constraints", "FAIL:Constraints", "FAIL:\u0421ONSTRAINTS", "FAIL:CONSTRAINTS,KC-\uff14",
    # Other malformed names.
    "FAIL:FAIL:CONSTRAINTS", "FAIL:CONSTRAINTS;KC-4", "FAIL:CONSTRAINTS,KC 4", "FAIL:CONSTRAINTS,4",
    "FAIL:CONSTRAINTS,KC-", "FAIL:CONSTRAINTS,-4", "FAIL:CONSTRAINTS,KC--4", "FAIL:CONSTRAINTS_",
    # Not a built-in string.
    None, True, 0, b"PASS", ["PASS"], _Text("FAIL:CONSTRAINTS"),
]


@both_evidence_paths
@pytest.mark.parametrize("status", MALFORMED, ids=ascii)
def test_malformed_status_is_refused(status, checked):
    report, trail = _run("hard_fail", RISING, ())
    returns = trail if checked else None
    assert report["status"] == "FAIL:CONSTRAINTS"
    assert selected_comparison_v1(report, returns=returns)["status"] == "CONDITIONAL"
    edited = {**report, "status": status}
    assert selected_comparison_v1(edited, returns=returns) == _refusal("SOURCE_STATUS")


def test_an_early_stop_is_still_unmeasured():
    report, trail = _run("hard_fail", RISING, (), kc_thresholds=KCThresholds(gini_min=2.0))
    assert report["status"] == "FAIL:KC-2"
    for returns in (None, trail):
        view = selected_comparison_v1(report, returns=returns)
        assert (view["status"], view["reason"]) == ("UNMEASURED", "MISSING_OBSERVATIONS")
