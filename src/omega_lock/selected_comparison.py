# SPDX-License-Identifier: Apache-2.0
"""Read the selected row's holdout minus test score from one static P1 run.

This opt-in view never calls a target, updates a report, or issues a decision.
It cannot establish the provenance of scores or validate the inputs themselves.
"""
from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

_SCHEMA = "omega-lock.selected-comparison.v1"
# "KC-4", "CONSTRAINTS", "HOLDOUT" and any later name of the same form.
_FAILURE_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:[-_][A-Za-z0-9]+)*")
Row = dict[str, Any]


class _Mismatch(Exception):
    pass


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise _Mismatch(reason)


def _count(x: Any) -> int:
    _require(type(x) is int and x >= 0, "INVALID_COUNT_OR_INDEX")
    return x


def _score(x: Any) -> int | float:
    # isfinite coerces integers to float, which can overflow even for a tiny delta.
    _require(type(x) is int or (type(x) is float and math.isfinite(x)), "INVALID_SCORE")
    return x


def _difference(holdout: int | float, test: int | float) -> int | float:
    """Subtract validated scores without first rounding an integer to float."""
    if type(holdout) is type(test):
        delta = holdout - test
    else:
        # Fraction(float) preserves the stored binary value, including subnormals.
        try:
            delta = float(Fraction(holdout) - Fraction(test))
        except OverflowError as exc:
            raise _Mismatch("DELTA_OVERFLOW") from exc
    _require(type(delta) is int or math.isfinite(delta), "DELTA_OVERFLOW")
    return delta


def _coords(d: Any) -> Row:
    _require(type(d) is dict and bool(d), "NO_COORDINATES")
    for k, v in d.items():
        _require(type(k) is str and type(v) in (int, float, bool, str), "INVALID_COORDINATES")
        if type(v) is float:
            _require(math.isfinite(v), "INVALID_COORDINATES")
    return d


def _same(a: Any, b: Any) -> bool:
    """Copies of one value keep its type, so 0 and 0.0 are not copies."""
    return type(a) is type(b) and a == b


def _matches(params: Row, subset: Row) -> bool:
    return all(k in params and _same(params[k], v) for k, v in subset.items())


def _failed_names(status: Any) -> list[str]:
    """Split "FAIL:<name>[,<name>...]" into its distinct names. "PASS" has none."""
    _require(type(status) is str, "SOURCE_STATUS")
    if status == "PASS":
        return []
    _require(status.startswith("FAIL:"), "SOURCE_STATUS")
    names = status.removeprefix("FAIL:").split(",")
    _require(all(_FAILURE_NAME.fullmatch(name) for name in names) and
             len(set(names)) == len(names), "SOURCE_STATUS")
    return names


def _grid_row(row: Row, i: int) -> None:
    _require(_count(row["idx"]) == i, "GRID_ORDER")
    _score(row["fitness"])
    _count(row["n_trials"])
    _coords(row["unlocked"])


def _check_return(row: Row, phase: str, role: str, fitness: float, trials: int,
                  params: Row, all_floats: bool) -> None:
    _require((row["phase"], row["target_role"]) == (phase, role), "RETURN_ROLE")
    seen = _coords(row["params"])
    _require(len(seen) == len(params) and _matches(seen, params), "RETURN_COORDINATES")
    score = _score(row["fitness"])
    _require((_same(score, fitness) or (all_floats and score == fitness)) and
             _count(row["n_trials"]) == trials, "RETURN_VALUES")


def _check_trail(trail: list[Row], grid: list[Row], order: list[int], idx: int,
                 wf: Row, held: Row, policy: str, failed: list[str]) -> None:
    """Cross-check a serial, shared, 0-based AuditingTarget trail, no SC2."""
    n = wf["top_n"]
    start = len(trail) - len(grid) - n - 1
    _require(start >= 1, "INCOMPLETE_TRAIL")
    for j, row in enumerate(trail):
        _require(_count(row["call_index"]) == j and _count(row["round_index"]) == 0,
                 "RETURN_ORDER")
        if j < start:
            phase = "baseline" if j == 0 else "stress"
            _require(row["phase"] == phase and row["target_role"] == "train", "RETURN_PREFIX")
    # AuditingTarget stores float(score) while the report keeps a target's integers.
    # A trail with any integer score was not converted, so there every type must match.
    all_floats = all(type(row["fitness"]) is float for row in trail[start:])
    train = trail[start:start + len(grid)]
    eligible = set()
    for j, (row, g) in enumerate(zip(train, grid)):
        _check_return(row, "grid", "train", g["fitness"], g["n_trials"],
                      {**held["params"], **g["unlocked"]}, all_floats)
        failures = row["constraints_failed"]
        _require(type(failures) in (tuple, list) and all(type(f) is str for f in failures),
                 "INVALID_CONSTRAINT_RECORD")
        if not failures:
            eligible.add(j)
    expected = order[0]
    if policy != "record" and eligible:
        expected = next(j for j in order if j in eligible)
    _require(idx == expected, "RETURN_SELECTION")
    # run_p1 reports CONSTRAINTS exactly when hard_fail finds no feasible grid row.
    blocked = policy == "hard_fail" and not eligible
    _require(("CONSTRAINTS" in failed) == blocked, "RETURN_STATUS")
    for j, i in enumerate(order[:n]):
        _check_return(trail[start + len(grid) + j], "walk_forward", "test",
                      wf["test_fitnesses"][j], wf["test_n_trials"][j], train[i]["params"],
                      all_floats)
    _check_return(trail[-1], "holdout", "holdout", held["fitness"], held["n_trials"],
                  train[idx]["params"], all_floats)


def selected_comparison_v1(report: Row, *, returns: list[Row] | None = None) -> Row:
    """Explain one static maximization grid from vars(P1Result) or decoded P1 JSON.

    Supply [vars(r) for r in shared_trail] for an optional consistency check.
    Only serial baseline/stress, grid, test and holdout trails are supported.
    A match is conditional on a trusted single run, static targets, unchanged
    scores, parameters, split identities and order. Never combine rounds.
    The legacy fitness_vs_test value is neither modified nor used as a fallback.
    Integer scores retain exact integer differences. Mixed pairs round only
    the difference to float. Overflow yields INCONSISTENT with no delta.
    Copies of one score must agree in type and value. A trail of float scores
    can match integers of equal value because AuditingTarget stores floats.
    Feasibility is read from returns only, never inferred from the report.
    Without returns, a CONSTRAINTS failure still needs hard_fail and the
    training leader selected. Other well-formed failure names are not checked.
    Every INCONSISTENT view has evidence NONE and no indices, scores or delta.
    """
    # Never updated in place, so a refusal cannot carry fields from a partial success.
    out: Row = dict(schema=_SCHEMA, status="UNMEASURED", reason=None, evidence="NONE",
                    grid_idx=None, train_rank=None, test_index=None, test_fitness=None,
                    holdout_fitness=None, holdout_minus_selected_test=None)
    if type(report) is not dict or report.get("schema_version") != "omega-lock.p1-result.v2":
        return dict(out, reason="UNSUPPORTED_REPORT")
    if any(report.get(key) is None for key in ("grid_best", "walk_forward", "holdout_result")):
        return dict(out, reason="MISSING_OBSERVATIONS")
    try:
        # Declared so that the list check below keeps the row type; _grid_row checks each row.
        grid: list[Row] = report["grid_results"]
        best = report["grid_best"]
        wf, held = report["walk_forward"], report["holdout_result"]
        settings = report["search_settings"]
        policy = report["constraint_policy"]
        _require(settings["method"] in ("grid", "zooming_grid") and
                 policy in ("record", "prefer_feasible", "hard_fail") and
                 report["config_full"]["constraint_policy"] == policy, "SCOPE_OR_POLICY")
        failed = _failed_names(report["status"])
        _require(type(grid) is list and len(grid) > 0, "EMPTY_GRID")
        idx = _count(best["idx"])
        _grid_row(best, idx)
        for j, g in enumerate(grid):
            _grid_row(g, j)
            _require(g["unlocked"].keys() == best["unlocked"].keys(), "GRID_AXES")
        _require(idx < len(grid) and grid[idx] == best and
                 _same(grid[idx]["fitness"], best["fitness"]) and
                 _matches(grid[idx]["unlocked"], best["unlocked"]), "SELECTED_ROW")
        n = _count(wf["top_n"])
        _require(n > 0 and n == min(len(grid), _count(settings["walk_forward_top_n"])),
                 "TEST_BUDGET")
        order = sorted(range(len(grid)), key=lambda j: grid[j]["fitness"], reverse=True)
        rank = order.index(idx)
        _require(policy != "record" or rank == 0, "RECORD_SELECTION")
        for key in ("train_fitnesses", "test_fitnesses", "test_n_trials"):
            _require(type(wf[key]) is list and len(wf[key]) == n, "TEST_LENGTH")
        for j, i in enumerate(order[:n]):
            _require(_same(_score(wf["train_fitnesses"][j]), grid[i]["fitness"]), "TRAIN_ORDER")
            _score(wf["test_fitnesses"][j])
            _count(wf["test_n_trials"][j])
        leader = _coords(wf["test_best_params"])
        params = _coords(held["params"])
        _require(_matches(params, best["unlocked"]) and
                 _matches(leader, grid[order[0]]["unlocked"]) and
                 len(leader) == len(params) and
                 _matches(leader, {**params, **grid[order[0]]["unlocked"]}), "PARAMETERS")
        _require(_same(_score(wf["test_best_fitness"]), wf["test_fitnesses"][0]) and
                 _count(wf["test_best_trades"]) == wf["test_n_trials"][0], "TEST_LEADER")
        h = _score(held["fitness"])
        _count(held["n_trials"])
        if returns is None:
            # With no feasible row, hard_fail falls back to the first training maximum.
            # A selected leader alone does not show whether it was feasible.
            _require("CONSTRAINTS" not in failed or (policy == "hard_fail" and rank == 0),
                     "CONSTRAINT_STATUS")
        else:
            _require(type(returns) is list, "INVALID_TRAIL")
            _check_trail(returns, grid, order, idx, wf, held, policy, failed)
        seen = dict(out, grid_idx=idx, train_rank=rank, holdout_fitness=h,
                    source_status=report["status"], constraint_policy=policy,
                    selected_params=dict(params), train_fitness=best["fitness"],
                    evidence="STATIC_REPORT" if returns is None else "RETURNS_MATCHED")
        if rank >= n:
            return dict(seen, reason="OUTSIDE_TEST_TOP_N")
        t = wf["test_fitnesses"][rank]
        return dict(seen, status="CONDITIONAL", test_index=rank, test_fitness=t,
                    holdout_minus_selected_test=_difference(h, t))
    except _Mismatch as exc:
        return dict(out, status="INCONSISTENT", reason=str(exc))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError, RecursionError):
        return dict(out, status="INCONSISTENT", reason="MALFORMED_DATA")
