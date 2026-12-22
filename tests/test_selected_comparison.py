# SPDX-License-Identifier: Apache-2.0
"""Small independent fixtures for the opt-in single-run comparison."""

from copy import deepcopy
import json
import pytest

from omega_lock.selected_comparison import selected_comparison_v1 as read


def _pair():
    grid = [{"idx": j, "fitness": f, "n_trials": 10, "unlocked": {"x": x}}
            for j, (f, x) in enumerate([(7., 1), (10., 3), (7., 1)])]
    report = {
        "schema_version": "omega-lock.p1-result.v2", "status": "PASS",
        "constraint_policy": "hard_fail", "config_full": {"constraint_policy": "hard_fail"},
        "search_settings": {"method": "zooming_grid", "walk_forward_top_n": 3},
        "grid_results": grid, "grid_best": dict(grid[0]),
        "walk_forward": {"top_n": 3, "train_fitnesses": [10., 7., 7.],
                         "test_fitnesses": [11., -3., 12.], "test_n_trials": [8, 9, 10],
                         "test_best_params": {"x": 3, "z": 2},
                         "test_best_fitness": 11., "test_best_trades": 8},
        "holdout_result": {"params": {"x": 1, "z": 2}, "fitness": 4., "n_trials": 20,
                           "fitness_vs_test": -7.},
    }
    trail = []
    for phase, role, x, f, count in (
        ("baseline", "train", 1, 0., 10),
        ("grid", "train", 1, 7., 10),
        ("grid", "train", 3, 10., 10),
        ("grid", "train", 1, 7., 10),
        ("walk_forward", "test", 3, 11., 8),
        ("walk_forward", "test", 1, -3., 9),
        ("walk_forward", "test", 1, 12., 10),
        ("holdout", "holdout", 1, 4., 20),
    ):
        trail.append(dict(call_index=len(trail), round_index=0, phase=phase, target_role=role,
                          params={"x": x, "z": 2}, fitness=f, n_trials=count,
                          constraints_failed=["bound"] if role == "train" and x == 3 else []))
    return json.loads(json.dumps(report)), trail


def test_tie_and_duplicate_coordinates_use_first_occurrence_and_keep_original():
    report, trail = _pair()
    original = deepcopy((report, trail))
    for records, evidence in [(None, "STATIC_REPORT"), (trail, "RETURNS_MATCHED")]:
        view = read(report, returns=records)
        assert view["evidence"] == evidence and view["status"] == "CONDITIONAL"
        assert (view["grid_idx"], view["train_rank"], view["test_index"]) == (0, 1, 1)
        assert view["holdout_minus_selected_test"] == 7.
        view["selected_params"]["x"] = 9
    assert original == (report, trail)


def test_untested_has_no_delta():
    r, _ = _pair()
    w = r["walk_forward"]
    w["top_n"] = r["search_settings"]["walk_forward_top_n"] = 2
    for key in ("train_fitnesses", "test_fitnesses", "test_n_trials"):
        w[key].pop()
    r["grid_best"] = deepcopy(r["grid_results"][2])
    row = read(r)
    assert row["reason"] == "OUTSIDE_TEST_TOP_N"
    assert row["train_rank"] == 2 and row["test_index"] is None
    assert row["test_fitness"] is row["holdout_minus_selected_test"] is None


def test_diagnostic_has_no_authorization_or_effect_on_source_gate():
    r, _ = _pair()
    r["status"] = "FAIL:HOLDOUT"
    r["holdout_result"]["fitness_vs_test"] = 123.
    assert read(r)["source_status"] == "FAIL:HOLDOUT"
    assert read(r)["holdout_minus_selected_test"] == 7.
    r["status"] = "FAIL:KC-2"
    r["grid_best"] = None
    assert read(r)["reason"] == "MISSING_OBSERVATIONS"
    r["schema_version"] = "omega-lock.iterative-result.v2"
    assert read(r)["reason"] == "UNSUPPORTED_REPORT"


@pytest.mark.parametrize(("path", "value"), [
    (("grid_best", "idx"), False),
    (("grid_results", 1, "idx"), 2),
    (("grid_results", 0, "fitness"), 1.),
    (("grid_results", 2, "fitness"), float("nan")),
    (("holdout_result", "params", "x"), True),
    (("holdout_result", "params", "z"), 3),
    (("holdout_result", "fitness"), float("inf")),
    (("walk_forward", "test_n_trials"), []),
    (("walk_forward", "train_fitnesses", 2), 4.),
    (("walk_forward", "test_fitnesses", 2), None),
    (("walk_forward", "test_fitnesses", 0), 12.),
    (("config_full", "constraint_policy"), "record"),
    (("search_settings", "method"), "iterative_grid"),
])
def test_structural_contradictions(path, value):
    r, _ = _pair()
    dst = r
    for key in path[:-1]:
        dst = dst[key]
    dst[path[-1]] = value
    view = read(r)
    assert view["status"] == "INCONSISTENT"
    assert view["holdout_minus_selected_test"] is None


@pytest.mark.parametrize(("position", "key", "value"), [
    (0, "call_index", True), (1, "constraints_failed", ["cap"]),
    (5, "fitness", 0.), (5, "n_trials", 11), (5, "round_index", 1),
    (4, "target_role", "train"), (7, "params", {"x": 1, "z": 3}),
])
def test_disagreement_never_falls_back_to_static(position, key, value):
    r, trail = _pair()
    trail[position][key] = value
    assert read(r, returns=trail)["status"] == "INCONSISTENT"
    assert read(r, returns=[])["holdout_minus_selected_test"] is None
    assert read(r, returns=trail[1:])["holdout_minus_selected_test"] is None


def test_static_cannot_recognize_a_plausible_changed_score():
    r, trail = _pair()
    r["walk_forward"]["test_fitnesses"][1] = -4.
    assert read(r)["holdout_minus_selected_test"] == 8.
    assert read(r, returns=trail)["reason"] == "RETURN_VALUES"
