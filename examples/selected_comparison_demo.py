# SPDX-License-Identifier: Apache-2.0
"""Compare the same constrained choice under two walk-forward budgets."""
from itertools import count
from typing import Any

from omega_lock import (
    AuditedRun, AuditingTarget, CallableAdapter, Constraint, KCThresholds,
    P1Config, P1Result, ParamSpec, run_p1,
)
from omega_lock.selected_comparison import selected_comparison_v1


def sample_run(top_n: int) -> tuple[P1Result, list[dict[str, Any]]]:
    """Four depths, one fixed offset and three synthetic scoring functions."""
    specs = [ParamSpec("depth", "int", 2, 1, 4), ParamSpec("offset", "float", 0.0, -1.0, 1.0)]
    trail: list[AuditedRun] = []
    counter = count()
    limit = Constraint("depth_limit", lambda p, r: p["depth"] <= 2)

    def audit(role: str, target: CallableAdapter) -> AuditingTarget:
        return AuditingTarget(
            target, target_role=role, shared_trail=trail, shared_counter=counter,
            constraints=[limit] if role == "train" else [],
        )

    config = P1Config(
        unlock_k=1, grid_points_per_axis=4, walk_forward_top_n=top_n,
        constraint_policy="hard_fail", kc_thresholds=KCThresholds.pure_objective(),
        grid_verbose=False, stress_verbose=False,
    )
    train = CallableAdapter(lambda p: 2 * p["depth"] + 0.1 * p["offset"], specs)
    test = CallableAdapter(lambda p: 7 * p["depth"] - 17, specs)
    holdout = CallableAdapter(lambda p: 2 * p["depth"], specs)
    result = run_p1(
        audit("train", train), config, test_target=audit("test", test),
        holdout_target=audit("holdout", holdout),
    )
    return result, [vars(row) for row in trail]


def main() -> None:
    for budget in (3, 2):
        result, records = sample_run(budget)
        view = selected_comparison_v1(vars(result), returns=records)
        assert view["evidence"] == "RETURNS_MATCHED"
        assert view["selected_params"]["depth"] == 2 and view["train_rank"] == 2
        assert result.holdout_result and result.holdout_result["fitness_vs_test"] == -7.0
        delta = view["holdout_minus_selected_test"]
        if budget == 3:
            assert view["status"] == "CONDITIONAL" and view["test_index"] == 2
            assert view["test_fitness"] == -3.0 and delta == 7.0
        else:
            assert view["status"] == "UNMEASURED" and view["reason"] == "OUTSIDE_TEST_TOP_N"
            assert view["test_index"] is view["test_fitness"] is delta is None
        print(f"top_n={budget} {view['status']} delta={delta} reason={view['reason']}")


if __name__ == "__main__":
    main()
