# SPDX-License-Identifier: Apache-2.0
"""Numeric and evidence boundaries for the optional selected-row view."""
import json
import sys

import pytest

from omega_lock.selected_comparison import selected_comparison_v1
from selected_comparison_demo import main, sample_run


def _compare(holdout, test, *, checked=False):
    result, records = sample_run(3)
    report = json.loads(json.dumps(vars(result)))
    report["walk_forward"]["test_fitnesses"][2] = test
    report["holdout_result"]["fitness"] = holdout
    records[-2]["fitness"] = test
    records[-1]["fitness"] = holdout
    return selected_comparison_v1(report, returns=records if checked else None)


@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize(("integer", "floating", "expected"), [
    (2**53 + 1, float(2**53), 1.0),
    (2**53 + 1, float(2**53 + 2), -1.0),
    (-(2**53 + 1), -float(2**53), -1.0),
    (2**53, float(2**53), 0.0),
    (10**18 + 129, float(10**18 + 128), 1.0),
    (2**1024, sys.float_info.max, float(2**971)),
    (0, float.fromhex("0x1p-1074"), -float.fromhex("0x1p-1074")),
])
def test_mixed_pair_rounds_only_after_subtraction(integer, floating, expected, checked):
    for holdout, test, delta in [(integer, floating, expected), (floating, integer, -expected)]:
        view = _compare(holdout, test, checked=checked)
        assert view["status"] == "CONDITIONAL" and view["reason"] is None
        assert view["test_index"] == 2
        assert view["holdout_fitness"] == holdout and view["test_fitness"] == test
        assert type(view["holdout_minus_selected_test"]) is float
        assert view["holdout_minus_selected_test"] == delta


@pytest.mark.parametrize(("holdout", "test"), [
    (2**53 + 1, 0), (10**400, 10**400 - 1), (0, 10**400), (10**400, 10**400),
])
def test_integer_scores_and_difference_need_no_float_conversion(holdout, test):
    view = _compare(holdout, test)
    assert view["status"] == "CONDITIONAL"
    assert type(view["holdout_minus_selected_test"]) is int
    assert view["holdout_minus_selected_test"] == holdout - test


@pytest.mark.parametrize("value", [False, True, float("nan"), float("inf"), -float("inf")])
def test_invalid_operand_is_never_a_measurement(value):
    for pair in [(value, 1), (1, value)]:
        view = _compare(*pair)
        assert view["status"] == "INCONSISTENT" and view["reason"] == "INVALID_SCORE"
        assert view["holdout_minus_selected_test"] is None


@pytest.mark.parametrize(("a", "b"), [
    (sys.float_info.max, -sys.float_info.max), (10**400, 0.0), (2**1023, -sys.float_info.max),
])
def test_overflow_cannot_become_a_tie_or_a_missing_test(a, b):
    for pair in [(a, b), (b, a)]:
        view = _compare(*pair)
        assert view["status"] == "INCONSISTENT" and view["reason"] == "DELTA_OVERFLOW"
        assert view["holdout_minus_selected_test"] is None


def test_inconsistent_trail_takes_precedence_over_outside_budget():
    result, records = sample_run(2)
    report = vars(result)
    assert selected_comparison_v1(report)["reason"] == "OUTSIDE_TEST_TOP_N"
    records[-1]["fitness"] += 1
    view = selected_comparison_v1(report, returns=records)
    assert view["status"] == "INCONSISTENT" and view["reason"] == "RETURN_VALUES"
    assert view["holdout_minus_selected_test"] is None


def test_offline_example_shows_the_two_budgets(capsys):
    main()
    assert capsys.readouterr().out.splitlines() == [
        "top_n=3 CONDITIONAL delta=7.0 reason=None",
        "top_n=2 UNMEASURED delta=None reason=OUTSIDE_TEST_TOP_N",
    ]
