# omega-lock

[English](README.md) · [한국어](README.ko.md) · [한국어 별칭](README_KR.md) · [Plain English](EASY_README.md) · [0.3.15 release notes](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/docs/releases/v0.3.15.md)

[![Source version](https://img.shields.io/badge/version-0.3.15-blue.svg)](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)
[![PyPI](https://img.shields.io/pypi/v/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)
[![Python](https://img.shields.io/pypi/pyversions/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)
[![License](https://img.shields.io/pypi/l/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)

**Check a tuned candidate before you rely on it.** Compare scores for the same candidates on fresh data, enforce the limits you chose before evaluation, and see which observations support the decision.

| What you have | Where to start | What you get |
|---|---|---|
| Two aligned score lists | `omega-lock gate` or `gate_scores` | A decision on correlation and mean deterioration |
| A completed single-objective Optuna study | `audit_optuna_study` | A check on the group and the selected trial |
| A scoring function and parameter ranges | `run_p1` | Sensitivity analysis, grid search, optional constraints and walk-forward validation |
| A saved grid result | New in 0.3.15 · `selected_comparison_v1` | The selected row's test-to-holdout difference, or a reason to leave it blank |

You supply the split and the scoring rule. If you only have the winning score, collect comparable observations before using a correlation gate.

<!-- QUICKSTART_DEMO_START -->
## 10-second start: install and inspect an offline gate

From the source root containing `pyproject.toml`, use a fresh Python 3.11+ environment. Installation may need internet access. The example runs offline. For a wheel install, use `python -m pip install "omega-lock==0.3.15"` once available and try `omega-lock demo`.

```bash
python -m pip install .
python examples/quickstart_demo.py
```

```diff
- [BLOCKED] location_shift: deployment_authorized=False
- [BLOCKED] normalized_collapse: deployment_authorized=False
+ [PASS] unchanged_holdout: deployment_authorized=True
```

The first two examples preserve perfect correlation while the absolute or relative score drop exceeds its limit. The third uses identical scores. These are synthetic checks of the rules.
<!-- QUICKSTART_DEMO_END -->

The `examples/` scripts come with the [source tree](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15) and source distribution. [Installation choices](#install) include exact PyPI and source pins.

## v0.3.15 · Did the selected row reach the test set?

A training leaderboard ranks tree depths 4, 3, 2 and 1 in that order. A cost limit allows at most depth 2. The search selects depth 2, while walk-forward still starts with the highest **training** scores. Testing the first three rows reaches the selected candidate. Testing only two misses it.

```bash
python examples/selected_comparison_demo.py
```

```text
top_n=3 CONDITIONAL delta=7.0 reason=None
top_n=2 UNMEASURED delta=None reason=OUTSIDE_TEST_TOP_N
```

| Quantity in the [example](examples/selected_comparison_demo.py) | Three tests | Two tests |
|---|---:|---:|
| Training leader's test score (depth 4) | 11 | 11 |
| Selected row's test score (depth 2) | −3 | unobserved |
| Selected row's holdout score | 4 | 4 |
| Existing `holdout_result["fitness_vs_test"]` | −7 | −7 |
| New `holdout_minus_selected_test` | **+7** | **None** |

Both calculations have a purpose. The stored field uses the training leader as the reference. The new reader asks how the *same row* scored on two slices. It never substitutes the leader's score for a missing test.

**Demo, source checkout only.** Start Python in the source root. A wheel-only install does not include `examples/`. This prints `RETURNS_MATCHED 1 2 7.0`. Grid row 1 ranked third, so its test score is at index 2. All indices start at zero. Sorting is stable for tied training scores. Repeated coordinates remain distinct grid rows.
```python
from examples.selected_comparison_demo import sample_run
from omega_lock.selected_comparison import selected_comparison_v1
result, records = sample_run(3)
view = selected_comparison_v1(vars(result), returns=records)
print(view["evidence"], view["grid_idx"], view["test_index"], view["holdout_minus_selected_test"])
```
**Your own run, any install.** Call `read_selected(result)` with the result of `run_p1`. If you kept the shared trail from that same run, call `read_selected(result, [vars(row) for row in trail])`. Check for `INCONSISTENT` and read its `reason` before any other field. Only `CONDITIONAL` and `OUTSIDE_TEST_TOP_N` views contain `source_status`.
```python
from omega_lock.selected_comparison import selected_comparison_v1
def read_selected(result, records=None):
    view = selected_comparison_v1(vars(result), returns=records)
    if view["status"] == "INCONSISTENT":
        raise ValueError(view["reason"])  # no source_status here
    return view
```

| `status` | Meaning | How to handle it |
|---|---|---|
| `CONDITIONAL` | The selected row has both observations, assuming a consistent, trusted run. | Read the signed difference. Zero is a measured tie. Retain `source_status` even on failure. |
| `UNMEASURED` | Unsupported schema, missing selection or observations, or `OUTSIDE_TEST_TOP_N`. | Preserve `None` and `reason`. For an untested row the holdout may be known while the test index and score are absent. |
| `INCONSISTENT` | A required field, source status, count, coordinate, order, score or supplied record failed validation, or the difference overflowed. | Investigate the original inputs. Keep the difference empty. Never suppress a conflicting trail. |

### Input, evidence and migration

- Pass `vars(result)` or the dictionary decoded from `P1Result.save` JSON. Use a single static maximization report with schema `omega-lock.p1-result.v2` and method `grid` or `zooming_grid`. Preserve `grid_results`, `grid_best`, settings, policies, status, walk-forward lists and holdout fields. Iterative runs and Optuna reports have different contracts.
- Scores are built-in integers or finite floats. Booleans, NaN and infinities fail score validation. Copies of one score must agree in type and value, so `0` and `0.0` conflict. Different observations can mix types. Counts and indices are nonnegative integers. Coordinates must keep the same types and values. See the [field reference](docs/API.md).
- `STATIC_REPORT` means the report passed internal checks. For `RETURNS_MATCHED`, share one list and one `itertools.count()` among the three `AuditingTarget` wrappers and pass `returns=[vars(row) for row in trail]`. Use serial, round-zero calls from index zero, in baseline, stress, grid, walk-forward and holdout order. Interleaved validation or extra search calls are outside this trail format. Prefix checks cover roles and order. Later checks include scores, counts, parameters and constraint-based selection. The run status must be `PASS` or a [well-formed failure list](docs/API.md) such as `FAIL:CONSTRAINTS,KC-4`. Without return records, `CONSTRAINTS` is accepted only when `hard_fail` selected the training leader, and the reader cannot tell whether a feasible row existed. With them, the status must list `CONSTRAINTS` exactly when the policy is `hard_fail` and every grid record failed a constraint. `AuditingTarget` stores scores as floats, so a trail whose checked scores are all floats can match reported integers of equal value.
- Integer differences stay exact at any size. Mixed integer/float scores are subtracted as `Fraction` values before a single conversion to float. With `2**53 + 1` and `float(2**53)` the two orders give `1.0` and `-1.0`. An exact difference just above the largest finite float can still round to it and remains `CONDITIONAL`. Only a result that overflows after rounding gives `DELTA_OVERFLOW` and no delta. Like every `INCONSISTENT` result, it has `evidence="NONE"` and leaves the indices and scores empty. Prior rounding at data collection cannot be reversed.
- Upgrading from 0.3.14 requires no report conversion. Keep existing fields and add the optional `omega-lock.selected-comparison.v1` view separately. The reader never calls a target, changes the source gate or grants authorization. A plausible edited score can pass static checks. Neither mode proves provenance, independence or an unchanged evaluator.

## Reproduce deployment traps in 30 seconds

With the optional Optuna dependency, run the four self-checking cases from the source root. Inspect the last two columns before wiring a check into CI.

```bash
python -m pip install -e ".[p2]"
python examples/reproduce_optuna_traps.py
```

| Case | What happens | `passed` | `deployment_authorized` |
|---|---|---|---|
| No holdout callback | The audit completes with `SKIP`. | True | **False** |
| Location shift | Pearson is 1.0, but the mean drops by 101. | False | False |
| Normalized collapse | A drop of 0.78 is within 1.0 yet consumes 97.5% of the baseline. | False | False |
| Unchanged holdout | Both degradation checks and correlation pass. | True | True |

<details>
<summary>Exact output from the offline Optuna example</summary>

```text
[
  {
    "case": "no_holdout",
    "passed": true,
    "status": "SKIP",
    "holdout_evaluated": false,
    "deployment_authorized": false,
    "pearson": null,
    "degradation_gap": null,
    "relative_degradation": null,
    "relative_degradation_status": "NOT_RUN"
  },
  {
    "case": "location_shift",
    "passed": false,
    "status": "FAIL",
    "holdout_evaluated": true,
    "deployment_authorized": false,
    "pearson": 1.0,
    "degradation_gap": 101.0,
    "relative_degradation": 50.5,
    "relative_degradation_status": "OK"
  },
  {
    "case": "normalized_collapse",
    "passed": false,
    "status": "FAIL",
    "holdout_evaluated": true,
    "deployment_authorized": false,
    "pearson": 1.0,
    "degradation_gap": 0.78,
    "relative_degradation": 0.975,
    "relative_degradation_status": "OK"
  },
  {
    "case": "normal",
    "passed": true,
    "status": "PASS",
    "holdout_evaluated": true,
    "deployment_authorized": true,
    "pearson": 1.0,
    "degradation_gap": 0.0,
    "relative_degradation": 0.0,
    "relative_degradation_status": "OK"
  }
]
All four deployment-gate cases reproduced without API keys or network calls.
```

</details>

<details>
<summary>Earlier releases and retained helpers</summary>

## v0.3.14 — Documentation and package metadata

The preceding patch aligned package descriptions and demo wording. Its public APIs and historical fixtures remain in place.

## v0.3.13 — Retained feature changes

The score and Optuna gates retain both degradation bounds. The separate `omega_lock.holdout_defense` helpers are available for predeclared rules. `compute_deflated_threshold` uses `base + MDE * sqrt(1 + ln(max(1, trials)))`. `classify_calibration_verdict` returns `M0_HOLD` for a failed holdout, `ESTABLISHED` for a passed holdout with `delta > MDE`, and `NOT_ESTABLISHED` otherwise. These rules alone cannot measure statistical power or independence.

</details>

## Start here · Standalone use · Integration/Docking

After installation, create two files in an empty directory. For real inputs, use UTF-8 JSON arrays of finite numbers. Pair the same candidates in the same order, with at least two distinct scores in each array. Never sort each file by its own score.

```bash
python -c "import json; from pathlib import Path; Path('train.json').write_text(json.dumps([1,2,3]), encoding='utf-8'); Path('holdout.json').write_text(json.dumps([1,2,3]), encoding='utf-8')"
omega-lock gate --train train.json --holdout holdout.json --report gate.html
```

Expect `PASS`, Pearson `1.000`, zero degradation and exit 0. Reverse only the holdout scores to get `FAIL` and exit 1. The optional HTML file contains the scorecard. In Python you can inspect the individual checks.

```python
from omega_lock.simple import gate_scores

ids = ["a", "b", "c"]
result = gate_scores([1, 2, 3], [-100, -99, -98], train_ids=ids, holdout_ids=ids)
assert result.pearson == 1.0 and result.degradation_gap == 101.0
assert not result.deployment_authorized
assert gate_scores([1, 2, 3], [1, 2, 3]).deployment_authorized
```

Supply both ID sequences to check identity and order. Each must contain a unique, nonempty string per score. A mismatch raises `ValueError`. Without IDs the caller owns alignment. The CLI accepts score arrays only and rejects booleans, strings and nonfinite scores.

**No sibling package is required.** The [docking guide](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/DOCKING.md) describes the supported handoff. `omegaprompt` uses `omega-lock>=0.3.12,<0.4.0` at runtime. The documented `antemortem` relationship is a pinned source reference in CI.

## The 30-second version

A search explores many candidates and keeps the highest training score. Selection can amplify noise. Use omega-lock as a second opinion. In a properly separated experiment the evaluator re-tests the winner on a slice the search never touched. You control that separation. A low test score can also reflect a distribution change, a scoring bug or mismatched candidates.

## See it fail a lucky winner — 60 seconds, nothing to set up

```bash
omega-lock demo
```

This fully offline case study uses fixed synthetic data. Its held-out scoreboard includes these rows.

```text
    candidate       train    holdout   gap
    best_any         5.967    1.527     -74.4%   <- collapses out-of-sample
    best_feasible    5.233    5.276      +0.8%   <- holds up
```

The train/test Pearson for the original top ten is 0.179, below 0.3. The run reports `FAIL:KC-4`. The separate feasible-only check reports 0.909. The demo exits successfully when it reproduces the expected failure and the comparison. Use `gate` for a CI decision.

## Drop it into CI

Once the tag is available, use the pinned [composite Action](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/action.yml) in a repository with the two score files at its root. If you generate the files during CI, run that step first.

```yaml
name: overfit-gate
on: [pull_request]
permissions:
  contents: read
jobs:
  guard:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          persist-credentials: false
      - uses: hibou04-ops/omega-lock@v0.3.15
        with:
          train: train.json
          holdout: holdout.json
          pearson-min: "0.3"
          report: gate.html
```

The Action defaults to Python 3.12, installs its own checked-out source and returns a `passed` output. A different explicit package version or `latest` selects PyPI. The gate checks the correlation between the two arrays and the drop in their means. The arrays do not say which candidate you selected, so that candidate is not checked separately. The Action exposes the Pearson threshold. To customize direction or degradation bounds, use the CLI directly after installation.

```bash
omega-lock gate --train train.json --holdout holdout.json --direction maximize --pearson-min 0.3 --max-degradation-gap 1.0 --max-relative-degradation 0.50
```

| Exit | Meaning | Response |
|---|---|---|
| 0 | The configured checks passed. | Continue with other required checks. |
| 1 | A bound failed or correlation could not be computed, including empty, unequal or constant arrays. | Inspect the reported reasons and data alignment. |
| 2 | Usage or input error such as an unreadable file, malformed JSON, nonnumeric score or invalid threshold. | Fix the input and rerun. |

Require the job in repository settings to block merges. In Python, check `deployment_authorized` for the score and Optuna gates. In particular, `passed=True` alone can describe a skipped Optuna audit.

## Already have an Optuna study? Use the optional native bridge

Install `omega-lock[p2]==0.3.15` when available, or use `python -m pip install -e ".[p2]"` from the source root. Optuna (>=3,<5) is imported lazily. This in-memory example intentionally repeats the training rule to check wiring.

```python
import optuna
from omega_lock import audit_optuna_study

study = optuna.create_study(direction="maximize")
for depth in (1, 2, 3):
    study.enqueue_trial({"depth": depth})
study.optimize(lambda trial: float(trial.suggest_int("depth", 1, 3)), n_trials=3)

skipped = audit_optuna_study(study)
assert skipped.passed and not skipped.deployment_authorized
checked = audit_optuna_study(study, holdout_evaluate=lambda p: float(p["depth"]))
assert checked.deployment_authorized
```

For an existing single-objective study, use a callback that scores the parameters on your held-out slice in the study's original direction. Default `top_n=10` covers up to ten completed trials with values. Setting `top_n < 2`, supplying a multi-objective study or having no completed scores raises `ValueError`.

If any completed trial supplies a boolean `user_attrs["feasible"]`, only explicitly feasible trials qualify for selection. Without such flags the bridge uses `best_any`. A selected feasible trial outside the top N costs one extra callback. Both the group mean and selected trial must meet the degradation bounds. Compare `degradation_gap` and `selected_degradation_gap` when they disagree.

## What the gate actually checks

| Check | Rule | Scope |
|---|---|---|
| **Walk-forward transfer gate** | Pearson ≥ 0.3 by default, with computable variation. | Linear association across aligned scores. It cannot certify rank order or quality. |
| **Score degradation** | By default the direction-adjusted drop must be ≤ 1.0 score unit and ≤ 0.50 of a positive training baseline. | Means in `gate_scores` and the CLI. Optuna also checks the selected candidate. |
| **Hard-constraint feasibility** | Declare a predicate that checks whether each candidate passes your latency / cost / risk limits. If the leader violates a constraint you declared, the result may show `best_feasible ≠ best_any`. | `AuditingTarget` records failures. `P1Config.constraint_policy` controls selection. The two-array CLI has no constraint inputs. |
| **Library audit trail (optional)** | Record evaluated candidates with phase, role, round and call index. | Review evidence. The score-array CLI only prints its verdict and optionally writes HTML. |

For maximization, the drop is `mean(train) − mean(holdout)`. For minimization use `direction="minimize"`, which reverses the subtraction. The denominator remains the original positive training mean. With a nonpositive baseline the ratio is `None` / `UNDEFINED_NONPOSITIVE_TRAIN_BASELINE` and the absolute bound still applies.

Both bounds are inclusive and must be finite and nonnegative. Neither `None` nor booleans disable them. The absolute decision uses exact fractions of the converted binary floats. The relative decision uses decimal representations via `Fraction(str(value))`. A drop exactly at 50% passes that bound. A larger ratio that displays as 0.50 still fails. An unrepresentable gap cannot authorize deployment. Choose thresholds in your own units before inspecting results.

## CLI gate and library search are different surfaces

`omega_lock.simple.gate_scores` returns a `GateVerdict`. The separate `omega_lock.simple.audit` wrapper runs `run_p1` with a callable. In the full pipeline `test_target` measures the training top N. A separate `holdout_target` evaluates the selected row once. By default `holdout_mode="evidence_only"` leaves status unchanged. Use `"gate"` and declare applicable fitness or sample-ratio floors to make that observation binding. The lower-level `check_kc4` and grid pipeline retain their own rules.

The default `constraint_policy="record"` keeps the highest training score. `"prefer_feasible"` selects the best eligible row and falls back to the leader if all fail. `"hard_fail"` also selects for feasibility and fails the run if none qualify. Check the status even when a row is present.

### Where it sits next to the tools you know

As an output-side overfit gate, omega-lock can be the gate you bolt onto the search you already have.

| Existing tool | Handoff |
|---|---|
| Optuna, Ax, Ray Tune, grid search | Use the native Optuna bridge or export aligned scores for other tuners. |
| MLflow or Weights & Biases | Store inputs, split definitions, policy and the resulting scorecard alongside the run. |
| promptfoo, DSPy or custom evaluations | Freeze candidates, measure the same metric on a reserved slice and retain candidate IDs. |

See [toolkit positioning](docs/TOOLKIT_POSITIONING.md) for integration boundaries. There is no automatic connector for every tool in this table.

### Cost and reproducibility

The score gate uses existing scores. The selected-row reader makes **zero evaluator calls**. For G grid rows it sorts in O(G log G) time and can scan a supplied trail once for fixed-size records. A full five-point grid across three unlocked axes has 125 combinations before baseline, stress, test and optional holdout work. Zoom rounds repeat the grid over narrowed ranges.

Record the data split, candidate order, scoring code, dependency versions, seed, constraints and thresholds. Keep the original report and optional append-only audit trail together. An optional SHA-256 chain makes saved audit JSON tamper-evident on verification against trusted evidence. It cannot authenticate the author or prevent rewrites. See the [trust model](docs/TRUST_MODEL.md).

The [0.3.9 numerical notes](docs/UPGRADE_0_3_9.md) cover stable Pearson computation at extreme scales, nonfinite input handling and a 64-Future window for optional parallel evaluation. Serial evaluation remains the default. `examples/benchmark_battery.py` and `run_benchmark` compute a scorecard on declared tasks. The regression fixture tracks `stress_rank_spearman`. These checks make no speed or production-quality guarantee.

## Install

**Source version 0.3.15** · Python ≥3.11 · NumPy ≥1.24 · [Apache-2.0](LICENSE). Verify [PyPI 0.3.15](https://pypi.org/project/omega-lock/0.3.15/), [GitHub v0.3.15](https://github.com/hibou04-ops/omega-lock/releases/tag/v0.3.15) and the [publication workflow](https://github.com/hibou04-ops/omega-lock/actions/workflows/publish.yml) separately. A source version alone does not prove publication.

For the registry package, once available, run

```bash
python -m pip install "omega-lock==0.3.15"
omega-lock --version
```

For the source tag, once available, use

```bash
python -m pip install "omega-lock @ git+https://github.com/hibou04-ops/omega-lock.git@v0.3.15"
```

```bash
omega-lock demo                 # 60s, offline walkthrough
omega-lock gate --help
```

If you already use uv, `uvx omega-lock@0.3.15 --help` requests the pinned registry package. The console commands are `demo`, `gate` and `report`. There is no `omega-lock diff` command. For a saved result, `omega-lock report --input result.json -o report.html` renders a shareable dark-themed scorecard. The stdlib-only `render_html` function produces a deterministic single file for fixed inputs and supports verdicts, feasibility tables, stress rankings and inline plots where available.

**Guides** · [Plain English](EASY_README.md) · [한국어](README.ko.md) · [쉬운 한국어](EASY_README_KR.md) · [How it works](docs/HOW_IT_WORKS.md) · [Examples](docs/EXAMPLES_GALLERY.md) · [API](docs/API.md) · [Changes](CHANGELOG.md) · [Report an issue](https://github.com/hibou04-ops/omega-lock/issues)

**Related tools** · [omegaprompt](https://github.com/hibou04-ops/omegaprompt) for prompt evaluation · [antemortem](https://github.com/hibou04-ops/antemortem-cli) for reviewing code plans.

<sub>**Badge and download analytics boundaries.** The badges above do not prove release readiness, correctness, trustworthiness, adoption or package quality. Downloads or stars may indicate visibility. Stars/downloads must not be used as audit evidence or release approval. No PyPI or GitHub download analytics are asserted here.</sub>

<sub>**Note on terms.** `ParamSpec` defines an axis, `EvalResult` holds a score and sample count, and `measure_stress` helps rank parameters by perturbation sensitivity. `KCThresholds` holds the pass thresholds. These names remain available for existing integrations.</sub>
