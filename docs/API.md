# omega-lock Power API

[← Back to README](../README.md) · [How it works](HOW_IT_WORKS.md) · [Trust & audit model](TRUST_MODEL.md)

The README uses plain language. The public Python API keeps its established symbol
names for backward compatibility — other repositories import them, so they are
**frozen** and will not be renamed. This page maps the plain-English concepts to
those exact symbols and lists their real signatures.

The main entry points are available through these imports.

```python
from omega_lock import (
    run_p1, P1Config, P1Result,
    measure_stress,
    check_kc4, KCThresholds,
    audit_optuna_study, StudyAuditReport,
    render_html,
)
from omega_lock.simple import gate_scores, GateVerdict, audit
```

---

## Plain name → frozen symbol

| Plain name in the README | Frozen API symbol | Where |
|---|---|---|
| run the gate | `run_p1` | `omega_lock` |
| compare the selected row | `selected_comparison_v1` | `omega_lock.selected_comparison` |
| the gate's config | `P1Config` | `omega_lock` |
| the gate's result | `P1Result` | `omega_lock` |
| walk-forward transfer check | `check_kc4` | `omega_lock` |
| transfer-check pass thresholds | `KCThresholds` | `omega_lock` |
| rank parameters by sensitivity | `measure_stress` | `omega_lock` |
| gate an Optuna study | `audit_optuna_study` | `omega_lock` |
| Optuna study gate result | `StudyAuditReport` | `omega_lock` |
| HTML scorecard | `render_html` | `omega_lock` |
| two-list quick gate | `gate_scores` | `omega_lock.simple` |
| two-list gate verdict | `GateVerdict` | `omega_lock.simple` |
| audit a scoring function | `audit` | `omega_lock.simple` |
| a tunable parameter's range | `ParamSpec` | `omega_lock` |
| one scored candidate | `EvalResult` | `omega_lock` |

---

## The simple facade (`omega_lock.simple`)

The lowest-friction entry points. New names, not renames.

### `gate_scores` — gate two score lists

```python
def gate_scores(
    train_scores: Iterable[float],
    holdout_scores: Iterable[float],
    *,
    thresholds: KCThresholds | None = None,
    train_ids: Sequence[str] | None = None,
    holdout_ids: Sequence[str] | None = None,
    max_degradation_gap: float = 1.0,
    max_relative_degradation: float = 0.50,
    direction: str = "maximize",
) -> GateVerdict
```

Pass the per-candidate scores measured on the data the search consumed
(`train_scores`) and the same candidates re-scored on data it never saw
(`holdout_scores`), **index-aligned**. It applies the walk-forward Pearson transfer
gate (`check_kc4`). `thresholds` defaults to `KCThresholds.pure_objective()` because
plain score lists carry no action counts.

Pass both optional ID lists to validate unique nonempty candidate IDs and their
score order. Missing, duplicated, reordered or different IDs raise `ValueError`;
without IDs the caller is responsible for index alignment. IDs identify
candidates, not dataset independence.

Pearson measures **linear association between scores**, not rank correlation or
absolute holdout quality. The lower-level correlation gate alone accepts location shifts.
The facade additionally requires direction-adjusted mean degradation not to exceed
`max_degradation_gap` (default 1.0 score unit), so `[1,2,3]` versus
`[-100,-99,-98]` fails with gap 101 despite Pearson 1. The equivalent bound is
`holdout_mean >= train_mean - max_degradation_gap` in maximize orientation.
Use `direction="minimize"` for costs/losses. Declare the finite nonnegative
limit before holdout inspection; None cannot disable it. The exact rational
gap is compared against the limit, while the exposed gap is a rounded float.
An overflow or underflow gap returns None and fails closed. These checks do
not establish holdout independence, uncertainty coverage or generalization.

For a positive train mean, the default relative limit also caps the
direction-adjusted drop at 50% of that mean. This comparison uses exact
fractions of decimal score strings. For a nonpositive baseline, the relative
ratio is undefined and the absolute bound still applies. Read
`deployment_authorized` for the decision.
NaN/Inf return an uncomputable `NON_FINITE_X` / `NON_FINITE_Y` result and fail
the API gate; the CLI treats nonfinite JSON scores as input errors (exit 2).
`pearson_min` must be finite within `[-1,1]`; an enabled `trade_ratio_min` must
be finite and nonnegative. Invalid thresholds now raise `ValueError`.

```python
from omega_lock import gate_scores
verdict = gate_scores([1, 2, 3], [1.1, 2.1, 3.1],
                      train_ids=["a", "b", "c"], holdout_ids=["a", "b", "c"])
assert verdict.passed
```

> Note: `train_scores` / `holdout_scores` are **sequences of numbers**, not file
> paths. If you have JSON files, load them first (`json.load(...)`) or use the
> `omega-lock gate --train a.json --holdout b.json` CLI, which reads the files for
> you.

`GateVerdict` fields:

```python
@dataclass(frozen=True)
class GateVerdict:
    passed: bool                       # correlation and mean degradation passed
    pearson: float | None             # measured correlation, or None if not computable
    reasons: tuple[str, ...]          # human-readable failure reasons; empty when passed
    kc_report: KCReport               # the underlying KC-4 report (full detail dict)
    train_scores: tuple[float, ...]   # the gated inputs (for render_html)
    holdout_scores: tuple[float, ...]
    deployment_authorized: bool = False
    degradation_gap: float | None = None
    max_degradation_gap: float = 1.0
    direction: str = "maximize"
    def to_dict(self) -> dict[str, Any]: ...
```

> The README's marketing snippet shows `result.reason`; the real attribute is the
> plural `result.reasons` (a tuple). Use `result.deployment_authorized` for the explicit deployment decision.

### `audit` — audit a scoring function over a parameter space

```python
def audit(
    target_fn: Callable[[dict[str, Any]], float],
    param_specs: Sequence[ParamSpec] | Mapping[str, Sequence[float]],
    *,
    holdout_fn: Callable[[dict[str, Any]], float] | None = None,
    output_path: str | Path | None = None,
    **cfg: Any,
) -> P1Result
```

A thin `CallableAdapter` + `run_p1` wrapper. `param_specs` accepts a `ParamSpec`
list or a friendly `{name: (low, high)}` / `{name: (low, high, neutral)}` mapping.
`holdout_fn`, when provided, becomes the walk-forward test target. `**cfg` is
forwarded to `P1Config`. Importable as `omega_lock.simple.audit` only (the root
name `omega_lock.audit` is the audit-trail subpackage).

---

## The full pipeline

### `run_p1` — run the gate

```python
def run_p1(
    train_target: CalibrableTarget,
    config: P1Config | None = None,
    test_target: CalibrableTarget | None = None,
    validation_target: CalibrableTarget | None = None,
    output_path: Path | None = None,
    base_params: dict[str, Any] | None = None,
    stress_subset: list[str] | None = None,
    holdout_target: CalibrableTarget | None = None,
) -> P1Result
```

`train_target` is used for baseline + stress + grid search. When `test_target` is
provided, the walk-forward transfer gate (`check_kc4`) runs. Returns a `P1Result`
artifact (the same object `render_html` and the CLI consume).

### `selected_comparison_v1` — read the selected row's test result

```python
from omega_lock import P1Result
from omega_lock.selected_comparison import selected_comparison_v1

def compare_result(result: P1Result):
    view = selected_comparison_v1(vars(result))
    if view["status"] == "CONDITIONAL":
        return view["holdout_minus_selected_test"]
    raise ValueError(f"{view['status']} ({view['reason']})")
```

The function accepts a plain dictionary from `vars(result)` or decoded
`P1Result.save` JSON. Use one static maximization run with
`schema_version="omega-lock.p1-result.v2"` and method `grid` or `zooming_grid`.
Keep the original fields together.

| Input | How the reader uses it |
|---|---|
| `status`, `constraint_policy`, `config_full.constraint_policy`, `search_settings` | Check the source status, matching policies, search method and `walk_forward_top_n`. |
| `grid_results`, `grid_best` | Validate sequential `idx`, `unlocked` axes, `fitness` and `n_trials`. Match the selected summary against its row. |
| `walk_forward` | Check `top_n`, the aligned `train_fitnesses`, `test_fitnesses` and `test_n_trials` lists and the training leader's cached `test_best_params`, `test_best_fitness` and `test_best_trades`. |
| `holdout_result` | Check the selected `params`, `fitness` and `n_trials`. The legacy `fitness_vs_test` compares against the training leader and is ignored here. |

Use built-in integer or finite float scores, nonnegative integer counts and
indices, and nonempty dictionaries of string keys and scalar coordinates
(`int`, finite `float`, `bool` or `str`). Coordinate types must agree.
Copies of one score must also agree in type and value, so `0` in one field and
`0.0` in another conflict. Different observations can mix types.
The result is a dictionary with `schema="omega-lock.selected-comparison.v1"`.

- `CONDITIONAL` gives a zero-based `grid_idx`, `train_rank` and `test_index`.
  Stable descending training order preserves ties and duplicate rows. The
  difference is `holdout_fitness - test_fitness`. Two integers give an exact
  integer. Mixed scores use their exact stored values before rounding to float.
  An exact difference just above the largest finite float can still round to it.
  `DELTA_OVERFLOW` applies only when the rounded result overflows.
- `UNMEASURED` covers unsupported reports, a missing selection, test or holdout,
  and `OUTSIDE_TEST_TOP_N`. In the last case the selected row and holdout are
  known, but `test_index`, `test_fitness` and the difference are `None`.
- `INCONSISTENT` covers contradictory data, malformed required records, invalid
  scores, `DELTA_OVERFLOW` or a conflicting trail. Check `reason`. Every such
  result has `evidence="NONE"`, leaves all indices, scores and the difference
  `None`, and omits `source_status`, `constraint_policy`, `selected_params` and
  `train_fitness`. Only use a numeric difference under `CONDITIONAL`, even when
  `source_status` is `PASS`.

By default the reader checks internal consistency (`STATIC_REPORT` on success).
For a second check, wrap all three targets with `AuditingTarget`, sharing one
list and one `itertools.count()`. Pass `returns=[vars(row) for row in trail]`
as a keyword. Use contiguous calls starting at zero, round zero, in serial
baseline/stress → grid → walk-forward → holdout order. The reader checks prefix
roles and order, then grid and evaluation records, including feasibility-based
selection. A mismatch blocks `RETURNS_MATCHED` with no fallback. Extra evaluations
such as a random baseline do not fit this trail layout.

The source `status` must match this grammar exactly, with no repeated name:

```text
status = "PASS" | "FAIL:" name ("," name)*
name   = [A-Z][A-Z0-9]*([-_][A-Za-z0-9]+)*
```

It covers every failure that `run_p1` reports (`KC-1` to `KC-4`, `CONSTRAINTS` and
`HOLDOUT`), their combinations and later names of the same form. Names are
case-sensitive and can appear in any order. Empty, padded, repeated or otherwise
malformed names give `SOURCE_STATUS`. A report without a selection, test or
holdout is `UNMEASURED` before its status is read.

`run_p1` lists `CONSTRAINTS` exactly when `hard_fail` finds no feasible grid row
and falls back to the training leader.

- Without `returns`, a `CONSTRAINTS` status under another policy or with any other
  selected row, even one tied with the leader, gives `CONSTRAINT_STATUS`. When
  `hard_fail` selected the leader, the reader accepts the status with or without
  `CONSTRAINTS`, because it takes feasibility only from `returns`.
- With `returns`, `CONSTRAINTS` must match the recorded feasibility. A mismatch
  gives `RETURN_STATUS`.

Other names pass through to `source_status` unverified. The reader does not compare
them with `kc_reports`, thresholds, scores or the holdout mode.

`AuditingTarget` stores each score as a float while the report keeps a target's
integers. A trail whose grid, test and holdout scores are all floats can therefore
match reported integers of equal value. If any of those scores is an integer, every
type must match. A mismatch gives `RETURN_VALUES`.

The reader does no scoring, mutation or authorization. Keep inputs from one
trusted run. Neither mode verifies origin, splits or evaluator behavior. See the
[executable example](../examples/selected_comparison_demo.py) (source tree only) and
[release guide](releases/v0.3.15.md).

### `P1Config` — gate configuration (selected fields)

```python
@dataclass
class P1Config:
    unlock_k: int = 3
    grid_points_per_axis: int = 5
    kc_thresholds: KCThresholds = field(default_factory=KCThresholds)
    walk_forward_top_n: int = 10          # how many top candidates the transfer gate looks at
    trade_ratio_scale: float = 1.0
    constraint_policy: str = "record"     # "record" | "prefer_feasible" | "hard_fail"
    # ... (zoom, baseline-comparison, and advisory fields; see source)
```

`constraint_policy="prefer_feasible"` selects the highest-scoring *feasible*
candidate; `"hard_fail"` blocks the run when no candidate is feasible.

---

## The transfer check directly

### `check_kc4` — walk-forward consistency

```python
def check_kc4(
    train_fitnesses: list[float],
    test_fitnesses: list[float],
    trade_ratio: float,
    thresholds: KCThresholds,
) -> KCReport
```

Computes the Pearson correlation between the train and test fitness of the top-N
grid points and compares it against `thresholds.pearson_min`. This is the function
`gate_scores` wraps.

### `KCThresholds` — pass thresholds (defaults from source)

```python
@dataclass(frozen=True)
class KCThresholds:
    time_box_seconds: float = 3 * 24 * 3600   # run budget (3 days)
    gini_min: float = 0.2                      # stress differentiation
    top_bot_ratio_min: float = 2.0             # stress head-vs-tail ratio
    min_nonzero_stress_count: int | None = None
    trade_count_min: int | None = 50           # per-candidate action floor (None -> SKIP)
    pearson_min: float = 0.3                    # minimum transfer correlation
    trade_ratio_min: float | None = 0.5         # test/train action ratio (None -> SKIP)

    @classmethod
    def pure_objective(cls, **overrides) -> "KCThresholds": ...
```

`KCThresholds.pure_objective()` disables the action-count gates (sets
`trade_count_min` and `trade_ratio_min` to `None`) for non-action objectives, while
keeping the time box, stress differentiation, and the transfer correlation gate.
Override any field, e.g. `KCThresholds.pure_objective(pearson_min=0.5)`.

---

## Parameter sensitivity

### `measure_stress` — rank parameters by perturbation sensitivity

```python
def measure_stress(
    target: CalibrableTarget,
    baseline_params: dict[str, Any],
    baseline_result: EvalResult,
    subset: list[str] | None = None,
    options: StressOptions | None = None,
    *,
    executor: Executor | None = None,
) -> list[StressResult]
```

Returns per-parameter stress (sensitivity) results, used by the stress-
differentiation gate and reported in the scorecard.

---

## Gate an existing search

### `audit_optuna_study` — gate an Optuna study

```python
def audit_optuna_study(
    study: Any,                                 # an optuna.study.Study (single-objective)
    *,
    holdout_evaluate: HoldoutEvaluate | None = None,
    thresholds: KCThresholds | None = None,
    top_n: int = 10,
    max_degradation_gap: float = 1.0,
    max_relative_degradation: float = 0.50,
) -> StudyAuditReport
```

Extracts the study's completed trials, re-evaluates the train-best top-N under
`holdout_evaluate`, runs the reused `WalkForward` + `check_kc4` gate (no duplicated
math), and splits `best_any` vs `best_feasible` from per-trial
`user_attrs["feasible"]` flags. `import optuna` is **lazy inside the function**, so
the module imports safely without optuna installed (install the optional `[p2]`
extra to use it). Minimize-direction studies are handled; multi-objective studies
are rejected. Works conceptually on any leaderboard — for Ax / Ray Tune / Hyperopt
/ `GridSearchCV` / hand-rolled sweeps, feed the train and holdout score lists to
`gate_scores` instead.

The report separates completion from approval. No callback preserves legacy
`passed=True`, KC status SKIP and `holdout_evaluated=False`, but forces
`deployment_authorized=False`. With a callback, authorization requires PASS,
a selected eligible candidate, finite top-N mean degradation within the limit,
and the selected candidate's own degradation within the same limit. Both
also face the relative bound when their respective train baseline is positive. A feasible
candidate outside top-N is scored and checked separately.

New serialized fields are `deployment_authorized`, `degradation_gap`,
`selected_degradation_gap`, `max_degradation_gap`, and `direction`. Directly
constructed legacy dataclasses default to no deployment authority.
`gated_best` retained during SKIP is audit context and cannot grant approval.
Run `python examples/reproduce_optuna_traps.py` for four self-asserting offline
cases (requires the optional Optuna dependency).

---

## Reporting

### `render_html` — single-file HTML scorecard

```python
def render_html(
    obj: Any,                          # P1Result | AuditReport | StudyAuditReport | GateVerdict (or their dicts)
    path: str | Path | None = None,
    *,
    generated_at: str | None = None,
) -> str
```

Pure-stdlib string templating (no matplotlib, no template engine). Produces a
deterministic, single-file dark-theme HTML scorecard: verdict banner, `best_any` vs
`best_feasible` table, stress ranking, and an inline SVG train-vs-holdout scatter.
Output is deterministic unless `generated_at=` is passed. Returns the HTML string;
also writes to `path` when given.

---

## Stability

For the subset covered by the consumed-surface contract, see
[`DOCKING.md`](../DOCKING.md). Consumers pinning `omega-lock>=0.3.12,<0.4.0` rely on
those established symbols. The optional comparison lives in its own module. Contract symbols keep their names and defaults
within the pin window.
