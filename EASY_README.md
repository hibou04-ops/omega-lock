# omega-lock

[Plain English](EASY_README.md) · [쉬운 한국어](EASY_README_KR.md) · [Full guide](README.md) · [한국어](README.ko.md)

[![Source version](https://img.shields.io/badge/version-0.3.15-blue.svg)](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)
[![pip install omega-lock](https://img.shields.io/badge/pip%20install-omega--lock-3775A9.svg)](https://pypi.org/project/omega-lock/)

**You found a setting that scored well. How well did the very same setting do on fresh data?**

Start with the [full guide](README.md) for CI, the Python API and detailed input rules. This page walks through the decision with two small examples.

## v0.3.15 — Compare the setting you can use

Imagine you can afford a tree of depth 2, but depth 4 won the training contest. You need to know how depth 2 performed on the test data. If you tested only the top two depths, you might never have measured it.

From the directory containing `pyproject.toml` in the [0.3.15 source tree](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15), use Python 3.11 or newer in a fresh environment.

```bash
python -m pip install .
python examples/selected_comparison_demo.py
```

```text
top_n=3 CONDITIONAL delta=7.0 reason=None
top_n=2 UNMEASURED delta=None reason=OUTSIDE_TEST_TOP_N
```

With three test slots, depth 2 scored −3 on the test and 4 on holdout. Subtracting gives **+7**. With two slots we know the holdout score but lack a test score for depth 2. Leave the difference blank. An observed tie would have a difference of zero.

The Python reader `selected_comparison_v1` reads one saved grid run and costs no extra evaluations. `CONDITIONAL` means the observations line up if you trust the supplied run. `UNMEASURED` means the comparison is unavailable. `INCONSISTENT` means you should inspect the input or the reported calculation error. None of these changes the run's decision. The [release guide](docs/releases/v0.3.15.md) includes copyable Python examples.

## v0.3.14 — Documentation and package metadata

That patch aligned the descriptions and demo labels. You can keep the original reports. Their `fitness_vs_test` field still uses the training leader as its reference.

## v0.3.13 — Retained feature changes

The score checks keep limits on both the number of points lost and the fraction lost. The `holdout_defense` helpers for adjusting a threshold and classifying a result remain available. They evaluate rules you supply.

## Start here · Standalone use · Integration/Docking

For the installed commands alone, pick one source. Verify availability on [PyPI](https://pypi.org/project/omega-lock/0.3.15/) or [GitHub](https://github.com/hibou04-ops/omega-lock/releases/tag/v0.3.15) first. Source metadata does not establish publication. Installation may require internet access. The bundled examples run offline without keys.

**PyPI**

```bash
python -m pip install "omega-lock==0.3.15"
omega-lock --version
```

**Tagged source**

```bash
python -m pip install "omega-lock @ git+https://github.com/hibou04-ops/omega-lock.git@v0.3.15"
```

No sibling package is needed. Other tuners can export score lists. The Optuna integration needs the optional `p2` extra. See the [docking guide](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/DOCKING.md) and [numerical notes](docs/UPGRADE_0_3_9.md).

## Start with a story

You try several settings. The highest score wins, but the winner may have benefited from the particular examples you chose. Reserve some data before tuning. Score the same settings on that separate data without changing the rules.

## The one picture that explains everything

```text
candidate                 A      B      C
training score            1      2      3
fresh score            -100    -99    -98
```

The order is unchanged. Each score fell by 101 points. Correlation is perfect, yet this fails the default limit of 1.0 point. You need to look at the size of the change too.

## Watch it happen — 60 seconds, fully offline

```bash
omega-lock demo
```

In this separate synthetic example, the training leader falls from 5.967 to 1.527. The best candidate within the declared limits goes from 5.233 to 5.276. The demo succeeds when it reproduces the expected results, including the failed check. A score drop alone cannot identify its cause.

## Use it on your own work — one command

Create `train.json` containing `[1,2,3]` and `holdout.json` containing `[-100,-99,-98]`. Use plain UTF-8 JSON files with finite numbers and no labels. Run this from their directory.

```bash
omega-lock gate --train train.json --holdout holdout.json --report gate.html
```

The example fails with exit 1. Replace the holdout list with `[1,2,3]` and run the same command to see a pass with exit 0. A malformed file or invalid option exits 2. Open `gate.html` to review a completed check.

## What it actually looks at

1. **Do the scores move together?** Match each position to the same candidate. You need equal lengths and variation in each list. The default Pearson minimum is 0.3. Empty or constant lists fail.
2. **How far did the mean fall?** By default, losing more than 1.0 point or more than 50% of a positive training mean fails. For a zero or negative training mean, only the point limit applies to the drop. For losses, use `--direction minimize`. Decide the limits before looking at fresh scores.
3. **Is the setting allowed?** Use the Python library to declare cost or latency constraints. In grid search, the default only records violations. Use `hard_fail` if a run with no eligible setting must fail. Two score files alone cannot check these rules.
4. **Can you review the decision?** Keep the original data split, score order, settings and version. The optional Python audit trail records evaluations. An optional hash chain can highlight changes to saved records. The CLI writes a scorecard only when requested.

## The one thing to remember

A passing group average can hide a weak individual setting. For an Optuna study, check `deployment_authorized`. Without a holdout callback the audit can finish successfully while approval stays false. For a saved grid run, use the comparison to find out whether the setting was tested. Keep missing observations visible.

[Full README](README.md) · [한국어 README](README_KR.md) · [쉬운 한국어](EASY_README_KR.md) · [Examples](docs/EXAMPLES_GALLERY.md)
