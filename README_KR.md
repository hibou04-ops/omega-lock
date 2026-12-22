# omega-lock

[English](README.md) · [한국어](README.ko.md) · [한국어 별칭](README_KR.md) · [쉬운 한국어](EASY_README_KR.md) · [0.3.15 릴리스 노트](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/docs/releases/v0.3.15.md)

[![Source version](https://img.shields.io/badge/version-0.3.15-blue.svg)](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)
[![PyPI](https://img.shields.io/pypi/v/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)
[![Python](https://img.shields.io/pypi/pyversions/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)
[![License](https://img.shields.io/pypi/l/omega-lock.svg?cacheSeconds=900)](https://pypi.org/project/omega-lock/)

**튜닝으로 고른 후보가 새 데이터에서도 미리 정한 기준을 지키는지 확인하세요.** 같은 후보끼리 점수를 비교하고, 비용이나 지연 시간 같은 제약을 적용한 뒤, 최종 선택을 뒷받침하는 관측값을 살펴볼 수 있습니다.

| 지금 가지고 있는 자료 | 시작할 곳 | 확인할 수 있는 내용 |
|---|---|---|
| 같은 순서로 정리한 두 점수 목록 | `omega-lock gate` 또는 `gate_scores` | 점수 간 상관관계와 평균 하락 폭이 기준을 충족하는지 |
| 단일 목적 Optuna 실험 결과 | `audit_optuna_study` | 상위 후보군과 최종 선택 후보가 각각 기준을 지키는지 |
| 평가 함수와 매개변수 범위 | `run_p1` | 민감도 분석, 격자 탐색, 제약 조건과 워크포워드 검증 결과 |
| 저장한 격자 탐색 결과 | 0.3.15에 추가된 `selected_comparison_v1` | 선택한 행의 시험 점수와 홀드아웃 점수 차이, 또는 계산할 수 없는 이유 |

데이터 분할과 채점 기준은 사용자가 정합니다. 최고점 하나만 남아 있다면 상관관계를 계산할 수 없습니다. 여러 후보를 같은 조건에서 다시 평가한 점수 쌍이 필요합니다.

<!-- QUICKSTART_DEMO_START -->
## 10초 시작: 설치와 오프라인 게이트 결과

Python 3.11 이상을 갖춘 새 환경에서 `pyproject.toml`이 있는 소스 루트로 이동해 실행하세요. 설치할 때는 인터넷이 필요할 수 있습니다. 설치 후 예제는 오프라인에서 실행됩니다. PyPI에 해당 버전이 공개되면 `python -m pip install "omega-lock==0.3.15"`로 설치할 수도 있습니다.

```bash
python -m pip install .
python examples/quickstart_demo.py
```

```diff
- [BLOCKED] location_shift: deployment_authorized=False
- [BLOCKED] normalized_collapse: deployment_authorized=False
+ [PASS] unchanged_holdout: deployment_authorized=True
```

앞의 두 경우 모두 상관계수는 1입니다. 첫 번째는 평균 점수가 너무 많이 떨어졌고 두 번째는 기준점에 비해 하락률이 너무 커서 차단됩니다. 마지막은 두 점수 목록이 같은 경우입니다. 모두 판정 규칙을 확인하기 위한 합성 데이터입니다.
<!-- QUICKSTART_DEMO_END -->

휠만 설치했다면 어느 디렉터리에서든 `omega-lock demo`를 실행할 수 있습니다. `examples/`는 [소스 트리](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)와 소스 배포본에 들어 있습니다. PyPI와 소스 태그별 명령은 [설치](#설치)를 참고하세요.

## v0.3.15 · 실제로 고른 후보도 시험을 거쳤을까요?

의사결정나무를 훈련했더니 깊이가 4, 3, 2, 1인 순서로 점수가 높았습니다. 비용 한도 때문에 깊이 2까지만 쓸 수 있어 깊이 2를 선택했습니다. 그런데 워크포워드 검증은 여전히 **훈련 점수가 높은 순서**로 진행합니다. 상위 세 개를 시험하면 선택한 후보가 포함되고, 두 개만 시험하면 빠집니다.

```bash
python examples/selected_comparison_demo.py
```

```text
top_n=3 CONDITIONAL delta=7.0 reason=None
top_n=2 UNMEASURED delta=None reason=OUTSIDE_TEST_TOP_N
```

| [예제](examples/selected_comparison_demo.py)에서 비교한 값 | 상위 3개 시험 | 상위 2개 시험 |
|---|---:|---:|
| 훈련 1위의 시험 점수 (깊이 4) | 11 | 11 |
| 선택 후보의 시험 점수 (깊이 2) | −3 | 관측하지 않음 |
| 선택 후보의 홀드아웃 점수 | 4 | 4 |
| 기존 `holdout_result["fitness_vs_test"]` | −7 | −7 |
| 새 `holdout_minus_selected_test` | **+7** | **None** |

기존 값은 선택 후보의 홀드아웃 점수 4에서 훈련 1위의 시험 점수 11을 뺍니다. 새 함수는 **동일한 행**을 기준으로 4에서 −3을 빼므로 결과가 +7입니다. 시험 점수가 없다면 1위의 점수로 대신하지 않고 차이를 비워 둡니다.

**데모용 예제 (소스 체크아웃 필요).** 소스 루트에서 Python을 시작해 실행하세요. 휠만 설치한 환경에는 `examples/`가 없습니다. 출력은 `RETURNS_MATCHED 1 2 7.0`입니다. 격자의 두 번째 행이 훈련 순위로는 세 번째라 시험 목록의 인덱스 2에서 점수를 찾았습니다. 모든 인덱스는 0부터 시작합니다. 훈련 점수가 같으면 격자의 원래 순서를 지키고, 매개변수 값이 같아도 다른 행의 관측값을 섞지 않습니다.
```python
from examples.selected_comparison_demo import sample_run
from omega_lock.selected_comparison import selected_comparison_v1
result, records = sample_run(3)
view = selected_comparison_v1(vars(result), returns=records)
print(view["evidence"], view["grid_idx"], view["test_index"], view["holdout_minus_selected_test"])
```
**직접 실행한 결과 (휠 설치에서도 사용 가능).** `run_p1`의 반환값으로 `read_selected(result)`를 호출하세요. 같은 실행에서 공유한 평가 기록을 보관했다면 `read_selected(result, [vars(row) for row in trail])`을 호출합니다. 다른 필드를 읽기 전에 `INCONSISTENT`인지 확인하고 `reason`을 살펴보세요. `source_status`는 `CONDITIONAL`과 `OUTSIDE_TEST_TOP_N` 결과에만 들어 있습니다.
```python
from omega_lock.selected_comparison import selected_comparison_v1
def read_selected(result, records=None):
    view = selected_comparison_v1(vars(result), returns=records)
    if view["status"] == "INCONSISTENT":
        raise ValueError(view["reason"])  # source_status 없음
    return view
```

| `status` | 의미 | 후속 처리 |
|---|---|---|
| `CONDITIONAL` | 같은 실행의 기록을 신뢰한다는 전제에서 선택한 행에 두 관측값이 모두 있습니다. | 차이와 `source_status`를 함께 보관하세요. 차이 0은 실제 동점입니다. 원래 실행이 실패했어도 차이가 나올 수 있습니다. |
| `UNMEASURED` | 지원하지 않는 보고서이거나 선택·시험·홀드아웃 기록이 없거나, 선택 행이 시험 범위 밖입니다. | `None`과 `reason`을 유지하세요. `OUTSIDE_TEST_TOP_N`이면 홀드아웃은 알려져도 시험 인덱스와 점수는 비어 있습니다. |
| `INCONSISTENT` | 필수 필드, 실행 상태, 순서, 좌표, 표본 수, 점수나 평가 기록이 맞지 않거나 계산 결과가 표현 범위를 넘었습니다. | 원본을 확인하세요. 기록 불일치를 무시하거나 빈 차이를 0으로 바꾸면 안 됩니다. |

### 입력과 검증 범위, 이전 버전에서 옮기기

- `vars(result)` 또는 `P1Result.save`로 저장한 JSON을 읽은 사전을 전달합니다. 한 번의 최대화 실행에서 나온 `omega-lock.p1-result.v2` 형식의 `grid` 또는 `zooming_grid` 결과를 사용합니다. `grid_results`, `grid_best`, 탐색 설정과 제약 정책, 실행 상태, 워크포워드 배열과 홀드아웃 기록을 그대로 두세요. 반복 탐색과 Optuna 보고서는 형식이 다릅니다.
- 점수는 파이썬 내장 정수 또는 유한한 실수여야 합니다. 논리값·NaN·무한대는 점수로 쓸 수 없습니다. 한 점수를 여러 필드에 옮겨 적었다면 자료형과 값이 모두 같아야 합니다. `0`과 `0.0`은 서로 어긋난 기록으로 봅니다. 서로 다른 관측값끼리는 자료형이 달라도 됩니다. 표본 수와 인덱스는 0 이상의 정수입니다. 좌표는 자료형과 값이 모두 일치해야 합니다. 자세한 항목은 [API 문서](docs/API.md)에 있습니다.
- `STATIC_REPORT`는 보고서 내부의 일관성을 확인했다는 뜻입니다. `RETURNS_MATCHED`까지 확인하려면 세 `AuditingTarget`이 같은 목록과 `itertools.count()`를 공유하게 하고 `returns=[vars(row) for row in trail]`을 넘기세요. 0번 라운드에서 호출 번호 0부터 기준점, 민감도, 격자, 시험, 홀드아웃 순으로 직렬 실행한 기록이 필요합니다. 앞의 두 구간은 순서와 역할을 확인하고 이후에는 점수·표본 수·좌표와 제약에 따른 선택도 대조합니다. 실행 상태는 `PASS`이거나 `FAIL:CONSTRAINTS,KC-4`처럼 [형식에 맞는 실패 목록](docs/API.md)이어야 합니다. 평가 기록을 넘기지 않으면 `CONSTRAINTS`는 `hard_fail`에서 훈련 1위를 선택한 경우에만 인정하며, 이때 제약을 지킨 행이 있었는지는 알 수 없습니다. 평가 기록을 넘기면 `hard_fail`에서 모든 격자 기록이 제약을 위반했을 때만 `CONSTRAINTS`가 있어야 하고, 그 밖의 경우에는 없어야 합니다. `AuditingTarget`은 점수를 실수로 저장하므로, 대조하는 점수가 모두 실수인 기록은 값이 같은 보고서의 정수와 일치하는 것으로 봅니다. 중간에 검증이나 추가 탐색 호출이 끼어 있는 기록은 지원하지 않습니다.
- 정수끼리 빼면 크기와 관계없이 결과도 정확한 정수입니다. 정수와 실수가 섞이면 저장된 값을 `Fraction`으로 바꿔 먼저 뺀 뒤 결과만 한 번 실수로 반올림합니다. `2**53 + 1`과 `float(2**53)`의 차이는 순서에 따라 `1.0` 또는 `-1.0`입니다. 정확한 차이가 가장 큰 유한 실수를 조금 넘더라도 그 값으로 반올림되면 `CONDITIONAL`을 유지합니다. 반올림한 결과가 실수 범위를 넘을 때만 `DELTA_OVERFLOW`를 반환하고 차이는 비웁니다. 다른 `INCONSISTENT` 결과와 마찬가지로 `evidence`는 `"NONE"`이며 인덱스와 점수도 비어 있습니다. 입력 전에 사라진 정밀도는 복원할 수 없습니다.
- 0.3.14에서 옮길 때 기존 보고서를 변환할 필요가 없습니다. 원래 필드는 보존하고 필요할 때만 `omega-lock.selected-comparison.v1` 결과를 별도로 저장하세요. 함수는 평가 대상을 다시 호출하거나 원래 판정을 바꾸거나 배포를 승인하지 않습니다. 그럴듯하게 바뀐 수치는 보고서만으로 식별하기 어렵습니다. 기록이 일치해도 출처와 데이터 분할의 독립성, 평가 함수의 동일성까지 보장되지는 않습니다.

## 30초 배포 승인 함정 재현

소스 루트에서 선택 의존성인 Optuna를 설치하고 아래 예제를 실행하세요. 네 가지 상황에서 감사 절차의 성공 여부와 배포 승인 여부가 어떻게 달라지는지 확인할 수 있습니다.

```bash
python -m pip install -e ".[p2]"
python examples/reproduce_optuna_traps.py
```

| 상황 | 판정 근거 | `passed` | `deployment_authorized` |
|---|---|---|---|
| 홀드아웃 평가 함수 생략 | 감사는 끝났지만 검증은 `SKIP`입니다. | True | **False** |
| 점수 전체가 하락 | 상관계수는 1이지만 평균이 101 떨어졌습니다. | False | False |
| 정규화 점수 급락 | 하락 폭 0.78은 한도 1.0 이내지만 하락률이 97.5%입니다. | False | False |
| 홀드아웃 점수 동일 | 상관계수와 두 하락 한도를 모두 충족합니다. | True | True |

<details>
<summary>오프라인 Optuna 예제의 실제 출력</summary>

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
<summary>이전 버전과 계속 지원하는 보조 함수</summary>

## v0.3.14 — 문서·패키지 메타데이터 정리

이전 패치에서는 패키지 설명과 예제의 표현을 정리했습니다. 당시 공개 API와 검증에 사용한 과거 자료는 그대로 유지됩니다.

## v0.3.13 — 보존된 기능 변경

점수 목록과 Optuna 검사에는 절대 한도와 상대 한도가 모두 적용됩니다. `omega_lock.holdout_defense`의 보조 함수도 계속 사용할 수 있습니다. `compute_deflated_threshold`는 `base + MDE * sqrt(1 + ln(max(1, trials)))`로 기준을 계산합니다. `classify_calibration_verdict`는 홀드아웃 실패 시 `M0_HOLD`, 통과 후 `delta > MDE`일 때 `ESTABLISHED`, 나머지는 `NOT_ESTABLISHED`를 반환합니다. 이 규칙만으로 검정력이나 데이터 독립성을 알 수는 없습니다.

</details>

## 시작 · 단독 사용 · 도킹

설치 후 빈 디렉터리에서 작은 파일 두 개를 만들어 보세요. 실제 데이터는 유한한 숫자로 된 UTF-8 JSON 배열 두 개로 준비합니다. 길이와 후보 순서가 같아야 하고 각 배열에 서로 다른 값이 두 개 이상 있어야 합니다. 각 파일을 점수순으로 따로 정렬하면 후보 쌍이 어긋납니다.

```bash
python -c "import json; from pathlib import Path; Path('train.json').write_text(json.dumps([1,2,3]), encoding='utf-8'); Path('holdout.json').write_text(json.dumps([1,2,3]), encoding='utf-8')"
omega-lock gate --train train.json --holdout holdout.json --report gate.html
```

판정은 `PASS`, 상관계수는 `1.000`, 평균 하락 폭은 0, 종료 코드는 0입니다. 홀드아웃 점수만 역순으로 바꾸면 `FAIL`과 종료 코드 1을 확인할 수 있습니다. `gate.html`에는 결과표가 저장됩니다. Python에서는 항목별로 판정 근거를 확인할 수 있습니다.

```python
from omega_lock.simple import gate_scores

ids = ["a", "b", "c"]
result = gate_scores([1, 2, 3], [-100, -99, -98], train_ids=ids, holdout_ids=ids)
assert result.pearson == 1.0 and result.degradation_gap == 101.0
assert not result.deployment_authorized
assert gate_scores([1, 2, 3], [1, 2, 3]).deployment_authorized
```

후보 ID를 사용할 때는 두 목록을 모두 넘기세요. 점수마다 비어 있지 않은 고유 문자열 하나가 필요합니다. 길이, 후보 또는 순서가 다르면 `ValueError`가 발생합니다. ID를 생략하면 정렬 상태를 직접 확인해야 합니다. CLI는 점수 배열만 받고 논리값, 문자열, 유한하지 않은 수는 거부합니다.

**다른 프로젝트의 패키지를 함께 설치할 필요는 없습니다.** [연동 문서](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/DOCKING.md)에 따르면 `omegaprompt`는 실행 시 `omega-lock>=0.3.12,<0.4.0`에 의존합니다. `antemortem`은 CI에서 특정 소스 버전을 참조합니다.

## 30초 요약

많은 후보 중 최고점만 남기면 우연히 좋은 점수를 받은 후보를 고를 가능성도 커집니다. 탐색에 쓰지 않은 데이터로 같은 후보들을 평가하고, 처음에 정한 범위 안에서 결과가 유지되는지 확인하세요. 점수가 떨어진 이유는 과적합부터 데이터 분포 변화, 평가 코드 오류, 후보 순서 불일치까지 다양합니다. 판정 하나로 원인을 단정할 수 없습니다.

## 운 좋은 우승자가 떨어지는 것을 직접 보세요 — 60초, 준비물 없음

```bash
omega-lock demo
```

고정된 합성 데이터로 실행하는 오프라인 예제입니다. 실제 출력 중 홀드아웃 결과는 다음과 같습니다.

```text
    candidate       train    holdout   gap
    best_any         5.967    1.527     -74.4%   <- collapses out-of-sample
    best_feasible    5.233    5.276      +0.8%   <- holds up
```

훈련 상위 10개의 훈련·시험 점수 상관계수는 0.179로 기본 기준 0.3보다 낮아 `FAIL:KC-4`가 나옵니다. 제약을 충족한 후보만 따로 검사하면 0.909입니다. 데모는 예상한 실패와 비교 결과를 재현하면 정상 종료합니다. CI 판정에는 `gate`를 사용하세요.

## CI에 끼워 넣기

태그가 공개되면 [해당 버전의 Action](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/action.yml)을 고정해서 사용할 수 있습니다. 아래 예제는 저장소 루트에 두 점수 파일이 있다고 가정합니다. CI에서 파일을 만든다면 평가 단계를 먼저 실행하세요.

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

기본 Python은 3.12입니다. Action은 기본적으로 해당 태그의 소스를 설치하고 `passed` 값을 출력합니다. 다른 버전이나 `latest`를 지정하면 PyPI에서 설치합니다. 두 배열의 상관관계와 평균 하락 폭을 검사합니다. 배열만으로는 어떤 후보를 선택했는지 알 수 없어 선택 후보를 따로 검사하지는 않습니다. Action 입력으로 상관계수 기준을 조정할 수 있습니다. 점수 방향이나 하락 한도까지 지정하려면 설치 후 CLI를 직접 실행하세요.

```bash
omega-lock gate --train train.json --holdout holdout.json --direction maximize --pearson-min 0.3 --max-degradation-gap 1.0 --max-relative-degradation 0.50
```

| 종료 코드 | 뜻 | 조치 |
|---|---|---|
| 0 | 설정한 검사를 통과했습니다. | 나머지 필수 검사를 진행합니다. |
| 1 | 기준을 벗어났거나 상관계수를 계산할 수 없습니다. 빈 배열, 길이 불일치, 상수 배열도 여기에 해당합니다. | 실패 사유와 후보 순서를 확인합니다. |
| 2 | 파일 읽기 실패, JSON 오류, 잘못된 점수 형식 또는 허용 범위 밖의 기준값입니다. | 입력을 고친 뒤 다시 실행합니다. |

병합을 막으려면 저장소에서 이 작업을 필수 검사로 설정하세요. Python에서 점수 목록이나 Optuna의 배포 가능 여부를 판단할 때는 `deployment_authorized`를 읽어야 합니다. Optuna에서 홀드아웃을 건너뛰어도 `passed=True`일 수 있습니다.

## 이미 Optuna study가 있나요? 기존 실험에 검사 추가하기

소스 루트에서 `python -m pip install -e ".[p2]"`를 실행하거나 배포 후 `omega-lock[p2]==0.3.15`를 설치하세요. Optuna(3 이상 5 미만)는 해당 기능을 호출할 때 불러옵니다. 아래 예제는 메모리에 실험을 만들고 훈련 점수를 그대로 돌려주는 함수로 연동을 확인합니다.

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

실제 단일 목적 실험에서는 별도로 남겨 둔 데이터로 매개변수를 평가하고 원래 목적 함수와 같은 방향으로 점수를 반환하세요. 기본 `top_n=10`이면 점수가 있는 완료된 시행 중 상위 10개까지 검사합니다. `top_n < 2`, 다목적 실험 또는 완료된 점수가 없는 경우에는 `ValueError`가 발생합니다.

완료된 시행 중 하나라도 `user_attrs["feasible"]`에 논리값이 있으면 명시적으로 참인 후보만 선택할 수 있습니다. 해당 표시가 전혀 없으면 `best_any`를 사용합니다. 제약을 충족한 선택 후보가 상위 N개 밖이라면 평가 함수가 한 번 더 호출됩니다. 후보군 평균과 실제 선택 후보 모두 하락 한도를 지켜야 합니다. `degradation_gap`과 `selected_degradation_gap`을 함께 확인하세요.

## 게이트가 실제로 확인하는 것

| 항목 | 기본 규칙 | 적용 범위 |
|---|---|---|
| 워크포워드 검증 | 피어슨 상관계수를 계산할 수 있고 그 값이 0.3 이상이어야 합니다. | 같은 후보끼리 짝지은 점수의 선형 관계를 봅니다. 순위 일치나 점수 자체의 품질을 보장하지 않습니다. |
| 점수 하락 | 목적 방향을 반영한 하락 폭이 1.0 이하이고 훈련 기준값이 양수라면 하락률도 0.50 이하여야 합니다. | `gate_scores`와 CLI는 평균을 검사합니다. Optuna는 선택 후보도 별도로 검사합니다. |
| 제약 충족 여부 | 지연 시간, 비용, 위험 한도 등을 함수로 선언합니다. 전체 1위가 한도를 넘으면 `best_feasible`과 `best_any`가 달라질 수 있습니다. | `AuditingTarget`이 위반 내역을 기록하고 `P1Config.constraint_policy`가 선택 방식을 정합니다. 점수 배열 CLI에는 제약 입력이 없습니다. |
| 평가 이력 | 평가 대상과 실행 단계, 역할, 라운드, 호출 순서를 기록합니다. | 라이브러리에서 선택할 수 있습니다. CLI는 판정과 선택 사항인 HTML 결과표를 제공합니다. |

최대화할 때 하락 폭은 `mean(train) − mean(holdout)`입니다. 손실처럼 작을수록 좋은 지표에는 `direction="minimize"`를 사용합니다. 빼는 순서만 바뀌고 하락률의 분모는 원래 훈련 평균입니다. 훈련 평균이 0 이하면 비율은 `None`이고 사유는 `UNDEFINED_NONPOSITIVE_TRAIN_BASELINE`입니다. 이때도 절대 한도는 적용합니다.

두 한도는 경계값을 포함하며 0 이상의 유한한 수로 지정해야 합니다. `None`이나 논리값으로 끌 수 없습니다. 절대 한도는 변환된 이진 실수를 정확한 분수로 계산해 비교하고, 상대 한도는 `Fraction(str(value))`로 십진 표현을 분수로 바꿔 비교합니다. 정확히 50%면 해당 기준을 통과하지만 실제 값이 더 크다면 화면에 0.50으로 표시돼도 실패합니다. 표현할 수 없는 하락 폭은 배포를 승인할 근거가 될 수 없습니다. 지표에 맞는 한도는 결과를 보기 전에 정하세요.

## CLI 게이트와 라이브러리 탐색의 역할

`omega_lock.simple.gate_scores`는 `GateVerdict`를 반환합니다. 평가 함수부터 시작한다면 `omega_lock.simple.audit`가 `run_p1` 호출을 간소화합니다. 전체 탐색에서는 `test_target`이 훈련 상위 N개를 시험하고, 별도의 `holdout_target`이 최종 선택 행을 한 번 평가합니다. 기본 `holdout_mode="evidence_only"`에서는 홀드아웃 결과를 기록해도 판정이 달라지지 않습니다. 판정에 반영하려면 `"gate"`와 함께 점수나 표본 수 비율의 하한을 정하세요. `check_kc4`와 격자 탐색은 각자의 기준을 사용합니다.

기본 `constraint_policy="record"`는 위반을 기록하면서 훈련 1위를 선택합니다. `"prefer_feasible"`은 제약을 지킨 후보 중 최고점을 택하고 모두 위반하면 전체 1위로 돌아갑니다. `"hard_fail"`도 가능한 후보를 우선하지만 모두 위반한 경우 실행을 실패로 판정합니다. 선택 행이 남아 있어도 상태를 함께 확인해야 합니다.

### 다른 도구와 함께 쓰는 방법

| 현재 쓰는 도구 | 연결할 때 할 일 |
|---|---|
| Optuna, Ax, Ray Tune, 격자 탐색 | Optuna 전용 함수를 쓰거나 다른 탐색기에서 후보별 점수 쌍을 내보냅니다. |
| MLflow, Weights & Biases | 실행별 입력과 분할 기준, 판정 규칙, 결과표를 함께 보관합니다. |
| promptfoo, DSPy, 자체 평가 도구 | 후보를 고정하고 별도 데이터에서 같은 지표를 측정한 뒤 후보 ID를 유지합니다. |

표는 연동 방법을 설명합니다. 모든 도구에 전용 연결 기능이 제공되는 것은 아닙니다. 자세한 범위는 [도구별 역할](docs/TOOLKIT_POSITIONING.md)을 참고하세요.

### 실행 비용과 재현 방법

점수 검사는 입력받은 값을 그대로 사용합니다. 선택 행 비교 함수의 **추가 평가 호출은 0회**입니다. 격자 행이 G개이면 정렬에 O(G log G) 시간이 들고, 고정 크기 평가 기록을 전달하면 이를 한 번 더 순회합니다. 반면 세 축에 각각 다섯 값을 두고 전체 조합을 탐색하면 격자 평가만 125회입니다. 기준점·민감도·시험·홀드아웃 평가는 별도이며 확대 탐색에서는 범위를 좁혀 격자 평가를 반복합니다.

데이터 분할, 후보 순서, 평가 코드와 의존성 버전, 난수 시드, 제약과 기준값을 보관하세요. 원본 보고서와 호출 순서대로 덧붙인 평가 이력을 함께 남기면 나중에 대조할 수 있습니다. 선택 사항인 SHA-256 해시 체인은 신뢰할 수 있는 기준과 대조할 때 저장된 감사 JSON의 변경을 탐지하는 데 쓰입니다. 작성자를 인증하거나 파일 덮어쓰기를 막지는 않습니다. [신뢰 모델](docs/TRUST_MODEL.md)에서 한계를 확인하세요.

[0.3.9 수치 검증 문서](docs/UPGRADE_0_3_9.md)는 극단적인 크기의 점수, 유한하지 않은 입력 처리와 병렬 평가 시 아직 소비하지 않은 작업을 64개로 제한하는 방식을 다룹니다. 기본 실행은 직렬입니다. `examples/benchmark_battery.py`와 `run_benchmark`는 정해진 과제의 결과표를 계산하고 회귀 검사에서는 `stress_rank_spearman` 등을 확인합니다. 실제 환경의 속도나 성능을 보증하는 수치는 아닙니다.

## 설치

**소스 버전 0.3.15** · Python 3.11 이상 · NumPy 1.24 이상 · [Apache-2.0](LICENSE). 배포 여부는 [PyPI 0.3.15](https://pypi.org/project/omega-lock/0.3.15/), [GitHub v0.3.15](https://github.com/hibou04-ops/omega-lock/releases/tag/v0.3.15), [배포 작업](https://github.com/hibou04-ops/omega-lock/actions/workflows/publish.yml)에서 각각 확인하세요. 소스 버전만으로 발행 여부를 알 수 없습니다.

PyPI에 해당 버전이 올라온 뒤에는 다음과 같이 설치합니다.

```bash
python -m pip install "omega-lock==0.3.15"
omega-lock --version
```

소스 태그가 공개되면 해당 버전을 직접 지정할 수도 있습니다.

```bash
python -m pip install "omega-lock @ git+https://github.com/hibou04-ops/omega-lock.git@v0.3.15"
```

```bash
omega-lock demo
omega-lock gate --help
```

uv를 쓴다면 `uvx omega-lock@0.3.15 --help`로 PyPI 버전을 고정해 도움말을 볼 수 있습니다. CLI 명령은 `demo`, `gate`, `report` 세 가지입니다. `omega-lock diff`는 제공하지 않습니다. 저장한 결과에서 HTML을 만들 때는 `omega-lock report --input result.json -o report.html`을 실행합니다. 표준 라이브러리만 쓰는 `render_html`은 같은 입력으로 동일한 단일 파일을 만들고, 자료에 따라 판정·제약 충족 여부·민감도 순위·산점도를 표시합니다.

**더 읽기** · [쉬운 한국어](EASY_README_KR.md) · [쉬운 영어](EASY_README.md) · [동작 원리](docs/HOW_IT_WORKS.md) · [예제 모음](docs/EXAMPLES_GALLERY.md) · [API](docs/API.md) · [변경 이력](CHANGELOG.md) · [문제 신고](https://github.com/hibou04-ops/omega-lock/issues)

**관련 도구** · 프롬프트 평가용 [omegaprompt](https://github.com/hibou04-ops/omegaprompt) · 코드 변경 계획을 검토하는 [antemortem](https://github.com/hibou04-ops/antemortem-cli)

<sub>**배지와 다운로드 수의 해석.** 배지나 다운로드 수, 별 개수는 노출 정도를 짐작하는 데 쓰일 수 있지만 정확성·신뢰성·품질이나 배포 준비를 입증하지 않습니다. 감사 증거나 배포 승인 근거로 사용하지 마세요. 이 문서에서는 PyPI나 GitHub의 다운로드 통계를 제시하지 않습니다.</sub>

<sub>**용어 안내.** `ParamSpec`은 탐색할 축의 정의, `EvalResult`는 점수와 표본 수, `KCThresholds`는 판정 기준을 담습니다. `measure_stress`는 매개변수를 조금 바꿨을 때 점수가 얼마나 민감하게 변하는지 측정합니다. 기존 연동 코드에서 사용하던 이름은 그대로 유지합니다.</sub>
