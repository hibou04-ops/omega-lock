# omega-lock

[쉬운 한국어](EASY_README_KR.md) · [Plain English](EASY_README.md) · [한국어 상세 안내](README.ko.md) · [English](README.md)

[![Source version](https://img.shields.io/badge/version-0.3.15-blue.svg)](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)
[![pip install omega-lock](https://img.shields.io/badge/pip%20install-omega--lock-3775A9.svg)](https://pypi.org/project/omega-lock/)

**튜닝할 때 점수가 좋았던 설정을 새 데이터에서도 그대로 써도 될까요?**

여기서는 두 가지 예제로 판단에 필요한 숫자를 읽는 법을 설명합니다. CI 설정과 Python 사용법, 자세한 입력 형식은 [한국어 상세 안내](README.ko.md)에서 볼 수 있습니다.

## v0.3.15 — 실제로 쓸 후보의 점수 비교하기

비용을 생각하면 의사결정나무의 깊이는 2까지만 허용할 수 있는데, 훈련에서는 깊이 4가 1등을 했습니다. 정작 궁금한 건 깊이 2의 시험 점수입니다. 상위 두 개만 시험했다면 깊이 2의 점수가 없을 수도 있습니다.

Python 3.11 이상을 갖춘 새 환경에서 [0.3.15 소스](https://github.com/hibou04-ops/omega-lock/tree/v0.3.15)의 `pyproject.toml`이 있는 디렉터리로 이동해 실행하세요.

```bash
python -m pip install .
python examples/selected_comparison_demo.py
```

```text
top_n=3 CONDITIONAL delta=7.0 reason=None
top_n=2 UNMEASURED delta=None reason=OUTSIDE_TEST_TOP_N
```

상위 세 개를 시험했을 때 깊이 2의 시험 점수는 −3이고, 마지막까지 따로 남겨 둔 홀드아웃의 점수는 4입니다. 두 값의 차이는 **+7**입니다. 두 개만 시험했을 때는 깊이 2의 홀드아웃 점수만 알 수 있습니다. 이때 차이는 비워 둡니다. 실제로 점수가 같았다면 차이는 0이었을 겁니다.

Python 함수 `selected_comparison_v1`은 한 번의 격자 탐색 기록을 읽습니다. 평가 함수를 다시 호출하지 않습니다. `CONDITIONAL`은 같은 실행의 기록을 신뢰할 때 두 점수를 비교할 수 있다는 뜻입니다. `UNMEASURED`는 비교할 관측값이 부족하거나 지원하지 않는 결과라는 뜻입니다. `INCONSISTENT`라면 입력 기록이나 계산 오류를 확인하세요. 세 상태 모두 원래 판정을 바꾸지 않습니다. [릴리스 노트](docs/releases/v0.3.15.md)에 실행 가능한 예제가 있습니다.

## v0.3.14 — 문서·패키지 메타데이터 정리

이 버전에서 정리한 설명과 예제 표기를 유지합니다. 기존 보고서도 그대로 쓸 수 있습니다. `fitness_vs_test` 필드는 계속 훈련 1위의 시험 점수를 기준으로 삼습니다.

## v0.3.13 — 보존된 기능 변경

점수 검사는 몇 점을 잃었는지와 몇 퍼센트가 떨어졌는지를 함께 살펴봅니다. 직접 정한 규칙에 따라 기준을 조정하고 결과를 분류하는 `holdout_defense` 보조 함수도 계속 사용할 수 있습니다.

## 시작 · 단독 사용 · 도킹

설치형 명령만 필요하다면 아래 두 방법 중 하나를 선택하세요. 소스에 적힌 버전과 실제 배포 상태는 다를 수 있으니 먼저 [PyPI](https://pypi.org/project/omega-lock/0.3.15/) 또는 [GitHub](https://github.com/hibou04-ops/omega-lock/releases/tag/v0.3.15)에서 확인하세요. 설치할 때는 인터넷이 필요할 수 있지만 예제는 설치 후 오프라인에서 키 없이 실행할 수 있습니다.

**PyPI에서 설치**

```bash
python -m pip install "omega-lock==0.3.15"
omega-lock --version
```

**소스 태그로 설치**

```bash
python -m pip install "omega-lock @ git+https://github.com/hibou04-ops/omega-lock.git@v0.3.15"
```

다른 프로젝트의 패키지를 함께 설치할 필요는 없습니다. 이미 사용 중인 탐색기에서 점수 목록을 내보내도 됩니다. Optuna 전용 기능을 쓰려면 `p2` 옵션으로 설치하세요. 자세한 내용은 [연동 안내](https://github.com/hibou04-ops/omega-lock/blob/v0.3.15/DOCKING.md)와 [수치 계산 설명](docs/UPGRADE_0_3_9.md)을 참고하세요.

## 이야기로 시작합니다

여러 설정을 시험해 가장 높은 점수를 얻은 설정을 골랐습니다. 마침 그 설정에 유리한 사례가 많아서 점수가 높았을 수도 있습니다. 튜닝하기 전에 데이터를 일부 떼어 두고, 후보와 채점 방법을 그대로 유지한 채 그 데이터에서 다시 평가해 보세요.

## 모든 것을 설명하는 한 장의 그림

```text
후보                A      B      C
훈련 점수           1      2      3
새 데이터 점수   -100    -99    -98
```

순위는 같고 상관계수도 1입니다. 하지만 모든 후보가 101점씩 떨어졌습니다. 기본 한도인 1.0점을 넘었으므로 검사에서 탈락합니다. 이처럼 점수가 얼마나 변했는지도 따져야 합니다.

## 직접 보세요 — 60초, 완전히 오프라인

```bash
omega-lock demo
```

이 별도의 합성 예제에서는 훈련 1위가 5.967에서 1.527로 떨어집니다. 제약을 지킨 후보 중 1위는 5.233에서 5.276으로 바뀝니다. 데모는 예상한 실패까지 재현하면 정상 종료합니다. 실제 점수가 떨어진 원인은 점수만으로 알 수 없습니다.

## 당신의 작업에 직접 써 보기 — 명령 한 줄

`train.json`에 `[1,2,3]`을, `holdout.json`에 `[-100,-99,-98]`을 넣어 보세요. 파일은 UTF-8 JSON 형식으로, 이름표 없이 유한한 숫자만 넣습니다. 두 파일이 있는 디렉터리에서 실행하세요.

```bash
omega-lock gate --train train.json --holdout holdout.json --report gate.html
```

위 예제는 실패하고 종료 코드 1을 돌려줍니다. 홀드아웃만 `[1,2,3]`으로 바꾸고 다시 실행하면 통과하며 종료 코드는 0입니다. 파일 형식이나 명령 옵션이 잘못되면 2입니다. 검사가 끝나면 `gate.html`을 열어 결과를 보세요.

## 실제로 무엇을 살펴보는가

1. **점수가 함께 움직이나요?** 두 배열의 같은 위치에 같은 후보가 와야 합니다. 길이가 같고 각 배열 안에서 값이 달라야 합니다. 기본 피어슨 상관계수 하한은 0.3입니다. 빈 배열이나 모든 값이 같은 배열은 통과할 수 없습니다.
2. **평균이 얼마나 나빠졌나요?** 기본적으로 1.0점 넘게 떨어지거나, 훈련 평균이 양수일 때 50% 넘게 떨어지면 실패합니다. 훈련 평균이 0 이하이면 하락 폭에는 점수 한도만 적용합니다. 손실처럼 작을수록 좋은 지표는 `--direction minimize`로 지정하세요. 한도는 새 점수를 보기 전에 정합니다.
3. **허용된 설정인가요?** 비용이나 지연 시간 같은 조건은 Python에서 선언합니다. 격자 탐색의 기본 설정은 위반을 기록만 합니다. 가능한 후보가 하나도 없을 때 실행이 실패해야 한다면 `hard_fail`을 쓰세요. 점수 파일 두 개만으로는 이런 조건을 확인할 수 없습니다.
4. **나중에 판단 근거를 볼 수 있나요?** 데이터 분할, 후보 순서, 설정과 버전을 보관하세요. Python에서 평가 이력을 남기고 해시 체인을 추가해 저장된 기록의 변경 여부를 확인할 수 있습니다. CLI는 요청할 때 HTML 결과표를 만듭니다.

## 기억할 단 한 가지

그룹 평균이 괜찮아도 실제 선택한 후보의 점수가 나쁠 수 있습니다. Optuna에서는 `deployment_authorized`를 확인하세요. 홀드아웃 평가 함수를 생략하면 감사가 정상적으로 끝나도 배포 승인은 거짓입니다. 저장한 격자 탐색 결과라면 선택한 후보가 시험에 포함됐는지 먼저 확인하고, 관측하지 않은 값은 비워 두세요.

[한국어 상세 안내](README_KR.md) · [영문 안내](README.md) · [쉬운 영어](EASY_README.md) · [예제 모음](docs/EXAMPLES_GALLERY.md)
