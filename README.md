# B-AFM

[설치와 실행](docs/README.md) · [핵심 실험과 학습 결과](experiments/README.md) · [한국 특허 초안과 검토 자료](patents/README.md)

이 비공개 저장소에는 출원 검토 중인 자료가 포함되어 있다. 아래 명령의 `/home3/mjk/BAFM`은 실험한 서버의 경로다. 다른 환경에서는 저장소 루트와 현재 Python 환경을 사용한다.

Belief-Conditioned Active Flow Matching을 이용한 자율 탐사 연구 prototype이다. DARE의 simulator와 graph 구성요소를 가져온 독립 repository이며, `/home3/mjk/DARE`를 수정하거나 import하지 않고 BAFM을 학습·평가한다.

현재 구현은 partial occupancy map에서 belief state와 frontier를 구성하고, Discrete Flow Matching으로 frontier sequence를 생성한다. `bafm_execution`은 같은 실행 동작으로 이어지는 후보를 action class로 묶어 관측한 피드백으로 실행 분포를 갱신하며 KL divergence를 제한한다. `cf_*`는 고정된 Flow 후보에서 다음 한 번의 scan으로 얻을 면적을 예측해 순위를 정한다. 각 방식은 검증한 첫 edge만 실행하고 다시 계획한다.

- [수학적 목적과 구현의 한계](bafm/METHOD.md)
- [선택적 frontier 보류의 조건과 재현 명령](runs/bafm/validation/2026-12-15/selective_01/README.md) · [결과와 실패 사례](runs/bafm/exports/2026-12-15/selective_01/분석.md)
- [실제 관측으로 미실행 경로의 gain bounds를 계산하는 방법](bafm/COUNTERFACTUAL.md): 새 연구 방향의 geometry 구현·replay audit
- [Counterfactual bounds를 gain predictor 학습에 연결하는 방법](bafm/COUNTERFACTUAL_LEARNING.md): executed-only·interval·pairwise 비교, 입력과 label 분리, 재현 명령
- [다양한 layout으로 확대하는 학습 절차](bafm/COUNTERFACTUAL_DIVERSITY.md): 원본 5,000/500 episodes 재사용, 별도 test 20 maps, shard·두 GPU·resume
- [실행 분포 제어의 검증 결과](runs/bafm/exports/2026-12-03/execution_control_01/README.md)
- [5,000 training episodes·200 epochs 학습 절차](bafm/LARGE_TRAINING.md)
- [source 정리 및 archive](CLEANUP.md) · 전체 실행 이력은 실험 서버의 `runs/README.md`에 보관한다.
- [DARE 구성요소의 출처와 지원 범위](THIRD_PARTY.md)

## 현재 결과

**현재 목표**는 같은 지도와 seed에서 95% coverage까지의 평균 이동 거리를 가장 좋은 baseline보다 줄이는 것이다. 최소 단축률은 두지 않는다. 성공률, 충돌, 계획 실패, 계산 비용과 신뢰구간을 함께 보고한다.

**2026-12-15 선택적 frontier 보류 실험**에서 첫 12개 지도에 선정한 `defer_bounded`는 기존 B-AFM보다 평균 8.04 m 더 이동했다. 이 결과를 보고 `defer_geo`를 고정해 별도 지도 16개에서 검증했다. 평균 이동 거리는 `defer_bounded` 472.98 m, `defer_geo` 473.17 m, 기존 `bafm` 482.63 m, `rerank` 482.88 m, `static` 482.94 m였다. 160회 전부 성공했고 충돌과 계획 실패는 0회였다. 사전에 정한 `defer_geo`의 기존 B-AFM 대비 평균 단축량은 9.46 m이며 95% 신뢰구간은 −4.49~+22.93 m다.

- [지도별 거리 차이](runs/bafm/exports/2026-12-15/selective_confirm_01/primary.png) · [5개 정책 결과](runs/bafm/exports/2026-12-15/selective_confirm_01/README.md) · [비교 GIF 보관 경로](experiments/README.md#비교-gif)

**2026-12-15 초기 탐사 평가**에서 8개 정책 모두 새 지도 6개 × seed 2개의 12회 전부 95% coverage에 도달했다. 평균 이동 거리는 `static` 475.56 m, `cf_interval`과 `cf_pairwise` 479.04 m, `rerank` 482.06 m, `bafm` 483.26 m, 공통 안전 검사를 적용한 DARE 485.78 m였다. 같은 지도로 후보 다양성을 높여 진단한 60회는 별도 결과에 기록했다. 이후 이 6개 지도는 개발용으로 사용했다.

- [원인 분석과 재현 명령](runs/bafm/exports/2026-12-15/counterfactual_rollout_01/분석.md) · [1차 평가 96회](runs/bafm/exports/2026-12-15/counterfactual_rollout_01/README.md) · [후속 진단 60회](runs/bafm/exports/2026-12-15/counterfactual_edge_01/README.md)
- [시간별 coverage](runs/bafm/exports/2026-12-15/counterfactual_rollout_01/coverage_time.png)

완료된 base-policy 학습은 **training 5,000 episodes + validation 500 episodes, 200 epochs**이다. checkpoint는 `runs/bafm/training/2026-10-22/large_5000_200_01/training/best.pt`에 있다.

2026-12-03 개발 비교에서는 4개 config × 3개 map × 2개 seed의 24 episodes가 모두 95% coverage에 도달했다. 기록된 collision과 planning failure는 0이다. `bafm_execution`의 평균 distance95는 **444.571 m**, `rerank`는 **403.651 m**였다. 현재 결과는 BAFM이 모든 baseline보다 우수하다는 주장을 뒷받침하지 않는다. 사용한 map은 이미 관찰한 개발 데이터이므로 독립적인 최종 일반화 평가와 구분한다.

- [95% coverage 성능표·CSV·분포 audit](runs/bafm/exports/2026-12-03/execution_control_01/README.md)
- 12월 3일 검토본은 실험 서버의 `runs/bafm/exports/2026-12-03/korean_patent_review_03/`에 보관한다.

2026-12-14에는 기존 12개 trajectory의 관측을 이용해 **counterfactual gain predictor integration**을 완료했다. 두 GPU에서 executed-only·interval·pairwise를 각각 3 model seeds × 200 epochs 비교했다. Interval의 평균 gain RMSE는 1.49%, 고정 candidate-bank regret는 2.35% 낮았지만 선택 개선은 한 model seed에만 나타났다. Pairwise 추가의 이점은 확인되지 않았고, best checkpoint가 epoch 1 또는 4에 몰려 일반화 개선이 필요하다. 새 exploration rollout이나 production 학습 결과와 구분한다.

- [학습 곡선·비교 그림·상세 해석](runs/bafm/validation/2026-12-14/counterfactual_learning_01/README.md)

2026-12-15에 [layout 다양성 확대 실험](runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01/README.md)을 완료했다. 905개 layout의 기존 5,000 training episodes를 사용해 9개 모델을 각각 200 epochs 학습했다. 별도 test map 20개에서 실행 feedback만 사용한 모델 대비 평균 후보 선택 손실이 interval은 44.3%, pairwise는 46.0% 낮았다. 두 방식 간 차이는 불확실하며 후반 과적합은 남아 있다. 이 비율은 고정 후보의 regret 감소량이다. [Map별 그림](runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01/regret_by_map.png) · [실행 전 검증](runs/bafm/validation/2026-12-14/counterfactual_diversity_01/README.md)

## 테스트

전체 테스트 중 학습 인덱스와 지도 분할을 확인하는 두 항목에는 원본 `maps_train/`이 필요하다. 새로 clone했다면 [CPU smoke test](docs/README.md)부터 실행한다.

```bash
cd /home3/mjk/BAFM
PY=/home3/mjk/anaconda3/envs/env_dare/bin/python
$PY -m unittest discover -s tests/bafm -v
```

현재 Python 환경을 사용한다. CUDA가 있으면 suite의 `cuda:0` 테스트도 실행된다. 별도 checkpoint inference smoke는 다음과 같다.

```bash
$PY tests/bafm/smoke.py --device cuda:0 \
  --checkpoint runs/bafm/training/2026-10-22/large_5000_200_01/training/best.pt
```

## 두 GPU로 12월 3일 비교 재실행

다음 명령은 기존 결과를 덮어쓰지 않는 새 output을 사용한다. 동일 명칭이 이미 있으면 새 experiment 이름을 정한다. `--configs`에는 파일 경로 대신 아래와 같은 config 이름을 넣는다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -m bafm.sweep \
  --checkpoint runs/bafm/training/2026-10-22/large_5000_200_01/training/best.pt \
  --devices cuda:0 cuda:1 \
  --configs rerank execution_frozen bafm_execution_immediate bafm_execution \
  --maps 0 1 2 --seeds 7 11 --coverage-target 0.95 --steps 512 \
  --save-visuals \
  --output runs/bafm/evaluation/2026-12-08/execution_control_02

$PY -m bafm.execution_assessment \
  --sweep runs/bafm/evaluation/2026-12-08/execution_control_02 \
  --configs rerank execution_frozen bafm_execution_immediate bafm_execution \
  --maps 0 1 2 --seeds 7 11 \
  --output runs/bafm/exports/2026-12-08/execution_control_02
```

각 episode의 metrics와 trace는 config별 폴더에, 개별 GIF는 sweep의 `gifs/`에 함께 저장된다. 모든 config가 끝나면 통합 GIF가 `runs/bafm/visualizations/YYYY-MM-DD/<experiment>/comparisons/gifs/`에 저장된다. 통합 GIF는 decision index로 frame을 맞추므로 시간 비교에는 metric을 사용한다. 실제 실행 날짜는 Asia/Seoul 기준이다.

12월 3일의 원래 측정은 `--device cuda:1`로 수행했다. 위 두 GPU 명령은 episode 처리량을 높이는 실행 방법이며, 같은 latency 조건을 재현하려면 `--devices cuda:0 cuda:1`을 `--device cuda:1`로 바꾸고 단일 worker로 평가한다.

100% coverage 비교는 `--coverage-target 1.0`과 모든 config에 동일한 step cap을 사용한다. 도달하지 못한 episode는 실패 또는 미완료로 남으며, 95%에서 종료한 과거 결과를 100% 결과로 바꾸어 해석하지 않는다.
`execution_assessment`는 위 95% 시험 전용이다. 100% 결과는 sweep이 생성하는 target 기준 report와 graph로 확인하고, 저장된 trace의 최초 95% 지표는 `milestone95_report`로 별도 추출한다.

## 활성 config와 구조

| Config | 용도 |
|---|---|
| `classical`, `static`, `rerank`, `online`, `bafm` | 초기 classical·Flow Matching·온라인 적응 baseline |
| `dare` | 별도 호환 checkpoint를 사용하는 DARE inference 비교 |
| `cf_upper` | 첫 이동 후 관측 가능한 새 FREE 면적의 기하학적 상한 |
| `cf_executed`, `cf_interval`, `cf_pairwise` | 동일한 첫 이동과 tail 평가 규칙에 세 가지 학습 방식의 고정 predictor 적용 |
| `defer_geo`, `defer_bounded` | 관측량과 우회 비용으로 작은 구역의 frontier를 보류한다. 각각 기하학적 면적 상한과 학습한 interval predictor를 사용한다. |
| `defer`, `defer_upper` | 별도 면적 상한 제한과 복원 후 재보류 방지 조건을 제거한 대조군 |
| `selective`, `transit`, `local_gain` | 관측량이 낮을 때 다른 첫 이동을 제안하고 순회 거리와 예상 관측량의 효과를 비교하는 개발용 정책 |
| `execution_frozen` | 최신 실행 분포 제어의 비적응 대조군 |
| `bafm_execution_immediate` | tail utility를 제외한 ablation |
| `bafm_execution` | tail utility와 피드백을 사용하는 실행 분포 제어 |
| `bafm_execution_unbounded` | KL 제한을 제외한 ablation; 위 24-episode 비교에는 포함되지 않음 |

```text
bafm/               정책·학습·평가·보고 도구와 활성 config
bafm/audits/        보존한 map audit와 학습 split manifests
classes/            simulator·sensor·graph·agent 구성요소
parameter.py        simulation constants
maps_train/         training 및 validation map
maps_test/          evaluation map
diffusion_policy/   선택적 DARE node-Transformer inference 호환 코드
tests/bafm/         단위·통합 테스트
runs/bafm/          날짜별 학습·평가·검증·GIF·검토 packet
```

상대 경로는 repository root를 기준으로 해석한다. 다른 작업 디렉터리에서는 `$PY /home3/mjk/BAFM/run.py <command> ...`를 사용할 수 있으며 지원 command는 `run.py --help`로 확인한다. 종료된 일회성 도구와 과거 config·문서는 [cleanup archive](CLEANUP.md)에 보존했다. 기존 runs와 checkpoint 및 특허 검토 packet은 보존한다.
