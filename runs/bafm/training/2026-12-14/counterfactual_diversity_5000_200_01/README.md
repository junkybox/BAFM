# Counterfactual predictor — layout 다양성 확대

**2026-12-15 16:15 KST에 학습과 평가를 완료했다.** 실행한 행동의 gain만 학습한 모델과 비교해, 미실행 후보에 대한 관측 제약을 추가한 두 방식은 test map 20개 중 15개에서 더 좋은 후보를 골랐다. 5개에서는 평균 손실이 커졌다. 이번 평가는 classical controller가 방문한 상태에서 다음 한 번의 scan을 예측한 결과다. 새 predictor를 적용한 탐사 거리와 안전성은 아직 측정하지 않았다.

## 새 환경에서의 후보 선택

각 map에서 8개 시점을 골라 총 160개 시점의 후보 1,051개를 평가했다. Utility regret는 같은 후보 집합에서 사후에 확인한 최고 utility와 모델이 고른 후보의 utility 차이다. 0이면 최선의 후보를 골랐다는 뜻이다. 아래 수치는 각 방식의 model seed 3개에 대한 평균이다.

| 학습 방식 | 전체 후보 gain RMSE (m²) ↓ | 미실행 후보만의 RMSE (m²) ↓ | 후보 쌍 순위 정확도 ↑ | 평균 regret ↓ | 실행 feedback만 쓸 때 대비 regret 감소 |
|---|---:|---:|---:|---:|---:|
| 실제 실행 feedback만 사용 · executed | 27.57 | 29.26 | 86.27% | 0.08955 | 기준 |
| 미실행 후보의 gain 범위 추가 · interval | **18.94** | **19.68** | 89.09% | 0.04989 | 44.29% |
| 범위로 순서가 확정된 후보 쌍도 추가 · pairwise | 19.41 | 20.08 | **89.62%** | **0.04838** | **45.97%** |

미실행 후보 891개에서의 오차 감소가 특히 컸다. 실제로 실행한 160개 후보의 RMSE는 같은 순서로 15.04, 14.11, 15.15 m²였다. 미실행 후보의 RMSE는 seed별 전체 제곱오차에서 실행 후보의 제곱오차를 빼고 891로 나눈 뒤 제곱근을 취해 구했다.

후보가 2개 이상인 143개 시점에서 최고 utility의 후보를 고른 비율은 각각 **58.3%, 66.9%, 68.1%**였다. 사후 분석으로, 3개 seed에 걸쳐 regret가 10⁻⁹ 이하인 선택을 집계했다. 같은 시점을 여러 seed에서 평가했으므로 독립적인 환경 수는 20개다.

두 방식 모두 모든 model seed에서 executed보다 평균 regret가 낮았다. 반면 map index 21, 45, 59, 75, 91에서는 두 방식 모두 seed 평균 regret가 높았다. 그림의 왼쪽이 개선된 경우다.

![Test map별 후보 선택 손실 차이](regret_by_map.png)

[Map별 CSV](regret_by_map.csv) · [각 decision의 선택과 오차](training/evaluation_snapshots.csv) · [Seed별 결과](training/evaluation_summary.csv)

| Regret 차이 | 평균 | 95% 신뢰구간 |
|---|---:|---:|
| interval − executed | −0.03966 | [−0.05961, −0.02256] |
| pairwise − executed | −0.04117 | [−0.05899, −0.02557] |
| pairwise − interval | −0.00151 | [−0.00654, +0.00433] |

각 layout에서 seed를 먼저 평균한 다음 같은 layout끼리 차이를 구했다. 20개 layout을 단위로 paired bootstrap을 2,000회 적용했다. 구간은 regret의 절대 차이를 나타낸다. 두 방식 모두 실행 feedback만 사용한 모델보다 손실이 낮았지만, **pairwise를 interval에 더한 효과는 불확실하다.** 마지막 구간에 0이 포함된다. [원본 결과와 bootstrap 계산값](training/evaluation.json)

## 과적합 진단

9개 모델 모두 각 200 epochs와 125,000 optimizer steps를 완료했다. 모델마다 validation에서 실제 실행한 행동의 gain MSE가 가장 낮은 checkpoint를 사용했다.

| 방식 | Best epoch (seed 0, 1, 2) | Best validation RMSE 평균 (m²) | Epoch 200 평균 (m²) |
|---|---|---:|---:|
| executed | 33, 15, 27 | 17.13 | 19.04 |
| interval | 31, 52, 29 | 16.59 | 18.13 |
| pairwise | 59, 52, 29 | 16.62 | 18.35 |

[한 layout에서 학습한 이전 실험](../../../validation/2026-12-14/counterfactual_learning_01/README.md)에서는 best epoch가 1–4였고, 마지막 validation MSE가 최저치보다 94–144% 높았다. 이번에는 best epoch가 15–59로 늦어졌고 마지막 MSE의 증가 폭은 17–27%였다. 후반 과적합 징후는 완화됐지만 남아 있다. 학습량, layout 수, source controller, 시점 추출 방법과 validation 환경이 함께 달라져 다양성만의 효과를 분리할 수 없다.

![학습과 validation 추이](training/learning_curves.png)

[전체 대조군 비교 그림](training/predictor_comparison.png) · [학습 설정](training/protocol.json) · [완료 상태](status.json)

## 데이터와 실행 기록

| Partition | Source episodes | Canonical layouts | 출처 |
|---|---:|---:|---|
| Train | 5,000 | 905 | 기존 production trace 재사용 |
| Validation | 500 | 100 | 기존 별도 validation trace 재사용 |
| Test | 20 | 20 | 미리 고정한 map에서 새 classical rollout |

CPU worker 8개가 sensor trajectory를 검증하고 총 44,160개 snapshot을 저장했다. 두 GPU에서 9개 모델을 학습하고 평가하는 데 약 15시간 8분, 데이터 준비를 포함해 약 17시간 59분이 걸렸다.

새로 5,000 episodes를 수집한 것이 아니다. 원본 5,000 training episodes는 각각 실제로 수집된 기록이며, 단일-map integration에서 사용하지 못했던 여러 환경의 관측을 이번 학습에 사용한다. 모델 구조·loss·learning rate는 그대로 유지한다. 이전 작은 test와 이번 20개 map의 절대 오차를 직접 비교해 개선율을 주장하지 않는다.

- [방법과 실행 절차](../../../../../bafm/COUNTERFACTUAL_DIVERSITY.md)
- [고정 plan과 source 감사](../../../validation/2026-12-14/counterfactual_diversity_01/README_plan.md)
- [사전 검증 결과](../../../validation/2026-12-14/counterfactual_diversity_01/README.md)
- [전체 pipeline 로그](../../../validation/2026-12-14/counterfactual_diversity_01/pipeline.log)
- [실행 PID·명령](../../../validation/2026-12-14/counterfactual_diversity_01/launch_record.json)
- [고정한 collection recipe](recipe.json) · [고정한 training request](training_request.json)
- [개별 GIF 5,520개](gifs/)는 source controller의 trajectory를 보여 준다.

실행은 validation 폴더의 `runtime/`에 고정한 source를 사용한다. 작업용 repository의 코드 수정이 이 실행의 모델이나 replay 함수를 바꾸지 않는다. 원본 map과 trace는 hash로 검증하며 변경하면 중단한다.

다음 명령은 중단 복구에 사용한 절차를 설명하기 위해 보존한다. 이번 실행은 완료되어 재시작할 필요가 없다.

```bash
/home3/mjk/anaconda3/envs/env_dare/bin/python \
  /home3/mjk/BAFM/runs/bafm/validation/2026-12-14/counterfactual_diversity_01/launch.py \
  --resume --workers 8 --devices cuda:0 cuda:1
```

GPU 1만 사용하려면 마지막 옵션을 `--devices cuda:1`로 바꾼다. [학습 결과 원본](training/README.md)과 각 seed의 best·last checkpoint는 `training/`에 있다.
