# Closed-loop 95% coverage 비교

원본 sweep: `/home3/mjk/BAFM/runs/bafm/evaluation/2026-12-15/counterfactual_rollout_01`

6 maps × 2 seeds × 8 configs의 명시한 design을 검증했습니다. 모든 raw summary와 trace의 hash는 `assessment.json`에 기록했습니다.

| Algorithm | 성공/전체 | Distance95 (m) | Time95 (s) | 전체 distance (m) | Efficiency (m²/m) | Collisions | Planning failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| static | 12/12 | 475.556 | 485.486 | 475.556 | 7.494 | 0 | 0 |
| rerank | 12/12 | 482.063 | 491.457 | 482.063 | 7.387 | 0 | 0 |
| bafm | 12/12 | 483.261 | 493.056 | 483.261 | 7.375 | 0 | 0 |
| cf_upper | 12/12 | 478.654 | 489.692 | 478.654 | 7.442 | 0 | 0 |
| cf_executed | 12/12 | 480.144 | 491.923 | 480.144 | 7.416 | 0 | 0 |
| cf_interval | 12/12 | 479.044 | 490.666 | 479.044 | 7.437 | 0 | 0 |
| cf_pairwise | 12/12 | 479.044 | 490.160 | 479.044 | 7.437 | 0 | 0 |
| dare | 12/12 | 485.781 | 600.286 | 485.781 | 7.388 | 0 | 0 |

Distance95와 Time95 평균은 성공 episode만 사용합니다. 전체 distance는 실패를 포함하므로 단독으로 순위를 정하지 않습니다.

![95% coverage 비교](comparison95.png)

| Algorithm | Inference (ms/decision) | Planning (s/episode) | Adaptation (s/episode) | Fallbacks |
|---|---:|---:|---:|---:|
| static | 11.830 | 9.809 | 0.121 | 0 |
| rerank | 8.958 | 9.366 | 0.027 | 0 |
| bafm | 9.103 | 9.229 | 0.565 | 0 |
| cf_upper | 30.661 | 11.038 | 0.000 | 0 |
| cf_executed | 39.122 | 11.779 | 0.000 | 0 |
| cf_interval | 38.162 | 11.622 | 0.000 | 0 |
| cf_pairwise | 36.737 | 11.116 | 0.000 | 0 |
| dare | 1560.325 | 114.506 | 0.000 | 6 |

## cf_pairwise의 paired 비교

| Reference | 공동 성공/전체 pairs | 거리 감소 평균 (%) | 95% map CI (%) | 성공률 차이 | 동일 실행 path |
|---|---:|---:|---|---:|---:|
| static | 12/12 | -0.804 | -1.816 ~ 0.034 | 0.000 | 4 |
| rerank | 12/12 | 0.638 | 0.000 ~ 1.813 | 0.000 | 8 |
| bafm | 12/12 | 0.825 | -0.185 ~ 2.092 | 0.000 | 4 |
| cf_upper | 12/12 | -0.072 | -0.217 ~ 0.000 | 0.000 | 6 |
| cf_executed | 12/12 | 0.248 | -0.217 ~ 0.960 | 0.000 | 5 |
| cf_interval | 12/12 | 0.000 | 0.000 ~ 0.000 | 0.000 | 12 |
| dare | 12/12 | 0.195 | -11.743 ~ 9.478 | 0.000 | 0 |

거리 감소는 `mean(100 × (1 − candidate_distance95/reference_distance95))`이며 CSV의 ratio-of-means와 구분합니다. 실패를 제외해 생기는 선택 편향 때문에 성공률 차이와 함께 읽어야 합니다.

## 범위와 한계

- 총 distance와 modeled time은 failure도 포함한다. 조기 실패의 짧은 이동 거리를 효율 개선으로 해석하지 않는다.
- Distance95/time95는 성공 조건부 결과다. 공통 성공 수와 모든 episode의 성공률을 함께 확인한다.
- Map 단위 bootstrap은 source map 간 독립성을 가정한다. Seed 반복은 독립 map 수를 늘리지 않는다.
- Modeled time은 distance/speed와 기록된 compute의 합이다. 실제 robot wall-clock 측정이 아니다.
- Inference는 planning에 포함되므로 planning+adaptation을 compute로 집계하고 inference를 다시 더하지 않는다.
- 기록되지 않은 terminal planning attempt의 시간은 trace에서 복원할 수 없다. 공유 CPU/GPU 부하와 cold start가 timing에 영향을 줄 수 있다.
- 병렬 worker의 timing은 concurrent throughput 실행 조건이다. 단독 GPU에서의 latency benchmark나 실시간 robot 지연 보장이 아니다.
- DARE는 기존 checkpoint weights와 공통 safety harness의 조합이다. 원 논문의 전체 evaluation protocol 재현으로 표시하지 않는다.
- cf_upper는 geometric visibility upper bound를 사용하며 cf_executed/interval/pairwise는 각 학습 방식의 frozen reward predictor를 사용한다. 새로운 online adaptation을 수행했다고 해석하지 않는다.
- Belief risk proxy는 collision probability가 아니다. Collision/failure counts는 별도로 보고한다.
- 서로 다른 rollout의 같은 step 번호는 같은 belief를 뜻하지 않는다. Logged controller changes와 전체 path equality만 구분해 보고한다.
- 단일 비교의 유의성이나 수치상 1위만으로 모든 baseline 우위, 신규성 또는 연구 목표 달성을 선언하지 않는다.

Config별 후보 수·horizon·adaptation 및 checkpoint 경로는 `assessment.json`에 보존합니다. 동일 candidate 수만으로 동일 compute budget을 주장하지 않습니다.
Controller가 기록한 숫자형 `cf_*`, `counterfactual_*`, `predictor_*` diagnostics는 원래 의미를 유지한 key별 집계로 저장합니다. 별도 명시 없이 선택 변화가 개선을 뜻한다고 해석하지 않습니다.

## 실행 edge의 gain prediction

| Algorithm | Prediction/실행 steps | Fallback 제외 | RMSE (m²) | MAE (m²) | Bias (m²) |
|---|---:|---:|---:|---:|---:|
| cf_upper | 1134/1134 | 0 | 106.363 | 59.347 | 59.347 |
| cf_executed | 1137/1137 | 0 | 20.056 | 11.595 | 1.977 |
| cf_interval | 1136/1136 | 0 | 17.623 | 10.472 | 0.174 |
| cf_pairwise | 1136/1136 | 0 | 17.826 | 10.436 | 0.527 |

각 policy가 실제로 실행한 edge의 observed gain과 비교한 on-policy error입니다. 서로 다른 policy가 방문한 belief가 다르므로 이 표는 동일 test bank의 predictor 정확도 순위가 아닙니다.
