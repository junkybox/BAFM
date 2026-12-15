# Closed-loop 95% coverage 비교

원본 sweep: `/home3/mjk/BAFM/runs/bafm/validation/2026-12-15/selective_01/dev`

6 maps × 2 seeds × 7 configs의 명시한 design을 검증했습니다. 모든 raw summary와 trace의 hash는 `assessment.json`에 기록했습니다.

| Algorithm | 성공/전체 | Distance95 (m) | Time95 (s) | 전체 distance (m) | Efficiency (m²/m) | Collisions | Planning failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| static | 12/12 | 475.556 | 486.416 | 475.556 | 7.494 | 0 | 0 |
| selective | 12/12 | 489.349 | 501.876 | 489.349 | 7.318 | 0 | 0 |
| transit | 12/12 | 476.747 | 485.328 | 476.747 | 7.497 | 0 | 0 |
| local_gain | 12/12 | 482.967 | 496.421 | 482.967 | 7.412 | 0 | 0 |
| defer | 12/12 | 485.720 | 495.433 | 485.720 | 7.430 | 0 | 0 |
| defer_upper | 12/12 | 477.422 | 486.341 | 477.422 | 7.514 | 0 | 0 |
| defer_bounded | 12/12 | 460.197 | 469.391 | 460.197 | 7.768 | 0 | 0 |

Distance95와 Time95 평균은 성공 episode만 사용합니다. 전체 distance는 실패를 포함하므로 단독으로 순위를 정하지 않습니다.

![95% coverage 비교](comparison95.png)

| Algorithm | Inference (ms/decision) | Planning (s/episode) | Adaptation (s/episode) | Fallbacks |
|---|---:|---:|---:|---:|
| static | 14.143 | 10.715 | 0.144 | 0 |
| selective | 59.682 | 12.526 | 0.000 | 0 |
| transit | 7.623 | 8.581 | 0.000 | 0 |
| local_gain | 51.908 | 13.454 | 0.000 | 0 |
| defer | 11.984 | 9.714 | 0.000 | 0 |
| defer_upper | 6.246 | 8.919 | 0.000 | 0 |
| defer_bounded | 10.216 | 9.194 | 0.000 | 0 |

## defer_bounded의 paired 비교

| Reference | 공동 성공/전체 pairs | 거리 감소 평균 (%) | 95% map CI (%) | 성공률 차이 | 동일 실행 path |
|---|---:|---:|---|---:|---:|
| static | 12/12 | 3.013 | -0.043 ~ 4.963 | 0.000 | 0 |
| selective | 12/12 | 5.513 | -0.806 ~ 11.566 | 0.000 | 0 |
| transit | 12/12 | 2.488 | -6.900 ~ 10.569 | 0.000 | 0 |
| local_gain | 12/12 | 4.300 | 0.183 ~ 7.863 | 0.000 | 0 |
| defer | 12/12 | 4.166 | -1.835 ~ 11.259 | 0.000 | 3 |
| defer_upper | 12/12 | 2.939 | -0.652 ~ 9.471 | 0.000 | 8 |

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
