# Closed-loop 95% coverage 비교

원본 sweep: `/home3/mjk/BAFM/runs/bafm/evaluation/2026-12-15/selective_confirm_01`

16 maps × 2 seeds × 5 configs의 명시한 design을 검증했습니다. 모든 raw summary와 trace의 hash는 `assessment.json`에 기록했습니다.

| Algorithm | 성공/전체 | Distance95 (m) | Time95 (s) | 전체 distance (m) | Efficiency (m²/m) | Collisions | Planning failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| static | 32/32 | 482.938 | 495.147 | 482.938 | 7.900 | 0 | 0 |
| rerank | 32/32 | 482.878 | 493.079 | 482.878 | 7.899 | 0 | 0 |
| bafm | 32/32 | 482.628 | 492.403 | 482.628 | 7.901 | 0 | 0 |
| defer_bounded | 32/32 | 472.980 | 482.249 | 472.980 | 8.032 | 0 | 0 |
| defer_geo | 32/32 | 473.171 | 482.133 | 473.171 | 8.028 | 0 | 0 |

Distance95와 Time95 평균은 성공 episode만 사용합니다. 전체 distance는 실패를 포함하므로 단독으로 순위를 정하지 않습니다.

![95% coverage 비교](comparison95.png)

| Algorithm | Inference (ms/decision) | Planning (s/episode) | Adaptation (s/episode) | Fallbacks |
|---|---:|---:|---:|---:|
| static | 7.837 | 12.144 | 0.065 | 0 |
| rerank | 5.956 | 10.188 | 0.013 | 0 |
| bafm | 5.903 | 9.358 | 0.417 | 0 |
| defer_bounded | 7.312 | 9.269 | 0.000 | 0 |
| defer_geo | 6.099 | 8.962 | 0.000 | 0 |

## defer_geo의 paired 비교

| Reference | 공동 성공/전체 pairs | 거리 감소 평균 (%) | 95% map CI (%) | 성공률 차이 | 동일 실행 path |
|---|---:|---:|---|---:|---:|
| static | 32/32 | 1.660 | -1.119 ~ 4.296 | 0.000 | 8 |
| rerank | 32/32 | 1.673 | -1.055 ~ 4.215 | 0.000 | 3 |
| bafm | 32/32 | 1.632 | -1.095 ~ 4.171 | 0.000 | 3 |
| defer_bounded | 32/32 | -0.044 | -0.132 ~ 0.000 | 0.000 | 30 |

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
