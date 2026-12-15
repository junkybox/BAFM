# Counterfactual predictor 평가

기존에 실제 수집한 training/validation episodes를 replay하여 새로운 interval labels를 구성했습니다. 새로 5,000 episodes를 수집한 결과가 아닙니다.
Test는 사전에 분리한 layout에서 수행합니다. 이 보고서의 fixed-bank gain/utility 결과는 실제 탐사 coverage 또는 이동 거리 개선의 증거가 아닙니다.

| Partition | Episodes | Snapshots | Canonical layouts |
|---|---:|---:|---:|
| train | 5000 | 40000 | 905 |
| validation | 500 | 4000 | 100 |
| test | 20 | 160 | 20 |

각 대조군은 200 epochs, model seeds [0, 1, 2]로 학습했습니다. 동일 seed의 초기 weights와 실제 batch 순서 및 optimizer steps가 일치하는지 검증했습니다.
Checkpoint는 validation의 실제 실행 gain MSE로만 선택했습니다. Test oracle은 모든 학습이 끝난 후 별도 파일에서 읽었습니다.

| Mode | Gain RMSE (m²) | Utility pair accuracy | Utility regret |
|---|---:|---:|---:|
| geometry_upper | 131.027272 | 0.806779 | 0.148998 |
| untrained | 49.275497 | 0.853810 | 0.107833 |
| executed | 27.573849 | 0.862702 | 0.089553 |
| interval | 18.937930 | 0.890928 | 0.049889 |
| pairwise | 19.412548 | 0.896231 | 0.048382 |

표의 model-seed 평균은 독립 환경 표본 수를 늘리지 않습니다. Per-layout 및 per-episode 값은 evaluation.json, snapshot 값은 evaluation_snapshots.csv에 저장했습니다.
Utility regret 차이는 각 layout 안에서 model seeds를 먼저 평균한 뒤, layout 단위 paired bootstrap 2,000회(seed=20261214)로 95% CI를 산출합니다. Test layout이 2개 미만이면 CI를 산출하지 않습니다. 음의 차이는 앞에 적은 방법이 유리함을 뜻합니다.
선택된 snapshots와 counterfactual labels는 서로 상관되어 있으며, 실제 GPU/loader 시간은 training_metrics.json에 기록했습니다. Equal epochs만으로 동일 wall-clock cost를 주장하지 않습니다.
