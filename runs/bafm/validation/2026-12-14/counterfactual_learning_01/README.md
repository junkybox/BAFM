# Counterfactual feedback predictor integration

2026-12-14, Asia/Seoul. 실제 replay 데이터로 `executed / interval / pairwise` predictor를 두 GPU에서 각각 **3 model seeds × 200 epochs** 학습하고 평가했다. **새 exploration policy rollout이나 production training은 아니다.**

추가 feedback의 학습 연결은 작동했지만 개선 폭은 작다. Interval 방식의 평균 gain RMSE 감소는 **1.49%**, candidate regret 감소는 **2.35%**다. 선택 개선은 세 model seeds 중 하나에서만 관측됐으며, pairwise 추가의 이점은 확인되지 않았다. 따라서 현재 결과를 BAFM의 우위나 강한 일반화 증거로 제시하지 않는다.

## 측정 결과

Test는 기존에 관찰한 development map 2의 저장 trajectory다. 아래는 model seeds의 산술평균이며 환경 일반화 confidence interval이 아니다. RMSE·regret는 낮을수록, pair accuracy는 높을수록 좋다.

| 모델 | Gain RMSE (m²) | Executed RMSE (m²) | Utility pair accuracy | Candidate regret | 평균 학습 시간 (s) |
|---|---:|---:|---:|---:|---:|
| geometry_upper | 141.543 | 111.968 | 77.66% | 0.1795 | — |
| untrained | 53.225 | 43.488 | 83.35% | 0.1436 | — |
| executed | 36.604 | 32.887 | 85.02% | 0.1273 | 24.66 |
| interval | 36.057 | 32.706 | 85.16% | 0.1243 | 25.78 |
| pairwise | 36.088 | 32.718 | 85.15% | 0.1246 | 27.69 |

![Predictor 비교](../../../training/2026-12-14/counterfactual_predictor_integration_01/predictor_comparison.png)

![학습 곡선](../../../training/2026-12-14/counterfactual_predictor_integration_01/learning_curves.png)

Geometry upper는 결정 당시 optimistic upper gain을 그대로 쓰는 대조군이다. Untrained는 같은 초기 모델이다. Candidate regret는 고정 bank에서 oracle best utility와 모델이 선택한 후보의 oracle utility 차이다. **95% coverage 이동 거리의 개선율로 해석하지 않는다.**

## 개선이 제한적인 이유와 확인된 범위

Interval은 세 seed 모두 gain RMSE를 조금 낮췄지만, 실제 후보 선택 변화는 model seed 1에만 나타났다. Pairwise는 interval보다 평균 RMSE와 regret가 조금 나빴다. 추가 supervision의 수가 많다는 사실만으로 더 좋은 선택이나 강한 연구 기여가 보장되지 않는다.

| Model seed | 방식 | 다른 후보를 선택한 snapshot | Regret 개선 | Regret 악화 |
|---:|---|---:|---:|---:|
| 0 | interval | 0/385 | 0 | 0 |
| 0 | pairwise | 0/385 | 0 | 0 |
| 1 | interval | 15/385 | 14 | 1 |
| 1 | pairwise | 13/385 | 12 | 1 |
| 2 | interval | 0/385 | 0 | 0 |
| 2 | pairwise | 0/385 | 0 | 0 |

모든 9개 모델에서 best checkpoint는 seed 순서에 따라 epoch **1, 4, 1**이었다. 200 epochs를 모두 실행했지만 best와 last를 구분하여 보존했다. Training loss가 감소하는 동안 validation MSE는 약 1,229–1,300에서 마지막 epoch의 약 2,489–3,001로 증가했다. 이는 한 training layout에 대한 과적합과 환경 간 차이가 큰 징후다. 원인을 분리한 실험은 아직 수행하지 않았다.

Interval과 pairwise의 모델당 평균 학습 시간은 executed-only 대비 각각 약 4.5%, 12.3% 길었다. 같은 1,200 optimizer steps와 candidate slots를 사용한 이번 실행의 wall time이며 별도의 격리된 연산 성능 benchmark는 아니다. Dataset replay는 약 1,047초, 두 GPU의 전체 학습·평가는 약 170초였다. Replay 시간에는 graph·sensor·oracle 검사·GIF 생성이 포함되어 robot의 planning latency로 사용할 수 없다.

다음 단계의 우선순위는 **서로 다른 training layout의 확대와 validation 일반화 확보**다. 같은 map의 epochs를 늘리거나 지금 바로 probe/adaptation을 추가하는 근거는 부족하다. Production으로 확대할 때는 별도 수집한 training 5,000 episodes 이상·200 epochs를 유지하고, 현재 test map으로 hyperparameter를 조정하지 않는 새 protocol이 필요하다.

## 데이터와 학습 조건

기존 두 source의 12 episodes, 1,024 steps를 replay하고 1,024 snapshots를 저장했다. Bank에 실행 target이 없어 제외한 snapshot은 0개다. 고유 trajectory hash는 11개이며 source·seed 수를 모두 독립 환경 표본으로 세지 않는다.

| Split | Map | Source episodes | Snapshots | Executed labels | 추가 interval labels | Certified ordered pairs |
|---|---|---:|---:|---:|---:|---:|
| train | [0] | 4 | 333 | 333 | 1310 | 5929 |
| validation | [1] | 4 | 306 | 306 | 1572 | 8147 |
| test | [2] | 4 | 385 | 385 | 1655 | 8250 |

위 label 수는 dataset을 한 번 보았을 때의 수다. Epoch 반복을 새로운 관측으로 세지 않는다. Map 0/1/2는 rotation/reflection을 포함한 canonical layout hash가 다르지만 이미 연구 중 본 development map이다.

모든 arm은 같은 historical inputs·initial weights·batch 순서·optimizer steps를 사용했다. Checkpoint는 validation의 **실제 executed gain MSE**로만 선택했다. 모든 job 완료 후 별도 oracle sidecar로 평가했다. 동일 step 수가 동일 wall time을 뜻하지 않아 학습 시간을 따로 기록했다.

## 검증과 보존

- CPU 및 실제 `cuda:0`를 포함한 전체 **119 tests PASS**, skip 0. [전체 로그](tests_full_cuda.log)
- 두 GPU synthetic CLI smoke: 6 jobs 완료, checkpoint·JSON/CSV·한국어 PNG 생성 검증. [로그](synthetic_cuda_smoke.log)
- 실제 trajectory의 location·coverage·observed gain·distance가 모두 원본과 일치했다. Bounds containment를 검사했으며 oracle로 label을 수정하지 않았다.
- 독립 재검산: 모든 aggregate·episode metric 일치, 9개 best checkpoint의 test·validation CPU forward 재검증, initialization·batch schedule 재생성 일치. 9개 모델 모두 실제 parameter 변경을 확인했다. CPU/GPU prediction 최대 차이는 약 0.000046 m²였다.
- 기존 baseline 관련 19개 파일의 SHA-256이 동일하다. 기존 policy와 production checkpoint를 교체하지 않았다.
- 5,000개의 별도 training episodes가 필요한 production 학습 조건은 유지한다. 이번 재사용 dataset은 그 조건을 충족하지 않는다.

## 파일과 재현

- [방법·수식·실행 명령](../../../../../bafm/COUNTERFACTUAL_LEARNING.md)
- [사전 protocol](protocol.json) · [Dataset manifest](dataset/manifest.json) · [환경](environment.json)
- [학습 결과·체크포인트](../../../training/2026-12-14/counterfactual_predictor_integration_01) · [상세 평가 JSON](../../../training/2026-12-14/counterfactual_predictor_integration_01/evaluation.json) · [학습 protocol](../../../training/2026-12-14/counterfactual_predictor_integration_01/protocol.json)
- [요약 CSV](summary.csv) · [재검산 JSON](analysis.json) · [재검산 script](summarize.py)
- [후보 선택 변화](selection_changes.json) · [독립 재검산](independent_audit.json)
- [실행 source snapshot](source_snapshot.zip) · [78개 source 파일 hashes](source_snapshot_sha256.json)
- [12개 개별 GIF](dataset/gifs/) · [같은 map·seed의 6개 통합 GIF](../../../visualizations/2026-12-14/counterfactual_learning_01/comparisons/README.md)

GIF는 저장된 기존 trajectory에서 실제 관측이 historical 후보의 bounds를 어떻게 바꾸는지 보여 준다. 새 predictor가 robot을 제어한 영상은 아니다.

## 변경한 파일

- 추가: `bafm/counterfactual_predictor.py`, `bafm/counterfactual_dataset.py`, `bafm/counterfactual_train.py`.
- 추가: `bafm/configs/predictor/integration.json`, `bafm/COUNTERFACTUAL_LEARNING.md`.
- 추가 tests: `tests/bafm/test_counterfactual_predictor.py`, `test_counterfactual_dataset.py`, `test_counterfactual_train.py`.
- 수정: `run.py`의 두 command 등록, 프로젝트 `README.md`, `runs/README.md`, `runs/bafm/visualizations/README.md`의 문서·결과 링크.
- 생성한 결과 파일은 [implementation manifest](implementation_manifest.json)에 별도로 나열한다. 기존 baseline·checkpoint·과거 실험은 보존했다.

## 남은 범위

Predictor를 safe candidate selector에 연결한 rollout, 독립 layout 평가, 더 큰 별도 학습 dataset, noisy sensor·SLAM에 대한 bounds 검증은 아직 수행하지 않았다. 이 결과만으로 BAFM의 최고 성능이나 특허 진보성이 입증됐다고 주장할 수 없다.
