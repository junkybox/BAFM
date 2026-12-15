# 다양한 layout의 Counterfactual predictor 학습

2026-12-14, Asia/Seoul. [작은 predictor integration](COUNTERFACTUAL_LEARNING.md)의 다음 단계다. 동일한 CNN과 loss를 유지하면서 training 환경과 관측 데이터를 확대한다. 이 문서는 실험 protocol과 운영 방법을 설명하며, 완료되지 않은 학습 결과를 주장하지 않는다.

## 과적합 진단과 이번에 바꾸는 조건

이전 integration은 training layout 1개, 333개 snapshots를 사용했다. 9개 모델 모두 validation best가 epoch 1 또는 4였고, training loss가 내려가는 동안 validation MSE는 상승했다. 환경 다양성 부족이 유력한 원인이지만, 이 관찰만으로 원인을 확정할 수는 없다. Feature의 정보 손실, source policy의 선택 편향, 모델 용량과 optimizer 설정도 영향을 줄 수 있다.

이번에는 model architecture, initialization seeds, learning rate, loss weights를 고정한다. 바뀌는 것은 학습 데이터와 환경의 범위다. **데이터 양과 다양성이 함께 증가하므로 둘의 효과를 완전히 분리한 ablation은 아니다.** 이전의 한 test map과 이번 20개 map에서 얻은 절대 RMSE를 직접 비교해 개선율을 계산하지 않는다. 이번 데이터 안에서 executed-only·interval·pairwise를 비교한다.

## 데이터 출처와 분할

| Partition | Source episodes | Canonical layouts | 데이터 출처 |
|---|---:|---:|---|
| Training | 5,000 | 905 | 2026-10-22에 별도로 수집하고 보존한 원본 trace |
| Validation | 500 | 100 | 같은 실험의 별도 validation trace |
| Test | 20 | 20 | 사전에 선정한 map에서 새 classical rollout |

원본 5,500 episodes에는 총 609,245개 이동이 있다. 이 기록의 config·summary·trace·GIF·기존 replay audit·final image를 검증하고 활용한다. **새로 5,000 episodes를 수집했다는 뜻은 아니다.** Epoch 반복이나 파생 label 수를 새로운 episode 수로 세지 않는다.

Canonical layout은 simulator occupancy를 border crop한 뒤 rotation/reflection을 고려한 hash로 구분한다. Train/validation은 기존 production split을 유지한다. Test는 이전 비교에서 사용한 indices 0–9를 제외하고, 기존 exact/near-match audit를 통과한 후보에서 seed `20261214`로 20개를 고정했다. Exact hash의 불일치가 생성 계열·실제 공간의 완전한 독립성까지 증명하지는 않는다.

Source map/seed identity는 5,500개 모두 다르다. 다만 같은 layout과 같은 cell trajectory로 중복되는 기록은 training 62개, validation 4개다. 별도로 실행한 episode 수와 통계적으로 독립인 환경 수를 구분하여 보고한다.

Test source는 frozen classical controller를 사용한다. 이 simulator의 test start는 고정이므로 동일 map에서 seed만 늘린 반복을 독립적인 환경으로 세지 않는다. Test map마다 한 source episode를 수집한다. 이는 **새 predictor가 제어한 exploration rollout이 아니다.**

- [고정한 episode plan](../runs/bafm/validation/2026-12-14/counterfactual_diversity_01/plan.json)
- [원본과 map 감사](../runs/bafm/validation/2026-12-14/counterfactual_diversity_01/README_plan.md)

## 관측에서 학습 데이터를 만드는 과정

각 원본 trace를 실제 sensor로 replay하며 모든 step의 위치·coverage·이동 거리·관측 gain을 검증한다. Feature와 bounds를 저장할 시점은 trace의 양 끝을 포함해 균등한 최대 8개 decision indices다. 첫 8개 decision만 고르는 방식이 아니다. 이 offline sampling은 episode 길이에 의존하지만 gain 값이나 oracle 결과를 사용하지 않는다.

각 snapshot에서 historical partial map으로 최대 16개의 서로 다른 safe first-edge candidates를 만든다. 실행 target을 확인하기 전에 bank를 고정한다. 실제 선택된 edge가 bank에 없으면 제외 사실을 기록하며 후보를 사후 추가하지 않는다. Episode에 유효 snapshot이 하나도 없으면 완료 episode로 세지 않고 오류를 보고한다.

Lag 4의 실제 observation으로 interval을 좁힌다. 종료 때문에 lag 4를 확보하지 못한 경우 posterior를 prior와 같게 두고 censoring mask를 저장한다. Immediate executed gain은 계속 유효하다. CNN의 입력은 historical map에서 추출한 patch와 scalar뿐이며 posterior는 label이다.

Training/validation에는 **oracle gain을 계산하거나 저장하지 않는다.** Test에만 분리된 oracle sidecar를 만든다. 모든 모델의 checkpoint 선택이 끝난 후 evaluator가 이를 읽는다. Test sidecar 생성 시의 bounds 검사와 학습 후 성능 평가를 구분한다.

Smoke test는 이미 사용한 development maps 0/1을 사용한다. Production test map 20개를 디버깅용으로 먼저 사용하지 않는다.

## 학습과 메모리 사용

세 방식은 `executed`, `interval`, `pairwise`이며 [동일한 수식](COUNTERFACTUAL_LEARNING.md)을 사용한다. 각 방식에 model seeds 0, 1, 2를 적용하고 **각 모델을 200 epochs** 학습한다. 이전 integration checkpoint에서 이어 학습하지 않고 같은 seed마다 같은 초기 parameter를 만든다. Validation의 실제 executed gain MSE만으로 best checkpoint를 고른다.

Dataset은 episode별 NPZ shard로 저장한다. Reader는 제한된 shard cache와 episode block shuffle을 사용한다. 한 epoch에서 block 순서와 내부 snapshot 순서를 seed로 정하고, 세 방식에 동일한 batch schedule을 제공한다. 수만 개 occupancy patches를 GPU worker마다 한꺼번에 메모리에 풀어 놓지 않는다.

두 GPU에 9개 `(model seed, 방식)` job을 나눠 배정한다. 같은 epoch/step 수가 같은 wall time을 보장하지 않으므로 실제 시간도 기록한다. 학습 중 source parameter의 변경, shard 손상, layout 경계 침범, 잘못된 censoring은 오류로 처리한다.

## 실행과 재시작

현재 시작한 `_01` 실험은 별도 runtime에 고정한 source를 사용한다. 현재 작업을 재개할 때는 [실험 README의 launcher 명령](../runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01/README.md)을 사용한다. 아래 명령은 작업용 repository에서 새 실험을 생성하는 예시다.

새 output 이름으로 실행한다. 아래 `_02`는 재현용 예시다. 이미 존재하는 결과를 덮어쓰지 않는다.

```bash
cd /home3/mjk/BAFM
PY=/home3/mjk/anaconda3/envs/env_dare/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -m bafm.counterfactual_large \
  --plan runs/bafm/validation/2026-12-14/counterfactual_diversity_01/plan.json \
  --config bafm/configs/predictor/diversity.json \
  --workers 8 --devices cuda:0 cuda:1 \
  --output runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_02
```

같은 명령에 `--resume`을 추가하면 완료한 episode의 hash를 확인하여 재사용하고, 학습은 마지막 완료 epoch에서 이어간다. 같은 output에서 plan·data·model objective를 바꾸어 이어 학습하는 것은 허용하지 않는다. GPU를 변경해야 할 경우 `--devices cuda:1`처럼 runtime 장치만 바꿀 수 있다.

처음에는 CPU worker가 sensor·graph를 replay하므로 GPU가 조용할 수 있다. Dataset이 모두 완성되면 같은 pipeline이 GPU 학습을 자동 시작한다. `status.json`의 단계와 completed episodes, `training/`의 job별 진행 기록을 확인한다. Dataset 준비 시간과 GPU 학습 시간을 구분한다.

```text
counterfactual_diversity_5000_200_01/
  status.json                 전체 pipeline 진행 단계
  recipe.json                 고정한 collection recipe
  training_request.json       실행 전 고정한 학습 config/source
  dataset/
    manifest.json             완료한 shard·layout·episode 목록
    episodes/<episode_id>/    학습 shard·summary·완료 hash
    sources/<episode_id>/     새 test의 원본 trace와 replay 결과
  gifs/                       모든 source episode GIF를 함께 저장
  training/                   checkpoint·history·평가·그림
  training.log                학습 로그
  _work/                      중단된 attempt를 보존하는 위치
```

기존 training/validation GIF는 원본과 독립된 copy로 보존한다. 새로운 test episode도 GIF를 저장한다. 이 영상은 source controller의 관측 trajectory다. Predictor 간 차이는 학습 곡선과 동일 test candidate의 예측·선택 지표로 비교한다. 실제 predictor policy의 비교 GIF를 주장하지 않는다.

## 결과 판정과 남은 범위

필수 결과는 executed-only 대비 gain RMSE·MAE, utility pair ordering, candidate-bank regret, layout별 결과, 모델 seed 변동, training/validation 곡선과 비용이다. Interval이나 pairwise가 baseline을 이기지 못하면 그대로 보고한다. 많은 환경에서도 validation 악화가 계속되면 feature representation과 regularization을 별도 development 실험에서 검토해야 한다.

새 predictor의 navigation 연결, Flow Matching distribution adaptation, probe action, 실제 distance95 개선, SLAM·sensor noise에 대한 검증은 이번 offline predictor 학습으로 대체되지 않는다. 현재의 확대 실험만으로 특허 진보성이나 BAFM의 최고 성능을 확정할 수 없다.
