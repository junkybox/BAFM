# Counterfactual bounds를 이용한 gain predictor 학습

작성일: 2026-12-14, Asia/Seoul. 이 문서는 [bounds 구현](COUNTERFACTUAL.md)의 다음 단계인 **작은 predictor integration study**를 설명한다. 기존 Flow Matching policy와 simulator의 실행 규칙은 변경하지 않는다. 새 predictor의 rollout 성능이나 특허 등록 가능성을 입증한 문서가 아니다.

## 무엇을 개선하려는가

기존 reward model은 선택된 행동에서만 실제 gain을 받는다. 실제 관측으로 다른 후보의 가시 영역 일부도 드러났는데 그 정보를 버리면, 미실행 후보에 대한 과대 예측이 오래 남을 수 있다. 이번 구현은 같은 관측으로 과거 후보의 gain interval을 좁히고, 이를 predictor의 추가 supervision으로 사용한다.

핵심은 미실행 후보에 임의의 정답을 붙이는 데 있지 않다. 결정 당시의 map과 후보를 고정한 다음, 나중에 관측한 cell만 추가하여 **어떤 gain 값이 불가능해졌는지** 학습한다. 확실하게 순서를 판별할 수 있는 후보 쌍에는 pairwise supervision도 적용한다. 미래 관측은 학습 label이며 predictor 입력은 아니다.

이번에는 **한 edge를 이동한 뒤 endpoint에서 한 번 scan했을 때 새로 관측되는 FREE area**를 예측한다. 기존 simulator의 실제 feedback과 같은 단위다. 긴 frontier sequence의 누적 return, 이동 도중의 연속 scan, 장애물에 대한 확률적 entropy를 예측하는 모델은 아니다.

```mermaid
flowchart LR
    B[결정 당시 partial map] --> C[관측 map에서 safe first-edge bank 구성]
    C --> X[고정 occupancy patch와 geometry feature]
    X --> P[Gain predictor]
    C --> L[결정 당시 gain bounds]
    O[실제로 실행한 edge의 다음 scan] --> E[Executed gain label]
    F[4회 이동 후 실제 partial map] --> I[과거 후보의 좁아진 interval]
    B --> I
    C --> I
    I --> Q[확실한 utility pair]
    E --> T[Feedback loss]
    I --> T
    Q --> T
    P --> T
    L --> P
    T --> U[Predictor parameter update]
    G[별도 evaluator의 ground truth] --> V[학습 완료 후 고정 checkpoint 평가]
    U --> V
```

## 입력과 label의 분리

Candidate bank는 historical partial map의 graph에서 얻는 서로 다른 first edge로 구성한다. 저장된 실행 target을 확인하기 **전에** bank를 만든다. 실행 edge가 이 bank에 없으면 해당 snapshot을 제외하고 이유를 기록하며, 나중에 실행 target을 끼워 넣지 않는다. 최대 16개 candidate를 padding하고 `valid` mask로 구분한다.

각 후보의 입력은 다음과 같다.

- 후보 endpoint 중심의 sensor-range crop. FREE, OCCUPIED, UNKNOWN의 3개 channel을 area pooling한 `3 × 33 × 33` patch다. Map 바깥은 OCCUPIED로 취급한다. 작은 patch는 prediction feature일 뿐 safety certificate가 아니다.
- Robot과 후보의 상대 위치·거리, 알려진 cost, 결정 당시 gain bounds, sensor range, cell size의 8개 scalar다. 모든 비교 모델이 같은 입력을 받는다.

`train_data.npz`에는 historical feature, 실행한 행동의 실제 next-scan gain, lag 4 posterior bounds, mask와 provenance만 들어간다. 선택하지 않은 행동의 실제 gain은 `oracle_eval.npz`에만 저장한다. Trainer는 학습·validation checkpoint 선택이 끝날 때까지 이 파일을 읽지 않는다.

Dataset 생성기의 evaluator는 별도 sidecar를 만들면서 oracle containment와 실행 gain 일치를 검사한다. 불일치하면 중단하며 oracle 값으로 feature나 label을 수정하지 않는다. 이 구현 검사는 학습 후 predictor 점수 평가와 구분한다.

Episode가 lag 4 이전에 끝나면 `feedback_valid=False`로 두고 posterior를 prior와 같게 유지한다. 이때도 이미 얻은 immediate executed gain은 유효하다. 종료된 sample에 짧은 lag의 feedback을 대신 넣지 않는다.

## 수학적 목적

Historical belief를 \(b_t\), 그때 고정한 후보 endpoint를 \(a_i\), 그 시점의 UNKNOWN cell 집합을 \(U_t\)라 하자. 예측할 값은 해당 후보에서 scan했을 때 \(U_t\) 중 새로 FREE로 보이는 면적 \(g_i\)다. 나중에 관측한 map \(b_{t+\ell}\)로 계산한 bounds는 다음 조건 아래 이를 포함한다.

\[
L_i^{(\ell)}\le g_i\le U_i^{(\ell)},\qquad
[L_i^{(\ell)},U_i^{(\ell)}]\subseteq[L_i^{(0)},U_i^{(0)}].
\]

조건은 정적인 binary map, 정확한 pose, 동일한 deterministic sensor ray, 고정 candidate다. 실제 구현의 ray geometry는 simulator sensor와 일치한다. 동적 장애물, SLAM pose 오차, 잘못 분류한 occupancy에서는 이 보장이 유지되지 않는다.

모델은 CNN과 scalar MLP로 다음 값을 출력한다.

\[
\hat g_\theta(b_t,a_i)=U_i^{(0)}\,\sigma(h_\theta(x_i)).
\]

따라서 모든 학습 방식에 동일한 prior upper bound가 적용된다. 여기서 prior lower bound는 historical UNKNOWN area에 대해 0이다. 이는 posterior의 확률분포나 uncertainty calibration을 뜻하지 않는다.

실제 실행한 후보 \(e\)의 관측 gain \(g_e\)에 대해 다음을 사용한다. \(s=100\,m^2\)는 고정 loss normalization이다.

\[
\mathcal L_{exec}=\operatorname{mean}_t[(\hat g_e-g_e)^2/s^2].
\]

미실행 후보 중 lag 4 feedback을 얻었고 interval이 좁아진 집합을 \(I_t\)라 하면:

\[
\mathcal L_{interval}=\operatorname{mean}_t\operatorname{mean}_{i\in I_t}
\frac{[L_i^{(4)}-\hat g_i]_+^2+[\hat g_i-U_i^{(4)}]_+^2}{s^2}.
\]

Interval 내부에는 penalty가 없다. 중간값을 정답으로 삼지 않으며, interval-censored likelihood로 해석하지도 않는다.

알려진 distance·time·risk·revisit cost를 \(c_i\), gain weight를 \(\lambda_g\)라 두면 utility interval은 \([\lambda_gL_i-c_i,\lambda_gU_i-c_i]\)다. Lower utility가 다른 후보의 upper utility보다 큰 쌍만 선택한다.

여기서 risk는 실제 collision probability가 아니라 observed-free clearance에서 계산한 `1 / (1 + clearance)` proxy다. 다른 cost도 고정 후보에 대해 historical belief에서 계산한 값이다.

\[
P_t=\{(i,j):\lambda_g L_i^{(4)}-c_i>
\lambda_g U_j^{(4)}-c_j+10^{-6}\}.
\]

`feedback_valid=False`인 censored snapshot은 \(P_t=\varnothing\)이다. Pairwise supervision에는 executed 후보가 포함된 쌍도 허용하며, 미실행 후보로 한정하는 mask는 interval component에만 적용한다.

\[
\mathcal L_{pair}=\operatorname{mean}_t\operatorname{mean}_{(i,j)\in P_t}
\operatorname{softplus}\left(-\frac{\hat u_i-\hat u_j}
{\max(\lambda_gs,10^{-6})}\right),\quad \hat u_i=\lambda_g\hat g_i-c_i.
\]

이번 pairwise variant는 **모든 posterior-certified pair**를 사용한다. 새 관측으로 처음 생긴 pair만 사용하는 것이 아니므로, cost 때문에 처음부터 판별 가능했던 쌍도 포함된다. Pairwise 성능 차이를 순수한 새 feedback의 효과로 단정할 수 없다. 각 component는 snapshot 안에서 먼저 평균하며 label 수가 많은 snapshot에 자동으로 더 큰 가중치를 주지 않는다. 해당 label이 없는 snapshot의 component는 0이다.

| 비교 모델 | 학습 loss |
|---|---|
| `executed` | \(\mathcal L_{exec}\) |
| `interval` | \(\mathcal L_{exec}+\mathcal L_{interval}\) |
| `pairwise` | \(\mathcal L_{exec}+\mathcal L_{interval}+0.1\mathcal L_{pair}\) |

세 모델의 architecture, initialization seed, candidate 입력, batch 순서와 optimizer step 수는 같다. 같은 epoch 수가 같은 연산 시간을 보장하지 않으므로 실제 training time도 따로 기록한다. 이 학습은 CbAS나 Flow Matching distribution update가 아니다. 이전에 구현한 생성 policy와 결합하기 전에, 관측에서 얻는 추가 supervision 자체가 유용한지를 검증하는 단계다.

## 이번 integration의 평가 범위

2026-12-03 개발 실험의 `rerank`, `bafm_execution` trajectory를 재사용한다. Map 0은 training, map 1은 validation, map 2는 test로 분리하고 rotation/reflection을 포함한 canonical layout hash가 다른지 검사한다. Source별 seed는 7, 11이다. 최대 12개의 저장 episode를 재사용할 뿐 새 episode를 수집하는 것은 아니다. 이 map들은 연구 중 이미 관찰한 개발 데이터이므로 새로운 최종 holdout으로 주장하지 않는다.

각 모델은 model seed 0, 1, 2로 200 epochs 학습한다. Best checkpoint는 **validation의 executed-action MSE**로만 선택한다. 모든 checkpoint를 고정한 뒤 별도 oracle sidecar를 읽어 test candidate gain RMSE·MAE, utility ordering, candidate-bank regret을 평가한다. Regret은 oracle utility가 가장 높은 bank 후보와 모델이 선택한 후보의 utility 차이다. 전체 frontier 공간의 regret이나 exploration distance가 아니다.

동일 map의 연속 snapshot과 두 source trajectory는 독립 sample이 아니다. 결과는 episode별로 함께 보고하며 model seed 변동을 map 일반화의 confidence interval로 제시하지 않는다. 낮은 regret이라도 실제 receding-horizon rollout에서 더 짧은 이동 거리를 보장하지 않는다.

Production training의 **별도 수집한 training 5,000 episodes 이상·200 epochs** 조건은 그대로 유지한다. 이 작은 study를 production training으로 세지 않는다. 다음 단계는 개발 validation에서 정한 variant를 safe candidate selector에 연결한 뒤, 독립 layout에서 동일 후보·동일 budget의 실제 rollout을 비교하는 것이다.

## 기여와 남은 위험

단순 reranking은 기존 predictor가 계산한 점수로 현재 후보를 고른다. 이번 구현은 **하나의 실제 관측이 선택하지 않은 과거 후보의 supervision도 바꾸도록** 한다. 따라서 비교 대상은 같은 predictor에 executed feedback만 제공했을 때다. Gain RMSE와 candidate regret이 모두 개선되지 않는다면 추가 feedback의 실용적 이점이 확인되지 않은 것으로 보고한다. Test 결과에 맞춰 loss weight를 다시 고르는 절차는 이번 study에 포함하지 않는다.

다만 이는 최종 BAFM의 생성 분포 적응까지 완성한 결과가 아니다. Predictor를 사용한 rollout, 선택하지 않은 영역의 관측을 유도하는 probe action, Flow Matching policy update는 후속 검증이 필요하다. Geometry bounds·partial monitoring·pairwise learning 각각의 일반적 개념 자체를 새로운 발명으로 주장하지 않는다. [선행기술과 기존 방법의 한계 검토](../runs/bafm/exports/2026-12-14/research_redesign_01/README.md)를 함께 읽어야 한다.

주요 실패 가능성은 넓은 interval이 주는 약한 supervision, 실행 trajectory의 선택 편향, 같은 map에 대한 과적합, sensor/SLAM 오차에 따른 잘못된 bounds, immediate gain 최적화로 인한 장기 탐사 악화다. Candidate bank 밖의 행동에는 이번 regret 결과를 적용할 수 없다. 학습이 성공해도 navigation safety는 기존 safe route 검증과 fallback에 계속 맡겨야 한다.

## 실행 방법과 파일

아래 명령은 새 output 이름을 사용한다. 이미 존재하는 결과는 덮어쓰지 않는다.

```bash
cd /home3/mjk/BAFM
PY=/home3/mjk/anaconda3/envs/env_dare/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -m bafm.counterfactual_dataset \
  --sources runs/bafm/evaluation/2026-12-03/execution_control_01/rerank \
            runs/bafm/evaluation/2026-12-03/execution_control_01/bafm_execution \
  --maps 0 1 2 --seeds 7 11 --stride 1 --lag 4 --candidates 16 \
  --output runs/bafm/validation/2026-12-14/counterfactual_learning_02/dataset

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 $PY -m bafm.counterfactual_train \
  --dataset runs/bafm/validation/2026-12-14/counterfactual_learning_02/dataset \
  --config bafm/configs/predictor/integration.json \
  --devices cuda:0 cuda:1 --integration \
  --output runs/bafm/training/2026-12-14/counterfactual_predictor_integration_02

$PY -m unittest discover -s tests/bafm -p 'test_counterfactual*.py' -v
```

| 파일 | 책임 |
|---|---|
| `counterfactual_predictor.py` | Historical map feature, CNN, 세 feedback loss |
| `counterfactual_dataset.py` | 원본 trajectory 일치 검증, 고정 edge bank, label·oracle 분리, GIF |
| `counterfactual_train.py` | Layout split, 두 GPU 학습, checkpoint 선택, 학습 후 평가·figure |
| `configs/predictor/integration.json` | 작은 integration의 사전 고정 조건 |
| `tests/bafm/test_counterfactual_*.py` | Geometry, replay, 학습·mask·split·leakage 검증 |

실행 결과는 [2026-12-14 integration 보고서](../runs/bafm/validation/2026-12-14/counterfactual_learning_01/README.md)에 기록한다. GIF는 같은 기존 trajectory의 관측 feedback 예시이며 새 predictor가 제어한 탐사 영상이 아니다.
