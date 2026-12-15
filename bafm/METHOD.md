# 현재 구현과 수학적 범위

2026-12-08 소스 정리 후 유지하는 방법 설명이다. 구현과 측정값을 변경하는 작업은 하지 않았다. 최신 시험은 2026-12-03의 `execution_control_01`이며, 기존 `bafm.json`과 새 `bafm_execution.json`은 서로 다른 adaptation 방식을 사용한다.

## 공통 belief state와 실행

관측된 partial occupancy map, 현재 위치, waypoint graph, 방문한 edge에서 frontier viewpoint를 구성한다. 특징은 상대 좌표, 다음 edge에서의 unknown-area proxy, route distance, clearance risk, revisit cost, frontier utility, 첫 edge 거리이다. 모든 목표는 관측된 free space에서 로봇과 연결되어야 한다. 지도 갱신 때 indices를 새로 만들고, 한 번에 검사된 graph edge 하나만 실행한다.

실제 coverage gain은 실행 전후 관측한 free cell 수의 차이이다. 거리와 시간은 실행 edge 및 일정한 이동속도로 계산한다. risk는 belief의 clearance proxy이고 실제 충돌 확률 label이 아니다. Ground-truth map은 sensor simulation과 실행 후 evaluator에만 사용한다. 실행하지 않은 suffix에 관측 reward를 부여하지 않는다.

## Prefix-reveal Discrete Flow Matching

길이 L의 frontier sequence π에 대해 K_t ~ Binomial(L,t)로 두고 X_t를 π의 길이 K_t prefix와 남은 MASK들로 정의한다. 상태 k에서 다음 token을 공개하는 CTMC rate는 다음과 같다.

```text
Q_t(prefix_k → prefix_k + π_(k+1) | π,b) = (L-k)/(1-t)
Q_theta,t(prefix_k → prefix_k + j | b) = (L-k)/(1-t) p_theta(j|prefix_k,b)
```

corruption은 prefix 길이에만 의존하므로 다음 token의 posterior는 시간에 의존하지 않는다. jump time을 적분하면 정확한 endpoint distribution은 autoregressive product가 된다.

```text
p_theta(π|b) = product_(k=0..L-1) p_theta(π_(k+1)|π_1:k,b)
L_flow = E_π integral_0^1 sum_(k<L) P(K_t=k)(L-k)/(1-t)
                        [-log p_theta(π_(k+1)|π_1:k,b)] dt
       = E_π[-log p_theta(π|b)]
```

각 시간 계수의 적분은 1이다. 실제 training은 이를 L로 나눈 per-token cross entropy를 사용한다. Categorical index에 Gaussian loss를 적용하지 않는다. Endpoint에서는 autoregressive pointer model과 같으므로 Flow Matching이라는 해석만으로 성능 우위를 주장하지 않는다. `flow.py`가 이 모델이며 `train.py`는 layout 단위 train/validation 분리를 적용한다.

## 최신 execution-control 경로

`bafm_execution.json`은 Flow checkpoint를 고정하고 관측 feedback으로 reward model을 적합한다. 모든 frontier의 전체 route validation과 fallback을 먼저 계산하여 같은 최종 command로 이어지는 목표를 action class로 묶는다. 첫 frontier 확률을 이 실제 실행 사상에 따라 합산하고 reference의 support를 넓힌다.

```text
p_exec(a|b) = sum_(f:T_b(f)=a) p_base(f|b)
q0(a|b) = (1-epsilon) p_exec(a|b) + epsilon/K
```

고정된 N개 candidate를 class에 배정하고, 유효한 frontier 집합에서 첫 목표를 강제하여 suffix를 생성한다. 각 class에서 `sequence_mean - immediate_mean`을 평균하고 clipping한 후 tail weight를 곱한다. 후보가 없는 class의 tail은 0이다. 이 tail proxy와 immediate reward prediction으로 event probability를 계산한다.

```text
mu(a) = immediate_mean(a) + tail(a)
s(a) = 0.5 erfc((tau-mu(a)) / (max(immediate_std(a),0.1) sqrt(2)))
s_eff(a) = max(s(a),1e-12)
q_eta(a|b,Z,D) ∝ q0(a|b) s_eff(a|b,Z,D)^eta
KL(q_eta || q0) <= delta
```

τ는 현재 class utility의 quantile이다. KL 한도를 넘으면 eta를 binary search로 줄인다. 고정된 belief·plan bank·prediction에서 이는 다음 constrained objective의 수치해이다.

```text
maximize_q eta_max * sum_a q(a) log s_eff(a) - KL(q || q0)
subject to sum_a q(a)=1, q(a)>=0, KL(q || q0)<=delta
```

최종 q에서 class를 한 번 sampling한 뒤 해당 class 안에서만 suffix를 선택한다. 실행 직전 snapshot digest와 command를 확인하며 입력이 바뀌면 결정을 중단한다. 기록된 propensity와 실제 command의 분포를 일치시키기 위한 구조이다. Atomic ROS map lock이나 실제 로봇 안전 인증은 구현하지 않았다.

이 KL bound는 **sampled plan bank에 조건부이며 broadened q0를 기준**으로 한다. original checkpoint에 대한 같은 상한이 아니다. reward model이 ready가 아니거나 `execution_frozen`이면 q=q0이다. `bafm_execution_immediate`는 tail weight가 0이고, `bafm_execution_unbounded`는 KL backoff를 끈 ablation이다. 후자는 최종 24-episode 성능 비교에 포함되지 않았다.

## 기존 baseline 경로

`classical`은 가장 가까운 feasible frontier를 선택한다. `static`은 같은 수의 후보를 생성하고 첫 후보를 선택한다. `rerank`는 generator를 고정한 채 feedback으로 갱신한 reward model로 후보를 평가한다.

기존 `bafm`은 현재 belief에서 frozen base가 생성한 후보에 event weight를 주어 network를 주기적으로 갱신한다. proposal이 base와 같으므로 importance ratio는 1이며, 실제 목적은 다음 weighted conditional projection이다.

```text
J_hat(theta;b) = -sum_i w_i log p_theta(π_i|b)
                -alpha mean_i log p_theta(π_i|b),  π_i ~ p_base
```

가중치에는 clipping과 ESS 검사를 적용한다. base anchor, gradient clipping, update 검사 및 reward-window rollback을 포함한다. 이는 CbAS-inspired approximation이며 exact iterative CbAS나 성능 향상 보장이 아니다. `online`은 같은 proposal/update schedule에서 standardized advantage의 exponential weight를 쓰는 대조군이다. 최신 execution controller에서는 이 generator gradient update를 수행하지 않는다.

## 검증 근거와 한계

최신 24 episodes에서 모든 설정이 95% coverage에 도달했고 충돌·planning failure는 0이었다. `bafm_execution`은 평균 444.571 m, `execution_frozen`은 516.951 m, 기존 `rerank`는 403.651 m였다. 1,612개 실행 decision의 분포 로그 검사가 통과했지만 기존 reranking보다 우수한 탐사 성능은 확인하지 못했다.

- [최신 평가·CI·실행 분포 audit](../runs/bafm/exports/2026-12-03/execution_control_01/README.md)
- [한국어 상세 수식·도면·선행기술 검토](../runs/bafm/exports/2026-12-03/korean_patent_review_03/문서/08_실행분포제어_진보성보강.md)

3개 development map의 결과이며 독립적인 최종 generalization benchmark가 아니다. tail은 미래 관측 return의 학습값이 아니고 uncertainty도 보정이 보장되지 않는다. 동일 candidate count가 같은 계산 비용을 뜻하지 않는다. Snapshot 확인은 atomic lock이 아니며 실제 ROS/Gazebo·동적 장애물·SLAM uncertainty·실물 로봇의 동역학은 검증하지 않았다. 현재 simulator는 waypoint 사이를 이동시키는 2D 모델이고 modeled time은 거리/속도와 측정한 planning/adaptation 비용의 합이다.
