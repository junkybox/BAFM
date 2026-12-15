# 실제 관측으로 미실행 경로의 탐사 이득 범위를 계산하는 방법

작성일: 2026-12-14 (Asia/Seoul).

현재 구현은 **geometry 모듈과 저장된 trajectory의 replay audit**이다. 실제 scan으로 미실행 경로들에 대한 유효한 학습 제약을 얻을 수 있는지 검증한다. 새로운 policy의 online adaptation이나 능동적인 probe 선택까지 구현한 것은 아니다.

- [전체 설계·선행기술·실험 계획](../runs/bafm/exports/2026-12-14/research_redesign_01/README.md)
- [실행 결과와 재현 명령](../runs/bafm/validation/2026-12-14/counterfactual_replay_01/README.md)

## 해결하려는 문제

기존 BAFM은 실행한 첫 edge의 coverage gain으로 reward model을 갱신한다. 실행하지 않은 후보의 결과는 알 수 없고, 먼 frontier의 gain은 geometry proxy에 의존한다. 예측값을 정답으로 다시 학습시키면 잘못된 optimism이 강화될 수 있다.

이번 방법은 실제 scan에서 확인한 free/occupied cell로 **과거 후보가 얻었을 gain의 범위**를 좁힌다. 알 수 없는 부분은 interval로 유지하며 예측 reward를 관측 reward로 바꾸지 않는다.

## 비교 대상과 수식

시각 t의 partial map `M_t`, 당시 unknown 집합 `U_t`, candidate route 및 sensor poses를 고정한다. 첫 구현은 `build_belief()`의 관측 free space 내 **root→frontier route**를 사용한다. 원래 정책의 H4 bank를 복원한 것이 아니라 해당 시점의 관측 지도에서 구성한 audit bank다. Frontier 사이의 실제 경로가 로그에 없으므로 H4 전체 return으로 해석하지 않는다.

시각 s의 실제 후속 partial map `M_s`에서 unknown을 occupied로 둔 `M_s^-`와 free로 둔 `M_s^+`를 생각한다. `V_free(π,M)`는 경로 π의 모든 sensor poses가 map M에서 관측할 free cells의 합집합이다. 같은 cell은 한 번만 센다.

```text
L_(t,s)(π) = cell_area × |U_t ∩ V_free(π,M_s^-)|
U_(t,s)(π) = cell_area × |U_t ∩ V_free(π,M_s^+)|

L_(t,s)(π) ≤ actual fixed-plan gain ≤ U_(t,s)(π)
```

정적 binary occupancy와 정확한 고정 ray에서 occupied를 free로 바꾸면 free visibility가 줄어들지 않는다. 이 집합 포함관계는 scan 합집합과 `U_t` 교차 후에도 유지된다. 추가 관측으로 lower는 감소하지 않고 upper는 증가하지 않아야 한다.

각 가상 scan은 새 unknown buffer에서 시작한다. 현재 지도에 free인 모든 cell을 해당 후보가 본 것으로 세면 안 된다. 과거 `U_t`를 유지해야 과거 계획의 counterfactual gain이 된다. 현재 simulator처럼 waypoint에서만 scan하며 경로 중간의 연속 관측은 가정하지 않는다.

고정된 관측 지도 기반 비용 C와 gain weight λ≥0에 대해 utility 범위는 `[λL-C, λU-C]`이다. 다음 조건에서만 preference를 만든다.

```text
π_i ≻ π_j  only if  λL(π_i)-C(π_i) > λU(π_j)-C(π_j)+margin
```

겹치는 interval의 우열은 모른다고 남긴다. Midpoint나 upper bound를 관측 reward로 저장하지 않는다. 같은 scan의 파생 비교들을 독립 sample로 세지 않는다. 이번 구현은 이러한 비교의 유용성을 측정하며 generator를 갱신하지 않는다.

## 코드 구성

| 파일 | 역할 |
|---|---|
| `counterfactual.py` | Exact sensor-compatible free visibility, fixed-plan bounds, strict utility preference |
| `counterfactual_replay.py` | 저장 trajectory 검증, observed-map audit bank, lag별 bounds, 격리된 oracle 검사와 결과 저장 |
| `tests/bafm/test_counterfactual.py` | 원본 sensor 일치·bounds·단위·입력·map 변경 검사 |
| `tests/bafm/test_counterfactual_replay.py` | Audit 경로 및 출력·feedback 집계 검사 |

`RayCache`는 기존 sensor의 0.5° 누적 angular increment, rounding, ray rasterization, boundary와 endpoint 처리를 따른다. Pose별 ray indices를 bounded LRU cache에 저장하고 NumPy prefix 연산으로 free visibility를 계산한다. 같은 batch의 공유 pose도 재사용한다. 원래 sensor는 endpoint를 쓰기 전에 종료하므로 그 동작을 보존한다. Approximate raycasting으로 바꾸지 않는다.

`plan_bounds()`는 historical known cells의 변경·unknown 되돌림을 거부한다. Candidate pose는 historical FREE여야 한다. 전체 경로 연결성과 robot radius safety는 호출부의 기존 planner가 검사한다. Gain 단위는 m², cache radius는 cells이며 좌표 변환에 map origin과 cell size를 사용한다.

## 정보 경계

```mermaid
flowchart LR
    T[저장 trajectory] --> E[기존 sensor로 replay]
    E --> B[선택 전 observed map]
    B --> P[안전한 fixed route bank]
    B --> H[과거 unknown mask]
    E --> S[후속 observed map]
    P --> C[Lower/upper bounds]
    H --> C
    S --> C
    C --> R[확실한 비교와 interval 폭]
    W[Simulator actual map] --> O[별도 oracle 검사]
    P --> O
    H --> O
    R --> V[검증 보고서]
    O --> V
```

Replay는 원래 waypoint를 따라가며 위치·coverage·gain 일치를 확인한다. Candidate 선택과 bounds 모듈에는 actual map을 전달하지 않는다. Actual map은 sensor simulation 및 별도 oracle 검증에만 쓰며 oracle gain은 학습 label이 아니다.

각 historical snapshot에 1·4·16회의 후속 관측을 추가한다. 종료 때문에 없는 lag는 만들어내지 않고 available sample 수를 기록한다. 나중 관측은 과거 입력에 대한 label 제약일 뿐, 과거 행동 선택 당시 입력에 소급해서 넣지 않는다.

비용은 historical route 거리, 속도 기반 시간, endpoint clearance risk의 합, 이미 방문했던 edge의 거리로 계산한다. 새로 실행하지 않은 route의 실제 소요시간·충돌확률을 관측했다고 주장하지 않는다.

## 결과 해석

필수 검사는 gain containment, interval contraction 및 preference의 oracle 일치다. 실용성은 interval 폭 감소, 이전에 없던 strict preference 수, **다른 first edge 사이의 비교**, 계산시간으로 판단한다. Suffix만 달라 같은 command로 이어지는 비교도 있을 수 있다.

`potentially_optimal`은 upper utility가 가장 큰 lower utility 이상이라 아직 interval로 배제되지 않은 후보라는 뜻이다. 후보들의 interval은 같은 지도에 의존하므로, 남은 후보 각각이 실제로 최선이 되는 일관된 지도가 존재한다는 증명은 아니다. 새 관측으로 이 집합에서 제외되는 후보 수를 별도로 측정한다.

이 audit는 기존 trajectory의 관측 분포에서 얻는 supervision의 유효성과 정보량을 측정한다. 새로운 probe·adaptation의 효과, distance95 개선, 독립 map 일반화 또는 특허성을 입증하지 않는다. 결과 GIF도 원래 행동을 재생한 것이며 새 정책의 실행 영상이 아니다.

유효하고 충분한 supervision을 확인한 후 같은 geometry encoder의 executed-only predictor와 interval/pairwise predictor를 비교한다. 이후 frozen generator 대비 adaptation, probe off/on을 분리한다. Bounds가 거의 `[0, 큰 upper]`로 남거나 단순 geometry reranking과 차이가 없으면 복잡한 적응을 추가하지 않는다.

초기 certificate는 정적인 정확한 sensor simulation에 한정한다. 실제 LiDAR noise, SLAM 수정, pose uncertainty, dynamic obstacles에서는 관련 증거의 무효화와 별도 모델 검증이 필요하다. Fixed open-loop free-area gain bounds를 closed-loop return이나 time-to-95% bounds로 확대하지 않는다.
