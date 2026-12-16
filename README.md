# B-AFM: Belief-Conditioned Active Flow Matching

*Selective Frontier Deferral for Efficient Autonomous Robot Exploration*

[설치와 실행](docs/README.md) · [확인 실험](experiments/README.md) · [한국 특허 초안과 검토 자료](patents/README.md)

이 비공개 저장소에는 출원 검토 중인 자료가 포함되어 있다.

**B-AFM**은 이동 로봇이 부분 점유 지도에서 다음 탐사 목표를 선택하는 방법을 연구하는 프로젝트다. **선택적 탐사 경계 보류(Selective Frontier Deferral, SFD)** 는 이 프로젝트에서 개발한 제어 방법으로, 현재 특허 초안의 핵심 기술이다.

실험에서 `bafm`은 탐사 중 관측한 피드백으로 생성 모델을 갱신하는 기존 비교 정책이다. SFD를 구현한 `defer_geo`와 `defer_bounded`는 학습된 Discrete Flow Matching 모델의 가중치를 고정하고, 실제 관측 결과에 따라 첫 목표로 선택할 수 있는 관측점과 그 선택 확률을 조정한다.

## 선택적 frontier 보류

SFD는 가까운 관측점을 경유할 때 추가로 이동하는 거리에 비해 새로 관측할 수 있는 면적이 충분한지 판단한다. `defer_geo`는 기하학적 면적 상한을 직접 사용하고, `defer_bounded`는 이 상한을 넘지 않도록 제한한 신경망 예측값을 사용한다. 다음은 `defer_geo`가 첫 목표를 정하는 과정이다.

1. 같은 대안 지점까지 두 경로의 거리 차이를 구한다. 지금까지 실제로 이동한 거리당 새로 관측한 자유 면적을 이용해 이 추가 거리를 면적으로 환산한다.
2. 한 번의 이동으로 도착할 수 있는 기준점에서 새로 볼 수 있는 면적의 상한을 계산한다. 상한이 환산 면적보다 작고 설정한 한도 이하라면 국소 경계를 보류하고 대안 경로의 첫 구간을 검증한다.
3. 보류한 경계를 지도 좌표로 기억한다. 다음 계획에서는 보류한 경계만 볼 수 있는 관측점을 첫 목표 후보에서 제외한다. 다른 경계도 함께 볼 수 있는 관측점은 남긴다.
4. 보류로 인해 첫 목표 후보가 모두 사라지면 후보를 복원한다. 실제로 새로운 자유 공간을 관측할 때까지 추가 보류를 중단한다.

[제어 구현](bafm/selective.py) · [Flow Matching 수식과 가정](bafm/METHOD.md) · [단일 관측 면적의 상한 계산](bafm/COUNTERFACTUAL.md)

## 95% coverage 확인 실험

후보를 고르는 데 사용하지 않은 지도 16개에서 정책별로 두 seed를 실행했다. 다섯 정책 모두 32회씩 목표에 도달했다. 시뮬레이션 160회에서 충돌과 계획 실패는 없었다.

| 정책 | 95% coverage까지 평균 이동 거리 |
|---|---:|
| `defer_geo` | 473.17 m |
| `defer_bounded` | 472.98 m |
| `bafm` | 482.63 m |
| `rerank` | 482.88 m |
| `static` | 482.94 m |

사전에 정한 주 비교에서 `defer_geo`는 기존 `bafm`보다 평균 **9.46 m** 덜 이동했다. 지도별로는 10개에서 짧아졌고 2개에서 같았으며 4개에서 길어졌다. 지도 단위 95% 신뢰구간은 −4.49~+22.93 m로 0을 포함한다. 확인 실험에서는 후보 복원이 일어나지 않아 복원과 재보류 제한은 단위시험으로 검증했다.

[지도별 거리 차이](runs/bafm/exports/2026-12-15/selective_confirm_01/primary.png) · [정책별 전체 지표](runs/bafm/exports/2026-12-15/selective_confirm_01/README.md) · [후보 선정과 실패 사례](runs/bafm/exports/2026-12-15/selective_01/분석.md)

## 실행과 재현

- [설치와 CPU smoke test](docs/README.md) · [두 GPU로 확인 실험 재현](docs/README.md#두-gpu로-확인-실험-재현) · [비교 GIF 보관 경로](experiments/README.md#비교-gif)
- [학습 절차](bafm/LARGE_TRAINING.md)와 [후보 선택 모델 학습 방법](bafm/COUNTERFACTUAL_LEARNING.md)을 참고한다. Base policy에는 학습 5,000 episodes와 검증 500 episodes를 사용했으며, 200 epochs 학습했다.
- [DARE에서 가져온 구성요소와 지원 범위](THIRD_PARTY.md)를 확인한다. B-AFM은 별도 저장소에서 실행되며 선택적인 DARE 비교에는 호환 checkpoint가 필요하다.

전체 테스트에는 원본 `maps_train/`이 필요하다. CUDA가 있으면 `cuda:0` 테스트도 실행된다.

```bash
python -m unittest discover -s tests/bafm -v
```

## 활성 config와 구조

| Config | 용도 |
|---|---|
| `classical`, `static`, `rerank`, `online`, `bafm` | 초기 classical·Flow Matching·온라인 적응 baseline |
| `dare` | 별도 호환 checkpoint를 사용하는 DARE inference 비교 |
| `cf_upper` | 첫 이동 후 관측 가능한 새 FREE 면적의 기하학적 상한 |
| `cf_executed`, `cf_interval`, `cf_pairwise` | 동일한 첫 이동과 tail 평가 규칙에 세 가지 학습 방식의 고정 predictor 적용 |
| `defer_geo`, `defer_bounded` | 관측량과 우회 비용으로 작은 구역의 frontier를 보류한다. 각각 기하학적 면적 상한과 학습한 interval predictor를 사용한다. |
| `defer`, `defer_upper` | 별도 면적 상한 제한과 복원 후 재보류 방지 조건을 제거한 대조군 |
| `selective`, `transit`, `local_gain` | 관측량이 낮을 때 다른 첫 이동을 제안하고 순회 거리와 예상 관측량의 효과를 비교하는 개발용 정책 |
| `execution_frozen` | 실행 분포 제어의 비적응 대조군 |
| `bafm_execution_immediate` | tail utility를 제외한 ablation |
| `bafm_execution` | tail utility와 피드백을 사용하는 실행 분포 제어 |
| `bafm_execution_unbounded` | KL 제한을 제외한 ablation |

```text
bafm/               정책·학습·평가·보고 도구와 활성 config
bafm/audits/        보존한 map audit와 학습 split manifests
classes/            simulator·sensor·graph·agent 구성요소
parameter.py        simulation constants
maps_train/         training 및 validation map
maps_test/          evaluation map
diffusion_policy/   선택적 DARE node-Transformer inference 호환 코드
tests/bafm/         단위·통합 테스트
runs/bafm/          날짜별 학습·평가·검증·GIF·검토 packet
```

상대 경로의 기준은 저장소 루트다. 지원 명령은 `python run.py --help`로 확인한다. [코드 정리 내역](CLEANUP.md)과 실험 서버의 `runs/README.md`에 전체 보관 경로를 기록했다.
