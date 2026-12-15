# Layout 다양성 확대 — 구현과 실행 전 검증

2026-12-14, Asia/Seoul. 이전 single-layout integration의 과적합 징후에 대응하여 기존 production 관측을 활용하는 sharded 학습 pipeline을 구현했다. **전체 학습을 시작했으며, 이 검증 보고서 작성 시점에는 데이터 준비 단계였다.** 최신 상태는 아래 링크에서 확인한다.

## 실행 중인 작업

[Production experiment](../../../training/2026-12-14/counterfactual_diversity_5000_200_01/README.md) · [실시간 상태](../../../training/2026-12-14/counterfactual_diversity_5000_200_01/status.json) · [Pipeline 로그](pipeline.log)

Training 5,000 episodes/905 layouts, validation 500/100, test 20/20을 사용한다. Train/validation은 원본을 replay하고 test만 새 classical rollout을 생성한다. 모델·loss·learning rate를 고정하여 executed-only·interval·pairwise를 각 3 model seeds·200 epochs로 비교한다. 데이터 수와 환경 수를 함께 늘리므로 다양성 하나의 인과 효과를 분리한 실험으로 주장하지 않는다.

## 검증 결과

- **전체 133 tests PASS**, 실제 `cuda:0` 포함. [로그](tests_full_cuda.log)
- 원본 training 8 layouts + validation 2 layouts + 이미 사용한 test maps 0/1에서 **12-episode replay·96-snapshot smoke 완료**. [상태](smoke_01/status.json)
- 실제 **cuda:0·cuda:1**에서 3개 방식 × 2 model seeds × 2 epochs의 sharded 학습·평가 완료. 이 smoke 수치를 과학적 성능 결과로 사용하지 않는다.
- `cuda:1`만으로 completed pipeline을 resume하여 dataset manifest, best/last checkpoint, untrained baseline **15개 파일의 hash가 모두 보존됨**을 확인했다. [기준 hashes](smoke_before_resume_sha256.json) · [로그](smoke_resume_cuda1.log)
- Epoch 1 직후 강제 중단한 CPU fixture의 optimizer·weights·history·step 수가 정상 실행과 일치하는 회귀 test를 통과했다.
- Source 59개 파일을 별도 runtime에 고정하고, map 경로와 두 GPU의 finite forward를 재검증했다. [Runtime preflight](runtime_preflight.json) · [Source hashes](runtime_source_sha256.json)
- Production test map 20개는 smoke에 사용하지 않았다. Exact layout 경계를 검사하고 이전 사용 indices 0–9를 제외했다.

Collection 단계는 CPU 작업이다. Smoke의 원본 10개 episode는 약 50초에 완료했고, 새로운 개발 test trace·GIF까지 포함한 전체 수집은 약 173초였다. 이 작은 실행의 시간만으로 전체 작업 완료 시각을 보장하지 않는다.

## 변경한 코드와 문서

| 파일 | 내용 |
|---|---|
| `bafm/counterfactual_large.py` | 고정 episode plan, 병렬 replay, test source 생성, shard/GIF commit, 학습 자동 시작 |
| `bafm/counterfactual_data.py` | Bounded shard cache, deterministic block/batch 순서, layout·checksum·identity 검증 |
| `bafm/counterfactual_dataset.py` | Episode 전체에서 사전 지정한 snapshot indices 지원 |
| `bafm/counterfactual_train.py` | Production guard, 두 GPU job 배분, epoch resume, 실패 감지, 결과·CI |
| `bafm/configs/predictor/diversity.json` | 5,000/500/20 episodes와 200 epochs의 고정 조건 |
| `tests/bafm/test_counterfactual_large.py` | Collection commit/cache/plan/config 변경 검증 |
| `tests/bafm/test_counterfactual_train.py` | 기존 integration + shard·resume·oracle 격리·CI 회귀 검사 |
| `run.py` | `counterfactual_large` command 등록 |
| `bafm/COUNTERFACTUAL_DIVERSITY.md` | 한국어 protocol·운영 설명 |
| 프로젝트 `README.md`, `runs/README.md` | 새 작업과 설명 링크 |

기존 `GainPredictor`의 architecture와 loss 구현, navigation policy, simulator, 과거 checkpoint와 결과는 수정하지 않았다. [Source plan](plan.json) · [Plan builder](build_plan.py) · [원본 감사 설명](README_plan.md) · [고정 runtime launcher](launch.py)

## 아직 측정하지 않은 내용

확대된 데이터에서의 predictor 일반화 결과는 전체 학습 후 평가한다. 실제 predictor를 사용하는 탐사 rollout, distance95 개선, 온라인 adaptation·probe 효과와 특허 진보성은 이번 준비·smoke로 입증되지 않는다.
