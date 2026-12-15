# 5,000 training episodes와 200 epochs

기존 `runs/bafm/training/2026-10-22/large_5000_200_01/` 학습은 완료되었다. `status.json`은 **training 5,000 episodes, validation 500 episodes, 총 609,245 decisions**를 기록하고, `training/training.json`에는 **200 epochs**의 history가 있다. 평가에 사용하는 checkpoint는 해당 폴더의 `training/best.pt`이다. 이 기록과 checkpoint는 새 학습으로 덮어쓰지 않는다.

## 학습 데이터와 GPU 사용

각 episode는 독립 seed를 사용한 simulator rollout이다. training 5,000회에 validation 500회를 합산하지 않으며, 한 episode의 decision들을 여러 episode로 세지 않는다. 수집은 95% coverage 또는 256 decisions에서 종료한다. decision이 없는 rollout은 같은 map partition 안에서 결정적인 순서로 재시도하고, 다섯 번 모두 비어 있으면 실패로 처리한다.

보존한 [split manifest](audits/map_overlap_01/large_split_20261022.json)는 training map 파일 3,603개와 validation map 파일 397개를 구분한다. 회전·반사로 같은 canonical layout은 같은 partition에 남는다. near-duplicate와 원본 데이터의 provenance에 관한 기존 [audit 한계](audits/map_overlap_01/README.md)는 유지된다. collection에는 test map을 사용하지 않는다.

Teacher는 partial occupancy map의 belief state를 사용하는 greedy frontier tour이다. classical exploration 중 수집한 teacher로 base policy를 supervised learning하는 절차이며, BAFM의 on-policy RL episode 5,000회와는 구분한다.

먼저 **CPU worker 8개**가 rollout과 GIF를 수집한다. 이 단계에는 GPU 사용률이 낮거나 GPU process가 표시되지 않을 수 있다. 수집이 끝나면 **GPU 2개에서 PyTorch DDP** 학습을 시작한다. GPU당 batch size 128, global batch capacity 256이며 각 epoch에서 같은 수집 dataset을 다시 사용한다. `training/last.pt`는 완료된 epoch의 model·optimizer 상태를 저장하고, `training/best.pt`는 validation loss가 가장 낮은 checkpoint를 보존한다.

## 새 학습 시작

먼저 root README의 기본 테스트를 통과시킨다. 아래 output이 이미 있으면 새 experiment 이름을 사용한다.

```bash
cd /home3/mjk/BAFM
PY=/home3/mjk/anaconda3/envs/env_dare/bin/python
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 \
$PY -m bafm.large_train \
  --split bafm/audits/map_overlap_01/large_split_20261022.json \
  --config bafm/configs/static.json \
  --train-episodes 5000 --validation-episodes 500 --epochs 200 \
  --steps 256 --workers 8 --batch-size 128 --gpus 2 --device cuda \
  --output runs/bafm/training/2026-12-08/large_5000_200_02
```

이 명령은 장시간 실행될 수 있다. 요청한 episode·epoch 수는 완료 기록으로 확인해야 하며, 학습 규모 자체가 탐사 성능 향상의 증거는 아니다.

## 상태와 결과 확인

| 경로 — 해당 experiment 폴더 기준 | 내용 |
|---|---|
| `status.json` | collection·training·complete·failed 상태, episode 수와 decision 수 |
| `recipe.json`, `jobs.json` | 학습 조건과 episode별 map·seed 배정 |
| `training.log` | collection 완료 후 실행하는 DDP 학습 로그 |
| `training/training.json` | 완료된 epoch history와 실제 episode 수 |
| `training/best.pt`, `training/last.pt` | 평가용 best checkpoint와 resume 상태 |
| `gifs/` | 모든 training·validation episode GIF |
| `episodes/` | episode별 trace·metrics·최종 이미지·teacher samples |

## 같은 버전의 중단된 새 학습 재개

기존 process가 종료된 것을 확인한 뒤 **같은 코드 버전·recipe·output**으로 위 명령에 `--resume`을 추가한다. 완료된 collection은 저장한 samples와 GIF를 재사용하고, `last.pt`가 있으면 완료된 epoch부터 이어간다. recipe, dataset hash 또는 학습 config가 달라지면 재개를 거부한다. 첫 epoch 완료 전에 `training/`만 생기고 `last.pt`가 없는 상태는 자동 복구하지 않는다.

**2026-10-22의 완료된 학습을 현재 코드로 `--resume`하는 명령은 제공하지 않는다.** 그 이후 추가된 config 항목 때문에 저장 recipe와 현재 전체 config schema가 일치하지 않는 문제가 있으며, 과거 학습의 현재 버전 resume는 검증되지 않았다. 기존 `best.pt`를 평가에 사용하는 기능과 학습 resume의 호환성은 별개이다.

## 평가와 GIF

최신 4-config 비교와 assessment 명령은 [root README](../README.md)에 있다. 기본 기준은 95% coverage이다. 100% 비교가 필요하면 sweep의 `--coverage-target 1.0`을 사용하고 모든 config에 동일한 map·seed·sensor·step cap을 적용한다.

100% 도달 여부는 반올림한 표시값 대신 관측한 free cell의 정수 개수로 판정한다. 전체 free-cell 수는 evaluator만 사용하며 policy 입력에는 포함하지 않는다. 도달할 수 없거나 관측할 수 없는 cell을 분모에서 조용히 제거하지 않는다. no-frontier·unsafe-route·step cap 종료는 미완료 결과이다. summary에는 목표 coverage의 성공 여부·거리·시간과 최초 95% milestone이 기록된다. modeled time은 이동 시간과 측정된 planning·adaptation overhead를 합한 값이다.

평가 개별 GIF는 sweep의 `gifs/`에 함께 저장되고, 모든 config 완료 후 같은 map·seed의 통합 GIF를 날짜별 `runs/bafm/visualizations/YYYY-MM-DD/<experiment>/comparisons/gifs/`에 만든다. 이전 95% 종료 trace는 100% 도달 성능의 근거가 될 수 없다.
