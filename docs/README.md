# 설치와 실행

저장소 루트에서 실행한다. 확인한 환경은 Python 3.12, PyTorch 2.4.0+cu118, NumPy 1.26.4다. 별도 환경을 만들었다면 아래 명령으로 패키지를 설치한다.

```bash
python -m pip install -e . "numpy<2"
```

## CPU smoke test

Git에 포함된 test map과 base policy를 사용한다. 첫 명령은 기본 5개 정책을 각각 2 step씩 확인한다. 두 번째 명령은 선택적 보류 정책으로 짧은 실행을 저장한다. 이 실행으로 탐사 성능을 판단할 수는 없다.

```bash
CKPT=runs/bafm/training/2026-10-22/large_5000_200_01/training/best.pt
python tests/bafm/smoke.py --device cpu --checkpoint "$CKPT"
python -m bafm.runner --config bafm/configs/defer_geo.json \
  --checkpoint "$CKPT" --device cpu --maps 0 --seeds 7 --steps 12 \
  --save-visuals --output "runs/bafm/evaluation/$(TZ=Asia/Seoul date +%F)/smoke_$(TZ=Asia/Seoul date +%H%M%S)"
```

## 전체 테스트와 학습

실험 서버에 보관한 원본 `maps_train/`을 저장소 루트에 둔다. 파일명이 정렬된 순서로 지도 번호를 부여하므로 전체 디렉터리 구성을 유지한다. 학습 지도 없이 실행하면 `test_training_and_validation_episode_counts`와 `test_manifest_partition_with_absolute_map_paths`가 실패한다. CUDA가 없는 환경에서는 GPU 테스트를 건너뛴다.

```bash
python -m unittest discover -s tests/bafm -v
```

- [대규모 학습 절차](../bafm/LARGE_TRAINING.md)와 [후보 선택 모델 학습](../bafm/COUNTERFACTUAL_DIVERSITY.md)에 필요한 전체 rollout과 학습용 데이터는 실험 서버에 있다.
- [DARE baseline](../THIRD_PARTY.md)을 실행하려면 호환되는 별도 checkpoint와 해당 환경의 의존성이 필요하다. 지도 출처와 재배포 조건도 이 문서에서 확인한다.
- 과거 로그와 설정 파일의 절대 경로는 실행 당시 기록이다. Git에는 실험 요약과 선별한 checkpoint만 보관한다.
