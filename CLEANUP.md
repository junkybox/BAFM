# 2026-12-08 소스 정리

사용자 요청에 따라 최종 2026-12-03 시험, 현재 BAFM training/evaluation, 기존 baseline 및 실제 DARE checkpoint inference에 필요한 코드를 중심으로 정리했다. 알고리즘과 측정값을 변경하지 않았다.

## 정리 범위

| 항목 | 정리 전 | 정리 후 |
|---|---:|---:|
| 활성 트리의 Python 소스(테스트 포함) | 109 | 70 |
| BAFM config | 38 | 10 |
| 복사한 diffusion Python 모듈 | 48 | 18 |

총 95개 파일을 활성 트리에서 제거했다: 미사용 Python 39개, 과거·중복 BAFM config 28개, DARE training YAML 6개, 완료된 문서·도면 원본 22개. `runs/` 안의 검토용 소스 사본과 snapshot은 이 수치에서 제외하며 그대로 보존한다.

- `bafm/{calibrate_budget,diagnose_support,study_report,finalize_delivery}.py`: 이전 실험용 CLI. 최신 execution controller의 학습·평가에서는 호출하지 않는다. 이전 calibration 도구는 neural-adaptation 수락 횟수를 사용하므로 현재 analytic controller의 예산 비교기로 사용할 수 없다.
- `bafm/disclosure/`, `bafm/studies/`: 완료된 문서·일회성 생성기. 최종 한국어 개정 3 packet과 외부 source backup에 보존한다.
- `bafm/{README,FILES,VALIDATION,MULTI_GPU}.md`: 중복 안내를 root README·METHOD·LARGE_TRAINING으로 통합했다.
- `classes/planner/`: BAFM이 호출하지 않는 DARE expert/ground-truth planner.
- `diffusion_policy/`의 map/UNet training·dataset·shared-memory·미사용 utility와 YAML: 실제 보유한 node-Transformer checkpoint를 읽는 18개 모듈만 유지한다.
- 과거 route/edge/guarded 및 original-Bafm 전용 ablation JSON: 최신 네 설정, 기존 baseline, 현재 KL ablation을 남겼다. 다른 실험은 유지한 base config를 복사하여 필요한 parameter를 명시한다.

## 남긴 공통 코드

`execution_assessment → final_assessment → milestone95_report`는 최신 audit와 map-cluster CI에 필요하다. `edge_proposal`의 shared features·KL 계산, `audit_maps`의 layout split 검사, DDP·parallel evaluation, GIF 생성 코드도 필요하다. Runtime의 선택 가능한 기존 branch와 그 테스트를 임의로 잘라내지 않았다.

기존 `classical`, `static`, `rerank`, `online`, `bafm` baseline을 유지한다. 최신 설정은 `rerank`, `execution_frozen`, `bafm_execution_immediate`, `bafm_execution`이다. `bafm_execution_unbounded`는 component ablation이고 `dare`는 별도 checkpoint가 필요한 optional comparison이다. Generic ablation parameter는 `bafm/config.py`에 남아 있다. 예를 들어 새 실행 제어의 candidate 수를 바꾸려면 `bafm_execution.json`을 복사하고 `candidates`를 명시한다. belief conditioning을 제거하는 경우에는 별도 training이 필요하다.

## 검증

- 기존 **71개 unit tests 모두 통과**: CPU와 실제 CUDA 검사 포함.
- 유지한 config 10개 `load()` 및 launcher command 14개 `--help` 통과.
- DARE node-Transformer-discrete checkpoint를 정리 전후 CPU에서 로드했다. 실제 로드된 모듈은 동일한 18개이며 보존한 소스 SHA도 일치한다. 별도 DARE rollout을 새로 수행한 결과는 아니다.
- 최종 24 episodes·1,612 decisions를 원본 trace에서 재검산했다. summary/episode/paired-comparison/decision-audit/source-hash CSV **5개가 기존 결과와 byte 단위로 동일**하다.
- 13개 핵심 training·policy·evaluation 파일은 정리 전과 SHA-256이 같다. 새 training이나 장시간 evaluation을 실행하지 않았다.

[검증 로그·재분석](runs/bafm/validation/2026-12-08/source_cleanup_01/README.md)을 참고한다. `runs/`, checkpoint, map, 기존 PDF·ZIP·GIF 및 형제 DARE 저장소는 제거 대상에서 제외했다. `runs/README.md`는 현재 결과 위치를 가리키도록 고쳤다.

## 복구와 이력

정리 전 모든 활성 source·문서·config·audit manifest 197개를 저장소 밖에 ZIP으로 보관하고 CRC와 SHA-256을 검증했다.

- [외부 보관 폴더](../BAFM_archive/2026-12-08/source_cleanup_01/README.md)
- [정리 전 소스 ZIP](../BAFM_archive/2026-12-08/source_cleanup_01/source_before_cleanup.zip)
- [전체 삭제·수정 목록과 해시](../BAFM_archive/2026-12-08/source_cleanup_01/cleanup_manifest.json)

복구가 필요하면 ZIP을 별도 폴더에 먼저 풀어 필요한 파일만 복사한다. 현재 source를 전체 덮어쓰는 방식은 사용하지 않는다. Git에서 BAFM이 독립적으로 추적되지 않으므로 Git 복구를 전제하지 않았다.

## 정리 전부터 있던 제한

`resume_sweep`은 완료된 `classical` reference를 전제로 하므로 최신 네 설정만 있는 sweep의 범용 resume 도구가 아니다. 2026-10-22 대규모 학습의 `--resume`도 당시 recipe와 현재 default schema가 달라 그대로 통과한다고 보장할 수 없다. 이 정리에서 해당 동작을 변경하거나 복구를 검증한 것으로 보고하지 않는다. 새 학습의 규모와 실행 방법은 [LARGE_TRAINING](bafm/LARGE_TRAINING.md)에 정리했다.
