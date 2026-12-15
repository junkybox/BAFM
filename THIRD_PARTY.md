# DARE 구성요소의 출처와 지원 범위

2026-10-21에 `/home3/mjk/DARE`의 revision `9a1c3c984747b354c75374e57bde3a9a7b32c204`에서 다음 구성요소를 복사했다.

- `classes/`: environment·sensor·graph·agent 및 관련 planning 코드.
- `parameter.py`: simulation constants.
- `maps_train/`, `maps_test/`: 비교 조건과 audit split을 보존하기 위한 map 사본.
- `diffusion_policy/`: 선택적인 DARE checkpoint inference의 module 호환 코드.

복사 당시 source와 map의 SHA256은 `runs/bafm/organization/project_separation.json`에 기록되어 있다. DARE의 MIT copyright notice는 [LICENSE](LICENSE)에 유지한다. map은 당시 checkout에 제공된 상태로 복사했으며, map을 별도로 재배포할 때에는 원본 dataset의 provenance를 확인해야 한다.

## 현재 포함하는 DARE 기능

BAFM의 training과 evaluation은 이 repository의 코드와 map을 사용한다. sibling `/home3/mjk/DARE`에 대한 symlink나 `sys.path` 삽입을 사용하지 않으며, source 정리는 해당 sibling을 변경하지 않는다.

선택적인 `dare` baseline은 **기존 node-Transformer diffusion checkpoint의 inference**만 지원한다. [bafm/dare.py](bafm/dare.py)는 명시적으로 전달한 checkpoint의 embedded config에서 workspace와 policy를 복원한다. 이 경로에 필요한 module 이름과 최소 호환 source를 유지하며, checkpoint 내부 config를 사용하므로 제거된 standalone DARE YAML을 읽는 방식이 아니다. 호환 checkpoint와 `dill`·Hydra 등 해당 inference 환경의 dependency가 별도로 필요하다.

이 repository는 원래 DARE의 전체 training pipeline, U-Net policy, 다른 planner나 임의의 checkpoint family를 지원하는 복제본이 아니다. 실행 경로에서 사용하지 않는 DARE training·설정·모델 source를 정리한 범위와 보존 archive는 [CLEANUP.md](CLEANUP.md)에 기록한다. BAFM 자체 학습에는 해당 DARE training source가 필요하지 않다.

원래 DARE checkpoint binary는 `/home3/mjk/DARE/runs/`에 남아 있다. 선택적인 baseline 실행에서는 호환 checkpoint의 경로를 직접 전달한다. 기존 BAFM 결과에 저장된 DARE baseline 경로 및 과거 실험 결과는 변경하지 않는다.

## 변경 이력과 보존

`classes/env/env.py`는 BAFM 분리 이후 현재 작업 디렉터리가 아닌 source 위치를 기준으로 map 경로를 찾도록 변경되었다. 복사 당시 manifest의 hash는 출처 기록이며 이후 BAFM 수정본의 현재 hash를 의미하지 않는다.

프로젝트 분리 시 경로만 변경했던 문서의 원문은 `runs/bafm/organization/before_project_separation.zip`에 보존되어 있다. 2026-12-08 source 정리 전 사본은 `/home3/mjk/BAFM_archive/2026-12-08/source_cleanup_01/source_before_cleanup.zip`에 보존한다. 최종 한국 특허 검토 자료와 당시 구현·실험 근거는 [2026-12-03 개정 3 packet](runs/bafm/exports/2026-12-03/korean_patent_review_03/읽어주세요.md)에 별도로 보존한다.
