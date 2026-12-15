# B-AFM standalone project

Work in `/home3/mjk/BAFM`. The DARE baseline is a separate sibling project; do not modify it as part of B-AFM changes. See `THIRD_PARTY.md` for copied-component provenance.

# Repository organization

- Keep B-AFM generated artifacts under `runs/bafm/<category>/<experiment>/`.
- Categories: `training`, `evaluation`, `validation`, `visualizations`, `exports`.
- Do not create top-level `runs/bafm_*` experiment directories. Preserve original dated DARE baseline directories and checkpoint paths.
- Use new experiment directories; preserve existing results and checkpoints. Keep `runs/README.md` current when adding experiments.
- Save evaluation GIFs by default, together in the evaluation's `gifs/` directory across all policies. Keep metrics and traces with their experiment.
- Keep source under `bafm/`, tests under `tests/bafm/`, and experiment outputs out of source directories.

- Generate synchronized multi-algorithm comparison GIFs for every matching map/seed in sweeps. Group comparison outputs under `runs/bafm/visualizations/YYYY-MM-DD/<experiment>/comparisons/gifs/`, using the experiment date in Asia/Seoul. Record dates explicitly; do not infer historical experiment dates from migrated file timestamps.

- Production training must use at least 5,000 separately collected training episodes (validation excluded) and 200 epochs, unless the user changes this requirement. Smaller runs are permitted only as clearly labeled smoke/integration tests. Do not count decisions or epoch reuse as new episodes.

# 문서 언어

- 2026-12-03 사용자 요청: 앞으로 새로 작성하는 보고서, 발명 설명서, 특허 검토 자료 및 사용자용 설명 파일은 한국어로 작성한다. 한국 출원 검토 자료는 날짜별로 정리한다.
- 같은 날 추가 요청: 본문 설명은 한국어로 쓰되 Flow Matching, belief state, frontier, reward model, KL divergence 등 익숙한 기술 용어는 영어로 유지한다. 의미를 명확히 정의해야 하는 핵심 개념은 첫 등장에 한국어 설명과 영어 명칭을 병기하고 이후 표기를 일관되게 사용한다. 기술 용어를 억지로 한국어로 번역하지 않는다.
- 기존 실험 원본, 영문 문헌 제목, 코드 식별자와 재현 명령은 정확성을 위해 그대로 보존한다. 성능 우위, 신규성 또는 특허 등록을 확인 없이 단정하지 않는다.
