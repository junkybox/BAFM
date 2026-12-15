# 핵심 실험

확인 실험에서는 기존 `bafm`과 사전에 선정한 `defer_geo`가 95% coverage에 도달할 때까지 이동한 거리를 비교했다. 별도 지도 16개와 seed 2개에서 `defer_geo`가 평균 9.46 m 덜 이동했다. 지도 단위 95% 신뢰구간은 −4.49~+22.93 m로 0을 포함한다. 5개 정책 모두 32회씩 성공했으며 충돌과 계획 실패가 없었다.

| 단계 | 확인할 자료 |
|---|---|
| 확인 실험 | [5개 정책 비교](../runs/bafm/exports/2026-12-15/selective_confirm_01/README.md) · [지도별 그림](../runs/bafm/exports/2026-12-15/selective_confirm_01/primary.png) · [160회 원자료 요약](../runs/bafm/exports/2026-12-15/selective_confirm_01/episodes95.csv) |
| 후보 선택 | [설계와 실행 조건](../runs/bafm/validation/2026-12-15/selective_01/README.md) · [선정 지도 결과](../runs/bafm/exports/2026-12-15/selective_01/README.md) · [실패 사례 분석](../runs/bafm/exports/2026-12-15/selective_01/분석.md) |
| 재현 | [지도와 seed 목록](../runs/bafm/validation/2026-12-15/selective_01/confirmation.json) · [두 GPU 실행 명령](../docs/README.md#두-gpu로-확인-실험-재현) |

후보 선정에 사용한 12개 지도에서 `defer_bounded`는 기존 B-AFM보다 평균 8.04 m 더 이동했다. 이 결과를 보고 `defer_geo`를 선택했기 때문에, 주 비교에는 후보 선정에 쓰지 않은 16개 지도의 결과만 사용했다.

## 비교 GIF

실험 서버에서 같은 지도와 seed의 비교 GIF는 `runs/bafm/visualizations/*/selective_confirm_01/comparisons/gifs/`에 모아 두었다. 정책별 GIF는 해당 평가의 `gifs/`에 있다.

원본 실험 문서에는 서버에만 있는 GIF, trace, 전체 로그의 경로가 남아 있다. 당시 생성한 `files.sha256`은 당시 실험 환경의 기록이며 현재 Git 파일 전체를 검증하는 용도로 사용할 수 없다.
