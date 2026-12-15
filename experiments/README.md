# 핵심 실험

95% coverage 도달까지의 이동 거리를 비교했다. 2026년 12월 15일 확인 실험의 기준 정책은 기존 `bafm`이며, 사전에 정한 비교 대상은 `defer_geo`다. 별도 지도 16개와 seed 2개에서 평균 9.46 m를 단축했다. 지도 단위 95% 신뢰구간은 −4.49~+22.93 m로 0을 포함한다. 5개 정책 모두 32회씩 성공했으며 충돌과 계획 실패가 없었다.

| 단계 | 확인할 자료 |
|---|---|
| 확인 실험 | [5개 정책 비교](../runs/bafm/exports/2026-12-15/selective_confirm_01/README.md) · [지도별 그림](../runs/bafm/exports/2026-12-15/selective_confirm_01/primary.png) · [160회 원자료 요약](../runs/bafm/exports/2026-12-15/selective_confirm_01/episodes95.csv) |
| 후보 선택 | [설계와 실행 조건](../runs/bafm/validation/2026-12-15/selective_01/README.md) · [선정 지도 결과](../runs/bafm/exports/2026-12-15/selective_01/README.md) · [실패 사례 분석](../runs/bafm/exports/2026-12-15/selective_01/분석.md) |
| 초기 비교 | [DARE 포함 8개 정책](../runs/bafm/exports/2026-12-15/counterfactual_rollout_01/README.md) · [후속 진단](../runs/bafm/exports/2026-12-15/counterfactual_edge_01/README.md) |
| 학습 | [Base policy 학습 곡선](../runs/bafm/training/2026-10-22/large_5000_200_01/training/training_loss.png) · [Counterfactual predictor 결과](../runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01/README.md) · [학습 곡선](../runs/bafm/training/2026-12-14/counterfactual_diversity_5000_200_01/training/learning_curves.png) |

초기 비교와 확인 실험은 사용한 지도가 다르다. 후보 선택 단계에서 관측한 차이와 확인 실험의 차이를 합산하지 않는다. 고정 후보에서 계산한 utility regret는 실제 이동 거리와 구분한다.

## 비교 GIF

실험 서버에서 같은 지도와 seed의 비교 GIF는 `runs/bafm/visualizations/YYYY-MM-DD/<experiment>/comparisons/gifs/`에 모아 두었다. 확인 실험은 `2026-12-15/selective_confirm_01`이다. 정책별 GIF는 해당 평가의 `gifs/`에 있다.

원본 실험 문서에는 서버에만 있는 GIF, trace, 전체 로그의 경로가 남아 있다. 당시 생성한 `files.sha256`은 당시 실험 환경의 기록이며 현재 Git 파일 전체를 검증하는 용도로 사용할 수 없다.
