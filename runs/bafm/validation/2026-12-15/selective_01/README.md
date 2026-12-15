# 2026-12-15 선택적 frontier 보류 실험

[결과 해석](../../../exports/2026-12-15/selective_01/분석.md) · [설계 기록](design.json) · [선정 정책과 코드 hash](selection.json) · [확인 실험 계획](confirmation.json) · [테스트 로그](tests.log) · [GIF 검증](gif_verification.json)

## 평가 순서

1. 12월 15일 앞선 비교에서 6개 지도를 이미 사용했다. 이 지도들을 개발용으로 전환했다. [이전 선별 계획](../../2026-12-14/counterfactual_diversity_01/README_plan.md)의 eligible indices에서 predictor 평가 20개와 개발용 6개를 제외했다. 남은 64개 중 NumPy RNG seed 20261216으로 12개를 비복원 추출했다.
2. DARE는 평가 시간이 길어 별도 GPU worker에서 먼저 시작했다. 개발 중에는 worker 상태만 확인하고 성능은 정책 선정 후 열람했다. 6개 개발 지도의 결과를 보면서 설계를 수정했다. 이 지도의 신뢰구간에는 설계 선택의 불확실성이 반영되지 않는다.
3. 개발용 7개 구성은 Static과 새 설계 6개다. 첫 3개는 이전 이동의 단위 거리당 관측량이 지금까지의 평균 이하인 경우에만 대안을 제시한다. `transit`은 서로 떨어진 frontier viewpoint를 최대 8개 골라 끝점에서 출발하는 개방형 순회 거리를 계산한다. `local_gain`은 다음 한 번의 예측 gain과 첫 이동 거리를, `selective`는 예측 gain과 순회 거리를 함께 사용한다. 나머지 3개는 작은 구역에 대한 detour를 검토한다.
4. 충돌과 계획 실패 없이 전부 성공한 새 설계 중 평균 이동 거리가 가장 짧은 `defer_bounded`를 고정했다. 실제 95% 도달 거리와 성공률을 핵심 지표로 사용하며 최소 단축률을 두지 않는다. 새 지도에서 기존 6개 baseline과 두 ablation을 같은 조건으로 실행했다. 지도별 두 seed는 같은 출발점에서의 정책 sampling 반복이다.
5. [12개 지도 평가](../../../exports/2026-12-15/selective_01/README.md)에서 `defer_bounded`의 평균 거리가 늘었다. 이 결과를 보고 `defer_geo`를 후속 후보로 정했기 때문에 이 12개 지도는 `defer_geo`의 선택에 사용한 자료다. 남은 52개 중 RNG seed 20261217로 지도 16개를 비복원 추출하고, 설정을 바꾸지 않고 [별도 확인 실험](../../../exports/2026-12-15/selective_confirm_01/README.md)을 했다. 주 비교 대상은 첫 12개 지도에서 기존 baseline 중 평균 거리가 가장 짧은 `bafm`이다.

## 구현과 검증 범위

- `bafm/runner.py`는 episode별 controller를 초기화하고 실행 결과를 전달한다. `bafm/belief.py`는 기존 Dijkstra 결과에서 첫 edge 끝점부터 각 viewpoint까지의 graph 거리를 가져온다.
- `bafm/flow.py`는 기준 sample을 보존하고 지정한 행에만 첫 token 조건이나 mask를 적용한다. `bafm/selective.py`가 신규 controller와 순회 비용을 구현한다.
- `bafm/config.py`와 `bafm/configs/`의 `selective.json`, `transit.json`, `local_gain.json`, `defer.json`, `defer_upper.json`, `defer_bounded.json`, `defer_geo.json`으로 선택한다. 기존 `bafm.json`은 그대로다.
- `tests/bafm/test_selective.py`는 CPU와 CUDA에서 기준 sample 일치, 보류·복원, 좌표 재색인, 비용 계산 등을 검증한다. 전체 151개 테스트를 통과했다. [12 step smoke](smoke_comparisons/README.md)는 초기 네 정책의 연결 확인 용도로만 썼다.
- 이 폴더의 [evaluate.py](evaluate.py)와 [분석 코드](../../../exports/2026-12-15/selective_01/audit.py)가 [기존 launcher](../counterfactual_rollout_01/evaluate.py), 집계 및 replay 도구를 재사용한다. 원본 DARE checkpoint는 읽기만 한다. 최상위 README와 runs 및 visualizations의 README에 결과 링크를 추가했다.
- [전체 파일 목록과 SHA-256](files.sha256)에 이번에 변경한 소스, 문서와 새 실행 산출물을 기록했다. 캐시와 lock 파일은 제외했다. 프로젝트 루트에서 `sha256sum --check --quiet runs/bafm/validation/2026-12-15/selective_01/files.sha256`으로 확인한다. 공용 README나 소스가 이후 바뀌면 해당 파일의 hash도 달라진다.

## 보류가 실제로 일어나는 조건

기본 Flow가 생성하는 첫 번째 sequence를 Static 기준으로 보존한다. 이번 Flow 실험의 N은 16, horizon은 최대 4다. 보류 방식은 필요하면 최대 2개 행에서 첫 frontier에만 조건을 적용한다. 허용 집합 A에서 root 확률은 `q(i | b,A) = p(i | b) 1[i∈A] / Σ(j∈A) p(j | b)`다. 후속 token은 실제로 뽑힌 첫 token에 조건을 건다. 최종 선택에는 기준과 조건부 행만 쓰므로 16개 전부를 rerank하는 방식과 연산량이 다르다.

지도 갱신 후 graph에서 로봇으로부터 16 m 이내인 viewpoint가 볼 수 있는 frontier 좌표를 합친다. 보류 중인 좌표를 빼고 1~8개가 남으며 외부에 다른 유효한 후보가 있을 때 대안을 만든다. 기준 viewpoint가 한 edge로 도달 가능하고 두 후보의 실제 첫 이동이 다를 때 다음을 계산한다.

- 위치 x, 기준 viewpoint r, 대안 a 사이 현재 관측 graph 최단 거리를 d라 두면, r을 먼저 방문할 때의 추가 거리는 `Δd = d(x,r) + d(r,a) − d(x,a)`다.
- 누적 관측 면적을 실제 주행 거리로 나눈 값 ρ를 사용한다. 초기 지도 면적과 전체 지도 면적은 들어가지 않는다. 기준 scan 면적 예측 ĝ는 기존 interval CNN 세 모델의 평균이다. 현재 부분 지도에서 미관측 cell이 모두 FREE인 경우의 다음 scan 면적 상한을 U라 한다.
- `Δd > 0`, `ĝ < 0.25 ρ Δd`, `U ≤ 16 m²`를 모두 만족할 때만 해당 국소 frontier 좌표 집합을 보류한다. 0.25는 보수적으로 예상 추가 이동 비용 중 일부만 반영하는 계수다. 16 m²는 4 m graph 간격의 제곱이다. **상한은 검사한 한 지점의 다음 scan에만 유효하다.** 보류한 구역 전체에 대한 손실 상한은 없다.
- 새 지도에서는 매번 현재 frontier 좌표를 보고 허용 집합을 재구성한다. 보류하지 않은 frontier가 하나도 없으면 모두 복원하고 새로운 FREE cell을 실제로 관측할 때까지 추가 보류를 막는다. 기존 route 재검증과 fallback은 계속 실행한다.

`defer_geo`는 같은 복원 조건과 면적 상한을 사용하고 ĝ를 U로 대체한다. 이 비교가 학습한 predictor의 추가 기여를 검증한다. `defer`는 면적 상한 검사와 복원 직후 보류 금지를 함께 제거하므로 두 조건의 개별 효과를 분리할 수 없다. `defer_upper`는 개발용으로 `defer`에서 ĝ를 U로 대체한다. 실행 중 네트워크는 고정하고 실제 feedback에 따라 후보의 허용 집합을 변경한다. 이 선택 규칙에 대해 장기적인 거리 감소나 CbAS 최적성은 증명하지 않았다.

## 재현

BAFM root에서 Bash로 실행한다. 미사용 평가와 개발 평가를 새 경로에 저장한다. 기존 파일은 유지한다. 같은 checkpoint와 map hash를 맞춰도 동시 GPU 부하에 따라 시간은 달라진다.

```bash
cd /home3/mjk/BAFM
PY=/home3/mjk/anaconda3/envs/env_dare/bin/python
V=runs/bafm/validation/2026-12-15/selective_01
S=runs/bafm/exports/2026-12-15/selective_01
TOOLS=runs/bafm/exports/2026-12-15/counterfactual_rollout_01
ID="$(TZ=Asia/Seoul date +%F)/selective_$(TZ=Asia/Seoul date +%H%M%S)"
E="runs/bafm/evaluation/$ID"
G="runs/bafm/visualizations/$ID"
R="runs/bafm/exports/$ID"
D="runs/bafm/validation/$ID"
DEV=(static selective transit local_gain defer defer_upper defer_bounded)
ALL=(classical static rerank bafm cf_interval dare defer defer_geo defer_bounded)
DM=(--maps 19 39 58 74 88 95 --seeds 7 11)
HM=(--maps 13 23 29 36 37 41 49 53 62 70 85 92 --seeds 7 11)

"$PY" -m unittest discover -s tests/bafm -v
"$PY" "$V/evaluate.py" --configs static selective transit local_gain --maps 0 --seeds 7 --devices cuda:0 --workers-per-gpu 2 --steps 12 --output "$D/smoke" --render-to "$D/smoke_comparisons"
"$PY" "$V/evaluate.py" --configs "${DEV[@]}" "${DM[@]}" --output "$D/dev" --render-to "$G/dev/comparisons"
"$PY" "$TOOLS/summarize.py" --sweep "$D/dev" --configs "${DEV[@]}" "${DM[@]}" --candidate defer_bounded --output "$R/dev"
"$PY" "$V/evaluate.py" --configs dare "${HM[@]}" --workers-per-gpu 4 --output "$E"
"$PY" "$V/evaluate.py" --configs "${ALL[@]}" "${HM[@]}" --workers-per-gpu 8 --output "$E" --render-to "$G/comparisons"
"$PY" "$TOOLS/summarize.py" --sweep "$E" --configs "${ALL[@]}" "${HM[@]}" --candidate defer_bounded --output "$R"
mkdir -p "$D"
cp -n "$V/selection.json" "$D/selection.json"
"$PY" "$S/audit.py" "$D" "$E" "$R"

cp -n "$V/confirmation.json" "$D/confirmation.json"
CM=(--maps 15 16 20 34 35 40 47 63 64 65 77 79 81 89 93 99 --seeds 7 11)
CONF=(static rerank bafm defer_bounded defer_geo)
"$PY" "$V/evaluate.py" --configs "${CONF[@]}" "${CM[@]}" --workers-per-gpu 9 --output "${E}_confirm" --render-to "${G}_confirm/comparisons"
"$PY" "$TOOLS/summarize.py" --sweep "${E}_confirm" --configs "${CONF[@]}" "${CM[@]}" --candidate defer_geo --output "${R}_confirm"
"$PY" "$S/audit.py" "$D" "$E" "$R" --confirmation "${E}_confirm" "${R}_confirm"
```

평가 launcher는 이미 완료된 episode의 marker와 trace를 검증한 뒤 건너뛴다. 재개하기 전에는 [선정 기록](selection.json)의 소스 hash와 실행 파일을 대조한다. [사후 검증 코드](../../../exports/2026-12-15/selective_01/audit.py)는 원본과 같은 코드와 양쪽 실험의 성공한 Static 및 선택 정책 경로를 요구한다. 동일 경로가 처음 갈라질 때만 Static의 실제 관측량을 대조한다. 이후의 서로 다른 위치에서 관측한 값을 같은 행동의 label로 사용하지 않는다.
