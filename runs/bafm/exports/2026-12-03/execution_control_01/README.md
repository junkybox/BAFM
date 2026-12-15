# execution-control development 실험 평가

명시한 config × map × seed 전체를 확인한 retrospective 평가입니다. **이 보고서는 전체 baseline 대비 성능 우위나 일반화 성능을 확정하지 않습니다.**

source: `/home3/mjk/BAFM/runs/bafm/evaluation/2026-12-03/execution_control_01`
평가 시각: 2026-12-03T22:58:04.674295+09:00

4 configs × 3 maps × 2 seeds = 24 episodes. coverage 기준은 95%이며 CI의 95% confidence level과 별개입니다.

| Algorithm | Success95 | Distance95 (m) | Modeled time95 (s) | Compute (s) | Inference (ms) | Collisions | Planning failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| rerank | 6/6 | 403.6506 | 462.8372 | 59.1866 | 7.5491 | 0 | 0 |
| execution_frozen | 6/6 | 516.9505 | 592.9876 | 76.0371 | 41.0807 | 0 | 0 |
| bafm_execution_immediate | 6/6 | 451.5180 | 524.6201 | 73.1021 | 43.0785 | 0 | 0 |
| bafm_execution | 6/6 | 444.5708 | 507.9840 | 63.4132 | 38.6187 | 0 | 0 |

![95% coverage 비교](comparison95.png)

distance/time은 성공 episode 평균입니다. compute/inference는 실패를 포함한 관측 구간을 사용합니다.

| Active policy | Reference | Paired distance Δ (m) | Map-bootstrap 95% CI (m) | 유효 distance pairs | 동일 paths |
|---|---|---:|---|---:|---:|
| bafm_execution | rerank | 40.9203 | [2.6274, 61.6744] | 6 | 0/6 |
| bafm_execution | execution_frozen | -72.3797 | [-90.6230, -57.0601] | 6 | 0/6 |
| bafm_execution | bafm_execution_immediate | -6.9472 | [-13.0733, -3.0557] | 6 | 0/6 |

음수 distance Δ는 active policy의 이동거리가 더 짧다는 뜻입니다. seed를 함께 유지하여 map 단위로 bootstrap했습니다.

| Controller | Audited decisions | Reward ready | Nonzero KL | Max execution KL | Max KL to original safe base | Remapped target entries | Terminal rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| execution_frozen | 555 | 459 | 0 | 0.0000 | 226.3656 | 0 | 0 |
| bafm_execution_immediate | 533 | 437 | 407 | 0.2000 | 276.5356 | 0 | 0 |
| bafm_execution | 524 | 428 | 397 | 0.2000 | 140.3082 | 0 | 0 |

- 3개 map cluster의 development 결과입니다. bootstrap 반복 횟수가 독립 환경 수를 늘리지 않습니다.
- distance95/time95 평균은 성공 episode에 조건부이며 paired 차이는 두 policy가 모두 성공한 pair에 조건부입니다. 실패 episode는 success/failure 표에서 제외하지 않습니다.
- execution KL bound의 reference는 safety mapping 후 broadened reference입니다. original checkpoint의 safe action marginal에 대한 KL은 별도로 보고하며 같은 bound를 주장하지 않습니다.
- execution probabilities와 KL은 belief state 및 sampled suffix context에 조건부입니다. reference가 suffix bank와 독립일 때 같은 belief에서 bank를 marginalize한 KL도 convexity bound를 따릅니다. 서로 다른 policy trajectory의 KL이나 장기 성능 보장은 아닙니다.
- snapshot certificate는 저장된 valid flag, digest 형식, propensity 및 actual action 일치를 검사했습니다. 전체 belief snapshot이 trace에 없으므로 occupancy map을 재구성한 독립 safety proof는 아닙니다.
- remapped target 수는 action-level fallback 발생 횟수와 다릅니다. 원래 frontier를 추출하지 않는 controller에서 fallback=False는 fallback probability mass가 0이라는 뜻이 아닙니다. mass가 기록되지 않은 trace에는 추정값을 만들지 않습니다.
- compute_seconds는 planning_seconds+adaptation_seconds이며 inference는 planning에 포함되므로 중복 합산하지 않습니다. GIF rendering은 평가 timing에서 제외됩니다.
- 동일 candidate count는 동일한 실제 계산 비용을 보장하지 않습니다. recorded compute와 inference latency를 함께 비교해야 합니다.
- Gaussian event와 suffix utility는 reward-model/proxy 가정에 의존합니다. conditional KL 검증은 coverage 또는 return 개선을 증명하지 않습니다.

[전체 JSON](assessment.json) · [episode CSV](episodes95.csv) · [summary CSV](summary95.csv) · [source SHA256](source_sha256.csv)

원본 결과는 수정하지 않았습니다. 모든 source hash를 읽기 전후 확인하고 새 output directory에만 저장했습니다.

[각 decision의 probability/KL audit](execution_decisions.csv)

[paired comparisons CSV](paired_comparisons.csv)
