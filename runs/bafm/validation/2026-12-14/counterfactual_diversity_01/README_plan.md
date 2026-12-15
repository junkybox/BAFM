# 환경 다양성 확대를 위한 Counterfactual predictor 학습 계획

기존 2026-10-22에 각각 독립 실행한 **training 5,000 episodes와 validation 500 episodes**를 재사용합니다. 새로운 training rollout 5,000개를 실행했다는 뜻이 아닙니다. Predictor는 development-map integration checkpoint를 이어받지 않고 새로 초기화하며, 학습은 **200 epochs 이상**으로 계획합니다.

| Partition | Episodes | Canonical layouts | Map files | 수집 상태 |
|---|---:|---:|---:|---|
| Train | 5,000 | 905 | 3603 | 기존 raw trajectory 재사용 |
| Validation | 500 | 100 | 397 | 기존 raw trajectory 재사용 |
| Test | 20 | 20 | 20 | 아직 실행하지 않은 classical rollout 계획 |

Map corpus 4,100개 파일의 SHA256이 기존 inventory와 일치합니다. maps_train 4,000개 파일은 1,005개의 canonical layout이며, original production split의 train 905 / validation 100 layout을 유지합니다. 이 두 partition의 exact D4 layout overlap은 0입니다. 전체 maps_train과 maps_test 사이에도 해당 exact layout overlap은 없습니다. 최초 8-map pilot의 validation 누수와 2026-10-22 production split은 서로 구별해야 합니다.

Source episode 5,500개의 config·summary·trace·GIF·기존 replay audit·최종 PNG 총 33,000개 파일을 hash했습니다. 총 609,245 decisions의 sequence, location continuity, distance, gain 부호, coverage와 summary를 검사했습니다. 기존 sensor replay audit 5,500개도 확인했습니다. **이번 plan 작성은 sensor replay를 새로 실행한 작업은 아닙니다.** 원본 GIF는 header와 bytes hash를 확인했으며 모든 frame을 다시 decoding한 것은 아닙니다.

Source train/validation의 같은 layout+trajectory hash 중복 episode 수는 각각 62 / 4입니다. episode들은 별도 seed로 수집됐지만 동일 layout과 유사 경로에서 나온 samples를 독립 환경으로 취급하면 안 됩니다. 각 source job의 실제 map/seed를 사용하고 fallback 역시 원래 partition 내부였는지 확인했습니다. samples.pt는 열지 않았습니다.

기존 evaluation 기록 111개를 확인한 결과 test indices 0..9는 이미 사용되었습니다. 과거 audit의 ‘5..99 untouched’ 표기는 현재 그대로 사용할 수 없습니다. 이번 test는 기존 사용 index와 canonical alias, train/validation overlap, near-match flag를 제외한 90개 후보에서 seed 20261214로 20개를 선택했습니다.

선택한 raw test indices: `[11, 14, 21, 24, 25, 26, 33, 44, 45, 48, 51, 52, 55, 56, 59, 68, 71, 75, 76, 91]`.

Test는 map당 classical rollout 한 번이며 seed는 `700000 + 선택 ordinal`, max_steps는 256, coverage target은 95%입니다. Fixed test start에서 deterministic classical trajectory를 다른 seed 이름으로 반복하여 독립 test를 부풀리지 않습니다. 새 test의 global map_id는 `1000000 + raw map_index`여서 maps_train index와 혼동하지 않습니다.

각 episode의 전체 decision 구간에서 최대 8개의 snapshot을 균등 선택합니다. Feedback lag는 4이며 episode 끝에서 lag를 확보하지 못하면 censored로 유지합니다. 마지막 즉시 실행 feedback은 계속 사용합니다. 모든 비교군은 동일 입력·같은 CNN·동일 model seed 초기화와 batch 순서를 사용합니다. Exact geometry bounds와 learned predictor의 역할을 구분하고, oracle는 optimizer나 checkpoint 선택에 사용하지 않습니다.

Near-match screen은 기존 32×32 shortlist와 128×128 D4 normalized IoU 검사(0.90 threshold)입니다. Generator lineage나 source-family 독립성을 완전히 증명하는 검사가 아닙니다. 실제 학습·새 test 완료 여부는 이후 status와 결과로 확인해야 합니다.

- [Episode job plan 및 source hash](plan.json)
- [재현 script](build_plan.py)

재현 시 기존 plan을 덮어쓰지 않도록 새로운 output 폴더를 지정합니다.

```bash
cd /home3/mjk/BAFM
/home3/mjk/anaconda3/envs/env_dare/bin/python -B \
  runs/bafm/validation/2026-12-14/counterfactual_diversity_01/build_plan.py \
  --output /tmp/bafm_diversity_plan_recheck
```
