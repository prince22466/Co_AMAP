# Round 4 — joint room/AHU allocation and recovery

8% target relative to V81 0.005511301: **0.005070397**. Best measured complete matched run lp_open_risk_4109 **0.005357665** (2.788% lower than V81). Confidence-guarded previous winner 0.005363472. Same-building calibrated models are marked in receipts and do not establish clean transfer.

Best new/guarded non-ROM and non-branch-trained full run: **lp_open_risk_4109 0.005357665** (2.788% lower than V81; peak 0.219 K). This remains same development scenario evidence, not an independent competition result.

## Physical closed-loop comparisons (Singapore 7, identical 4,109 ticks)

|Run|Loss|Energy|Carbon|Discomfort|Peak K|Change vs V81|
|---|---:|---:|---:|---:|---:|---:|
|lp_open_risk_4109|0.005357665|0.004312662|0.001022845|0.000022158|0.219|-2.788%|
|V84_tier_calibrated|0.005360546|0.004304698|0.001020907|0.000034940|0.331|-2.735%|
|macro_priority_close_4109|0.005360582|0.004315815|0.001023409|0.000021358|0.239|-2.735%|
|lp_open_native_4109|0.005362524|0.004316383|0.001023653|0.000022488|0.253|-2.700%|
|V84_guard|0.005363472|0.004318299|0.001024104|0.000021069|0.269|-2.682%|
|macro_adaptive_latched_4109|0.005365016|0.004316027|0.001023278|0.000025711|0.390|-2.654%|
|econ_latched_strict_4109|0.005368894|0.004314834|0.001022949|0.000031110|0.672|-2.584%|
|macro_learned_4109|0.005375671|0.004316994|0.001023547|0.000035131|0.606|-2.461%|
|native_complete_latch_4109|0.005420853|0.004365326|0.001034641|0.000020886|0.239|-1.641%|
|macro_complete_latch_4109|0.005422537|0.004366051|0.001034757|0.000021729|0.479|-1.611%|
|econ_combo_native_4109|0.005467905|0.004283343|0.001015491|0.000169070|1.479|-0.787%|
|V81|0.005511301|0.004340492|0.001029234|0.000141575|0.564|+0.000%|

## Why broad core-hour changes are hard
The actual previous confidence-guarded ledger has 75.28% weighted energy/carbon in core hours, 8.50% opening, 16.05% closing and 0.17% night. Opening/closing alone would require 22.35% net reduction to meet the target at unchanged discomfort; core only 7.29%. In matched first 864, the native/guard already used min fan pressure and max recirculation 100% of core on intervals, and 285 K supply 99.12%. Most nonfloor core rooms (occupied or not) measured around 296.975 K, very close to the high edge. Legal minimum 10% damper and 200 Pa running pressure and maximum 70% recirculation were preserved; no floor relaxation was used.

## Multi-step designs
1. Linear room heat-service optimizer separates thermal cooling q from actual actuator combination. For fixed run/SAT/pressure, temperatures depend affinely on q; linear constraints enforce comfort, damper floor, max flow and shared capacity. Candidate vs fixed native first command uses the same tail menu. Native and ROM core strict LP initially produced zero selected changes. Soft expected person-weighted loss was tested separately.
2. Opening planner controls each room at each forecast step and optimizes delay/pressure through post-opening recovery. Variants with full-building ROM, economizer stages or expanded metadata-legal pressure are explicitly experimental. No new heating service is permitted.
3. Economic allocation minimizes candidate physical energy plus expected discomfort and future recovery. More aggressive continuous release had a long false-vacancy excursion on the expanded run; it is not promoted. Bounded macro interventions and measured thermal recovery latch are separate safety research. Thermal error quantile memory updates only on factual matured t+2 temperature feedback.

## Four-arm causal recovery test
A common default continuation and new planner were applied to both exact native and cheaper initial four-step states. Native prefix and cheap prefix are byte-identical across their paired tails. `fourarm_factorial.csv` records the difference-in-differences and separates prefix state from the strength of the continuation policy. The aggressive first experiments showed closing savings in two selected states but opening harm; the first soft LP recovery policy made some default tails worse.

## Matched candidate bank
`branch_bank.csv` reports selected high-cost states and measured actual interventions under identical incumbent recovery, across 1/4/6/12/24/36-step horizons; the same-state aggregate effects are not whole-episode savings. Building/room risk is inferred only from observable public state. If contextual selector trained, its grouped leave-day-out results are development evidence, not independent climate generalization.

## Offline oracle and safety
Oracle diagnostic rows are marked separate and never counted as causal full scores. They supply actual current/future occupancy only to diagnostic actor, not intended live submission. Raw room occupancy and sensor readings remain evaluator-private. No repository code, PR or Kaggle submission changed. All runs obey authorized 10:07:39–11:07:39 UTC window.

## Decision recommendation
Do not promote a same-building calibrated candidate or a regression merely because it matches an offline teacher. The room-first allocator must be combined with reliable arrival uncertainty, thermal-state estimation and actual closed-loop continuation tests. Report all prefix comparisons at the identical matched step count. The 8% target is not demonstrated unless a complete causal measured run reaches it.

## Retrospective teacher versus deployable controller
The best three-day hindsight command schedule was 0.005137325 against V81 0.005689267. That is a 9.70% retrospective reduction, not a causal two-week score. In the first 864 matched steps, its opening loss was approximately 0.24396 summed vs 0.46424 guarded, and closing 0.55178 vs 0.70452; core was worse (3.63535 vs 3.55667). It delayed or skipped many AHUs at opening and avoided cooling rooms that would not be occupied, using information unavailable at deployment. Thus the useful lesson is room-specific marginal service and recovery, not hardcoding those command vectors.
The actual flow sensor responds at request t+1 and the transition temperature arrives at t+2; align learned feedback accordingly. The new multiscale ROM achieved 0.007712 K held-out-path and 0.083789 K held-out-day3 MAE under the selected same-building fit; this deterioration by day is evidence that the controller still needs reliable online thermal prediction.
- OFFLINE ORACLE oracle_dynamic_864: 0.005692816 first-864, +3.922% vs guard; research-only.
- OFFLINE ORACLE oracle_econ_864: 0.005489791 first-864, +0.215% vs guard; research-only.

### Selected 36-step intervention arms
|Variant|States|Wins|Summed loss delta|Worst delta|
|---|---:|---:|---:|---:|
|economic_relaxed|18|14|-0.088071|0.001255|
|economic_joint|18|16|-0.085884|0.004841|
|economic_room|18|16|-0.076301|0.007166|
|room_light|18|14|-0.050421|0.007340|
|room_medium|18|10|-0.012905|0.016680|
|room_strong|18|8|0.041856|0.024229|

### Opening comparisons (36-step actual simulator tails)
|Variant|States|Wins|Summed loss delta|
|---|---:|---:|---:|
|native_lp|4|4|-0.004458|
|high_pressure|4|4|-0.004447|
|combined_free|4|4|-0.004294|
|rom_lp|4|4|-0.004279|
|rom_soft|4|3|-0.003832|
|free_economizer|4|2|0.000026|

### Independent building smoke test (Singapore 6, 864 ticks)
|Run|Loss|Discomfort|Peak K|
|---|---:|---:|---:|
|V81|0.003774959|0.000156323|0.857|
|V84_guard|0.003769190|0.000157086|0.865|
|holdout_lp_open_risk_864|0.003764547|0.000157086|0.865|
|holdout_macro_complete_latch_864|0.003944350|0.000237791|1.016|
|holdout_macro_priority_close_864|0.003842821|0.000235338|1.081|
This short same-climate test is not a full held-out climate acceptance test.

## Novel candidate generation: learned trajectory motifs
Rather than fit a deterministic equation to teacher commands, learn a diverse public-state-conditioned library of four-step room/AHU command edits. The archive is split by source families and day. Timing, weekday, relative schedule and recent aggregate headcount are context; no actual loss or hidden room occupancy is allowed in the runtime query. These are command-coverage diagnostics only, not a simulator loss result.
|Model|Held-out favorable windows|Native zero-edit MAE|Motif menu MAE|Equal-budget repeat MAE|Better than zero|
|---|---:|---:|---:|---:|---:|
|trajectory_motif|654|0.1554|0.1742|0.1611|52.9%|
|trajectory_motif_v2|654|0.1554|0.1442|0.1402|60.1%|
|trajectory_motif_v3|654|0.1554|0.1434|0.1428|66.8%|
