# V72 original sequential filter + multi-slot daily trajectory experiment

**Independent result:** a small bounded 10-day clock-profile correction improves current count MAP/MAE over the actual old sequential model—not just over a weaker standalone static model. More interestingly, multi-slot trajectory similarity improves a separate, genuinely future 60-minute count forecast compared to matching only historical clock time. The current correction increases false same-total MAP switches, and trajectory weighting adds little to current estimates, so there is no unconditional controller/predictor replacement. Next focus: dedicated future count forecasting using causal trajectory matching with its own predicted aggregate total distribution. Existing arrival/reopening models and V73 controller unchanged.

## Procedure and integrity

9 new long FIT buildings from previous count experiment (54,432 decisions, 417,312 room-ticks), held whole climates. No earlier CAL or prior opened 3/4/6/6 test used as training. Original independently frozen historical sequential count filter (SHA `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938`) replayed unmodified and **read-only captured preconditioning factors** from its final present-count conditioning step. This is not a new static approximation. The original filter's lag state, thermal features, calibration and output are unchanged; optional correction is shadow-only. All54,432 FIT-factor decisions valid and parity with original posterior ≤3.33e−16. Root independently verified original noninstrumented and read-only-instrumented posterior/mean bit-identical.

Original current posterior already satisfies actual observed aggregate, so do not simply recondition its marginals. Instead apply an optional bounded log-probability tilt to original final present factors and condition **once**, preserving all physical/learned zero-support cells. At zero/missing-history correction directly return original posterior exactly; do not feed changed estimates back into independent frozen observer. Primary decoder is same historical constrained product-of-posterior-marginals MAP diagnostic (not a true joint posterior MAP of the whole sequential model); report also true conditional product-of-captured-factors MAP, a physically total-consistent decoder under its approximate factor model. Actual aggregate known for current [t−5,t) only.

History uses original inferred count distributions and public aggregate trajectory from past matching-day-type complete observed days. Clock5/10 use equal historical slots, trajectory5/10 use causal prefix Hellinger distances of categorical room histories, recent and cumulative aggregate-shape discrepancy, historical alignment offsets ±12/6/3 steps, recency/shift penalties. Mixture optimizer learns nonnegative strengths of clock, room/global, recent/long similarity and pooled-shape corrections on held-climate FIT conditional joint NLL. Similarity excludes current room target posterior; uses past through t−1 plus current observable aggregate, never current-day future samples or actual per-room occupancy. Missing/partial slots not fabricated. Zero-history day0 output exact baseline. Pseudocount independent of serialized padded category size to avoid any future aggregate-peak leakage. Learned trajectory mixture puts nearly all weight on pooled category shape, not individual room-relative terms.

Six new independent 21-calendar-day buildings, 36,288 decisions, 266,112 room-ticks, distinct layout/room maps/date/weather/regime. Two correlated room-day count amplitude scenarios, one correlated-shift, one shifted, mixed/stock guards. Exact corrected V71/current/t+2/hash integrity verified by root. All original factor captures valid and replay parity ≤3.33e−16. Model weights and predeclared nomination frozen before root released caches and labels; one scoring pass, no fresh retuning/selection. Model-only evaluation.

## Current count results

| Frozen model | Product-marginal joint MAP MAE | Occupied-only MAP MAE | Marginal count RPS | MAP count accuracy | Conditional factor-product joint MAP MAE |
|---|---:|---:|---:|---:|---:|
|Original frozen sequential|.152131|.55073|.135682|87.35%|.152289|
|Equal clock5 correction|.150147|.54597|.134687|87.50%|.150140|
|**Equal clock10 (pre-nominated)**|**.149599**|**.54482**|**.134350**|**87.55%**|**.149636**|
|Trajectory5 correction|.151673|.54983|.135124|87.39%|.151771|
|Trajectory10 correction|.151620|.54978|.134999|87.40%|.151680|
|Learned trajectory mixture|.151771|.55224|.134703|87.44%|.151944|

Nominated clock10 reduces original MAP MAE 1.66%, occupied-only MAE 1.07%, RPS .98%, positive-head-only MAP MAE .48219→.47417. Marginal expected count MAE .153732→.152781, median .148956→.147667. Same decoder comparison, so not an artifact of switching from old marginal-product to factor-product MAP. Nine-case held-climate FIT also favored clock10 .145824 vs original .148685 MAP MAE, trajectory10 .147506, learned mixture .147434; clock10 nomination made on FIT, not after fresh results.

|Prior completed observed weekdays| Original MAP MAE | Clock10 | Trajectory10 |
|---|---:|---:|---:|
|0|.15752|.15752|.15752|
|1|.15025|.15152|.15104|
|2–4|.20186|.19844|.20102|
|5–9|.16865|.16563|.16802|
|10+|.12325|.12076|.12276|

Small current gains appear after two prior workdays; first day no possible room history, day1 clock10 slightly worse MAP count but better RPS. Original strong current filter remains the temporal foundation. Errors by elapsed age vary with true occupancy/regime proportions; raw age improvement itself is not evidence of learning.

|Family|Original MAP MAE|Clock10|Trajectory10|
|---|---:|---:|---:|
|Correlated (2)|.16687|.16462|.16678|
|Correlated shift|.08787|.08399|.08650|
|Shift|.19027|.18498|.18824|
|Mixed|.21178|.21041|.21244|
|Stock randomized|.08159|.08177|.08159|

Clock10 improves four recurring families, slight stock regression. All models exact product-MAP aggregate sum on **36,288/36,288** decisions; all posterior expected totals conserved (clock10 total absolute aggregate error ~2.95e−12 across all decisions). Full support, no correction fallback needed; 10,611 decisions actually corrected (nonzero total + supported history).

Vacancy matched native 627 true/703 calls for original and clock10; native703/703. Positive-head top10% rank original7805/8392, clock10 7804/8392. Top5/20% and per-stage support in records. These are retrospective fixed-coverage diagnostics, not deployable threshold changes. At same positive aggregate, only12 actual changed-room event ticks,24 truly changed room-ticks; both old and clock10 detect *any* MAP change on2/12, old detects1/24 actual changed rooms, clock10 0/24. Changed-room count MAE both1.4583. False MAP switches when actual total+room counts unchanged increase **1399→1507 /9360** (14.95%→16.10%). This tradeoff prevents declaring unconditional improvement; sequential transition consistency and room evidence need refinement.

## Genuinely future 60-minute count forecast

Separate diagnostic motivated by using today's earlier occupancy trajectory to forecast later counts. At decision t predict count for observed interval of future decision t+12 (60 minutes ahead). Query completed historical day target slot, using strictly preceding current-day inferred trajectory plus current **observed** aggregate. No actual future aggregate, sensor, unknown room labels, or midnight-crossing query. Model predicts marginal future count distribution, not forced future joint total; no current tilt training or controller decisions involved. Compare two fixed clock histories and two fixed similarity modes on identical common history support—no fresh rule selection, no learned future-weight refit.

| Historical predictor | Common support | Modal count MAE | Posterior mean MAE | Median MAE | Occupied modal MAE | RPS |
|---|---:|---:|---:|---:|---:|---:|
|Clock5|230,208|.248132|.253434|.243293|.904151|.182755|
|Clock10|230,208|.242628|.251709|.238146|.907710|.176922|
|Trajectory5|230,208|.243284|.257238|.238319|.912124|.177102|
|Trajectory10|230,208|**.234822**|.253467|**.231152**|**.889746**|**.170960**|

Trajectory10 vs clock10 reduces modal count MAE **3.22%**, median MAE 2.94%, occupied-only modal MAE 1.98%, RPS **3.37%**, while expected-count MAE rises .7%. On nine long FIT development cases, same comparative diagnostic 361,008 room-ticks, modal .251787→.241518, RPS .184597→.176476. This is fresh evidence trajectory matching improves **future counts**, not just actual historical true-label correlations. Future 60-minute projection was a predeclared separate diagnostic, no claim of improved existing first-arrival/return heads or future aggregate forecast.

|Prior observed weekdays|Common room-ticks|Clock10 modal MAE/RPS|Trajectory10 modal MAE/RPS|
|---|---:|---:|---:|
|0|0|unavailable|unavailable|
|1|9,020|.43736/.41091|.43060/.35978|
|2–4|36,432|.31297/.22931|.31632/.22397|
|5–9|72,864|.26434/.18919|.25596/.18462|
|10+|111,892|.18989/.13302|.17874/.12958|

After ≥10 prior weekdays, occupied modal MAE .97623→.90890. First observed day has no historical query support; one prior day improves RPS but occupied-only modal worsens. Improvement primarily longer-history and not universal (mixed family forecast modal .27332→.27610/RPS .19372→.19660 worse; ordinary stock future modal .26261→.24186 and RPS .18504→.16883 improve). Individual profiles/shifts are learned from noisy frozen inferred counts, not true-room labels; no claim exact schedule or real-world generalization.

## Next recommended work (not performed/tuned here)

Keep original sequential model as base. Clock10 shadow correction shows a small reproducible count gain but needs fewer false temporal assignment switches before deployment. For future prediction, train trajectory weighting explicitly on causal **future** count targets for 15/30/60 minutes using new independent FIT, not current posterior NLL or opened test. Predict public future aggregate headcount distribution from observed aggregate history/forecastable schedule; only condition joint future counts on predicted total distribution or leave future forecast unconditional—never true future total. Explicitly model occupancy event transitions/uncertainty and evaluate cold-start and transfers. Continue to hold whole buildings/climates independently. No controller-performance claims.

## Archived evidence

`original_plan.json`, `original_freeze.json`, `original_fit_receipt.json`, `original_factor_verification.json`, `original_development_summary.json`, and `original_fresh.json` preserve the original aggregate records and model/factor/data hashes. The original weights and nomination are in the parent directory. These records were frozen before the independent release; this directory's portable research driver uses equivalent formulas and a narrower loader, not the original script's path-dependent checksum. No raw NPZ, labels, or per-row predictions are included. See the parent README for the build and runtime parity.
