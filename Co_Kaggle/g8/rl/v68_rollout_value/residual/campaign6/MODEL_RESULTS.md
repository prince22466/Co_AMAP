# C6: better at forecasting native returns, not ready to replace V68

The full exact model input/target archives, model and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign6/unpack_artifacts.py` before using data or model links or reproducing the runs. See [artifact manifest](artifacts.json).

**Decision: retain V68.** On six untouched competition-simulator case-days, the learned model predicted the cost of the action V68 actually took more accurately than three factual baselines in aggregate. It also ordered next-day alternatives better on this small panel. It did **not** reliably estimate how much a *different* action would save. The frozen safety rule made zero changes. This is a supervised afterstate/continuation model, not an RL policy or a leaderboard score.

## 1. What the model predicts

At one V68 decision, supply the observed building-wide context, room states, candidate commands, and the two native first-step thermal forecasts. A train-only linear ridge estimates measured first-step energy cost, carbon, and discomfort, then separately estimates each component's expected remaining value under unchanged V68. Their sum is the predicted absolute return. Compare two such predictions from the same state to rank two candidates. This is a model of *one changed action*, not a repeated override controller.

Fit: 10 development cases, 8,655 AHU observations sharing 1,664 normal building ticks. Holdout: 6 new case-days, 5,232 AHU observations sharing 986 distinct normal ticks, all within 1,974 pristine simulator steps. For causal validation, each holdout case supplied one prespecified matched state, two distinct candidate first actions, the unmodified V68 incumbent, and the same subsequent V68 controller (1,825 matched no-change control ticks). The six menus, **not** 5,232 rows or 18 pair comparisons, are the relevant independent decision units.

## 2. Factual forecast on untouched scenarios

Absolute error of the measured sum of weighted energy cost, carbon, and discomfort, in simulator accumulated-loss units; lower is better. Equal case, then tick, then focal AHU. Different lengths have different accumulated scales.

| Frozen predictor | Immediate step | 50 minutes | 4 hours | Fixed next-day 10:05 |
|---|---:|---:|---:|---:|
| Constant-rate factual baseline | .009956 | .091150 | .314971 | 1.001391 |
| Clock/schedule/weather only | .010148 | .092514 | .278327 | 1.195091 |
| Observed state/model context, no candidate action | .004151 | .037755 | .159527 | .615432 |
| **Full state, action and first afterstate** | **.003743** | **.033998** | **.148987** | **.564398** |

The full model's next-day component MAE was **.28914 energy / .36067 carbon / .05376 discomfort**, versus .31553 / .39504 / .05614 for the observed-only baseline. Its immediate component errors were .001384 / .002059 / .000914 versus .001729 / .002111 / .001056. This is an aggregate blind improvement, not uniformly better performance: on the two *unseen-layout, known-city* cases, next-day total MAE **worsened from .58228 to .70397**. For known-layout/unseen-city it fell .75943→.61742; for unseen layout and city it fell .50458→.37180. Two case-days per cohort are no generalization guarantee. In crossed development validation the action-aware model did not beat the constant or clock model on the prespecified component/horizon metric; see [development scorecard](DEVELOPMENT_MODEL.md).

## 3. Isolated candidate differences against matched simulator truth

Numeric MAE below is total action-difference error divided by each matched incumbent horizon total for measurement (not a decision input), then averaged. “Native numeric” is the original V68 scalar with train-only, zero-anchored nonnegative scale; V68 has no actual-cost component decomposition. The **raw native order** is always evaluated, even where that fitted scale is zero. Rank is pairwise within the three-way menu, with half credit for predicted ties; no replicates from training are included.

| Horizon | Zero-delta MAE | Native numeric MAE | Learned calibrated MAE | Raw native rank accuracy | Learned rank accuracy |
|---|---:|---:|---:|---:|---:|
| 50 minutes | .015738 | .021487 | **.014961** | 50.0% | 52.8% |
| 4 hours | **.002153** | .002814 | .057964 | 55.6% | 44.4% |
| Next day | **.000898** | **.000898** | .032054 | 50.0% | **75.0%** |

At next day, 13 right / 4 wrong / 1 tied versus native 9 right / 9 wrong, but the learned model's error on *amount saved* was **35.7× greater** than the native train-calibrated zero-delta scale. In absolute accumulated units the corresponding numeric MAEs were .04641 versus .001069. Calibrating the learned contrast helped substantially over its uncalibrated .32563 absolute MAE, but nowhere near enough. All 12 challenger and incumbent features passed the frozen geometric support screen; proximity in input space does not certify decision-value accuracy.

## 4. What actually happened when the means selected an action

| Next-day decision rule | Switches in 6 menus | Lower total | Material joint wins | Mean loss change vs V68 | Mean regret vs lowest measured menu loss |
|---|---:|---:|---:|---:|---:|
| Raw native (and emitted V68) | 0 | 0 | 0 | 0 | .000843 |
| Ungated learned mean (raw/calibrated chose same) | 3 | 2 | 0 | −.05223% | .000320 |
| Frozen safety-gated learned model | 0 | 0 | 0 | 0 | .000843 |
| Hindsight lowest total, not a deployable method | 3 | 3 | 0 | −.08425% | 0 |

Ungated mean component changes were **−.03668% energy cost, −.00426% carbon, −.01129% discomfort**, relative to matched total loss; these three changes sum to −.05223%. Mean measured electric + gas energy fell .01907 kWh. A favorable average hides case differences:

- **Known layout 1 / new Denver climate:** total −.2365%, but discomfort rose. First-opening maximum hot excursion rose .01508→.01532 K; small but inconsistent with the strict frozen no-regression criterion.
- **New layout 8 / Phoenix:** energy, carbon and discomfort fell; room-tail safety held. Loss fell .07891%, below the predeclared .1% materiality threshold for the endpoint.
- **New generated layout 904 / new Minneapolis climate:** energy, carbon and discomfort all rose slightly; total +.00204%, raw modeled energy +.00863 kWh.

Not even an omniscient selector among these twelve endpoint alternatives could produce one material joint win (lower energy and carbon, nonhigher discomfort, ≥.1% lower total), let alone two strict wins across unseen layouts. At 50 minutes and four hours there was one material joint state at each horizon, **neither** was full/opening-room-safe. A single five-minute action is compared with a roughly day-long total: this dilutes percentage effects, but the metric and guard were not changed after the fact. The uncovered menu cannot establish that V68 is optimal outside these candidates.

## 5. Reproduce / next discriminating experiment

[Model and acceptance protocol](MODEL_PROTOCOL.md) · [frozen development results](DEVELOPMENT_MODEL.md) · [full blind report](results/holdout_report.json). Model SHA-256 `1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1`. Blind factual stream SHA-256 `e1678aed91ccda3dc5cbed22b961b05b888f7c420919339f09e447a00103bfdd`; blind paired stream `72e4d5d0630d5eb64ef7ef24735256112164c74cbbcaad62a1c04416503ebf9c`. Both release phases preserve the complete exact pooled float64 feature/label arrays and paired receipts. Protocol, model, feature code, numeric scales, support and guard were frozen before any blind case collection. No production notebook or competition submission changed.

The new evidence supports short-step thermal afterstate features; it does not support subtracting two separately fitted long-horizon absolute forecasts as a reliable measure of a single intervention. A new experiment should collect **many more independent matched states and counterfactual action differences** across layouts/climates, learn the small *paired residual* directly alongside a factual forecast, and test a different fresh panel. A multi-action window has a different causal target and should get its own common-seed protocol. A controller claim still requires paired full 8,640-step deployment episodes, with no safety/resource regression.
