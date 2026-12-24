# Campaign 6 — measured data and evidence

The full exact model input/target archives, model and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign6/unpack_artifacts.py` before using data or model links or reproducing the runs. See [artifact manifest](artifacts.json).

This is the data report, **not** a learned model performance claim. The
forecasts are from native V68. All reported costs are actual outcomes of
the pinned competition simulator (not physical-building telemetry or
hidden competition results).

## Development collection (locked before model training)

All 10 prespecified case-days independently verified: eight stock building
scenarios, plus two separate official generator development layouts 701
and 702. A resumed run after a compute-session interruption reused only the
verified completed case; incomplete attempts were preserved but not reused,
counted, replaced, or selected by results. No previous held-out data entered
the development model. The recorded native candidate projection and pristine
V68 gateway action are exact, and all source files, first forecast equations
and actual measured Bellman component sums were independently reconciled.

| Case | Factual normal candidate rows | Distinct building decision ticks | Actual first-action alternatives |
|---|---:|---:|---:|
| vf11 | 443 | 146 | 2 |
| va12 | 333 | 119 | 2 |
| vf22 | 1,642 | 200 | 0 |
| vp26 | 1,263 | 161 | 2 |
| va45 | 733 | 164 | 0 |
| vp48 | 870 | 156 | 2 |
| vf77 | 637 | 199 | 2 |
| vp73 | 336 | 170 | 0 |
| vg13 | 1,816 | 192 | 2 |
| vg24 | 582 | 157 | 0 |
| **Total** | **8,655** | **1,664** | **12** |

Pristine native action checks: 3,300; matched no-change fork ticks:
1,769 across six prospectively sampled states. The 8,655 labels have
overlapping horizons and some share a building tick across AHUs.
They are **not** 8,655 statistically independent buildings/cases.
Training weights account for this correlation structure. No action
selection was based on a realized outcome.

### Forecast afterstate alignment

On all native factual observations the first-corner-average predicted
temperature has focal-zone gateway-sensor MAE 0.04906 K at the next call
and 0.02514 K at the following call. This is native forecast evidence,
not a new learned transition model.

The 12 randomly selected paired alternatives give 114 focal-zone
temperature contrasts. The *actual* gateway sensor contrast is zero
at t+1, consistent with the V68 documented command delay. For t+2 the
native first-advance forecast contrast has **0.019446 K MAE**, compared
with **0.374765 K MAE** for a zero contrast predictor (94.81% lower).
This confirms useful forecast-domain action-response information on
these development examples, not identification of latent building state
or proof of counterfactual long-return rank. Both actual following
sensor observations are audit-only and excluded from every training input.

### Measured pair headroom, before any learned selector

| Horizon | Lower total loss | Joint weighted cost/carbon lower, discomfort no higher | Joint ≥0.1% material |
|---|---:|---:|---:|
| 50 min | 2/12 | 0/12 | 0 |
| 4 h | 5/12 | 2/12 | 2 (one state/layout) |
| Fixed next-day 10:05 | 7/12 | 3/12 | 1 (one state/layout) |

Only one material fixed-endpoint alternative meets the additional
full-window and first-opening-hour cold/hot room-count and worst-room
comfort gate. The criterion remains strict; a weighted comfort decrease
is not sufficient if a vulnerable room worsens.

- Atlanta layout1 randomly selected `sat_287`: measured total loss
  +3.289% over 50 minutes, **−1.3546%** through next-day 10:05,
  with all three weighted terms lower in the longer window. Electric
  plus gas consumption falls 0.8251 kWh. Occupied cold room-steps
  3→2, hot 8→7, both worst excursions and next-opening hour no worse.
- Fairbanks layout1 `coast_off`: apparent −0.2415% total at 50 minutes
  becomes +17.01% through next-day 10:05, cold occupied room-steps
  rise 28→77. Both actual reversals show that short-only labels can
  be misleading even when the local thermal forecast is accurate.

These are prospective **development** samples of existing V68 legal
alternatives, not successes attributed to the learned score. See
[data coverage](data/train/coverage_report.json) for every measured
contrast, strict safety and raw energy diagnostic.

## Reproducible evidence

[Development summary](data/train/summary.json),
[raw causal-source index](data/train/raw_factual_index.json),
[trace compression checks](data/train/trace_artifacts.json), canonical
paired measurements, and exact float64 [feature archive manifest](data/train/factual_features_manifest.json)
preserve the actual model training records, measured targets and
underlying audit evidence. The original full repeated factual JSONL
is 216,490,620 bytes, SHA-256
`05a4b56197080d0ae72596381c24af5f4674756a781dca7e7d552b3b43800e37`.
It can be regenerated with the pinned manifest and collector; the
transformed exact float64 learner arrays are 8,655×243 and 8,655×4×3.
The transformed archive is not claimed to reconstruct unpooled raw inputs.
The trace artifacts and generator receipts remain separately verifiable.

The model was frozen before any blind case launch; its SHA-256
`1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1`
is bound to the prospective blind phase. No model selection or training
is performed using the later six blind case-days.

## Frozen independent collection

All six prespecified independent held-out case-days independently verified
after freeze, including new official generated geometry seed 904 in
Minneapolis (never-fit). Canonical holdout model evaluation used the
same frozen digest, without refitting.

| Case | Factual normal candidate rows | Distinct building decision ticks | Actual first-action alternatives |
|---|---:|---:|---:|
| vk17 | 296 | 116 | 2 |
| vk76 | 615 | 165 | 2 |
| vu55 | 1,436 | 199 | 2 |
| vu84 | 262 | 111 | 2 |
| vd53 | 1,518 | 196 | 2 |
| vg94 | 1,105 | 199 | 2 |
| **Total** | **5,232** | **986** | **12** |

Exactly 1,974 pristine native action checks and 1,825 matched no-change
control ticks. All 12 actual alternatives are prospectively sampled.
The measured candidate-versus-native temperature contrast again is zero
at t+1. At t+2, across 110 focal-zone contrasts, native forecast contrast
MAE is **0.023330 K** vs **0.256089 K** for zero difference (90.89% lower).
On native factual observations the forecast corner-average MAE is
0.04263 K at t+1 and 0.02819 K at t+2. These are gateway sensor audits,
not physical latent-state measurements or learned model improvements.

| Horizon | Lower total loss | Joint weighted cost/carbon lower, discomfort no higher | Joint ≥0.1% material |
|---|---:|---:|---:|
| 50 min | 5/12 | 1/12 | 1 |
| 4 h | 4/12 | 2/12 | 1 |
| Fixed next-day 10:05 | 5/12 | 1/12 | **0** |

Even hindsight cannot choose a material long-return joint winner on these
six sampled states. The one joint endpoint alternative is below the
predeclared material threshold. This does not establish that V68 is
globally optimal; it demonstrates sparse action-value headroom under
this particular single-first-action sampling and long denominator.
See [blind data coverage](data/holdout/coverage_report.json).

The [blind raw factual index](data/holdout/raw_factual_index.json) records
the original full causal feature stream: 125,962,844 bytes, SHA-256
`e1678aed91ccda3dc5cbed22b961b05b888f7c420919339f09e447a00103bfdd`.
The actual exact transformed float64 arrays are 5,232×243 and
5,232×4×3, with measured target masks and full row order. The
[data-only release audit](data/holdout/release_audit.json) reconciles each
of 20,928 target heads (including unavailable-horizon masks) and every
paired measurement, 24 gzip/raw trace identities and the bound frozen
model digest. The development counterpart verifies 34,620 heads,
40 trace artifacts, 12 alternatives and all 8,655 rows.
