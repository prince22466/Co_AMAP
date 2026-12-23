The complete training dataset is [pairs.jsonl.gz](pairs.jsonl.gz). Run `python residual/campaign3/unpack_artifacts.py` from the directory containing train.py to restore and verify the original JSONL bytes.

# Ragged native room-state and action labels (Campaign3)

New locked case-days from [the manifest](../manifest.tsv), independently different dates from Campaign2. Every completed/zero-activation case appears below. The [collector](../README.md) defines the room masks, exact native uncertainty-corner features and 50-minute outcomes. All records use stock public training-simulator layouts, not hidden or generated buildings.

| Case | Building/weather | Role | Shared states | Retained alternatives | Heating / Cooling / Mixed |
|---|---|---|---:|---:|---:|
| zf11 | 1/fairbanks_1 | fit | 5 | 20 | 0 / 12 / 8 |
| za12 | 1/atlanta_2 | fit | 5 | 16 | 16 / 0 / 0 |
| zp15 | 1/phoenix_5 | fit | 0 | 0 | 0 / 0 / 0 |
| zf22 | 2/fairbanks_2 | fit | 5 | 16 | 16 / 0 / 0 |
| za23 | 2/atlanta_3 | fit | 5 | 20 | 0 / 20 / 0 |
| zp26 | 2/phoenix_6 | fit | 5 | 20 | 0 / 20 / 0 |
| zf44 | 4/fairbanks_4 | fit | 5 | 14 | 14 / 0 / 0 |
| za45 | 4/atlanta_5 | fit | 5 | 20 | 0 / 20 / 0 |
| zp48 | 4/phoenix_8 | fit | 5 | 20 | 0 / 20 / 0 |
| zf77 | 7/fairbanks_7 | fit | 5 | 15 | 15 / 0 / 0 |
| za78 | 7/atlanta_8 | fit | 5 | 14 | 14 / 0 / 0 |
| zp73 | 7/phoenix_3 | fit | 5 | 20 | 0 / 20 / 0 |
| zs18 | 1/singapore_8 | known layout, unseen city | 5 | 20 | 0 / 20 / 0 |
| zd28 | 2/denver_8 | known layout, unseen city | 5 | 15 | 15 / 0 / 0 |
| zu55 | 5/fairbanks_5 | unseen layout, known city | 5 | 15 | 15 / 0 / 0 |
| zp84 | 8/phoenix_4 | unseen layout, known city | 5 | 20 | 0 / 20 / 0 |
| zs54 | 5/singapore_4 | unseen layout and city | 5 | 20 | 0 / 20 / 0 |
| zd86 | 8/denver_6 | unseen layout and city | 5 | 20 | 8 / 12 / 0 |

**Train: 195 alternatives from 55 shared states.** 75 heating, 112 cooling, 8 mixed labels. Actual room counts per AHU: 6, 7, 9, 10. Total-lower alternatives: 53. Joint improvements: 30. Material joint alternatives (at least 0.1% total saving): 8 from 5 shared states across 4 layouts.

**Holdout: 110 alternatives from 30 shared states.** 38 heating, 72 cooling, 0 mixed labels. Actual room counts per AHU: 6, 9, 10. Total-lower alternatives: 31. Joint improvements: 17. Material joint alternatives (at least 0.1% total saving): 10 from 5 shared states across 2 layouts.

All 18 prespecified case receipts reconcile. 850 native no-change control ticks and 2,930 pristine parent gateway checks passed. 0 incumbent-identical commands and 0 duplicate challenger gateways remain explicitly logged as attempts. Every real row's native room arrays, shared incumbent room context, masks, thermal identities and scalar airflow/valve totals pass the separate zone audit.

See [all per-case receipts](receipts/), [capture summary](capture_summary.json) and [actual installed environment](environment.json). Counts and hindsight opportunities are not learned policy performance: the same shared baseline can appear in several alternative labels, and windows are only 50 minutes. These recordings cannot establish full-episode score improvement or opening-rebound safety.

Hindsight coverage caveat: of the ten held-out material joint alternatives, nine occur on unseen layout 8 and one on known layout 1. No sampled alternative on unseen layout 5 qualifies materially, so this panel alone cannot establish material across two unseen layouts even under perfect hindsight. The largest measured material option saves 12.418% of baseline total loss over its 50-minute window; this is not the achieved loss of a learned selector or full controller.
