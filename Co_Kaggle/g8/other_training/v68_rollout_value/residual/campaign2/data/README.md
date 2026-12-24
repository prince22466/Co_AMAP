# Common-state real 50-minute training and held-out labels

All cases below were fixed in the [campaign manifest](../manifest.tsv) before collection. Every zero-action case is retained. The collection procedure and feature schema are in [the campaign README](../README.md); see [the per-state and per-candidate receipts](receipts/) and [runtime dependency snapshot](environment.json).

| Case | Building/weather | Role | Shared states | Retained alternatives | Heating / Cooling / Mixed |
|---|---|---|---:|---:|---:|
| cf11 | 1/fairbanks_1 | fit | 3 | 12 | 0 / 4 / 8 |
| ca12 | 1/atlanta_2 | fit | 3 | 12 | 0 / 12 / 0 |
| cp15 | 1/phoenix_5 | fit | 3 | 12 | 0 / 12 / 0 |
| cf22 | 2/fairbanks_2 | fit | 3 | 10 | 10 / 0 / 0 |
| ca23 | 2/atlanta_3 | fit | 3 | 12 | 0 / 12 / 0 |
| cp26 | 2/phoenix_6 | fit | 3 | 12 | 0 / 12 / 0 |
| cf44 | 4/fairbanks_4 | fit | 3 | 10 | 10 / 0 / 0 |
| ca45 | 4/atlanta_5 | fit | 3 | 12 | 0 / 12 / 0 |
| cp48 | 4/phoenix_8 | fit | 3 | 12 | 0 / 12 / 0 |
| cf77 | 7/fairbanks_7 | fit | 3 | 9 | 9 / 0 / 0 |
| ca78 | 7/atlanta_8 | fit | 3 | 8 | 8 / 0 / 0 |
| cp73 | 7/phoenix_3 | fit | 3 | 12 | 0 / 12 / 0 |
| ks18 | 1/singapore_8 | known layout, unseen city | 3 | 12 | 0 / 12 / 0 |
| kd28 | 2/denver_8 | known layout, unseen city | 3 | 11 | 7 / 4 / 0 |
| uf55 | 5/fairbanks_5 | unseen layout, known city | 3 | 9 | 9 / 0 / 0 |
| up84 | 8/phoenix_4 | unseen layout, known city | 3 | 12 | 0 / 12 / 0 |
| us54 | 5/singapore_4 | unseen layout and city | 3 | 12 | 0 / 12 / 0 |
| ud86 | 8/denver_6 | unseen layout and city | 3 | 10 | 10 / 0 / 0 |

**Train: 133 alternatives from 36 shared states.** 37 heating, 88 cooling and 8 mixed labels. Hindsight total-lower alternatives: 35. Joint energy/carbon-down/discomfort-no-worse alternatives: 22. Material joint alternatives (at least 0.1% total saving): 16 across 9 shared states.

**Holdout: 66 alternatives from 18 shared states.** 26 heating, 40 cooling and 0 mixed labels. Hindsight total-lower alternatives: 13. Joint energy/carbon-down/discomfort-no-worse alternatives: 9. Material joint alternatives (at least 0.1% total saving): 6 across 4 shared states.

All 18 prespecified case receipts reconcile. 540 native no-change control ticks and 2,094 pristine parent gateway checks passed. 0 incumbent-identical commands and 0 duplicate challenger gateway commands remain explicitly logged as attempts, not mislabeled as new distinct outcomes.

The count of native control ticks is per shared state, not per alternative. Several labels share one physical control trajectory and one building/date; they are correlated. Training/evaluation should group by state and case rather than treating each label as a separate building. These numbers measure oracle headroom of sampled first actions, not cumulative episode savings or model improvements. No 4-hour/next-opening labels, full-episode results, or promotion claim.

The held-out material joint options cover one known-layout/new-city heating state, two unseen-layout/new-city Singapore cooling states, and one unseen-layout/new-city Denver heating state, across layouts 2, 5 and 8. None qualified materially in the unseen-layout/known-city cohort. The largest measured held-out material total saving among these sampled alternatives is 3.86% over a single 50-minute window. These are hindsight oracle opportunities, never controller choices or selection rules.
