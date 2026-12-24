# Active-development and untouched random-test native labels

All 22 case-days below were in the [locked manifest](../manifest.tsv) before acquisition outcomes. Public-procedure generated layouts use organizer defaults and fixed seeds; the [generation receipts](../generation/generated_scenarios.json) pin independently reproduced config/array hashes. They are additional local research buildings, not hidden evaluator buildings. Source of each case is explicit. No generated test layout was fitted during this acquisition.

| Case | Building/weather | Role | Source | Shared states (active/random) | Retained alternatives |
|---|---|---|---|---:|---:|
| af11 | 1/fairbanks_1 | fit | stock | 5 (3/2) | 20 |
| aa12 | 1/atlanta_2 | fit | stock | 5 (3/2) | 20 |
| ap26 | 2/phoenix_6 | fit | stock | 5 (3/2) | 20 |
| af22 | 2/fairbanks_2 | fit | stock | 5 (3/2) | 19 |
| aa45 | 4/atlanta_5 | fit | stock | 5 (3/2) | 20 |
| ap48 | 4/phoenix_8 | fit | stock | 5 (3/2) | 20 |
| af77 | 7/fairbanks_7 | fit | stock | 5 (3/2) | 15 |
| aa78 | 7/atlanta_8 | fit | stock | 5 (3/2) | 16 |
| gf13 | building_0701/fairbanks_3 | fit | official_generated | 5 (3/2) | 19 |
| gp12 | building_0701/phoenix_2 | fit | official_generated | 5 (3/2) | 20 |
| ga24 | building_0702/atlanta_4 | fit | official_generated | 5 (3/2) | 18 |
| gp27 | building_0702/phoenix_7 | fit | official_generated | 5 (3/2) | 20 |
| ak18 | 1/singapore_8 | known layout, unseen city | stock | 4 (0/4) | 16 |
| ak28 | 2/denver_8 | known layout, unseen city | stock | 4 (0/4) | 12 |
| au55 | 5/fairbanks_5 | unseen layout, known city | stock | 4 (0/4) | 12 |
| au84 | 8/phoenix_4 | unseen layout, known city | stock | 4 (0/4) | 16 |
| as54 | 5/singapore_4 | unseen layout and city | stock | 4 (0/4) | 16 |
| ad86 | 8/denver_6 | unseen layout and city | stock | 4 (0/4) | 13 |
| gm11 | building_0801/minneapolis_1 | unseen layout and city | official_generated | 4 (0/4) | 15 |
| gd14 | building_0801/denver_4 | unseen layout and city | official_generated | 4 (0/4) | 12 |
| gm22 | building_0802/minneapolis_2 | unseen layout and city | official_generated | 4 (0/4) | 14 |
| gs25 | building_0802/singapore_5 | unseen layout and city | official_generated | 4 (0/4) | 16 |

**Train: 227 alternatives from 60 shared states.** 49 heat, 162 cool, 16 mixed; 77 on official-procedure generated layouts. Hindsight total-lower alternatives: 60. Joint improvements: 48. Material joint options: 26 across 11 shared states.

**Holdout: 142 alternatives from 40 shared states.** 66 heat, 72 cool, 4 mixed; 57 on official-procedure generated layouts. Hindsight total-lower alternatives: 38. Joint improvements: 20. Material joint options: 6 across 4 shared states.

### Development acquisition diagnostic

- active_probability: 137 real alternatives, 36 states; 9 material alternatives across 4 states.
- random_coverage: 90 real alternatives, 24 states; 17 material alternatives across 7 states.

These counts are descriptive, **not an unbiased treatment comparison**. Active/coverage states have different state-dependent acceptance, quotas and candidate sampling. Full-menu classifier probabilities are frozen heuristic collection preferences, not safe control probabilities. Acquisition metadata is kept separately from allowable predictive features.

- Held-out stock: 85 alternatives, 24 states, 1 material options across 1 states and 1 layouts.
- Held-out official_generated: 57 alternatives, 16 states, 5 material options across 3 states and 2 layouts.

All preset cases reconciled, 1,000 matched no-change control ticks and 3,590 pristine parent action checks passed. 0 incumbent-identical and 0 duplicate challenger gateways are logged as attempts, not false labels. Every state and row has full eligible proposal-menu score provenance and room-array checks.

See the [case receipts](receipts/), [capture summary](capture_summary.json), [actual runtime environment](environment.json), and [collector methods](../README.md). These are correlated 50-minute first-action native counterfactuals, not full control episodes. The independent [long followthrough plan](../followthrough_plan.tsv) and [separate au55 replay](../followthrough/) are not part of this dataset; two generated followthrough cases remain unmeasured. No test outcome is an acquisition or training input.
