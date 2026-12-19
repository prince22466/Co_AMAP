# Selective first-morning preheat (research only)

The earlier P24 proxy held peak heating rate constant across 12 five-minute stages. The resulting B2 forecast was too warm to trigger any action. This experiment separates **which rooms are at risk** from **which commands can help them**. It does not modify the P23 or P24 production actor.

| Arm | How it selects rooms | What changes |
|---|---|---|
| Area lead | Up to four cold rooms ranked by visible room area × temperature deficit, no model of arrival risk | Up to 1.50 K of lower-target bias relative to the predicted idle temperature in each of four lead decisions. May wake a handler. Returns to stock at ordinary preheat. |
| Staged piggyback | Up to four cold rooms ranked by the B1/B4 donor-fitted point forecast. The requested finish must be more than 1 K below the comfort floor. | 0.20–0.85 K of early lower-target bias, only on handlers P23 would already run. During existing ordinary preheat ramps, a capped 0.45 K upward target bias for selected rooms that are still cold, never above the comfort floor. No flush override. |
| Fixed-air hook | Same model and cohort rule as staged piggyback | Valve-only pulse preserving fan, damper, SAT and recirculation commands. Included as an isolated mechanism check, not a scored controller result unless separately exercised. |

Cold means outside is at least 8 K below the occupied floor and a room is more than 2 K below it at selection. The room cohort is fixed at the first qualifying 04:40 decision. Forecast input uses the current lagged VAV reading, four steps of observed drift, current outside temperature and the zone-map area only. The model predicts what **unchanged P23** would do, not the result of the intervention. Controller actuation uses P23 temperature/idle estimates and P23's normal bounds, including the shared pump conversion. The early target bias is bounded relative to the idle estimate; it is not a bound on the difference from the original thermostat target.

The staged arm changes both the predictor and the actuation schedule relative to area lead, so their score difference is **not** a predictor-only ablation. Both arms permit changes only during the first lead/recovery (last possible intervention at the 06:00 score boundary); they run the unmodified occupied controller and no new lead commands on the following mornings. The observed building, schedules and controller states can naturally remain different after the intervention. The actor is research-only because calendar date is not provided by the clock encoding, weekday/hour alignment and the one-hour lookahead were verified for these two development cases only, and state and action limits have not been independently replayed on holdouts.

From the repo root, after preparing the competition simulator:

```bash
module=Co_Kaggle.g8.rl.p24.research
python -m "$module.early_recovery.evaluate" --case b2 --arm candidate \
  --actor "$module.recovery.selective_policy:load_piggyback_actor" \
  --seed 184271 --capture-steps --out b2-staged-piggyback.json
python -m "$module.early_recovery.evaluate" --case b2 --arm candidate \
  --actor "$module.recovery.selective_policy:load_area_lead_actor" \
  --seed 184271 --capture-steps --out b2-area-lead.json
python -m unittest "$module.recovery.test_selective_policy" "$module.recovery.test_staged_forecast"
```

Repeat for B7 with the same seed pair, and compare with P20/P23 using the early-recovery runner. Report weighted energy and carbon separately, actual modeled energy meters, occupied comfort including the first reward edge, and storage through subsequent occupancy. A hotter terminal state is not a substitute for meeting the energy/carbon gate.
