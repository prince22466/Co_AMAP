# V60–V62: independent V53 candidates

The reference is the exact exported **V53** notebook, not a reconstruction of P23.
Each notebook includes the unmodified V53 controller cell followed by one overlay.
The unchanged Kaggle gateway then instantiates that notebook's own policy. The
candidates are not stacked, and none has been submitted.

| Candidate | What changes | When it falls back to V53 |
|---|---|---|
| V60 | After a normal occupied decision, attempt a bounded fan-pressure trim with compensating dampers. Airflow is checked per room, and recirculation, valves, supply setpoint, mode, and boiler commands stay unchanged. | No feasible same-service allocation or no positive modeled energy-cost and carbon margin. |
| V61 | During the final 15 minutes before verified opening, move a small amount of existing reheat between two rooms on one already-running AHU, at most once per AHU per morning. Hold valve sum and peak, airflow, and boiler commands; screen the pair using measured airflow and bounded mixed-air estimates. The reported AHU supply temperature is a setpoint echo, not measured delivered air. | Missing or disagreeing measurements, no robust arrival miss, or forecast reserve/headroom insufficient; no new fan/heat start. |
| V62 | In normal occupied heating, compare the already-generated V53 candidates at matched measured-tank scenarios. A substitute must reduce modeled energy cost and carbon without worse per-room comfort or terminal heating shortfall, with no modeled fresh-air decrease or added water request. The shared pump command is protected by holding the current peak valve, and modeled gas cost does not count unserved coil heat as savings. | Unknown or near-nominal tank, no material missing capacity, or no robust substitute. It does not alter water temperature, generates no new candidates, and does not change emergency dispatch. |

The tests exercise fallback and at least one activation of each overlay in
synthetic fixtures. The overlays are intentionally conservative. In particular,
a no-op is expected when equipment is already at its limit or there is too
little measured evidence. Synthetic checks do not establish closed-loop gains.
The fresh-air and heat-rate screens are engineering models, not deployment
guarantees.

## Review corrections

- **V60:** A lag-adjusted return estimate can make a change in recirculation
  appear safe even when the actual supply cools. The correction removes that
  alternative entirely (the regression reproduced 289.00 → 288.61 K).
  Pressure-only trims require a declared or sensor-supported running-floor
  bound; the pressure sensor is mapped by the unit's own observation prefix.
- **V61:** The released AHU's supply-temperature sensor echoes its command.
  Treat it only as setpoint continuity, use measured flow and recirculation,
  and bracket delivered temperature from sensed room temperatures and
  mixed-air conditions. A reset caused by a bad observation does not re-arm
  a heat transfer in the same building and opening window.
- **V62:** Bound coil heating by both tank and discharge temperatures. Keep
  the first-step local peak valve unchanged and reject extra per-room water
  demand in the matched forecasts. The gas proxy includes setpoint lift;
  it does not claim savings from unserved heat or from an unknown shared
  pump draw. These remain modeled comparisons, not measured meter savings.

## Generate and check

From repository root, with Python 3.12:

```sh
python -m Co_Kaggle.g8.rl.v53_candidates.export
python -m Co_Kaggle.g8.rl.v53_candidates.export --check
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover \
  -s Co_Kaggle/g8/rl/v53_candidates -t .
```

## Paired simulator evaluation

Use the repository's [pinned simulator requirements](../p0/requirements-simulator.txt).
The runner replays every candidate and V53 with the same scenario and explicit
occupancy/convection seeds. It validates each gateway action and records score
components separately, hashes the notebook and commands, and refuses unmatched
pairs. Use an unused output path.

```sh
DATA=Co_Kaggle/g8/competition_material/Data/smart_buildings/training_scenarios
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
python -m Co_Kaggle.g8.rl.v53_candidates.compare \
  --case "$DATA/building_train_8/fairbanks_8/config.gin" \
  --case "$DATA/building_train_1/phoenix_5/config.gin" \
  --seed 184271 --steps 432 --out /tmp/v53-candidates-prefix.json
```

A 432-step prefix is an integration check, not a promotion panel. For promotion,
rerun at 8,640 steps on untouched layout/weather pairs with at least two
predeclared seeds, report results separately by climate, and inspect occupied
room tails, equipment kWh and next-opening rebound before interpreting gains.
Keep V53 unless loss is at least 1% lower, energy cost and carbon both fall,
and occupied discomfort does not increase. The runner's score components are
normalized simulator losses, not raw kWh.

### Observed local result

[Smoke receipt](smoke_432.json): eight 432-step episodes, two shipped scenario
prefixes at paired occupancy/convection seeds 184271/184272. Each candidate
matched V53's action-stream hash and all weighted score components on both.
There were **zero real-simulator interventions** in this small panel; the
result establishes exact fallback, not an improvement. The separate synthetic
fixtures exercised the intervention paths.
