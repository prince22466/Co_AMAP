# Attempt 5: hot-water plant coordination

Singapore 7 only, 4,109 matched five-minute intervals, fixed promoted V81 causal controller. No notebook replacement. All three simulations used the same scenario and random seed; the last two are evaluator-side counterfactual physics checks, not competition submissions.

| Tank model | Mean total loss | Gas (kWh) | Pump on intervals | Coil heat (kWh) |
|---|---:|---:|---:|---:|
| Stock | 0.005357665198 | 18.826554 | 0 | 0 |
| Conservation-meter audit | 0.005357665411 | 18.826641 | 0 | 0 |
| Energy-balanced dynamic tank | 0.005342372914 | 0 | 0 | 0 |

Stock and meter audit executed the same 4,109 command vectors. Stock controller already commands minimum legal water temperature (310 K), minimum pressure, and pump off throughout. Approximately 18.83 kWh of metered gas is standby only. Therefore demand-based reset cannot produce a meaningful actuator improvement in this scenario.

The stock temperature-setpoint slew dumps 51.523 kWh of initial stored heat. Meter audit explicitly accounts for dump, actual storage change and signed reheat, without credits from negative heat. Dynamic variant removes artificial cooling, observes the pump/boiler enable, models tank energy balance (maximum absolute residual < 0.000001 J), and cools from 340 to 312.43 K through 48.02 kWh of physical dissipation. This changes simulator physics and observed tank state, so its score is not a deployable controller improvement; compare policies only under identical physics.

The pure plant module enumerates pressure/temperature-equivalent service and plans hot-water storage precharge and standby subject to delivered heat and conservation. Nine unit tests passed (including no-demand standby, equivalent delivered heat, infeasibility and precharge). No active heating evidence in Singapore 7; no promotion of an unvalidated plant actuator rule. Cold-building active-demand evaluation is outside this authorized scenario.

Files: `plant.py`, `energy_balance.py`, `test_plant.py`, `run.py`, `results.json`. The runner is research-only; its original receipt enforced the authorized CPU budget, current dated inventory and Singapore 7. Supply a fresh authorized compute inventory before reproducing, install the pinned simulator, and run from the repository root with the promoted V81 notebook and each physics option. Raw sensor/hidden occupancy traces are not published. Unit tests: `python -m unittest test_plant` (with simulator dependencies available).
