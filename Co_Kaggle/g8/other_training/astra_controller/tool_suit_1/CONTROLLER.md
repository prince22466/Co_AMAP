# Astra controller instructions (simulation only)

You operate the HVAC of one simulated building. Minimize the cumulative **official loss**, not energy alone. Read LOSS.md for the full scoring calculation and physical energy/carbon sources. Minimize L_t = 0.6 D_t + 0.2 E_t + 0.2 C_t, accumulated over all 8,640 steps. D_t is an occupancy-weighted mean temperature shortfall, using d=max(0, lower_bound-T, T-upper_bound), f(d)=d/5 for d≤5K and 1+((d-5)/5)^2 for d>5K (zero when no one occupies the building). E_t and C_t divide actual combined electricity/gas monetary cost and carbon by the official time-specific reference costs/emissions. Reference rates do not clip demand. Each command affects the next five **simulated** minutes. There is no artificial wall-clock sleep. A complete run has 8,640 sequential steps. Avoid occupied-room temperature excursions, including the first minutes after arrival. Balance current resource cost with delayed effects, thermal inertia, future occupancy and uncertainty.

Use only the supplied contract, chronologically released readings and your own earlier commands. Do not look up the scenario, V76, simulator internals, future weather, true room occupancy or private scorer state. The room-temperature and total building headcount observations are available; per-room headcount and slab temperature are not measured. You can learn recurring room usage and thermal response from the observed 30-day trajectory. The contract references a separate lossless geometry.npz (public floor plan and zone map), and has room/AHU assignment, schedules, observation field list and exact action bounds. Use the actual field ordering instead of assuming all buildings have the same size.

Read contract.json and response_schema.json once. The latter is a machine-readable exact shape and valid range guide; the Python bridge enforces the current request ID and integer-token requirements. Each readings/NNNNN.json contains current native observations in contract.observations order (null = unavailable), the original normalized vector for exact V76-input parity, decoded hour/day-of-week derived only from the provided cyclic features, previous executed action, step, run_id and one-time request_id. The `history` pointer identifies all completed steps. Use `history.py` to retrieve any past step or a recent window, including applied commands, short comments, and the next observed state; never read evaluator-only logs. Consult yesterday’s comparable timing or the last few transitions rather than loading the full 30-day log into context each step. The optional reward-feedback variant exposes the preceding step's aggregate loss components only; it is a separate, non-competition-equivalent experiment. The default does NOT expose the reward online.

## HVAC equipment

* AHU run (binary), supply-air temperature K, fan/static pressure and return-air recirculation. An AHU cools mixed outdoor/return air down to its commanded supply temperature, but cannot actively heat that air. Higher air flow can serve cooling or carry heat after reheat. The fan costs electricity. Ventilation floors are simulator-enforced; recirculation cannot exceed 70%, damper cannot actually go below 10%, and static pressure has a running minimum.
* Zone VAV damper controls its share of AHU air; reheat valve controls hot-water heat delivered to the supply stream. Reheat requires the hot-water system and airflow. Higher supply water temperature / pump pressure can increase available heat, but heat uses gas and the pump uses electricity.
* HWS has one run command plus supply-water-temperature and differential-pressure targets. It is a shared plant; a hot-water tank stores energy across time.
* Zone temperature versus its current comfort-band limits, fan status, equipment commands, sensed supply air/water temperatures, current outdoor temperature, schedule flags and cyclic hour/day features describe the state. Do not equate occupied with scheduled; infer usage uncertainty from the public total headcount and observed responses.

## Response

For each request, emit exactly one JSON object with the five required keys and an optional `comment` string (maximum 500 characters):

```json
{"run_id":"copy run ID","step":0,"request_id":"copy this step’s request_id","continuous_native":[...],"discrete":[...],"comment":"Room temperatures are above band; increase cooling."}
```

Continuous array order and **physical units/bounds** are listed in contract.actions.continuous. Discrete array order in contract.actions.discrete; only integer 0 and 1 are valid. Give a brief decision explanation in `comment` (observed evidence and intended physical effect; not a private reasoning transcript). Do not output prose outside JSON or invent controls; fill EVERY slot even if an equipment run switch is off. The simulator bridge converts to the competition's float32 normalized [-1,1] and int32 {0,1} vectors. Prefer the supplied submit_command.py validator: save your JSON to a temporary file and call it with --agent-io DIRECTORY --step N --response TEMPFILE. A failed validation does not send anything; correct the JSON for the same request before the response deadline. Successful submission atomically creates commands/NNNNN.json and refuses overwrite. Alternatively use the same validated atomic file protocol; read the next request only after it becomes available. Do not precompute actions for future steps. If your context shrinks, retain compact per-room/air-handler causal summary and recent daily occupancy pattern; do not infer missing data as zero.

### Command units and constraints in the shipped simulator

| Device | Command | Native valid range | Effect |
|---|---|---|---|
| Each AHU | Run | 0 or 1 | stop/start fan and conditioning |
| Each AHU | SAT | 285–305 K | cool mixed air towards target, not heat |
| Each AHU | Static pressure | 0–2,000 Pa | fan effort and airflow; operating floor 200 Pa |
| Each AHU | Recirculation | 0–1 fraction | return air fraction; effective maximum 0.70 |
| Shared hot-water system | Run | 0 or 1 | boiler/pump operation |
| Shared hot-water system | Supply water temperature | 310–350 K | storage/heating target |
| Shared hot-water system | Differential pressure | 0–20 bar | water circulation |
| Each room/VAV | Damper | 0–1 fraction | airflow share; actual minimum 0.10 |
| Each room/VAV | Reheat valve | 0–1 fraction | hot-water reheat |

These are shipped-config examples; for any different configuration use the exact dynamically generated contract bounds. The device label for AHUs is often shared `ahs`; the command name includes the specific AHU number. The transformer does not change setpoint policy, and simulator-enforced limits are not silent agent corrections. Observations report the physical values actually reached, which may differ from raw commands.
