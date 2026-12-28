# tool_suit_2 – public-only advisory tools for Astra

## Version lineage

**tool_suit_1** is the original model-facing interface and tools of PR #314 (the simulator runner is in [environment](../environment/README.md)): the dynamically generated public contract, readings, geometry, command/history logs, strict gateway validation and submission script. **[experiment_1](../experiment_1/README.md)** is the existing Singapore 7 seed-184271 experiment: 4,109 committed five-minute decisions with Astra 6.2 Ultra, matched against V76 on the same prefix. It used tool_suit_1 only; no tool_suit_2 results should be retroactively attributed to it.

**tool_suit_2** extends tool_suit_1 without changing its existing files, its observations, loss blinding, simulator, or any of the original experiment. It does not choose, rank, send or apply an action. The next controlled experiment should separately register tool_suit_2 and the model/effort used.

## Tools

| Operation | Inputs | Outputs |
|---|---|---|
| `inspect` | Latest public packet, dynamic building/zone mapping and public geometry | Per-AHU fan and cooling W/kWh, flow, mixed-air T; approximate electrical cost/carbon, provenance. Not complete building energy or loss. |
| `compile` | Current run/step/request IDs; named command edits with explicit unit/operator/value; actual previous applied vector (cold-start: explicit complete base) | Exactly ordered legal native response, float32 gateway preview, decoded changed fields. Does not publish the response. |
| `compare` | Same current IDs, bounded 1–12 sets of named edits, last 1–2,880 public history steps (default 1,440 = five days), held-command horizon 1–12 steps (default six) | Compared with hold: estimated AHU energy/cost/carbon, deltas, per-room projected temperatures, uncertainty, data-support flags, opening risks. No recommendation or automatic choice. |

NumPy is required; SciPy is optional and used to identify row-major connected room components in the public `zone_map`. If unavailable or room mapping cannot be established, the tool discloses an equal-area fallback. Dynamic mappings use exact `device:command` names from tool_suit_1. Model supports the existing floorplan-based `ahs:ahu_N_...`, `VAV_N:...` and `hws:...` gateway convention, including varying numbers of AHUs/rooms; unsupported layouts are not claimed to work.

### Example workflow with a current request

Run from the astra_controller directory (the common parent of environment, tool_suit_1, and tool_suit_2), replacing IO with its **current** agent_io directory.

```bash
PYTHONDONTWRITEBYTECODE=1 python tool_suit_2/cli.py --agent-io "$IO" inspect
```

Copy the **current** run_id, step and request_id into a candidate file, using exact names and units from contract.json. A candidate can adjust several settings together:

```json
{
  "run_id": "<current run_id>",
  "step": 0,
  "request_id": "<current request_id>",
  "candidates": [
    {"label":"warmer AHU 1",
     "intents":[{"name":"ahs:ahu_1_supply_air_temperature_setpoint","unit":"K","op":"add","value":0.2}]},
    {"label":"trim room 8",
     "intents":[{"name":"VAV_8:supply_air_damper_percentage_command","unit":"fraction","op":"add","value":-0.01}]}
  ]
}
```

The example step and IDs are placeholders, not actual commands. An unavailable command, incorrect unit, invalid bounds or stale ID is rejected; nothing is clipped to make an invalid request succeed. At step 0, when no prior action exists, include an explicit legal full `base` object with `continuous_native` and `discrete` arrays. Its unedited projection is called hold; it is not an observed action. At subsequent steps base defaults to the last applied command and cannot be redefined. Use only a few alternatives per invocation:

```bash
PYTHONDONTWRITEBYTECODE=1 python tool_suit_2/cli.py --agent-io "$IO" compare --input candidates.json --horizon 6
```

The compact default shows worst hot/cold rooms at every horizon step, unsupported rooms and changed-field previews. `--detail` exposes each room and full vectors. A null forecast or false support flag means the data/model cannot justify reliance on that projection. The band-risk-clear flag is a heuristic screening result, never permission to bypass original controller/plant safeguards.

Astra independently decides what to do. To prepare its chosen command, send the same request identifiers plus `intents` and an optional short `comment` instead of `candidates`.

```bash
PYTHONDONTWRITEBYTECODE=1 python tool_suit_2/cli.py --agent-io "$IO" compile --input chosen.json
```

The result's **reply object only** conforms to the unchanged tool_suit_1 native response schema. Astra reviews the changed named fields, transfers that reply to the existing [tool_suit_1 validator/publisher](../tool_suit_1/submit_command.py) only when ready, and waits for the next released reading. Never submit the entire diagnostic object. No candidate tool submits or writes into agent_io.

## Model and adaptation

### Known physics vs learned building/weather properties

From public sensors, area weights \(A_z\) and the AHU/room mappings:

- Return temperature \(T_r=\sum A_zT_z/\sum A_z\); mixed air \(T_m=rT_r+(1-r)T_o\).
- Fan electrical power \(P_f=qp(2-r)/\eta\), cooling electrical power \(P_c=\rho c_pq\max(0,T_m-T_s)/COP\).
- Five-minute energy = W / 12,000 kWh. Electricity tariff and carbon factors use the shipped public hour/day tables, not private scorer observations. Multiplying predicted electricity by those rates gives an approximate AHU-only cost and kg carbon. Candidate forecast step j is billed at the public request clock plus j five-minute slots (the next scored interval), independent of room-sensor delay. Missing/off-grid clocks return an unknown tariff rather than inventing a rate.

Cooling COP 3.5, fan efficiency 0.9, damper floor 0.10, pressure floor 200 Pa, design pressure 2,000 Pa and recirculation cap 0.70 are **public simulator defaults/typical configuration priors**, not learned constants for every building. An optional `--parameters public_parameters.json` overrides only these named quantities using legitimately available building parameters. The tool reports source status for each. It cannot infer COP/fan efficiency from thermal observations alone without an independent power meter; the dashboard never presents these as identified physical quantities.

- Per-room flow demand is \(d_z=q_{max,z}d_z^{command}\sqrt{p/p_{design}}\). Zone design max flows are available public VAV readings. Effective damper, actual pressure and whole-AHU observed flow are used to estimate scale and detectable capped-flow plateau. A robust fit on past positive-flow observations and separate final calibration segment identify flow scaling; unobserved high-flow regimes are marked unsupported, not silently extrapolated as reliable.
- Per-room and per-AHU effective clipping limits adapt only when actual observed settings and the previous executed commands identify three or more consistent clamped values. Otherwise use the disclosed prior.
- Real room temperatures, recent trends, local outdoor temperatures, effective airflow/SAT, a reheat proxy (valve, water temperature, pressure, airflow), slowly changing room temperature, aggregate headcount/count change, local time and schedule describe thermal response. A small ridge autoregression predicts room temperature increments from differences of these inputs. Recency weighting has a two-day half-life. The first 60% of past samples fits the coefficients, next 20% chooses between balanced and physics-weighted regularization, and last 20% measures errors. A room forecast is marked historically qualified only if trailing error beats both no-change and recent-trend baselines and the proposed input lies within earlier feature support.
- With sensor lag one (the shipped Singapore public trace alignment), packet \(k\) has effective preceding equipment information; the subsequent public room reading supplies its response. Prediction first estimates the pending response, then the candidate's effect, aligning the candidate action at t with the room reading at t+2. No second lag shift. Lag zero can be explicitly configured if independently established. The tool never reads the prediction label before making the projection.
- Outdoor weather is persisted, with a stress radius learned from the recent observed five-minute temperature-change distribution. Flow-model residuals, room-model calibration residuals and weather stress give **heuristic** intervals; they are not calibrated simultaneous coverage guarantees.
- During the supplied local schedule's opening window (±30 min), the model learns the recurring residual of its room temperature estimate from previously completed same-clock weekdays. It shrinks this residual towards zero when little history exists and expands uncertainty using the observed spread. Fewer than two previous comparable openings marks that opening projection unsupported. This is a timing prior, not a causal effect of the alternative action.
- A separate 75th-percentile building-count scenario uses past same-local-clock comparable day data when at least two prior samples exist. True per-room headcount is NEVER supplied or estimated as a fake label. During possible arrival/occupancy periods, check the comfort band conservatively for every room. No true future occupancy, weather, absolute calendar tariff month or realized loss is exposed.

### Boundaries

Airflow/conditioning accounts for a large portion of experiment_1 in this cooling climate. **Boiler gas, stored-water heat and pump electricity are not identified by the public packet.** These fields are null. A heating/reheat proxy may predict thermal effect but is not a boiler energy prediction; a recently active or active hot-water system prevents a band-risk-clear result. Do not rank whole-building fuel switching with this partial estimator. Missing inputs, insufficient data, unsupported actions and forecast errors are explicitly flagged. No safe vacancy assumption is granted merely because aggregate headcount is zero. For long horizons the uncertainty deliberately grows; a forecast is not a verified intervention or a replacement for existing safety constraints.

Source equations: bundled public simulator `smart_control/simulator/air_handler.py`, `vav.py`, `simulator_flexible_floor_plan.py`, `smart_control/reward/electricity_energy_cost.py`, and [tool_suit_1 LOSS.md](../tool_suit_1/LOSS.md). This tool does not consume simulator source or scenario configs at runtime.

## Verification to date

Reproduce the seven synthetic/unit/CLI checks: `PYTHONDONTWRITEBYTECODE=1 python tool_suit_2/test_tools.py -v`. The tests cover the release boundary, synthetic noncontiguous room IDs and lexical wire order, float32 roundtrip and exact unchanged slots, invalid names/units/bounds/boolean/binary/quantization, missing readings, learned clipping/flow, cold start and an actual CLI invocation with no output to a command directory. Tested physical calculations with different efficiency/COP values. After independent review, the suite rejects reward-feedback archives and verifies next-scored-interval pricing at hour/day boundaries. In the archived request 575 (Tuesday 05:55), the projected hold AHU electricity was 1.809259 kWh and the next-interval cost estimate was USD 0.325667 (0.18 USD/kWh), not the preceding 0.16 USD/kWh. This is a forecast, not measured cost.

The actual experiment_1 command examples at steps **2604** and **3508** were recompiled and compared independently against the original tool_suit_1 `decode_reply` and `encode_action`: exact normalized-vector and native-roundtrip parity in both cases; VAV 7/8 mapped to 65/67 and VAV 25/27 to 45/49. Real archived 54-room/6-AHU public smoke fixture also returned a valid inspection.

The following *offline diagnostic* uses 10 selected decisions from experiment_1. Training uses only already released public packets up to each decision. Evaluation conditionally supplies the actual historical command as the candidate, then compares predictions with later **public** flow and room-temperature observations. No private scores or labels enter the tools. This sampled audit is development evidence, not independent generalization or an outcome comparison:

| Step | Forecast room MAE (K) | Raw reading persistence MAE (K) | Rooms in heuristic interval | Historically supported rooms |
|---:|---:|---:|---:|---:|
| 252 | unavailable | – | – | 0/30 |
| 288 | unavailable | – | – | 0/30 |
| 789 | .00678 | .02077 | 30/30 | 30/30 |
| 2000 | .00291 | .00782 | 30/30 | 0/30 |
| 2603 | .03671 | .17064 | 20/30 | 29/30 |
| 2944 | .00216 | .00356 | 30/30 | 30/30 |
| 3169 | .10774 | .32976 | 30/30 | 30/30 |
| 3307 | .00526 | .00912 | 30/30 | 30/30 |
| 3508 | .00984 | .01815 | 30/30 | 30/30 |
| 4106 | .01091 | .02352 | 30/30 | 0/30 |

Actual-command-conditioned total-AHU airflow MAE at these sampled decisions was at most 1.32e-7 m³/s. The opening at 3169 exposed undercoverage in an earlier ordinary ARX trial (MAE 0.404 K); the final revised timing-aligned and prior-opening model was developed to address that example, so the final result is not held-out evidence. Crucially, one exceptional Tuesday transition only had 20/30 room intervals cover; **the model is not a guaranteed safety predictor.** Early cold-start abstention is intentional. Archived 5-day one-step audit wall time observed on the existing CPU VM was about 0.28–1.69 seconds per selected decision, including read/fit and evaluation; multi-candidate/multi-horizon runtime is not extrapolated to a full competition episode.

Reproduction only after an archive is complete (never use the audit command as a live controller tool):

```bash
PYTHONDONTWRITEBYTECODE=1 python tool_suit_2/audit_archive.py --agent-io "$ARCHIVED_PUBLIC_IO" \
 --steps 252 288 789 2000 2603 2944 3169 3307 3508 4106 --history-steps 1440
```

## Next experiment – independent, prospective

1. Preserve experiment_1 baseline and hash; record the exact suite and Astra version/effort. Start with command compiler alone to isolate format/intent errors. Then enable inspect (physical cost awareness), then compare (advisory forecasts).
2. Keep actual loss, realized evaluator labels and V76 decisions private. Log every tool invocation, timing, input boundary, intent, estimated outcome/support, independently selected action, subsequent public reading and correction. Keep actual outcomes only on evaluator side.
3. At common simulator checkpoints, compare alternative policies with the same future exogenous conditions over 5, 15, 60 min, through next opening, and full 30 days. Hold out buildings, climates and dates. Assess room forecasting separately (MAE, hot/cold excursion detection, empirical uncertainty coverage at openings and late occupied hours), flow and energy estimates separately, and final true competition outcomes only as offline evaluation.
4. Require no command mismatch/invalid action, materially lower paired loss with no increase in discomfort or worst-room peak, separately lower energy cost and carbon, and acceptable tool/controller runtime. Document unknown plant and heat-dominated climates as separate qualification work. No new simulator runs were launched to create this suite.
