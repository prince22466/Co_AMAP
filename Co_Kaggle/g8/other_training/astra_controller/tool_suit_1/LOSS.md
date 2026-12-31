# Exact competition objective and physical cost drivers

Source: the organizer's [starter kit scoring description](https://github.com/smart-buildings-2026/starter-kit#scoring), and simulator reward implementations `smart_control/reward/setpoint_energy_carbon_regret.py`, `base_setpoint_energy_carbon_reward.py`, `electricity_energy_cost.py` and `natural_gas_energy_cost.py` (pinned local simulator ebd1ab8591d2713a9933cbb5d5e8cc438e7abd5a). These are the scoring rules, not a learned V76 heuristic.

## Step and episode objective

One decision controls the next Δt = 300 simulated seconds. The loss is:

```
L_t = 0.6 D_t + 0.2 E_t + 0.2 C_t
reward_t = -L_t
scenario_score = (sum of L_t over t = 0..8639) / 8640
```

D, E, C are **nonnegative normalized** discomfort, energy cost and carbon, not raw kelvin, kWh or kg. Every step counts, including the first; no free warm-up. With weights other than the shipped weights, official reward divides by the sum of the three weights (which is one in the competition). For the full competition, average the 30 per-scenario mean losses with equal weights.

## 1. Discomfort D_t

For room z:
- T_z: room air temperature during the evaluated interval.
- H_z, U_z: actual heating/lower and cooling/upper comfort bounds (read current bounds; they change with schedule).
- n_z: simulator's **average room occupancy during that interval**. This is a private evaluator label, NOT a per-room sensor available to Astra. Building total headcount and past temperature response are public.

```
distance_z = max(0, H_z - T_z, T_z - U_z)   # K
f(d) = d / 5                     if 0 <= d <= 5 K
     = 1 + ((d - 5) / 5)^2       if d > 5 K

D_t = sum_z(n_z * f(distance_z)) / sum_z(n_z)   if total occupancy > 0
    = 0                                          otherwise
```

This is the exact normalized shortfall when the shipped minimum productivity is zero and maximum productivity is 300 USD/person-hour. The official raw productivity of a room is 300 × n_z × (Δt/3600) × (1 − f(d)). For instance, a room 1 K outside its band has shortfall 0.2, 5 K outside has 1.0, and 10 K outside has 2.0. No upper clipping. An unoccupied room contributes zero direct discomfort at that instant, but allowing it to drift may create discomfort when people arrive.

Example: 4 people in a room 1 K outside band and 6 inside gives D = 4×0.2/10 = 0.08; its weighted loss is 0.6×0.08 = 0.048. Ventilation is constrained physically, not a separate direct comfort term.

## 2. Energy-cost E_t

Define actual electrical power P_e and natural-gas power P_g, in watts. The simulator sums:

| Actual component | Electricity | Natural gas |
|---|---|---|
| AHU blower/fan | yes | no |
| AHU cooling/chiller | yes | no |
| Hot-water circulation pump | yes | no |
| Gas boiler heating water / reheat load and storage | no | yes |
| Damper or valve motion | no separate direct charge | no separate direct charge |

The base reward code additionally counts electric heat-pump loads if present; the shipped gas-reheat building uses the boiler/pump arrangement. The AHU fan and compressor power depend on airflow and cooling demand; the water system's consumption depends on circulation, heat transferred, tank temperature and thermal losses. Stored hot water may have losses even when room heat demand is small. Off is not a universal proof of zero gas-accounting charge. A damper or valve can change plant load but is not scored as a separate mechanical-movement cost. The score is based on actual plant energy, not simply on the number of enabled switches.

Let p_e(t), p_g(t) be the official energy prices in USD/J, and P_e_ref, P_g_ref the scenario's normalization power scales. Electricity price depends on hour and weekday/weekend; gas price varies by month. The models use interval-start tariff.

```
raw_energy_cost_USD = Δt * (p_e(t) * P_e + p_g(t) * P_g)
reference_cost_USD  = Δt * (p_e(t) * P_e_ref + p_g(t) * P_g_ref)
E_t = raw_energy_cost_USD / reference_cost_USD
```

If the denominator is zero the official normalized term is zero. Reference rates **are not maximum limits or clipping thresholds**. For the shipped Atlanta 5 configuration with six AHUs, P_e_ref = 480,000 W and P_g_ref = 1,230,000 W. Actual power may exceed those values. Absolute calendar date/month is not part of the controller observations, so don't assume the true gas tariff month is measured; only use causally available time features and estimates. Reducing either fuel at a fixed state tends to save monetary cost, but electricity and gas use have different marginal weights.

## 3. Carbon C_t

Let k_e(t), k_g(t) be the official emissions intensities in kg/J (the simulator's carbon units). Electricity intensity varies by hour; natural gas uses a constant carbon factor. Same physical electrical and gas power as above:

```
raw_carbon_kg = Δt * (k_e(t) * P_e + k_g(t) * P_g)
reference_carbon_kg = Δt * (k_e(t) * P_e_ref + k_g(t) * P_g_ref)
C_t = raw_carbon_kg / reference_carbon_kg
```

If the denominator is zero, C_t = 0. Both fuels can contribute to **both** energy cost and carbon; their ratios differ, and electricity varies with time. There is no separate direct carbon penalty for a damper or temperature reading, and no carbon credit just because a room is comfortable.

## Implications for Astra

Astra does not know future thermal response, exact power drawn after a proposed action, true room headcounts or future weather. It should predict thermal needs and resource use from the allowed readings and history, choose feasible commands, and avoid spending energy without reducing comfort risk. Do not equate thermostat target with attained temperature. Do not exploit unavailable private information. The simulator evaluates realized loss after the command. During the default experiment, loss is logged privately for comparison, not shown to Astra, matching V76's competition observation interface. Optional preceding-step reward feedback is research-only and must be labeled separately.
