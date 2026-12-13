# P14 comfort-first cooling prototype

Research only, not a numbered Kaggle submission. Tested with the V40/P10
fallback on the G8 tree at commit `7c5595648b588294b31229f0516f9c57b268fb80`.

## Policy
- **Protect comfort first.** On an already running cooling AHU after the first
  occupied hour, compare V40 with relaxed supply temperature and ventilation-only
  candidates. Require all served-zone temperatures inside the comfort band with
  a 0.12 K reserve, assuming both cooler and warmer return-air scenarios. No
  changes to ventilation commands, heating, mixed load, or recovery at arrival.
- **Count rebound.** Compare one current command followed by V40 recovery for
  twelve five-minute steps. Reject trajectories that use reheat or higher modeled
  fan work. Debit warmer terminal temperatures against predicted chiller savings.
  Use only the selected first step. Outside temperature is held constant and the
  thermal response is estimated, so this is not a formal safety guarantee.
- **Judge outcomes independently.** Compare measured-supply local simulator
  electricity, gas, carbon, occupied person-degree-hours and maximum occupied
  room violation. Do not select based on the composite Kaggle proxy alone.
  Outside-air settings are unchanged for each modified action, not an assertion
  that V40 itself guarantees occupied ventilation on every timestep.

## Reproduce
From the repository root, use the pinned G8
local simulator environment. `P14-prototype.ipynb` also embeds the actor;
the evaluator checks exact action parity against it on the P14 runs.

```sh
python -m unittest Co_Kaggle.g8.rl.p14.test_p14 Co_Kaggle.g8.rl.p10.test_p10
python -m Co_Kaggle.g8.rl.p14.evaluate --out /tmp/p14-report.json \
  --steps 576 --seed 269411 --workers 9 --mode measured-meter \
  --notebook Co_Kaggle/g8/rl/p14/P14-prototype.ipynb \
  --case building_train_4/phoenix_8 --case building_train_5/atlanta_6 \
  --case building_train_8/singapore_7
```

## Promotion gate
Freeze the policy and test unseen weather windows, buildings, and occupancy seeds.
Require lower metered kWh and carbon and no worse occupied degree-hours or peak
violation **in each zone**, not just the building average, with engineering
tolerances fixed in advance. These pilot metrics are a screen, not proof of that
gate. If 1-hour recovery rejects most actions, compare the modeled recovery against
matched simulator counterfactuals before loosening comfort. Add heating next using
the same reachability check with measured water temperature and a physically
feasible coil capacity; never reward tank setpoint changes by themselves.

## Measured result
See the [paired pilot receipt](results/pilot.json).
Nine paired trajectories (three buildings/weather scenarios × V40, one-step,
and P14), 576 five-minute steps each, simulator seeds 269411/269412.
**Neither candidate changed any action.** The notebook matched P14 on each run.
Raw kWh, simulator carbon, and the two occupied comfort measures are identical
to V40 in all three pairs. This is a feasibility-screen result, not evidence that
coasting cannot save energy. 64 offline regression tests passed. The next
experiment should count exclusions by reason (occupancy, mixed load, reserve,
recovery, net savings), calibrate the forecast against observed recovery, and
test two ventilation-preserving action levels rather than weakening the
occupied-room comfort gate.
