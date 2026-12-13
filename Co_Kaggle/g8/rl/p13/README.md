# P13: defer marginal fan starts; observe delivered heat

P13 is a different approach from P12's supply-air search. It inherits the
P10 air/coil/boiler dispatch and does not search for a different supply
temperature. It makes two small changes to the predictor/controller loop:

- **Duty gate:** after the first occupied hour, an AHU may skip a start if
  every served zone's current and next fan-off estimates are still safely
  inside the true comfort band. The narrow gate additionally limits recent
  temperature movement, forecast drift, and requested load. This avoids
  running an entire AHU merely to enforce P10's inner 0.1 K reserve. It
  does not alter recovery, unoccupied operation, or real comfort violations.
  The next observation is evaluated normally; there is no forced downtime.
- **Heat feedback:** P10 credits coils with 350 K water when calculating the
  thermal response. If both observations around a previous heat command
  indicate lagged water below setpoint, P13 corrects that command's pending
  heat estimate using the earlier sample and the effective valve flow. The
  one-use correction is capped at 0.65 kW per zone. Missing readings, an
  observation near 350 K, and episode resets do not reuse stale heat data.
  P13 retains the conventional 350 K request whenever its predictor asks
  for heat and never requests colder water to lower the meter reading.

This does not fix all P10 assumptions. In particular P10's shared supply
rule for conflicting zone loads and its occupancy assumptions are inherited.
The heat estimate is a bounded inference, not a heat meter. Similar action
traces do not prove improvement on unseen buildings or Kaggle.

The [Version 43 candidate](../../submissions/submission-nb%20-%20Version%2043.ipynb)
is standalone and unscored. P13 is separate from merged P12 and uses its
local stress harness only for testing. V40 remains the accepted baseline.

## Reproduce

From the repository root with Python 3.12:

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p13.test_p13 Co_Kaggle.g8.rl.p12.test_p12 Co_Kaggle.g8.rl.p11.test_p11 Co_Kaggle.g8.rl.p10.test_p10
python -m Co_Kaggle.g8.rl.p13.export p13.ipynb
python -m Co_Kaggle.g8.rl.p13.evaluate --case building_train_7/fairbanks_7 \
  --case building_train_8/denver_6 --case building_train_4/phoenix_8 \
  --plant stock --plant instantaneous --plant measured-meter \
  --steps 864 --workers 4 --gateway --simulator-seed 184271 --out p13_pilot
```

All scored controllers start independently on the same scenario and RNG
seeds. `--gateway` checks notebook actions against the matching local
controller on every replay observation. `--ablate` adds duty-only and
feedback-only actors. Stress modes are local counterfactuals, not Kaggle
settings. Use no `--case` or `--steps` for the full stock panel. The gate
should be judged on paired total loss, per-case comfort, and whether
observed savings survive a changed plant and seeds.

[Paired pilot and Fairbanks ablation](PILOT.md).
