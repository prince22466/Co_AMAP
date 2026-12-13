# P12: fix shared supply before changing hot-water accounting

**Experimental candidate, not an accepted Kaggle replacement.** Version 40
(P10) is the baseline. Version 41 (P11) improved the local mean but scored
0.01256 against Version 40's 0.01012 on the public leaderboard. P12's score
is not known. See the [submission record](../../submissions/submission_records.md).

## What was wrong

- **P10:** a single heating request of at least 0.15 kW can choose 305 K
  supply even when another zone needs cooling, and the denominator floor
  still gives that zone airflow. In a two-zone regression fixture the
  original controller's prediction moves the warm zone from 298 K to
  298.71 K. P12 tests lower shared supply temperatures and uses local
  reheat where needed. It switches only if the wrong-direction zone
  improves and no zone's predicted band violation worsens by more than
  0.02 K across three estimated return-air temperatures. For cooling-only loads it tests *warmer* supply at unchanged
  airflow and outside-air fraction, requiring non-increasing chiller,
  valve and reheat loads in the dispatch model.
- **P11:** requesting 310 K while measured water is near 350 K reduces the
  public simulator's flow-heating bill, even if the coils are still using
  hot water. If the plant tracks its setpoint immediately, the trick can
  instead reduce delivered heat. P12 retains P10's 350 K heating request,
  pump scaling and conventional coil sizing. It never uses the sensor
  versus setpoint mismatch to choose an action. This is not a claim that
  every remaining P10 assumption transfers.

P12 uses room-area weights for its candidate checks when the same
one-VAV-per-room metadata used by P10's gain prior can be resolved.
Otherwise it estimates return by averaging the served sensors. It checks
a small range of return-temperature errors, not all plausible equipment,
occupancy, or weather distributions. Stock P10 actions remain the fallback.
The schedule, occupancy model, and online thermal gain estimator are unchanged.

## Reproduce

From the repository root, using Python 3.12:

```sh
python -m pip install -r Co_Kaggle/g8/rl/p0/requirements-simulator.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -m unittest Co_Kaggle.g8.rl.p12.test_p12 Co_Kaggle.g8.rl.p11.test_p11 Co_Kaggle.g8.rl.p10.test_p10
python -m Co_Kaggle.g8.rl.p12.export p12.ipynb
python -m Co_Kaggle.g8.rl.p12.evaluate --workers 4 --out p12_short \
  --case building_train_7/fairbanks_7 --case building_train_5/fairbanks_5 \
  --case building_train_7/singapore_6 --case building_train_8/denver_6 \
  --plant stock --plant measured-meter --plant instantaneous --seed-offset 1000 --steps 864
```

The [candidate notebook](../../submissions/submission-nb%20-%20Version%2042.ipynb)
is byte-for-byte reproducible. Tests check its deployment entry point,
sequential gateway parity, mixed-zone comfort, and water heat delivery in
instantaneous and slow-tank fixtures.

The evaluator reruns all three policies from scratch on each seed in the
same environment. The two stress modes are separate counterfactuals:
`measured-meter` substitutes actual temperature only in a copy used for
accounting; `instantaneous` disables the boiler's rate-limited response
and leaves the stock meter in place. These are diagnostics, not claims
about Kaggle's evaluator. Partial runs cannot establish a full score gain.
Use `--plant stock` with no `--case` or `--steps` for the full 42-case
reference panel. An explicit `--simulator-seed` changes the simulator's occupancy
and convection RNGs (and requires both overrides to occur); `--seed-offset`
changes only Python/NumPy global setup seeds and is **not** an independent
occupancy/convection replicate. Add `--gateway` to require V40/V41/V42
notebook actions to match the corresponding local policies step for step.
Use separate, preselected new seeds or buildings for transfer.
Compare paired losses and comfort by case before recommending submission.

See the [paired plant pilot](PILOT.md) for what has actually been measured.
