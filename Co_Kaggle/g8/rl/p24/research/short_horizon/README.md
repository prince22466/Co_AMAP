# Short-horizon planning probes (not the P24 policy)

The cold probe uses a five-step beam search at each AHU. It combines binary
run/coast plans with a legal minimum-flow room allocator, leaving P23 in
charge of plant-level water control, abnormal conditions and all fallback
decisions. It is not a centralized optimizer of the shared boiler. The
warm probe compares short pre-cool/coast sequences without changing P23's
equipment protections. Both are development prototypes, not candidates
for submission; neither changed an action on its first live replay.

To reproduce the paired Fairbanks 7 run from the repo root, with the
simulator environment active:

```sh
export PYTHONPATH="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
work=$(mktemp -d)
cp -R Co_Kaggle/g8/rl/p24/research/short_horizon/. "$work/"
for arm in p20 p23 plan; do
  python "$work/planner_rebound_eval.py" --arm "$arm" > "$work/eval-$arm.log"
done
python "$work/pair_rebound.py"
```

The pair uses 720 steps, with allowed changes only at steps 289–408 and
312 further steps to observe repayment. The terminal and boundary
measurements in the receipt are diagnostics, not simulator guarantees.
A no-op cannot verify comfort or rebound under an intervention. Likewise,
the simulator's running-equipment airflow limits are not certification
that turning off a fan while occupied meets real ventilation requirements.

Phoenix 5 used 456 steps, intervention cutoff 408, and occupancy seed
184271 (convection seed 184272). Set both arms to the same parameters.

```sh
for arm in p20 p23 timing; do
  python "$work/timing_probe.py" --case building_train_1/phoenix_5 \
    --steps 456 --stop 408 --seed 184271 --arm "$arm" > "$work/phoenix-$arm.log"
done
# Analytically size the pre-cool pulse for the planned coast.
python "$work/timing_probe.py" --case building_train_1/phoenix_5 \
  --steps 456 --stop 408 --seed 184271 --arm timing --backward
```

See the [parent experiment summary](../../README.md#short-horizon-planning-probes)
for paired numbers, forecast calibration, and the decision not to promote.
