# Room-demand development probes

These experiments are not imported by P24. The cold strict arm reduces
reheat only for rooms with enough forecast comfort reserve. The recovery
debit arm instead verifies feasible next-tick heat recovery and charges
its predicted extra energy before it can lower the first command. Both
use one-sided forecast margins, inherited hydronic setpoints, and
existing actuator limits. The warm arm reduces above-minimum damper flow
only in rooms that pass a two-step comfort screen; runtime, supply air
temperature and recirculation remain unchanged.

From the repo root, using the existing simulator dependencies:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
work=$(mktemp -d)
module=Co_Kaggle.g8.rl.p24.research.room_demand
for tag in b7 b2; do
  case=building_train_7/fairbanks_7
  if [ "$tag" = b2 ]; then case=building_train_2/fairbanks_2; fi
  for arm in p20 p23 demand; do
    python -m "$module.evaluate_demand" --arm "$arm" --case "$case" \
      > "$work/eval-stock-$tag-$arm.log"
  done
done
python -m "$module.pair_demand" --logs "$work" --out "$work/demand.json"

python -m "$module.evaluate_demand" --arm demand \
  --case building_train_7/fairbanks_7 \
  --actor demand_repay_policy:HeatDemandRepay > "$work/repay-b7.log"

for case in building_train_1/phoenix_5 building_train_2/singapore_1; do
  for arm in p23 trim; do
    python -m "$module.demand_trim" --case "$case" --arm "$arm" \
      --steps 456 --stop 408 --seed 184271 > "$work/${case##*/}-$arm.log"
  done
done
```

Cold replay: 720 steps, candidate window 289–408 and P23 follow-through
for 312 more ticks. Warm replay: 456 steps, candidate cutoff 408. All use
occupancy/convection seeds 184271/184272. Simulator-side occupancy,
terminal inventory and physical meters are evaluator-only. A no-op is
not evidence that an intervention would have no rebound.
