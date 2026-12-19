# Shared-plant research probe

Not imported by P24. This four-step research actor searches across all
four Fairbanks 7 air handlers with one hydronic demand calculation and a
single shared pump. It preserves P23's water supply setpoint and protects
room temperature and modeled terminal heat reserve. It takes only the
first action of a plan and requires a modeled gas, cost and carbon
improvement. The baseline first action is retained if none passes.

The diagnostic evaluator reads simulator-only metering for verification,
never as a controller input. It measures delivered reheat, water flow and
temperature, and terminal air/wall, slab and tank inventories. The actual
paired test had no interventions; this is not evidence that changed actions
would be safe or rebound-free.

Run from the repository root in the existing simulator environment:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
work=$(mktemp -d)
module=Co_Kaggle.g8.rl.p24.research.shared_plant
for arm in p20 p23 shared; do
  python -m "$module.evaluate_shared_plant" --arm "$arm" > "$work/eval-$arm.log"
done
python -m "$module.pair_shared_plant" --logs "$work" \
  --prior-rebound Co_Kaggle/g8/rl/p24/results/paired_planner_rebound_development_720.json \
  --out "$work/shared-plant.json"
```

The runner validates it imported the intended source files and records
their hashes. The 720-step protocol limits interventions to steps
289–408 and includes 312 subsequent ticks to detect displaced heat demand.
See [the paired receipt](../../results/paired_shared_plant_development_720.json).
