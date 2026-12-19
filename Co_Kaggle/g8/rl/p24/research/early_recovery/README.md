# Selective early recovery

The experimental predictor estimates how warm each room would be at the
first scored occupancy **under ordinary P23 recovery**. It does not predict
the outcome of an early-start intervention. The intervention must be tested
separately because raising a temperature target can turn on an entire AHU,
alter the other rooms' airflow, spend extra fan and gas energy, and change
subsequent heat storage and recovery.

## Why this experiment

The previous peak-rate approximation predicted 300 K for the coldest
Fairbanks 2 room, against an observed 287.37 K. Its largest five-minute
rise was a transient, not a rate that persisted through startup. The
staged predictor allows early heating to be weak and limits subsequent
warming by room area, outdoor conditions, and decreasing discharge
headroom. The development run compares both a prediction-based selector
and a transparent area-times-temperature-deficit comparator. Neither is
a trained RL policy.

Score math provides a useful guard against chasing comfort alone. The
[previous matched 720-step cold pair](../../results/paired_room_demand_development_720.json)
could reach at most **10.47% below P20** if we set every P23 discomfort term
to zero and kept its energy and carbon terms fixed. Even that optimistic
comfort-only result needs a further **5.06% cut in combined weighted energy
and carbon** to reach the 15% loss target on that pair. The individual
comfort-only ceilings are 12.58% on Fairbanks 2 and 1.57% on Fairbanks 7.
These are conditional score calculations, not a global upper bound or a
held-out result. To reproduce them from the receipt, at the repo root:

```bash
python -m Co_Kaggle.g8.rl.p24.research.early_recovery.comfort_ceiling
```

## How to read the replay

- Same scenario, configuration, simulator runtime and explicit occupancy
  and convection seeds for P20, P23 and each experimental arm.
- Evaluate score components and actual occupied-room violations. Separate
  action-mode windows from the score at scheduled opening: temperature
  observations and the score do not refer to the same solve.
- Report simulator-accounted kWh separately from normalized score terms.
  Use read-only solved tank state and track room, envelope and slab
  inventory so a lower consumption number is not mistaken for avoided load
  if the building was simply left colder.
- This is a local development screen on B2/B7, not the held-out P24
  promotion gate and not an official Kaggle result.

## Forecast evidence before changing any actions

The [deadline audit](DEADLINE_AUDIT.md) reconstructs the scored comfort
contribution and verifies the visible zone-map area against the traced VAV
mapping. In B2 the four coldest-at-opening rooms account for 97.6% of the
432-step discomfort. A rank based on area and observed temperature deficit
finds all four, but rank alone does not distinguish them from B7 rooms that
recover on time.

The [staged fit receipt](../../results/staged_recovery_forecast_development.json)
uses two separate fitting buildings, Fairbanks 1 and 4, with two development
mornings per donor. At 04:40 on B2, the predicted minimum was **289.51 K**
versus **287.37 K** actual; the previous fixed-rate model forecast at least
300 K. The staged model found all four rooms below 292 K among eleven flags.
B7 had no actual or predicted severe misses. The point forecast missed
mildly cold rooms in B7; a single donor-calibrated uncertainty margin
over-flagged there. B2 was colder than the donors. This is diagnostic evidence
from development buildings, not a generalization or safety guarantee.

The [same-hour routing receipt](../../results/frozen_preheat_route_development_432.json)
found no material instantaneous heat-routing gain when it preserved delivered
net heat to other rooms, their observed outdoor airflow, and the coil and
electrical budget. It is a frozen-state screen, not proof about a different
closed-loop trajectory. Simply boosting reheat had almost no capacity in the
worst B2 rooms: their discharge temperatures were already near the cap.

The separate [heat-exchange receipt](../../results/heat_exchange_development_432.json)
uses a frozen replay with an evolving passive thermal response. Fully opening
the two selected B2 dampers at existing pressure for twenty extra minutes
adds an estimated 15.70 coil kWh. At opening, the rooms retain only about
0.5 K each of the initial air-temperature lift. That is not equivalent to
losing 93% of the energy: some is stored in material or offsets losses.
It helps explain why a pulse that ends before ordinary preheat may be
ineffective. No closed-loop saving is inferred from this diagnostic.

After generating the B2 and B7 traces as in the deadline audit, reproduce
these two diagnostics from the repository root:

```bash
R=Co_Kaggle.g8.rl.p24.research
python -m "$R.early_recovery.frozen_preheat_route" "$OUT/b2.npz" "$OUT/b7.npz" \
  --output "$OUT/frozen_preheat_route.json"
python -m "$R.early_recovery.heat_exchange" --traces "$OUT/b2.npz" "$OUT/b7.npz" \
  > "$OUT/heat_exchange_development.json"
```

For the forecast fit, also capture Fairbanks 1 and 4 for exactly 624
steps each with the same seed. The forecast receipt was reproduced from
the frozen inputs and fitter byte-for-byte:

```bash
R=Co_Kaggle.g8.rl.p24.research
for i in 1 4; do
  python -m "$R.recovery.capture_forecast_trace" \
    --case "building_train_$i/fairbanks_$i" --steps 624 --seed 184271 \
    --out "$OUT/b$i.npz"
done
python -m "$R.recovery.fit_staged_forecast" \
  --donors "$OUT/b1.npz" "$OUT/b4.npz" \
  --validation "$OUT/b2.npz" "$OUT/b7.npz" \
  --out "$OUT/staged_recovery_forecast_development.json"
```

See [the actor design and replay commands](../recovery/SELECTIVE_POLICY.md)
for the experimental control variants. These modules are not imported by
production P24.

## Paired 864-step results

The [paired staged receipt](../../results/paired_staged_recovery_development_864.json)
includes the P20 and P23 controls on B2 and B7 with seed pair 184271/184272
and equal weight per building.

| Arm | Mean local loss | Reduction vs P20 |
|---|---:|---:|
| P20 | 0.01293962 | reference |
| P23 | 0.01276890 | 1.32% |
| Area-only lead | 0.01274545 | 1.50% |
| Staged piggyback | 0.01271709 | 1.72% |

The evaluator verifies identical commands, rewards and state for the staged
arm and P23 before intervention. On
B2, staged piggyback improved loss by **0.50% vs P23**. Weighted discomfort,
energy and carbon were all lower on this trajectory. At first occupancy its
worst occupied gap improved from 6.628 K to 6.427 K. B7 screened four
decisions and changed no actions; score, meter and terminal state were
identical to P23 for all 864 steps.

The B2 meter recorded **25.91 modeled gas kWh less** and **0.68 electric
kWh less**, but terminal air/walls and slab together were **17.93 kWh
colder** in modeled sensible inventory. This confounds the energy saving
with deferred recovery. At Wednesday's last scored opening edge the
worst occupied gap was **5.238 K vs 4.626 K** with P23; the measured
window ends there and cannot establish full repayment or comfort safety.
Aggregate discomfort improvement does not erase the rebound warning.
Treat as a small lead for further development, not a promotion; the
15% score target (0.01099868 here) and held-out verification are unmet.

The [area-only receipt](../../results/paired_area_lead_development_864.json)
shows that a fixed geometry-ranked pulse lowered weighted discomfort but
used more modeled gas than P23 on both buildings. Its weighted energy and
carbon also rose relative to P23. It chose the same four B2 rooms as the
staged predictor and unnecessarily intervened in B7. Since both timing and
actuation differ between arms, the score difference does not isolate a
benefit from the forecast alone.

The command at tick 288 acts at the end of the normal preheat window. The
first occupied *reward* is already attributed to that solve even though
its action still sees `soon`. The next tick is the first ordinary
occupied controller action. Use these step labels rather than treating the
simulator's naive timestamp with a `Z` suffix as a verified UTC clock.

From a fresh output directory, use the same evaluator for all closed-loop
arms. Recording steps preserves the comparison at individual occupation
edges. These 864-step commands take longer than the offline fit:

```bash
module=Co_Kaggle.g8.rl.p24.research
for b in b2 b7; do
  for policy in p20 p23; do
    python -m "$module.early_recovery.evaluate" --case "$b" --arm "$policy" \
      --seed 184271 --capture-steps --out "$OUT/$b-$policy.json"
  done
  python -m "$module.early_recovery.evaluate" --case "$b" --arm candidate \
    --actor "$module.recovery.selective_policy:load_piggyback_actor" \
    --seed 184271 --capture-steps --out "$OUT/$b-staged-piggyback.json"
  python -m "$module.early_recovery.evaluate" --case "$b" --arm candidate \
    --actor "$module.recovery.selective_policy:load_area_lead_actor" \
    --seed 184271 --capture-steps --out "$OUT/$b-area-lead.json"
done
for arm in staged-piggyback area-lead; do
  python -m "$module.early_recovery.compare" --runs "$OUT" \
    --include-candidates --candidate-suffix "$arm" --compact --out "$OUT/paired-$arm.json"
done
```

The evaluator binds source/configuration files and input seeds before
the replay. Freeze the controller and adjacent Python modules while
running both building cases for the same arm.
