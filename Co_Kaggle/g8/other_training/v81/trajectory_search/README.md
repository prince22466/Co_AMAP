# Singapore 7 offline trajectory research (V81, 2026-12-30)

Research only. The V81 submission and its online experience code are unchanged.
Both rounds replayed the original simulator from the same initial physical state
on Singapore 7 (building_train_8, seed 184271). Each measured three-day
trajectory comprises 864 five-minute actions. Results use the simulator's
actual aggregate weighted loss, not an estimated objective.

| Result | 72-hour mean loss |
|---|---:|
| V81 baseline | 0.005689266877 |
| V76 | 0.005704439 |
| Astra Experiment 1 | 0.006351722 |
| Round 1 best | 0.005170208858 |
| Round 2 best | 0.005137324832 |
| Round 2 best with exactly zero discomfort | 0.005138254702 |
| Target | 0.005000000000 |

Round 1: 372 measured runs. Round 2: 284 measured runs (278 distinct
command trajectories). Combined: 656 actual completed runs, 649 distinct,
506 of which beat V81; none reached the target. Best measured loss is 9.70%
below V81, 2.75% above target. Four-day optimized plan: 0.005534578188
versus V81 0.006074556322, zero discomfort. The original best three-day
prefix followed by a separately optimized fourth day: 0.005543523534.

Room-first allocation, shared AHU optimization, and continuation cost were
the most useful directions. A single saving can be reversed by later
recovery. These are retrospective experiments, not causal production
policies. Oracle arms use evaluator-only occupancy; score-inferred arms
use retrospective aggregate loss probes and are also not deployable.
Hypothetical ventilation-floor and fractional-duty relaxations are
surrogate diagnostics; they do not represent legal simulator commands.

## Contents
- `round1/RESULTS.md`, `round2/RESULTS.md`: separate research reports.
- Round-level trajectory CSVs: aggregate measured receipt per run, including
  command hash, family, energy, carbon, comfort and peak excursion.
- Distribution/ablation/continuation summaries and figures: derived
  results. Search/proxy evaluation counts are not measured trajectories.
- `source/`: preserved experimental source snapshots. This is a research
  record, not a standalone executable package. The scripts expect the
  original simulator checkout and per-run archives arranged in the
  original working layout (`repo/`, `delayed/`, `occupancy_return/`,
  `trajectory_search/`). Obtain those from the private reproducibility
  archives and use authorized scenario data. Original compute-inventory
  and deadline guards in historical scripts are intentionally preserved;
  any new run needs a fresh reviewed configuration and budget.
- `private_archive_checksums.json`: fingerprints of complete privately
  retained research archives. Raw readings, per-room hidden labels and full evaluator traces are
  **not** contained in this public PR. The user has the full private
  archives separately.

No new simulation, notebook, policy change, Kaggle submission or merge
was performed for this archival update.

## Detailed command and loss archives (approved public export)

The approved export contains all 372 round-one and 284 round-two measured
three-day trajectories. It includes no raw sensor readings, per-room occupancy
labels, or evaluator state. The original compressed NPZ files are stored as
ordered byte shards under `round1/data/` and `round2/data/` to make transfer
reliable. All shards and the reassembled archives are SHA-256 verified using
`archive_manifest.json`.

Reassemble using standard-library Python:

```sh
python restore_trajectory_archives.py --output-dir restored
```

Open the results using NumPy:

```python
import numpy as np
for name in ("all_trajectories.npz", "round2_trajectories.npz"):
    with np.load(f"restored/{name}", allow_pickle=False) as d:
        print(name, d["continuous_action"].shape, d["discrete_action"].shape)
        losses = d["loss_components"][:, :, 0].mean(axis=1)
        i = losses.argmin()
        print(d["ids"][i], losses[i])
```

Arrays: each trajectory has 864 scored five-minute steps, 71 continuous
normalized commands, 4 binary commands and 7 measured loss/energy/peak
columns (`loss_component_names` gives column order). The reference action
arrays and scored timestamp vector are included. The existing per-round CSV
receipts identify each trajectory and its command SHA-256. These are historical
measurements, not a causal or generalizable controller policy.
