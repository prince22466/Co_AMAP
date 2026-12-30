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
  retained research archives. Raw readings, per-room hidden labels,
  detailed per-step command/loss arrays and full evaluator traces are
  **not** contained in this public PR. The user has the full private
  archives separately.

No new simulation, notebook, policy change, Kaggle submission or merge
was performed for this archival update.
