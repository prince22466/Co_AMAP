# Round 4: causal room/AHU recovery and trajectory candidates (2026-12-31)

Research archive, not a submission. This is the follow-up to the offline trajectory archive in the V81 research PR. The V81 submission and its online experience code are unchanged.

## Measured results

- Singapore 7, seed 184271, 4,109 matched five-minute controller steps: V81 **0.005511301**, prior V84 guard **0.005363472**, best new probability-weighted opening planner **0.005357665** (2.788% below V81; 0.108% below guard; peak occupied excursion 0.219 K). The 8% target, 0.005070397, was not reached.
- Singapore 6, 864 matched steps: opening planner **0.003764547** versus guard **0.003769190**, with the same discomfort and peak. This is a short transfer smoke test, not full cross-climate acceptance.
- 108 measured part-load intervention branches and 24 measured opening branches, with common continuation; broad release variants sometimes increased occupied discomfort. See the [complete report](results/RESULTS.md), [comparison figure](results/comparison_16x9.png), and result receipts. Offline oracle rows are explicitly distinguished from runtime actors.

## Learned trajectory generator (prototype)

Learn diverse four-step (20-minute) legal-command candidate patterns from successes and failures, rather than a fixed sequence or another deterministic formula. Current public clock, weekday, proximity to scheduled opening/closing, aggregate headcount and past trends, room thermal state and shared AHU context condition the candidate menu. Rooms are ranked by current service/temperature and AHUs share a local motif representation; native zero-edit stays in the menu. The production physical/legal filter and independent candidate ranking still need integration and matched-state testing.

82 training paths and 30 held-out paths, disjoint source families and final day; 654 retrospectively favorable held-out windows. The shared-AHU model reduced normalized edit MAE from 0.155388 to 0.143419 (7.70%) and beat native zero-edit in 66.8% of favorable windows. Equal-budget repeated first-step edits were slightly better on average (0.142850). This is command coverage, **not** a closed-loop loss improvement. Historical paths can have different incoming thermal states; next test must compare equal-size menus from identical simulator states and common recovery. See [design](results/TRAJECTORY_GENERATOR.md), [source](source/round4/trajectory_motif.py), and the [v3 receipt](results/trajectory_motif_v3_receipt.json).

## Files and reproducibility

- `source/round4/`: reviewable research implementation, configuration, training/evaluation source and tests; archived notebooks, prior helpers, model coefficients, and exact fuller source snapshot are in the code ZIP.
- `results/`: readable report, aggregate/phase/daily tables, key receipts, and figure. The results archive contains the full matched normalized commands and losses, not raw sensors or hidden room occupancy labels.
- `archives/`: sharded code and results ZIPs, SHA-256/size manifest, and standalone restore script. Run `python archives/restore.py`; it verifies every shard and whole archive before writing the two ZIPs. The code ZIP's own manifest verifies its contents. The code archive is the public version of the delivered snapshot: the three fitted retrieval exemplar banks are excluded because they retain individual context-feature rows derived from observations (including headcount/weather). Source, aggregate receipts, reproducibility instructions, and other learned coefficients are retained; the original full files remain in the private research delivery. No raw sensor traces or hidden labels are added.
- The original code archive and report were produced before this PR publication; historical wording in those exact source/receipt files refers to that run.

Do not submit these experimental notebooks to Kaggle or confuse the evaluator-side retrospective scripts with a deployable controller. No new simulation, merge or submission was performed for this archival update.
