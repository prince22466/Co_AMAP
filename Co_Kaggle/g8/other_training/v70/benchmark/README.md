# V70 paired, full-episode local benchmark

**Question.** Does one frozen notebook reduce the equal-scenario mean loss by at least 10% versus **both** V67 and V68, lower energy cost and emissions, and preserve comfort? A short replay is a screening result only. This harness evaluates a notebook's actual TransferPolicy.get_action output in the shipped simulator. It is not Kaggle's hidden test. There is no training or per-city dispatch in this benchmark.

## Predeclared cases

See panel.json. Development spans three public shipped layouts and three public station cities (winter Fairbanks, summer Phoenix and summer Atlanta). The third run is not assumed to be mixed-load without checking its measured trace. The four held-out pairs use two different layouts crossed with two different station cities. The split holds out both dimensions from **this** V70 development panel, not from all historical G8 research. All episodes use their stock supplied configuration, floorplan, station data, dates, occupancy and convection seeds. No future measurements enter the contestant policy. The locally shipped evaluate_policy_for_config sets an internal occupancy normalization field to 125; this harness replicates that call exactly. Do not equate public layout/weather evaluation with private-site generalization.

## Run

From the repository root; the harness may be located anywhere (keep panel.json alongside both programs). Use Python 3.12 and the g8 simulator dependencies. Use equal dependencies, identical source-tree paths/data and Python hash seed for paired runs.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
REPO=$PWD
BENCH=/path/to/this/directory
NB="$REPO/Co_Kaggle/g8/submissions/submission-nb - Version 70.ipynb"
# Full stock baseline with V67 comparison on exactly the same observations.
python "$BENCH/run.py" --repo "$REPO" --case building_train_1/fairbanks_1 --version 68 --shadow67 --out results/dev-cold68
python "$BENCH/run.py" --repo "$REPO" --case building_train_1/fairbanks_1 --version 70 --notebook "$NB" --out results/dev-cold70
# Required if the shadow found any different V67 action; otherwise optional independent replication.
python "$BENCH/run.py" --repo "$REPO" --case building_train_1/fairbanks_1 --version 67 --out results/dev-cold67
python "$BENCH/compare.py" --phase dev --out results/dev-cold-compare.json results/dev-cold{67,68,70}/receipt.json
```

For smoke tests add `--steps 288` to **each** run, and use new output directories. Default is precisely 8,640 steps including the first; if a scenario stops prematurely or score components do not reconcile with the negative reward, fail the run. Use separate processes for separate scenarios, not threads. The indicator checks equal scenario lengths. Output directories must be new (a crashed partial run is not silently reused).

Before any held-out evaluation, select **one** notebook on development only, archive it and both SHA-256 values in a new `freeze.json`:

```bash
python - "$NB" "$BENCH/panel.json" > freeze.json <<'PY'
import hashlib, json, pathlib, sys
print(json.dumps(dict(zip(("v70_sha256","panel_sha256"),[hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() for f in sys.argv[1:]]))))
PY
```

Append `--phase holdout --lock freeze.json` to each full evaluation command. All four held-out scenarios and both baseline comparisons are required before claiming the local target. Do not move the notebook, calibration or thresholds after opening the held-out results; new hypotheses require new data. No automatic remote submission exists.

## Metrics, provenance and safety

- Score is the mean of absolute scenario means of rewards, not the mean of percentage improvements or a raw kWh sum. Each checkpoint records the official weighted energy, carbon and productivity-regret breakdown; compare their positive loss signs.
- Schoolbook ratio: 1 - mean(loss70) / mean(lossBASE), for each of BASE=67,68 independently. A win only against the weaker baseline is insufficient.
- For each baseline require aggregate score improvement >=10%, weighted energy and weighted carbon lower, discomfort not higher in each case, no increased total occupied cold/hot room steps and no larger occupied worst hot/cold excursion in the overall or reopening-hour windows of any case. Report modeled gas and electric kWh separately and their sum; raw kWh and weighted costs are distinct. Room-specific temperatures, occupants and energy meters are evaluator outputs only.
- Each estimate records exact notebook/code/config/weather/geometry hashes, actual start/end, per-step action hashes, occupancy+time hash, meter completeness and trace. The compare command rejects mismatched simulator branches, incompatible case timing, different occupancy, inconsistent rewards, mixed candidate hashes, unequal episode lengths or incomplete blind panels. For V67 a same-observation shadow is evidence **only when exact typed action arrays agree at every step**. At the first difference the shadow stops and an independent V67 episode is required.
- The opening-hour diagnostic is the first 12 ticks starting at an occupied event after at least an hour of continuous building vacancy, at most once per local date. If an episode begins already occupied it does not fabricate earlier vacancy. Overall room tails and whole-episode discomfort are checked separately.
- Changed-action count is the number of different emitted gateway vectors from independent complete trajectory traces; it includes downstream feedback, not necessarily direct overrides.
- Twelve deterministic aggregation and trace-audit checks: `cd "$BENCH"; python -m unittest -v test_compare test_audit`.

## Local environment caveat

The archived VM runs Python 3.12.16 with the public repository simulator, pinned NumPy 2.0.2 and Numba 0.60.0, but **not every organizer dependency version**. For example, pandas is 2.2.3 versus the manifest's 2.3.3; gymnasium 1.4.0 vs 1.2.0; protobuf 6.33.6 vs 5.29.5; holidays 0.111 vs 0.95. OpenCV is installed as the headless distribution. See environment.json for all resolved versions. Thus local paired engine scores and the official metric formula are reproducible under this stack; this does not assert an organizer-environment or leaderboard result.

**Horizon precision:** This benchmark uses the documented scoring horizon (30 × 24 × 12 = 8,640 actions), and stores the actual final termination flags. The checked-in Environment starts its internal step counter at zero and checks termination before incrementing; the local gateway without a step cap can request one additional command. A complete 8,640-step benchmark is not an attestation of an identical remote gateway stop or leaderboard score.

Each comparison also runs audit.py on every actual receipt, independently reconstructing the score, all four reward fields, room indicators, per-step action and reward hashes, uncompressed CSV hash, and 5-minute timestamp continuity from each gzip trace. The compact trace does not contain individual occupancy counts or per-equipment power readings; their original captured hashes/totals are compared or reconciled, not claimed to be reconstructed from aggregate rows. The comparison reports leave-one-layout and leave-one-station sensitivity descriptively, not as confidence bounds for unseen buildings.

## Thermal-inventory audit for the locked candidate and comparators

For the final holdout, invoke `terminal.py` instead of `run.py` using the identical arguments, for V67 if it diverges, V68, and V70. The wrapper only records the real returned reward information; it does not fetch another reward, poll the boiler sensor, run any extra steps, or send simulator state to the policy. From the native plant it captures the settled starting and final storage temperatures and modeled air/wall, interior mass and tank sensible inventory (kWh above 294 K; boiler systems). It also archives every final zone temperature and actual occupancy. Heat pumps without a tank report no tank/boiler inventory, not an invented value. Compare corresponding actual receipts with:

```bash
python "$BENCH/pair_terminal.py" results/dev68/receipt.json results/dev70/receipt.json --out results/terminal-vs68.json
cd "$BENCH" && python -m unittest -v test_audit test_compare test_terminal
```

This reports total heat differences and a one-to-one replacement-energy sensitivity for a candidate ending with less water-tank inventory, not an official score correction or a universal stored-kWh valuation. Endpoint room temperature differences are shown individually, not used as a substitute for occupied-room comfort. Reject mismatched timestamps, capacities, starting inventory, plant, controller/simulator source, room IDs, or final exogenous occupancy/comfort targets.

After an explicit model freeze, queue the entire held-out cross panel via
`python "$BENCH/queue_holdout.py" --repo "$REPO" --notebook "$NB" --lock freeze.json --root results/locked-final --workers 1`.
Use `--workers 2` only when both slots are available. The fresh output directory rejects accidental overwrites. Per case, runs stock V68 with an independent V67 command shadow, separately replays V67 on divergence, and runs the one locked V70; no stopping on scores, swapping models or averaging preliminary successes. Each case produces paired terminal diagnostics and action/room/fuel receipts. The final aggregate requires all cases.
