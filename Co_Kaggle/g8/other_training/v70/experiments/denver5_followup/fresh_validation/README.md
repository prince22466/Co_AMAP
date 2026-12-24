# Independent V70 diagnostic repair benchmark

The original V70 archive and failed promotion verdict are immutable. This separate runner is prepared before any corrected notebook is selected. Read ACCEPTANCE.md and predeclared panel/manifest; private evaluator values are never inputs to the controller.

- The original pinned V67/V68 notebook SHA checks remain. Same-observation V67 shadow must now match the **bytes** of both typed action arrays at every one of 8,640 steps; any difference requires its own reset and complete independent trajectory.
- Fresh scenario-pair/config/weather/geometry and source-tree hashes must match the registration manifest. The same installed local stack is checked against preregistered environment.json; the dependency deviations from organizer pins remain, and these are local simulator scores only.
- Each arm stores the compact main trace, full per-room CSV gzip (true room occupancy and settled temperature/targets are post-action labels only), per-room all/opening-hour violation counts, peak magnitudes and first peak times. The independent room_audit.py regenerates those summaries **and** the actual occupied-room/time digest from each per-room trace, validating its per-step correspondence to the main trace.
- Primary metric/energy/carbon/discomfort/global room-tail checks are unchanged. Room-specific overall/opening peak gate is explicitly reported separately and required for the combined broad safety conclusion. No late epsilon. Stress is required separately with no increased loss/energy cost/carbon/discomfort/room peaks or violation counts: a safe exact no-op passes stress, never the primary target. Primary average does not include stress.
- Full terminal audit records native stored water inventory and settled thermal mass, not mutable sensor polls. Initial inventory, end time and capacities must match paired metadata. A lower terminal tank inventory is reported explicitly; no invented official score correction.
- Documented 30-day scoring horizon exactly 8,640 steps despite checked-in local step counter implementation potentially terminating one tick later. Each arm preserves actual termination flags.

## Before any fresh run

Only after a corrected notebook is selected on diagnostics and root authorizes the frozen test, first bind source pins, runner and panel:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
BENCH=/path/to/this/directory
NB=/path/to/exact/reviewed/corrected.ipynb
REPO=/path/to/source/repo
python "$BENCH/queue_fresh.py" --notebook "$NB" --lock "$BENCH/revised_freeze.json" --create-lock
# inspect lock then launch exactly one complete queue
python "$BENCH/queue_fresh.py" --repo "$REPO" --notebook "$NB" --lock "$BENCH/revised_freeze.json" --root /new/result/directory --workers 2
```

Workers must fit available CPU/memory, keeping all other simultaneous simulator jobs in mind. The queue holds one solid candidate and five fixed scenarios; each case uses V68+independent V67 observation-shadow, separate V67 only if different, and corrected V70. The final collector independently audits each main and room trace and emits holdout-comparison.json, stress-comparison.json, complete.json with every gate. It cannot infer or report a promotion from a partial case list. Do not retry with changes after looking at the results. An infrastructure fault invalidates incomplete evidence, not the numerical hypothesis.

## Diagnostic-only smoke

```bash
python "$BENCH/terminal.py" --phase dev --repo "$REPO" --version 68 --shadow67 --case building_train_5/denver_3 --steps 12 --out /new/smoke/directory
python "$BENCH/audit.py" /new/smoke/directory/receipt.json
cd "$BENCH" && python -c "from pathlib import Path; from room_audit import audit_room; print(audit_room(Path('/new/smoke/directory/receipt.json')))"
```

This exposed Denver prefix is not part of the fresh panel or an efficacy test.

Unit checks: `cd "$BENCH"; python -m unittest -v test_audit test_compare test_terminal test_room_audit`.

**Service diagnostic (declared before opening):** identical read-only hooks on both arms capture actual executed VAV airflow, fresh/outdoor component, calculated coil heat and settled implicit airside watts per room and tick. Room-audit independently checks the corresponding digest; comparator reports exact numeric service parity, counts of altered records and max deltas, occupied and opening-hour outdoor-air shortfalls, plus candidate's own rejoin/wait/floor/active-gap/unverified counters. These are added diagnostics; predeclared score, energy/carbon and comfort gates remain unchanged, no threshold is retuned from new data. No additional reward, heat-source sensor or simulator step is issued.
