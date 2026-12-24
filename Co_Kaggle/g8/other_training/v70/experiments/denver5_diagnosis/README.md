# Denver layout 5 / room-peak failure: verified causal diagnosis

Scope: **the earlier frozen V70 held-out failure, now explicitly reopened for diagnostic research only**. Never reuse this case as independent validation after these findings. The source V70 notebook and its original 8,640-step evidence remain unchanged. No selected fresh-panel scenario was evaluated.

## Reproduced facts

Both V68 and frozen standalone tank-retention V70 were replayed independently from the exact stock reset through 4,370 steps. Every emitted action digest, native timestamp, reward and weighted component matched the corresponding archived original row exactly. The evaluator-only hooks record actual delivered reheat, settled implicit airside watts, room occupancy and temperatures, native vs overridden supply command and stored tank state. No private diagnostic signal reaches the controller. In the flexible simulator VAV.output is not used; the replay observes compute_reheat_energy_rate and the actual solved implicit airside dot product, without another physical step or mutable water-sensor poll. Native reward timestamps are serialized about five minutes ahead of the post-step simulator clock; use zero-based step indices for precise reproduction, not assumed timezone conversion.

**Upstream perturbation:** The first hold spell is steps 658–851, from Apr11 12:55 to Apr12 05:00 in the post-step simulator clock. Initially the only changed action is the tank setpoint; all water flows zero, room temperatures identical. Stock water cools from 348.5 to 310 K; V70 retains 348.5 K. Both controllers set water to 350 K at step 852. At first service, step 863, the entire normalized gateway action vector is identical but actual coil water is 337.5 K (stock) versus 350 K (retained). Room 58 / AHU 6 has the same effective valve and water flow, but delivered coil heat is 3,278.15 vs 4,149.12 W. Its solved temperature is +0.491486 K higher. Room 70 has no reheat yet its temperature differs by +0.005157 K. Sixty-six continuous commands differ at the following tick. Tanks converge at step 867; adaptive state and subsequent actions do not.

**Hot-tail mechanism, room 70 / AHU 8:** The room remains actually occupied (one person) through the Apr12 hot event. Its coil reheat is zero in both traces, **not** overheating from local coil flow. At step 990, stock supplies 0.49461 m³/s and removes 958.87 W; V70 supplies 0.06325 m³/s and removes 180.71 W. At peak step 1011 stock is 296.958557 K, V70 297.878998 K, above the 297 K limit; supplied airflow is 0.122704 vs 0.063246 m³/s, SAT 290.25 vs 294.9443 K, extracted air heat 993.73 vs 224.06 W. The downstream airside response—not an excessive reheat valve in this occupied room—is the proximate cause.

**Confirmed occupancy-inference chain.** A separate evaluator-only hook captures the original controller's actual target-band decision and departure-count state, and replays both native policies for 1,160 steps with exact archived actions, rewards, timestamps and scorer components. The full per-room occupancy digest agrees at every step. At step 953 (April 12, 13:30 post-step clock), room 70's departure count first diverges: V68 0, V70 1, while actual occupancy remains one person; the observed thermal innovation is +0.01598 versus −0.02237 K respectively. At step 981 (15:50 native clock, 15:55 serialized reward stamp) V70 reaches count 2 of capacity 2, declares the room vacant, widens its targets to 290.5–300.5 K, yet the room remains occupied. V68's room is not inferred vacant, with targets approximately 294.03–296.97 K. The false-vacancy state lasts all 31 occupied steps 981–1011; native V68 has zero such steps. At 1011 the actual occupant count is still one. See [native hook proof](occupancy/native-proof.json) and the raw hook traces.

The measured sequence is retained tank → warmer-than-native delivered heat at the next service even with equal commands → thermal/model response changes → different inferred departure count and **false vacancy** → wider allowed room targets and substantially insufficient cooling. The intervention below isolates the first retention spell and reproduces baseline hot behavior; this is evidence for the upstream causal link and the observed downstream occupancy mechanism. It is not a separate randomized intervention that holds all other controller state fixed while changing only the inferred occupancy. No diagnostic-only occupancy override is proposed as a universal repair in this publication.

**Matched causal diagnostic:** Returning the original same-state V68 water result *only at steps 658–851* in V70 (77 actual overrides suppressed), from the stock reset, exactly restores the baseline actions and rewards through step 978. The next unrelated hold begins at step 979 and is not suppressed. At peak step 1011, the matched arm has exactly the baseline room70 temperature and flow; its occupied peak across the 1,150-step prefix is 0.022339 K, exactly stock, not 0.878998 K. Weighted discomfort exactly stock; total loss falls 2.118% relative to stock in this short diagnostic, preserving the later storage saving. A hard-coded step range is a causal intervention, **NOT** a deployable revision.

**Cold-tail mechanism, room 58 / AHU 6:** At step 4320, both actual coil water temperatures and commands are 350 K; only 0.005893 K lower pre-solve room temperature in V70 (293.782645 vs 293.788538 K). V70 reduces valve (0.525238 vs 0.549903), damper (0.479296 vs 0.500716), water flow (27.083 vs 28.390 mL/s), reheat watts (6,992.34 vs 7,329.71), and net HVAC power (5,413.49 vs 5,629.58 W). The occupied room settles to 292.548981 vs 292.681824 K; deviations below 294 K increase 1.318176→1.451019 K. Learned gain and memory differ (.452234→.448944 and .598340→.606088). No contemporary retention explains the cold event: only original storage overrides 658–851 and 978–1098 occurred in the first 4,370 steps. The latter also changes delivered reheat on the Apr13 return to service (step1149 actual coil332.5→350K, room58 reheat1,387→1,924W). These thermal perturbations cascade through controller updates; neither is individually proven to cause the cold peak by itself. A future general fix should avoid perturbing delivered heat/air service when native precharge isn't sufficient, and validate both peak tails over full-length stock episodes plus independent fresh scenario pairs.

## Commands and preservation

Use the same stock repository revision, installed simulator dependencies, frozen notebook bytes and seeds as the original V70 archive. The actual run commands:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONHASHSEED=0 MPLBACKEND=Agg
PY=/path/to/venv/bin/python
REPO=/path/to/Co_AMAP
ARCHIVE=/path/to/original/locked_panel_v1/case1
HOLD=/path/to/unchanged/Version70.ipynb
"$PY" replay.py --repo "$REPO" --notebook "$REPO/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb" --archive "$ARCHIVE/v68" --out physical68
"$PY" replay.py --repo "$REPO" --notebook "$HOLD" --archive "$ARCHIVE/v70" --out physical70
"$PY" suppress_first.py --repo "$REPO" --notebook "$HOLD" --archive "$ARCHIVE/v70" --baseline "$ARCHIVE/v68" --out suppress658_851 --steps 1150
"$PY" analyze.py --out diagnostic_final.json
"$PY" analyze_suppression.py > suppression_summary.json
```

Files physical68, physical70 and suppress658_851 each contain receipt.json, mapping.json and rows.jsonl. Final summaries include actual point-wise evidence. Initial incomplete instrumentation attempts (legacy VAV.output hook, not invoked by flexible solver) were stopped/superseded before evaluation and are not experiments or candidate failures; use the complete **physical** directories only. Keep full original result bytes and source pins separate.


## Exact original diagnostic evidence

Read this alongside the [original failed 30-day V70 result](../../benchmark/locked_panel_v1/README.md). Nothing in this directory replaces, refits, or modifies the frozen V70 notebook. No corrected-candidate result or independent validation is claimed.

The [manifest](manifest.json) pins every original analysis, receipt, mapping and the five raw `rows.jsonl` files. Those 41.62 MB of original rows are stored as lossless, deterministic XZ-compressed tar parts under `evidence.parts/`. Part hashes reconstruct the full archive hash and each extracted file hash; no numerical rounding or thinning is applied. The [release verification receipt](verification.json) independently reconstructs all five raw streams; reconciles both 4,370-row physical replays and both 1,160-row occupancy replays against the original published locked trace; checks all 1,150 suppression comparison flags, occupancy parity, the 31-step false-vacancy interval and five-minute stamp offset; and regenerates `diagnostic_final.json`, `suppression_summary.json`, and `occupancy/native-proof.json` byte-for-byte.

From this directory:
```bash
python verify_diagnosis.py                 # offline verification, no rollout or file changes
python verify_diagnosis.py --unpack        # optionally restore exact archived rows
```

For occupancy-hook replays, in a fresh scratch directory with the two copied occupancy scripts, use the same pinned environment and archive paths above:
```bash
"$PY" replay_vac.py --repo "$REPO" --notebook "$REPO/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb" --archive "$ARCHIVE/v68" --out native68
"$PY" replay_vac.py --repo "$REPO" --notebook "$HOLD" --archive "$ARCHIVE/v70" --out native70
"$PY" analyze.py native68 native70 --out native-proof.json
```
Never run these reproduction commands into the archived evidence directories. These are replay/diagnostic hooks with private simulator state only on the evaluator side, not deployable inference features or a proposed corrected policy.
