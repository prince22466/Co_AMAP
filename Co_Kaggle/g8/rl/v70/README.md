# Version 70 | frozen experimental controller

**Goal:** at least 10% lower mean competition loss than **both** V67 and V68 in matched local evaluation. Lower weighted energy cost and carbon, without sacrificing occupied-room comfort. **Status:** one exact standalone research candidate is frozen. The independently locked full held-out evaluation has started, but is pending; no hidden Kaggle score is available.


## Selected controller: retain already stored boiler heat

The [submission notebook](../../submissions/submission-nb%20-%20Version%2070.ipynb) is **standalone tank retention only**. It uses V68 unchanged for room/AHU MPC, ventilation, pumps, emergency/recovery logic, candidate generation and scoring. The appended controller learns a short history of measured idle-tank cooling slew and estimates recurring heating probability from the prior week of causal service demand. When V68 would request a colder idle tank, compare expected avoided reheating against an upper estimate of overnight insulation loss: retain only already stored heat when the expected saving is larger; otherwise pass through the native command. Active heating, ASHPs, missing information and unsupported slew evidence remain on the native path.

**Why standalone:** on the same April Atlanta layout 1 window (96 h, 1,152 decisions), V67 and V68 were exactly identical. Mean loss was 0.00139894293 for both, versus 0.00102889280 for V70 (**26.4521% lower**). Energy cost −12.004%, carbon −44.869%, discomfort −17.572%. Whole-window cold room-steps 1→1, hot 32→31; worst hot and cold temperatures improved. Each measured 06:00–10:00 clock opening window had no higher cumulative discomfort or hot/cold count. Exact per-opening worst temperature extrema were not recorded in the hourly data. Final tank 350 K in both. The standalone method captures about **98.98%** of the combined experiment's absolute loss gain without the air-allocation variant's observed cross-case comfort regression.

Two separately reproduced short mild-climate episodes had 38.07% and 24.04% lower total loss but tiny worst-hot temperature regressions; the independent 339-step Fairbanks test was an exact no-op. These limits prevent a universal safety or 10% claim. The combined and isolated alternatives are retained only as research. The public controller's active service and room targets are inherited V68, but changed stored heat can affect later outcomes, so full closed-loop testing is mandatory.

The byte-exact [freeze manifest](freeze.json) records the V70 notebook SHA-256 `1a63ce295a4a9a41f2880a28674c20954d375a831700ab4d4e6b9f0d060313ce` and independently fixed full-panel hash. The file is intentionally named Version 70 while retaining the V68 markdown heading to preserve the **exact measured notebook bytes**. The appended source is [tank_hold.py](experiments/tank_hold/tank_hold.py). The [execution lock](benchmark/execution_freeze.json) and [queue plan](benchmark/queue_plan.json) pin the actual evaluator, environment and complete panel; no held-out receipt is yet complete. Neither older notebook nor common simulator is modified. No RL or neural-network training is claimed for this candidate; recurrence estimation and physical storage economics are adaptive.

## What's in this directory?

| Part | Answer it supports |
| --- | --- |
| [Benchmark and acceptance conditions](benchmark/README.md) | How candidate, V67 and V68 actions are measured on the same initial conditions, layouts and weather. Includes raw meter reconciliation, room extremes and the next-opening check. |
| [Room allocation results](experiments/room_allocation/RESULTS.md) · [method & commands](experiments/room_allocation/README.md) | A learned room-departure model identified vacancies but replanning the whole air handler could underheat occupied neighbors. In the 48 h cold pilot, energy cost fell 0.87% but discomfort rose 16.09%. Restricting the change to the room itself did not materially cut loss. Not promoted. |
| [Cold-start and heating pulse experiments](experiments/cold/README.md) | A 30 h mild-cold trial switched actions but used more gas and electricity, raising loss 0.74% and cold room-steps from 25 to 40. Other reheat/reset hypotheses were no-ops or regressions. Not promoted. |
| [Learned pre-opening recovery](experiments/recovery/README.md) | A two-day matched cold trial separated three models. Inverse reachability reduced discomfort 45% but raised overall loss 3.22%; economic shooting saved 13.83% in one selected morning hour but raised two-day loss 4.92%. Timing-only retuning raised loss 2.01%; none is promoted. |
| [Notebook builder](build.py) · [entry-point tests](test_build.py) | Rebuild a standalone notebook by appending an explicitly selected controller to the pinned V68 policy, while retaining the original inference gateway. A packaging test is not a score result. |
| [Capacity-safe inverse](experiments/warm_inverse/README.md) | Reallocate air and water for the same predicted room service using V68's online thermal model; preserve relative outdoor airflow against proportional capacity clipping. The standalone safe version saved 0.269% on the 96 h trial but added one occupied cold room-step. |
| [Independent inverse screen](experiments/independent_inverse/README.md) | Separately preregistered 36 h Atlanta layout 2 replay: same-service equal2 −0.124%, guarded equal3 −0.078% and a tiny positive weighted discomfort regression. On the same independent panel the combined version lowered loss 5.632% but increased weighted discomfort 0.01291% and hot room-steps 375→377. |
| [Shared boiler storage](experiments/tank_hold/README.md) | Empirical recurrence and observed cooling-slew decide whether already stored sensible heat should be retained, rather than discarded then purchased again. Two short mild-climate screens reduced total loss substantially but tiny worst-hot regressions prevented strict promotion. Cold test exact no-op. |
| [Frozen factorial reconstruction](rebuild_factorial.py) | Verify source hashes, disjoint method sets, measured notebook hashes, and rebuild the unchanged experimental candidates. No submission is selected by this script. |

### Combined research comparison (rejected as release candidate)

The combined capacity-safe inverse and tank-retention experiment (not selected for V70) delivered mean loss **0.00102507997** versus **0.00139894293** for both V67 and V68 on 1,152 matched steps (96 h) in one mild Atlanta building. That's a 26.725% local loss reduction; weighted energy cost −12.294%, carbon −45.109%, discomfort −19.056%. All four clock-based opening assessments had no higher cumulative discomfort or hot/cold steps, and the terminal tank and room-mass inventory audit passed on this development case. It does **not** establish a 10% full-panel win. The separate independent 36-hour comparison also failed strict comfort nonregression and yielded only 5.632% lower loss. The combined notebook is frozen at SHA-256 `bfcc4bfb88effa2941e4868371d69184dc70c44a739bf4bb414e2f3680b15004`. Read the full paired receipts and factorial analysis in the warm and tank research folders above. The controller adds a physics optimizer and an online contextual storage decision, not a trained RL scorer.

### Decision rule

Freeze a single candidate on development data, before evaluating the four held-out scenarios. The ratio is **1 − mean(candidate loss) / mean(baseline loss)**; average scenarios equally, compare against each baseline separately, and do not average per-case percentages. Each held-out episode must contain all 8,640 control decisions. On each scenario check discomfort, occupied-room hot/cold steps and worst violations over both the whole episode and the opening hour. Weighted energy cost is not the same quantity as raw energy: report gas/electric kWh too. The [harness](benchmark/README.md) states the exact promotion gates and the limits of this local simulator environment. Short development screens cannot satisfy the full held-out promotion gate.

### Reproduce the baseline and check the package

Base revision: `dcde8b1401ed4f2089d5afff256dc84ca5e40df3`. Both older submission notebooks and shared simulator code are unchanged. Expected SHA-256:

- V67: `c78c2e8ae22bc625767cd1ec65b79dff7f4de826efa63d8aa9f43ff2d09615ad`.
- V68: `88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e`.

In a checkout containing those notebooks, competition Data and Python 3.12 with NumPy and Gymnasium:

```sh
cd Co_Kaggle/g8/rl/v70
python build.py --check
python gateway_smoke.py --notebook "../../submissions/submission-nb - Version 70.ipynb"
python -m unittest -v test_build test_rebuilds test_factorial_build
(cd benchmark && python -m unittest -v test_compare test_audit test_terminal)
(cd experiments/cold && python -m unittest -v test_pulses test_commit)
(cd experiments/recovery && python -m unittest -v test_model test_timing)
(cd experiments/tank_hold && python -m unittest -v test_tank_hold)
python evidence.py
```

The entry-point test executes both notebook code cells, intercepts the Kaggle server transport with an API stub, and compares V68 with a synthetic no-op policy across twelve observations. It tests binding, packing, array shape/dtype and exact unchanged actions; it does not exercise a live Kaggle gateway. The room study's three optional `check_*.py` scripts run after regenerating its development training traces and overlays (see its method link above). The [environment record](benchmark/environment.json) separates installed dependency versions from the organizer pins.

The historical rebuild test recreates all eight cold/recovery experimental notebooks in a temporary directory, verifying exact bytes against each measured notebook hash. Archived receipt policy paths have been shortened to filenames for portability; numerical results, input/config hashes, policy hashes and action hashes are unchanged.

**Offline scenario-reset smoke.** With the competition Data tree and Gymnasium installed, run `python gateway_smoke.py` (defaults to pinned V68) or `python gateway_smoke.py --notebook path/to/candidate.ipynb`. This directly runs both notebook cells, the shipped server constructor and its actual `PolicyAgent.choose_action` across two scenario resets; checks all 24 action shapes, dtypes, bounds, and deterministic fresh-state behavior. The two relay transport adapters alone are local stand-ins. It uses no hidden test, performs no network call, and cannot measure controller performance.

### Archived measurement files

The [evidence manifest](development_evidence_manifest.json) lists original SHA-256 and length for every archived raw measurement file. Exact generated configs, hourly/stepwise receipts, action hashes and learning traces live in `development_evidence.parts/ (the original deterministic gzip/tar, in verified 512 KiB chunks)`, not hundreds of individual PR files. Human-facing report JSON and code stay outside it. In this v70 directory use `python evidence.py --unpack` before running replay-analysis scripts that consume raw records. All these traces are local **development** measurements or offline diagnostics, not policy inputs or hidden validation labels.
