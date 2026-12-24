# V70 cold-side development: accepted baseline, rejected alternatives

**Status:** local experiments only. None of the alternatives demonstrated a 10% reduction vs V67 and V68. No raw action, weight, tester meter or private occupancy label is taken from the evaluator into the tested participant policies.

## What was tested

* **Inverse heat/coast menu** (pulse.py). Solve the inherited per-room V68 discrete thermal-response balance for a single AHU heat pulse followed by H−1 idle ticks, H = 2…its ordinary MPC horizon of 10. Identify the minimum first-step discharge energy needed to keep every room over its lower target; enforce upper bound, shared peak fan pressure, zone damper floors, AHU flow capacity, water-discharge capacity, measured tank and legal recirculation. Ask incumbent V68 scoring to compare these extra rows to its unchanged incumbent. Not a neural or trained selector: the response/gain/memory it inverts are learned online by V68.
* **Amortized thermal coast** (coast.py). Same menu, then compare first-step electricity and gas per supported coasting interval at two return-temperature disturbances; require no worse per-zone instantaneous comfort, inherited finite/safe score, longer supported coast and lower rate versus the native choice. The exploratory score sentinel is not a production interface: *only* use this recorded variant to reproduce the negative result.
* **Service-preserving amortized coast** (coast2.py; make_coast2.py). Add explicit award of H ticks of design-minimum outdoor air up front to each room not inferred vacant by V68, not merely a legal damper floor on the single running tick. Limit proposed off duration to the credited volume as well as thermal safety. Use an explicit selection hook rather than overwriting score units; leave unknown/custom physical limits on stock V68. Four small invariant tests (test_pulses.py) independently verify real inverse thermal response across the interval, per-room integrated volume, bounds, fallback and native candidate preservation.
* **Committed coast, with live abort** (coast3.py). The same service-preserving pulse remembers which AHU paid for 1–2 subsequent off ticks. It honors the off command only while current and learned no-HVAC room temperatures stay in-band under measured online uncertainty. Credit expires by controller tick; an unsafe live room state or different operating mode falls through to normal dispatch. The experiment assumes an uninterrupted gateway trace; an explicit wall-clock-gap invalidation would be needed for irregular feeds.
* **Shared water-temperature reset** (reset.py). Minimize a learned mean of pump costs and standby-shell losses over reachable, thermally sufficient water temperatures relative to recently required plant reserve. Recompute zone water valves and pump at the measured/feasible plant temperature while preserving requested room heat. Actual recovery lag and downstream feedback erased the anticipated advantage. Rejected, and should not be used in a submission.

## Actual paired evidence

See cold_summary.json, recomputed by cold_summary.py (raw receipts with exact config, seed, scenario, notebook hash included). The same observations are not assumed as trajectories diverge; the same scenario and exogenous per-room occupancy hash are checked. Weighted loss summed from scorer components is checked against minus the returned reward. Raw gas and electricity are measured separately in kWh. Simulator wrappers invoke the submitted TransferPolicy.get_action, validate typed/ranged actions, and step the real shipped competition simulator, not the planning model. Runs use development-only controlled dates/seeds in a locally available, not fully organizer-version-matched environment.

Layout 2, Fairbanks, **2023-02-13 04:00 for 48 h** (two ordinary occupied weekday openings, 18,845 true occupied room-steps): stock V68 loss .0185892341. Extra pulse rows and the first amortized selector produced the *same* 576 emitted actions, component totals, and tail metrics. Water reset gave .0209040806 (+12.45% worse); cost +0.438%, carbon +0.475%, discomfort +438.6%. Gas increased from 6,933.22 to 6,966.54 kWh; electricity from 134.22 to 134.92 kWh; 323→474 cold occupied room-steps. 26.88→6.83 gas kWh while empty/fan-off was not a net benefit: it was followed by additional 53.37 kWh while fans ran.

38.2% of weighted operating components occurred 05:00–08:00, before and during the arrival ramp; midday nearly all rooms contained at least one person. In occupied room-steps the 25th percentile temperature was only 0.030 K above the lower comfort boundary, the median 0.148 K above it. This explains why broad target loosening is risky; it is not an achievable saving.

Layout 1, Fairbanks, **2023-10-10 05:45 for 30 h** (6,150 occupied room-steps, includes the entire next opening): the explicit service-preserving scorer generated 613 candidate rows from 350 eligible normal states; 108 passed the comparison gates and 15 were selected (14 two-tick pulses and one three-tick pulse). Actual loss worsened 0.742% (.00464865→.00468315), including higher cost, carbon, and discomfort. Gas rose 499.90→503.04 kWh, electricity 11.59→11.83 kWh, and cold room-steps 25→40. This version repriced and applied only the first pulse action, then reopened the MPC each tick; it did not commit to the subsequent coast. With feedback included, 173/360 full building action vectors differed, and 22 ticks differed in at least one AHU fan switch. Merely changing actions did not demonstrate a gain.

The committed-coast overlay was compared on that identical layout-1 replay: it reproduced the entire first-action variant's action hash. Seven contemplated overrides were aborted on updated thermal evidence; none authorized a further off command. Natural no-demand ticks already skip dispatch. Losing the room safety guard is not a justified path to claim savings. Seven invariant tests across both suites passed; they test component behavior, not achievement of a score.
 
These are shorter development tests, not the locked split, Kaggle, hidden buildings, a power-system certification, or proof of generalization. Policies, exploratory collectors and receipts are kept as research, not a recommendation to ship a failed variant. The evaluator's private zone labels and physical raw meters are used only for diagnostics, never controller choices. The loss target must pass the independently declared full-episode panel against **both** V67 and V68.


## Reproduction

Pinned Co_AMAP revision: `dcde8b1401ed4f2089d5afff256dc84ca5e40df3`; V68 notebook SHA-256 `88d8446e7c6e91ad6fab7f4fd1851f2ba98203404bd299df70f18d099e5dd13e`. Do not replace the submission notebook or commit candidate notebooks that failed. To regenerate from the research snippets on that checkout (Python 3.12 with G8 simulator dependencies, POSIX example):

```bash
export V70_REPO=$PWD
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
X=/path/to/this/cold-research-directory
OUT=$(mktemp -d)
export V70_EXPERIMENT_OUT=$OUT
NB="$V70_REPO/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb"
python "$X/rebuild.py" "$NB" pulse "$OUT/pulse.ipynb"
python "$X/replay.py" building_train_2/fairbanks_2 68 576 base-fa2 --trace
python "$X/replay.py" building_train_2/fairbanks_2 "$OUT/pulse.ipynb" 576 pulse-fa2 --trace
# The same B2 commands can be re-run with coast/reset. For service-preserving coast:
python "$X/rebuild.py" "$NB" coast2 "$OUT/coast2.ipynb"
python "$X/replay.py" building_train_1/fairbanks_1 68 360 base-fa1 --start "2023-10-10 05:45"
python "$X/replay.py" building_train_1/fairbanks_1 "$OUT/coast2.ipynb" 360 coast2-fa1 --start "2023-10-10 05:45"
(cd "$X" && python -m unittest -v test_pulses test_commit)
```

The fresh-air floor is the supplied model’s ordinary running minimum, not a medical/air-quality certification; CO₂ is not measured. In the commitment experiment its volume calculation uses the room mask at pulse time.

All replays force the archived seed 705511 independent of policy and change only start timestamp and stochastic seeds from the chosen supplied config. The real/full-panel gate remains separate.

## Why coasts looked better on paper

On 1,703 running heat-only V68 native-action records in C6's already-collected Fairbanks layouts 1/2/7 development traces, a fixed-state idealized heat-per-supported-period screen reduced the coil-heat proxy by just 1.35%, 0.52% and 0.00% respectively, and airflow by 0.13%, 0.30% and 0.00% while maintaining the design minimum fresh-air budget. This is a per-decision calculation in unchanged historical states, *not* energy saved on a trajectory. It assumes the projected coast duration is achieved and is therefore not a feasible-policy bound. The optional reproducer reads only the training factual records: `python slot_diagnostic.py /path/to/campaign6/train-combined/factual.jsonl`.

Full recorded raw measurements are in ../../development_evidence.parts/ (the original deterministic gzip/tar, in verified 512 KiB chunks). From this experiment directory run `python ../../evidence.py --unpack` to verify and restore original bytes before re-reading the raw traces. Compact summaries remain visible uncompressed.
