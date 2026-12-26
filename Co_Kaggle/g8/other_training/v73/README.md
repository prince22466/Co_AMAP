# V73 — causal forecast-conditioned readiness (research only)

**Integrated candidate, not qualified for submission or deployment.** This is the final standalone notebook from the V73 causal-planning wrap-up. It is an experiment on merged V72 occupancy inference and corrected V71 physical storage safety, not a trained RL controller, globally optimized day-ahead control sequence, or proof of the previous perfect-occupancy oracle benefit. The old V73 residual experiments and checkpoints remain separate historical research; none is silently loaded here.

## What the actual controller does

1. Run the exact V72 observation, physical-response, occupancy posterior, vacancy admission, and native target routines. V72's posterior contains the immediately preceding observed five-minute interval, and its `future_60min` is a marginal for the final five minutes of that horizon, **not an arrival-within-hour probability**.
2. Before native dispatch, construct a history-only profile from at least three fully observed **completed** days of the same weekday/weekend group (at most ten). A lower empirical 25th percentile across those original-posterior histories is computed per room in the 13 next action-aligned five-minute bins. No use of the current unfinished day as a past-day template; no extrapolation across midnight. Earlier-day distributions are uncertain and correlated.
3. Where the current V72 posterior is supported and reconciles the observed building total, the forecast is supported and tied to the same decision, room and clock state are valid, and corrected V71 storage transaction is healthy/tied, compute the urgency score
   `max_h(q25_prior_occupancy_mass[h] * (13-h)/13) * P_V72(occupied at +60min)`, `h = 0,...,12`. This is a risk weighting, **not a calibrated arrival probability**. The actor reads the same-step inferencer's existing output; it does not run extra inference or read future true occupants, weather, thermal readings, rewards or actions. It uses its own emitted-action history, not baseline histories.
4. Positive readiness can tighten a native, already-demanded room band by up to 0.10 K toward the true comfort range (0.10 K inside its relevant edge) if that AHU has existing demand and no native emergency-risk conflict. The room must already have demand in that same direction. Keep unselected bands, native emergency logic, vacancy gate, flush and native no-recovery/standby decisions intact. Do not introduce any new vacancy, widen a band, reverse room demand, or override actuators. Original controller still chooses the actual action; V71 physically validates the water command and maintains its safety transaction. The soft layer may tighten an existing non-flush pre-recovery target when supported; the actual engineering runs exercised only active service.
5. Missing, invalid, contradictory, insufficient-history or optionally failing input falls back conservatively. `TransferPolicy.get_planning_intent()` returns a defensive copy of the last selected actor's intent; `v73_planner_statistics` exposes support/target counts. Disabled switch is a reproducibility/parity tool only; the candidate notebook defaults to **enabled**.

This is a rolling forecast-conditioned readiness layer, not a full 288-step optimized day plan. The earlier oracle studies depended on knowing all actual room arrivals/reopenings, which cannot be ported safely by interpreting a forecast as truth. Neither hard positive-arrival threshold below qualified. The final candidate excludes their early-start branch and retains native vacancy handling. The separately predeclared soft branch (`soft_protocol.json`) can make real bounded positive changes without declaring a new vacancy.

## Prospectively registered FIT calibration

Nine prior 21-day development FIT synthetic-simulator captures (three Fairbanks, three Phoenix, three Singapore; actual public historical weather and generated geometry/occupancy) used as known development assets. Offline retrospective labels only checked causal predictions; no raw traces or true room occupancy enter the notebook. These observations are correlated, not independent probability or held-out evidence.

Threshold acceptance was predeclared as pooled precision ≥75%, each whole climate ≥55%, at least 25 positive room-ticks and two buildings per climate. The prior-only event rule and the strengthened rule requiring same-threshold V72 +60-minute probability both failed all [.35, .45, .55, .65, .75, .85] options:

| Diagnostic | Best pooled precision | Fairbanks | Phoenix | Singapore | Passed? |
|---|---:|---:|---:|---:|---|
| Prior-only, threshold .85 | 64.92% (1029/1585) | 53.99% | 75.49% | 61.51% | No |
| Prior AND V72 +60, threshold .55 | 64.42% (744/1155) | 54.71% | 76.63% | 60.00% | No |

No hard threshold was selected or relaxed. The continuous positive readiness design was locked separately before the simulator outcomes; no subsequent tuning or re-selection. See `protocol.json`, `joint_protocol.json`, `soft_protocol.json`, and both aggregate calibration receipts.

## Actual paired nine-day simulation (known FIT only)

Each controller ran its own simulator independently from the same authorized public-synthetic scenario initialization, same actions interface and realized exogenous occupancy, 2,592 actual decisions per run. Four cases × three versions and one disabled parity run = 33,696 live decisions. No CAL, unseen, independent final or official competition run. All standard scores are official weighted loss terms from actual per-step reward, not raw kWh; scores below are equal-case means over the four scenarios. Lower is better for each term.

| Scenario | V71 | V72 | V73 |
|---|---:|---:|---:|
| Fairbanks 01 | .026296874866 | .026297288242 | .026320960041 |
| Phoenix 04 | .005777417337 | .005873910808 | .005870478053 |
| Phoenix 05 | .007305095379 | .007308533518 | .007300526663 |
| Singapore 07 | .007065466910 | .006629290602 | .006625288668 |
| **Mean** | **.011611213623** | **.011527255793** | **.011529313356** |

| Relative effect | Loss | Energy | Carbon | Discomfort |
|---|---:|---:|---:|---:|
| V73 vs V72 | +0.01785% | +0.08538% | +0.09125% | −0.32852% |
| V73 vs V71 | −0.70535% | +0.09003% | +0.06637% | −4.36577% |

V73's default enabled layer was actually exercised: **3,497 supported decision-steps, 1,053 selected-target steps and 1,053 actual distinct emitted actions at those steps**, 6,392 narrowed room-ticks (all during active native service) and 1,930 total changed action-steps vs V72 including continuation. It does not merely abstain. There were 3,021 changed action-steps vs V71 (V72 itself diverges from V71).

**Zero of four** cases met the joint requirement of lower loss, no increase in energy/carbon/discomfort, no worse strict room/opening tails and no additional storage fault. There were 97 individual strict room/opening metric regressions vs V72 and 121 vs V71. Material actual room-tick deterioration on Phoenix04 included three >0.5 K, two >1 K, max 2.39014 K, and two new >2 K crossings (no new >5 K crossings across cases vs V72). Singapore07 had five occupied room-ticks deteriorating >0.05 K, max .09265 K. Fairbanks01 and Phoenix05 max increases .00415 K/.00085 K. This is not a blanket claim of tiny numerical effects; tightening some upstream target bands can redistribute HVAC service and affect other rooms. Mean discomfort improved while strict tails regressed. Actual E/C rose on average. No new storage fault or outstanding-unverified state relative to either comparison. No inherited oracle improvement or readiness/merge performance claim.

Every V71 native run matched its previously captured actual action hashes. Every compared arm reproduced actual occupancy/time and all room comfort bounds. Each V72/V73 action-history receipt verifies the selected actor's own actual emitter outputs. Before the first selected target step, enabled V73 matched actual V72 observation/action sequences in every case. The disabled parity run matched V72's complete actions, rewards, observations, meters, metrics and V72 diagnostics exactly for all 2,592 steps. Engineering support starts only after at least three complete matching days. The source and measured result have not been retuned after evaluation.

`aggregate.json` gives exact per-case loss terms, meter kWh, action/history receipt hashes, counts of paired material occupied-room violations, room/opening tails, terminal-state summaries, and all qualification flags. Strict metric failure counts can count multiple metrics from the same room, not independent deterioration events. No raw action, occupancy, observation or reward sequence is in this handoff. No external publication was attempted by the implementing worker.

## Build and verification

Use the canonical merged `Co_Kaggle/g8/submissions/submission-nb - Version 72.ipynb` whose SHA-256 is `0c0436e791a7d23452d10090f223e0c682b53b0923854032c5e9419dbbd69df5`. Corrected V71 notebook SHA-256 is `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`. Do not substitute similarly named notebooks or uncorrected V71. Rebuild byte-identically:

```bash
python build_notebook.py --parent "$V72" --out 'submission-nb - Version 73.ipynb'
python build_notebook.py --parent "$V72" --out disabled.ipynb --disabled
sha256sum 'submission-nb - Version 73.ipynb' disabled.ipynb
CO_AMAP_REPO="$REPO" V72_FIXTURE_NOTEBOOK="$V72" python test_planner.py -v
```

Expected enabled notebook SHA-256 `41093e61a6dc723dc0411dc8e23f5ef6dbe6904d361aa27de71f34a40773140b`; repeated build byte-identical. Disabled SHA-256 `c47508ed6dc2a6cf0250485a811d4b7ab9baadc860069a8fd2ddae3c88b75cd1`. See build receipts. Five tests passed (actual organizer PolicyAgent gateway, fictional sanitized observations): completed-day/read-only support, no external future/oracle APIs, legal bounded target invariants, disabled/cold start and reset parity, actual causal history and optional-planner-failure fallback. Actual gateway exercise checked four support-driven action-steps in a four-day synthetic fixture. Full paired simulator evidence above is separate. This does not certify performance on unseen buildings.

Calibration reproduction requires the original nine authorized FIT captures and exact frozen-model posterior cache, intentionally not copied here:

```bash
python calibrate_fit.py "$FIT_INDEX" "$FIT_CACHE"
for CASE in tr-count{01,02,03,04,05,06,07,08,09}; do
  python calibrate_joint.py case --index "$FIT_INDEX" --cache "$FIT_CACHE" \
    --case "$CASE" --repo "$REPO" --notebook "$V72"
done
python calibrate_joint.py combine
```

Actual simulation reproduction requires original authorized local FIT input index/config/assets; `benchmark.py` verifies all checksums and data-root role/pins. Existing pinned simulator environment was under `/tmp/v72-adaptive-sim/venv`, repo `/tmp/v72-adaptive-sim/repo`. The public competition simulator package and deps must be available; no new install is needed for the notebook gateway in the organizer environment. Build the enabled and disabled notebooks as above and use:

```bash
for CASE in tr-count{01,04,05,07}; do
  for ARM in v71 v72 v73; do
    python benchmark.py --repo "$REPO" --v71 "$V71" --v72 "$V72" \
      --fit-index "$FIT_INDEX" --case "$CASE" --arm "$ARM" \
      --out "result-${CASE}-${ARM}.json"
  done
done
python benchmark.py --repo "$REPO" --v71 "$V71" --v72 "$V72" \
  --fit-index "$FIT_INDEX" --case tr-count01 --arm disabled \
  --out result-tr-count01-disabled.json
python summarize.py
```

The bench writes local raw step receipts and `.private-npz.npz` room traces solely for verification. Keep those local; this archive contains only approved aggregate results and source. `v73_eval.py`, `v73_metrics.py`, `v73_model.py` provide pre-existing evaluator utilities; benchmark imports utility functions, not a residual policy or its weights. No additional training or independent data was accessed for this integration.
