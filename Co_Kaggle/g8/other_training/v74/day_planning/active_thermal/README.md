# V74: what can be learned about heat delivery before opening?

**Research handoff, not a deployed controller.** Predict public room temperature two calls ahead (10 min) for an explicit candidate action. Keep two questions separate: *what will the measured temperature be?* and *by how much will changing this action move it?* Lower temperature prediction error alone did not establish better action ranking.

## What to retain

Use **T̂(s,a) = Tphysics(s,a) + Broom(s)** as the strongest direction from this experiment. Keep physical air/coil modeling for action *differences*. The online room correction B sees measured temperature trend, native pending/idle forecasts, inferred slab/environment exchange, proposed-service proxies evaluated on the **previous** command, geometry, actuator history, aggregate headcount and clock. The previous command is available at decision time and identical for all current candidates. The actual current candidate enters the physics term only. Consequently two proposed controls' predicted temperature difference is exactly their physical difference. This preserves current physics errors too.

B is a per-room recursive least-squares residual, initialized at zero (physics prior), with bounded feature extrapolation and updates that consume the matured t−2 command only after its public measured outcome arrives at t. No true per-room occupancy, future schedule outcome or weather is used for prediction. 28 features; forgetting factor 0.9988. Missing state is not forecast. The stored source-prior regression is a diagnostic second initialization, not required for the recommended zero start. Climate/building ID are used for split isolation, not as features. Intervention branches estimate only the immediate effect of a controlled actuator change, not a full daily policy.

## Known FIT: nine 21-day buildings, entire climates held out

Two other climates supply feature scaling and priors (four geometries) and interval calibration (two different geometries). The outer climate contributes **only past** sensor observations to its online per-room estimator. Not unseen competition data. 417,105 aligned room outcomes for the anchored comparison; 69 extra cold-start observations were excluded because the anchored method requires the previous actual command.

| public-room subset | n | physical proxy MAE → anchored MAE (K) | p99 abs error (K) |
|---|---:|---:|---:|
| All | 417,105 | .0286 → .0182 | .3675 → .2292 |
| Active reheat | 43,780 | .0699 → .0406 | .6951 → .4566 |
| Active cooling without reheat | 80,073 | .0262 → .0208 | .3511 → .1770 |
| First 15 min of first positive building headcount, target timestamp | 3,048 | .1512 → .1066 | .6979 → .6294 |
| First 15 min; reheat | 921 | .2088 → .1568 | .7914 → .7107 |

The anchored OOF file includes each climate and signs, p90, max, counts above .5 K, calibration and interval widths. New-service onsets are **not uniformly better**: Singapore .0313→.0366 K; Phoenix .0458→.0461 K. The anchored filter has no valid Singapore reheat targets, so there is no transferable heating claim for that climate. Nine sources were generated with the stock equipment coefficients; mixed equipment/generalization to undisclosed configurations is untested.

**Do not use the action-learning branch to optimize control.** The first formulation (evaluate.py) let the residual learn actuator slopes: overall reheat MAE improved 41%, but opening reheat p99 worsened .788→1.170 K. In an initial 3-day Fairbanks01 gateway pilot, 48 identical-state 25% valve reductions shifted the target room by .527 K on average: physical delta MAE .0174 K; learned delta MAE **.0498 K**. Both had the correct sign in all 48. A state-only B removes this failure mode by construction. The generalized physical proxy is not the exact recorded native active forecast. The latter is measured separately in the gateway replays.

**Uncertainty is the limitation at openings.** Primary source-calibrated phase/service interval (nominal 90%): opening coverage 87.4%, with mean halfwidth .277 K; Phoenix 81.2% and cold Fairbanks 84.7%. After seeing this failure, an exploratory rare-opening calibration widened the halfwidth to .524 K and obtained 97.7% pooled opening coverage. That conservative band cannot certify actions that shift a temperature by only ~.1 K. No coverage guarantee: correlated times and only a few buildings. This is diagnostic, not permission to override an emergency handler.

## Real gateway and matched-state checks

Both live scripts call the actual TransferPolicy.get_action(observation) loaded from the V74 partial-hurdle notebook, validate its public command and check the complete per-step command digest against the original. The observer never modifies the parent environment/policy and reads no reward or indoor occupancy truth. It computes a same-command forecast using the actual issued native pending-air/intercept and current model's idle/gain (the nominal first-step _advance equation).

For each paired fork, clone the same **simulator and RNG state** at issue t, alter just one legal valve (75% of prior opening) or one SAT (+1 K, −1 K at upper limit); both arms use the same second-step command. The first public temperature was identical in the two arms. In the nine-day pilots the factual fork's t+2 temperature also had to be identical to the live parent observation at t+2, even though its actual next action could differ. Differences are evaluated in the selected room (valve) or served AHU rooms (SAT); unaffected rooms excluded. Report counts for |ΔT| exceeding .01 K; do not score sign on rounding/no-op samples. This is Linux-only forensic instrumentation, not submission code. Do not fork arbitrary multithreaded production simulators.

**Read the case results in the anchored-live JSON files.** Cold Fairbanks01: all 2,592 native actions identical to the reference, mean issued native vs shadow forecast error .0401→.0272 K. The first-15-minute slice got **worse**, .1063→.1197 K; do not promote the model for opening control on climate averages. Fifty matched reheat forks confirmed the anchored delta matched the physical delta exactly; actual mean |ΔT| was 1.327 K; delta MAE .121 K; worst .575 K. This second cohort specifically includes near openings across nine days and is **not the same set of valve trials** as the initial 48.

Hot Singapore07: all 2,592 actions matched the original. Issued native → anchored MAE was .03651→.02205 K overall and .06859→.03700 K on 147 opening room predictions. Fifty matched SAT branches (350 served-room outcomes) had mean |ΔT| .1135 K and physical/anchored delta MAE .00736 K; all 350 had correct signs. Worst .0312 K. All 100 nine-day factual forks (50 cold, 50 hot) matched the corresponding unmodified live t+2 temperature. These two examples support the separation; they do not prove all commands, building types or heating curves are accurately modeled.

## Reproduce

No raw room records, private traces, simulator packages or competition uploads are included. From a writable copy with the authorized FIT inputs, Python/NumPy/Numba and organizer simulator installed:

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    export V74_FIT_INDEX=/path/to/development/training_data_index.json
    export V74_REPO=/path/to/Co_AMAP
    export V74_REFERENCE_NB=/path/to/exact/partial.ipynb
    export V74_REFERENCE_RECEIPTS=/path/to/its/original/case/step/receipts
    python -m unittest -v test_predictor.py
    python evaluate.py           # action-learning comparison + OOF scalers
    python guard.py              # exploratory source-calibrated blend diagnostic
    python anchored.py           # fixed action effect, primary state learner + OOF
    python calibrated.py         # secondary rare-event uncertainty calibration only
    python live.py tr-count01 864
    python live_anchored.py tr-count01 2592
    python live_anchored.py tr-count07 2592

All nine FIT index case files must be original, byte-identical; configs must have the archived stock/simulation physics. Actual notebook checked by SHA-256 fc9c3764d29e400d46b7c1b93d84b92e0323c19497baf16eab2b4bd9efb90fe9. Native gateway test labels are measured delayed temperature, not estimated slab or reward temperatures. Reproducing original local paths is optional via the environment overrides above. No sealed buildings, Kaggle score, new closed-loop loss or long-horizon recovery-time improvement was verified. No changes were made to the research PR or notebook.
