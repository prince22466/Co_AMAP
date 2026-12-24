# V70 development experiment: can an empty room save energy?

**Research evidence, not an accepted submission.** During a scheduled afternoon, V68 infers room departures from aggregate headcount and a small change in local heat. An AHU serves several rooms. These runs separate three questions:

1. Can an offline-trained model identify the room that just lost people, without knowing its ID? (Yes, with substantial overlap with V68.)
2. Does correctly identifying an empty room justify wider targets and replanning the whole AHU? (No: on the cold stress it deprived occupied neighbors of heat.)
3. Can we conservatively change only an empty room's own valve/damper without disturbing the chosen AHU settings? (See service.py and paired receipts.)

## Data, training and arms

Two **development only**, separately seeded, 576-step (48 h) stress cases: layout 1/Phoenix 5 from 2023-07-17 05:00 and layout 4/Fairbanks 4 from 2023-02-06 05:00. Stock building, weather file and equipment. Repeated all arms with identical original case/date, occupant seed 240631 or 240632, convection seed +1, common exogenous inputs and full simulated reward. Reader asserts identical *room-by-room* occupancy digest and scorer/official step reward agreement. Neither scenario is a stock 30-day gate. Only V68 compared; this experiment cannot certify a V67 win.

- Native: pristine V68 via policy entrypoint.
- Diagnostic (diag): enlarge only known-empty room bands to V68's existing vacancy band during its own departure tracking, then let its stock MPC replan. **Privileged, lagged, evaluation-only zone occupancy** from the previous simulator reward message. This is a diagnostic of one control mechanism, *not* a transferable policy, resource bound or oracle optimum.
- Learned target (learn; V1): train shared gradient boosting (24 depth-2 trees) for room identity when aggregate occupancy decreases, condition probabilities on the observed drop count and accumulate per-room departure evidence. Model uses only five past/current sensor or thermal-model samples and cross-room residual comparisons. No city/layout/room identity, forecast occupancies or meter features. Y is per-room departure from the simulator; labels offline ONLY. Validate lag explicitly: observed headcount at t matches sum of scored zone counts at t−2. Wait until surrounding readings arrive before assigning evidence. Events with mixed gains/losses are excluded from training; gain/unknown/gapped evidence resets. V1 replaces target only if room vacancy posterior >0.95. Room volume, heat load and weather alter the measured response, not a city rule. Crossfit by leaving out the *entire* other layout/weather combination for calibration; choose threshold with positive coverage and zero false-vacant occupied room-steps on BOTH development folds. Refit events on the two cases before closed-loop screening. **Those screening cases are not independent test data.**
- Own-room coasting (safe; V2, service.py): same departure model. Keep stock targets, native candidate ranking, AHU on/off, pressure, recirculation, SAT, and current peak water draw at every fixed state. Only reduce the nominated room's own sensible reheat or cooling airflow; never touch other rooms' commands in the same step. No reduction if the baseline airflow is cap-limited or any AHU room is at emergency risk. Require current and three forecasts inside original *occupied* band if someone returns immediately, including two reduced-service steps to account for observation/actuation delay and one restored-service step. Per-room uncertainty uses last one-day observed forecast errors, a 95% finite-sample quantile (min. 19 past residuals), maxed with online V68 sigma. This is an empirical guard, **not** a guarantee about future shared dynamics.
- An optional signed model extended event tracking to arrivals. Even a posterior threshold of 0.999999 incorrectly classified 29 occupied room-steps on the cold crossfit and made zero predictions on the hot one. The gate selected abstention; not deployed.

- Reheat-only room trim (trim; V3, reheat.py): no vacancy estimate. All actually occupied rooms are eligible, but preserve their air, ventilation and the shared peak pump/boiler commands at a fixed state. Only decrease a non-peak VAV water flow. Monotone dosage bisection seeks the smallest valve setting that keeps the room within the original occupied band through the action and actuator lag, under both measured tank and upper water-temperature corners plus per-room forecast uncertainty. Skip emergency or unsupported states. A different closed loop may still increase future reheat or discomfort; check raw gas, aggregate and worst room.

## Evidence and limits

paired.json: negative relative delta is lower loss; component order **weighted discomfort, energy cost, carbon**. result.json includes measured electricity/gas, counts and worst temperature miss for occupied rooms, plus action and occupancy hashes. A full horizon can change conclusions; reference .00956 public score is not a directly comparable local loss.

Cross-layout departure classification: hot 81 aggregate events, 128 individual departures, top-count recall 98.44%, AP 1.00; cold 56 events, 83 departures, recall 83.13%, AP 0.869. In baseline-trajectory crossfit, V1 identified 1,485/2,465 and 1,415/4,960 truly empty room-steps during the eligible hot and cold windows; zero false-positive occupied room-steps at selected threshold. Compared to native this adds *only* 122 and 146 true empty room-steps. This is limited development calibration, not evidence that the whole building is comfortable.

On the cold oracle diagnostic, 13:00–19:00 occupied room cold steps rose from 32 to 247. All 247 were in rooms never directly tagged vacant that afternoon: native 24+8 over the two afternoons, diagnostic 61+186. After matching exact scorer counts by reading sensor t+2, cold degree-steps in those windows rose from ~1.0 to 425.2; next opening (05:00–10:00 day 2) 93→98 cold steps. This implicates replanning other rooms, not merely recovery after somebody returns to a relaxed room. For full closed-loop strength, use stock 8,640-step paired V67/V68/V70 and jointly require lower loss (≥10%), lower energy/carbon and no increase in discomfort; only a locked previously unused panel supports that claim.

On the cold 48-hour trace, 6,741 scored occupied room-steps also had estimated net delivered heat >0.05 kW on the matching (+2) temperature sensor sample. Actual temperature margin above the 294 K occupied floor: median 0.0328 K; 90th percentile 0.1152 K; 95th percentile 0.1488 K. This suggests little heat inventory to withdraw without later replacement in this case. The filter uses V68-inferred net thermal power, NOT a room meter or exact boiler duty. The local pilot includes the first post-intervention opening, but not a third opening after the second afternoon.

See RESULTS.md for the closed-loop comparison. V1 failed the no-regression discomfort gate in both cases; V2 and V3 yielded no material energy savings. Do not promote any of these research arms on this evidence.

## Reproduce from repository and installed Python 3.12 simulator environment
Set CO_AMAP_ROOT to the checked-out repo root (with g8 data and complete pinned simulator dependencies). From this research directory:
~~~sh
export CO_AMAP_ROOT=/path/to/Co_AMAP
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python experiment.py m1_phoenix_native building_train_1/phoenix_5 '2023-07-17 05:00' 240631 576 native
python experiment.py m4_fairbanks_native building_train_4/fairbanks_4 '2023-02-06 05:00' 240632 576 native
python fit.py m1_phoenix_native/traces.npz m4_fairbanks_native/traces.npz
python make_candidate.py m1_phoenix_native/traces.npz m4_fairbanks_native/traces.npz
python make_service.py
python make_trim.py
python check_mechanism.py && python check_service.py && python check_trim.py
# Nb: *_diag is research-only; never enter it into a submission.
python experiment.py m1_phoenix_diag building_train_1/phoenix_5 '2023-07-17 05:00' 240631 576 diag
python experiment.py m1_phoenix_learn building_train_1/phoenix_5 '2023-07-17 05:00' 240631 576 learn
V70_MENU_NOTEBOOK=candidate_service.ipynb python experiment.py m1_phoenix_safe building_train_1/phoenix_5 '2023-07-17 05:00' 240631 576 learn
# Repeat all three for m4_fairbanks with the same second case/seed/date as native above.
V70_MENU_NOTEBOOK=candidate_trim.ipynb python experiment.py m4_fairbanks_trim building_train_4/fairbanks_4 '2023-02-06 05:00' 240632 576 learn
python results.py
python attribute.py
~~~

Full recorded raw measurements are in ../../development_evidence.parts/ (the original deterministic gzip/tar, in verified 512 KiB chunks). From this experiment directory run `python ../../evidence.py --unpack` to verify and restore original bytes before re-reading the raw traces. Compact summaries remain visible uncompressed.
