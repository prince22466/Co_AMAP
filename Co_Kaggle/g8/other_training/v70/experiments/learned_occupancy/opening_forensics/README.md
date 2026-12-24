# Learned occupancy verifier: exact next-opening hot-count diagnosis

**Previously exposed Denver5 prefix only.** This is a read-only analysis of already recorded V68, original V70 tank retention, reversible uncertainty guard and frozen learned occupancy-veto trajectories. It does not rerun or alter a controller, train on the diagnostic, open fresh cases, select a revised threshold, or change the score.

## Exact event

The available next-opening block is only nine 5-minute decisions (ticks 1151–1159; 192 actual occupied room-steps), not a full opening hour. Actual per-room occupancy digests and timestamp sequences match across all four trajectories. Hot counts at all prior eight ticks match between V68 and learned. The single extra hot count is **room47 in AHU5, tick1159, interval ending 2023-04-13 06:45:00Z**:

| Frozen arm | Actual scored room47 temperature | Excess above 297 K |
|---|---:|---:|
| V68 | 296.9992370605 K | 0 |
| Original V70 (retention without learned model) | 297.0013122559 K | 0.0013122559 K |
| Reversible uncertainty guard on original V70 | 297.0039672852 K | 0.0039672852 K |
| Trained occupancy veto on original V70 | 297.0037536621 K | 0.0037536621 K |

Learned versus V68 adds **0.0045166016 K**. All-room measured temperatures show room47 is the only room above 297K in learned at this tick, no rooms above 297K in V68, and actual occupied hot count 1 versus 0. Thus the room is logically identified as occupied (the exact headcount in room47 was not separately logged). The matched stock occupied comfort upper bound is 297K. The learned excess is **123 float32 ULPs** above 297K, small but a genuine scored violation; no numerical deadband or tolerance relaxation is warranted.

Total opening hot counts: V68=9, original V70=9, heuristic=10, learned=10. Original V70 had one fewer hot room-step at tick1157, canceling its extra tick1159; matching aggregate totals can conceal a shifted error. Learned reduces the worst opening hot miss from .525635K to .426514K and cold count14→6, but **fails strict opening hot-count nonregression**. Its opening weighted energy, carbon and discomfort are all lower. That does not justify ignoring the additional count.

## Physical/decision context and uncertainty of attribution

At tick1159 all four controllers command AHU5 on, supply target305K, minimum static pressure200Pa, recirculation.70. Room47's effective reheat valve is exactly zero in all arms. The historical decision counter increments eight native p10 choices, not a separately identified occupancy-model action. The learned veto count and room-action count are unchanged at171 and2129 from before the opening; its native inferred vacancy proposals are zero throughout ticks1149–1159. This is not a direct erroneous vacancy widening at the crossing.

| Same-time command or scored observation | V68 | Learned |
|---|---:|---:|
| Room47 temperature before interval (previous scored row) | 296.972534 K | 296.973724 K |
| Room47 damper fraction | .2396404 | .2224489 |
| Command-derived room airflow with stock design/cap (m³/s) | .1515619 | .1406890 |
| Command-derived AHU5 total requested airflow (m³/s) | 1.013922 | .963979 |
| Effective valve sum across AHU5 rooms | .2006945 | .1923348 |
| Actual building-wide water flow (m³/s) | .000355300 | .000344795 |
| Tank before interval | 350 K | 350 K |

At this tick, ambient277.3417K and preceding AHU5 room temperatures imply approximate prior mixed-air upper bounds below291.09K for both controllers, far below room47. The lower learned damper/nominal airflow (~7.17% lower) is consistent with slightly weaker cooling and the crossing; the nominal AHU total is far below the stock20m³/s cap. Other rooms use positive hydronic service, so changing them or their return state can affect shared decisions and mixed-air heat. **Room47 actual delivered airflow, coil watts and exact area-weighted supply were not directly instrumented**; the airflow estimate uses stock VAV design2m³/s at2000Pa, 200Pa pressure and public cap. Do not equate this estimate with measured actual flow or infer causal watts. Previous scored room values only bound a proxy mixed temperature.

Distinct earlier effects are evident: at t1149 native and original V70 chose SAT289K with recirculation .6678, while heuristic and learned chose SAT305K/recirculation.70, all under the emergency decision path; stock tank332.5K versus retained tank350K. By t1154 all use SAT291K, with native room47 damper .36027 versus learned .32391. At t1159 tanks converge, but earlier room/controller trajectories remain different. Original V70 first differs from native action at658 (retention). Learned and heuristic first differ from original V70 at385 (before retention), and learned last direct veto at1018 (~19:00 prior day), long before opening. Thus both historical storage and occupancy decisions can contribute; identical crossing in original V70, heuristic and learned does not prove a unique cause or that the occupancy model alone is innocent.

## Existing corrected-rejoin counterfactual evidence

The separately frozen corrected-rejoin controller's completed original Denver diagnostic has actual hot count zero at tick1159, exact native complete typed actions throughout t1149–1159, exactly matching all opening occupied count/peak metrics and sensed native reference tank332.5→350K, no active service gap. Exact room47 temperature was not separately stored in its log; **zero actual occupied hot count logically establishes no extra occupied crossing**. The room was positively occupied according to the matched four-arm diagnostics. This strongly supports testing the occupancy extension on corrected rejoin rather than original unsafe retention. It does not establish that the combination will preserve service.

## Finite follow-up plan (not executed here)

1. Preserve all frozen original hypotheses and the separately locked untouched second occupancy test. Freeze the new native-hazard learner and corrected-rejoin notebook before a new combination. Neither the Denver room47 outcome nor sealed test labels may choose thresholds or hyperparameters.
2. On predeclared already-exposed training/calibration/development scenarios with fresh seeded resets and complete next-opening follow-through, compare a 2×2 factorial: V68, corrected rejoin alone, fixed native-hazard occupancy verifier alone (V68 base), and exact corrected-rejoin + verifier. Verify native/rejoin ABI and that the learned veto computes its public gateway features on the corrected physical trajectory; tank observations now have a different idle distribution than the original V70 base. Use paired true simulator energy/carbon, room-specific occupied peak/count, and full-opening checks. Separate parent storage savings from learned-occupancy savings. No score attribution from these observational trajectories alone.
3. If the combined candidate still introduces new unsafe opening-room trajectories in development, consider a **causal model-predicted service gate**: compute each legal same-state native and proposed AHU action's one-step and opening-horizon room trajectory using the existing physical model plus a calibrated uncertainty upper bound (train/cal buildings only). During uncertain first-arrival service, retain/veto a changed shared plan only if it preserves occupied or possibly occupied rooms' upper comfort feasibility/no worse predicted excess relative to native, preserves required outdoor flow and room heating/cooling service, and doesn't trade one room's safety for another. Use a held-calibration one-sided joint room/horizon error quantile and abstain when unsupported (including sensor/actuator lag). This is a candidate admission rule using public current/past observations and predicted risks, not a hardcoded room, minutes-of-day patch, arbitrary °K deadband or hidden actual occupancy. Validate against closed-loop outcomes; predictive accuracy alone does not establish safety. Gate strength, confidence and all rollback logic must be selected on training/calibration/development before revision freeze.
4. Only after a single revised combination freezes on the allowed development evidence, repeat the exposed full Denver regression (no post-test threshold change) and report all exact strict gates; separately evaluate a genuinely untouched panel of exact scenario pairs/dates, with fixed model and no cherry-picking. Failure requires another independent split, not adjustment on this known room47 event.

## Reproduce the read-only forensic artifact

Run opening.py with existing diagnostic JSONL artifacts (decompress archived logs where applicable): --v68, --v70, --guard, --learned point to matched 1,160-step Denver traces; --mapping is the recorded learned action-name mapping; --rejoin is the separately completed 8,640-step corrected-rejoin trace; --out diagnostic.json emits source SHA256, exact crossing proof, opening metrics, normalized command interpretation for preceding ticks, and explicit limitations. No simulator files or fresh test data are loaded by this script.
