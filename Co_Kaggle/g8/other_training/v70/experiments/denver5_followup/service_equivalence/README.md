# Tank retention service-equivalence experiment (reopened Denver5 only)

**Research on the previously failed Denver5 case; neither a frozen independent panel nor a promotion claim.** Original V70 and the locked independent receipts remain immutable. No other former holdout is read or simulated. A revised candidate can only be independently assessed after a fresh freeze on a NEW panel selected separately.

## Observed physical mechanism

On the archived complete stock pair (`/tmp/v70-bench/locked_panel_v1/case1`), original V70 loss .00321206049 versus V68 .00326884585 (−1.737%), but worst occupied cold 1.318176→1.451019 K and hot .752014→.878998 K. Weighted E/C/D improve in aggregate, but hot count603→609, and opening cold peak worsens. The two target rooms are room58/AHU6 (cold t4320) and room70/AHU8 (hot t1011). See independent physical replay in `/tmp/v70-denver5-diagnosis/physical{68,70}/rows.jsonl`.

At steps658–851, V70 retains the measured 348.5 K tank while V68 cools toward310 K. **No hydronic flow and identical target room temperatures** through t862. At t852 both demand the native 350 K water target; the incumbent needs 16 heating slew ticks. At first active service t863, the same native air/water action is emitted, but actual coil input differs:

| t863 room58 | V68 | frozen V70 |
|---|---:|---:|
| Coil water input K |337.5|350|
| Actual next tank K after step |340|350|
| Supply air K |290.452216|290.452216|
| VAV water valve fraction |.96460533|.96460533|
| Flow water m³/s |.0000166691623|.0000166691623|
| Air m³/s |.19423369|.19423369|
| Reheat W |3278.1531|4149.1168|
| Net delivered room W |2666.2482|3421.9670|
| Post-solve zone K |293.061859|293.553345|

The first action differences are purely storage, no air service change. The larger real first coil dose changes building state and V68 feedback; room70 is already affected by +.005157K at that step despite zero reheat. Both measured tanks reach350 at t867, but later controller choices diverge. At t1011 room70 has zero reheat in both, but actual air .12270/.06325m³/s and supply290.25/294.94K, leading to occupied excess .879K in frozen V70 versus zero in V68. A simple local hot reheat cap cannot explain/fix this delayed air-service change. Suppressing only spell658–851 is an independent causal diagnostic owned by the benchmark agent, not a deployable schedule rule. A second retention spell begins t978, after the first thermal perturbation.

## Revised physical service method

Maintain a causal hypothetical lower **reference tank** using native no-retention water setpoint and measured full heating/cooling slew (at least three stable actual observations of each). Use exact real sensor alignment up until a retained-tank divergence, and resynchronize when observed actual/estimated reference converge. Keep actual `ctx_tank`, previous sensor/command, observed HVAC slew adaptation, and V68 recovery history untouched; reference is an explicit conservative planning capacity, never a modified gateway observation or training label. Same logic operates on all supported boilers; abstain on instantaneous boiler/ASHP, unknown/ragged sensors/gaps, insufficient stable slew or a non-stock header resistance.

The V68 planner uses conservative reference for its existing heating-capacity guards only. V70's no-flow storage decision remains physically priced from its measured inventory and learned recurrence. The reference native command is kept separately from actual retained setpoint; active water temperature target remains native350K. When actual coil input is warmer than the reference, use the public zero-header-resistance water-loop equation and measured pre-command temperature:

```
q_ref = min(W * v_ref * (T_ref - S), C_air * (min(T_ref,T_discharge)-S))
v_actual = v_ref * (T_ref - S) / (T_actual - S)
q_actual = min(W * v_actual * (T_actual - S), C_air * (min(T_actual,T_discharge)-S))
```

Require positive gaps and equal capped coil duty within floating-point tolerance, do not alter any AHU air commands or ventilation. Re-encode shared pump pressure and normalized relative valves from the feasible effective flows. Keep exact zeros. This reduces water flow only to preserve the same modeled coil heat with hotter stored water; no changes to simulator scoring, tank heating target during active service, or metering. The actual input at t863 is measured 337.5/350K *before* that command's final tank temperatures340/350, so the correct physical ratio is (337.5−290.452216)/(350−290.452216)=.79009. A first scratch prototype mistakenly used predicted next tank; it stopped after 144 matched pre-intervention steps, with no affected action or outcome retained. Corrected source uses measured pre-command tank and representable flow in pending thermal prediction/reconciliation; model return/supply uncertainty means exact real heat equivalence must be measured, not assumed.

Frozen for this reopened diagnostic: `service-precommand.ipynb` SHA `e4be749ba64f434394a496683000416d33c0b962db1922b9e50ecf4747240b10`.

```
python build.py '/tmp/v68-value-repo/Co_Kaggle/g8/submissions/submission-nb - Version 68.ipynb' service-precommand.ipynb --hold-source /tmp/v70-physics/tank_hold.py
python test_service.py  # 8 deterministic mathematical and actuator encoding checks
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/v70-bench/cache-final MPLCONFIGDIR=/tmp/v68-cache/matplotlib /tmp/v68-value-venv/bin/python run_prefix.py --repo /tmp/v68-value-repo --notebook service-precommand.ipynb --notebook-sha e4be749ba64f434394a496683000416d33c0b962db1922b9e50ecf4747240b10 --archive /tmp/v70-bench/locked_panel_v1/case1/v68 --out precommand-prefix1180 --steps 1180
```

The diagnostic runner was adapted from the benchmark agent's side-effect-free physical capture. Stock config, seed701613, same occupancies/timestamps and exact V68 actions/score before the first hold. After intervention, record actual weighted rewards, actual coil service, room observations, native/retained tank, full-room counts/tails and model compensation. No evaluator state enters controller. A full closed-loop validation (only this reopened case) uses an exact copy of `run.py`/`terminal.py` with the local single-case `panel.json` and source pin. Any future validation on new cases must be managed independently by parent.

### Evidence-order correction (third isolated attempt; no performance tuning)

The `e4be749b...` pre-command delay-corrected version replayed **720 exact native actions, with no hold activation**, before being stopped. The trace explains why: on t276–279 stock tank rises340→342.5→345→347.5→350 K. Three transitions are full observed partial rises toward a still-distant target; the fourth is target-clipped. V68's mode detector declares lag only after the first real rise, but `_service_prepare` was running before that label update and discarded the first valid partial observation. Only two qualifying rises remained, so the intended 3-sample gate abstained at t658 (despite 3 true measured .5 K cooldowns, t655–657). That is an observation ordering issue, not an outcome-motivated threshold. The corrected helper learns from physical partial transitions while mode UNKNOWN but still **requires confirmed lagged (`instant_boiler is False`) before arming**. Instant mode/unsupported plant cannot activate. No clipped sample counted, no sample-count relaxation, no city/layout/room/time-specific rule.

New separately named notebook `service-precommand-slew.ipynb` SHA `d2dad1764bbc6a51b06e0da5f0d8b41591180698fccd805c3f79e2fb309c2008`. Previous prototype notebooks and truncated no-intervention traces preserved, and old method source kept at `methods-precommand-strict-rate-abandoned.py`. Four new pure tests (`test_history.py`) verify exactly this causal evidence-order scenario, confirmed-mode gate, non-stock hydraulic fallback, reference vs actual sensor-history separation, and pre-command pending correction. Together with 8 pure physics tests, all 12 passed. Revised matched prefix command replaces the notebook, source SHA and output directory (`slew-prefix1180`) in the above command. Only results from completed exact matching and actual changed service count as evidence.

### Completed 1180-step matched prefix, source d2dad…

Pre-intervention actions and rewards were exactly V68 through t657; first changed t658. All detailed solved room temperatures remained identical until first compensated service. At t863 every discrete action and every non-water continuous action is identical to V68. Only shared water pressure and 31 reheat valve values differ. Direct room58 measured coil input350 K, reference337.5 K, actual SAT290.452216 K, air.1942336896 m³/s, physical water flow1.31698224e−5 m³/s, reheat **3278.0970 W** vs stock3278.1531 W (0.056 W absolute error). Room58 T293.061829 vs293.061859K; maximum across all solved rooms 3.0518e−5K. Neither a metering trick nor new air-service reduction. Five compensated actions t863–867 until both tanks reach350. The next actual controller adaptation is independent (no forced replay or synthetic temperature observations), so other room trajectories can differ slightly.

At step981, frozen V70 false-vacancy cooling collapsed to .0632456 m³/s, room70 T297.295685K. Revised flow.44020868 vs native.44019258 and T296.992004 vs296.992035K. At exact offending occupied step1011, revised room70 **296.958557K identical to V68**, actual flow.12270853 vs.12270435 and supply290.25K. Frozen V70 was297.878998K, flow.0632456/SAT294.9443K. Retained inventory remained active (227 hold steps by t1011 vs frozen228). This preserves the storage savings and removes the initial delayed hot trajectory by separating heat service from storage. Independent first-spell suppression by benchmark agent also recovered the V68 thermal path at t1011; it is a causal diagnostic, not deployed logic.

| Prefix metric | V68 | frozen V70 | revised d2dad |
|---|---:|---:|---:|
| Weighted loss | .002966909785 | .002809880692 | .002763331166 |
| Weighted energy | .001022858992 | .000974188194 | .000973308469 |
| Weighted carbon | .001843059250 | .001695561537 | .001692566660 |
| Weighted discomfort | .000100991544 | .000140130961 | .000097456037 |
| Raw gas kWh |1676.3781|1534.8152|1531.9409|
| Raw electric kWh |198.1981|198.0811|198.1441|
| Cold/hot counts |33/138|13/170|30/138|
| Worst cold/hot K |.3837585/.5256348|.2443542/.8789978|.3837891/.5247192|
| Opening cold/hot counts |31/29|11/28|28/29|
| Opening worst cold/hot K |.3837585/.5256348|.2443542/.5249329|.3837891/.5247192|
| Final actual tank K |350|350|350|

**−6.861% vs V68, −1.657% vs original frozen V70** on this reopened prefix. All step clock stamps and occupied-room counts match; target rooms' actual occupants also exact. Candidate's raw meters are direct; incumbent prefix raw gas/electric are reconstructed from the independent official E/C linear equations, and formula verified against candidate's direct meters (<1e−6 relative). The revised worst cold increases .0000305 K vs V68, deliberately disclosed; peak gate is not universally passed. Original full-Apr24 cold peak remains untested at this point. 355 retained actions, 12 compensated service steps, largest reference gap40K, model representable coil error2.0432e−6 kW. The full prefix receipts, actual target room/coil/thermal frames and input SHA receipts are `slew-prefix1180/receipt.json`, `rows.jsonl`, `mapping.json`, and `prefix-comparison.json`. The latter generated by `compare_prefix.py` with exact original locked archives and benchmark agent's actual-physics replay.

### Full reopened Denver5 diagnostic

Launched the *unchanged* d2dad… candidate for all 8640 stock steps, restricted to this formerly failed case alone. It uses copied benchmark evaluator plus four end-of-run diagnostic counters and terminal audit; original benchmark logic/stock config/seed unchanged. No altered data or private scorer inputs. The revised case is development now; no new independent or other former heldout case accessed.

```
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR=/tmp/v70-bench/cache-final MPLCONFIGDIR=/tmp/v68-cache/matplotlib /tmp/v68-value-venv/bin/python terminal.py --repo /tmp/v68-value-repo --case building_train_5/denver_3 --phase dev --version 70 --notebook service-precommand-slew.ipynb --steps 8640 --out denver8640
```

Full evaluator source SHA `7dd4f9d68032901598527793e5f0ff5f0f7e9af20a8927612c7cc5696af1c3ec`, terminal SHA `7ff1ed33914744eac47c646e5098d89d8e4438ce84f73830e4d42190060791b9`, single reopened development panel SHA `3a971fb917e4a9d0d666c6a0d36707de42c21f56ff235d12bc57d1321e6795d0`. Await complete 8640-step receipts; don't extrapolate prefix result.

### Independent causal suppression and second service restart

Benchmark agent's one diagnostic-only suppression of **only** original hold steps658–851 reproduces native actions/rewards exactly for steps658–978. The later separate hold can still activate, yet room70 at t1011 is exactly V68 296.958557K. This confirms that first completed service disturbance (not a local reheat effect in the hot room) caused the false-vacancy cooling collapse. See `/tmp/v70-denver5-diagnosis/suppress658_851/receipt.json` and benchmark full physical `diagnostic_final.json`. Suppression is deliberately not a controller rule.

Second original retention spell978–1098 leads to different coil water at Apr13 step1149, reference332.5 versus frozen350 K. Native actual room58 reheat1387.385 W and T290.567047K; frozen V70 1923.625W and290.901001K. Revised r2 has actual350, reference332.5, reheat1378.811W, T290.562256K (−0.00479K vs native, not +.334K). Non-water actions slightly differ by then due previous feedback; seven additional compensated actions through1155. Both isolated high-tank service disturbances are substantially attenuated. The full stock benchmark's first 1180 persisted actions, timestamps and rewards were independently reconciled bit-exact to the instrumented diagnostic prefix, establishing diagnostic hooks did not change candidate behavior.

### Exact original cold mechanism (diagnosis, not revised full result)

Original V70 has only 315 retained steps through t4370—the two April11/12 spells. By April23 weekend there are no new retention actions, both measured tanks350 K, zero water flow, and max solved room differences ≤3.05e−5 K through t4314. Model history nevertheless differs: room58 gain .6234188 vs .6255997 and memory .55245 vs .56216 at t4251. Recovery starts at exactly t4315 from the same measured room58 286.177K, same water availability. At t4318 both already exceed lower band (294.4149/294.4725), then cool. At first occupied t4320, V68 versus frozen V70: valve .549903/.525238, damper .500716/.479296, actual flow .317/.303m³/s, reheat7329.71/6992.34W, net delivered5629.58/5413.49W, T292.681824/292.548981 (cold regression +.132843K), while tank/coil both350 K. Persistent online-model state differences and underprovision/oscillation cause the proximal cold regression, not a colder tank or a later commanded preheat start. The service-equivalence experiment attenuates the earlier dose disturbances, but only the complete revised stock trajectory can establish April24 improvement. This evidence was relayed independently to the recovery lane. No posthoc city/layout/room conditions added.

### Adaptation-invariance alternative (not implemented/tested; no new candidate)

Physical service equivalence is necessary but does not force the legacy model's online-learning trajectory. At t1179 room58 learned gain/memory were V68 .641057/.608969, frozen V70 .636818/.597110, and revised r2 .546707/.574711. The revised implementation uses more complete physical reheat estimation (representable valve and measured pre-command temperature) for compensated steps; V68 had predicted nominal350K then applied its existing bounded .65kW reduction. Even when actual room service nearly matches, this different pending forecast changes subsequent gain/memory estimation. That is a model-distribution shift, not a sensor falsification. In the complete persisted April17 day of the full ongoing r2 replay, cold counts rose63→112 (hot4→3) and weighted discomfort sum .063612→.131082; worst cold t2455 .45648→.99762K. The new hot repair does not by itself establish global safety. The full stock replay continues unchanged.

An independently testable future alternative would preserve the incumbent *reference service planner's* calibrated pending forecast under its native equivalent flow and the explicitly estimated reference pre/post tank. The physical allocator still uses true actual measured tank and real valves to deliver the reference coil duty; actual room sensor labels and true actuator/tank history remain untouched. Reuse the original V68 cold-tank forecast smoothing (bounded .65kW reduction, no new fitted threshold) for the reference planner, with a separate actual power estimate for audit/physical safety, rather than introducing a one-sided change in predicted-power features during only the compensated actions. This tests separation of storage/actuator optimization from online room-response identification. It must not pass estimated reference states off as measurements or force controller replay; actual subsequent observations remain the learning labels. Alternatively, the independent standby-rejoin design can physically converge both tanks before active water use, reducing the need for any inverse or estimator change. No further tuning/launch in this lane pending completed d2dad full result and coordinated fresh-candidate freeze.

### Exact April24 focused verdict in revised full trajectory (completed persisted prefix; full ongoing)

The original cold focus **is not repaired** by inverse service matching alone. At exactly step4320/2023-04-24T06:10Z, archived V68 worst occupied cold1.318176270 K, frozen V70 1.451019287 K, revised d2dad **1.449523926 K** (only .001495361K better than frozen V70, still +.131347656K vs V68). All three traces contain exactly one cold occupied room and no hot at that tick; stock aggregate trace doesn't independently identify revised room ID. Next cold focus t4322 .096221924/.125701904/.126373291 K. Through 4876 fully persisted matched stock rows the revised means are loss .004067347596 vs V68 .004104733582 (−.9108%), weighted E .001129132119 vs .001141513791, C .002846005747 vs .002882876830, D .000092209730 vs .000080342961 (higher). Cold/hot counts569/253 vs520/255. Worst cold/hot1.449524/.524719 vs1.318176/.525635; frozen V70 worst1.451019/.878998. Thus the original hot tail is repaired but the full episode's strict cold max gate is already mathematically unreachable against the known V68 complete cold maximum1.318176, and cumulative comfort trend is unfavorable. Complete the unchanged full experiment for accurate energy/comfort/inventory outcome as assigned; **do not promote d2dad based on the prefix hot success**. This is negative evidence supporting the alternative service-model invariance/rejoin and direct risk-model lanes, not a basis for a Denver-specific threshold.

## Completed full 8,640-step reopened Denver5 diagnostic — reject d2dad for promotion

The full candidate completed in 2178.41 seconds. `compare_full.py` independently reconciled exact stock physical input hashes, simulator source and dependency versions, initial/terminal receipt bindings, all occupied-room counts, all time/occupancy hashes, step traces and score/room summations. The baseline's independent V67 shadow matched V68 at every step. The first changed action remains t658, 4693 gateway actions differ over the month. All 181,319 occupied room-steps and 6207 opening-hour occupied room-steps match between the three arms. Original locked V70 and all prior holdout sources/receipts are unchanged. Only the reopened Denver5 case was simulated.

| Complete episode | V67/V68 | Original V70 | Revised d2dad |
|---|---:|---:|---:|
| Weighted loss | .003268845847 | .003212060491 | .003227883713 |
| Weighted energy | .000960141704 | .000947611222 | .000947250891 |
| Weighted carbon | .002231413608 | .002191801473 | .002191224197 |
| Weighted discomfort | .000077290537 | .000072647795 | .000089408623 |
| Raw gas kWh |15410.3538|15132.0528|15128.4166|
| Raw electric kWh |888.1020|888.1430|887.5979|
| Cold/hot counts |734/603|688/609|781/602|
| Worst cold/hot K |1.318176/.752014|1.451019/.878998|1.449524/.752014|
| Opening cold/hot counts |153/126|109/127|148/128|
| Opening worst cold/hot K |1.318176/.565887|1.451019/.565887|1.449524/.565887|
| Room58 full cold count / peak K |47/1.318176|46/1.451019|62/1.449524|
| Room70 full hot count / peak K |35/.752014|41/.878998|35/.752014|
| Terminal actual tank K |350|350|350|

**Hot repaired; cold failed**. The first original hot peak at t1011 is eliminated exactly, and revised actual full worst hot returns to native .752014 K at native step7625. The original Apr24 cold peak remains1.449524 K at exactly4320 in room58 (vs1.451019 frozen V70 and1.318176 native). Weighted loss is 1.2531% smaller than V67/V68, but 0.4926% worse than original V70. Energy −1.3426%, carbon −1.8011%, raw total −1.7329%, and discomfort **+15.6786%** vs V68. The revised global/opening strict room gate fails; neither the requested general10% nor a comfort-safe improvement is demonstrated. Per-room diagnostics: 8 rooms increase cold counts (largest31), 4 increase hot counts (largest1), 26 increase room-level cold max (largest.361725K), 4 increase room-level hot max (largest.000122K). These room-specific diagnostics are stricter detail, not a substitute for the original global/opening benchmark gate already failed.

Raw purchased energy drops282.441kWh (gas−281.9372, electric−.50405) with same ending tank; terminal sensible inventory is −1.67837kWh CVs and −1.67318kWh interior mass relative to native, not a lower tank carry credit. Actual ending room temperature differences range −.435425 to +.036957K; disclose these rather than infer next-day safety. 1865 hold steps, 26 compensated service steps, largest causal reference gap40 K, model representable coil-error max6.01044e−6 kW. The exact physical first-step hot-repair evidence remains useful scientifically; long-run adaptive-model and occupancy path dependence invalidates its promotion, motivating the independent rejoin and robust learned-room-service work.

Full raw results: `denver8640/{receipt.json,trace.csv.gz,terminal.json}`, `full-comparison.json`. Reproduce comparison:

```
python compare_full.py --v68 /tmp/v70-bench/locked_panel_v1/case1/v68 --v70 /tmp/v70-bench/locked_panel_v1/case1/v70 --revised denver8640 > full-comparison.json
```

Full receipt SHA256 `6f86e0c2fbd34445ff9f0c1e264ecbb4514abccce24e540c8774943a84586f95`; archive V68 `9f23d21374583c3d62a71aea99dd39b5cd4231c9f58b45c82fa8569f57bc257d`, original frozen70 `6c3cfffdc519e8c2dceb41c57ac45030470f1f2acf21ef8e8f3f4e5434d19b08`. No further candidate tuning or other old/new blind case access in this lane. No push by the physics agent.
