# V82 attempt_4: hierarchical, holiday-aware room service
Independent research branch, frozen V81 reference. Scenario: Singapore 7, seed 184271, first 4,109 five-minute simulator steps (same period as attempts 1–3). Building headcount, schedule, temperatures, weather, thermal estimator and occupancy forecasts are causally available. No current truth room labels, evaluator loss, archived actions or future measurements are given to the controller.

## Independent ablations
- **Fast**: zero observed building count permits a bounded all-zone setback alternative. Opening hold protects two-step sensor reporting delay and uncertain first arrivals; data gaps, native planner/storage veto, missing mapping, unavailable water heat and inadequate simultaneous recovery capacity leave native unchanged. Native inferred holidays already enter setback. The immediate variant relaxes the opening hold but keeps the recovery checks. A shallow 0.35 K band expansion does not silently introduce a long deep-setback delay.
- **Soft**: replace the native hard per-room vacancy-admission threshold in the selective dry-room service candidate with a smooth posterior permission. Use current and short-horizon future occupancy probabilities, independent flow corroboration, and conservative unconfirmed-room slack. A high occupancy posterior reduces the permitted relaxation continuously. Do not treat a hard classifier decision as actual vacancy. Existing joint AHU/room quantization, cold/hot physical checks, simultaneous two-step recovery and incremental energy/expected discomfort/recovery ranking are retained.
- **Weighted**: in the native robust candidate score, use expected headcount shares in place of a uniform room share for the first 0.5 K of ordinary discomfort, blended with the native penalty and bounded. Beyond that, native slopes and quadratic barriers remain untouched. Include a small expected discomfort component even for native-inferred vacancies; hard safety/validation is unchanged.
- Compare combinations only after measuring the separate mechanisms. All statistics are evaluator-side aggregates and matched causal physical runs, not a future-occupancy replay.

## Build and run
The compact V81 source and notebook are the same frozen revision as the previous attempt. Build via `python build_for_mode.py MODE OUT.ipynb REPO_ROOT`. The external simulator and pinned dependencies are required; set an approved compute inventory and absolute deadline before running. `run.py --mode v83 --steps 4109 --case building_train_8/singapore_7 --seed 184271 --deadline UNIX_SECONDS --no-reference --notebook OUT.ipynb --out RESULTS_DIR` runs the full alternate controller. An evaluator-side matched reference can be supplied instead of `--no-reference`; policy inputs do not change. `test_a4.py` tests monotonic occupancy permissions, uncertainty/invalid inputs, scoring weights, opening hold and recovery gates. `aggregate.py` compares recorded physical outcomes against the instrumented baseline and separately reports scheduled zero-headcount intervals, actual occupied cases (evaluation only), and one-hour recovery after new observed arrivals.

The historical runs used a fresh 60-minute CPU VM authorization, four concurrent simulator processes at most, one shared absolute deadline. For a later reproduction use the current UTC date, approved host and requested duration in a copy of compute.example.json named compute.json; the published runner checks these against the actual host and deadline. The dated historical receipt is separate from the example. No external model or future-label assets are required by the experimental notebooks.

## Verified closed-loop results

Frozen V81 mean loss **0.005357665198**, exact 4,109 complete command vectors and actual losses. 35 complete experimental arms, 13 reproduced all V81 actions exactly. 0 had lower measured loss by more than 1e-10. This is a local matched Singapore 7 comparison, not a held-out climate or leaderboard result. The V82 submission is unchanged.

| Variant | Matched steps | Mean loss | Delta vs V81 | Electricity delta kWh | Peak occupied deviation K | Changed commands |
|---|---:|---:|---:|---:|---:|---:|
| ahu_coast_adaptive | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| ahu_coast_deadline | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| ahu_coast_expected | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| ahu_coast_passive | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| bands_vacant | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| base | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| exact_expected_no_decline | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| fast | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| fast_immediate | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| native_recovery_adaptive | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| primary_no_decline | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| primary_rise | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| primary_terminal | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| weighted | 4109 | 0.005357665 | +0.0000% | +0.000 | 0.2195 | 0 |
| soft_menu | 4109 | 0.005358625 | +0.0179% | -0.954 | 0.2378 | 1554 |
| native_recovery_guarded | 4109 | 0.005358844 | +0.0220% | +0.943 | 0.2251 | 1157 |
| native_recovery_high | 4109 | 0.005358844 | +0.0220% | +0.943 | 0.2251 | 1157 |
| soft_menu_no_decline | 4109 | 0.005360070 | +0.0449% | +0.800 | 0.2531 | 1554 |
| native_soft_close | 4109 | 0.005360457 | +0.0521% | +1.877 | 0.2296 | 1457 |
| soft_menu_guarded | 4109 | 0.005360792 | +0.0584% | -1.300 | 0.2810 | 1555 |
| soft_menu_confidence | 4109 | 0.005361389 | +0.0695% | +0.234 | 0.2324 | 1553 |
| soft_menu_tail_confidence | 4109 | 0.005361510 | +0.0718% | -0.340 | 0.8817 | 1483 |
| soft_menu_tail | 4109 | 0.005361792 | +0.0770% | +1.119 | 0.2483 | 1485 |
| soft | 4109 | 0.005362487 | +0.0900% | -0.655 | 0.2425 | 1555 |
| soft_menu_marginal_tail | 4109 | 0.005363683 | +0.1123% | +1.475 | 0.4813 | 1485 |
| r3_room_checked | 4109 | 0.005364304 | +0.1239% | +3.817 | 0.2255 | 1579 |
| soft_menu_marginal_tail_nativecheck_expected | 4109 | 0.005364572 | +0.1289% | +3.580 | 0.2206 | 1454 |
| exact_expected | 4109 | 0.005364879 | +0.1346% | +4.403 | 0.1711 | 1458 |
| exact_expected_future | 4109 | 0.005364879 | +0.1346% | +4.403 | 0.1711 | 1458 |
| native_soft_tail | 4109 | 0.005366072 | +0.1569% | +3.133 | 0.2332 | 1456 |
| soft_menu_tail_nativecheck | 4109 | 0.005367181 | +0.1776% | +3.861 | 0.2266 | 1455 |
| weighted_primary | 4109 | 0.005368697 | +0.2059% | +5.757 | 0.2100 | 1455 |
| primary_mild | 4109 | 0.005370144 | +0.2329% | +6.250 | 0.2141 | 1455 |
| r3_joint_checked | 4109 | 0.005371591 | +0.2599% | +6.868 | 0.2587 | 1577 |
| soft_menu_multi_tail_nativecheck | 4109 | 0.005391237 | +0.6266% | +14.615 | 0.2223 | 1479 |
| bands | 4109 | 0.005782714 | +7.9335% | +144.480 | 0.8372 | 1583 |

Best completed experimental arm: **ahu_coast_adaptive** (0.005357665198, +0.0000% vs V81).

### Zero-headcount and holiday result
All 13 scheduled zero-headcount readings occurred at 06:00/06:05 requests while the subsequent scored interval already had people. They are delayed observations, not empty holidays. The guarded opening hold and the immediate-but-thermally-fenced fast path each reproduced all 4,109 V81 commands. The ten genuinely empty scheduled intervals occurred at the end of the workday, and V81 already had all AHUs off. Singapore 7 contains no observed scheduled-empty holiday opportunity in this prefix. Synthetic tests validate bounded fast recovery and invalid-input behavior; they are not holiday simulator performance results.

At AHU level, public room posterior sums at most 0.20 identified 17 running AHU intervals, all retrospectively empty (evaluation only). The total loss of the entire building at those 17 intervals was only 0.4937% of the two-week loss, an upper bound on same-interval saving even if all equipment energy magically disappeared, not a recoverability claim. The conservative coasting test vetoed all 17 because predicted unserved temperatures were too hot, not because of cold-room risk. The passive-warming test confirms hot-fence failures; max excess above the recovery-dependent bound was 1.030 K. The independently bounded and deadline-aware coasting ablations are research-only and are explicitly not promoted.

### Posterior calibration and candidate decisions
On the frozen baseline trace, 4,720 room intervals with P(occupied)<0.025 were actually vacant, whereas P in [0.1,0.2) had 23.46% actual occupancy. This evaluator-only diagnostic explains why broadly removing the native low-risk threshold can expose occupied rooms to excess thermal risk. Never supply these actual per-room labels or losses to the controller.
Direct posterior band expansion was substantially worse (+7.93%): the first altered morning command nearly doubled chiller electricity (2.750 to 5.208 kWh) with no scored comfort benefit. Shrinking only native vacant bands modified 3,925 target-room values without changing executed actions. The original selective-service candidate and a soft posterior alternative were also tested from the same state and ranked under an identical energy/comfort/recovery objective; then both were tested with native robust multi-step rescoring. Adding a candidate does not guarantee better actual cost. More accurate expected-occupancy weights were evaluated in the real primary and secondary selectors, as well as future-forecast and terminal-debt weights. The exact expected-person scoring reduced peak occupied excursion from 0.219 K to 0.171 K but increased total loss 0.135%.

The paired phase diagnostic showed apparent opening/core savings but greater losses during declining headcount and closing. The no-decline and rising-count controls reproduced all V81 commands despite thousands of scoring calls. This falsifies a simple independent opening-improvement interpretation: the apparent gains could be propagated thermal-state effects after changed closing actions, not a causal opening win. The gate uses only recent public headcount and causal phase, not fixed building identity or hidden future counts.

### Additional isolated mechanisms
- Multi-strength native/soft candidate menus, per-room marginal resource/expected discomfort/recovery selection and common robust multi-step comparisons preserve original legal equipment and severe safety gates.
- The dormant differentiable R3 service optimizer is used only as a candidate generator, with room-only and joint AHU/room variants, and a common native robust recheck before replacement; no reheat is introduced in dry candidates.
- Risk-tapered and native-only soft amplitudes distinguish adding new uncertain room releases from attenuating existing qualified releases. The stronger recovery-price-only controls isolate the effect of future thermal debt from the occupancy hypothesis.
- Expected-person scoring normalizes estimated headcounts over the building; a uniform probability mass floor preserves uncertainty, and native barriers and validity checks remain independent. Future weights use present causal forecasts, never observed future occupancy.
- Source versions are experimental builders. Only entries in build_manifest.json have measured runs, with exact notebook hashes, matched statuses and simulator summaries. Untested configured modes are not validated controllers. No Kaggle run, hidden target labels, archived action replay or notebook promotion.

### Recommendation
Do not replace V81/V82 on the basis of an exact tie, small single-scenario difference, or an unverified holiday hypothesis. Use the complete comparison and daily receipts to assess actual energy/comfort/recovery tradeoffs; broader occupancy forecasting alone is unlikely to remove the remaining large gap to retrospective optimization.

Final distinction: the best **changed-action** variant was soft_menu (0.005358625, +0.018% versus V81). It still lost. All 13 exact ties were unchanged command trajectories, not genuine improvements. The 2.5× recovery-price control exactly matched the 1.65× control and increased loss 0.022%; the online-uncertainty-scaled recovery price left commands unchanged. The deadline-aware group coasting variant reached the native and independent bounded comparison on all 17 opportunities, but all native score comparisons were invalid and none passed the independent expected-loss/recovery check. The uncertainty-confidence menu reduced some proposal acceptance but did not improve closed-loop loss (+0.070% and +0.072% for the two variants). In total 36 matched physical runs including baseline, 147,924 building-wide five-minute decisions, 50 deterministic tests, all 36 research notebook builds exactly regenerated and below 1 MB. Simulation ended at 01:08:51 UTC within the approved 01:13:20 UTC cutoff.
