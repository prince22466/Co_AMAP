# Six-hour V82 controller optimization research — checkpoint

**Research only; V82 submission remains unchanged.** Singapore 7, scenario seed 184271, matched first 4,109 steps. Original V81 0.005511301218867411; 8% reduction target 0.005070397121357; promoted, frozen V81 reference 0.005357665198050292. A 6-hour authorized CPU window on 2027-01-01 (01:26:29–07:26:29 UTC) allows up to four concurrent simulations.

The Attempt_5 hot-water audit found zero pump and reheat usage in this hot scenario. Therefore this portfolio investigates the actual room/AHU combinations and their cumulative recovery costs.

## Research methods
- Parameter screen (first 864 steps), then complete matched 4,109-step tests. Prefix scores are not whole-period scores.
- Opening risk corridor: compare fixed native first command to sparse delay, weighted local reductions, and free LP candidates with the same optimized tail, soft expected occupant loss and explicit terminal thermal debt. Extend across the first occupied intervals, not only pre-opening.
- Building-specific room reoccupancy hazard: estimate from completed previous days' own inferred room posterior and observable building headcount, conditional on inferred vacancy, and match the thermal debt budget to physical recoverability. No actual room labels in policy. With three completed prior days, on the matched factual trace 3,350 of 4,338 low-current-probability room intervals in week two qualified at a 0.1 24-step historical hazard threshold; none had actual occupancy within the next two hours. Week one 776 qualified windows, zero actual occupancy. This is diagnostic performance on a fixed trace, **not measured closed-loop savings**.
- Same-state simulator branch bank: legal dry-only local room/AHU motifs for one or four intervals, followed by identical native recovery. Learn a conservative portable contextual ranker from offline paired results. No evaluator loss or hidden labels at live inference.
- Factual archive replay: previously approved good and bad command/loss trajectories are replayed in stock simulator with verified actual score. Outcome-weighted portable trees learn local cooling load and shared SAT proposals from the trajectory's own public readings and prior emitted commands, not from a fixed historical action table. The first-576-step model has a separate chronological diagnostic holdout; the 864-step development model is explicitly same-building calibrated.

## Main diagnostic finding
The retrospective teacher's first-864-step score was 0.005137325 versus promoted V81 0.005454023. Opening chiller use was 25.37 vs 47.18 kWh; closing 53.79 vs 67.77 kWh, while core use increased 370.26 vs 362.68. Actual first-arrival room identity is weakly repeatable (mean Jaccard overlap 0.112 over ten workdays), so memorizing first arrival rooms does not reproduce hindsight gains. Native legal floor and energy balance are preserved. The historical hazard's immediate above-floor headroom proxy is 33.0 kWh, with 80.17 kWh allocated to qualified rooms' mandatory floor flow; neither number is a realizable savings claim.

## Files
The source/ folder holds research Python, deterministic tests and all frozen screen configurations. The results/ folder holds aggregate prediction diagnostics and source hashes; no raw public observations, room identity labels, evaluator feedback or exact first-arrival schedules. Twelve deterministic research tests pass (cold-start identity, no future current-day leakage, missing history, count projection, hazard support, candidate quantization and dry valve, native veto, portable tree and ranker). Complete closed-loop research results will be added when verified.

The scripts are the recorded experimental harness, with the dated inventory/hostname guard deliberately retained. To reproduce, restore the pinned simulator, the frozen compatible V81 notebook and a freshly authorized compute inventory, update date/budget checks for your own execution, and use the same seed. The two archive NPZ inputs originate from other_training/v81/trajectory_search/ and are reconstructed using that directory's manifest/restore script. The runtime model never consumes those archived trajectories; they are used only for offline model construction and evaluator comparisons.

## Completed prefix screen
All 120 arms finished 864 matched steps. 9 lower, 45 score ties (45 exact command trajectories), 66 higher; best v_pulse_blend_close_0.98 0.005433034115, relative to frozen matched prefix 0.005454023411: -0.385%. Full matched tests pending.
