# Version 76 runtime correction — 2026-12-27

**Status:** optimized notebook ready for review, hosted runtime still unverified. The V75 submission showed Notebook Timeout. Unoptimized V76 only fixed snapshot allocations. This patch reduces actual local controller work with no intentional change of policy, legal equipment constraints, precision class, learned model, history coverage, or safety gates.

- Exact original parent SHA256: a3458551eb8a0c25d11746a58a72501852de02cf6273f0079f880efb6e82bc7c.
- Optimized notebook SHA256: d57a4d15f30376e8aeb1dd1f4298648ecae141ee5722d60984c283f2e2af252f.
- Official simulator checkout: ebd1ab8591d2713a9933cbb5d5e8cc438e7abd5a.
- Approved CPU-only VM window 16:37:35–17:37:35 UTC; all processes/queue locks released by 17:26:27 UTC. No Kaggle or paid jobs were run. Single physical job at a time; NumPy/BLAS/Numba pinned to one thread. Seed 184271; no manual action overrides.

## Changes

1. **Occupancy:** Use banded coefficient calculations and compact exact-support convolution of nonnegative count probabilities, omitting only exact exterior zeros. Reuse Poisson mass calculations and skip redundant initialization and zero-headcount work. Keep FP64, normalization, impossible zero support and original guarded fallback; changes in summation can differ at floating-point roundoff. No new learned weights, thresholds, artificial occupancy caps, or decreased update cadence.
2. **Candidate selection:** Batch projected physical commands and representability checks, precompute invariant wall/return-air products and reuse equivalent products. Skip only passive scratch updates after the scored future and terminal contribution are inactive; no active horizon truncation, candidate pruning or intentional ranking change. Standalone selector tests covered 42 score/path comparisons. In the actual Atlanta episode, primary scorer aggregate time was roughly unchanged, while secondary scorer aggregate time slightly decreased: not the main source of speedup.
3. **Tank snapshots:** Freeze offline artifact parameters and share only immutable constant data and rolling history rows; mutable controller state remains independent across rollback. Preserve original allocation safeguard and exact supported virtual/real dispatch ordering. No tank-safety weakening.

Standalone coverage: 13 occupancy tests (including all three occupancy patches jointly, rare/impossible support, zero transitions and exact gateway action checks); three selector tests; four grouped tank tests including six earlier snapshot-failure/rollback regressions and rolling history checks. No universally bitwise probability-equivalence claim.

## Actual local physical evaluation

All 15,840 paired decisions, observations and rewards were **exactly equal**, as were weighted energy, carbon, discomfort and maximum occupied-room temperature excursion. Total loss values below are means of the specified run spans, not Kaggle leaderboard results.

| Scenario | Steps | Controller (s) native→optimized | Controller speedup | Full wall (s) native→optimized | Full reduction | Total loss both |
|---|---:|---:|---:|---:|---:|---:|
| Atlanta 5, 30 days | 8,640 | 322.308→161.460 | 2.00× | 1012.524→873.261 | 13.75% | 0.00679964396 |
| Fairbanks 1, 10 days | 2,880 | 44.432→26.877 | 1.65× | 211.956→193.349 | 8.78% | 0.04909092152 |
| Singapore 7, 15 days | 4,320 | 90.669→61.163 | 1.48× | 242.799→210.143 | 13.45% | 0.00534285523 |

The shorter Fairbanks/Singapore windows are not full 30-day qualification. Atlanta transition_joint dropped 91.69→18.30s, overall guarded_reliability_step 200.18→51.36s. Timers are inclusive/overlapping; don't sum them.
runtime-results.json records exact per-case metrics, component-level phase timers, latency percentiles and hashes. The compact paired receipts in profile/*-paired.json retain all original non-trace fields and hashes of the complete original receipts, full ordered action/observation/reward trace and every 288-step trace segment. Trace hash uses SHA-256 of compact JSON (ensure_ascii=True, separators=(",", ":")); all paired hashes matched. The profile wrappers have small overhead and simulator wall times vary by run. Synthetic 52-room gateway fixture (10 decisions) showed occupancy-only 150.5→31.0ms and all actions equal; not an end-to-end hosted runtime measurement.

## Acceptance and outstanding risk

The local optimization passes exact physical parity and speeds up the dominant controller work; it does not demonstrate a guaranteed nine-hour Kaggle submission. Using the published 30 × 8,640 scenarios as a **serial planning assumption only**, 9h permits 125 ms/whole step and 7.5h permits 104.17 ms/whole step before shared startup. Atlanta elapsed alone fell from ~117.19 to ~101.07 ms per tick, crossing that illustrative target for this building. The other hidden buildings, gateway scheduling and simulator/gateway time are unknown. Do not extrapolate 30 equal Atlanta copies or claim the timeout is resolved until the actual hosted run completes with the tested artifact and adequate margin.

## Rebuild and review

From the repository root:
```sh
PKG=Co_Kaggle/g8/other_training/v76
V75="$PWD/Co_Kaggle/g8/submissions/submission-nb - Version 75.ipynb"
BASE=/tmp/v76-snapshot-only.ipynb
OPT=/tmp/v76-runtime-optimized.ipynb
python "$PKG/build_notebook.py" --parent "$V75" --out "$BASE"
python "$PKG/runtime/build_combined.py" --parent "$BASE" --out "$OPT"
sha256sum "$BASE" "$OPT"
export V76_BASE_NOTEBOOK="$BASE" V75_PUBLISHED_NOTEBOOK="$V75" CO_AMAP_REPO="$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
(cd "$PKG/runtime/occ" && python -m unittest -v test_patch_occ test_transition test_sparse test_combined)
(cd "$PKG/runtime/selector" && python -m unittest -v test_selector)
(cd "$PKG/runtime/tank" && python -m unittest -v test_tank_runtime)
```

The snapshot-only comparator can also be retrieved from commit `e893fda5bb4973490675d4740d1157dc95a8e23f`. The top-level V76 build receipt describes that intermediate artifact; `optimized.build.json` describes the final artifact. Use the organizer's simulator dependencies to rerun physical profiles. Example for Atlanta:
```sh
python "$PKG/runtime/profile/physical_profile.py" --repo "$PWD" --notebook "$BASE" --case building_train_4/atlanta_5 --steps 8640 --profile --out /tmp/atlanta-native
python "$PKG/runtime/profile/physical_profile.py" --repo "$PWD" --notebook "$OPT" --case building_train_4/atlanta_5 --steps 8640 --profile --compare /tmp/atlanta-native/receipt.json --out /tmp/atlanta-optimized
```
Other measured cases: building_train_1/fairbanks_1 (2,880 steps), building_train_8/singapore_7 (4,320 steps). All used seed 184271. Use a separately authorized current compute inventory and budget before rerunning any physical benchmark. No full private-test/hosted results. The 9-hour completion gate and 7.5-hour headroom target are separate; 13.0% local savings do not prove either.
