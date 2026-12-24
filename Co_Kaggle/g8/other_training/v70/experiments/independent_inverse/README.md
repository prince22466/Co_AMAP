# Independent V70 equal-service inverse actuator test

## Predeclared test

Layout 2, Atlanta 3, Apr 24 2023 05:00 local, 432 steps (36h), randomized occupancy seed 240633 and convection seed 240634. First qualifying Monday-through-Wednesday among April 17–May 31 with a complete 36-hour station window inside 12–28°C (observed min/max 13.9–26.1°C; mean 20.2°C). The choice used weather and calendar only, no scores. This is a new development layout for the warm lane, not a heldout or Kaggle test. Date/seed are explicitly controlled; not stock 30-day scenarios.

- V68: exact notebook sha recorded before execution.
- equal2: corrected physical inverse allocator from warm lane, copied and hashed before running.
- equal3: later frozen cap-robust guard, no tuning in this paired case; retain original baseline and equal2 receipt. Additional guard only vetoes an already preferred action if nominal per-room flow ratios cannot safely preserve outdoor ventilation under arbitrary proportional AHU cap; does not reselect another candidate here.
- All actions generated through the official TransferPolicy/get_action, validated against legal simulator action ranges. The only modified evaluator config is start and fixed RNG. Private simulator state used for labels/scoring/diagnostics only, never passed to controller.
- Equal2 and equal3 run with a copied passive physical_audit.py wrapper around original dispatch and candidate dispatch, downstream actual outdoor-air delivery check, and initial/terminal sensible inventory. The original V68 baseline was already running before we added those optional diagnostics; its inventory is not recorded. No inventory-based advantage is inferred.
- Comparison includes each step's weighted loss and zone temperature, paired occupancy SHA, command SHA, measured electricity/gas, weighted comfort, tail, worst room, and next occupied opening (05–10h on day 2). The 36h limit does not test the following days.

## Files
lock.json selection rule; hashes.txt all reviewed notebook/source hashes; check-initial.py exact initial baseline runner; check.py same simulation with extra passive audit and support for equal3; both paired receipts, exact traces/actions; compare.py first equal2 comparison; compare_equal3.py three-way comparison.

Reproduce with repository root and installed simulator dependencies:
~~~sh
export CO_AMAP_ROOT=/path/to/Co_AMAP
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python check-initial.py v68
python check.py equal2
python check.py equal3
python compare.py
python compare_equal3.py
~~~
The executable equal2/equal3 notebook paths are the locally frozen copies; other shared code in repo remains unchanged. Note: a true no-op comparison is based on exact action hash, identical score and sensor trajectory, and equal measured meter totals, not rounded loss. A full heldout V67/V68 comparison and target of ≥10% improvement remains necessary.

## Results (432 steps, all actual simulation)

| Arm | Mean loss | Relative loss vs V68 | Weighted discomfort | Weighted energy cost | Weighted carbon | Electric kWh delta | Gas kWh delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| V68 | 0.00360176908 | baseline | baseline | baseline | baseline | baseline | baseline |
| equal2 | 0.00359731452 | -0.12368% | -0.3791% | -0.1220% | -0.0898% | -0.552020 | -0.024832 |
| equal3 | 0.00359896029 | -0.07798% | +0.000336% | -0.08723% | -0.06156% | -0.399007 | -0.010640 |

- equal3 changed 8 AHU and 66 room commands at fixed states, compared with 27 and 246 with equal2. Under closed-loop evolution equal3 changed 129/432 complete action vectors vs stock; equal2 253. Equal3 is **not** identical to equal2. Equal3 cost was 0.04575% higher than equal2.
- Physical audit showed zero actual outdoor-air shortfall events >1e-5 m³/s, zero emergency or forecast-repair command changes, and no new boiler activation or full heating-to-zero in either candidate. Equal3's largest model nominal temperature difference was only 0.000823 K.
- Occupied room-steps identical 17,871, exact matching room-by-room occupancy digest. Occupied hot step count V68/equal2/equal3 = 375/371/375; cold count 1/1/1. Maximum absolute occupied deviation 0.627899 K unchanged in all three. Next-opening 05–10h weighted comfort-independent occupied temperature deficit totals 8.386749 / 8.362640 / 8.386749 K·steps, worst cumulative single room 1.158569 / 1.158508 / 1.158569 K·steps. Equal3's aggregate weighted discomfort was 4.38×10⁻¹⁰ higher than V68; this is a tiny observed regression, not strict nonregression. Equal2 improved discomfort across the whole 36-hour episode, but not every individual time bucket. No 10% claim.
- equal3's additional uncertainty safeguard reduced savings, a legitimate safety/efficiency tradeoff; do not unlock or retune it based on this independent screen.
- No separate V67 comparison here; no protected blind/layout/station used. Values in all_comparisons.json are enough to independently reproduce the above reductions. All frozen original configs and action/occupancy/temperature/weight traces enclosed.

## Frozen combined inverse + tank-hold follow-up (same exact lock)

At parent's direction, tested one additional **unchanged** notebook: equal3_hold SHA256 bfcc4bfb88effa2941e4868371d69184dc70c44a739bf4bb414e2f3680b15004. This appends independently frozen tank-hold logic after equal3, preserving both superclass mechanisms. No further date/seed/case selection, model fit or tuning. Passive audit identifies the first class in controller MRO that actually implements dispatch (the outer hold subclass inherits that method); only instruments native and inverse returns, never feeds simulator truth to policy. Recorder also includes exact number of tank-hold activations.

| Metric | V68 | Combined | Delta |
|---|---:|---:|---:|
| Weighted total loss | 0.00360176908 | 0.00339892671 | −5.63174% |
| Weighted discomfort | 0.00013042525 | 0.00013044208 | +0.012908% |
| Weighted energy cost | 0.00261885188 | 0.00256694524 | −1.98204% |
| Weighted carbon | 0.00085249195 | 0.00070153939 | −17.70721% |
| Actual gas kWh | 97.258727 | 37.864297 | −59.394430 kWh |
| Actual electricity kWh | 436.730234 | 436.369906 | −0.360328 kWh |
| Occupied cold/hot room-steps | 1/375 | 1/377 | — |
| Worst occupied deviation (K) | 0.627899 | 0.627899 | unchanged |
| Worst occupied room cumulative K·steps | 1.225037 | 1.225037 | unchanged |
| Next-opening 05–10h all occupied K·steps | 8.386749 | 8.388428 | +0.001679 |
| Next-opening worst room cumulative K·steps | 1.158569 | 1.158569 | unchanged |

331/432 tank-hold activations, 6 inverse replacements (48 room commands). 373 complete action vectors differ from V68. All 17,871 occupied room-steps and complete room-by-room occupancy digest matched exactly. No measured ventilation shortfalls at tolerance 1e-5 m³/s, no emergency/forecast-repair command changes, no native all-zero water → nonzero transition introduced by inverse allocation.

Combined loss was −5.55809% vs equal3 alone. Compared to equal3 (which has recorded terminal sensible inventory), combined finished with **higher tank inventory** 97.5333 vs 27.8667 kWh above 294 K (+69.6667), and virtually unchanged air/wall + slab (CV change +0.00787 kWh, slab −0.00300 kWh). Initial inventories exactly matched those two arms. Baseline V68 stock start/end inventory wasn't recorded, so no exact tank inventory comparison against that baseline. Energy measured by actual simulator, not a surrogate; this is not a real-world energy conservation claim or a complete rebound analysis after 36h.

Most savings in this comparison occur when tank-hold is added to the guarded inverse (guarded inverse alone improved 0.07798%); this contrast includes both holding and interactions. Hold-only was not run on this case, so component attribution is not a full factorial. Because the **10% threshold** and **strict no-discomfort-regression** conditions both fail here, do not promote this arm based on this independent screen. A longer episode with multiple openings, independent heldout building/weather and exact inventory readiness remains required. No holdout accessed.

Reproduction: additional arm equal3_hold supported by updated check.py, use python make_frozen.py to regenerate all three frozen candidate notebooks and verify SHA, then python check.py equal3_hold and python compare_combined.py. Persisted equal3_hold/result.json, config, action hashes and physical scorer traces include input/output provenance and complete numerical audit; combined_comparisons.json verifies matching occupancy/config and weighted scores for all four arms.

Restore raw recorded measurements first: `python ../../evidence.py --unpack`.
