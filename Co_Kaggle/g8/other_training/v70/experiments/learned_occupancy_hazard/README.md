# Native-conditioned occupancy hazard H1/H2 — research only

**Decision: do not deploy. Keep the existing native vacancy inference.** H1 is a genuine trained supervised model, but the second independent stock test contained no false native vacancy proposals. It therefore demonstrates no false-vacancy reduction; H1 unnecessarily vetoed 300 correct native proposals at its frozen operational threshold. H2 added no unique policy-shift observations. No new controller score or 10% V70 improvement is claimed by this study, no controller notebook was changed, and no new closed-loop test was started.

## Model, data and criteria

Instead of trying to replace the native room occupancy estimate, H1 estimates `P(room occupied at the action-reward interval | native permitted a vacancy band, causal observations)`. The logistic model has 42 named causal features (+42 validity indicators; see `hazard_features.py` and `H1/model.json`). Features include native confidence, latch age, observed aggregate-count dynamics, normalized room thermal innovation/noise, past delivered-service estimates, measured/forecast comfort margins, outdoor/tank state and causal history. Neither room identity, building/city identifiers, private true per-room count, actual future room temperatures nor future actions are model inputs. The supervised target is the **later action reward interval** `count_action>0`, separate from `count_now` (gateway aggregate interval). The earlier data pipeline verified exact timestamp alignment and count reconciliation; these are actual simulator outcomes, not fabricated labels or evidence of real-world HVAC performance.

`H1` uses L2 logistic regression (grouped leave-one-trajectory-out regularization grid 0.01/0.1/1; selected C=.01). False-vacancy runs are weighted as events, not thousands of independent ticks; class imbalance is balanced by inverse square-root group-weighted frequency. 12 fit trajectories (layouts 1/2, stock/capacity/seasonal) with 499,968 room-ticks supply 25,705 eligible native proposals and 315 false candidates, concentrated in 15 runs across four trajectories. Two independent calibration trajectories (layout 4 Phoenix and Fairbanks, 93,312 room-ticks; 10,033 proposals, 74 false) determine monotone probability calibration and frozen thresholds. Only schedule-supported, positive aggregate cases with native vacancy proposals are adjudicated. Global emptiness is not a useful localization success.

The controller overlay only retracts native vacancy bands when the fitted risk exceeds the frozen threshold, restoring the original ordinary comfort target; no new vacancy is introduced. Shadow is the default artifact-build mode. Unsupported inference leaves native behavior intact. Unit tests cover reset/prefix causality, reversible latch age, high-risk restoration of the ordinary band, and the unchanged shadow/unsupported path; **this H1/H2 overlay was not run closed loop**.

The primary predeclared criterion was >=30% fewer actual occupied-room vacancy admissions at equal 90% retained native proposals versus the strongest of six frozen comparators, no larger false-run count/longest run and useful true-vacancy coverage. Secondary 70/50% budgets were recorded, not used to select a variant after test. Retrospective exact-retention ranking is a diagnostic only; the fixed calibration cutoff is applied causally tick by tick, and realized retention is measured separately. Only three independent test groups were preselected; no IID room-tick confidence or broad generalization claim.

## Calibration results (not test)

| Method | False admitted at matched 90% | At 70% | At 50% | False runs / longest at 90% |
|---|---:|---:|---:|---:|
| H1/H2 | 14 | 14 | 13 | 2 / 13 |
| Previous frozen learned occupancy | 18 | 5 | 0 | 4 / 13 |
| Fresh latch prior | 38 | 1 | 0 | 6 / 10 |
| Native confidence | 74 | 74 | 68 | 9 / 15 |
| Old latch prior | 74 | 74 | 74 | 9 / 15 |
| Thermal envelope | 74 | 74 | 73 | 9 / 15 |
| Random control | 67 | 50 | 34 | 16 / 12 |

H1 admits 9,015 true and 14 false among 9,029 equal-budget calls (22.2% fewer false than best comparator; below the 30% target). The fitted raw risk cutoff -1.1253082 (~1.13% calibrated hazard) yields 90% pooled calibration retention but 96.6% Phoenix and 81.5% Fairbanks; 16 actual false admissions. Conditional false-event AP improves over the previous learned occupancy score (.303 vs .219 Phoenix; .212 vs .181 Fairbanks), but fixed threshold transfer and actual controller effect are separate tests.

## H2 finite intervention campaign

Two exact safe-rejoin views and two tightly bounded menu-alternative views each ran 576 fit-only decisions. All four policy sources, configs and seeds were registered before execution. We verified all 142,848 repeated room-ticks and 1,787 exact occupancy-transition labels/time bounds, before/after feature and action hashes; **zero policy activations and zero changed actions**. All causal features and labels were exact duplicates of their matched references, so H2 is an explicit hash-pinned alias of H1, not a second fit or enlarged sample. No new training weight or cutoff. The H2 audit contains candidate-only simulator outcomes; original corpus lacks the matched E/C/D meters, so no paired energy or comfort claim is made. Exact fit-only receipts plus path-portable reproducer are archived; raw duplicate arrays are not repeated. The original primary fit/cal simulator corpus remains in the predecessor `learned_occupancy/archives/fit-cal-simulator-data.tar.gz` (repacked archive SHA differs from original; all 14 original fit/cal NPZ and receipt byte hashes independently verified exact against H1, both archive SHAs in `provenance.json`).

## One independent frozen test

The three 864-decision stock scenarios were independently registered, sealed, and opened only after the H1/H2 freeze. Stock configurations and seeds were not modified. These particular trajectories were untouched relative to this registered occupancy/recovery study; this does not assert no one has ever run these public scenarios. H1 chosen by predeclared identical-H2 tie, no test selection or recalibration.

| Independent scenario | Native true/false | H1 actual fixed-cutoff true/false | Actual retention | H1 Brier/NLL |
|---|---:|---:|---:|---:|
| Layout5 Fairbanks5 | 1419/0 | 1419/0 | 100.00% | .000000698 / .0006431 |
| Layout7 Singapore6 | 1290/0 | 1270/0 | 98.45% | .000045350 / .0016321 |
| Layout8 Atlanta1 | 1271/0 | 991/0 | 77.97% | .004514630 / .0207911 |
| **Pooled** | **3980/0** | **3680/0** | **92.46%** | per-trajectory above |

At retrospectively matched 90%, **all methods retain 3,581 true and 0 false**. At 70%, all retain 2,785 true and 0 false; at 50%, 1,989 true and 0 false. Native full has all 3,980 true, 0 false; every method has zero false runs and zero longest duration. False-event AP, relative percentage reduction and bootstrap relative reduction are undefined without a positive class. Descriptive trajectory bootstrap difference is [0,0,0], not evidence of population equivalence or risk absence. The predeclared primary gate is false. Fixed-cutoff comparison: native-confidence 3,681/3,980, old-latch 3,812/3,980, prior learned occupancy 3,170/3,980; each 0 false. H1's Atlanta probabilities are less calibrated than simple native confidence (Brier .00004917, NLL .0070368); lower Brier in some all-negative groups does not establish discrimination. H1 was not promoted, no stock cases discarded or rerolled, no labels supplied here, no new closed-loop launch. See `final-hazard-test.json` for every per-scenario proper metric, native counts, admission/abstention, matched and operational result.

## Audit and reproduction

- `protocol.md` and `H1-source/` preserve the preregistered H1 executable source, source lock and subsequent H2 grouping/identity rules. `H1/` and `H2/` hold exact artifacts/metrics, H2 alias is explicitly marked. `final-hazard-freeze.json` pins all data/source/model/calibration digests and the untouched evaluation split. `receipts/` includes the exact seal, one-use release, input verification and H2 fit-only verification; `final-hazard-test.json` is the exact original evaluator report.
- `approved_new_test_manifest.portable.json` preserves all scenario plans/exclusions/config/seed/source hashes, only replaces run-local registry-key paths with portable names; original executed manifest SHA and canonical scenario-plan SHA retained. No raw second test labels or feature arrays are published. `stock_test_reproduction/` contains the path/manifest-only simulator adapter for independent local regeneration under identical public configs, not the historical seal; **do not use the test scenarios for future fitting, model selection or threshold tuning.** No additional evaluation or simulation occurred while assembling this archive.
- `h2-fit-text-portable.tar.gz` contains source/actor notebooks, configs and all four fit receipts (zero changes), exact fit verification and path-only adapter with original source/archives SHA. Original raw duplicate H2 receipt archive remains separately hashed. The published text archive itself contains no NPZ and does not include any stock-test data.
- `verify_public_archive.py` verifies all immutable evidence, source pins, original/portable manifest identities, fit receipts, test release and aggregate report **without accessing test arrays**. For an optional reproduction of H1 model training on predecessor **fit/cal only**, unpack the predecessor simulator data archive to a separate directory with its manifests and `episodes/`, and use the exact predecessor model/source directory as `--prior-dir`. The path-portable adapter changes only the original manifest byte-identity assertion to the portable manifest SHA; its reproduced artifact source digest necessarily differs, so it checks fitted coefficients, calibration and exact metrics instead of falsely claiming the same artifact hash. Its training command has not been rerun while assembling this package.

```bash
python verify_public_archive.py
python -m unittest -v test_hazard test_hazard_veto
# Optional fresh local FIT/CAL reproduction only:
python reproduce_fit.py --data /path/to/fit-cal --prior-dir /path/to/learned_occupancy --out ./h1-reproduction
# Static shadow notebook build, no simulator or policy verdict:
python build_hazard.py --base '/path/to/submission-nb - Version 68.ipynb' \
  --model H1/model.json --prior-dir /path/to/learned_occupancy --mode shadow --out ./hazard-shadow.ipynb
```

Nothing in this package establishes online HVAC energy/carbon/discomfort improvement or 10% loss reduction over V67/V68. It is an honest bounded statistical study and a negative/inconclusive independent result.
