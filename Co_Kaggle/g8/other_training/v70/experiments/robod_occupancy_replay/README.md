# Frozen occupancy models on ROBOD measured-count replay

**Conclusion: do not replace native occupancy inference with any of the frozen models.** This evidence supports the concern that native occupancy logic and learned categorical models are specific to stock occupancy patterns. On genuine measured raw counts injected into the simulator, native useful vacancy calls collapse to zero; the learned models' fixed 0–2 or 0–3 count support is frequently exceeded. The presence-only synthetic arm is easier but still shows limited service-cohort generalization. The earlier selected augmented-x and H1 (H2 exact alias) remain unchanged; expanded event is reported descriptively, not reselected after this evaluation.

## What the experiment measures

The public research dataset [ROBOD](https://github.com/ideas-lab-nus/robod) contains external office room occupant counts. This experiment takes the first three independently preregistered complete 72h weekday windows, and maps the five measured-room counts into a synthetic simulator building with paired native V68 observation/action histories. Geometry and weather/date mapping are synthetic, heat dose is the simulator's 70W/person, and source counts are held over each 5min interval. **Not measured actual HVAC temperature, energy, or emissions.** Three arms (each 3×864 = 2,592 decisions; 12,960 room-ticks) were fixed before generation:

1. `stock_occupancy`: ordinary original simulator occupancy on the same five-room geometry, control.
2. `raw_count`: measured counts as recorded (no clipping or scaling), realistic occupancy-process stress.
3. `presence_one`: same recorded occupied/empty timing, but any positive count becomes one person. Deliberately synthetic thermal dose, not real counts.

All nine native V68 factual observations/actions were produced without changing the controller or letting models intervene, and saved privately. All 36 config/data/receipt/context digests, exact 864 clock/aggregate checks and 862 action-label t+2 matches per case were independently verified before one-use evaluator release. Every model sees the same factual V68 history within each arm. Private labels are only used offline for scoring. No new training, cutoff tuning, window rejection or test replay. Model-only calls are shadow diagnostics, not control actions; hypothetical vetoes do not prove downstream comfort or E/C gains.

## Original native vs the previously selected learned models

Actual **native-service** cohort: native interpreted service enabled, not empty/EOD, public aggregate positive. In parentheses false vacant occupied room-ticks, not number of people. Rows report true/false admitted; precision uses called-vacant denominator. Recall uses all actually vacant room-ticks in that cohort, including those where no model acts.

| Arm | Actual vacant / occupied room-ticks | Native true / false | Prior selected augmented-x retained T/F | H1/H2 primary retained T/F | Expanded event retained T/F (descriptive) |
|---|---:|---:|---:|---:|---:|
| Stock occupancy | 1,964 / 4,456 | 722 / 0 | 655 / 0 | 704 / 0 | 570 / 0 |
| Raw measured count | 1,327 / 4,703 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Presence-one synthetic dose | 1,327 / 4,703 | 45 / 11 | 34 / 7 | 41 / 9 | 42 / 8 |

- **Stock:** native precision 100%, recall 36.76%, no false runs. H1 retains 97.51% of correct calls (18 needless vetoes); aug-x 90.72% (67 needless), expanded event 78.95% (152 needless). Native equal-call budget remains better than any learned standalone ranker (best x 711 true/11 false vs native 722/0 inside service).
- **Raw measured:** original native full recorded widening has 35 correct calls, but **all occur at zero public aggregate**. In the nonempty cohort (3,564 vacant and 6,096 occupied room-ticks) and actual native service (1,327 vacant, 4,703 occupied), it has zero vacancy proposals. The native departure gate is active on 562 tick rows (2,810 room-ticks), yet no calls. Zero native and veto calls mean precision/retention undefined, useful recall 0—not evidence of safe generalization. A veto can never recover useful vacancies absent from native's proposed menu.
- **Presence-one:** native precision 80.36%, recall 3.39% (7 distinct false-vacancy runs, max 2 ticks=10 min). Prior aug-x retains 41 calls (34/7), precision 82.93%, native proposal retention 73.21%; removes 4 false plus 11 true (4 false runs max2). H1 retains 50 (41/9), precision 82.0%, retention 89.29%; removes 2 false plus 4 true, 6 false runs max2. Expanded event retains 50 (42/8), precision 84%, retention 89.29%; removes 3 false and 3 true, 5 false runs max2. **All expanded-event veto benefit occurs in just window 1**: 5/4→2/1, whereas W2 28/2 and W3 12/5 unchanged. H1 W1 5/4→2/2; W2 28/2→27/2, W3 unchanged. No robust transfer claim from 3 groups. H1 conditional hazard Brier .19359/NLL 1.01681 across 56 native proposals (11 false), not a reliable general-purpose occupancy estimate. H2 is identical H1 weights/cutoffs, not an independent experiment.

The 90/70/50 labels on H1 thresholds are the original calibration-derived cutoffs, not guaranteed target retention. Synthetic presence actual operational results: 50 calls (41/9), 18 (14/4), 2 (1/1); retrospective matched budgets 50 (40/10), 38 (31/7), 27 (21/6). Raw matched ranking unavailable (zero eligible native calls). No threshold changed. Retrospective exact native-budget standalone comparison in presence service: augmented-x 49/7, expanded event 40/16, stock schedule 47/9 at 56 calls; diagnostic only, not a deployable cutoff. Broader positive aggregate exact same budget gives expanded event 54/2; scope substantially changes conclusions.

## Count support and untruncated accuracy

Native is a rule-based vacancy estimator, **not an absolute room-count predictor**, so no invented native count MAE. Compare frozen count models with their schedule and persistence comparators. K2/K3 model classes only represent 0–2/0–3. Real counts remain untruncated, including those beyond model support. Count NLL over all valid labels is infinite when class support is violated; report conditional in-range NLL separately, not an artificially clipped full metric. Actual true-room count>K is an offline diagnostic only; it is NEVER used to abstain online.

| Raw measured stress | Stock K2 | Capacity/seasonal K3 |
|---|---:|---:|
| Aggregate incompatible, of 2,592 ticks | 1,188 (45.83%) | 932 (35.96%) |
| Actual room count exceeds K, of 12,960 room-ticks | 4,221 | 3,630 |
| Room count exceeds K despite aggregate-compatible | 461 room-ticks, 368 ticks | 691 room-ticks, 499 ticks |
| Current model conditioning support in 6,030 service room-ticks | 1,105 (18.33%) | 1,885 (31.26%) |
| Departure-gate support in 2,810 room-ticks | 30 (1.07%) | 165 (5.87%) |

Stock and presence-one have 2,592/2,592 aggregate-support ticks, no true labels beyond cap. Unsupported raw observations retain the frozen model's bounded unconditioned distributions for score accounting. They do not generate model-only supported calls or learned-intersection vetoes. Operationally preserve the original native control fallback; do not erase original proposals, do not use true count support as a gate.

**All-room raw count MAE (people), and action-time vacancy Brier** (lower better), includes all 12,960 raw labels per arm, not only supported or scheduled states. Representative models fixed before test; all 12 model families in exact report.

| Model | Stock now/action MAE; Brier | Raw now/action MAE; Brier | Presence-one now/action MAE; Brier |
|---|---:|---:|---:|
| Stock x | .191/.327; .0865 | 2.158/2.215; .1956 | .231/.309; .2121 |
| Prior augmented-x | .190/.265; .0732 | 1.902/1.974; .1952 | .210/.326; .2187 |
| Expanded event | .143/.187; .0467 | 2.067/2.001; .1490 | .124/.208; .1072 |
| Expanded schedule | .224/.243; .0705 | 1.846/1.866; .1824 | .210/.310; .2077 |
| Expanded persistence | .224/.228; .0732 | 1.978/1.978; .1652 | .215/.219; .1173 |

Broad Brier gains are not the same as active control efficacy. Native-service action-time scores in raw stress: expanded event MAE 3.322/Brier .15615 vs expanded persistence 3.302/.15506 (learned worse); prior aug-x 3.186/.17435. In synthetic presence service: expanded event .297/.14036 vs persistence .236/.12759; departure-gate Brier .14271 vs persistence .06898. Aug-x service .430/.22599. This is strong evidence against assuming the broad model metrics transfer to actual occupancy-control decisions.

**Standalone frozen calls** (never applied to controller) further distinguish broad nonempty versus native service. Raw expanded event 612 true /238 false across nonempty (72.0% precision, 17.17% recall), **only 1/0 in native service** (0.075% recall, one call insufficient). Prior aug-x 0 supported fixed-cutoff calls in either scope. Synthetic presence expanded event broad nonempty 2,148/140 (93.88%, recall60.27%), but actual service 76/27 (73.79% precision, 5.73% recall), below native precision 80.36%; prior aug-x broad 34/27 (55.74% precision) and service 0 calls. The broad presence result cannot stand in for realistic raw-count action quality or native service safety. Full fixed thresholds, model-only, native-veto, support/fallback, event-stratum, per-group error metrics and retrospective ranking evidence are preserved in exact result and derived summary.

## Implication

Native occupancy pattern assumptions (fixed 0.07kW departure signal, inferred 1/2/3 occupant cap and late-day gate) and similarly bounded learned count distributions are not general room occupancy estimators. On raw measured count replay, neither useful native masks nor robust trained alternatives were demonstrated. Presence-only learning is structurally easier but not a proof of count/thermal generalization. A future general model may need occupancy/presence estimation with an unbounded or metadata-conditioned count distribution, measured-process training with rights/permission, calibrated uncertainty, and evaluation on **new**, separately registered measured windows and actual service. This study does not authorize such training or a new test; keep native controller unchanged. No Kaggle score, energy/carbon, comfort, or real-building HVAC performance improvement established.

## Reproducibility / privacy

- `robod_frozen_results.json.gz` contains the exact original evaluator's **aggregate-only** JSON bytes (uncompressed SHA256 `a2238f21df246ffc5dbaf90e699eb5837ed2241c349dc10347d816c8af30145d`); it contains no time-by-room predictions, features, labels or external raw counts. `summary.json` is derived from these metrics, not rerunning models. `summarize_result.py` reads only aggregate output.
- `evaluate_robod.py`, `metric_protocol.md`, `test_evaluate_robod.py`, synthetic fixture log and original aggregate evaluator log are unchanged. Frozen artifacts are the previously archived count-model and hazard-model bundles identified by hash in provenance. No additional learned model or threshold artifact created. The exact evaluator gate needs the original reviewed replay/freeze path-metadata hash and one-use release; portable metadata for review has path fields normalized, exact original immutable digests retained. Do not treat portable metadata as the original release or invoke a second real-label evaluation.
- `local_source_recipe/` and `portable_robod_collection_metadata_only.tar.gz` provide local-only source retrieval plus the 28-file synthetic geometry/config templates and collector relocation recipe. The geometry NPYs are generated floor/zone maps only, not measured labels. Relocation intentionally creates new local config and manifest hashes and would require separate authorization; it is not reuse of the historical one-use release. The portable source recipe retrieves or uses authorized source files **locally**, never republishes raw measured occupancy files, derived labels, real-measured feature arrays, private paths or credentials. Public redistribution license of research-use data has not been established. Source URL/article/hash, synthetic geometry/config plan, data and receipt digests are recorded; reproducible with an independently authorized local research dataset. No further source data/simulation/evaluation executed in packaging.
- `verify_archive.py` and synthetic fixture verify frozen artifact/source/provenance and summary consistency without real measured data. Synthetic fixture uses only fictional five-room inputs and frozen model files; see `metric_protocol.md`.

```bash
python verify_archive.py
python -m unittest -v test_evaluate_robod
# Optional synthetic-only pinned-model fixture (no measured data):
python verify_archive.py --prior-dir /path/to/count-model-bundle --hazard-dir /path/to/hazard-model-bundle --synthetic-fixture
```
