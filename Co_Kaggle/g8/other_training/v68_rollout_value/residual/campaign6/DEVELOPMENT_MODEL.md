# C6 frozen development result

The full exact model input/target archives, model and measured audit traces are stored in checked ZIP parts. From the project root run `python residual/campaign6/unpack_artifacts.py` before using data or model links or reproducing the runs. See [artifact manifest](artifacts.json).

**Decision before any fresh holdout:** keep V68 active. Test the frozen candidate means in shadow only. None of the three guards found a material, strict room-safe improvement on two independent development layouts in the crossed out-of-fold comparisons. No performance guarantee is implied by 8,655 rows.

| Evidence supporting the fit | Count |
|---|---:|
| Verified development case-days | 10 |
| Full native five-minute steps | 3,300 |
| Normal action-selection ticks with a usable factual observation | 1,664 |
| Focal AHU factual observations | 8,655 |
| Separate prospectively sampled states with matched incumbent control and changed first action | 6 |
| Distinct changed first actions | 12 |
| Matched no-change control ticks across forks | 1,769 |

The six fresh paired states were not used as additional alternative-action factual examples. Native factual return regression used all ten pristine streams; outer paired calibration excluded a validation state's entire building layout and weather city. Correlated room/AHU readings and overlapping horizons do not make 8,655 independent causal tests.

## What was selected

The best candidate-aware predictor in the prespecified four-model family used **linear ridge, penalty 0.3**. It uses 243 pooled numerical inputs, no model branch named for a building or city. It predicts three measured first-step components and three continuation components for each horizon. The scale of each candidate action contrast was calibrated on held-out development forks, never on this campaign's blind cases.

| Development predictor | Mean grouped component-MAE ratio to constant (lower better) |
|---|---:|
| Fitted constant-rate reference | 1.000 |
| Clock, schedule and weather, ridge 0.3 | **0.960** |
| All pre-action observed/model context, ridge 0.3 | 1.235 |
| Full state, action and first afterstate, linear ridge 0.3 | 1.108 |
| Same plus quadratic principal-component interactions, ridge 0.3 | 1.364 |

There is **no overall development factual win over the constant or clock/weather comparator**. Individual heads can differ; development absolute errors and all grid members are in `results/development_report.json`. The no-action baselines cannot rank actions within one state. Passing an absolute forecast benchmark is not sufficient for choosing the better action.

Cross-fitted next-day action-difference calibration shrank the learned E/C/D contrasts to 0.1414/0.1438/0.1590 of their uncorrected size. The nonnegative native scalar scale was 0.8796 at 50 minutes, 0.6176 at four hours, and **zero** at the next-day endpoint. That last value is the fitted numeric comparator, not a claim that the original V68 rank is a tie. The evaluator preserves raw native ordering separately.

Model SHA-256 `1c250d0e38e8ddcdfafc4e747c367fe9320d6ca85d236534e62f4609a4b1ccf1`. All 13 model tests and five collector tests passed together before the blind phase. See `MODEL_PROTOCOL.md` and the machine-readable freeze for the training targets, feature provenance, grouping, paired support and acceptance, and the precise frozen implementation hashes.
