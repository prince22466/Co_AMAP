# V72 — learned room-occupancy replacement (research only; acceptance failed)

**Do not promote.** This is a genuine supervised learned count/probability model, not reinforcement learning or a hand-written occupancy rule. It replaces the prior native per-room vacancy decision while retaining the exact provisional V71 e119 storage foundation. The standalone [Version 72 notebook](../../submissions/submission-nb%20-%20Version%2072.ipynb) is frozen at SHA-256 `bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f`; trained model SHA-256 `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938`. The corrected engineering-only memory guard preserves weights and threshold. No further fitting or threshold changes followed the independent results.

## What was trained

Inputs: causal public aggregate headcount, previous actual commands, room thermal innovations/observations and forecast features, current measured physical tank, and public schedule. No native room count/confidence/vacancy label, city-specific ID, native room-cap heuristic or future observation as a model input.

Model: learned signed count-change and magnitude heads, variable-support count filter constrained by the exact public aggregate, future-count transition law, cross-fitted learned reliability classifier and one calibrated joint-vacancy admission threshold. The model outputs expected room counts and current/action/joint vacancy probabilities. Admission directly changes room targets, with ordinary comfort retained on unsupported/uncertain decisions; building-level opening hazard is diagnostic only. Twelve synthetic FIT and three disjoint CAL official-simulator-generated trajectories support training, including separate synthetic same-total transfer scenes in FIT. Six independent prefixes remained separate from fitting/model selection. [Model I/O, data alignment and training protocol](README_V72_FINAL_PROTOCOL.md) is the original pre-evaluation protocol; the final failure is reported below.

## Final results (not a competition score)

The predeclared CAL admission gate failed: learned admissions **4 correct / 0 false**, only 1/3 calibration groups admitted correct vacancies, recall 4/1,614 ≈0.248%, versus 583 native correct calls. Zero false calls at nearly zero coverage is not sufficient.

| Independent paired prefix panel | V71 mean loss | V72 mean loss | Change | Why it fails |
|---|---:|---:|---:|---|
| 3 ordinary ×864 decisions | .0081344273 | .0083736993 | **+2.941% worse** | weighted discomfort +20.080%; energy/carbon increase; worst cold .343→3.082 K in one case |
| 3 synthetic-transfer ×864 decisions | .00352078 | .00350494 | −0.450% | weighted carbon **+0.293%**, raw modeled kWh +0.219%; occupied hot-tail regression |

Separate panels, not pooled. All twelve actual paired simulator arms completed with matching current/reward occupancy labels and timestamps. These are **864-step prefixes**, not 8,640-step competition episodes or real HVAC trials. No joint reduction in energy and carbon with nonworsening discomfort/tails.

Factual learned count inference on common native-available rows improved MAE in ordinary **1.223→.485** and transfer **1.061→.623**, but this is not a controller improvement. Ordinary factual learned vacancy rank performed worse than native at the same retrospective proposal budget; transfer rank performed better, but fixed admission coverage was very low. Of 473 observed-next-tick changed-room observations in synthetic transfer, learned factual now-count MAE .758 vs uniform .860; actual V72 .760. This supports studying count/movement estimation, not deploying direct vacancy actions. [Full independent results, actual service, tail gates and component metrics](INDEPENDENT_V72_PREFIX_RESULTS.md), [known FIT smoke and engineering correction](RESULTS_V72_E119.md), [complete aggregate component comparison](records/independent_component_aggregate.json).

## Navigate the research and reproduce exact artifact bytes

- [Training code](source/train_v72_final.py), [learned count-filter runtime](source/occupancy_model_v72_filter.py), [reliability runtime](source/occupancy_model_v72_reliability.py), [corrected guard](integration/occupancy_model_v72_final_guarded.py), [direct occupancy integration](integration/occupancy_overlay.py) and [notebook builder](integration/build_notebook.py).
- [Calibration metrics](records/CAL_metrics.json), [data lock](records/data_lock.json), [independent freeze](records/independent_prefix_freeze.json), 12 complete path-neutral [aggregate paired receipts](records/independent_receipts/) and [original execution hash index](records/independent_receipt_index.json). Original aggregate independent report, frozen weights, FIT checkpoint and earlier-reference oversized artifacts are restored byte-exact from the evidence archive, not dropped. Earlier reference studies are distinct and never final trained V72 weights.
- Exact synthetic FIT/CAL ZIP is included losslessly; it contains the 15 generated NPZ arrays and path-neutral index only, **not raw held-out features/labels/actuator trajectories** and not raw measured occupancy. Its inspectable training data, source and recorded digests are preserved. Exact historical refit requires the separately original immutable per-case receipts/config/manifest inputs; relocating/regenerating metadata needs a new reviewed lock. Do not treat archive alone as turnkey exact re-training.
- Original [97-file manifest](PACKAGE_MANIFEST.json), [supplemental exact features.py/adapter-log evidence](evidence/supplemental-source.json), [lossless transport manifest](evidence/transport-manifest.json) and [release verification](release-verification.json). The missing original features dependency was supplied separately so the immutable original manifest remains untouched; independent release restored all artifact bytes and rebuilt both corrected notebook and build receipt **byte-identical**, including exact V71 parent/model/calibrated threshold. The 13 synthetic/adapter tests passed in the corrected fixture; the [exact log](integration/guarded_final_adapter_tests.log) is included.

With repository checkout containing V71 e119 and Python 3.12:

```bash
python Co_Kaggle/g8/rl/v72/verify_package.py
python Co_Kaggle/g8/rl/v72/verify_package.py --unpack restored-v72
python Co_Kaggle/g8/rl/v72/rebuild_notebook.py --repo . --artifacts restored-v72 --out Version72-rebuilt.ipynb
```

All original artifact names are preserved in the restored copy (including `records/model.json` and `training_data_synthetic_fit_cal.zip`), with exact SHA-256 verification. No source dataset access or model fitting is needed for notebook rebuild. Do not rerun or tune against the released independent cases. V71 remains the provisional native-occupancy baseline; V73 is a **separate** sibling experiment, not based on V72.
