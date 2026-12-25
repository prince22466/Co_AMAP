# V72 — learned room-occupancy replacement (research only; acceptance failed)

**Location:** V72 is a supervised occupancy-prediction research package, now in `Co_Kaggle/g8/other_training/v72`. The original evidence and historical receipts retain their immutable bytes and provenance; only active path references and the canonical notebook Markdown/build receipt changed with this relocation. [Relocation verification](relocation_verification.json).

**Integrated count-first prediction extension:** the canonical notebook now adds causal `clock10` current-count correction and `trajectory10` future 60-minute count prediction, with separate public `count_prediction` outputs and the existing controller/admission path unchanged. See [runtime API, model evidence and canonical rebuild instructions](trajectory_prior/README.md). Independent current MAP count MAE improved 1.66%; future 60-minute modal MAE improved 3.22% compared with clock-only histories on common support. Not all metrics improved; no controller-performance qualification.

The remaining documentation below describes the **pre-trajectory** corrected-parent and historical e119 experiments; it preserves their immutable build and model pins.

**Do not promote.** This is a genuine supervised learned count/probability model, not reinforcement learning or a hand-written occupancy rule. It replaces the native per-room vacancy decision. The standalone [Version 72 notebook](../../submissions/submission-nb%20-%20Version%2072.ipynb) now uses the corrected V71 storage controller, SHA-256 `6157baffd5a6fd5fa46d7160671834e8b180a3236fa0c0f887f8feef4ddea456`. Pre-trajectory V72 SHA-256: `4ce210457acdbc8d4f7fa502818e47f989853ce62a15c8c0937c62b52e6195cb`.

**Engineering rebase only.** The trained model remains SHA-256 `22c4b3e989f5c241383fc8adc2d956dbd6c487bc50e29d707c64f649dd082938`. The learned occupancy implementation, model payload, admission threshold, feature transform and runtime memory guard are bit-identical to the historical V72 notebook (`bbdef2fa390bd8aae36049712f8d12a1057ce7fd429da914cb3e85f382ac8f2f`), trained and evaluated with original V71 e119. That historical training reference is not rewritten. All original recorded performance below is for **historical e119 V72**, not the rebased notebook. No refit, recalibration, independent evaluation, or new score claim. See [parent correction, exact artifact pins and tests](parent_rebase/README.md).

## What was trained

Inputs: causal public aggregate headcount, previous actual commands, room thermal innovations/observations and forecast features, current measured physical tank, and public schedule. No native room count/confidence/vacancy label, city-specific ID, native room-cap heuristic or future observation as a model input.

Model: learned signed count-change and magnitude heads, variable-support count filter constrained by the exact public aggregate, future-count transition law, cross-fitted learned reliability classifier and one calibrated joint-vacancy admission threshold. The model outputs expected room counts and current/action/joint vacancy probabilities. Admission directly changes room targets, with ordinary comfort retained on unsupported/uncertain decisions; building-level opening hazard is diagnostic only. Twelve synthetic FIT and three disjoint CAL official-simulator-generated trajectories support training, including separate synthetic same-total transfer scenes in FIT. Six independent prefixes remained separate from fitting/model selection. [Model I/O, data alignment and training protocol](README_V72_FINAL_PROTOCOL.md) is the original pre-evaluation protocol; the final failure is reported below.

## Historical e119 results (not a competition score or a corrected-parent evaluation)

The predeclared CAL admission gate failed: learned admissions **4 correct / 0 false**, only 1/3 calibration groups admitted correct vacancies, recall 4/1,614 ≈0.248%, versus 583 native correct calls. Zero false calls at nearly zero coverage is not sufficient.

| Independent paired prefix panel | V71 mean loss | V72 mean loss | Change | Why it fails |
|---|---:|---:|---:|---|
| 3 ordinary ×864 decisions | .0081344273 | .0083736993 | **+2.941% worse** | weighted discomfort +20.080%; energy/carbon increase; worst cold .343→3.082 K in one case |
| 3 synthetic-transfer ×864 decisions | .00352078 | .00350494 | −0.450% | weighted carbon **+0.293%**, raw modeled kWh +0.219%; occupied hot-tail regression |

Separate panels, not pooled. All twelve actual paired simulator arms completed with matching current/reward occupancy labels and timestamps. These are **864-step prefixes**, not 8,640-step competition episodes or real HVAC trials. No joint reduction in energy and carbon with nonworsening discomfort/tails.

Factual learned count inference on common native-available rows improved MAE in ordinary **1.223→.485** and transfer **1.061→.623**, but this is not a controller improvement. Ordinary factual learned vacancy rank performed worse than native at the same retrospective proposal budget; transfer rank performed better, but fixed admission coverage was very low. Of 473 observed-next-tick changed-room observations in synthetic transfer, learned factual now-count MAE .758 vs uniform .860; actual V72 .760. This supports studying count/movement estimation, not deploying direct vacancy actions. [Full independent results, actual service, tail gates and component metrics](INDEPENDENT_V72_PREFIX_RESULTS.md), [known FIT smoke and engineering correction](RESULTS_V72_E119.md), [complete aggregate component comparison](records/independent_component_aggregate.json).

## Navigate the historical research and reproduce exact artifact bytes

- [Training code](source/train_v72_final.py), [learned count-filter runtime](source/occupancy_model_v72_filter.py), [reliability runtime](source/occupancy_model_v72_reliability.py), [corrected guard](integration/occupancy_model_v72_final_guarded.py), [direct occupancy integration](integration/occupancy_overlay.py) and [historical notebook builder](integration/build_notebook.py). The corrected-parent canonical build uses [parent_rebase/build_corrected_parent.py](parent_rebase/build_corrected_parent.py).
- [Calibration metrics](records/CAL_metrics.json), [data lock](records/data_lock.json), [independent freeze](records/independent_prefix_freeze.json), 12 complete path-neutral [aggregate paired receipts](records/independent_receipts/) and [original execution hash index](records/independent_receipt_index.json). Original aggregate independent report, frozen weights, FIT checkpoint and earlier-reference oversized artifacts are restored byte-exact from the evidence archive, not dropped. Earlier reference studies are distinct and never final trained V72 weights.
- Exact synthetic FIT/CAL ZIP is included losslessly; it contains the 15 generated NPZ arrays and path-neutral index only, **not raw held-out features/labels/actuator trajectories** and not raw measured occupancy. Its inspectable training data, source and recorded digests are preserved. Exact historical refit requires the separately original immutable per-case receipts/config/manifest inputs; relocating/regenerating metadata needs a new reviewed lock. Do not treat archive alone as turnkey exact re-training.
- Original [97-file manifest](PACKAGE_MANIFEST.json), [supplemental exact features.py/adapter-log evidence](evidence/supplemental-source.json), [lossless transport manifest](evidence/transport-manifest.json) and [release verification](release-verification.json). The missing original features dependency was supplied separately so the immutable original manifest remains untouched; independent release restored all artifact bytes and rebuilt both corrected notebook and build receipt **byte-identical**, including exact V71 parent/model/calibrated threshold. The 13 synthetic/adapter tests passed in the corrected fixture; the [exact log](integration/guarded_final_adapter_tests.log) is included.

With repository checkout containing the exact **corrected V71** and Python 3.12 (the canonical V72 pin):

```bash
python Co_Kaggle/g8/other_training/v72/verify_package.py
python Co_Kaggle/g8/other_training/v72/verify_package.py --unpack restored-v72
python Co_Kaggle/g8/other_training/v72/rebuild_notebook.py --repo . --artifacts restored-v72 --out Version72-rebuilt.ipynb
```

All original artifact names and hashes are preserved in the restored copy (including `records/model.json`, `records/notebook_build.json` and `training_data_synthetic_fit_cal.zip`). The immutable `START_HERE.md`, `RESULTS_V72_E119.md` and original experiment records retain their historical context. No source dataset access or model fitting is needed for either historical notebook rebuild. To rebuild the new canonical notebook, run `trajectory_prior/build_notebook.py` on the exact pre-trajectory output above (see its README). To reproduce the historical exact e119 notebook and receipt instead, provide the original exact V71 notebook explicitly:

```bash
python Co_Kaggle/g8/other_training/v72/rebuild_notebook.py --repo . --parent Co_Kaggle/g8/other_training/v71/experiments/historical_e119/candidate.ipynb --artifacts restored-v72 --out Version72-historical.ipynb --historical-e119
```

Do not rerun or tune against the released independent cases. V71 remains the native-occupancy parent; V73 is a **separate** sibling experiment, not based on V72.
