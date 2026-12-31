# V81 adaptive-controller promotion

The standalone submission notebook at `Co_Kaggle/g8/submissions/submission-nb - Version 81.ipynb` now enables the **exact configuration** of the best measured causal candidate (`V85_open_risk.ipynb` + `lp_open_risk.json`). This supersedes the earlier V81 submission notebook on this PR only; the original V81 is preserved at commit `074b4cf846fd901d7a682de5c667b47d64fb5d8c`. It retains the original thermal experience model and native safety paths, plus the guarded causal event/heat occupancy model, selective room service release, online opening-history corrections and risk-weighted opening LP. The learned trajectory motif prototype, teacher and hindsight/oracle diagnostics are **not enabled**.

## Measured research benchmark (before packaging)

| Singapore 7 (4,109 matched steps) | Mean loss |
|---|---:|
| Original V81 | 0.00551130121887 |
| V84 guarded | 0.00536347213084 |
| Risk-aware opening LP | **0.00535766519805** |

2.788% improvement over original V81; 8% target not reached. Peak occupied excursion 0.219482 K. Singapore 6 (864 steps) improved from guarded 0.00376918989432 to 0.00376454686647, with identical discomfort and peak. This is limited independent-layout evidence, not a broad qualification or a Kaggle leaderboard result.

## Standalone packaging and verification

- Source notebook SHA256 `0f7a78a8b8d3c16ba79140cb276d2a61f3d30c2a2b887bb40cc8e9ddbeb179ba`, winning config reproduced exactly from the recorded summary.
- The submission embeds dependency source under private module names and numerical parameters of the three exact fitted artifacts (pulse, heat, opening prior); no pickle or raw observation rows, teacher tapes or evaluator labels. No filesystem model dependency or external model download. Compatible sklearn numeric tree traversal is used when possible; a NumPy traversal fallback is available. Both use identical split/missing-value and sequential accumulation rules. SciPy supplies the LP solver and logistic link.
- Model exports checked against the trained models on 512 synthetic rows **per model**, including missing values and exact/adjacent split thresholds: four predictors had bit-identical raw predictions in both traversal paths and identical probabilities/regression outputs; isotonic outputs also identical. See `model_parity.json`.
- 600 consecutive public-observation callbacks from the actual winning physical trajectory replayed through the standalone notebook with **zero changed building-wide actions**, including the second morning opening. Exact normalized action vector equality, gateway type/shape/range validation, zero physical simulation calls and no evaluator feedback. See `replay_receipt.json`. A new full physical run of the packaged notebook and hosted Kaggle runtime remain unverified. No Kaggle upload or merge performed.
- The full code cell and inference server cell compile, and two builds are byte-identical.

## Rebuild

Restore the preceding `round4_research` code archive using its manifest; preserve the original `causal_service/closedloop/` hierarchy. Place this directory at `closedloop/v81_promotion/`; restore the archived `round4/lp_open_risk_4109/summary.json` (or copy `singapore7_tested_summary.json` into that location) and copy `dependencies/stream_features.py` and `portable_inference.py` into `occupancy_return/`, `dependencies/v82_runtime.py` into `occupancy_integration/`, and `dependencies/opening_prior_features.py` into `closedloop/`. The archived three fitted joblib artifacts are used **only by the offline export**, with Python 3.12, sklearn 1.6.1, NumPy 2.0.2, SciPy 1.16.3, joblib 1.6.0. Run `python v81_promotion/export_models.py` then `python v81_promotion/build_submission.py`. The `frozen_models.npz` model parameter bytes are embedded in the resulting notebook, not a separate runtime input. The private public-observation replay fixture and metadata are needed only to repeat the integration verification; neither is published with this update. No simulation or new runtime budget is required to rebuild the notebook.
