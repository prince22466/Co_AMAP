# V71 learned tank timing — research-only, no controller change

The original V71 notebook remains frozen. This separate research package includes actual trained native-request survival models and a shadow-only notebook that always returns unsupported for control. No admission changes, no storage cap expansion, no deployment, no claim of improved competition score.

Results:
- Initial sparse model failed held-climate forecasts.
- Enriched 50-tree primary survival passed FIT development screen, but fresh four-group Atlanta CAL failed the storage-relevant standby Brier comparison. Calibration preserves learned weights; early timing improves under a false-alarm tradeoff, not enough for admission.
- Actual physically delivered heat forecast extrapolated badly; no useful energy prediction. Fixed-command scalar retained-inventory utility/risk labels had zero useful completions, including a separate censor ablation.
- Final targeted standby residual improved blocked FIT Brier but failed leave-climate and early-demand requirements. No further fitting.
- Denver independent remains sealed and unused.

Read README.md for exact definitions, metrics, and limitations; records/ for aggregate evidence and exact frozen learned weights; provenance/ for source/data hashes and synthetic FIT/CAL metadata; source/ for collector/transforms/training/calibration code. shadow_only/ contains a separate stand-alone shadow notebook, builder, adapter and research-only physical optimization scaffolding. The calibrated shadow model is unqualified and cannot issue learned commands. Its organizer synthetic fixture tests prove exact causal feature parity and unchanged V71 action bytes, not a simulator or Kaggle gain.

This package is intentionally **text-only**. There are no raw observation/action/label arrays or archives, no encoded raw row data, no Denver independent role inputs/outcomes, and no raw future event-tick or individual precharge-lead lists. Exact generated FIT/CAL feature/label files remain local with digests; only aggregate verification and role metadata shared. Trained model coefficients and notebook embedded learned weights are included as requested research artifacts, not encoded dataset traces.
