# Six-hour V82 controller optimization: final research report

Singapore 7 only, stock simulator, seed 184271, matched first 4,109 five-minute steps. Authorized compute window 2027-01-01 01:26:29–07:26:29 UTC. Frozen V82 submission remains unchanged. **Target reached: no.** No Kaggle job or cross-building claim.

Completed 99 full matched stock test arms (including exact no-op controls), plus 120 completed 864-step prefixes. 16 noncomplete full-run receipts were retained separately and are not compared as full results. Final packaging replay receipts are separate from optimization trial counts.

## Matched full-period results

| Controller | Mean loss | Reduction vs original V81 | Reduction vs promoted V81 | Peak occupied excursion | Cumulative comfort change vs promoted |
|---|---:|---:|---:|---:|---:|
| Original V81 | 0.005511301 | 0% | — | — | — |
| Target | 0.005070397 | 8% | — | — | — |
| Promoted V81 (SG7_base_stock) | 0.005357665 | 2.788% | 0.000% | 0.219 K | +0.00% |
| Best measured loss (compact_disagreement_0.91_0.5) | 0.005327320 | 3.338% | 0.566% | 0.229 K | +5.06% |
| Best with peak no worse (safe_disagreement_0.92) | 0.005330297 | 3.284% | 0.511% | 0.211 K | +8.52% |
| Best with both comfort measures no worse (teacher_prefix_3_m0.65_r0.45_j1_c0) | 0.005356671 | 2.806% | 0.019% | 0.213 K | -4.08% |
| Raw heat only (raw_base) | 0.005343353 | 3.047% | 0.267% | 0.204 K | +12.85% |
| Raw heat + closing pulse .98 (raw_pulse) | 0.005339001 | 3.126% | 0.348% | 0.543 K | +67.78% |

The best measured arm still requires another 4.82% reduction from its own score to reach the 8% target.

## What we learned

- Central hot-water coordination had no active plant headroom in Singapore 7: minimum legal hot-water commands, zero pump/reheat, 18.83 kWh standby gas. The dynamic energy-balanced tank result changes physics and is not a controller win.
- Opening room identity is weakly repeatable across days; exact historical identity replay is not a causal strategy. The best retrospective trajectory is not a deployable live policy. The 656 archived teacher trajectories and 20 factual replays were used only for offline fixture/proposal research, not a live action table.
- Room-by-room vacancy hazard and matched AHU/room branch motifs sometimes cut local loss, but repeated closed-loop application often made recovery worse. Corrected branch labels use matched shams with numerical tolerance, reject unreliable forks and separate 36-step from overnight effect.
- The empirical delayed temperature model improved prediction MAE by 22.37%, yet worsened actual control. Better forecasting alone does not ensure better actions.
- The refitted raw heat model uses earlier non-target-building training; fusion weights depend on each room’s public flow confidence, not room identifiers or simulator loss. The flow estimate includes lagged thermal information, so the two estimates are not strictly independent.
- On the frozen comparator, three consecutive p<=.1 predicted 30-minute closing vacancy with 99.2% precision (61.13 kWh eligible pro-rata above-floor energy proxy), but enabling those extra release candidates increased actual discomfort enough to erase savings. This is a clear example of offline eligibility precision not transferring to a changed closed-loop trajectory.
- Per-room blending followed by global count normalization can lower an unrelated room’s present probability. A deterministic test reproduces crossing the .025 service-release threshold; the optional projection guard preserves local probabilities while conserving expected headcount, with native fallback if infeasible. This is a mechanism, not proof it caused the earlier peak event.

## Standalone packaging validation

The raw-heat-only compact notebook with disabled streak extension (773,241 bytes) exactly matched all 4,109 reference actions and losses. It needs no external model file. The following independent packaging checks are recorded for the final leaders:

| Candidate | Source test | Replay mean loss | Exact matched actions | Notebook bytes | Status |
|---|---|---:|---:|---:|---|
| best_simple | full_initial/screen_v_flow_gap_min_5.0 | 0.0053481985991354316 | 4109/4109 | 938136 | exact_matched |
| low_excursion_raw | fusion_safe/safe_disagreement_0.92 | 0.0053302969872987115 | 4109/4109 | 774318 | exact_matched |
| best_raw | fusion_safe/safe_disagreement_0.9 | 0.005328410398068616 | 4109/4109 | 774313 | exact_matched |

Four final variants were evaluated directly as standalone notebooks, with no external model file; these are actual physical tests rather than second-replay parity checks. See results/final_compact_probe_receipt.json.

No submission file is replaced or promoted. The source and exact numeric packer allow reproducible assembly; only aggregate receipts and source are archived. Raw target observations, per-room labels, evaluator feedback, exact historical commands and private trace paths are excluded from this research archive.

## Reproduction

See results/full_summary.json and per-stage closed_loop JSON, results/final_comparison.json for phase/day decomposition, results/final_parity_receipt.json for exact rebuild receipts, and source/full_configs.json for evaluated parameter sets. Prior Attempt_3 numeric assets reside in the same PR; build_raw_candidate.py preserves every active threshold and leaf bit. Run the pinned simulator with a fresh authorized compute inventory, scenario seed and matched test period. Archived timestamp/label checks are evaluator-side only.
