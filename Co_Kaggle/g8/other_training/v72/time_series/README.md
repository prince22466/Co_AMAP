# V72 room-arrival time-series research

**Status: model-only research.** The original V72 submission notebook and its trained vacancy inference are unchanged. This package trains and tests a new multi-horizon arrival forecast; it is **not wired into HVAC warm-up or actuator selection**, and has no closed-loop competition-loss or comfort-improvement claim. Same-day reopening and short-horizon ranking remain limitations.

## Model and inputs/outputs

The shared NumPy models run on CPU without PyTorch. The calendar/headcount survival baseline has 684 parameters. The two factorized candidates have 19,656 nominal parameters each (the factorized snapshot uses the final engineered history row; the GRU reads a 12-step sequence). Both use current/past normalized room-thermal evidence, current public building headcount, raw schedule, cyclical clock, available prior issued commands and cross-room relative context. Longer history supplies causal 1/3/6/24/48-hour lag features, with missing-history indicators. No native vacancy/cap heuristic, room ID, future gateway value or private room count is a deployable input. `inference.py` reproduces the exact training feature pipeline from the existing causal collector schema.

The factorization learns an observed vacancy-history-length distribution and a conditional 12-bin arrival hazard. At future bin `j=0..11`, a qualifying 60-minute vacancy event requires at least `11-j` preceding observed vacant intervals, given the protocol's **t+2 label alignment**. The learned eligibility probability multiplies the conditional hazard; the survival product supplies coherent nondecreasing probabilities of first qualifying arrival within 5, 10, …, 60 minutes. The true room vacancy history is an offline auxiliary training label only. The model forecasts arrivals, not HVAC actions. The preliminary multi-task pilot also trained occupancy and expected-count heads, but the frozen final factorized models are trained for the arrival objective; do not treat their unused outputs as valid forecasts.

## Experiments

1. `train.py`: calendar, static feature and GRU multi-task models on the 12 original FIT buildings. Historical Atlanta CAL diagnostic only; not a new independent test. Temporal model improved count MAE yet lost arrival ranking to calendar.
2. `fit_oof.py`: leave-one-climate-out FIT-only unconditional survival and calendar residual models; absolute physics features had poor climate transfer.
3. `fit_relative.py`: climate-relative causal room histories/seasonal lags and residual shrinkage. Lower Brier but weaker ranking.
4. `fit_factorized.py`: learned vacancy-run eligibility and arrival hazard. FIT-only folds improved calibration.
5. `fit_expanded.py` / `resume_expanded.py`: six additional generated FIT buildings collected on corrected V71 `6157baff…a456`, 6,912 simulator decisions and 69,120 labeled room-ticks with all collector t+2 and issued-command checks. Expanded 18 FIT buildings, 177,410 eligible windows, 580 qualifying arrivals across Fairbanks/Phoenix/Singapore. An eager allocation exceeded VM memory, so the exact completed fold receipts were preserved and remaining fits resumed with byte-parity-tested minibatch window extraction. New corrected-parent cohorts are reported separately from the original e119 data.
6. `freeze_full.py`: refit each of three candidates on all FIT data, freeze weights and thresholds **before** collecting three new Atlanta buildings on corrected V71. `evaluate_fresh_test.py`: one fresh model-only test using those exact checkpoints; 2,592 decisions, 24,192 labeled room-ticks and 82 qualifying long-vacancy arrivals. New geometries/weather strips, with Atlanta climate previously present only in old CAL diagnostics. No new test threshold selection or retraining.

### New corrected-parent cross-climate FIT folds (60-minute horizon)

| Model | Macro AP ↑ | Brier ↓ | Events matched at diagnostic 0.2 | False alert spells | False alert minutes |
|---|---:|---:|---:|---:|---:|
| Calendar | .2846 | .03446 | 69/208 | 245 | 20,280 |
| Factorized snapshot | .2853 | .03159 | 104/208 | 335 | 9,050 |
| Factorized GRU | .2685 | .03188 | 80/208 | 248 | 10,865 |

### Fresh model-only test, frozen candidates (60-minute horizon)

| Model | Macro AP ↑ | Brier ↓ | Events matched at diagnostic 0.2 | False alert spells | False alert minutes |
|---|---:|---:|---:|---:|---:|
| Calendar | .3735 | .03372 | 21/82 | 85 | 5,735 |
| Factorized snapshot | .4007 | .03153 | 32/82 | 77 | 1,755 |
| Factorized GRU | .3976 | .03106 | 36/82 | 90 | 2,675 |

Both learned models improve 60-minute ranking and Brier on this fresh panel. Snapshot catches eleven more arrivals with fewer false spells and 69% fewer false-alert minutes; GRU catches fifteen more with five extra false spells and 53% fewer false-alert minutes. At 15/30 minutes, AP remains below calendar; all nine fresh same-day reopening events are missed at the indicated threshold. The threshold grid was fixed before test; this is a diagnostic comparison, not deployment calibration. False-alert duration is not actual wasted energy. Thermal recovery deadline, warm-up controller and closed-loop E/C/D performance still need future evaluation. Exact fresh results and all aggregate development campaign summaries are under `records/`; development summaries retain every fixed threshold at the macro level and per-case AP/Brier plus diagnostic 0.2 results, with hashes of original fuller aggregates. No raw telemetry or trajectories included.

## Use and reproduce

From this directory, Python 3.12 with NumPy and scikit-learn (the original simulator dependencies only needed for *collection*):

```sh
python -m unittest -v test_temporal_model test_relative test_factorized test_streaming test_inference
```

`FrozenArrivalPredictor` in `inference.py` loads and verifies `models/checkpoint_lock.json`. Call `predict_latest(X, G, raw_schedule)` with aligned, contiguous, causal five-minute histories (T×R×43 room features, T×18 global features and T×2 public schedule; exact column contract in `fresh/spec.py`). Keep enough history for day lags where available; the initial 12 ticks are required, older missing history is marked. There is no action output, and supported means only sufficient research history, not a safety certification. The portable inference adapter matched the exact archived FIT feature bytes and all three frozen model forecasts at four prefixes (12 combinations, tolerance 2e-6); 12 tests passed.

For authorized local archived data roots `OLD`, `NEW`, and `TEST` containing the `episodes` child directories' case subdirectories (`data.npz` and `receipt.json`), run the exact model operations:

```sh
python train.py --root "$OLD" --out /tmp/arrival-pilot --epochs 10 --samples 24000
python fit_oof.py "$OLD" /tmp/arrival-oof
python fit_relative.py "$OLD" /tmp/arrival-relative /tmp/arrival-oof
python fit_factorized.py "$OLD" /tmp/arrival-factor /tmp/arrival-oof
python fit_expanded.py "$OLD" "$NEW" /tmp/arrival-expanded
# Only resume an incomplete run, retaining already completed fold artifacts:
python resume_expanded.py "$OLD" "$NEW" /tmp/arrival-expanded
python freeze_full.py "$OLD" "$NEW" /tmp/arrival-full /tmp/arrival-expanded/oof_results.json
# evaluate-fresh uses the exact archived full-fit checkpoint lock;
# call with its archived/full-fit directory, not arbitrary new weights:
python evaluate_fresh_test.py "$TEST" /path/to/archived/full-fit /tmp/arrival-fresh-result
```

The historical pilot had a JSON scalar serialization issue after training was frozen; `evaluate_frozen.py` permits diagnostics from its unchanged checkpoint. Portable `train.py` includes the scalar serialization-only fix, which does not change training or prediction. A portable reproduction may generate different receipt hashes (paths, execution timings and compressed archive serialization); do not claim exact run-lock identity for new data. The archived full-fit locks, weights and result digests are recorded in `models/` and `records/`. `records/source_provenance.json` distinguishes original source hashes from path-only portability and serialization adaptations. The original source-locked collectors are under `fresh/` and `fresh_test/`, and their generator source under `scenario_generation/`. They intentionally pin the archived view digests. To generate a new panel, pass an explicit checkout path (`python fresh/prepare_panel.py OUTPUT REPO` or fresh_test analog). A regenerated view embeds new local paths, so it requires an explicitly verified new view/collector lock before collection; do not remove the archived source gates or silently substitute datasets. No sealed competition cases were used.
