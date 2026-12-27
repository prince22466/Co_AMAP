# V75 timing and feedback guard

This isolated patch starts from the exact cleaned V74 notebook (SHA-256 `89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536`). It does not change legal plant bounds, learned parameter arrays, rolling readiness or the public clock. Apply `patch_timing.patch_source` to the principal code cell, then append `feedback_guard.py` before the hybrid actor and organizer server cell.

## Timing changes

- V72 replaced V68/V71's native `_closure_hours` routing with a positive-count override that forces `_unscheduled_arrival=True` whenever the scheduled comfort flag is off, including the first evening-closed interval. The public count may describe the prior occupied interval. Reinstating native routing removes this broad override while preserving native protections for a weekday arrival during business hours, a holiday closure, and weekends. `V75_RESTORE_NATIVE_CLOSURE=True` is the proposed default; false is the exact V74 path.
- `V75_LEGACY_EOD=False` preserves the positive/unknown headcount safety condition when the schedule remains in comfort mode. True independently restores the exact earlier EOD condition `end_steps>=12 and near_eve`, even for measured positive or unknown headcount. That alternative is an ablation only; its energy/comfort tradeoff is unresolved, and setting true by default could suppress occupied service prematurely. Do not equate public score ties with its safety.
- Neither timing edit reintroduces the separate 84-step vacancy authorization gate; that is in the hybrid patch. Both timing switches false exactly recover V74 timing.

## Feedback guard

The optional guard (`V75_FEEDBACK_GUARD=True`) captures a per-room comparison of the actual measured temperature with the forecast that was available **before** that reading. Compare absolute residual to two times the prior native uncertainty, matching the existing V74 physical envelope. Screen skip-adaptation transitions and invalid/missing evidence. The support vector cannot establish occupancy, alter a feature, train on its own predictions, or certify statistical coverage; it only limits learned-dependent control authority. The hybrid actor uses it to abstain from a learned veto, not to suppress its native fallback. On ablation off, `predict` calls the parent unchanged and the support helper returns all true. The main thermal prediction and existing uncertainty update remain unchanged.

## Verification

The tests use the actual organizer `PolicyAgent` adapter with a transport stub and fictional public observations. They don't invoke the building simulator or train any model. In the timing-only fixture, V74's route becomes active at both 19:00 and 19:05 when `now=False` and public count is positive; corrected V75 keeps its ordinary closed weekday route. Positive arrival during a holiday, weekend and weekday business-hour schedule closure still results in service. The finite-zero EOD default and exact legacy diagnostic switch are independently covered. The isolated timing patch reproduces the parent action arrays when both timing switches are false. The feedback guard tests prior-sigma behavior, missing forecasts, invalid measurement support, skip-adaptation and disabled-switch semantics through the real actor. Seven tests passed. No closed-loop performance claim, no Kaggle score claim.

Offline verification commands (the existing V74 `test_planner.py` provides a small organizer gateway fixture):

```bash
python build_timing_fixture.py "$V74" /tmp/timing_fixture.ipynb
CO_AMAP_REPO="$CHECKOUT" V75_TIMING_PARENT="$V74" \
V75_TIMING_NOTEBOOK=/tmp/timing_fixture.ipynb PYTHONPATH="$V74_REVIEW_TESTS" \
python test_timing.py
CO_AMAP_REPO="$CHECKOUT" V75_TIMING_PARENT="$V74" \
PYTHONPATH="$V74_REVIEW_TESTS" python test_feedback_guard.py
```

For integrated V75 tests, set `V75_COMBINED_FIXTURE=1` to skip timing-only parity (all other tests apply). The combined builder can separately test every new feature disabled against exact V74. Test artifacts are source and aggregate logs only.
