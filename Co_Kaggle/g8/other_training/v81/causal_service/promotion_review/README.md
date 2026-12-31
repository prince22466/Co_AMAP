# Review of the promoted V81 notebook

Reviewed exact PR #319 head `6794dab95e7770fb82552623f690103152522974`, notebook SHA256 `75adeb9e312858fc4615da6000175f971066847c803048d844e582c43c17448f`. The winning adaptive configuration is unchanged. This review corrects fail-closed behavior, not the optimization objective or candidate model.

## Findings and corrections

1. **Stale vacancy confidence after an occupancy-flow failure.** In a deterministic fixture, after observing an empty building, the flow solver fails on a transition to two occupants. The original implementation returns no solution, but retains all-zero room counts with confidence margins of 30. On the next unchanged-headcount frame it returns those same stale zero counts as a valid cached result. The hybrid context also exposed stale flow margins even immediately after a failed solve. This could incorrectly admit room-service reductions, particularly at closing. Add explicit confidence validity; invalidate on failure, malformed observations, unsolved/deferred transitions and overflow; only expose valid flow results and return a cached solution whose count sum still matches the current modeled total.
2. **Event-cap overflow was not actually bounded.** `max_events=1` fixture stored six events. The original cap was checked after appending, and later calls continued accumulating/copying the unusable graph. On overflow abstain, clear the unusable history, and restart only after an observed zero-headcount state. This prevents a false inference from artificially truncated history.
3. **Learned thermal prior bypassed native safety eligibility.** `_v83_state_idle()` could modify the free-temperature prediction when the storage/planner guard was blocked, previous day-recovery logic failed or the layout mapping was incomplete. A targeted fixture returned a +0.2/+0.25 K correction despite the guard. Corrected code leaves the native state untouched on these conditions, and when MPC is disabled or observations are nonfinite. Apply complete-layout and finite-input checks to the enabled room release, AHU coast and opening LP paths as applicable; reject nonfinite coast score before modifying commands. Native tank/reheat/fallback behavior is preserved.

## Verification

- 13 deterministic regressions pass, including solver failure, invalid likelihood, unsolved/deferred update, valid-cache behavior, bounded overflow, confidence exposure, planner/native guards and model fallback.
- 600 consecutive public-observation replay callbacks: every continuous and binary action equals the archived winning controller bit-for-bit, including both morning openings. No evaluator inputs or physical simulation steps.
- With sklearn import deliberately blocked: 320 callbacks, every complete command vector matches the winning archive, including first opening. The numeric fallback operates without sklearn.
- Synthetic layout transfer smoke tests with official metadata for Atlanta (85 rooms, 9 AHUs, 199 continuous + 10 binary commands), Denver (36/4) and Phoenix (39/4), 12 callbacks each, all correct legal shapes/ranges and no exceptions. These are not physical loss or runtime qualification tests.
- Two builds byte-identical; all code cells compile. Corrected notebook SHA256 `eab942f85920933d2afe9fe11704471884586a0afc6349a50ddfff63db8a5d68`.

No new physical simulation or Kaggle run was performed. The original winning physical benchmark remains 0.0053576652 on 4,109 matched Singapore 7 steps; the corrected packaging matches the tested prefix, not a proof of full physical-run equality. The hosted inference-server import cannot be tested locally because its grpc_tools dependency is absent; the controller was loaded through the existing local policy harness. No code change to the original V81 baseline or research archives outside the standalone submission and this review package.

## Rebuild

Follow the preceding `promotion/README.md` to restore the tested original source and numeric artifacts. Copy this directory to `closedloop/v81_review/`, with `portable_hgb.py` and `frozen_models.npz` from the promotion export; `review_fixes.py` applies checked exact-text patches to the frozen source, and `build_submission.py` embeds them. Run `python v81_review/build_submission.py`. `test_review.py` is independent of simulator traces. `test_submission.py` and `test_layouts.py` require the retained private public-observation fixtures; no raw readings or hidden evaluation labels are published. To exercise numeric fallback use `test_submission.py 320 --no-sklearn`.
