# Version 75 — native vacancy authority with learned advisory and V74 recovery

**Experimental research candidate.** The standalone notebook is `../../submissions/submission-nb - Version 75.ipynb`, built deterministically from the exact cleaned V74 notebook (SHA-256 `89c2997b3088911a1808d21035c318ffdc364c519e25dbd76b76a4058df40536`). No learned weights were retrained or silently replaced, no competition submission, and no new full closed-loop score is claimed.

## Latest review and speed update

See [correctness and runtime review](REVIEW_SPEED.md) for two corrected faults, independent speed switches and the fresh 35-test / 1,968-action validation. A paired synthetic 16-room fixture was 1.82× faster, not a measured hosted-runtime improvement.

## Why

Public leaderboard records show V67–V71 tied at 0.00956, V72 0.01128 (+17.99%), V73 0.01130 (+18.20%). This is the approximate public 33% subset, not evidence that private standings are fixed. V72's historical independent 864-step ordinary-building prefixes had worse vacancy service and discomfort despite better factual count MAE. Exact current V71/V72 known nine-day results are case-mix sensitive: three of four numerically worsen, one Singapore case improves by 6.17%; the pooled gain disappears without that case. These results motivated conservative architecture changes, not calibration on the public split.

## Changes (what is authoritative)

| Inherited weakness | V75 change |
| --- | --- |
| False learned vacancy / loss of useful native vacancy | Restore the exact V71 stateful matcher and original 84-service-step authorization lifecycle (`day_steps`, not wall-clock hours). Maintain native history from current actual observations even while an advisory veto is active. The learned predictor continues to run from early day; **it never creates a new vacancy by itself**. |
| Unsupported versus merely low confidence | Track room-level support, admission, conflicting posterior evidence and final native-selected mask separately. A failure to meet the 0.935 admission threshold is not an occupancy assertion. Retain valid native proposals when learned evidence is unsupported or ambiguous. |
| Learned inference affected by intervention | Allow a learned veto of a native vacancy only when both current and next-action marginal probabilities favor occupancy, physically known current or contiguous prior coasting evidence is unsafe, and the prior pre-update thermal error supports learned authority. Veto protects ordinary comfort, not a learned vacancy. This reduces exposure to feedback errors but does not prove that the probability estimator generalizes in closed loop. |
| Dense count tables exceed resource envelope | Check current and steady-history original resource bounds before dense allocation; keep resource-rejected learned outputs unsupported and use the native path where supported. Optional streamed one-room transition implementation preserves frozen model and aggregate conditioning with reduced scratch estimate, in a separate diagnostic-only output. Disabled by default to avoid unqualified added runtime. |
| Ordinary closing incorrectly treated as unscheduled arrival | Restore the V71-style native closure route, avoiding unconditional reactivation on a positive delayed count at normal evening closing. Keep protection for business-hour, holiday and weekend unscheduled positive arrivals. Keep the finite-zero EOD protection by default; expose the exact older EOD rule as an ablation, not a safety assertion. |
| Opening/reopening recovery | Preserve V74's learned rolling thermal recovery, room-specific trajectory/arrival forecast and physical planner, legal actuation bounds and V71 tank transaction. New timing/vacancy rules can change actual service, so earlier V74 benchmark results do not transfer. |

The native fallback retains the native small-room-capacity inference, not a true capacity label. In buildings whose observed count exceeds that model's capacity support it may also abstain (normal occupied comfort); **large-building vacancy optimization and feedback generalization are not qualified**. The optional scaled diagnostic reduces memory but is not permitted to change HVAC decisions. False-vacancy risk is not zero, and no new hidden-test result is available.

### Controls and diagnostics

- `V75_HYBRID_ENABLED=True`: new native/advisory vacancy selector. Off reproduces V74 vacancy path.
- `V75_ADVISORY_ENABLED=True`: native plus learned occupancy/thermal veto; off preserves native-only vacancy while learned inference and recovery remain active.
- `V75_FEEDBACK_GUARD=True`: screen learned authority using actual prior forecast error before sigma adaptation (existing V74 2σ engineering bound; not a calibrated probability).
- `V75_RESTORE_NATIVE_CLOSURE=True`, `V75_LEGACY_EOD=False`: native closure routing, retain positive/unknown headcount EOD veto.
- `V75_STREAM_ENABLED=True`: preflight steady-history resource bound to avoid repeated small/large reset oscillation. `V75_STREAM_DIAGNOSTIC_ENABLED=False`: optional exact-model roomwise diagnostic, `get_scaling_prediction()`, explicitly not usable for control.
- `v75_vacancy_statistics` and selected actor diagnostic separate unsupported, ambiguous, agreed, vetoed, learned-only disallowed and native-capacity-unsupported decisions. Existing `get_occupancy_prediction()` and `get_planning_intent()` retained.

## Build and verification

Python with the organizer dependencies installed. No physical simulator is launched by these software tests. In a repository checkout:

```sh
PKG=Co_Kaggle/g8/other_training/v75
V74="$PWD/Co_Kaggle/g8/submissions/submission-nb - Version 74.ipynb"
V75=/tmp/version75.ipynb
python "$PKG/build_notebook.py" --parent "$V74" --out "$V75"
python "$PKG/build_notebook.py" --parent "$V74" --out /tmp/version75-disabled.ipynb --disabled
python "$PKG/build_notebook.py" --parent "$V74" --out /tmp/version75-native.ipynb --native-only
# --legacy-eod is a distinct diagnostic ablation. Do not treat it as certified.
export CO_AMAP_REPO="$PWD" V74_BASE_NOTEBOOK="$V74" V75_NOTEBOOK="$V75"
export V75_DISABLED_NOTEBOOK=/tmp/version75-disabled.ipynb
export V75_TIMING_PARENT="$V74" V75_TIMING_NOTEBOOK="$V75" V75_COMBINED_FIXTURE=1
export V75_FIXTURE_NOTEBOOK="$V75" V74_FIXTURE_NOTEBOOK="$V74" V75_V74_NOTEBOOK="$V74"
(cd "$PKG" && python -m unittest -v test_gateway test_timing test_hybrid test_feedback_guard test_static)
(cd "$PKG" && python test_scaling.py)
```

The integrated tests verify actual organizer gateway commands on fictional observation sequences, all-disabled exact action parity against V74, timing routing, native tracking/84-step gating, ambiguity/invalid evidence and unsupported conditions, advisory/feedback switches, and numerical dense/roomwise parity. See the saved logs and build receipt. The scaled 16-room/101-person guard estimate falls from 269,758,464 bytes to 50,364,832 bytes, but the optional microbenchmark consumes extra CPU; not measured RSS and not a qualification on competition scenarios. See [scaling details](SCALING.md).

**Precision diagnostic:** raw FP16 transition-table storage with FP64 accumulation erased small positive weights; on the synthetic 16-tick frozen reliability-score sequence, FP64/FP32 supported all 16 ticks and made 17 admissions, whereas FP16 supported 14 ticks and made 8 admissions, including five threshold flips on jointly supported pairs. FP32 was near-identical on common transitions but differed on rare large transitions. Retain FP64 probability arithmetic; FP16 or log/block-scaled alternatives require independent numeric qualification. See `precision_check.py` and `precision_results.json` (synthetic only).

[Fresh 30-day validation plan](validation_plan.md) specifies independent building/climate splits, factorial and native-only ablations, reward components, room/timing tails, resource usage and strict acceptance. No fresh full simulation was dispatched because a dated compute inventory was not supplied. Do not interpret software tests as score improvement.
