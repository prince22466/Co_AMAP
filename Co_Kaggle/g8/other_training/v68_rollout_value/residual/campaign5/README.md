# Actual long-return persistence study and prospective blind calibration

Large experiment artifacts are stored as checked gzip parts. From the project root, run `python residual/campaign5/unpack_artifacts.py` before using data/model/report links or reproducing the runs. See [artifact manifest](artifacts.json).

Campaign5 is different from the earlier short-only panels. The aim is to learn whether apparent 50-minute joint improvements survive real thermal/occupancy follow-through, not to assume they persist. V68's original candidate generator, physics, physical feasibility and live controller are unchanged. Every altered branch replaces exactly one first action with an original finite feasible candidate, then runs ordinary V68 through the same fixed next-day 10:05 simulation endpoint.

See [actual data results](DATA_RESULTS.md) for absolute versus normalized savings and independent room-safety diagnostics.

## Locked cases and selection

[manifest.tsv](manifest.tsv) contains 11 predeclared case-days, one common state and two alternative sources each:

- **4 retrospective development-only persistence audits.** From previously recorded Campaign3/4 FIT cases only, select the listed common states spanning four fitting stock layouts and heating/cooling. At each state, choose its most favorable measured 50-minute material-joint alternative and the nonmaterial alternative with closest original predicted native score (tie: native index). This deliberately enriches prior short winners and is **outcome-selected development**, not a random persistence sample or validation. The exact original source case/state/candidate identities and prior labels are retained. The whole 50-minute causal input and absolute outcome must reproduce exactly before any long label is accepted. No old heldout outcome is used.
- **3 fresh random development cases.** New dates/layout-city combinations, independent seeded Bernoulli acceptance (0.30) at eligible normal non-neutral finite-action MPC states after eight warm ticks, first accepted state per case. Uniformly choose one candidate among the lower native-cost rank half and one among the upper half (if only one alternative exists, retain it). These differences are sampled before any observed reward. Record conditional state probability and actual draws, within-stratum candidate probability and full native menu. This small prospective subset is the only fresh unbiased-by-outcome development subset for exploratory uncertainty calibration; prior winner enrichment cannot establish ordinary calibration.
- **4 fresh blind heldout cases.** Exactly the same predeclared random-state/rank-strata rule, with no learned model invoked and no measured outcome selection. Known-layout/new-city and two unseen stock-layout strata plus one new official-procedure generated layout with Minneapolis weather. Cases are mixed across untouched dates, with no same-city overlap in the previous manifests. Every zero-activation or missing-opening case remains recorded.

The generated case was chosen for compute feasibility only, before any HVAC outcome was observed. Organizer seeds 903/904/905/906 were generated with the published default geometry/material process, with 903 in its own materials batch and 904–906 in a separate batch. All four passed geometry generation; 906 had the fewest control-volume cells (616,668) and is locked for the blind long case. [Screening receipt](generation/generated_screen.json) and [actual building YAML](generation/building_0906.yaml) record original generator source hashes and resulting config/geometry hashes. This is a size-screened additional local public-procedure layout, **not a representative draw or hidden evaluator building**. The official source tree is not modified.

## Measured targets and causal features

Each common state has one exact no-change fork plus at most two changed first-action forks. Exact native no-change trajectory equals the pristine parent, including actual reward, observation/action hashes, timestamps and per-room occupancy. Every alternative shares exogenous occupancy/time. Capture 50-minute (10 ticks) and 4-hour (48 ticks) actual three-component weighted return differences normalized by incumbent total weighted loss over that same window, and separately the entire actual trajectory to the fixed next-day end **only when a later date's observed occupied opening follows at least 12 vacant ticks and has at least 12 ticks of follow-through**. Missing openings are absent targets, never zero-filled. Record actual absolute weighted E/C/discomfort, electric and gas kWh, occupied cold/hot steps, worst occupied-room cold/hot excursion and first-opening-hour diagnostics. None of these measured future quantities enters inference.

Inputs reuse the Campaign4 native full-menu score context and earlier 45 scalar +42 ragged causal room arrays. Source audit keys are `source_campaign/source_case/source_state_id/source_candidate_id` so matching earlier 50-minute rows can be deduplicated rather than treated as independent evidence. New state IDs use the new case prefix. `label_source`, `selection_group`, sampling probabilities, building/city/generator identities and source keys are provenance, not model inputs. New actual alternate commands identical to incumbent or each other are logged as duplicate attempts, not distinct labels.

All labels are independent first-action comparisons with V68 continuation. Neither sums over overlapping windows nor outcomes conditioned on prior winners are full-policy improvements. Small panels do not establish statistical safety; if calibration is unsupported, the trained model must abstain.

## Reproduce

From the project directory containing `train.py`:

```bash
ROOT="$(git rev-parse --show-toplevel)"
# Restore exact prior development rows needed for the four historical replays.
python residual/campaign3/unpack_artifacts.py
python residual/campaign4/unpack_artifacts.py
python residual/campaign5/prepare_data.py --repo "$ROOT" --out /tmp/long-procedural
python residual/campaign5/run_campaign.py --repo "$ROOT" --data-root /tmp/long-procedural --workers 4 --out /tmp/long-panel
python -m unittest discover -s residual/campaign5 -p test_long.py
```

Local Linux CPU, same recorded simulator environment as earlier campaigns; source notebook hash unchanged. The collector can take several minutes per native long branch, especially the generated case. Independent worker count bounds concurrent memory, and each child has a time bound. The runner preserves failures and requires all planned cases before canonical release. No paid resources or competition submissions.

**Operational recovery:** the initial six-case CPU batch was interrupted by a cloud executor disconnect before any full-case receipt was accepted. Partial arm traces were preserved outside the released data but cannot establish full pristine-parent parity. The exact same locked manifest, source snapshots, seeds and candidate rules were resumed from scratch in a fresh output directory; no dates/cases or outcomes were substituted.

A second disconnect left five fully completed case receipts. Before resuming, each was independently verified against the locked manifest, source notebook, stock configuration, controller action parity, feature/label joins and native outcomes. Only the six unfinished cases were rerun, with new output directories and no partial-arm reuse. Recovered and fresh complete receipts are checked by the same assembler.
