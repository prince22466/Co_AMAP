# Additional historical reconstruction (32 fit / 32 reused holdout)

**Lower evidentiary grade than the prospective panel.** The 64 archived
cooling rows retain the seven features, selected templates/ticks, and measured
counterfactual outcomes. They do not retain the original raw proxy values,
AHU identifiers or full first-action and absolute baseline traces. The scores
here are **reconstructed** with a pinned V68 replay, not recovered original
scalar logs. Do not mix this small, previously examined holdout with the
prospective panel or claim independent performance replication.

## Verification

- Original capture provenance: [methods](provenance/candidate-methods.md),
  [sampling rule](provenance/cooling_screen.py) and
  [feature extraction](provenance/cooling_readout.py), preserved snapshots.
  The methods record occupancy seed 184271 and convection seed 184272; earlier
  capture source re-queries the reward after each step. The reconstruction
  follows that historical protocol, not the new native-reward collector.
- Reset clock recovery: for each scenario-day in the source panel, test all
  288 five-minute reset times against the original float32 outdoor-temperature
  features. Each case uniquely matches 08:00, with all eight temperatures
  equal. No seed search or label-based fit is performed.
- Execute the original sampling rule: up to eight sampled decisions, nearest
  different SAT among finite rivals; alternate direction where available; at
  least eight ticks apart. The replay verifies exact tick, candidate template
  pair, pure-cooling status and all seven archived feature values. It **never
  emits** the alternative action. All parent actions match a separately loaded
  pristine V68 at every step.
- All 64 pairs matched exactly. Four earlier longer follow-through receipts
  (two cases) also retained absolute baseline sums for the energy, carbon,
  discomfort, cold and hot components. The reconstruction exactly matches all
  20 preserved sums. For the other 60 pairs, archived absolute baseline sums
  and raw action hashes are unavailable. The observed `replay_ahu` is not a
  historical identifier. Global raw argmin and fallback metadata were not
  captured in this replay and must not be inferred from just two scores.
- [Per-case score receipts](receipts/) and [joined scores](original_scores.jsonl)
  are limited to this reconstruction. The [manifest](replay_manifest.json)
  checks case/tick keys, matches known feature values, confirms all four
  baseline receipts and identifies the archived source hashes. Actual numerical
  runtime is the local Python 3.12 environment recorded for the
  [prospective collector](../../data/prospective/environment.json), not a claim
  of byte-identical installation of all historical organizer pins.

## Reproduction

Run in the PR directory on Linux with the pinned repo/data and the documented
local collector dependencies. The archive replay is read-only for V68; it does
not train, fork alternatives or update the submitted controller.

```bash
mkdir -p /tmp/archive-receipts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for case in cdev1 cdev2 cdev4 cdev7 chold5p chold5s chold8a chold8d; do
  python comparison/archive/replay_archive.py --repo "$ROOT" --case "$case" --out "/tmp/archive-receipts/$case.json"
done
python comparison/archive/compare_archive.py --receipts /tmp/archive-receipts --out /tmp/archived-scores.jsonl --manifest /tmp/archive-manifest.json
python comparison/compare.py --panel archive --scores /tmp/archived-scores.jsonl --out /tmp/archive-comparison.json
```

The [archived comparison](report.json) uses the frozen archived model and a
single nonnegative original-scalar calibration factor fit on training rows for
each horizon. The test/held-out score is untouched in fitting. MAE measures
normalised challenger-minus-incumbent total loss; proxy raw values and learned
predicted losses are not directly in common units. The raw ranking comparison
does not model the incumbent selection threshold; emitted V68 remains a
separate no-switch baseline.

| Held-out horizon | Original calibrated scalar MAE | Learned total MAE | Original raw sign correct | Learned total sign correct |
|---|---:|---:|---:|---:|
| 50 minutes | 0.00548324 | 0.01023045 | 25/32 | 25/32 |
| 4 hours | 0.000432678 | 0.000644912 | 21/32 | 24/32 |

The learned score's calibrated absolute error is worse at both horizons even
though its 4-hour sign accuracy is somewhat better. No material joint winners
are available through 4 hours, and neither learned gate changes an emitted
first action. There are two 50-minute joint material opportunities, but they
are not established long-horizon improvements. This corroborates the
prospective panel's failure to approve a learned selector. No independent
full-policy simulation, hidden score or deployment benefit is asserted.
