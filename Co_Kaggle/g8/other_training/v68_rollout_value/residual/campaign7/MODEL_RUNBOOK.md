# Runbook for the policy model

The protocol is [original specification](POLICY_PROTOCOL.md) **with the [binding pre-run amendment](POLICY_AMENDMENT.md)**: both orthogonal axes and both signs on every gradient case. C6 blind/factual outcomes are not input to the feature fit. The axes artifact is already frozen; the steps below should write to a new path only when reproducing. Model code never starts a simulator.

1. Reproduce the frozen projector:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python score_policy.py --c6-train ../campaign6/data/train --out replay/axes.json
python -m unittest -q test_score_policy
```

Source: exactly the 8,655×243 historical development input matrix and row provenance used for grouping; not the Y array, heldout data, or other experiments' validation labels. Shared principal-component features are fixed. Intervention coefficients are **not** learned until real whole-window gradient returns are available. The approved simulation collector supplies the unlabeled census; measurements are neither accepted by the radius-calibrator's strict field allowlist nor used to adjust the grid.

2. Only after canonical training census. To reproduce the saved census after unpacking Campaign 7 artifacts, restore the runner layout from this directory (use a fresh directory):

```bash
mkdir -p RUN/census RUN/models
cp -a data/census/cases/. RUN/census/
cp data/census/all_menus.jsonl RUN/census/
```

The saved data have exactly the original per-case receipt paths after this step.

```bash
python optimize_policy.py census --axes frozen/axes.json --census-root RUN/census \
  --cases wg11 wg26 wg45 wg78 --out RUN/models/gradient_policy.json --report RUN/models/census_report.json
```

The receipt-aware [census amendment](CENSUS_AMENDMENT.md) includes verified zero-menu cases at their full case weight. A stop:true policy means do not launch gradient runs. If eligible, the **same radius and two directions** apply everywhere; every gradient case gets zero,d0_minus,d0_plus,d1_minus,d1_plus. Native fallback bypasses feature calculation at exact zero and an independent parity audit checks the native chooser. Keep every changed or unchanged arm.

3. After independently replay-validating all four complete gradient receipts against the exact policy hash:

```bash
python optimize_policy.py gradient --axes frozen/axes.json --policy RUN/models/gradient_policy.json \
  --receipts RUN/gradient/wg11/receipt.json RUN/gradient/wg26/receipt.json \
    RUN/gradient/wg45/receipt.json RUN/gradient/wg78/receipt.json \
  --line-cases wl12 wl24 --out RUN/models/line_policy.json --report RUN/models/gradient_report.json
```

A missing verified opening, zero denominator, insufficient measured strict headroom across two training layouts, missing independent action variation, or infeasible constrained direction bars line search. The report retains the development evidence; do not replace the unsupported case.

4. Only if the line policy is nonzero and permitted, use the two *reserved* generated development layouts, each comparing the native zero policy and the exact same learned half/full scales. After verifying both complete receipts:

```bash
python optimize_policy.py line --policy RUN/models/line_policy.json \
  --receipts RUN/line/wl12/receipt.json RUN/line/wl24/receipt.json --out RUN/models/selected.json
```

A null beta (no one scale strictly qualified on both validation layouts; no blind) is a completed negative result, not a reason to run the blind cases or to change tolerances. Otherwise freeze the selected shared coefficients plus axes, policy and receipt hashes, then run one independent declared blind comparison. No 30-day claim follows from a two-hour intervention plus opening follow-through.
