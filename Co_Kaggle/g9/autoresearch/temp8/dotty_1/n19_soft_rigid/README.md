# Blind n19 soft-to-rigid calibration

**A recovery-frequency signal, not a best-side advantage or S13 score gain.** [Nakajima’s primary paper](https://arxiv.org/html/2610.14463v1) uses a square core dilated by a disk at fixed inradius. This implementation computes the signed distance from true corner-to-core closest points when two cores separate and separating-axis depth when they intersect. The growth control uses hard squares with equal area at every scheduled step. A separate hard-only control is hard throughout. All three arms share the same 32 random starts, pressure, synchronized noise, hard-unit step cap, schedule length, all-pairs geometry kernel, and final hard-only tightening budget. It is not a literal replay of the paper’s code or starts.

Only the reference scalar 4.885618083164128 is read; the program has no S13 pose source argument. Each arm evaluates 62,928,000 pairs on the same 171 pairs per step. First-run native thread CPU totals in seconds were rounded 2.777, hard 2.820, and area-growth 3.119. The rounded arm did not receive extra CPU. A directional analytic gradient check covers 200 states (max absolute error 5.96e-8). Limited tightening is applied equally to the best three fully hard outputs per arm. Every scored file is a true unit-square endpoint, with guarded legalization and four independent parser routes.

| Arm | Best true side before tightening | Best exact side after tightening | Seeds within 90% of known grid-to-reference gain |
| --- | ---: | ---: | ---: |
| Rounded-to-hard | 4.8859688133 | 4.885618189732651 | 7/32 |
| Always hard | 4.8880282438 | 4.885618189732670 | 1/32 |
| Equal-area rigid growth | 4.9524567140 | 4.950274273065489 | 0/32 |

The recovery threshold is 4.897056274847716. The rounded arm wins 26 of the same-seed width comparisons versus either control (one tie, five losses), but the best rounded and hard results after matched tightening are numerically identical. They remain about 1.07e-7 above the saved scalar. Thus the predeclared requirement for at least 0.002 better than both controls fails, and no fit or further size is authorized by this result. The rounded advantage in best raw hard width is ~0.002059, and it recovers more often even before tightening. This is worth retaining as a method observation, not as evidence it will help other sizes.

Topology differs rather than merely shrinking: four recovered rounded seeds clear both the six-change late hard-reference contact threshold and the independent center-neighbor difference threshold versus both same-seed controls. Median nearest-neighbor symmetric difference is 37 edges versus hard-only and 38 versus growth; rounded hard endpoints average 7.59 tilts beyond 12°, versus 3.41 and 3.06 respectively. Contact diagnostics at earlier checkpoints are measured using common hard-unit reference geometry and are *not* legal or scored intermediate packings.

All 105 saved CSVs independently pass Decimal, Python repr, pandas round-trip, and pandas default routes. Replay from `Co_Kaggle/g9`:
```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python -m autoresearch.common.score_official submission_13.csv --output-dir /tmp/g9-pinned-baseline --workers 2
D=/tmp/n19-soft-rigid-replay
python -m autoresearch.temp8.dotty_1.n19_soft_rigid.run /tmp/g9-pinned-baseline/submission_details.csv "$D"
python -m autoresearch.temp8.dotty_1.target318.witness_audit "$D"
python -m autoresearch.temp8.dotty_1.n19_soft_rigid.summary "$D" /tmp/n19-soft-rigid-compact.json
diff -qr --exclude=receipt.json autoresearch/temp8/dotty_1/n19_soft_rigid/final "$D"
```

## Archived evidence

From `Co_Kaggle/g9`, with the pinned Submission 13 bytes at `submission_13.csv`, extract `tar -xJf autoresearch/temp8/dotty_1/check_0843/rounding-evidence.tar.xz -C autoresearch/temp8`. Archive SHA-256 `d7b91f758fddccfa3de244257a2bbbedc0c0e792a295fc8188e25a123ef50c74`. The 2.5 MB n19 receipt is reproduced by the commands above rather than stored; its digest is pinned in the compact `outcome.json`.
