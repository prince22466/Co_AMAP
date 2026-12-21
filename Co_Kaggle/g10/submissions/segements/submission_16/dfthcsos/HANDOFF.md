# Submission 16 DFTHC-SOS: research handoff

**Status: research wrapped at Round 30.** The 30× target is not met.
This is the original FeMoCo segment only, not a Kaggle leaderboard result.
No submission, merge, or verifier modification was made. Resume from
the receipts and generated-artifact recipes here, not from stale logs.

## Best fully verified submission: Round 19

| Measure | Official result |
|---|---:|
| Submission 14 baseline cost | 3,355,599,588.3155375 |
| Submission 16 cost | **1,812,083,141.9646595** |
| Speedup against the same baseline | **1.851791184745198×** |
| E1 / E2 | 0.013810818 / 0.019995030 Ha |
| ANGLE / full circuit Toffolis | 22,691 per pass / 53,862 total |
| Peak ANGLE / scored qubits | 126 / 681 |
| Default shots passed | **254,464** |

[R19 method and replay](research/round19/full/NINETEENTH_PLANE.md) ·
[Unchanged official verifier receipt](research/round19/full/nineteenth-official.json).
The best method combines channel projection, exact reversible ANGLE
banking and output rebasing, then locks the useful angle pattern and
repairs the chemistry while preserving it. **E2 clears the gate by only
0.004970 mHa**, so use the pinned inputs and do not assume further rounding
or a rebuilt archive is equivalent. The recipes regenerate the binaries;
check the exact canonical submission SHA-256
`c6a20a7beda97d6182bb6a662b8f3d84566bb12b09078b147237551b82a73781`
and rerun the full verifier before using a regenerated submission. The exact verified binaries are also available as the [complete ZIP](research/round19/full/artifacts/submission16-r19-verified.zip) and [standalone factorization](research/round19/full/artifacts/submission.npz). The ZIP includes all 15 matching KMB circuit files.

## Best research candidate: Round 30

The overlapping six-group R33/B69/C24 b7 chart achieved
**E2 0.105445886 Ha**, down 5.85% from R29 and 2.89% from its matched
frozen-geometry control. The same candidate passed **E1 0.019371688 Ha**,
and its emitted ANGLE family passed **491,520** isolated dirty/padded
XOR and undo checks. Its measured **672,811,028.20** pre-rejection cost
would be **4.987432×** *if chemistry passed*. E2 exceeds **0.020 Ha**,
so the candidate is not valid for submission and does not replace R19.
A signed fixed-group witness still puts its E2 floor at **0.049030598 Ha**
even after relaxing the coefficient rank constraint.

[Exact word and emitted resource audit](research/round30/root/overlap/README.md) ·
[Matched overlap results and code](research/round30/profile/README.md) ·
[Round 30 experiment index](research/round30/README.md).

## What to keep if research resumes

- **Near term:** the rung is **4.851791×**, or cost ≤**691.620777M**.
  The strongest candidate fits that resource envelope, so prioritize new
  physical orbital rows and interactions across groups. The overlapping
  schedule helped; amplifying the outside-span residual lost all seven
  equal-budget local comparisons. Don't try to cross the chemistry gate by
  adjusting coefficients on the same chart.
- **Compact path:** preserve the [exact dense affine decoders](research/round30/compact/README.md)
  and [inactive-angle completion](research/round30/alternate/README.md).
  The emitted dense layouts support a 30× **resource scenario at assumed
  normalization** and are useful circuit results, but their tested orbital
  banks cannot pass chemistry. The better prior compact chemistry chart
  is still at **1.449926 Ha** E2 with 1,379 T/pass after exact completion.
  A viable compact submission must clear both physical gates, not just
  the **111.853320M** arithmetic ceiling.
- **Do not restart as-is:** fixed-word refitting; repeated full-size lookup
  tweaks; or pruning R19 down to the tested narrower shapes. [Native chart
  controls](research/round30/native/README.md) and [geometric and normalization
  bounds](research/round30/root/ORBIT.md) explain the scoped failures.

[Fixed verifier and environment notes](README.md#target-and-measurement) ·
[Baseline verifier receipt](results/s14_official.json).
