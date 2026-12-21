# Round 26 independent geometry and audit controls

The fixed target is the original FeMoCo from the unchanged official
reference. Seed is the jointly audited R25 medium champion; verified best
is separate: R19 at 1.851791×. All reported non-promoted ratios are
measured resource products before the two-body error rejection, not scores.

## Matched frozen continuations and why some moves failed

The exact rank-two ray proposal holds the other rows fixed when screening.
If a local orbital changes its packed projector by d, the model's Gram
changes by `h dᵀ + d hᵀ + a d dᵀ`, with h the affected weight contraction
into the current group X, and a the squared coefficient norm for the row.
This yields exact candidate loss before the more expensive dense check
and fit. Compare the same number of block coefficient refits. On the R25
champion, tangent finite moves yield **0.230897 Ha** vs **0.238162**
fixed. Adding direct spectral ray proposals did not improve the tangent
result with the tested angles. The individual finite-move oracle checks
all score changes against independent dense Grams.

A more aggressive alternative lifted rank-one rays from Ritz modes of
the residual projected outside each current group's span. Across 180
exact candidate fits, no replacement of a low-coefficient existing
ray passed actual loss acceptance. Both completed arms hit
**0.203943 Ha** starting from the .204249 wave seed. The new basis
directions were not automatically useful enough in the affected group.

The proximal/dual lattice controls tested full simultaneous angle
optimization with a separate projected integer variable. From the
same near-grid warm start, best decoded E2 **0.238465 Ha continuous-only
training and rounding** versus **0.238480 Ha with the dual step**,
both slightly worse than **0.238299 Ha** in the short frozen control.
Warming in a different continuous physical coordinate system before
the dual optimization gave **0.249283 Ha** after exact rounding/refit,
also worse. The dual-adjusted integer projection itself was often
materially worse than rounding the stored physical variable directly.
Loss in a continuous or approximate training copy is never an official
word-level result. Code includes a real-rooted chart inverse oracle.

## What the residual says

For the .204249 joint geometry, **13.64% of squared error** is outside
the full union of all physical rows, leaving **86.36% within that union**;
the analogous R25 figures are 14.36% and 85.64%. Even the union-only
relaxation is above the gate (**0.075444 Ha** for the .204249 geometry).
Arbitrary inter-group coefficient interactions or global PSD rank within
the fixed span do not close this missing component. The separate shadow
witness tried subtracting local positive parts while preserving
previous dual constraints; it yielded no stronger positive certificate
than the union bound. This is a fixed-geometry result, not a bound for
a different group assignment, lookup or physical frame.

Round 26 includes the previously unstaged, independently verified
[earlier budget control](../r25-budget-control/README.md) and a
[fixed R25 geometry price refinement](../r25-margin/README.md).

## Reproduce

Use the prior compiler and word-evaluator imports, pinned S14 and R25
joint champion, and official hydrated FeMoCo data. Keep OpenBLAS/OMP/
Rayon at one core. Commands produce fresh output directories.

```sh
python test_rays.py
python ray_steps.py "$S14" "$R25" "$OUT/rays" --rounds 4 --rows 4
python dual_lattice.py "$S14" "$R25" "$OUT/dual" --variant dual
python dual_lattice.py "$S14" "$R25" "$OUT/dual-warm" --variant dual --warm 85 --steps 28
python residual_atoms.py "$S14" "$WAVE" "$OUT/atoms" --seed-sha "$WAVE_SHA" --sweeps 2 --rechart-groups 9
python residual_audit.py "$S14" "$OUT/diagnostic.json" "$R25" "$WAVE"
python structured_cut.py "$S14" "$WAVE" "$OUT/structured.json"
```

A matched no-dual quadratic penalty arm returned **0.238496 Ha**,
also slightly worse than fixed words under the same coefficient
refits. None of the tested variable-splitting continuations is a
replacement for the exact grouped metric optimizer.
