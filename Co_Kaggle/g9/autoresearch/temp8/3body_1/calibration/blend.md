# Whole-layout interpolation across archives

Align same-size endpoint layouts under the eight symmetries of the square.
Because tile ids are arbitrary, minimize an assignment cost on centers and
optionally square-symmetry-reduced angle differences. Interpolate all tiles
together, then nonlinear repair at the same target as the endpoint controls,
followed by hard separation LP and the pinned metric. This is not a discrete
patch graft or an adjacent-count continuation.

The rotation/translation/permutation positive control aligns to roundoff
and its midpoint passes all three v20 parser routes. There were 60 matched
interior evaluations and 20 endpoint runs (some share a physical endpoint).
Historical n=11/28/106 fits use S1 or S3 paired with S5, without feeding
S13 coordinates to those fits. Actual n=155/241 searches use S1 or S6 paired
with S13. S6 is extremely close after alignment for those two sizes (center
RMS 0.015 and 0.022) while S1 is 0.50 and 0.62 away.

Only two n=11 endpoint controls certify; best 3.8867675923, above the
3.8780580983 target. No interior candidate certifies. At n=241 interpolation
reduces the best remaining residual from 0.00152875 to 0.00121459 but still
fails hard verification. Neither interpolation between distinct basins nor
averaging nearly identical incumbents is a reason to run more restarts.
No candidate or score change.

Run with the earlier calibration module paths:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python calibration/blend.py . calibration/gate_receipt.json calibration/blend_run
