# n92 second checkpoint: collective contact modes, n91 first

Start from the three actual owned, full-unit n91 layouts from the previous shear campaign (10.085–10.089), preserving their label order (the first 90 are the original donors). The previous shear introduction is not rerun. No entrant, shape deformation, reference-coordinate import, grid lineage or frozen donor labels is used in this experiment.

The selected near-contact signed SAT face supplies its exact local derivative in both tile centers and angles; add near-wall rows and remove trivial rigid-body modes. Combine low-strain modes of the resulting rigidity matrix into a distributed true-square displacement, then require measurable creation **and** loss of near contacts and at least 17 internally moving donor labels before attempting a move. The matched control scrambles the displacement vectors within bearing/degree strata. Both arms have the same menu of amplitudes, admissibility filters and true-square optimizer budgets. All tiles are full squares throughout, but trial configurations can overlap; this is not a continuous valid motion proof. Chosen legalizer outputs count only after exact four-route validation.

## Measured progress, not a score gain

- Initial matched 9 pairs: structured best **10.067557744835243**, scrambled best **10.072489838318655**; structured wins 6/9. Its winner moved 89 of 90 original donor centers by more than .006 after removal of best rigid motion, and 48 by more than .03. Median mode tangent residual .26666 vs 1.52664; analytic signed-row directional gradient check error 5.33e-10.
- Shared-parent acceptance-only ladder: six true width advances in 12 matched cycles (four structured and two scrambled), reaching **10.03498309209217**. Continuation accepts seven more (two structured and five scrambled), reaching **10.000006286173726**, then stops at eight stale cycles. This is a joint physical path, not evidence that structured wins every stage.
- Across all archived candidates, a later structured move produced **10.000004009311043**, a genuine legal n91, not accepted into the parent ladder because the improvement was smaller than its registered .000025 step threshold. The best exact endpoint is `continuation_run/cycle13_structured_91.csv`, SHA-256 `40b3a6084dd02b3d3f3aab1da863ac157220aae256878f0d93e83bd76a437f69`. All 74 saved physical CSVs pass all four pinned-v20 routes from the saved bytes. None is below 10. No n92 search, score gain or upload.

## Why reducing parser padding is not enough

Undoing **only** the explicit uniform center padding gives bounding span 10.000003019313759; this calculation does not claim that the unguarded layout is legal. The independently inspected true packing exhibits five pairwise-disjoint ten-tile central-chord locks. Under any independent bearing changes ≤.10 rad, the respective excluded per-coordinate center-motion radii are .44134/.42824/.40969/.39137/.11364. In each lock, the central intervals of ten full squares retain a common ordinate and explicit rotated polygon clipping verifies line sum at least ten, impossible below 10. To escape with those bearing limits requires violating *each* disjoint group; in at least four groups a center component must move by .391 or more. This is conditional on the winning endpoint, not a global bound.

All 74 achieved layouts have at least one tenfold flat-core intersection. Two qualitatively different restart choices:

- **Closest:** `continuation_run/cycle12_scrambled_91.csv`, width 10.000004051989093 with maximum excluded radius .42704 at ±.10 rad; still a strong lock and not a precision-recheck opportunity.
- **Weaker lock:** `run/seed1_2_structured_91.csv`, width 10.076834640183167, only one surviving core lock at ±.10 and radius .20291. This might be a better starting architecture for an explicit multi-tile topology break than the almost-flat side-10 family, even though its current width is worse.

## Reproduce

From the G9 project root:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
A=n92_collective_replay
M=autoresearch.temp8.dotty_1.n92_collective
python -Wignore -m "$M.collective" autoresearch/temp8/dotty_1/ultra_92_shear "$A/run"
python -Wignore -m "$M.advance" "$A/run/seed0_0_structured_91.csv" "$A/advance_run"
python -Wignore -m "$M.advance" "$A/advance_run/cycle11_structured_91.csv" "$A/continuation_run" --continuation
python -Wignore -m "$M.lock" "$A" "$A/lock_run"
for z in run advance_run continuation_run; do
  python -Wignore -m autoresearch.temp8.dotty_1.target318.witness_audit "$A/$z"
done
```

Measured 4.500s, 4.024s, 6.196s respectively for the three bounded search stages, using at most two workers with one thread each. The native `shear.so` is a generated dependency used only as a **true-square** loss evaluator and is not an archive deliverable. Stable receipt SHA-256 values: `run` `c8a09270bab7df583da9a93f6853d43aa461e9691014a3a84d10c0ad171d8ac6`; `advance_run` `413e1113358565c9d07e838d41db0e10acc274912cd3e4e0403bed2378f069e0`; `continuation_run` `e4c47e0d118717495564cafd4eeb06eece8d2d24e523ea9dad7918b0077ea4be`; `lock_run` `4a6becf91e3ae43f0342dd42fb8d2d80b56af843e82840505c80963a21ea1f6b`.

Large receipt JSONs are stored as `receipt.json.gz`; decompress with `gzip -dk` or regenerate with the commands above.
