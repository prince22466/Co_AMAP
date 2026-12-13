# Temp 8: diversify the frame portfolio before attempting another solo breakthrough

Among 75 still-open S13 grid fallbacks at n≤324 (frontier numerical bounds only, no coordinates; exclude grid deficits ≤5), enumerate up to three seeds in distinct grid shells. Use the maximum savings per target, then adversarially revert the largest single-target saving to S13. This is exhaustive over the stated filtered finite set and four equal side-shortening budgets; it is not evidence that any seed exists.

| Hypothesis | Local projection | After worst target reverts | After worst entire family reverts |
| --- | ---: | ---: | ---: |
| 115,190,318 each 0.008 shorter than grid | 22.03772491 | 22.03848423 | 22.05470756 |
| 190,318 each 0.010 shorter than grid | 22.03785272 | 22.03858993 | 22.05932142 |
| 115,190,317 each 0.010 shorter than grid, excluding three tested solo targets | 22.03101561 | 22.03196477 | 22.04866945 |

**Geometry check at n=115, side 10.9920:** 20 matched runs tested a bent, counter-shifted near-grid fault versus identical vacant sites without the fault. Bent seeds had lower final soft loss in 8/10 matched starts, but the best LP sides were 11.00002683 (bent) and 11.00008770 (reference), both above the grid. Pinned v20 control passed; **no candidate or score change.** Drop this specific bend. The alternative route lowers the demanded gain per target, not the proof burden.

Reproduce from g9:

    PYTHONPATH=. python -m autoresearch.temp8.dotty_1.portfolio_spread submissions/submission_13.csv autoresearch/temp8/dotty_1/frontier_numeric.json
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.fault_turnaround submissions/submission_13.csv /tmp/fault115

The output using the embedded numeric snapshot matched the output using the original pinned frontier HTML byte for byte.
