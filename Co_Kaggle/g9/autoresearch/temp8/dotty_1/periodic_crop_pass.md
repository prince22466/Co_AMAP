# Temp 8: periodic motif and exact window-position screen

This test searched finite-box cuts from entire periodic packings, not the static finite candidate pool or a compressed vacancy grid. Three families used identical random seeds: one shared angle, checkerboard counter-rotation, and independently tilted/shifted four-pose bases. For each draw, inflate the period and centers to provide separation over a complete neighboring block set, then maximize the count by testing all relevant window-translation events. This optimizes translation for a fixed sampled periodic pattern, not the continuous motif parameters.

| Box | Required count | Shared angle | Checkerboard | Independent |
| ---: | ---: | ---: | ---: | ---: |
| 7.98 | 58 | 50 | 49 | 49 |
| 8.962 | 75 | 64 | 64 | 64 |
| 9.98 | 94 | 81 | 81 | 81 |

The run tested 801 patterns per arm and 7,209 crops. Each arm's first highest-count result at each target passed pinned v20 and float64 round-trip. Grid and 30° rotated controls packed 81 and 9 respectively, and passed v20. The 50-tile crop was one tile better than the prior screen at 7.98, but was longer than Submission 13's existing 50-tile packing (7.89034312 vs 7.57142857). **No offer and no verified score change.** Across both genuinely mixed-angle periodic families, the best count did not beat the single-angle control at any of the three targets; do not extend this four-pose sweep.

Run from g9:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=. python -m autoresearch.temp8.dotty_1.periodic_crop submissions/submission_13.csv /tmp/periodic_crop_receipt.json
```
