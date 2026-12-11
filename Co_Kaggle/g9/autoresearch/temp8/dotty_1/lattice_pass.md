# Smaller deficit-six seeds: rotated lattice pools

No verified score gain. Original geometry candidates were generated from axis-aligned and rotated unit lattices using either corner anchors or center/phase anchors. A separating-axis conflict graph, greedy independent sets, and a time-limited MILP selected compatible poses. The n=5 positive control verified locally at side 2.71499996; that is worse than the existing n=5.

| Target | Box | Best verified count in the finite searches |
|---:|---:|---:|
| 58 | 7.98 | 49 |
| 75 | 8.98 | 64 |
| 94 | 9.98 | 81 |

The best counts are simple grids, not new packings. Most MILP calls timed out with weak or unavailable bounds. For the n=75 corner pool the solver's upper bound was 71; this concerns only that finite model. Do not treat the incomplete center trials as proofs or allocate more time to these same static pose pools without a better construction.

## Goal leverage, accounting for overlap

At these three hypothetical sides, the three seed families plus integer frames would improve 19 sizes for **0.038871716** total, projected **22.03826036**. This takes the maximum improvement per size, not the sum of three overlapping portfolio totals. None of the three hypothetical seeds was found.

On its own under this frame projection, n=58 would need side 7.94896679, below the [confirmed lower bound 7.951759](https://squaremath.org/cases/58.html); n=94 would need 9.96795548, below the [confirmed lower bound 9.97225](https://squaremath.org/cases/94.html). Drop both as solo routes. The solo n=75 threshold 8.96206383 is above its [confirmed lower bound 8.953065](https://squaremath.org/cases/75.html), but the known feasible side remains 9. Seek a genuinely different structured seed; these calculations are not placement witnesses.

## Reproduce from Co_Kaggle/g9

```sh
export PYTHONPATH=.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m autoresearch.temp8.dotty_1.lattice_mis \
  submissions/submission_13.csv /tmp/temp8-lattice --seconds 6
```

See [the run receipt](lattice_receipt.json). MILP bounds under a time cap may vary by host. For the portfolio projection, call `frontier_budget.lift` for `(58,7.98)`, `(75,8.98)`, and `(94,9.98)` on Submission 13 effective sides and sum the largest gain per target size. Source geometries were not copied; only cited numerical lower bounds were used.
