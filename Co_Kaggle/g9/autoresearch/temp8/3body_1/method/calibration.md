# Blind historical recovery check

A method that cuts an infeasible residual but never recovers a known
gain is not ready to scale. This benchmark uses only earlier S3 or S5
coordinates as optimizer inputs. S13 contributes the stopping size
and an exact positive-control witness, not starting coordinates.
Count a recovery only when it achieves at least 90% of the earlier
side-to-S13 improvement and passes all three exact/parser checks.

| Benchmark | Qualified cases | Optimizer runs | 90%+ recovered | Beats S13 |
| --- | ---: | ---: | ---: | ---: |
| S3 easy, small near-45° cases | 4 | 36 | 4 | 0 |
| S5 fixed mixed sizes | 7 | 63 | 0 | 0 |
| S3 fixed mixed sizes | 6 | 54 | 0 | 0 |

All four easy cases recovered more than 99.99% with fixed-angle
polish alone. On the mixed set, the best S5 recovery was 0.81% (n=11).
The best S3 recovery was 75.45% (n=28); n=106 reached 55.77%.
The screened variants were fixed LP, snapping angles already near
a multiple of 45°, direct continuation, and six jittered starts.
Cases whose starting or held-out witness was missing, non-improving,
or unverified after tiny center hardening were omitted.

This is evidence that the polishing pipeline works on amenable
contacts but does not usually cross a geometry change. Allocate the
next pilot to cross-layout structure: seed independently from other
counts or compositions, and require an exact 90% recovery on at least
one mixed-size case before scaling. Never count the held-out S13
shape as a new offer.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python "$dir/method/calibrate.py" submissions/submission_3.csv submissions/submission_13.csv /tmp/easy.json --easy
python "$dir/method/calibrate.py" submissions/submission_5.csv submissions/submission_13.csv /tmp/s5-mixed.json
python "$dir/method/calibrate.py" submissions/submission_3.csv submissions/submission_13.csv /tmp/s3-mixed.json
```
