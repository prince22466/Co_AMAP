# Combined seed targets after overlap and family filtering

Not a submission or a claim that the hypothetical sides are achievable.
Scan the Squares Project's reported verified numeric lower bounds for
1–324, cap a hypothetical improvement to the specified decrease, and
apply the integer-frame formula. When combining seeds, count only the
best contribution to each size. Pairs are exhaustive over the scenario
pool; triples use the 50 strongest individual projections.

Numerical bounds alone misleadingly favor n=320, 165, 192, 117, all
deficit-four cases. Deprioritize them using published family reports
([deficit four](https://evand.github.io/square-packing/k2m4/),
[deficit five](https://squaremath.org/result/t-298.html)); the report
filter is not a claim that every proof was independently checked.
The complement also excludes n=58, 75, 94, 242, 246, 250, 283, 309, 312,
316, 317 and 318 to focus on untested lines alongside PR #289.

| Scenario | Best single projected gain | Best pair | Best tested triple |
| --- | ---: | ---: | ---: |
| Family filter, 0.010 decrease per seed | 0.02350 (318) | 0.03928 (318, 190) | 0.04993 (318, 190, 115) |
| Complement, 0.005 each | 0.00925 (219) | 0.01575 (282, 163) | 0.02063 (282, 163, 65) |
| Complement, 0.010 each | 0.01922 (219) | 0.03267 (282, 163) | 0.04255 (282, 163, 65) |
| Complement, 0.020 each | 0.04079 (219) | 0.06934 (282, 163) | 0.09069 (282, 163, 65) |

Since we need >0.0371321 and increases in count are hard, these values are
a prioritization hypothesis, not a budget deliverable. For instance the
n=219 solo scenario would require a new 219-tile construction at side
14.98; the largest relevant S13 donor is 211 tiles at about 14.99355.

## First n=65 test

The S13 seed matches the published [Göbel upper bound](https://squaremath.org/cases/65.html)
of about 8.53553390593. Using only the S13 coordinates, 24 targeted
multi-tile perturbation/refit trials at decrements 0.001 and 0.010 resulted
in zero shorter hard-LP fits. The best maximum violation at the full
0.010 decrement was 0.00145763, and at 0.001 it was 0.00014977.
Those are infeasible starts. Do not retry the same deformation.
A new construction at n=163 is a complementary candidate for the next
pilot, or a new contact structure at n=65 instead of a jiggle.

```sh
dir=autoresearch/temp8/3body_1
export PYTHONPATH=.:"$dir/seam":"$dir/analytic" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
curl -fsSL https://squaremath.org/frontier.html -o /tmp/frontier.html
python "$dir/strategy/test_combined.py"
python "$dir/strategy/combined.py" submissions/submission_13.csv /tmp/frontier.html /tmp/combined.json
python "$dir/strategy/seed65.py" submissions/submission_13.csv /tmp/seed65.json
```

The attached receipts pin the numeric frontier snapshot and keep per-trial
results. No external packing coordinates were downloaded or used.
