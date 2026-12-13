# n190: independent chord schedules, then permutation lift

This is a full-count material preflight, not a local donor search. There are no donor or target poses in the inputs. The mechanism replaces the 2-D neighborhood as the main state variable: two independent 1-D profiles of 190 whole squares, then nonlocal permutations of their coordinates within bearing-magnitude families and free sign changes. All moves preserve both 1-D loads; a difference in 2-D collision cost comes solely from how the marginals are joined.

## Preregistered gate

At each of 13.999999 and 13.992, run six donor-free starts through a 1-D chart optimization and compare to equal true-unit stratified starts, with 150,000 identical-budget annealer proposals in both branches. A matched full-pose fit requires a marginal endpoint simultaneously passing:

- Both exactly evaluated 1-D chord maxima at most nominal side + .012.
- In the 2-D lift, max SAT penetration ≤ .20 and summed squared penetration ≤ .30.

The first check is a necessary projection relaxation with .012 allowed preflight slack, not a proof of 2-D feasibility. An eventual witness would require full-pose repair, zero overlaps and all four pinned v20 routes. The two conditions were recorded before a 2-D result.

For each nonzero folded bearing `theta`, set `c=cos(theta)`, `s=sin(theta)`, `h=(c+s)/2`, `d=(c-s)/2`. A unit square's horizontal and vertical chords as a function of distance `t` from its center are `min(s, max(0,h-|t|))/(c*s)`. Its entire profile is piecewise linear and has integral one. For each axis the maximum sum is attained at one of the 760 shoulder/end knots. Optimize their translates analytically, including the derivative of the moving knots, and verify exact knot peaks with a separate dense sampled check and a finite-difference gradient test. No near-axis profile is approximated as a small box. `permutation.cpp` uses identical random seed/budget for each paired lift and exact unit-square SAT gaps; independent NumPy reconstruction verifies cost, peak, and that both full ranked coordinate lists per magnitude stayed unchanged.

## Result

| Nominal side | Best worst-axis chord load after fit | Required preflight cap | Best marginal squared SAT overlap | Best matched stratified |
|---|---:|---:|---:|---:|
| 13.999999 | 14.60013848571536 | 14.011999 | 5.09866410537881 | 3.59822706273264 |
| 13.992 | 14.77769081283710 | 14.004 | 4.73631861808722 | 3.64284408897989 |

0/12 paired-axis material charts passed. Marginal fitting did lower worst-axis load on all 12, but all 12 fixed-marginal permutation endpoints have higher squared SAT overlap than matched stratified endpoints. 0/24 endpoints reached the joint gate. The validator checked analytic gradient error `5.2688e-08` and independently compared the knot maximum with a dense quadrature. No full-count fitter, legal endpoint, score offer or upload. These results retire *this* fixed-bearing chart generator and lift, not any n190 construction, or even the existence of a 1-D feasible n190 chart.

## Reproduce

From the G9 project root:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -Wignore -m autoresearch.temp8.dotty_1.n190_marginals.marginals n190_marginals_replay
```

Measured 21.342s wall for the primary run, using at most two processes/threads simultaneously. See `run/preregister.json`, `run/marginal_only.json`, and `run/receipt.json`.

Clean replay: all three JSON files and the C++ endpoint hash matched byte-for-byte, in 20.142s wall.

## Separate one-axis inventory diagnostic

This diagnostic does not change or rerun the primary gate. It chooses radial center pairs reflected about the axis midpoint, at eight literal angles from 0.5° to 45°. Using broadened numerical row capacities and guarded profile coefficients, an LP calculates an optimistic *fractional* capacity. Its dual weights are saved and the full dual inequality (including residual correction) is replayable without solving. Extending those same duals to unrestricted centers gives weak bounds and supports no claim beyond the finite center bank.

The symmetric integer program was allowed 25s per side; both stopped at the time limit. Its selected **one-axis** chords are independently replayed at every knot:

| Nominal side | Guarded finite fractional upper | Whole-unit 1D incumbent | Max load of this chart | Integer solver status |
|---|---:|---:|---:|---|
| 13.999999 | 191.54359946498 | 184 | 13.99902656897 | time limit, tracked bound 190 |
| 13.992 | 191.27767410765 | 186 | 13.98415202815 | time limit, tracked bound 190 |

Integer totals are even in this symmetric bank, so the guarded relaxed bounds alone allow at most 190, not fewer. The existence of a 190-chart in the bank is unresolved. The TSVs contain center ordinates and input angles only, not a simultaneous 2-D placement or a Kaggle witness. No second 2-D optimizer was launched.

```sh
# Optimizer-free validation of the archived primal selections and duals:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  python -Wignore -m autoresearch.temp8.dotty_1.n190_marginals.chord_domain \
  autoresearch/temp8/dotty_1/n190_marginals/chord_domain_run --audit

# To regenerate, omit --audit and choose a new output directory.
```

Measured 51.445s wall for the auxiliary solver, 0.602s for archived validation. The auxiliary `receipt.json` SHA-256 is `bd59cdb45d3b87bdca50de9bc1621267ad027e2e9331d1ffeea02058a659c056`. The time-limited solve may choose a different incumbent on another machine; judge the archived coordinates by the independent audit.
