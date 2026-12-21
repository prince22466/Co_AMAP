# Round 24 controls: price the whole milestone before fitting

The unchanged S14 baseline costs 3,355,599,588.3155375. Round start was
1.851791184745198× verified, so this round's additive +3 target is
4.851791184745198× (cost at most 691,620,776.8516657). This is
a 61.83% cut versus the current verified cost. None of the controls
below passed all chemistry, normalization, and lookup gates.

## Retaining just the useful rows of the verified R19 seed

Select equally many physical rows in each teacher group by the native
two-body coefficient norm, weighted local pivoted QR, random, or global
spectrally weighted QR. For each fixed union of packed quadratic rows
and orthoprojector P, the best unrestricted symmetric fit is PHP. Its
Frobenius distance to the true H is a lower bound even before restricting
group structure, PSD and coefficient rank. The computed projection
contains every selected row; no SVD cutoff can make the bound optimistic
in the wrong direction. The code checks numerical residual and adds slack.

| Rows per group | Best tested fixed-pool floor | Best stock T/pass (weighted layout) | Conditional cost at R19 lambda |
|---:|---:|---:|---:|
| 16 | 0.489040 Ha | 8,150 | 655.9M |
| 24 | 0.245840 Ha | 10,850 | 897.4M |
| 32 | 0.136241 Ha | 23,278 | 1,756.9M |
| 40 | 0.064844 Ha | 23,256 | 1,845.3M |
| 44 | 0.025146 Ha | 23,258 | 1,846.5M |

The selected stock layout T counts agree with the emitted circuits'
operation counts; we did not run an exhaustive truth-table replay on
these rejected candidates. The rows selected by the method with the best
chemistry floor are not always the same rows whose price is printed.
The global pivot schedules were consistently worse than the local ones.
At B16, letting every ray move and refitting each teacher channel improves
direct rounded E2 from 5.143533 to 3.798673 Ha. This tests that nonlinear
geometry gets off the frozen floor, not that the moved table remains
inside the same resource price. Even the best common 16-dimensional
physical space per old group leaves at least 1.134017 Ha in stacked
teacher-channel error before requiring rank-one rays. That bound is on
teacher regression, not competition E2. Local spectral truncation at
unchanged B60 misses E2 already at C27 (20.515589 mHa), while even C8
would require the same 22,691 T lookup to fit a 7,659 T budget at the
held normalization. These controls reject the specific thinning and
truncation paths, not all regrouping or compilation.

## Rotate the molecular channels before creating orbital groups

The fixed target's unrestricted rank-320 factor has 0.011743 Ha
error. Orthogonally rotate this square root to localize its packed
coordinates before assigning sets of 10 channels to groups and
selecting 28 physical rays per group. No change to the unrestricted
Gram was measurable (worst drift < 1e-9 Ha). Four identical PSD
continuation sweeps after b8 quantization show:

| Channel coordinates | Exact E2 | Arbitrary fixed-span floor | Static stock T/pass |
|---|---:|---:|---:|
| Eigenvectors, unrotated | 3.796426 Ha | 0.542778 Ha | 5,484 |
| Plain sparsifying rotation | 2.774184 Ha | 0.207738 Ha | 5,444 |
| Preweighted sparsifying rotation | 2.506109 Ha | 0.211390 Ha | 5,455 |

The best of these is 34.0% below its matched control with a slightly
smaller static resource bill. The span floor is still far outside the
gate. These are compiler counts, not a dirty emitter test or a complete
score. The medium b7 fit in the other lane is much closer.

## Certify whether normalization is even affordable on a fixed fit

For fixed decoded channels X and organizer molecular shifts, let
H0 be the fixed one-body matrix before the learned offset a is applied,
and K the corresponding constant in the gap G. For any orthoprojector
P (or any positive contraction), the negative-spectrum term gives
`G >= K − 2<P,H0> + 2a·(X P) + ||a||²/2`. Minimizing its right-hand
side over every a proves the lower bound
`K − 2<P,H0> − 2||X P||²`. A projector or smoothed contraction
from a numerical gap optimizer only proposes a feasible dual witness;
no optimizer stationarity assumption is needed.

For native row weight-column vector w, write S=sum(w), A=sum(abs(w)).
Since |S|≤A, `(A+|a+S|)^2−a^2 >= A^2−S^2`. The physical positive-spectrum
term then gives `2Λ−G >= −K + sum(A²−S²)/2`. Multiplying these lower
bounds gives a normalization floor after checking the factor signs.
Discarding the nonnegative weight-column term makes the floor invariant
to *any* refactorization preserving the same packed Gram. Numerical
bounds use explicit float64 slack and are checked by a separate synthetic
oracle. They refer to the unmodified physical verifier equations.

| b7 R33/B59/C28 fit | Actual word E1 | Actual word E2 | Actual effective lambda after the gap fit | All-offset, fixed-weight lower | Required at exact lookup price |
|---|---:|---:|---:|---:|---:|
| Affinity union | 0.188065 | 0.803496 | 123.538 | 120.809 | ≤71.414 |
| After nonlinear retraction | 0.114806 | 0.436154 | 76.966 | 75.276 | ≤71.570 |

The older fit is also ruled out even if one rotates all the columns
without changing the Gram (lower lambda 99.763, hence cost ≥966.175M
at this T×Q). The newer fit's weaker Gram-invariant bound is 62.833,
so the fixed-weight rejection does not extend to all factorizations
of the newer fit. Replacing placeholder one-body words can change the
lookup bill; every capped result in this section holds that existing
exact T×Q fixed. Word E1 still rejects both fits on the tested offsets.

## Replay

Use pinned S14, the original R19 local checkpoint whose SHA is declared
in `trim_witness.py`, the official hydrated FeMoCo FCIDUMP, and the same
dependency/import setup as R23. Add this directory and the adjacent
`multigroup` directory to the Python path. Set OpenBLAS/OMP/Rayon to
one thread. Archive hashes are in the receipts. No changes were made to
the verifier, contest limits, or other segments.

```sh
python test_controls.py
python trim_witness.py "$S14" "$R19" "$OUT/bands.json"
python global_select.py "$S14" "$R19" "$OUT/bands.json" "$OUT/global.json"
python price_thinning.py "$S14" "$R19" "$OUT/bands.json" "$OUT/prices.json"
python physical_teacher.py "$S14" "$R19" "$OUT/bands.json" "$OUT/teacher16.json"
python rotated_channels.py "$S14" "$OUT/rotation"
python onebody_shift.py "$WIDE" "$OUT/onebody-wide.json" --T-pass 8895 --fixed-T 6979 --scored-Q 391
python onebody_shift.py "$RETRACTED" "$OUT/onebody-retract.json" --T-pass 8868 --fixed-T 6979 --scored-Q 391
python energy_direction.py "$S14" "$RETRACTED" "$OUT/onebody-retract.npz" "$OUT/direction"
```

The smoothed feasible-contraction audit tightens the retracted fit's
all-offset bound from 73.040 to **75.276** at the fixed coefficient
orientation (both exceed 71.570), without changing the absolute
channel-rotation result. See `onebody-smooth.json`. This is why the
successful test in [the wide lane](../wide/README.md) changed the
coefficient orientation, not only the native offsets.

Contraction-weighted refitting, tested independently before rotating the
retracted fit, changes the gap dual on the **same frozen witness** by
−3.034 Ha at weight 4 (E2 0.434176 Ha), versus +0.219 Ha for the otherwise
matched E2-only refit (0.429324 Ha). This is not a measured reduction in
convex optimal gap or actual normalization: the maximal witness can
change. The larger weights hurt generic E2. `direction-receipt.json`
contains all four matched traces.

On the exact-lookup, physically rotated fit, optimizing the learned offset
against the fixed one-body word grid reduced independently replayed E1
from **0.114806 to 0.093625 Ha**. The unchanged E2 is **0.436154 Ha**.
The best admitted offset uses `lambda_eff=71.541431`, so the identical
replayed circuit's pre-rejection product rises from 676.124M to **691.177M**:
only **0.443M** remains in the first-rung budget. The E1-only unconstrained
trial reached about 0.0808 Ha but overspent the budget. The fitter uses
the true molecular error with eigenvalue matching, checks locally smooth
analytic derivatives against finite differences, and runs an independent
unchanged word evaluation on the accepted offset. It learned no different
word table; established dirty circuit tests remain valid. Neither variant
meets the chemistry requirement.

```sh
python onebody_shift.py "$RETRACTED" "$OUT/onebody-smooth.json" \
    --T-pass 8868 --fixed-T 6979 --scored-Q 391 --smooth
python fit_fixed_onebody.py "$ROTATED" "$OUT/fitted-onebody.json" --total-T 24709 --total-Q 391
python audit_round24.py "$ROTATED" "$ROTATED_LOOKUP" "$OUT/audit-round24.json"
```
