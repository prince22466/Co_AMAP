# Seven-bit group compression: where reducing B pays, and where it fails

**No score gain.** Nine FeMoCo groups and 45 positive-semidefinite (PSD)
channels per group are retained. The test removes original seven-bit
orbital rows, refits the grouped coefficients, and then trains the retained
angle words *as integers*. This differs from reducing C, partitioning
unchanged rows into new groups, or rounding after continuous training.

| B | Seven-bit PSD E2 after initial weight fit | Equal-budget weights only | Weights + integer moves | Final unrestricted floor |
|---:|---:|---:|---:|---:|
| 126 | 34.669 mHa | 34.134 mHa | 32.395 mHa | 20.718 mHa |
| 111 | 196.218 mHa | 186.427 mHa | 158.351 mHa | 97.377 mHa |

On B=111, exact integer updates reduced achieved two-body error by **15.06%**
against a matched weight-only control. That is **not** a 15% improvement in
the submission score. The result still exceeds the 20 mHa chemistry limit
by nearly eight times. The final dictionary could not pass even with
unrestricted covariance across groups. No one-body fit, lookup compilation
or official score was warranted.

## Candidate generation and controls

In each original group, delete the row with smallest loss in that group's
current two-body operator after projecting its coefficient-weighted
generators onto the surviving rows. Refit PSD blocks of rank at most 45
against the full shifted target by block coordinate descent. For each
retained row, differentiate its frame loss with respect to the Givens-tree
angles; try a one-word move in the predicted downhill direction at the
two highest-gradient angles. Evaluate changes in the **actual seven-bit
forward loss** before selecting a trial block; accept only after checking
the interaction-inclusive full loss against unchanged words. Refit PSD
weights after each round. The fastest single-change loss prediction is
compared against a direct reconstruction every round with a beneficial
proposal. The frozen control has the same initial conditions and total
number of PSD sweeps; it is not the incumbent Submission 21. The subset or
word search is not exhaustive. These are local, numerical results.

## Resource cliffs and the independent deletion certificate

For B=127, 111, and 95, seven bits and batch size five give unchanged scored
Q=405 and heuristic T of 6,422, 5,985 and 5,548 respectively. At the
Round 04 normalization, to reach 15× these shapes allow **2,682, 2,900,
and 3,119** lookup Toffolis per pass. These are integer ceilings conditional
on that normalization; new lookup tables and their costs are unmeasured.

A separate backward greedy selection minimizes incremental *global* projection
error rather than preserving each original block. It uses rank-one Schur
downdates and checks the accumulated loss by QR at every reported B.
The resulting B=124 dictionary had a relaxed floor of 18.908 mHa, while
B=111 had 41.413 mHa. This does not establish a realizable grouped fit.

Beyond the tested subsets, **any selection of 95 (or fewer) of the original
127 rows in each group fails** even with unrestricted global weights:
a numerical lower bound is 20.493 mHa at B=95 (24.145 mHa at B=79).
It does not cover new seven-bit words or pruning with unequal group quotas.

For rectangular feature rows F, take Fᵀ=QR. In full-span coordinates,
M=QᵀTQ is the shifted target; the rows dᵢ of R⁻¹ normalized to unit
length are perpendicular to every other feature row. If rows S are removed,
let H project onto their dual span. The increase in squared unrestricted
E2 is 2 tr(HM²)−‖HMH‖², at least tr(HM²). For any positive weights aᵢ
and ρ=λmax(Σ aᵢ dᵢ dᵢᵀ) over **all** rows,

    tr(HM²) ≥ Σ_{i ∈ S} aᵢ ‖M dᵢ‖² / ρ.

In each group, sum the smallest 127−B contributions to bound *all* balanced
deletions. Compute this for several weight scalings, optionally clipping
each group's contributions at the guaranteed order statistic to tighten
ρ. Add to the full-frame squared residual and take a square root. This is
a numerical (not interval arithmetic) bound, verified on 100 exhaustive
small synthetic subsets; single-deletion identities on the FeMoCo frame
were separately checked by direct QR to within 1.1e−16 Ha. Matrix signs,
grouping and covariance rank are unrestricted in this lower-bound calculation.

## Reproduce

Use the Round 01 verifier environment, full official FCIDUMP and variables
`PKG`, `S21` from the repository root. Let `HERE` be the directory holding
these four Python scripts. No inherited checkpoints or candidate binaries
are published.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1 PYTHONPATH="$PKG"
python "$HERE/test_certificate.py"
python "$HERE/row_screen.py" --input "$S21/submission.npz" \
    --reference-receipt "$S21/research/round01/receipts/s14-official.json" \
    --anchor-receipt "$S21/research/round04/receipts/high-cache-official.json" \
    --out row-screen.json
OPENBLAS_NUM_THREADS=1 python "$HERE/row_bound.py" --input "$S21/submission.npz" --out row-bound.json
for b in 111 126; do
  if [ "$b" = 111 ]; then n=8; s=10; f=2; else n=16; s=24; f=4; fi
  for mode in native fixed; do
    opts=(); [ "$mode" = fixed ] && opts+=(--freeze-words)
    python "$HERE/learn_pruned.py" --input "$S21/submission.npz" --B "$b" \
        --cycles "$n" --start-sweeps "$s" --fit-sweeps "$f" "${opts[@]}" \
        --out "b${b}-${mode}.json"
  done
done
```

All metrics are in hartree in the JSON receipts. Floating point and exact
tied candidate priorities can vary with math libraries; receipts record the
observed runs, not a determinism guarantee across platforms.
