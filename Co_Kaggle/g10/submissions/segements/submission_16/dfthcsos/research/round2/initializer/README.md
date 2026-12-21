# Original FeMoCo factor initialization screen

Sources are the unchanged official FCIDUMP and fixed shift archive. No
entrant factorization, weights, or code are used. These are development
screens, not a Submission 16 verifier result.

## Necessary rank and pair support

The weighted packed-pair basis includes diagonal (pp) once and
off-diagonal (pq) with sqrt(2), so ordinary matrix Frobenius residual is
exactly the full four-index verifier residual. The target is the reference
integral matrix plus the fixed (S) and identity shift. Its one negative
eigenvalue is -0.29765 mHa: this is the unrestricted PSD error floor.
A rank-256 PSD approximation has at least 33.77 mHa error; rank 320
gives 11.74 mHa before any structured factoring or quantization.
The 20 mHa threshold requires at least rank 290. For a DFTHC shape,
each group contributes at most min(B,C) rank, so R * min(B,C) >= 290 is
necessary, not sufficient.

If a packed orbital pair is zero in every physical factor, its entire
Gram row is zero. Even removing the 326 smallest row norms (keeping 2600
of 2926 pair coordinates) already loses 20.25665 mHa from the rows alone.
This does not constrain the sparsity of each *individual* factor.

## Original compact initializer

1. Build top spectral or diagonal-pivoted Cholesky mode factors.
2. Select promising orbital frames by their weighted energy capture, and
   assign modes to fixed-size groups with a balanced assignment.
3. For each group optimize rank-one orbital directions by variable
   projection: solve the coefficient least-squares problem exactly for
   each iterate, and use the analytic normalized-orbital gradient.
4. Alternately rotate all factor rows by orthogonal Procrustes and refit
   previously optimized groups. The target factor gauge changes, but
   its Gram and physical integrals do not.

| Shape (R,B,C) | Raw per-group fitted residual (Ha) | After factor-gauge updates (Ha) |
|---|---:|---:|
| (10,40,32) spectral | 5.883027 | not run |
| (16,76,20) spectral | 0.630467 | not run |
| (32,76,10) spectral | 0.477698 | 0.301131 |
| (24,64,14) pivoted | 0.541714 | not run |
| (64,20,5) pivoted | 2.716861 | 2.557576 |
| (48,24,7) pivoted | 2.241262 | 2.059060 |
| (52,24,6) pivoted | 2.237396 | 2.026026 |

The last three shapes have more attractive modeled workspace than the
wide shapes, but their unrounded error misses the .020 Ha gate by two
orders of magnitude. The original seed method improved its fit, not the
competition score. No circuits were generated.

## Reproduce

Use the unchanged DFTHC scorer package with the materialized official
128,128,348-byte FCIDUMP. Environment: Python 3.12.16, NumPy 2.5.5,
SciPy 1.17.0, Kickmix 1.0.0. Set two BLAS threads.

```sh
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
python spectrum.py --out work
python pair_support.py --target work/spectral_target.npz --out work/pair_support.json
python group_init.py --target work/spectral_target.npz --R 32 --B 76 --C 10 \
  --seed eigen --maxiter 120 --out work/r32b76c10
python rotate_fit.py --target work/spectral_target.npz --seed work/r32b76c10/seed.npz \
  --rounds 8 --maxiter 72 --out work/r32b76c10-rotate
python -m unittest -q test_initializer
```

## C=1 positive control

With a separate unrounded pivoted-Cholesky factorization at R344 and all
76 eigenvectors per matrix, two-body residual was 15.590 mHa; B72
truncation already raised it to 28.610 mHa. This is a one-block-per-mode
control, not an economically promising compiler shape.

An analogous wholly fresh **spectral** R344/B76/C1 control was encoded with
a deterministic binary heap Givens tree and evaluated with the scorer's
unchanged word-metric functions. It optimizes only the legitimate generator
identity coefficients and reconstructs the one-body eigenvectors.

| Bits | One-body error (mHa) | Two-body error (mHa) | Chemistry word gates |
|---:|---:|---:|---|
| 12 | 3.44349 | 29.88379 | reject |
| 13 | 1.82837 | 16.59634 | pass |
| 14 | 0.86463 | 11.03584 | pass |

At 13 bits the raw norm is 748.13099, gap 4.091249 Ha, effective
normalization 78.13349, and the optimistic **free-angle** J=1 score floor
is 324.299M (>111.853M target). This is not a full circuit-verifier result.
The positive control demonstrates that the original physical pipeline
works when not compressed enough for the cost goal.

```sh
python df_tail.py --target work/spectral_target.npz --out work/c1_tail_pivoted.json --R 344 --seed pivoted
python df_positive_control.py --target work/spectral_target.npz --out work/c1_positive_control --R 344 --B 76 --bits 12 13 14
```
