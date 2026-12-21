# FeMoCo resource-floor diagnostics for DFTHC-SOS

These are lower bounds or model screens, not a scored submission or a claim that the 30× target is impossible. The fixed FeMoCo target, thresholds, verifier, and unchanged Submission 14 comparator are in the competition material. An untouched full verifier run returned 3,355,599,588.3155375 for S14; the 30× objective is at most 111,853,319.61051792.

## Normalization and score

Let `w` be the native `W` array, `u = H2_I - sum_b(w)` the offset, and `M = abs(H2_I) + sum_b(abs(w))` termwise. Write `h` for the absorbed one-body matrix and `A = sum(abs(eig(h)))`. The shipped `evaluate_words` formulas give:

```text
d0 = E_upper - ecore + eta * beta_1 = -559.1324731485038
E_gap = d0 + A - trace(h) + 1/2 sum u^2
2 Lambda = 2 A + 1/2 sum M^2
2 Lambda - E_gap = -d0 + (A + trace(h)) + 1/2 sum (M^2 - u^2)
```

Since `A + trace(h) >= 0` and `M >= abs(u)`, the last two terms are nonnegative. The strict gap gate implies `lambda_eff > sqrt(3.914898 * (-d0)) = 46.78617959`. This is independent of the feasibility of any particular angles or factor size.

At fixed S14 dimensions, the lowest heuristic-only product over admissible bit widths uses 8-bit angles (`T=12,557`, `Q=642`), pretending all angle oracles are free and only one live word is needed. It gives a score floor of 377.17M, still more than 3× the target ceiling. No accuracy claim is made for 8 bits.

The public 7-bit reference geometry R=9, B=127, C=45 has a heuristic-only floor of **113.27M** at J=1 (T=6422, Q=377), already above 111.85M. At its actual J=5 the corresponding floor is 121.69M. An oracle rewrite by itself cannot reach 30× at this geometry and precision.

## FeMoCo structure

Let `G[p,q,r,s] = tei[p,q,r,s] + (S[p,q] I[r,s] + I[p,q] S[r,s])/2`. A fit writes this fixed-shifted tensor as `sum_{rho,c} X[rho,c] ⊗ X[rho,c]` within 20 mHa Frobenius error. In the orthonormal symmetric pair basis its best rank-289 positive-semidefinite error is 20.187308 mHa; rank 290 gives 19.858426 mHa. For the class in the verifier this requires **R min(B,C) >= 290**.

Reshuffle the four-index Frobenius tensor to `(p,r),(q,s)`. The action `sum X⊗X` then preserves the symmetric and antisymmetric two-orbital subspaces. All fitted `X[rho,c]` for fixed `rho` have range in the same span of the B vectors. Each group's rank contribution in these blocks is at most `binom(min(B,76)+1,2)` and `binom(min(B,76),2)`, respectively. The exact numerical best rank errors force rank **2898 symmetric**, **2822 antisymmetric**. Their squared projected residuals add because these blocks are orthogonal; the screen checks both tails jointly. This excludes B=1 unconditionally and forces e.g. R≥101 for B=8. It does not imply a rank-feasible geometry has a good DFTHC approximation.

The geometry screen shows why another fitted factorization must come first. At 7 bits, R14/B21/C21/J8 would leave only about 2,774 Toffolis for all angle queries (optimistic lambda and workspace). R27/B16/C11/J8 leaves about 3,050. Neither shape is a constructed candidate. Ordinary full unary lookup does not meet the target anywhere in the finite scan; this is a model estimate for that lookup, not a circuit lower bound.

## Reproduce

Use the repository's `Co_Kaggle/g10` as `$G10`, the released FCIDUMP matching the hash in `dfthcsos/scoreinfra/reference.py`, and the default full verifier JSON for S14 as `$BASE`.

```bash
OPENBLAS_NUM_THREADS=2 python floors.py --g10 "$G10" --fcidump "$FCI" \
    --s14-receipt "$BASE" --out diagnostic.json --tails rank_tails.npz
python - <<'PY'
import numpy as np
x=np.load("rank_tails.npz",allow_pickle=False)
with open("tails.txt","w") as f:
    for key,n in (("chemist_psd",2927),("antisymmetric",2851),("symmetric",2927)):
        a=x[key]
        np.savetxt(f,np.pad(a,(0,n-len(a)),mode="edge"),fmt="%.17g")
PY
c++ -O3 -std=c++17 geometry.cpp -o geometry
./geometry tails.txt 512 192 128 > geometry.tsv
python geometry.py --g10 "$G10" --floors diagnostic.json --grid geometry.tsv --summary summary.json
```

The Python check compares every reported cost pair with the shipped cost model and checks orthogonal reshuffle norm preservation on a synthetic factorization. The scan covers R≤512, 2≤B≤192, C≤128 and bits {5,…,14,16}; for each it searches all feasible J up to 75. It neither exhausts all mathematical dimensions nor accounts for existence of an angle circuit within the displayed optimistic budget.
