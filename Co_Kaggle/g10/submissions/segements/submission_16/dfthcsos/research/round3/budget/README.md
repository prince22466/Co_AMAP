# FeMoCo round 3: frozen-dictionary and resource budget

**Target:** the unchanged official verifier score × 30 must not exceed the
accepted S14 baseline 3,355,599,588.3155375. The corresponding cap is
111,853,319.61051792. A factorization must also pass both 20 mHa errors and
the official validity/resource checks. This card contains no submission or
new verified score.

## Hard shape exclusion

For the fixed FeMoCo shift, the scoring algebra gives
`2 Lambda - E_gap >= 559.1324731485038 Ha`. In fact, with `A = sum(abs(eig(h)))`,
`M = abs(H2_I) + sum(abs(w), axis=B)` and `W = H2_I - sum(w,axis=B)`, the other
terms in `2 Lambda - E_gap` are `A + trace(h)` and `sum(M² - W²)/2`; both are
nonnegative. With the strict `E_gap > 3.914898 Ha`, the physical lower
normalization is 46.78617959252637. The round 3 attempt to strengthen it
via negative antisymmetric spectral trace contributed zero: the
hash-checked target's antisymmetric reshuffling is positive (smallest
eigenvalue 0.0028857185563).

Use the official `SpinFreeData_V1` with `chi=10`, and all `1 <= brot <= 63`.
Optimistically set ANGLE Toffolis/workspace to zero and live batch size to
one (for each fixed bit width fewer live words cannot increase the score).
Even then R64/B60/C28 and R65/B60/C28 are **excluded for 30×** at all precisions:
their minimum score floors are respectively **168,560,078** and
**171,119,142**, both at 4 bits. This says nothing against incremental
improvements at these shapes. Larger reported ANGLE widths are not the
same quantity as scored `Q_total`.

## Where the compact chemistry error comes from

For each group `r`, place the decoded rank-one symmetric pair atoms
`svec(u_rb u_rb^T)` in `A_r`; off-diagonals of `svec` are multiplied by
sqrt(2), so paired matrix Frobenius error equals official 4-index error_2.
Any feasible two-body fit is `sum_r A_r (w_r w_r^T) A_r^T`. Freeze word
table and tree, then do two independent relaxations:

1. Let `Q` span all atoms. Allow an arbitrary PSD approximate interaction
   with range within `Q` and rank at most `R min(B,C)`. If `sigma_j` are
   the largest positive eigenvalues of `Q^T G Q`, the lower bound is
   `sqrt(||G||_F² - sum_j sigma_j²)`.
2. Drop PSD, per-group rank and any coefficient constraints, but preserve
   the grouping. In the compressed coordinates, let `U` concatenate
   orthonormal local atom bases. Any symmetric `Z` satisfying
   `U_r^T Z U_r = 0` for all groups annihilates every allowed interaction.
   Choose a witness from the residual of an ordinary relaxed linear
   solve: zero diagonal group blocks of `U^T Z_guess U`, then conjugate by
   `U^-T` and `U^-1`. Its certified-in-exact-arithmetic contribution
   `abs(<Z,Q^T G Q>)/||Z||_F` in the range of `Q` is orthogonal to the
   residual outside that range. The stated group bound is their
   quadrature. Convergence of CG is not needed for validity of the witness;
   it only helps the tightness. The implementation uses double precision,
   not interval certification. Relative witness leakage was below 6e-16
   for all five artifacts; each rejection margin is larger than 1 Ha.

| Original table | Current error_2 (Ha) | Atom-span PSD lower (Ha) | Grouped lower (Ha) |
| --- | ---: | ---: | ---: |
| R16/B20/C20, b8 cold | 2.903836 | 1.074181 | 2.733697 |
| R16/B20/C20, b8 warm | 1.343409 | 0.552495 | 1.301176 |
| R16/B20/C20, b8 GN | 1.295481 | 0.509729 | 1.248909 |
| R27/B15/C12, b7 cold | 3.153211 | 1.081651 | 3.018027 |
| R27/B15/C12, b7 warm | 1.487846 | 0.615721 | 1.455205 |

**Consequence:** Even arbitrary coefficient refits can remove at most
3.60% of the current error on the best R16 and 2.19% on the warm R27
with words/groups frozen. The dictionary and group assignment must
improve, not just the W optimization. These bounds are conditional on the
actual frozen words and grouping, not a proof against either shape.

## Resource calibration and two next targets

The static count matches the existing repository's Gray-prefix compiler.
The pre-pass splits and allowed batches 1 through min(75, width budget)
were tested. The diagnostic-only tables lack their final 76 one-body
rows; the screen fills them with zeros solely to compare the original
two-body tables. This is **neither** a true resource floor across circuit
families **nor** a complete-table estimate guaranteed to lean in either
direction.

| Best observed Gray layout for warm/GN dictionary | J | ANGLE width | T/forward | Available at physical λ floor | Available at λ=52 |
| --- | ---: | ---: | ---: | ---: | ---: |
| R16/B20/C20, b8 | 13 | 120 | 1,944 | 867 | 592 |
| R27/B15/C12, b7 | 15 | 121 | 2,050 | 1,205 | 919 |

The existing measured-copy compiler was also screened (J=3..16,
integer splits) on the two cold artifacts. It used 2,638 T/forward at
J7/width127 for R16 and 2,818 T/forward at J8/width127 for R27, compared
with budgets 897 and 1,259 respectively at λ=52. These are compiler
observations, not impossibility results.

1. **R16/B20/C20 b8:** use the lower-error GN artifact only as a control.
   Rebuild a shared/grouped atom dictionary so the frozen grouped screen
   drops substantially (research checkpoint <0.10 Ha, final exact
   error_2 <=0.020 Ha). Run both direct chemical error gates before a
   full build. Independently search structured exact tables at J5, with a
   budget **<=1,016 ANGLE T/forward** at λ=52 and width <=128
   (`T_fixed=3749, Q_total=372`).
2. **R27/B15/C12 b7:** the wider resource room makes this the
   complementary lane, not another W polish. A re-seeded/grouped dictionary
   must move the current 1.455 Ha grouped bound toward the same checkpoint.
   Target **<=1,434 ANGLE T/forward** at J5, λ=52 and width <=128
   (`T_fixed=3294, Q_total=349`). Cross-check actual λ and both exact
   chemical errors on the identical generated table. Changing the table
   after a counted estimate invalidates it.

For any measured table use
`T_allowed_pass = floor((score_cap / (lambda_eff * Q_total) - T_fixed) / 2)`
with `Q_total = Q_prep,persistent + J*bits + max(Q_prep,temp,Q_ANGLE,temp)`.
λ=52 is a sensitivity scenario, not an asserted value for a compact fit.

## Reproduction

Use BLAS1, the original handoff diagnostic NPZs listed in
`dictionary_artifacts.sha256`, the official dependency environment, and
the unchanged official FCIDUMP (SHA-256
`e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`;
the chemistry screen checks it). Example from the shared output root
with `G10` pointing to `Co_Kaggle/g10`:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python budget/frozen_dictionary.py --self-test
python budget/resource_budget.py --g10 "$G10" --self-test
python budget/frozen_dictionary.py --g10 "$G10" fit/gn-r16-b20-c20-b8/diagnostic_seed.npz:8
python budget/resource_budget.py --g10 "$G10" --shape 64 60 28 \
  fit/gn-r16-b20-c20-b8/diagnostic_seed.npz:8
```

All fits and tables are original FeMoCo runs. The NumPy/SciPy self-test
checks exact dual witness examples, including skew atom bases; the
resource self-test compares static counts and widths with circuits that
the existing kickmix compiler actually constructs on deterministic
small tables. Neither substitutes for the full official verifier.

