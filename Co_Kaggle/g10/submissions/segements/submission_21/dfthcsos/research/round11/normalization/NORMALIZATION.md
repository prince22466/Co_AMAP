# Fixed FeMoCo target: a normalization floor for every admissible fit

**Changing the chemistry normalization alone cannot reach 15×.**
With Round 04's circuit resources, even the most optimistic normalization
would give less than **13.08493×**, vs the measured 13.06373×. The
15× goal at the same resources would require λ_eff ≤40.81293; the official
FeMoCo formulas imply **λ_eff >46.78617**. Thus lowering normalization
at those resources could cut cost by less than **0.1620%**.

## Derivation

Use the verifier's conventions. For each channel let s be the signed sum
of its orbital coefficients, a their one-norm and z the verifier offset
`inputs.W` (the archived raw identity coefficient is z+s, not z). Let
e denote the eigenvalues of h1_prime, L1=Σ|e|, and

    g0 = E_upper − E_core + N_electron · beta_1.

The official equations are

    Λ = L1 + (1/4) Σ_channels (a + |z+s|)²
    gap = g0 + L1 − Σe + (1/2) Σ_channels z².

Subtracting gives the exact identity

    2Λ − gap = −g0 + Σ_e (|e| + e)
                 + (1/2) Σ_channels ((a+|z+s|)² − z²).

Each remainder is nonnegative: a≥|s| implies a+|z+s|≥|z| by the
triangle inequality. For the shipped reference and mandatory fixed shift,
g0 = −559.132473148504 Ha. Since the score also enforces gap >3.914898 Ha,

    λ_eff² = gap (2Λ−gap) > 3.914898 × 559.132473148504.

No monotonicity assumption about sqrt(gap(2Λ−gap)), upper bound on the gap,
fixed group Gram matrix, original row set, or special channel sign pattern
is needed. The bound also holds when one- and two-body fit constraints are
imposed because it already holds on a superset. It is not a bound for
other targets or alternative score or shift conventions. It does not assert
that the inequality is attainable simultaneously with the chemistry gates.

## What changes in the lookup budget?

At seven bits and batch size five, the score is λ_eff Q (H+2A), where H is
the heuristic Toffoli count and A the ANGLE count per pass. Even allowing
the best conceivable normalization, the **absolute** budget on the existing
(9,127,45) shape is at most 2,692 A, vs the current 3,556 and the 2,682
budget at its measured normalization. Changing coefficients and getting the
full possible normalization benefit would still leave at least **864**
Toffolis per ANGLE pass to remove at fixed Q and H. For (18,63,23) the
optimistic ceiling is 3,832 instead of 3,822. None of these ceilings is an
achieved circuit count. Changing Q or H changes the ceiling.

## Reproduce

From the repository root, with the full checksum-matched official
FCIDUMP and the Round 01 verifier environment:

```bash
G=Co_Kaggle/g10
PKG="$G/competition_material/google-verifiable-quantum-circuit-compilation"
S21="$G/submissions/segements/submission_21/dfthcsos"
PYTHONPATH="$PKG" OPENBLAS_NUM_THREADS=1 python "$HERE/normalization_floor.py" \
    --input "$S21/submission.npz" \
    --baseline "$S21/research/round01/receipts/s14-official.json" \
    --anchor "$S21/research/round04/receipts/high-cache-official.json"
```

Set `HERE` to the directory holding this script. It reads the packaged
reference constants, independently reconstructs the Round 04 one- and
two-body remainders from the seven-bit words and coefficient data,
checks the identity against the official receipt, and evaluates 100
sign-randomized algebra regression cases.
