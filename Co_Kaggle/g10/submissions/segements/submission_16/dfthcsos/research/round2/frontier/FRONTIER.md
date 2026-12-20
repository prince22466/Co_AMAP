# FeMoCo shape and lookup frontier: necessary bounds, not a candidate

The official Submission 14 cost is 3,355,599,588.3155375; the 30× ceiling is
111,853,319.61051792. Every number here is specific to the fixed, hash-checked
FeMoCo Hamiltonian and unchanged verifier. None is a new submission score.

## New shape constraints

Write the shifted two-body target as a real matrix G in the orthonormal
symmetric orbital-pair basis (svec), and a valid fit as
Gfit = Σ svec(X_c) svec(X_c)^T, across all groups and channels. Each X has
rank at most B and the number of independent X vectors is at most R·min(B,C).
The official Frobenius gate is ||Gfit−G|| <= 0.020 Ha in this basis.

- **B≥10.** (Tr X)^2 ≤ B·||X||_F² for each real symmetric rank-B matrix.
  With the identity probe, the official target contractions are 521.849238
  and 53.297001. The 0.020-Ha residual can alter the first contraction by
  at most 76×0.020 and the second by at most sqrt(2926)×0.020. Even the
  optimistic ratio is 9.568596, excluding B≤9 independently of R and C.
- **If B=10, then R·min(B,C)≥1171 (thus R≥118).** A positive-definite
  FeMoCo orbital probe P provides a tighter joint rank witness. Let
  W_B(P)=svec(P)svec(P)^T−B·D(P), where D is the symmetric-pair matrix of
  X↦PXP. Every permissible Gfit obeys ⟨Gfit,W_B(P)⟩≤0: apply
  (Tr Z)^2≤B·||Z||_F² to Z=P^(1/2)XP^(1/2).
  Thus for any one t≥0 and fitted rank k,
  ||Gfit−G||² ≥ d_k²(G−tW_B)+2t⟨G,W_B⟩−t²||W_B||²,
  where d_k is distance to PSD rank≤k. Compute it from all negative
  eigenvalues and the positive eigenvalues below the top k.
  **A single t=.0036 is sufficient.** The frozen P is the B10
  probe from diagonal SLSQP followed by projected PSD ascent, stored as
  ordinary lower-triangular entries rounded to 1e-9 in b10_probe.json.
  P remains strongly positive (minimum eigenvalue about 0.0618).
  At k=1170 the floor is **20.001112 mHa** (post-reserve margin **0.001112 mHa**);
  monotonicity in k excludes all lower ranks. At k=1171 the same
  lower bound is 19.994715 mHa, which is not an existence result.
  The verifier of the frozen probe measures eigensystem reconstruction and
  orthogonality residuals and subtracts a numerical reserve in the spectrum
  norm before checking the margin. It is not a formal interval proof.
  Other t values in dual_rank.json are exploratory and not needed for this
  bound. This witness does not give a new joint constraint for B≥11.

## Geometry budgets

The dominant resource discontinuity is the inner state's QROAM scratch size.
At R10/B40/C32 and R16/B36/C20 a move from 7 to 8 angle bits allows a bigger
inner block and raises Q sharply. Even allowing free ANGLE queries with
J=1 and the strict physical lambda-eff floor, neither can meet 30× at
8 bits or higher. Exhaustive angle-width-admissible precision checks
restricted to 8 bits and above gave floors of 121.56M and 121.14M.
Do not assume smooth monotonicity for other shapes. These shapes can still be useful as
molecular loss diagnostics.

I scanned a finite box R≤160, 10≤B≤64, C≤80, 5–12 bits and J∈{3,5,8,10},
contracting the earlier separate rank blocks and stress-testing minimum
chemistry ranks 290/300/320/350. Every reported top point was checked against
the shipped resource model. At nominal rank 320:

| Shape | Addresses | Bits | J | Heuristic T / optimistic Q | Available ANGLE T at physical λ floor |
|---|---:|---:|---:|---:|---:|
| R16/B20/C20 | 396 | 7 | 5 | 3449 / 367 | 3065 |
| R14/B23/C23 | 398 | 7 | 5 | 3467 / 367 | 3047 |
| R27/B15/C12 | 481 | 7 | 5 | 3294 / 349 | 3556 |
| R16/B20/C20 | 396 | 8 | 5 | 3749 / 372 | 2678 |

The scan found these resource-friendly shapes but proves nothing about their
ability to achieve the physical gates. Prices per address in the sensitivity
grid are hypothetical; 5.283 is the prior public 7-bit arm's measured ratio,
not measured for these shapes.

As a practical brake on that optimistic extrapolation, I tested the existing
banked-output compiler on **non-fit lookup workloads**: keep all 76 S14
one-body rows, sample a fixed, distinct subset of its two-body rows, then
round the words to the chosen precision. These are only lookup inputs;
there is no matched molecular refit. The measured Toffoli operation count
for each selected best plan's first circuit matched an actual Kickmix build.
At 7 bits the best tested proxy still needs 5,218 ANGLE Toffolis
(R27/B15/C12/J7), implying 144.56M even at the lambda floor. At 6 bits its
best proxy is 127.78M. This is not a circuit lower bound. It suggests that
a physically valid compact fit must also produce a more compressible
angle table or have a superior loader to meet 30×.

## Reproduce

Run from the directory containing these scripts. G10 is the path to
Co_Kaggle/g10 in your checkout, FCI is the unpacked official FCIDUMP,
and TAILS is the text rank-tail file from the earlier
research/RESOURCE_FLOORS.md procedure.

    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    # Just verify the fixed witness, without reoptimizing P:
    python verify_b10_witness.py --g10 "$G10" --fcidump "$FCI" --out frozen_b10.json
    # Optional: reproduce how the probes were found and sweep nearby t values.
    python shape_congruence.py --g10 "$G10" --fcidump "$FCI" --out shape.json
    python dual_rank.py --g10 "$G10" --fcidump "$FCI" --probes shape.probes.npz --out dual_rank.json
    # Optional shape and workload screens, with Kickmix available on PYTHONPATH:
    c++ -O3 -std=c++17 frontier.cpp -o frontier
    (
        echo 'min_rank price_per_addr bits J R B C rows T Q lookup_budget proxy_cost anti sym'
        ./frontier "$TAILS"
    ) > frontier.tsv
    python lookup_frontier.py --g10 "$G10" --out proxy_lookup.json
    python frontier_summary.py --g10 "$G10" --out frontier_receipt.json

Source table and compiler are the repository's S14 archive and S16 exact
banked-output compiler. The scan omits a B10 point whose effective chemistry
rank is below the stronger witness. Keep the 30× threshold distinct from
these screens and from the public 13.75× external comparison.
