# Unequal-precision orbital grid from the first pursuit step

Original fixed FeMoCo only; no competition source, official shifts, or original
FCIDUMP is changed. The archive is a two-body chemistry diagnostic. One-body
words are rebuilt by the same zero-offset diagnostic routine in each arm, so
neither E1 nor the gate proxy is an official submission score.

The common declared chart is b6, with the same R24/B25/C18 shape and J7/L6 lookup.
A coarsened column only uses multiples of 4 on the b6 grid. Its two lowest bits
are identically zero for two-body rows; no global orbitals are physically
removed, and one-body words remain unconstrained. Each orbital proposal is
rounded onto this unequal grid **before** its grouped PSD fit and acceptance,
starting at the first group of the initial pursuit. All arms use two complete
passes of the same original linked pair proposal generator/seed. The original previous-dictionary re-encoding and exact previous-word
refit are both considered in each second-pass block. The b6 control
reproduces the archived R24 seed's E2.

Sensitivity ranking comes from the same existing early unconstrained b6 pilot
(not a fit that already qualified). If the two touching amplitudes before
angle k are a and b, the orthogonal suffix preserves the sensitivity
( |dv/d	heta_k|^2=a^2+b^2 ); the rank-one projector's squared
sensitivity is twice this. Multiply by squared coefficient-row norm and the
coarsening displacement squared and sum across pilot atoms. This proxy does
not include cross-terms between simultaneous coarse angles and is only a way
to select the grid, not a proof of chemistry accuracy.

- Control: no coarse orbital columns.
- Sensitivity: choose 18 lowest-sensitivity columns with stride 4.
- Random: choose the same number of columns with a pinned random seed.
- Paired: dynamic programming selects the same 18 columns with a penalty
  for molecular sensitivity and rewards adjacent J7-delta endpoints that
  can both be coarse (one endpoint suffices if the other is padding).

The unchanged official word evaluator independently checks each final E2
against packed residual reconstruction. Circuits for the diagnostic tables
are modeled with the exact ANF DFS counts and emitted in memory. Width and
Toffoli counts must match the emitters batch by batch. No full chemistry
acceptance/shot replay on rejects.

## Reproduction

Hydrate the official FCIDUMP under `V` (the competition verifier parent)
and point `S14` to the unmodified official S14 archive, and `PILOT` to the
Round 6 matched R24/B25/C18 `start/diagnostic_seed.npz` (b6, before its
200-step training). `P` is the Submission 16 DFTHC-SOS directory and `OUT`
is a new working directory.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
R3="$P/research/round3"; R4="$P/research/round4"
R5="$P/research/round5"; R8="$P/research/round8"
export PYTHONPATH="$R5/budget:$R4/budget:$R4/precision:$R3/budget:$R3/fit:$P/research:$P:$V"
for arm in control sensitivity random paired; do
  python "$R8/algebra/early_mixed_grid.py" --source "$S14" --pilot "$PILOT" \
      --mode "$arm" --out "$OUT/$arm" --columns 18 --stride 4 --sweeps 1
done
```

The masks and exact results are in [mixed-grid-receipt.json](mixed-grid-receipt.json).

| Arm | Official word E2 (Ha) | Emitted ANGLE T/pass | Coarse adjacent pairs |
|---|---:|---:|---:|
| Unconstrained control | 2.643388 | 3,058 | 0 |
| Sensitivity | 2.558382 | 2,968 | 7 |
| Random | 3.169811 | 2,978 | 3 |
| Paired | 2.727829 | 2,928 | 11 |

All four retained every physical orbital somewhere in the fit, with the
same fitted width (122 ANGLE qubits) and the same λ=52 allowance (1,140
T/pass). The primary sensitivity arm reduced both exact E2 (3.22%) and
lookup T (2.94%) versus its same-initialization-protocol control. Matching
more batch endpoints bought another 40 T at higher E2, a tradeoff rather
than a dominating point. Nothing passes the 0.020 Ha chemistry or 1,140 T
resource threshold. The experiment is an early optimization ablation,
not an assertion that the advantage persists after longer training or
that these grids cannot pass in another fit.
