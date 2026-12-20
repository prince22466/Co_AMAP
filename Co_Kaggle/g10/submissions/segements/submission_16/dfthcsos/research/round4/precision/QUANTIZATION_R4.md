# Round 4: uniform b10 molecular word refinement

Scope: fixed official FeMoCo data, original coefficient lineage only,
unmodified scorer. The b10 branch is a secondary score improvement,
not a feasible 30× route at this shape.

## Same-start comparisons

All R65/B60/C28 b10 comparisons begin with
`b10-allaxes/b10-alt-2-diagnostic.npz` (R3 stable archive, SHA256
`1c5f52fa149e007f4835fded6e887a53b4ef02f514ccd4cf1b96ae4ed6f2a3e1`).
Its official word measurement is 12.029415 mHa one-body and
20.048308 mHa two-body, so it was rejected.

| Arm | E1, mHa | E2, mHa | Lambda effective | Word gate |
| --- | ---: | ---: | ---: | --- |
| Frozen input | 12.029415 | 20.048308 | 49.411847 | Reject |
| 64 exact word moves, 18-iteration physical coefficient refit | 11.808168 | 19.786041 | 49.405882 | Pass |
| Same-start exact gap-aware trust, fixed coefficients | 12.418200 | 19.978834 | 49.405060 | Pass |
| Exact gap-aware trust from margin of row 2 | 11.612848 | 19.979107 | 49.179616 | Pass |

The chemistry-first result has SHA256
`590e01bf4e97033438c63b45a0a20907faf0989190c164a60b4cccd89c4947a2`.
The original C28 gap-margin result has SHA256
`5d8ab431f0447e34215ba17ae330a5fd5885949f506fb033cdef62a3f81635d0`.
It lowered the effective normalization by 0.4580% against its matched
chemistry-first control using the spare chemistry margin. These are word
results and must not be presented as complete circuit scores.

## Mechanism

`alternate_expanded.py` alternates integer one-tick moves on the already
decoded Givens words with exact two-body residual refits in original
physical coefficient space. Moves use the exact finite residual changes,
including correlations of changes to projectors in one group. The
one-body operator and its spectral vectors are recomputed from actual
updated coefficients and two-body vectors on every exported candidate.

`gap_aware_lattice.py` holds coefficients fixed, updates the actual
one-body Hamiltonian after each discrete accepted move, and performs a
fresh symmetric eigendecomposition for each ranked trial batch. It
derives the direction from the official equations with
`E_gap = E_upper - E_SOS`, hence with
`dE_gap = Tr((sign(H1)-I)dH1)`. This sign is checked by finite
differences. Before accepting effectiveness improvements, the search
requires the proposed two-body norm to remain at or below 19.98 mHa,
raw normalization above 49, and gap above 3.9152 Ha. Gauge restoration
preserves the physical projectors; the final unchanged official word
evaluator confirmed both Hamiltonian terms and all hard gates. The
gap-margin arm reconciled incremental one-/two-body arrays with direct
reconstruction to 6.6e−15 and 7.0e−16 maximum absolute difference.

## Cross-arm notes

* C28 + J5/L6 separable angle fit accepted eight low-bit lane targets
  (`e2=0.0199996265711740` Ha, effective normalization 49.40412347946343).
  Its SHA256 is
  `032659d6cb030e89f1fc0c37c07734fb0281fd3068dfbf7bfb500ecf0a098fe2`.
  The exact word margin is only 0.00037343 mHa, so the robust six-lane
  choice (`e2=0.0199208641237543`) is an available ablation. Eight lanes'
  projected DFS score is 1,836,570,031.1904 if exact ANGLE compilation
  saves 512 counted Toffolis; prefer the independent official replay
  if claiming a score. A validated R65/B60/C27 DFS comparator scores
  1,840,695,201.6529768 locally.
* The bounded C26 arm (96 exact angle steps and one 22-iteration all-axis
  refit) lowered e2 from 20.3150580684 to 20.0396244486 mHa, which misses
  by 0.0396244486 mHa. This diagnostic is not scored. Input SHA256
  `acacc7225711e3c946858838980ceb170e73381cc01b509abdac1e044ab960e6`;
  final diagnostic SHA256
  `9318b08713bc4e96ac266b51638d15f7a0b3c2f2d7922a302aefdc05c3d93156`.
* All exact word measurements are FeMoCo data only. Neither precision
  change nor marginal circuit packing changes the fact that native dense
  resource floors rule out 30× at these factorization shapes.

## Reproduction

The official FCIDUMP, Kickmix dependency, pinned round-three original
sources and frozen matched seed are prerequisites. Run from repository
root with `P`, `V` and `R3` set to the paths indicated below; `R4` is
this experiment's script/output directory. Make all output directories
new (scripts will not overwrite a frozen candidate).

```bash
P=Co_Kaggle/g10/submissions/segements/submission_16/dfthcsos
V=Co_Kaggle/g10/competition_material/google-verifiable-quantum-circuit-compilation
R3=/path/to/round3/quantization
R4=/path/to/round4/quantization
export PYTHONPATH="$R3:$P/research:$P:$V${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# Optional full upstream reconstruction from the S14 factorization:
# S14/submission.npz sha256 14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69
g++ -O3 -std=c++20 "$P/rotate_offsets.cpp" -o "$R4/rotate_offsets"
python "$P/compact_channels.py" "$S14/submission.npz" "$R4/c28.npz" --channels 28 --brot 12
python "$P/rotate_offsets.py" "$R4/c28.npz" "$R4/c28-rotated.npz" \
  --executable "$R4/rotate_offsets" --sweeps 12
# Rotation output independently byte-matched the retained seed archive
# whose original scratch name was c28-gauge.npz; no angle gauge implied.
python "$P/research/compact_refine.py" "$R4/c28-rotated.npz" "$R4/huff11.npz" \
  --tree huff_weighted --bits 11 --cycles 100
python "$R3/alternate_quant.py" "$R4/huff11.npz" "$R4/huff11-to10" \
  --source-bits 11 --bits 10 --cycles 100 --refit-steps 22 --alternations 3
python "$R3/alternate_expanded.py" "$R4/huff11-to10/b10-alt-3-diagnostic.npz" \
  "$R4/b10-allaxes" --source-bits 10 --bits 10 --cycles 100 --refit-steps 36 \
  --alternations 2 --coefficient-first
BASE="$R4/b10-allaxes/b10-alt-2-diagnostic.npz" # or existing frozen R3 copy
python "$R3/alternate_expanded.py" "$BASE" "$R4/continue-b10" \
  --source-bits 10 --bits 10 --cycles 64 --refit-steps 18 --alternations 1
python "$R4/gap_aware_lattice.py" "$BASE" "$R4/gap-b10-PASS.npz" \
  --bits 10 --steps 84 --alpha 0.000008
PASS="$R4/continue-b10/b10-alt-1-PASS.npz"
python "$R4/gap_aware_lattice.py" "$PASS" "$R4/gap-margin-b10-PASS.npz" \
  --bits 10 --steps 60 --alpha 0.00008
python "$R3/separable_batches.py" "$PASS" "$R4/b10-j5-parity" \
  --bits 10 --batch 5 --low-address-bits 6 --attempts 18 --max-pairs 10 --polish 8
python "$R3/alternate_expanded.py" /path/to/diagnostic_reject-c26.npz \
  "$R4/b10-c26-polish" --source-bits 10 --bits 10 --cycles 96 --refit-steps 22 --alternations 1
python "$R4/test_gap_aware_lattice.py" -v
```

The gap derivative mini-suite passed both tests. Choose a frozen word
artifact by static compiler counts and then replay the full unchanged
competition verifier once for the strongest model only.
