# Does the early unequal-precision advantage persist?

This is a fixed-FeMoCo continuation of the Round 8 uniform and sensitivity
arms, not a scored submission. Both use R24/B25/C18, 75 rotation coordinates,
a declared b6 word layout, J7/L6 exact DFS, and the same 76 physical orbitals.
The sensitivity arm retains the original 18 coarse columns and stride 4.
Both use the exact same number of proposals/sweeps within each row of the
comparison. The two initializers came from equal early pursuit budgets but
choose different directions; this is a comparison of complete strategies,
not an isolated causal estimate for removing two bits.

1. **Eight exact native sweeps** start from exact Round 8 words and extend
   block-coordinate Gauss–Seidel updates with discrete derivatives scaled by
   native column strides. All accepted words of the sensitivity arm remain
   multiples of 4 in the locked columns.
2. **350 unrestricted proposal steps + four native sweeps** use the same
   rank-440 projected pair objective and optimizer as Round 6 for the
   smooth proposal search, then round the proposal to the required mixed
   grid (directly, not by sequential b6 then b4 rounding). The smooth
   proposal itself is *not* on the required lattice. The subsequent
   accepted exact-word fits are on the required lattice.
3. **180 coarse-frozen chart steps + four native sweeps** use that same
   objective in the original angular coordinates. In the sensitivity
   arm, the exact 18 coarse coordinates of each initial word vector are
   preserved throughout the smooth solver. The other coordinates can
   move continuously in this proposal phase and are rounded to b6 before
   native polishing. The native optimizer can relocate coarse coordinates
   only by integer native steps. This tests a different optimization path,
   rather than claiming a smooth relaxation is equivalent to discrete fitting.

The native optimizer checks per sweep that the residual matches direct
reconstruction and does not increase. The smooth chart gradient and
coarse-column immutability pass a synthetic finite-difference test. At
the end of each arm the unchanged official E2 word evaluation agrees with
the packed residual. The actual word table used by the emitter also has
the coarse constraints; the exact T count is independently matched
against circuit operation statistics for all J7 batches. This is
word-only chemistry and an exact static lookup count, not a submission
score or a randomized verifier replay.

## Reproduction

Reproduce the two Round 8 early_mixed_grid.py arms in one directory named
R8, with outputs matched-control and matched-sensitivity.
Point P to submission 16's DFTHC-SOS directory, S14 to the original
official S14 archive, and V to the official competition verifier parent,
with the official FCIDUMP hydrated and the verifier dependencies installed.

```bash
R2="$P/research/round2"; R3="$P/research/round3"; R4="$P/research/round4"
R5="$P/research/round5"; R9="$P/research/round9"
export PYTHONPATH="$R2/recipe:$R3/fit:$R3/budget:$R4/precision:$R4/budget:$R5/budget:$P/research:$P:$V"
python "$R9/mixed/frozen_chart.py" --test
bash "$R9/mixed/run_continuations.sh" "$S14" "$R8" "$OUT"
python "$R9/mixed/make_receipt.py" "$OUT"
```

All parameters, starting/archive hashes, accepted sweep histories,
word-check metrics and per-batch emitted Toffoli counts are in
[mixed-continuation.json](mixed-continuation.json).

## Results

| Continuation | Uniform E2 (Ha) | Mixed E2 (Ha) | Mixed E2 delta | Uniform T/pass | Mixed T/pass |
|---|---:|---:|---:|---:|---:|
| Round 8 initial | 2.643388 | 2.558382 | −3.22% | 3,058 | 2,968 |
| native8 | 1.815682 | 1.976258 | +8.84% | 3,058 | 2,968 |
| proposal350-native4 | 0.873206 | 0.926231 | +6.07% | 3,058 | 2,968 |
| chart180-native4 | 1.206243 | 1.284094 | +6.45% | 3,058 | 2,968 |

The 90-Toffoli saving (2.94%) persisted in all three continuations, but
the original E2 improvement reversed in every one. The two smooth solvers
also ended with higher E2 in the mixed arm before their respective
projection steps. Keep the 18-column mask as a lookup/chemistry trade-off,
not a dominating initialization. This experiment does not bound other
masks, objectives, templates, or initializations.

None of these arms is near the joint decision thresholds: the best
continuation gives 0.873206 Ha against the 0.020 Ha E2 gate, and every
mixed lookup is 2,968 T/pass against the 1,140 T/pass allowance under
the explicit λ=52 scenario (1,459 at the physical λ floor). The
diagnostic one-body parameters are not submitted or scored.
