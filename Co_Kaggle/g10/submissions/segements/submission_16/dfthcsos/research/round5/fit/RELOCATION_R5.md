# Round 5: Does early orbital relocation help the wider R24 fit?

**Scope:** Fixed organizer FeMoCo76o113e molecule, original symmetry shift,
published integrals, and untouched word evaluator. All rows use
R24/B25/C18. These are two-body diagnostics only, not complete one-body,
circuit, or score verification. The competition's E2 limit is 0.020 Ha.

Round 4 found that moving rows before a matched long fit helped the R16
shape at 8 bits, and that moderately wider groups gave better continuous
fits. We test transfer of that method to R24 directly at native 6-bit
precision, with native 8-bit as a higher-precision comparison. A sign
flip in the measured effect is possible: distinct native lattice steps
alter the start, so this is not a pure one-factor precision comparison.

Each precision starts with the same seed across arms. The initializer
does one linked-diagonal/cross greedy pass then one replacement pass
(seed 839). Three treatments repeat the same group order for four sweeps:

* **Fixed:** optimize only coefficients in the existing dictionary.
* **Legacy lattice:** the established exact-word Gauss–Seidel arm,
  with the same coefficient refit over each proposed native move.
* **Cross-only:** use the component of the molecular residual that
  links the present group span to its omitted span. Extract at most
  28 quantized candidate orbital replacements per group, accept at
  most two strictly improving replacements, and refit the group
  coefficients. No separate external eigensolver is used.

The cross-only and legacy treatments then each receive 350 iterations
of projected rank-440 L-BFGS, are rounded back to their original grid,
and get four further identical native lattice sweeps. This matches
group sweeps and continuous iterations, not wall time. A separate 6-bit
legacy continuation uses eight total sweeps to test how much of the
immediate lead extra legacy iterations can remove.

## Measured E2 (Hartree)

| R24/B25/C18 treatment | 6-bit | 8-bit |
|---|---:|---:|
| Native greedy initializer | 2.643387774 | 2.548800305 |
| Fixed dictionary, 4 sweeps | 2.020968526 | 1.956506877 |
| Legacy lattice, 4 sweeps | 1.901354354 | **1.692807584** |
| Cross-only relocation, 4 sweeps | **1.824598832** | 1.753990763 |
| Legacy lattice → 350 continuous iterations | 0.472580699 | 0.473491606 |
| Cross-only → 350 continuous iterations | **0.468221279** | **0.466234267** |
| Legacy lattice → 350 continuous → 4 native sweeps | 0.856289964 | 0.508834274 |
| Cross-only → 350 continuous → 4 native sweeps | **0.845656881** | **0.501240962** |

At equal initial sweeps, cross-only lowers E2 by 4.04% at b6 and raises
it by 3.61% at b8. It changes 150 b6 and 157 b8 distinct orbital rows.
The b6 legacy eight-sweep control reaches **1.815681942 Ha**; the
immediate cross-only lead does not establish a compute-matched win.
After identical 350+4 continuation, cross-only is modestly better at
both precisions (1.24% at b6, 1.49% at b8). The re-encoded b6/b8
best cases remain **42.3×/25.1×** above the 0.020 Ha E2 gate.
Even continuous fitting at this geometry misses by >23×.

One seed per arm means these are paired deterministic observations, not
evidence of general superiority. At b6, rounding the cross-only continuous
fit raises E2 from 0.46822 to 0.99111 Ha before adjusting coefficients,
and subsequent native polish only recovers 0.14545 Ha. At b8 the loss
from rounding is smaller (0.46623 → 0.52415 Ha before refit). The scale
of these gaps argues for new group/subspace design and precision-aware
training, not extra late refinement of this geometry as a 30× route.

## Reproduce

Use the original S14 factorization (SHA-256
`14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69`)
and verified official FCIDUMP. Set `ROOT` to the S16 `dfthcsos`
directory, `V` to the official package parent, `S14` to the unchanged
original archive, and `OUT` to a new output directory. NumPy, SciPy,
and Kickmix pinned as in the main research README.

```bash
R2="$ROOT/research/round2/recipe"
R3="$ROOT/research/round3/fit"
R4="$ROOT/research/round4"
R5="$ROOT/research/round5/fit"
export PYTHONPATH="$V:$R3:$R4/budget:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for BITS in 6 8; do
  bash "$R5/run_matched.sh" "$S14" "$R3" "$R4/fit/relocate_words.py" \
      "$R2/packed_fit.py" "$OUT/b$BITS" "$BITS"
done
python "$R5/summarize.py" --out "$OUT/matched-receipt.json" "$OUT/b6" "$OUT/b8"
python "$R5/rounding_trace.py" --source "$S14" --out "$OUT/rounding.json" "$OUT/b6" "$OUT/b8"
python "$R3/compact_integer.py" --source "$S14" --seed "$OUT/b6/lattice/diagnostic_seed.npz" \
    --out "$OUT/b6/lattice-then-lattice" --bits 6 --sweeps 4
python "$R3/check_compact_words.py" --out "$OUT/b6/lattice-extension-official.json" \
    "$OUT/b6/lattice-then-lattice/diagnostic_seed.npz"
```

The phase tables and rejected output archives are not published. See the
receipt for every digest. A true chemistry candidate would have to
include an independently acceptable H1 and offset fit, and the official
bounds and exact circuit verification beyond these E2 probes.
