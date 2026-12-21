# Compact FeMoCo fit: exact integer words and geometry controls

Research only. These paths do not provide a qualified submission, angle
circuit, or score. They use the checked organizer FeMoCo76o113e FCIDUMP and
fixed symmetry shift, and only the checked-in submission 14 angle tree for
their coordinate chart. No entrant data or competition code changes.

## Pipeline

1. **quantized_pursuit.py**: pack the symmetric orbital pairs with weight
   sqrt(2) off the diagonal so the packed Gram Frobenius norm is exactly the
   full four-index Frobenius norm. Build the target Gram using the organizer's
   fixed shift. Propose group orbitals from dominant residual eigenmodes,
   orbital density, diagonal atoms and a mixed spectral bank. Round every
   candidate to the real bit precision before evaluation.
2. **Exact local coefficient fit:** for a proposed projector dictionary F
   and remaining target M, write F = L Sigma V. Diagonalize V M V^T, retain
   at most C positive eigenpairs, and lift the resulting PSD Gram back to
   coefficient coordinates. This is the best Gram for the numerical F row
   span and allowed rank in that block, not a global joint optimum. Two
   Gauss-Seidel passes re-optimize the frozen non-target block residual.
3. **Continuous control:** the existing round2 recipe's L-BFGS starts from
   those exact decoded orbitals and coefficients, with 440 active target
   eigenpairs and 350 iterations. Its logged E2 is the *full* Gram error.
   These controls are not realizable word tables until rounded.
4. **compact_integer.py:** round the continuous control to the same chart,
   compute the group residual gradient through native Givens rotations,
   propose small *integer* word changes, and refit the group's PSD Gram.
   Compare actual residuals and retain unchanged words as a fallback. Rank
   deficient groups retain legal zero channels. Every accepted sweep is
   cross-checked against a fresh full residual.
5. **check_compact_words.py:** independent parity check with the unchanged
   official evaluate_words path. This uses zero native identity offsets and
   the corresponding rounded H1 rows, solely to satisfy the evaluator's
   input schema. The reported E2 is independent of those offsets; the other
   metrics are diagnostics only. No linker path or circuit is executed.

## Measured result (Hartree; lower is better)

| Frozen shape and bits | Greedy build / replacements 1 and 2 | Continuously optimized E2 | Rounded continuous init | Exact-word E2 after eight sweeps |
| --- | ---: | ---: | ---: | ---: |
| R16/B20/C20, 8 bits | 4.729035 / 3.330690 / 2.903836 | 1.323416 | 1.351392 | 1.343409 |
| R16/B20/C20, 8 bits, linked diagonal/cross | 4.763250 / 3.279700 / 2.820695 | 1.272161 | 1.302499 | 1.293683 |
| R27/B15/C12, 7 bits | 5.203799 / 3.598730 / 3.153211 | 1.424157 | 1.510351 | 1.487846 |

The fixed-shift E2 gate is **0.020 Ha**. The first R16 exact-word refinement
closes 0.007983 Ha of residual from its rounded control, while the
continuous control is still more than 66 times the gate. A finer word
refinement alone does not address the demonstrated limitation. These local
runs and fixed-dictionary lower bounds do not prove a global impossibility
for either tuple. A separately generated three-step joint Gauss–Newton
R16 checkpoint, inherited already as native b8 words, went 1.303947 →
**1.295481 Ha** after the same eight exact-word sweeps, again rejected by the
unchanged official word evaluator. The measured circuit envelopes live in the independent
budget lane and are not claims of cost obtained by this fit.

## Where the error remains

In the refined R16 joint checkpoint, off-site diagonal/diagonal `(ii|jj)`
accounts for 47.86% of squared E2 and diagonal/off-diagonal `(ii|jk)` with
three distinct indices accounts for 34.52%, for 82.38% combined. In R27
these terms contribute 45.10% and 34.50%, respectively. The
`orbital_pair_residual.py` partition checks that every packed entry appears
exactly once and that the class energies sum to the full Frobenius norm.
This motivates fitting diagonal and cross response together, not deleting
the cross response to force pure diagonal channels.

One matched pilot motivated by that diagnosis adds candidate proposals
from the positive diagonal eigenspace and linked cross response:
`quantized_pursuit.py --diagcross`. For the same R16 tuple, seed and
iteration count, E2 was 4.763250 → 3.279700 → 2.820695 Ha versus the
original 4.729035 → 3.330690 → 2.903836 Ha. Six groups selected linked
proposals across the build and two sweeps. The 2.86% final relative
improvement is diagnostic and remains over 141 times the chemistry gate.
After the identical 350 L-BFGS iterations this seed reached 1.272161 Ha
versus the ordinary seed's 1.323416 Ha, a 3.87% relative difference under
the matching continuous protocol. At actual b8 precision the matched
post-polish comparison was **1.293683 vs 1.343409 Ha**, a 3.70% lower
residual for the linked initializer. This is still 64.68 times the gate;
it is not a score or acceptance.

## Reproduce

From the repository root, copy these research scripts to an isolated work
folder or set the paths explicitly. Add the official organizer reference
package (with its checked FCIDUMP and fixed shift files) and installed
kickmix to Python's import path. The source archive is the repository's
submission 14 factorization, SHA-256
14d5cc25eb3bf82a9ccb87c811db28d127bef6d28697dd190dc1e875de3bfe69.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/Co_Kaggle/g10/competition_material/google-verifiable-quantum-circuit-compilation:$PYTHONPATH"
BASE="$PWD/Co_Kaggle/g10/submissions/segements"
S14="$BASE/submission_14/dfthcsos/submission.npz"
RECIPE="$BASE/submission_16/dfthcsos/research/round2/recipe"
FIT="/path/to/this/folder"
RUN="/path/to/empty/output"
mkdir -p "$RUN"
python "$FIT/quantized_pursuit.py" --test
python "$FIT/compact_integer.py" --test
for spec in "16 20 20 8" "27 15 12 7"; do
  read -r R B C bits <<< "$spec"
  p="$RUN/r$R-b$B-c$C-bits$bits"
  python "$FIT/quantized_pursuit.py" --source "$S14" --out "$p.greedy" \
    --R "$R" --B "$B" --C "$C" --bits "$bits" --sweeps 2
  python -c 'import numpy as np,sys; p=np.load(sys.argv[1]); np.savez_compressed(sys.argv[2],U=p["u"],W=p["w"])' \
    "$p.greedy/diagnostic_seed.npz" "$p.init.npz"
  python "$RECIPE/packed_fit.py" --init "$p.init.npz" --shape "$R" "$B" "$C" \
    --rank 440 --steps 350 --out "$p.continuous.json"
  python "$FIT/compact_integer.py" --source "$S14" --seed "$p.continuous.npz" \
    --out "$p.integer" --bits "$bits" --sweeps 8
  python "$FIT/check_compact_words.py" --out "$p.official.json" \
    "$p.greedy/diagnostic_seed.npz" "$p.integer/diagnostic_seed.npz"
done
```

Repeat the R16 row of the loop with a separate run folder and add
`--diagcross` to the `quantized_pursuit.py` line for the linked test. The
remaining commands and bit precision stay identical.

The same integer refinement accepts another lane's compatible exact native
word NPZ directly (u, w, words, tree_edges, bits). This is how the joint
Gauss-Newton checkpoint is chained. Use the independent geometry lane's
3-step joint R16 checkpoint, not a continuum tensor guess or external entry.

The local guard uses finite-difference and zero-channel fixtures to verify
the Givens derivative and residual. Greedy script self-test also checks the
PSD span optimum, word encoding, and full residual reconstruction.

