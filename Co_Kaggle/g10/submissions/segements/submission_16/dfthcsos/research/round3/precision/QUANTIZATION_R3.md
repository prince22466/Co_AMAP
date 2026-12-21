# Round 3: FeMoCo angle precision and circuit-aware binning

All recipes operate on original fits derived from the official S14 archive and
the shipped FeMoCo integrals. The scorer, target tensor, and acceptance
thresholds are unmodified. Diagnostics below are not submission entries.

## Outcome

* **Uniform 10-bit, R65/B60/C28:** closest completed fixed-offset word trial
  had `error_1=0.011910492405403`, `error_2=0.0211878279748271` Ha
  (20 mHa limit); the independent gauge-seeded trial reached
  `error_2=0.02207000889459154` Ha. Neither is scored. The input's
  already-decoded fine words, not the stale continuous U field, were the
  warm start for both arms. Unrefined rounding produced about 51.4 mHa.
* **Mixed low-bit output, 11-bit words, R65/B60/C25:** the 20-lane
  staged archive passes both empirical word gates: `error_1=0.006191102222435`,
  `error_2=0.019735263222082` Ha, raw `Lambda=296.429989727200`,
  `E_gap=4.009363029112` Ha, `lambda_eff=48.589256952185`. Its exact
  projected lower-bit functions do not reduce the public 11-bit precision.
  The candidate SHA256 is
  `9e4ef2b28c55f4317127210cf3b890e7d03107128f793cca69e537dbbb6a69c6`.
  Independent circuit compilation and verification track the score;
  do not infer a 30× result from small ANGLE savings.
* **C28 ablation:** six low bits could be completely zeroed across all
  addresses with `error_2=0.019510717398146` Ha. Without a closing
  gauge step, incidental loss of top-bit equalities can increase ANGLE
  count even when the new low-bit outputs are constant. The exact
  re-gauge restores the lossless high-bit opportunity.

## Method and cost interface

The unchanged `ANGLE_k` circuit addresses row `a` and loads
`word[k,j,a] XOR word[k−1,j,a]`. With J=3, choose source columns
`i,j=i+3`; require their decoded integer words' XOR low bit to be
`h(a >> 6)`. This has no term depending jointly on the high/six-low
address partition, so the existing ANF compiler implements that component
with CNOTs rather than mixed GF(2) products. We need not zero either
original word. For each block, screen targets 0 and 1 using the total
local two-body residual cost. Only rows with differing parity need a move;
choose the cheaper of ±1 in either column. For the incomplete final block
and out-of-range padded addresses the target is exactly zero.

Screening uses the exact low-rank Gram derivative and diagonal
Gauss–Newton curvature; it only ranks options. Each accepted set is
rechecked against the unreduced official tensor and gates. The one-body
spectral angles are reconstructed from the new physical two-body terms
and satisfy the same parity constraint. After every trial, the lossless
projector sign gauge is applied, keeping the top two bits identical.
Angular negation preserves parity. If gauge canonicalization zeroed a
physically dead angle, its low bit alone may be restored: the parent
has zero amplitude, the child has not been reached yet, and either rotation
leaves both at zero. The implementation verifies the desired XOR truth
tables, final padding, top gauge, and official numerical word gates again.
A mismatch on live rotations fails closed.

Uniform precision trials used exact accepted low-rank lattice updates:
with one feature change `x → x+b` for a row of coefficient vector `w`,
the Gram update is `a b^T + b a^T + ||w||² b b^T` for
`a = Σ_c w_c X_c`. Batched changes include same-group cross terms.
Alternating coefficient refits optimize full Gram residual in whitened
coordinates, freezing the native offset contraction along each group's
native `W` axis for the two fixed-offset arms.

## Reproduction

Use an installed Python with NumPy, SciPy and the competition's Kickmix,
and a verified official FCIDUMP at the path expected by `verify.py`.
Use the branch's original `research/angle_screen.py`,
`research/compact_refine.py`, and `research/angle_gauge.py` alongside
the round-3 scripts `separable_batches.py`, `alternate_quant.py` and
the diagnostic `parity_batches.py`.

```bash
P=Co_Kaggle/g10/submissions/segements/submission_16/dfthcsos
V=Co_Kaggle/g10/competition_material/google-verifiable-quantum-circuit-compilation
Q=/path/to/round3/files
export PYTHONPATH="$P/research:$P:$V${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1

# Native C25 chemistry/gauge seed built by the independent coefficient arm.
python -u "$Q/separable_batches.py" /path/to/c25-gauge.npz /new/c25-parity   --bits 11 --batch 3 --attempts 36 --max-pairs 20 --polish 8

# Limited uniform word diagnostic; diagnostics are never passed to compiler.
python -u "$Q/alternate_quant.py" /path/to/huff11.npz /new/huff-to10   --source-bits 11 --bits 10 --cycles 100 --refit-steps 22 --alternations 3
python -u "$Q/alternate_quant.py" /path/to/seed11.npz /new/gauge-to10   --source-bits 11 --bits 10 --cycles 80 --refit-steps 28 --alternations 3   --coefficient-first
```

The exact branch-derived C25 source SHA256 is recorded in the JSONL
`source` record. The selected `save` record gives every enforced high
address pattern, gauge alignment error, exact competition metrics, word
archive digest and explicit `verified_circuit=false` before independent
replay. Rebuild ANGLE with the same J=3 and width=11 before invoking the
unchanged official verifier and compare with S14 score
3,355,599,588.3155375. A 30× objective requires a score no more than
111,853,319.61052; the high-repeat full-size shape cannot attain it by
lookup improvements alone.
