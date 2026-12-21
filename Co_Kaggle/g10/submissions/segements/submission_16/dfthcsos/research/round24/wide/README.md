# R24: Distill the verified FeMoCo fit in wider b7 groups

The fixed reference, one-segment rule, and verifier remain unchanged. The objective here is to find more ambitious **geometry and cost combinations**, not to edit or approximate the verifier. Round 24 starts from the fully verified **1.851791184745198×** result; the next round target is **4.851791184745198×**, or **691,620,776.85** whole-segment cost. A separate ultimate gate remains 30×. No arm here meets the chemistry gate or receives a new official score.

## Aggressive width/compression diagnostic

Decode the fully verified R19 b10 orbitals exactly, including their original tree and native physical factor coefficients. Merge 32 disjoint group pairs into 33 groups. Group the pairs by maximum normalized overlap of their positive packed-pair covariance blocks, or use a seeded random permutation as matched control. Select rank-one orbital projectors from each union by the exact increase of the projected teacher Gram Frobenius mass, rather than deleting rows according to isolated coefficient size. The innovation arm also diagonalizes the teacher channels missed by the provisional rank-one dictionary and adds those new eigen-orbital rows before repeating the selection; this arm includes a 0.35× projection of the true teacher residual in its selection objective. The treatments are not a causal isolation of these two changes.

After encoding onto the teacher's native tree, solve exactly three alternating per-group PSD coefficient sweeps. The **wide** treatment uses the positive rank-28 projections of the original blocks as a warm start before the three sweeps. The pooled-span relaxation allows **any symmetric matrix** supported on all candidate packed rows at once, ignoring block restrictions, rank restrictions, and positivity. Its residual is therefore a lower bound for all fixed-geometry refits. A failed bound for this chart does not rule out new geometry.

| Design | E2 continuous, Ha | Exact word E2, Ha | Relaxed word geometry floor, Ha | Exact T/pass / peak ANGLE Q | Whole cost at hypothetical λ=52 |
|--|--:|--:|--:|--:|--:|
| R33/B28/C20 b8 random teacher union | 3.921406 | 3.926405 | 0.748368 | — | — |
| R33/B28/C20 b8 similarity only | 3.666563 | 3.670623 | 0.865380 | — | — |
| R33/B28/C20 b8 residual innovation | 3.625746 | 3.631900 | 0.787941 | 5,387 / 120 | 506.763M |
| **R33/B59/C28 b7 warm similarity union** | **0.760741** | **0.803496** | **0.222766** | **8,895 / 120** | **503.603M** |

The wider design has 2.1× as many rows and 65% more measured forward Toffolis than the b8 tabulation, yet **costs slightly less overall** in the same normalization scenario: scored Q drops from 632 to 391 due to the actual inner QROAM footprint change (temporary qubits 509→271). Either plan fits 4.85× on the resource side at hypothetical λ=52; the wider plan has 4,623 forward Toffolis of resource headroom. It is not a speedup claim. In both designs the rejection precedes word rounding and extends to **all possible coefficient refits on the exact frozen chart** (even the continuous wider dictionary has 0.173 Ha relaxed floor). It would be unproductive to add only coefficient sweeps. Redesign or joint orbitals/coefficients is necessary.

## Reproduce

Use the fixed reference and installed tools from [Round 16](../../round16/general/README.md). Add [Round 18 lowrank](../../round18/lowrank/README.md) to the same PYTHONPATH. Verify the input archive matches the [fully verified R19 chemistry](../../round19/full/NINETEENTH_PLANE.md): SHA-256 `8669488ef36f7fcc330e31409faec68005f97cade11333b02ad83d8ae5274415`. The archive is used solely as teacher, not as altered competition data. Outputs keep byte-pinned replay provenance in their receipts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m unittest -v test_teacher_union
python teacher_union.py "$S14" "$R19" "$OUT/medium" --cost-only-best
python teacher_union.py "$S14" "$R19" "$OUT/wide" --width 59 --channels 28 \
    --bits 7 --arms affinity --warm --cost-only-best
python emit_check.py "$OUT/medium/innovation.npz" "$OUT/medium/receipt.json" innovation "$OUT/medium-lookup"
python emit_check.py "$OUT/wide/affinity.npz" "$OUT/wide/receipt.json" affinity "$OUT/wide-lookup"
```

## Geometry step rather than another coefficient sweep

Starting from the wide diagnostic, try one full ordered sweep of joint normalized orbital directions and coefficients (15 L-BFGS iterations per group, exact local PSD acceptance). The continuous objective drops to **0.379830 Ha**. Re-encode this physical geometry in the same b7 words, then compare three matched PSD coefficient sweeps against the unchanged chart, using the same baseline coefficients, same rank cap, and same sweep order. Exact word E2 becomes **0.436154 Ha vs 0.777614 Ha** in the frozen comparison (43.91% lower). The final pooled-span relaxation floor **0.168208 Ha** still rejects further fixed-word-only optimization. Materially improved medium-shape geometry, not an accepted candidate.

Exact lookup after the nonlinear update improves from 8,895 to **8,868 J5 T/pass**, scored Q391, peak ANGLE Q120. The selected circuits pass **245,760 dirty addresses/XOR/padding and undo applications**. The unchanged fitted chart before the nonlinear sweep also passes 245,760 calls, and the medium b8 innovation passes 122,880 calls. A 502.505M resource scenario at hypothetical λ=52 is not calibrated to the actual optimized native offset normalization. For the actual measured circuit T×Q, effective λ must be **≤71.56994**, even if chemistry ultimately passes. See the separate one-body/normalization analysis for measured values, not the λ=52 scenario.

Blind widening of R33 to B72/C32 took the 12th address bit and produced 0.545384 Ha (continuous 0.490298, word span floor 0.117275), but the best tested exact static T/pass jumped to **17,022**. Cost exceeds **824.141M** in the optimistic λ=46.786 scenario. This exact tested layout cannot carry the milestone. This is not a bound for untested compilers/whole shape. Keep addresses at 11 bits when widening unless exact repricing justifies the transition.

```bash
python union_retract.py "$S14" "$OUT/wide/affinity.npz" "$OUT/nonlinear" --steps 15
python emit_check.py "$OUT/nonlinear/nonlinear.npz" "$OUT/nonlinear/receipt.json" nonlinear "$OUT/nonlinear-lookup"
python teacher_union.py "$S14" "$R19" "$OUT/wider" --width 72 --channels 32 \
    --bits 7 --arms affinity --warm --cost-only-best
```

## Escape the 12-bit address jump with balanced triplets

If using B72 at b7, reduce R to 27 by allocating 16 pair unions and 11 triplets, choosing leftover assignments with capacity-constrained maximum normalized teacher overlap. The table then has 2,020 addresses instead of 2,452. At 11 address bits, the best tested exact **static** J5 bill returns to **8,891 T/pass** (scored Q409) instead of R33/B72's 17,022. E2 increases to **0.640583 Ha** (continuous 0.589136, fixed word span floor 0.173202). This is a more useful architecture control than just increasing width while crossing the address cliff, but remains worse than the nonlinear B59 chart. No lookup is emitted for either failed B72 arm.

```bash
python teacher_union.py "$S14" "$R19" "$OUT/triplets" --groups 27 --width 72 --channels 32 \
    --bits 7 --arms affinity --warm --cost-only-best
```

## Success on measured cost only: physical channel rotations

Use the fitted native offset and actual fitted 76 one-body words from the separate one-body gap-fit result on the nonlinear B59 geometry. For each group, rotate a pair of coefficient columns and its native offset by the **same exact orthogonal angle**. This changes neither the reconstructed molecular Gram nor the one-body contraction, and preserves the offset norm and spectral gap. It can reduce the sum of squared LCU column one-norms, even though a fixed orientation's native shift-only optimization cannot. For each plane, evaluate all sign-change boundaries and the analytic interior minima of its piecewise quadratic cost in `cos θ,sin θ`. Three cyclic randomized seeded sweeps; exact local decreases only.

The unchanged word evaluator gives **λeff 76.965623→69.983279**, raw Λ 422.990810→350.335923, unchanged gap 7.061107 Ha. The reconstructed Gram, one-body contraction and both chemistry errors stay fixed within numerical roundoff (Gram drift 1.095e−14 Ha, one-body matrix drift 6.137e−14 Ha). Recompile with the newly fitted one-body words: **8,865 forward Toffolis, scored Q391, peak ANGLE Q120**, all **245,760 dirty/padding/XOR/undo checks** pass. Independently using the unchanged official resource API on the emitted layouts reproduces **total T24,709** including both passes and mandatory state-prep/Givens. Measured λeff times that exact T×Q now gives **676,123,785.00 (4.963×)**, below the 691,620,776.85 round cost gate; before rotating, the same word table would cost **743,581,740.43**. Neither product is scored: **E1 0.114806 Ha and E2 0.436154 Ha both fail the 0.020 Ha gates.** The next task is to change chemistry without giving back the narrow real margin; no official milestone has moved.

```bash
# SHIFT is the fitted gap/one-body archive from the paired R24 physical audit.
python lcu_rotate.py "$OUT/nonlinear/nonlinear.npz" "$SHIFT" \
    "$OUT/nonlinear/receipt.json" nonlinear "$OUT/rotated" --reprice
python emit_check.py "$OUT/rotated/chart.npz" "$OUT/rotated/receipt.json" rotated "$OUT/rotated-lookup"
```

[Measured normalization and rotation receipt](rotated.json) · [Exact lookup and full resource arithmetic](rotated-lookup.json).
