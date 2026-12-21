# Round 24: expand and jointly refit FeMoCo group dictionaries

This tests **an interim resource budget**, not the final 30× stack. The pinned full-verifier starting point is Round 19's **1.851791184745198×**, and the Round 24 target is **4.851791184745198×**, cost **691,620,776.85**. The final 30× cap is unchanged (111,853,319.61). All experiments here use original FeMoCo data, the organizer's fixed molecular settings, and the Round 23 own compact archive (SHA-256 15358f8664caf71c13f1851b7b8aa008573ec9a80ba66a1ea742399f0fc35f8f). They report exact two-body word-kernel error, separately measured ANGLE resources, and explicitly hypothetical whole-segment cost at λeff=52. No candidate in this lane passed the complete verifier or the 20 mHa two-body gate.

## Adding groups versus widening them

Let T be the organizer's two-body target in packed symmetric coordinates and M=Σ X_gᵀX_g the incumbent Gram. The negative spectral part of T−M has norm **1.030042 Ha** at the Round 23 seed, versus its full E2 of 1.494480 Ha. Since the Frobenius-nearest PSD matrix to a symmetric matrix is its positive spectral part, **no PSD-only addition to the frozen incumbent** can pass. This is a fixed-incumbent bound, not a bound after changing its coefficients. It motivates allowing the old and new groups to adapt together.

* **Add groups:** Quantize the dominant eigenmatrices of the latest packed residual into physical orbital rows. The new groups select their rows jointly from a bank of orbital eigenvectors, aggregate eigenvectors, and physical axes. The treatment assigns modes by overlap of their squared physical eigenmatrices; the ordered control puts the same modes in consecutive bundles. Both are given the same row count, same fit sweeps, and one new-only initialization sweep. The frozen control has the same full-bank sweep count but no extra groups. The R50 test starts from the R30 affinity checkpoint and recomputes its residual.
* **Widen all groups:** Starting from R30, preserve every original row, append 29 rows to each of 30 groups simultaneously, widen the channel count to 24, and refit every group. The coupled treatment takes the strongest directions in (I−P_g)(T−M)X_gᵀ separately for each incumbent block. The equally wide global control assigns directions from the common residual spectrum without conditioning on a block. This isolates the directional treatment, not the effects of adding rows and channels individually. Both arms are repeated at native six bits and lifting the existing words exactly before adding new eight-bit rows.
* For every arm the PSD refit keeps the group overlaps in compressed local bases and independently checks the end-point E2 against the unmodified official word kernel.

| Intervention | Shape / precision | E2 (Ha), matched control first | Optimistic packed-span E2 floor | Lookup / cost scenario for coupled or affinity |
|---|---|---:|---:|---:|
| Add 10 groups jointly | R30/B31/C15 b6 | frozen 1.485310; ordered 1.177373; **affinity 1.169109** | 0.541584 | exact **2,503 T/pass J8**, Q128; 170.202M |
| Add 20 more groups jointly | R50/B31/C15 b6 | frozen 1.162586; ordered 0.981192; **affinity 0.926205** | 0.240629 | exact **5,178 T/pass J5**, Q126; 279.237M |
| Widen every R30 group by 29 rows | R30/B60/C24 b6 | global 0.779058; **coupled 0.726576** | 0.230143 | exact **7,472 T/pass J5**, Q126; 414.975M |
| Same wide intervention at 8 bits | R30/B60/C24 b8 | global 0.773790; **coupled 0.725537** | 0.227466 | stock 10,197 T/pass J4, Q128; 876.272M |

The wider b6 chart is 51.38% below the original R23 E2 but is still more than 36× the chemical gate, and uses resources that clear the **interim** λ52 scenario, not the final 30× scenario. The b8 result gains approximately 1 mHa of chemistry at more than double the tested cost: its inner state-preparation workspace jumps from 271 to 542 qubits. Even at the optimistic normalization floor the tested b8 stock layout misses the interim cap. This does not exclude other b8 compilation families. None of the widened or expanded charts can hit 20 mHa with only coefficient refits: the conservative union span bounds already exceed it, even after allowing arbitrary signed couplings between groups. Artificially enlarged union bases include all thin QR columns; the diagnostic is float64, not an interval certificate. Symbolic support is now full but by itself has no power to detect the remaining geometry error.

The three b6 layouts independently passed 81,920 / 245,760 / 245,760 dirty-register, padding, XOR, and undo checks, respectively. No compliant one-body fit or verified normalization/total score is claimed; the preserved one-body words are placeholders for this diagnostic. See [measurements and receipts](milestones.json).

## Whole-bank discrete geometry follow-up

A first-order move can fail even in a direction that would decrease the continuous loss: the 6-bit angle increment is finite. We compare exact same sweep counts for frozen words, the largest-gradient-first word offers, and offers screened for the full single-row curvature before simultaneous admission. For the latter, changing one packed row by d gives a rank-two-or-less Gram change
Δ = v dᵀ + d vᵀ + s d dᵀ, where v = X_gᵀ w_row and s = ||w_row||². A one-row offer is screened using the exact 2⟨M−T,Δ⟩ + ||Δ||² calculated without explicitly building Δ. The top compatible rows are combined into powers-of-two-sized prefixes plus the whole offered cohort. Actual whole-Hamiltonian error is re-evaluated, so cross-row second-order terms cannot invalidate admission. A selected cohort also has to fit an explicitly interim stock λ52 cost scenario. The geometry is then refit with the same one coefficient sweep as the control.

Eight matched sweeps: all 48 naïve largest-gradient offers were rejected, giving the same **0.724338198 Ha** as the frozen control. The curvature-screened version accepted a nonempty cohort in every sweep (1,293 original word positions in the first accepted step), changed words in 1,303 of 1,800 final two-body rows, and reached **0.604391590 Ha** after the same sweep count, a **16.56%** reduction versus frozen. Independently emitted **7,572 T/pass J5** at peak ANGLE Q126, scored Q385, passed **245,760** dirty/padded XOR and undo checks. The measured resources imply **418.979M** at hypothetical λeff=52, only an interim resource pass. The optimistic packed-span bound remains **0.215788 Ha**, ruling out trying only coefficients on the final fixed chart. The final archive SHA-256 is 009c08ac060b5a9dd5722fd22fb7163ff743ff6841ad68d0a10d9f2428df6c59.

## Reproduce

Use the unchanged fixed FeMoCo runtime and the pooled research imports from [Round 23](../../round23/README.md), including R16 general, R13 sixbit, R19 witness, R21 controls, R22 dispatch, and R23 layout. The Round 23 source archive is the continued-witness/diagnostic.npz checkpoint regenerated by the matched five-sweep recipe. With S14, R23, R23_LAYOUT (containing iterated_basis.py) and OUT set:

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
python -m unittest -v test_spectral_bank test_joint_quantized
python spectral_bank.py "$S14" "$R23" "$OUT/expanded"
python spectral_bank.py "$S14" "$OUT/expanded/affinity.npz" "$OUT/r50-adaptive" --groups 20 --sweeps 10
for b in 6 8; do
  python wide_exchange.py "$S14" "$OUT/expanded/affinity.npz" "$OUT/r30w60-b$b" --bits "$b"
done
for s in r30 r50 wide; do
  case "$s" in
    r30) archive=expanded/affinity.npz; j=8 ;;
    r50) archive=r50-adaptive/affinity.npz; j=5 ;;
    wide) archive=r30w60-b6/coupled.npz; j=5 ;;
  esac
  python "$R23_LAYOUT/iterated_basis.py" "$OUT/$archive" "$OUT/$s-exact" --j "$j" --low 6 --order 3 --check | tee "$OUT/$s-exact.log"
done
python joint_quantized.py "$S14" "$OUT/r30w60-b6/coupled.npz" "$OUT/wide-joint" --steps 8
python joint_quantized.py "$S14" "$OUT/r30w60-b6/coupled.npz" "$OUT/wide-curvature" --steps 8 --method exact
python "$R23_LAYOUT/iterated_basis.py" "$OUT/wide-curvature/joint.npz" "$OUT/wide-curvature-exact" --j 5 --low 6 --order 3 --check | tee "$OUT/wide-curvature-exact.log"
python group_witness.py "$S14" "$OUT/r30w60-b6/coupled.npz" "$OUT/wide-witness.json" --sweeps 6
python summarize.py "$OUT" milestones.json
~~~
