# R4 fixed FeMoCo: joint orbital atlases at actual word precision

Scope: original FeMoCo-76 fixed Hamiltonian and its packaged symmetry shifts.
This tests feasible two-body dictionaries, not one-body/circuit acceptance,
not a candidate score, and not a lower bound over all dictionaries. The
competition's two-body error limit is 0.020 Ha.

## Construction and matched alternatives

1. In the isometric symmetric-pair basis (`sqrt(2)` on each off-diagonal),
   take top positive eigenmodes of the fixed shifted two-body target. Turn a
   mode into a symmetric orbital matrix using the inverse packing; scale it
   by the square root of its eigenvalue. Use R*C modes in each experiment.
2. Group the matrices under size C in three ways: contiguous spectral order;
   seeded random allocation with the same strongest R anchors as the
   compatibility arm; and a capacity-constrained assignment to the anchors
   based on how much weighted diagonal energy each anchor captures.
3. For each group, compare (a) the strongest mode's B leading absolute
   eigenvectors, (b) the top B directions of `sum_k A_k^2` rotated to diagonalize
   the anchor within that subspace, and (c) the same active subspace but four
   Jacobi sweeps to increase `sum_k ||diag(V.T @ A_k @ V)||^2` jointly. Every
   two-axis Jacobi step rotates both the matrices and the orbitals consistently.
4. A nonorthogonal ablation permits `(u_i ± u_j)/sqrt(2)` alongside the Jacobi
   axes. Since its projector contains `±(u_i u_j^T+u_j u_i^T)/2`, it supplies
   cross terms that sharing exactly one orthogonal basis cannot. Greedily
   select B using captured grouped spectral-mode energy, computed after
   rounding each candidate into the S14 chart; no change in R/B/C or word count.
5. For every dictionary, start weights from zero and alternate five exact
   PSD block refits of the full shifted target, with rank C and the frozen
   per-group projector span. Compute this separately before rounding and
   after original integer-word encoding/decoding. There is no comparable
   collapsed score or claimed low-bit pass.

The input is the packaged original reference, not a reconstruction from an
entrant artifact. Only the original documented S14 tree is inherited. All
runs used one OpenBLAS/OMP thread, NumPy/SciPy from the shared checked-out
research environment and random seed 42.

## Results

E2 by construction, holding R/B/C and word precision fixed within each shape:

| Geometry | Grouping | Anchor | Covariance | Jacobi | Cross after Jacobi |
|---|---|---:|---:|---:|---:|
| R16/B20/C20, b8 | contiguous | 6.561775 | 6.865962 | 6.175886 | not tested |
| R16/B20/C20, b8 | compatible | 5.161586 | 5.051865 | 5.015176 | 5.040464 |
| R16/B20/C20, b8 | random | 5.161586 | 4.701507 | **4.537023** | 4.617428 |
| R27/B15/C12, b7 | contiguous | 6.522725 | 6.962793 | 6.455005 | not tested |
| R27/B15/C12, b7 | compatible | 5.032615 | 5.028924 | 4.926005 | 4.982569 |
| R27/B15/C12, b7 | random | 5.032615 | 4.960206 | **4.832678** | 4.913272 |

All entries are exact decoded-word two-body Ha, after the same five refits.
Jacobi improved its matched covariance baseline in all six configurations.
The grouped compatibility and cross-selection proxies did not translate into
better total-fit residual. In fact, compatibility chose groups with **more**
aggregate diagonal capture than seeded random (34.696 vs 30.881 Ha for R16)
but a **worse** complete reconstructed Gram residual (5.015 vs 4.537 Ha).
Cross selected 47, 69, 56, and 107 mixed atoms respectively, yet increased E2
in all four comparisons. These are negative results for the tested scoring
proxies, not proof against grouping or nonorthogonality. The best R16 atlas's
E2 before rounding was 4.530659 Ha, so precision loss (0.006365 Ha) was not the
main problem of this construction.

## Removing the grouping constraint is not enough

An independent fixed-dictionary span projection (`atlas-span.json`) relaxes
all group boundaries and allows any PSD matrix of the legal global rank cap
in the union of the chosen atom spans. It still gives **1.378832 Ha** for the
best frozen R16 atlas and **1.134304 Ha** for the best R27 atlas. The R3 direct
greedy dictionaries at the same allocations have stronger floors, **1.074181**
and **1.081651 Ha**, respectively. Thus refitting or regrouping these *same*
atlas atoms cannot achieve 0.020 Ha, even in a relaxation. The comparison is
for the fixed numeric dictionaries, not for all possible orbitals or shapes.

## Matched continuous continuation

Starting from the best R16 atlas's exact b8 words and weights, the existing
round 2 packed fit ran 350 L-BFGS iterations using 440 positive spectral
modes for training and the *full* target to report E2. It reduced E2 from
4.537023 to **1.534062 Ha**, still worse than the earlier equal-budget ordinary
compact control (1.323416 Ha) and linked diagonal/cross control (1.272161 Ha).
The common atlas therefore did not recover its initial deficit after the
same optimizer budget. After rounding the trained atlas back to actual b8 words
and running the same eight integer Gauss-Seidel sweeps, E2 fell from 1.559949 to
**1.547648 Ha**. The corresponding ordinary and linked word controls were
1.343409 and 1.293683 Ha. The atlas is not a good replacement for either seed
under these measured protocols; this is not a proof about all initializers.

The official angle-word chemistry kernel independently matched the two initial
best atlas residuals within 8.27e-14 and 9.77e-15 Ha, respectively. It was used
for E2 only here, with dummy one-body words and zero offsets, not as evidence
about other acceptance fields. The final R16 integer-polished artifact also
failed the unchanged word accuracy evaluator (`atlas-r16-official-final.json`),
which reported **1.5476476481496253 Ha E2**, within 7.8e-15 Ha of the packed
receipt. No circuits were built.

## Reproduction

Use the round 3 `geom` and `root` scripts along with the pinned official
scorer and the reusable round 2 `packed_fit.py`. S14 tree in this test was
read from `fit-r16-b20-c20-b8/diagnostic_seed.npz` (only `tree_edges` is used).
The FCIDUMP hash is `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$NUMERICAL_DEPS:$PINNED_SCORER_DIR:$R3_GEOMETRY:$R3_ROOT:$R3_FIT"
python joint_atlas.py --selftest
python joint_atlas.py --tree "$TREE" --out atlas
python joint_atlas.py --tree "$TREE" --out cross --group-modes compat random --basis-modes jacobi cross
for f in atlas/*.npz; do python "$R3_GEOMETRY/check_packed_e2.py" "$f"; done
python -c 'import numpy as np; a=np.load("atlas/r16b20c20bits8-random-jacobi.npz"); np.savez_compressed("atlas-r16-input.npz",U=a["u"],W=a["w"])'
python "$R2_RECIPE/packed_fit.py" --init atlas-r16-input.npz --shape 16 20 20 --rank 440 --steps 350 --out atlas-r16-continuous.json
python "$R3_FIT/compact_integer.py" --source "$S14" --seed atlas-r16-continuous.npz --out atlas-r16-integer --bits 8 --sweeps 8
python "$R3_FIT/check_compact_words.py" --out atlas-r16-official-final.json atlas-r16-integer/diagnostic_seed.npz
PYTHONPATH="$PYTHONPATH:$R2_RESEARCH:$R2_RECIPE" python "$R3_ROOT/tensor_geometry.py" --out atlas-span.json atlas/*.npz "$R3_FIT/fit-r16-b20-c20-b8/diagnostic_seed.npz" "$R3_FIT/fit-r27-b15-c12-b7/diagnostic_seed.npz"
```

Synthetic tests check exact commuting recovery, rotation transport, monotone
Jacobi capture, cross-atom inclusion, and exact attainable PSD Gram recovery.
All reported refits individually check that compressed residual matches a
full packed Gram reconstruction and that sweeps don't increase E2.
