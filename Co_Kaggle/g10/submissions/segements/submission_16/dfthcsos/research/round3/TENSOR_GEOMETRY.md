# What tensor geometry changes in this FeMoCo search

The [DFTHC molecular factorization](https://doi.org/10.1103/pb2g-j9cw)
represents molecular integrals as products of small orbital factors.
For the fixed competition data, write the packed two-body target as
`G` in the symmetric pair space. An orbital `u` contributes the
degree-two Veronese point `f(u) = pack(uuᵀ)`; the packing scales each
off-diagonal coordinate by sqrt(2), so it preserves Frobenius norm.
Our representable Gram is

```text
Gfit = sum_r F_rᵀ K_r F_r,    K_r = W_r W_rᵀ,    rank(K_r) <= C
```

where rows of `F_r` are the orbital points assigned to group `r`.
This is stricter than ordinary matrix rank. A low-rank Gram can still
be impossible to represent with the chosen groups of quantized orbitals.
The real-valued chemistry Gram and the binary angle-lookup functions
are different objects and their ranks are not interchangeable.

## Measured obstructions, from weak to strong

On the exact-word R16/B20/C20/b8 greedy checkpoint:

- **Unrestricted PSD rank 320:** best two-body error **11.743 mHa**.
  Ordinary rank allows an answer under 20 mHa; this is not a valid DFTHC
  factorization or a circuit result.
- **Frozen global Veronese span:** even ignoring group boundaries, the
  best PSD projection is **1,074.181 mHa**. For an orthonormal basis Q
  of the atom span, the projection is obtained by keeping the leading
  positive spectrum of `Qᵀ G Q`. This excludes weight-only recovery on
  these atoms, not training elsewhere.
- **Frozen groups:** a dual witness orthogonal to the span of all
  within-group Gram terms gives **2,733.697 mHa** as a lower bound,
  even granting signed symmetric coefficient blocks and removing rank
  constraints inside groups. Observed error was **2,903.836 mHa**.
  The witness bounds the specified frozen layout, not all layouts.
- **Local tangent:** for current channel factor X, a first-order step
  gives `dG = Xᵀ dX + dXᵀ X`. The two-sided block outside the row span
  of X cannot change in that linearization. It contains **537.341 mHa**
  on the greedy seed and **219.330 mHa** on the continuously polished
  seed. Finite orbital moves and channel births can escape this
  diagnostic; it is not a global feasibility bound.

[Projection and tangent receipt](receipts/tensor_geometry.json) ·
[Frozen-group witness](budget/frozen_dictionary.jsonl).

## What we tried with the geometry

1. **Move the orbital points, not only their weights.** On the same
   continuously fitted R16 seed, three matched normalized tangent
   Gauss–Newton steps scored **1.303947 Ha** after b8 round-trip
   (joint), compared with **1.325365 Ha** (orbitals only) and
   **1.350547 Ha** (weights only). The original rounded E2 was
   **1.351392 Ha**. A separate exact-word polish improved the selected
   joint result. All are compact chemistry diagnostics, not passes.
2. **Do not assume regrouping is free.** Matched PSD re-fits of the same
   320 b8 atoms in the tested balanced graph partitions were worse
   than their original groups (best regrouped **3.082554 Ha** vs
   **2.778425 Ha** original). This rules out the tested repartitioning
   heuristic, not all regrouping. See the [regroup receipt](receipts/regroup.json).
3. **Use exact low-rank projection where the geometry is already good.**
   Freeze a passing set of 11-bit orbitals and preserve its native
   offset direction in each group. Holding other groups fixed, project
   the actual residual into the group's remaining orbital span, keep
   its leading positive directions, then cycle the groups. This updates
   both the channel subspace and its weights. It reached
   **19.589721 mHa at C25** and **19.961178 mHa at C24**, starting from C28,
   without changing the two-body angle words. The C24 margin is only
   0.038822 mHa; no cross-stack robustness claim.
4. **Fit binary lookup structure only after checking the real tensor.**
   Across adjacent J=3 batches, the lookup loads a bitwise XOR of
   table entries. Design selected low-bit output columns to depend only
   on the high address bits, while refitting the molecular angles on
   their allowed integer grid. This removes mixed terms in the exact
   banked compiler. An exact projector sign gauge is then restored so
   original output dependencies are not lost. The gate is still the
   actual decoded molecule, not the binary rank proxy.

**Next experiment with a credible target:** initialize the grouped orbital
points by minimizing the *block* projection residual, with the allowed
angle grid present from the start. Use the relaxed witness as a cheap
stop test for coefficient-only jobs, the normalized tangent for orbital
moves, and exact lookup budget for the surviving shapes. A shape with
budget room is not a score until the default circuit verifier passes.

Two extra controls narrow the initializer design. Filling already
allocated, exactly zero channels adds a finite rank-one term that is
invisible to the derivative at zero; after a matched R16 refit, such
births improved the rounded error by only **0.054%** over the no-birth
control. More channels in the same resident span are not the lever.
In the best checked compact R16 diagnostic, **82.38%** of squared
residual is in the diagonal/diagonal and diagonal/off-diagonal pair
blocks. A matched two-sweep linked-cross initializer (keeps the
coupling rather than discarding it) moved E2 **2.90384 → 2.82070 Ha**,
still nowhere near 0.020 Ha. After matched continuous and native-word
refinement, it improved 1.343409 to 1.293683 Ha. This is a more specific target for
changing the orbital dictionary than allocating a diagonal-only block.
[Independent tangent and birth tests](geometry/GEOMETRY.md) ·
[Residual by pair block](receipts/orbital-pair-residual.json).
