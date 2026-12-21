# Common-orbital orbit versus moving the groups independently

A single orthogonal change of the 76 molecular orbital coordinates acts on
**all 2,277 b7 rays** in the R29 chart. With fixed weights it preserves the
packed-pair Gram spectrum, since conjugation of symmetric orbital matrices
is orthogonal in Frobenius coordinates. The Lie-algebra gradient is the
skew part of the composed orbital derivative. Start at the R29 chart,
retract with a matrix exponential and a monotone line search, map unit
rays back through the fixed tree, and evaluate original and rounded rays as
separate trials. Keep a rounded ray only if its sign-invariant overlap with
the continuous proposal improves by the offered threshold. Test equal two
whole exact fixed-coefficient-fit sweeps in the coordinate-moving and
unchanged-word arms. The synthetic derivative, Gram-invariance and
orthogonality checks pass.

* Fixed coefficients, continuously moved: **0.110989 Ha**, down from
  **0.112000 Ha**.
* After b7 re-encoding and two exact coefficient refits: **0.111761 Ha**,
  against **0.111906 Ha** for the unchanged words (0.13% lower).
* This bounded global change is much weaker than separately moving
  interacting groups. The exact rounded comparison is computational
  evidence on this seed, not proof about all choices of common rotations.

On the same untouched input a packed spectrum bound is **0.018076 Ha**.
Keeping the invariant identity direction separate from traceless symmetric
matrices improves the numeric bound to **0.018100 Ha**. A separate fully
symmetric / complementary decomposition, with an isometric antisymmetric
wedge representation of the complementary part, gives **0.012974 Ha**.
These are independently checked lower bounds on the **continuous common
coordinate orbit with fixed weights**, not obstructions to changing
coefficients or training. The strongest remains below 0.020 Ha and
cannot rule out the entire continuous family. The split shows that actual
E2 simultaneously has **0.07322 Ha** fully-symmetric error and
**0.08475 Ha** complementary error. A model that removes either alone
while holding the other fixed cannot pass.

[Exact re-encoding comparison](conjugate-receipt.json) ·
[Packed spectrum bound](conjugate-bound.json) ·
[Symmetric and wedge decomposition](irreducible-bound.json).

## Same-word normalization limit

For the augmented coefficients (F=[W;H2_I]) in a group, the two-body
normalization is (	frac14sum_c |F_{:c}|_1^2).
By triangle inequality this is at least
(	frac14sum_{ij}|(FF^T)_{ij}|), invariant under group-local orthogonal
channel rotations. With the R29 exact lookup and fixed one-body term and
gap, even attaining every group's bound would leave at least **644.922M**,
only **4.19%** below the observed **673.139M**, with E2 unchanged. Further
channel rotation cannot replace geometry training on this chart, and
this bound does not apply to a new two-body Gram or changed lookup.
[Normalization floor](normalization-floor.json).

## Reproduce

Use the usual pinned FeMoCo inputs with one BLAS/OMP/Rayon thread, the
R18/R21/R24/R25 geometry imports, and the R29 archives. The geometry
scripts have deterministic numerical known-answer fixtures.

```sh
python conjugate_span.py "$S14" "$R29_RAW" "$OUT/conjugate" --steps 10
python conjugate_bound.py "$S14" "$R29_RAW" "$OUT/conjugate-bound.json"
python irreducible_bound.py "$S14" "$R29_RAW" "$OUT/irreducible-bound.json"
python normalization_floor.py "$R29_ROTATED" "$R29_ROTATION_RECEIPT" "$OUT/normalization-floor.json"
```

## Does separating those two errors produce stronger word moves?

On the later six-group chart the two preconditioned angle-gradient
vectors have cosine **0.145** overall and negative cosine in **3 of 33**
groups. They are mostly different directions, not usually opposed. We
formed exact single-bin proposals from the symmetric loss alone, the
complement alone, their shared-minimum-gradient weighting, and
ordinary total E2. Candidate selection and acceptance always used the
whole exact fixed-weight molecular residual, with matched per-row and
cohort offer budgets. All four lead to descent. Ordinary total E2
wins: **0.108463227 Ha**, with **0.108473368** for the balanced guide,
**0.108511924** for the complementary guide and **0.108562078** for the
symmetric guide. The accepted direct step is 512 simultaneous row
edits before coefficient polishing. The overlap optimizer has richer
geometry, so this one-step audit is a negative comparison, not another
qualified candidate. The split is useful for diagnosing the error,
not justified as a replacement objective.
[Exact split-guidance audit](six/split-guidance.json).
